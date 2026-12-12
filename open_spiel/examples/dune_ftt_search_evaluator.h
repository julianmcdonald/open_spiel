#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_SEARCH_EVALUATOR_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_SEARCH_EVALUATOR_H_

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/examples/dune_evaluator.h"
#include "open_spiel/examples/dune_ftt_evaluator.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_network_helpers.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/json.h"

namespace open_spiel {
namespace dune_ftt {

inline bool IsFttCheckpoint(const std::string& checkpoint_path) {
  const auto [pt_path, json_path] = ResolveFttCheckpointPaths(checkpoint_path);
  std::error_code ec;
  if (std::filesystem::exists(json_path, ec)) {
    std::ifstream ifs(json_path);
    if (ifs) {
      const std::string jstr((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
      auto jval = open_spiel::json::FromString(jstr);
      if (jval.has_value() && jval->IsObject()) {
        const auto& obj = jval->GetObject();
        auto schema_it = obj.find("schema_version");
        if (schema_it != obj.end()) {
          return schema_it->second.IsString() &&
                 schema_it->second.GetString().rfind("dune_ftt", 0) == 0;
        }
        if ((obj.find("hidden_dim") != obj.end() ||
             obj.find("num_blocks") != obj.end()) &&
            obj.find("d_model") == obj.end()) {
          return false;
        }
      }
    }
  }
  if (std::filesystem::exists(pt_path, ec)) {
    try {
      torch::serialize::InputArchive archive;
      archive.load_from(pt_path, torch::kCPU);
      torch::serialize::InputArchive a_sub;
      torch::serialize::InputArchive i_sub;
      return archive.try_read("actor", a_sub) &&
             !archive.try_read("input_layer", i_sub);
    } catch (...) {
      return false;
    }
  }
  return false;
}

inline void FttLogitsToProbs(const std::vector<float>& logits,
                             std::vector<float>* probs) {
  if (probs == nullptr) {
    return;
  }
  probs->clear();
  if (logits.empty()) {
    return;
  }

  bool has_finite = false;
  float max_l = -std::numeric_limits<float>::infinity();
  for (float l : logits) {
    if (std::isfinite(l)) {
      if (!has_finite || l > max_l) {
        max_l = l;
        has_finite = true;
      }
    }
  }

  const float uniform_p = 1.0f / static_cast<float>(logits.size());
  if (!has_finite) {
    probs->assign(logits.size(), uniform_p);
    return;
  }

  std::vector<double> exps(logits.size(), 0.0);
  double sum_exp = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float l = logits[i];
    if (std::isfinite(l)) {
      const double e = std::exp(static_cast<double>(l) - static_cast<double>(max_l));
      exps[i] = e;
      sum_exp += e;
    }
  }

  if (!std::isfinite(sum_exp) || !(sum_exp > 0.0)) {
    probs->assign(logits.size(), uniform_p);
    return;
  }

  probs->resize(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    (*probs)[i] = static_cast<float>(exps[i] / sum_exp);
  }
}

class FttRolloutSlotPool {
 public:
  FttRolloutSlotPool(int num_groups, int num_transient_slots)
      : num_groups_(std::max(1, num_groups)),
        num_transient_slots_(std::max(1, num_transient_slots)) {
    free_groups_.reserve(num_groups_);
    for (int g = num_groups_ - 1; g >= 0; --g) {
      free_groups_.push_back(g);
    }
    free_transient_slots_.reserve(num_transient_slots_);
    const int base = 4 * num_groups_;
    for (int i = num_transient_slots_ - 1; i >= 0; --i) {
      free_transient_slots_.push_back(base + i);
    }
  }

  FttRolloutSlotPool(const FttRolloutSlotPool&) = delete;
  FttRolloutSlotPool& operator=(const FttRolloutSlotPool&) = delete;

  int TotalSlots() const { return 4 * num_groups_ + num_transient_slots_ + 2; }

  int RootPreSlot() const { return 4 * num_groups_ + num_transient_slots_; }
  int RootPostSlot() const { return 4 * num_groups_ + num_transient_slots_ + 1; }

  void SetRootSnapshot(Player player, int64_t root_hist_len) {
    root_player_.store(static_cast<int>(player), std::memory_order_relaxed);
    root_hist_len_.store(root_hist_len, std::memory_order_relaxed);
    root_valid_.store(true, std::memory_order_release);
  }

  void ClearRootSnapshot() {
    root_valid_.store(false, std::memory_order_release);
    root_player_.store(-1, std::memory_order_relaxed);
    root_hist_len_.store(-1, std::memory_order_relaxed);
  }

  bool TryGetRootSnapshot(Player player, int64_t* out_hist_len) const {
    if (!root_valid_.load(std::memory_order_acquire)) {
      return false;
    }
    if (root_player_.load(std::memory_order_relaxed) !=
        static_cast<int>(player)) {
      return false;
    }
    if (out_hist_len != nullptr) {
      *out_hist_len = root_hist_len_.load(std::memory_order_relaxed);
    }
    return true;
  }

  int AcquireGroup(
      const std::chrono::steady_clock::time_point* deadline = nullptr) {
    std::unique_lock<std::mutex> lock(group_mu_);
    if (deadline != nullptr) {
      group_cv_.wait_until(lock, *deadline,
                           [this]() { return !free_groups_.empty(); });
    } else {
      group_cv_.wait(lock, [this]() { return !free_groups_.empty(); });
    }
    if (free_groups_.empty()) {
      return -1;
    }
    const int g = free_groups_.back();
    free_groups_.pop_back();
    active_groups_.fetch_add(1, std::memory_order_relaxed);
    return g;
  }

  void ReleaseGroup(int group_id) {
    if (group_id < 0 || group_id >= num_groups_) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(group_mu_);
      free_groups_.push_back(group_id);
    }
    group_cv_.notify_one();
    int cur = active_groups_.load(std::memory_order_relaxed);
    while (cur > 0 &&
           !active_groups_.compare_exchange_weak(
               cur, cur - 1, std::memory_order_relaxed)) {
    }
    std::function<void()> cb;
    {
      std::lock_guard<std::mutex> cb_lock(cb_mu_);
      cb = on_release_cb_;
    }
    if (cb) {
      cb();
    }
  }

  const std::atomic<int>* ActiveGroupsPtr() const { return &active_groups_; }
  int NumGroups() const { return num_groups_; }
  void SetOnReleaseCallback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(cb_mu_);
    on_release_cb_ = std::move(cb);
  }

  int AcquireTransientSlot() {
    std::unique_lock<std::mutex> lock(transient_mu_);
    transient_cv_.wait(lock,
                       [this]() { return !free_transient_slots_.empty(); });
    const int s = free_transient_slots_.back();
    free_transient_slots_.pop_back();
    return s;
  }

  void ReleaseTransientSlot(int slot_id) {
    const int base = 4 * num_groups_;
    if (slot_id < base || slot_id >= base + num_transient_slots_) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(transient_mu_);
      free_transient_slots_.push_back(slot_id);
    }
    transient_cv_.notify_one();
  }

 private:
  int num_groups_ = 1;
  int num_transient_slots_ = 1;

  std::mutex group_mu_;
  std::condition_variable group_cv_;
  std::vector<int> free_groups_;

  std::mutex transient_mu_;
  std::condition_variable transient_cv_;
  std::vector<int> free_transient_slots_;

  std::atomic<int> root_player_{-1};
  std::atomic<int64_t> root_hist_len_{-1};
  std::atomic<bool> root_valid_{false};

  std::atomic<int> active_groups_{0};
  std::mutex cb_mu_;
  std::function<void()> on_release_cb_;
};

struct FttActiveRolloutCtx {
  FttRolloutSlotPool* pool = nullptr;
  const void* evaluator_tag = nullptr;
  int group_id = -1;
  std::array<bool, 4> seat_started{{false, false, false, false}};
};

inline FttActiveRolloutCtx*& CurrentFttRolloutCtx() {
  thread_local FttActiveRolloutCtx* ctx = nullptr;
  return ctx;
}

class ScopedFttRolloutContext {
 public:
  ScopedFttRolloutContext(
      FttRolloutSlotPool* pool,
      const void* evaluator_tag,
      const std::chrono::steady_clock::time_point* deadline = nullptr) {
    if (pool == nullptr) {
      return;
    }
    FttActiveRolloutCtx* cur = CurrentFttRolloutCtx();
    if (cur != nullptr && cur->pool == pool) {
      prev_ctx_ = cur;
      ctx_.pool = pool;
      ctx_.evaluator_tag = evaluator_tag;
      ctx_.group_id = -1;
      CurrentFttRolloutCtx() = &ctx_;
      active_ = true;
      return;
    }

    const int g = pool->AcquireGroup(deadline);
    if (g < 0) {
      aborted_by_deadline_ = true;
      return;
    }
    pool_ = pool;
    acquired_group_id_ = g;
    prev_ctx_ = cur;
    ctx_.pool = pool;
    ctx_.evaluator_tag = evaluator_tag;
    ctx_.group_id = g;
    CurrentFttRolloutCtx() = &ctx_;
    active_ = true;
  }

  ~ScopedFttRolloutContext() {
    if (active_) {
      CurrentFttRolloutCtx() = prev_ctx_;
    }
    if (pool_ != nullptr && acquired_group_id_ >= 0) {
      pool_->ReleaseGroup(acquired_group_id_);
    }
  }

  ScopedFttRolloutContext(const ScopedFttRolloutContext&) = delete;
  ScopedFttRolloutContext& operator=(const ScopedFttRolloutContext&) = delete;
  ScopedFttRolloutContext(ScopedFttRolloutContext&&) = delete;
  ScopedFttRolloutContext& operator=(ScopedFttRolloutContext&&) = delete;

  bool aborted_by_deadline() const { return aborted_by_deadline_; }

 private:
  FttRolloutSlotPool* pool_ = nullptr;
  int acquired_group_id_ = -1;
  FttActiveRolloutCtx* prev_ctx_ = nullptr;
  FttActiveRolloutCtx ctx_;
  bool active_ = false;
  bool aborted_by_deadline_ = false;
};

inline FttEvalResult EvaluateStateWithPool(
    DuneFttBatchedEvaluator& eval,
    FttRolloutSlotPool& pool,
    const dune_imperium::DuneImperiumState& dune,
    Player player,
    const std::vector<Action>& legal_actions,
    bool allow_stateful_rollout) {
  thread_local FttStepInput step;
  thread_local dune_semantic::CandidateActionData cands;
  thread_local std::vector<float> v5_obs;
  thread_local std::vector<int64_t> field_indices;

  ExtractFttStepInput(dune, player, legal_actions, &step, &cands, &v5_obs);
  field_indices.resize(legal_actions.size());
  for (size_t k = 0; k < legal_actions.size(); ++k) {
    field_indices[k] = static_cast<int64_t>(
        MapActionToFieldIndex(dune, player, legal_actions[k], step));
  }

  FttActiveRolloutCtx* ctx = CurrentFttRolloutCtx();
  int64_t root_hist_len = -1;
  if (allow_stateful_rollout && ctx != nullptr && ctx->pool == &pool &&
      ctx->group_id >= 0 && player >= 0 && player < 4) {
    const int64_t slot_id =
        static_cast<int64_t>(ctx->group_id) * 4 + static_cast<int64_t>(player);
    const bool reset_slot = !ctx->seat_started[player];
    ctx->seat_started[player] = true;
    bool do_reset = reset_slot;
    int64_t copy_from = -1;
    if (reset_slot && pool.TryGetRootSnapshot(player, &root_hist_len)) {
      const int64_t hlen = static_cast<int64_t>(dune.History().size());
      if (hlen > root_hist_len) {
        copy_from = pool.RootPostSlot();
        do_reset = false;
      } else if (hlen == root_hist_len) {
        copy_from = pool.RootPreSlot();
        do_reset = false;
      }
    }
    return eval.EvaluateStep(slot_id, step, cands, field_indices, do_reset,
                             /*advance_pos=*/true, copy_from);
  }

  struct TransientSlotGuard {
    FttRolloutSlotPool* pool;
    int slot_id;
    explicit TransientSlotGuard(FttRolloutSlotPool* p)
        : pool(p), slot_id(p->AcquireTransientSlot()) {}
    ~TransientSlotGuard() { pool->ReleaseTransientSlot(slot_id); }
    TransientSlotGuard(const TransientSlotGuard&) = delete;
    TransientSlotGuard& operator=(const TransientSlotGuard&) = delete;
  } slot_guard(&pool);

  bool do_reset = true;
  int64_t copy_from = -1;
  if (pool.TryGetRootSnapshot(player, &root_hist_len)) {
    const int64_t hlen = static_cast<int64_t>(dune.History().size());
    if (hlen == root_hist_len) {
      copy_from = pool.RootPreSlot();
      do_reset = false;
    } else if (hlen > root_hist_len) {
      copy_from = pool.RootPostSlot();
      do_reset = false;
    }
  }

  if (ctx == nullptr) {
    return eval.EvaluateStepSync(slot_guard.slot_id, step, cands, field_indices,
                                 do_reset,
                                 /*advance_pos=*/false, copy_from);
  }
  return eval.EvaluateStep(slot_guard.slot_id, step, cands, field_indices,
                           do_reset,
                           /*advance_pos=*/false, copy_from);
}

struct ExternalFttObserverStep {
  std::vector<Action> history;
  FttStepInput step_input;
};

struct ExternalFttHistory {
  Player observer = kInvalidPlayer;
  std::vector<ExternalFttObserverStep> observer_steps;
  std::vector<Action> anchor_history;
  std::string anchor_obs_string;
  std::unique_ptr<State> anchor_state;

  void Clear() {
    observer = kInvalidPlayer;
    observer_steps.clear();
    anchor_history.clear();
    anchor_obs_string.clear();
    anchor_state.reset();
  }

  bool MatchesTarget(Player target_observer,
                     const std::vector<Action>& target_hist) const {
    return anchor_state != nullptr && observer == target_observer &&
           target_hist.size() >= anchor_history.size() &&
           std::equal(anchor_history.begin(), anchor_history.end(),
                      target_hist.begin());
  }
};

inline bool PopulateExternalFttHistory(
    Player observer,
    const std::vector<const State*>& past_observer_states,
    const State& anchor_state,
    ExternalFttHistory* out,
    bool* out_changed = nullptr) {
  if (out_changed != nullptr) {
    *out_changed = false;
  }
  if (out == nullptr || observer < 0 || observer >= 4 ||
      anchor_state.IsTerminal()) {
    return false;
  }
  const auto* anchor_ds =
      dynamic_cast<const dune_imperium::DuneImperiumState*>(&anchor_state);
  if (anchor_ds == nullptr) {
    return false;
  }
  const std::vector<Action> anchor_hist = anchor_state.History();
  const std::string anchor_obs = anchor_state.ObservationString(observer);

  struct FilteredStep {
    const dune_imperium::DuneImperiumState* ds = nullptr;
    std::vector<Action> hist;
  };
  std::vector<FilteredStep> raw_filtered;
  raw_filtered.reserve(past_observer_states.size());
  for (const State* s : past_observer_states) {
    if (s == nullptr || s->IsTerminal() || s->IsChanceNode() ||
        s->CurrentPlayer() != observer) {
      continue;
    }
    const auto* ds = dynamic_cast<const dune_imperium::DuneImperiumState*>(s);
    if (ds == nullptr) {
      continue;
    }
    std::vector<Action> h = s->History();
    if (h.size() >= anchor_hist.size() ||
        !std::equal(h.begin(), h.end(), anchor_hist.begin())) {
      continue;
    }
    raw_filtered.push_back({ds, std::move(h)});
  }
  std::stable_sort(raw_filtered.begin(), raw_filtered.end(),
                   [](const FilteredStep& a, const FilteredStep& b) {
                     return a.hist.size() < b.hist.size();
                   });
  std::vector<FilteredStep> filtered;
  filtered.reserve(raw_filtered.size());
  for (auto& item : raw_filtered) {
    if (!filtered.empty() && filtered.back().hist.size() == item.hist.size()) {
      filtered.back() = std::move(item);
    } else {
      filtered.push_back(std::move(item));
    }
  }

  bool same = (out->anchor_state != nullptr &&
               out->observer == observer &&
               out->anchor_history == anchor_hist &&
               out->anchor_obs_string == anchor_obs &&
               out->observer_steps.size() == filtered.size());
  if (same) {
    for (size_t i = 0; i < filtered.size(); ++i) {
      if (out->observer_steps[i].history.size() != filtered[i].hist.size()) {
        same = false;
        break;
      }
    }
  }
  if (same) {
    return true;
  }

  out->Clear();
  out->observer = observer;
  out->anchor_history = anchor_hist;
  out->anchor_obs_string = anchor_obs;
  out->anchor_state = anchor_state.Clone();
  out->observer_steps.resize(filtered.size());

  dune_semantic::CandidateActionData empty_cands;
  std::vector<float> v5_obs_buf;
  for (size_t i = 0; i < filtered.size(); ++i) {
    out->observer_steps[i].history = std::move(filtered[i].hist);
    ExtractFttStepInput(*filtered[i].ds, observer, {},
                        &out->observer_steps[i].step_input,
                        &empty_cands, &v5_obs_buf);
  }
  if (out_changed != nullptr) {
    *out_changed = true;
  }
  return true;
}

inline bool PredictFttOpponentBeliefsFromHistory(
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const FttConfig& cfg,
    torch::Device device,
    torch::ScalarType float_dtype,
    const State& state,
    Player observer,
    std::array<float, 3 * kFttOpponentBeliefDim>* out_logits,
    const ExternalFttHistory* external_history = nullptr) {
  if (!actor || !actor->HasOpponentBeliefHead() || out_logits == nullptr ||
      observer < 0 || observer >= 4) {
    return false;
  }
  const auto* dune =
      dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
  if (dune == nullptr || dune->IsTerminal()) {
    return false;
  }
  std::shared_ptr<const Game> game = state.GetGame();
  if (!game) {
    return false;
  }

  const std::vector<Action> hist = state.History();
  const bool use_external =
      (external_history != nullptr &&
       external_history->MatchesTarget(observer, hist));
  std::unique_ptr<State> replay;
  std::vector<FttStepInput> observer_steps;
  observer_steps.reserve(hist.size() + 1);
  size_t start_replay_idx = 0;
  if (use_external) {
    for (const auto& ext_step : external_history->observer_steps) {
      observer_steps.push_back(ext_step.step_input);
    }
    replay = external_history->anchor_state->Clone();
    start_replay_idx = external_history->anchor_history.size();
  } else {
    replay = game->NewInitialState();
  }
  dune_semantic::CandidateActionData empty_cands;
  std::vector<float> v5_obs;

  for (size_t idx = start_replay_idx; idx < hist.size(); ++idx) {
    const Action a = hist[idx];
    if (replay->IsTerminal() ||
        replay->CurrentPlayer() == kSimultaneousPlayerId) {
      return false;
    }
    if (replay->IsChanceNode()) {
      const ActionsAndProbs outcomes = replay->ChanceOutcomes();
      const bool found = std::any_of(
          outcomes.begin(), outcomes.end(),
          [a](const auto& ap) { return ap.first == a; });
      if (!found) {
        return false;
      }
      replay->ApplyAction(a);
      continue;
    }
    const std::vector<Action> legal = replay->LegalActions();
    if (std::find(legal.begin(), legal.end(), a) == legal.end()) {
      return false;
    }
    if (replay->CurrentPlayer() == observer) {
      const auto* rdune =
          dynamic_cast<const dune_imperium::DuneImperiumState*>(replay.get());
      if (rdune == nullptr) {
        return false;
      }
      observer_steps.emplace_back();
      ExtractFttStepInput(*rdune, observer, {}, &observer_steps.back(),
                          &empty_cands, &v5_obs);
    }
    replay->ApplyAction(a);
  }
  if (replay->IsTerminal() || replay->IsChanceNode() ||
      replay->CurrentPlayer() != observer ||
      replay->LegalActions() != state.LegalActions()) {
    return false;
  }
  observer_steps.emplace_back();
  ExtractFttStepInput(*dune, observer, {}, &observer_steps.back(),
                      &empty_cands, &v5_obs);

  const int64_t rope_cap = std::max<int64_t>(1, cfg.max_rope_len);
  const int64_t target_cap =
      std::min<int64_t>(rope_cap, std::max<int64_t>(64, cfg.temporal_window * 2));
  const size_t max_steps = static_cast<size_t>(target_cap);
  const size_t start_idx =
      (observer_steps.size() > max_steps)
          ? (observer_steps.size() - max_steps)
          : 0;
  const int64_t T = static_cast<int64_t>(observer_steps.size() - start_idx);
  if (T <= 0) {
    return false;
  }

  std::vector<const FttStepInput*> step_ptrs;
  step_ptrs.reserve(static_cast<size_t>(T));
  for (size_t i = start_idx; i < observer_steps.size(); ++i) {
    step_ptrs.push_back(&observer_steps[i]);
  }

  torch::NoGradGuard no_grad;
  const torch::ScalarType eff_dtype =
      (actor->final_norm && actor->final_norm->weight.defined() &&
       actor->final_norm->weight.scalar_type() == torch::kBFloat16)
          ? torch::kBFloat16
          : float_dtype;
  FttStagingBuffers staging;
  FttStepBatch step_batch =
      PackFttStepBatchToDevice(step_ptrs, device, eff_dtype, &staging);
  const auto i64_dev_opts =
      torch::TensorOptions().dtype(torch::kInt64).device(device);
  const auto f_dev_opts =
      torch::TensorOptions().dtype(eff_dtype).device(device);
  FttPackedCandidates empty_packed;
  empty_packed.action_id = torch::empty({0}, i64_dev_opts);
  empty_packed.card_id = torch::empty({0}, i64_dev_opts);
  empty_packed.space_id = torch::empty({0}, i64_dev_opts);
  empty_packed.sem_feats =
      torch::empty({0, dune_semantic::kSemanticFeatDim}, f_dev_opts);
  empty_packed.v5_ctx =
      torch::empty({0, dune_semantic::kV5CtxDim}, f_dev_opts);
  empty_packed.row_idx = torch::empty({0}, i64_dev_opts);
  empty_packed.field_idx = torch::empty({0}, i64_dev_opts);
  empty_packed.row_offsets =
      std::vector<int64_t>(static_cast<size_t>(T + 1), 0);
  torch::Tensor ep_ids = torch::ones({1, T}, i64_dev_opts);

  open_spiel::AutocastGuard autocast_guard(
      device.type(),
      device.is_cuda() && eff_dtype == torch::kBFloat16,
      /*clear_cache_on_exit=*/false);
  FttActorSequenceOutput out =
      actor->ForwardSequence(/*B=*/1, T, step_batch, empty_packed, ep_ids);
  if (!out.opponent_belief_logits.defined()) {
    return false;
  }
  torch::Tensor last_step =
      out.opponent_belief_logits.select(0, 0).select(0, T - 1)
          .to(torch::kCPU, torch::kFloat32)
          .contiguous();
  if (last_step.numel() != static_cast<int64_t>(out_logits->size())) {
    return false;
  }
  std::memcpy(out_logits->data(), last_step.data_ptr<float>(),
              out_logits->size() * sizeof(float));
  return true;
}

class DuneFttNNEvaluator : public open_spiel::algorithms::Evaluator {
 public:
  DuneFttNNEvaluator(const std::string& checkpoint_path, torch::Device device)
      : device_(device),
        float_dtype_(device.is_cuda() ? torch::kBFloat16 : torch::kFloat32) {
    LoadFttCheckpoint(checkpoint_path, &actor_, nullptr, nullptr, &cfg_,
                      device_);
    SPIEL_CHECK_TRUE(actor_ != nullptr);

    torch::NoGradGuard no_grad;
    for (auto& p : actor_->parameters()) {
      p.set_requires_grad(false);
    }
    actor_->eval();

    if (device_.is_cuda()) {
      float_dtype_ = torch::kBFloat16;
      actor_->ConvertWeightsForInference(torch::kBFloat16);
    } else {
      float_dtype_ = torch::kFloat32;
      actor_->PrepareInferenceCache(torch::kFloat32);
    }

    kv_cache_.Allocate(5, cfg_, device_, float_dtype_);
    const auto slot_opts =
        torch::TensorOptions().dtype(torch::kInt64).device(device_);
    for (int s = 0; s < 5; ++s) {
      slot_devs_[s] = torch::full({1}, static_cast<int64_t>(s), slot_opts);
    }
  }

  std::vector<double> Evaluate(const State& state) override {
    const int num_players = state.NumPlayers();
    const auto* dune =
        dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
    if (dune == nullptr) {
      return std::vector<double>(num_players, 0.0);
    }

    std::vector<double> values(num_players, 0.0);
    for (int p = 0; p < num_players; ++p) {
      const FttEvalResult res = EvaluateSingle(*dune, p, {});
      const double val = static_cast<double>(res.value);
      values[p] = val;
      DuneNNEvaluator::RecordLeafValue(val);
    }
    return values;
  }

  ActionsAndProbs Prior(const State& state) override {
    if (state.IsTerminal()) {
      return {};
    }
    const Player cur = state.CurrentPlayer();
    if (cur < 0 || cur >= state.NumPlayers()) {
      return {};
    }
    const auto* dune =
        dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
    if (dune == nullptr) {
      return {};
    }
    std::vector<Action> legal = state.LegalActions();
    if (legal.empty()) {
      return {};
    }
    const FttEvalResult res = EvaluateSingle(*dune, cur, legal);
    return BuildPolicy(legal, res.logits);
  }

  std::pair<ActionsAndProbs, std::vector<double>> PriorAndEvaluate(
      const State& state) override {
    const int num_players = state.NumPlayers();
    std::vector<double> values(num_players, 0.0);
    ActionsAndProbs policy;
    if (state.IsTerminal()) {
      return {policy, values};
    }
    const auto* dune =
        dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
    if (dune == nullptr) {
      return {policy, values};
    }

    const Player cur = state.CurrentPlayer();
    if (cur >= 0 && cur < num_players) {
      std::vector<Action> legal = state.LegalActions();
      const FttEvalResult res = EvaluateSingle(*dune, cur, legal);
      const double val = static_cast<double>(res.value);
      values[cur] = val;
      DuneNNEvaluator::RecordLeafValue(val);
      if (!legal.empty()) {
        policy = BuildPolicy(legal, res.logits);
      }
    }

    for (int p = 0; p < num_players; ++p) {
      if (p == cur) {
        continue;
      }
      const FttEvalResult res = EvaluateSingle(*dune, p, {});
      const double val = static_cast<double>(res.value);
      values[p] = val;
      DuneNNEvaluator::RecordLeafValue(val);
    }
    return {policy, values};
  }

  const FttConfig& Config() const { return cfg_; }

  void SetExternalFttHistory(
      Player observer,
      const std::vector<const State*>& past_observer_states,
      const State& anchor_state) {
    if (observer < 0 || observer >= 4) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    bool changed = false;
    if (PopulateExternalFttHistory(observer, past_observer_states, anchor_state,
                                   &external_histories_[observer], &changed) &&
        changed) {
      ResetSeatCacheLocked(observer);
    }
  }

  void ClearExternalFttHistory() {
    std::lock_guard<std::mutex> lock(mu_);
    for (int s = 0; s < 4; ++s) {
      external_histories_[s].Clear();
      ResetSeatCacheLocked(s);
    }
    last_primary_seat_ = kInvalidPlayer;
  }

  bool LastHistorySynced() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (last_primary_seat_ < 0 || last_primary_seat_ >= 4) {
      return false;
    }
    return seat_synced_valid_[last_primary_seat_];
  }

  int LastHistorySteps() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (last_primary_seat_ < 0 || last_primary_seat_ >= 4 ||
        !seat_synced_valid_[last_primary_seat_]) {
      return 0;
    }
    return seat_synced_steps_[last_primary_seat_] + 1;
  }

  bool PredictOpponentBeliefs(
      const State& state,
      Player observer,
      std::array<float, 3 * kFttOpponentBeliefDim>* out_logits) {
    std::lock_guard<std::mutex> lock(mu_);
    const ExternalFttHistory* ext =
        (observer >= 0 && observer < 4) ? &external_histories_[observer] : nullptr;
    return PredictFttOpponentBeliefsFromHistory(
        actor_, cfg_, device_, float_dtype_, state, observer, out_logits, ext);
  }

 private:
  static ActionsAndProbs BuildPolicy(const std::vector<Action>& legal,
                                     const std::vector<float>& logits) {
    std::vector<float> probs;
    FttLogitsToProbs(logits, &probs);
    ActionsAndProbs policy;
    policy.reserve(legal.size());
    const double uniform_p = 1.0 / static_cast<double>(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) {
      const double p = i < probs.size() ? static_cast<double>(probs[i])
                                        : uniform_p;
      policy.push_back({legal[i], p});
    }
    return policy;
  }

  void ResetSeatCacheLocked(int player) {
    if (player < 0 || player >= 4) {
      return;
    }
    kv_cache_.ResetSlots({static_cast<int64_t>(player)});
    seat_replay_states_[player].reset();
    seat_replay_histories_[player].clear();
    seat_synced_valid_[player] = false;
    seat_synced_steps_[player] = 0;
  }

  void SyncSeatKvHistoryLocked(const dune_imperium::DuneImperiumState& dune,
                               Player player) {
    const int seat = static_cast<int>(player);
    if (seat < 0 || seat >= 4) {
      return;
    }
    const bool is_primary = (!dune.IsChanceNode() && dune.CurrentPlayer() == player);
    if (is_primary) {
      last_primary_seat_ = player;
    }
    const std::vector<Action> target_hist = dune.History();
    const bool can_extend =
        seat_replay_states_[seat] != nullptr &&
        target_hist.size() >= seat_replay_histories_[seat].size() &&
        std::equal(seat_replay_histories_[seat].begin(),
                   seat_replay_histories_[seat].end(), target_hist.begin());
    if (!can_extend) {
      ResetSeatCacheLocked(seat);
      if (external_histories_[seat].MatchesTarget(player, target_hist)) {
        dune_semantic::CandidateActionData empty_cands;
        const std::vector<int64_t> empty_fields;
        for (const auto& ext_step : external_histories_[seat].observer_steps) {
          FttStepBatch step_batch = PackFttStepBatchToDevice(
              {&ext_step.step_input}, device_, float_dtype_, &staging_);
          FttPackedCandidates cands_dev = PackFttCandidatesToDevice(
              {&empty_cands}, {empty_fields}, device_, float_dtype_, &staging_);
          (void)actor_->ForwardStep(step_batch, cands_dev, kv_cache_,
                                    slot_devs_[seat], /*advance_pos=*/true);
          ++seat_synced_steps_[seat];
        }
        seat_replay_states_[seat] =
            external_histories_[seat].anchor_state->Clone();
        seat_replay_histories_[seat] = external_histories_[seat].anchor_history;
      } else {
        seat_replay_states_[seat] = dune.GetGame()->NewInitialState();
      }
    }

    FttStepInput step_buf;
    dune_semantic::CandidateActionData empty_cands;
    std::vector<float> v5_obs_buf;
    const std::vector<int64_t> empty_fields;

    for (size_t i = seat_replay_histories_[seat].size();
         i < target_hist.size(); ++i) {
      if (seat_replay_states_[seat]->IsTerminal() ||
          seat_replay_states_[seat]->CurrentPlayer() == kSimultaneousPlayerId) {
        ResetSeatCacheLocked(seat);
        return;
      }
      const Action a = target_hist[i];
      if (seat_replay_states_[seat]->IsChanceNode()) {
        const ActionsAndProbs outcomes =
            seat_replay_states_[seat]->ChanceOutcomes();
        const bool found = std::any_of(
            outcomes.begin(), outcomes.end(),
            [a](const auto& ap) { return ap.first == a; });
        if (!found) {
          ResetSeatCacheLocked(seat);
          return;
        }
        seat_replay_states_[seat]->ApplyAction(a);
      } else {
        const std::vector<Action> legal =
            seat_replay_states_[seat]->LegalActions();
        if (std::find(legal.begin(), legal.end(), a) == legal.end()) {
          ResetSeatCacheLocked(seat);
          return;
        }
        if (seat_replay_states_[seat]->CurrentPlayer() == player) {
          const auto* ds =
              dynamic_cast<const dune_imperium::DuneImperiumState*>(
                  seat_replay_states_[seat].get());
          if (ds == nullptr) {
            ResetSeatCacheLocked(seat);
            return;
          }
          ExtractFttStepInput(*ds, player, {}, &step_buf, &empty_cands,
                              &v5_obs_buf);
          FttStepBatch step_batch = PackFttStepBatchToDevice(
              {&step_buf}, device_, float_dtype_, &staging_);
          FttPackedCandidates cands_dev = PackFttCandidatesToDevice(
              {&empty_cands}, {empty_fields}, device_, float_dtype_, &staging_);
          (void)actor_->ForwardStep(step_batch, cands_dev, kv_cache_,
                                    slot_devs_[seat], /*advance_pos=*/true);
          ++seat_synced_steps_[seat];
        }
        seat_replay_states_[seat]->ApplyAction(a);
      }
      seat_replay_histories_[seat].push_back(a);
    }

    if (seat_replay_states_[seat] == nullptr ||
        seat_replay_states_[seat]->IsTerminal() ||
        seat_replay_states_[seat]->CurrentPlayer() != dune.CurrentPlayer() ||
        (!dune.IsChanceNode() &&
         (seat_replay_states_[seat]->IsChanceNode() ||
          seat_replay_states_[seat]->LegalActions() != dune.LegalActions()))) {
      ResetSeatCacheLocked(seat);
      return;
    }
    seat_synced_valid_[seat] = true;
  }

  FttEvalResult EvaluateSingle(const dune_imperium::DuneImperiumState& dune,
                               Player player,
                               const std::vector<Action>& legal_actions) {
    std::lock_guard<std::mutex> lock(mu_);
    torch::NoGradGuard no_grad;
    if (player >= 0 && player < 4) {
      SyncSeatKvHistoryLocked(dune, player);
      kv_cache_.CopySlots({static_cast<int64_t>(player)}, {4});
    } else {
      kv_cache_.ResetSlots({4});
    }

    FttStepInput step;
    dune_semantic::CandidateActionData cands;
    std::vector<float> v5_obs;
    ExtractFttStepInput(dune, player, legal_actions, &step, &cands, &v5_obs);

    std::vector<int64_t> field_indices(legal_actions.size());
    for (size_t k = 0; k < legal_actions.size(); ++k) {
      field_indices[k] = static_cast<int64_t>(
          MapActionToFieldIndex(dune, player, legal_actions[k], step));
    }

    FttStepBatch batch =
        PackFttStepBatchToDevice({&step}, device_, float_dtype_, &staging_);
    FttPackedCandidates cands_dev = PackFttCandidatesToDevice(
        {&cands}, {field_indices}, device_, float_dtype_, &staging_);
    FttActorStepOutput out = actor_->ForwardStep(
        batch, cands_dev, kv_cache_, slot_devs_[4], /*advance_pos=*/false);

    FttEvalResult res;
    torch::Tensor v_cpu = out.v_pub.to(torch::kCPU, torch::kFloat32).contiguous();
    res.value = v_cpu.numel() > 0 ? v_cpu.data_ptr<float>()[0] : 0.0f;

    if (out.cand_logits.defined() && out.cand_logits.numel() > 0) {
      torch::Tensor logits_cpu =
          out.cand_logits.to(torch::kCPU, torch::kFloat32).contiguous();
      const float* ptr = logits_cpu.data_ptr<float>();
      res.logits.assign(ptr, ptr + logits_cpu.numel());
    }
    return res;
  }

  std::shared_ptr<DuneFttActorImpl> actor_;
  FttConfig cfg_;
  torch::Device device_;
  torch::ScalarType float_dtype_;
  FttKvCache kv_cache_;
  std::array<torch::Tensor, 5> slot_devs_;
  std::array<std::unique_ptr<State>, 4> seat_replay_states_;
  std::array<std::vector<Action>, 4> seat_replay_histories_;
  std::array<ExternalFttHistory, 4> external_histories_;
  std::array<bool, 4> seat_synced_valid_{{false, false, false, false}};
  std::array<int, 4> seat_synced_steps_{{0, 0, 0, 0}};
  Player last_primary_seat_ = kInvalidPlayer;
  FttStagingBuffers staging_;
  mutable std::mutex mu_;
};

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_SEARCH_EVALUATOR_H_
