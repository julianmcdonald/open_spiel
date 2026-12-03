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

    kv_cache_.Allocate(1, cfg_, device_, float_dtype_);
    zero_slot_dev_ = torch::zeros(
        {1}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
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

  FttEvalResult EvaluateSingle(const dune_imperium::DuneImperiumState& dune,
                               Player player,
                               const std::vector<Action>& legal_actions) {
    std::lock_guard<std::mutex> lock(mu_);
    torch::NoGradGuard no_grad;
    kv_cache_.ResetAll();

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
        batch, cands_dev, kv_cache_, zero_slot_dev_, /*advance_pos=*/false);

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
  torch::Tensor zero_slot_dev_;
  FttStagingBuffers staging_;
  std::mutex mu_;
};

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_SEARCH_EVALUATOR_H_
