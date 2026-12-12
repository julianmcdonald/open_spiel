#include "dune_search_session_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace open_spiel {
namespace {

void InitEvaluatorPool(
    const std::shared_ptr<SharedDunePolicyValueNetImpl>& model,
    std::unique_ptr<std::shared_mutex>& mutex,
    std::vector<std::shared_ptr<BatchedEvaluator>>& coordinators,
    std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int num_evaluators,
    int target_batch_size,
    int max_inflight_worlds,
    const torch::Device& device,
    bool use_cuda_amp,
    dune_imperium::MarketAppendixMode detected_mode,
    bool enable_fast_greedy = false) {
  mutex = std::make_unique<std::shared_mutex>();
  coordinators.resize(num_evaluators);
  evaluators.resize(num_evaluators);
  const std::vector<int> warmup_sizes =
      dune_search_session_internal::BuildSessionWarmupSizes(target_batch_size,
                                                            max_inflight_worlds);
  for (int e = 0; e < num_evaluators; ++e) {
    coordinators[e] = std::make_shared<BatchedEvaluator>(
        model, target_batch_size, 1, device,
        mutex.get(), 10.0f, false, true, false,
        /*rollout_amp=*/use_cuda_amp, /*allow_tf32=*/use_cuda_amp);
    evaluators[e] = std::make_shared<BatchedNNEvaluator>(
        coordinators[e], 10.0f, detected_mode);
    evaluators[e]->SetFastGreedyEnabled(enable_fast_greedy);
    if (use_cuda_amp && std::getenv("DUNE_DISABLE_SESSION_GRAPH_WARMUP") == nullptr) {
      coordinators[e]->WarmupCudaGraphs(warmup_sizes);
    }
  }
}

dune_ftt::FttConfig InitFttEvaluatorPool(
    const std::string& checkpoint_path,
    std::shared_ptr<dune_ftt::DuneFttActorImpl>& out_actor,
    std::vector<std::shared_ptr<dune_ftt::FttRolloutSlotPool>>& slot_pools,
    std::vector<std::shared_ptr<dune_ftt::DuneFttBatchedEvaluator>>& coordinators,
    std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int num_evaluators,
    int target_batch_size,
    const torch::Device& device,
    bool use_cuda_amp) {
  dune_ftt::FttConfig ftt_cfg;
  dune_ftt::LoadFttCheckpoint(checkpoint_path, &out_actor, nullptr, nullptr,
                              &ftt_cfg, device);
  out_actor->eval();
  for (auto& p : out_actor->parameters()) {
    p.set_requires_grad(false);
  }
  slot_pools.resize(num_evaluators);
  coordinators.resize(num_evaluators);
  evaluators.resize(num_evaluators);
  const double ref_kv_units = 6.0 * 256.0 * 32.0;
  const double model_kv_units =
      std::max(1.0, static_cast<double>(ftt_cfg.num_layers) *
                        static_cast<double>(ftt_cfg.d_model) *
                        static_cast<double>(ftt_cfg.temporal_window));
  const double kv_scale = std::max(1.0, model_kv_units / ref_kv_units);
  const int base_groups =
      (num_evaluators == 1)
          ? 224
          : std::max(32, 256 / std::max(1, num_evaluators));
  int num_groups = use_cuda_amp
      ? std::max(16, static_cast<int>(std::lround(base_groups / kv_scale)))
      : 4;
  if (use_cuda_amp) {
    if (const char* env_groups = std::getenv("DUNE_FTT_ROLLOUT_GROUPS")) {
      const int parsed = std::atoi(env_groups);
      if (parsed > 0) {
        num_groups = std::clamp(parsed, 4, 256);
      }
    }
  }
  const int num_transient = use_cuda_amp ? 16 : 4;
  const int ftt_batch_size = std::clamp(target_batch_size, 1, 192);
  const bool enable_graphs =
      use_cuda_amp &&
      (std::getenv("DUNE_DISABLE_SESSION_GRAPH_WARMUP") == nullptr);
  for (int e = 0; e < num_evaluators; ++e) {
    slot_pools[e] = std::make_shared<dune_ftt::FttRolloutSlotPool>(
        num_groups, num_transient);
    coordinators[e] = std::make_shared<dune_ftt::DuneFttBatchedEvaluator>(
        out_actor, ftt_cfg, device, slot_pools[e]->TotalSlots(),
        ftt_batch_size, /*timeout_ms=*/1,
        /*rollout_amp=*/use_cuda_amp, /*allow_tf32=*/use_cuda_amp,
        enable_graphs);
    coordinators[e]->SetActiveGroupsPtr(slot_pools[e]->ActiveGroupsPtr());
    std::weak_ptr<dune_ftt::DuneFttBatchedEvaluator> weak_coord =
        coordinators[e];
    slot_pools[e]->SetOnReleaseCallback([weak_coord]() {
      if (auto c = weak_coord.lock()) {
        c->NotifyActiveGroupsChanged();
      }
    });
    evaluators[e] = std::make_shared<BatchedNNEvaluator>(
        coordinators[e], slot_pools[e], ftt_cfg.logit_cap);
  }
  return ftt_cfg;
}

}  // namespace

void DuneAdaptiveRolloutSession::Impl::ClearFttRootHistory() {
  ftt_root_replay_state.reset();
  ftt_root_replay_history.clear();
  ftt_root_warmed_player = kInvalidPlayer;
  ftt_root_warmed_valid = false;
  ftt_root_pre_steps = 0;
  ftt_root_warmed_steps = 0;
  for (const auto& pool : ftt_slot_pools) {
    if (pool) {
      pool->ClearRootSnapshot();
    }
  }
  for (const auto& pool : rollout_ftt_slot_pools) {
    if (pool) {
      pool->ClearRootSnapshot();
    }
  }
}

void DuneAdaptiveRolloutSession::Impl::ClearExternalFttHistory() {
  for (auto& ext : external_ftt_histories) {
    ext.Clear();
  }
  ClearFttRootHistory();
}

void DuneAdaptiveRolloutSession::Impl::SyncFttRootHistory(const State& state,
                                                         Player hero_player) {
  std::vector<std::pair<dune_ftt::DuneFttBatchedEvaluator*,
                        dune_ftt::FttRolloutSlotPool*>>
      targets;
  const size_t main_n =
      std::min(ftt_coordinators.size(), ftt_slot_pools.size());
  for (size_t i = 0; i < main_n; ++i) {
    if (ftt_coordinators[i] && ftt_slot_pools[i]) {
      targets.emplace_back(ftt_coordinators[i].get(), ftt_slot_pools[i].get());
    }
  }
  const size_t rollout_n = std::min(rollout_ftt_coordinators.size(),
                                    rollout_ftt_slot_pools.size());
  for (size_t i = 0; i < rollout_n; ++i) {
    if (rollout_ftt_coordinators[i] && rollout_ftt_slot_pools[i]) {
      targets.emplace_back(rollout_ftt_coordinators[i].get(),
                           rollout_ftt_slot_pools[i].get());
    }
  }
  if (targets.empty()) {
    return;
  }
  if (hero_player < 0 || hero_player >= 4 || state.IsTerminal() ||
      state.IsChanceNode()) {
    ClearFttRootHistory();
    return;
  }

  const std::vector<Action> target_hist = state.History();
  const bool can_extend =
      ftt_root_warmed_valid &&
      ftt_root_warmed_player == hero_player &&
      ftt_root_replay_state != nullptr &&
      target_hist.size() >= ftt_root_replay_history.size() &&
      std::equal(ftt_root_replay_history.begin(),
                 ftt_root_replay_history.end(),
                 target_hist.begin());

  if (can_extend && target_hist.size() == ftt_root_replay_history.size()) {
    bool all_valid = true;
    for (const auto& [coord, pool] : targets) {
      (void)coord;
      int64_t snap_len = -1;
      if (!pool->TryGetRootSnapshot(hero_player, &snap_len) ||
          snap_len != static_cast<int64_t>(target_hist.size())) {
        all_valid = false;
        break;
      }
    }
    if (all_valid && !ftt_root_replay_state->IsTerminal() &&
        !ftt_root_replay_state->IsChanceNode() &&
        ftt_root_replay_state->CurrentPlayer() == hero_player &&
        ftt_root_replay_state->LegalActions() == state.LegalActions()) {
      return;
    }
  }

  ftt_root_warmed_valid = false;
  for (const auto& [coord, pool] : targets) {
    pool->ClearRootSnapshot();
    if (!can_extend) {
      coord->ResetSlotSync(pool->RootPreSlot());
    }
  }

  dune_ftt::FttStepInput step_buf;
  dune_semantic::CandidateActionData empty_cands;
  std::vector<float> v5_obs_buf;
  const std::vector<int64_t> empty_fields;

  if (!can_extend) {
    ftt_root_pre_steps = 0;
    ftt_root_warmed_steps = 0;
    const auto& ext = external_ftt_histories[hero_player];
    if (ext.MatchesTarget(hero_player, target_hist)) {
      for (const auto& ext_step : ext.observer_steps) {
        for (const auto& [coord, pool] : targets) {
          const auto res = coord->EvaluateStepSync(
              pool->RootPreSlot(), ext_step.step_input, empty_cands, empty_fields,
              /*reset_slot_before_step=*/false, /*advance_pos=*/true,
              /*copy_from_slot=*/-1);
          if (!res.ok) {
            ClearFttRootHistory();
            return;
          }
        }
        ++ftt_root_pre_steps;
      }
      ftt_root_replay_state = ext.anchor_state->Clone();
      ftt_root_replay_history = ext.anchor_history;
      ftt_root_warmed_player = hero_player;
    } else {
      ftt_root_replay_state = state.GetGame()->NewInitialState();
      ftt_root_replay_history.clear();
      ftt_root_warmed_player = hero_player;
    }
  }

  for (size_t i = ftt_root_replay_history.size(); i < target_hist.size(); ++i) {
    if (ftt_root_replay_state->IsTerminal() ||
        ftt_root_replay_state->CurrentPlayer() == kSimultaneousPlayerId) {
      ClearFttRootHistory();
      return;
    }
    const Action a = target_hist[i];
    if (ftt_root_replay_state->IsChanceNode()) {
      const ActionsAndProbs outcomes =
          ftt_root_replay_state->ChanceOutcomes();
      const bool found = std::any_of(
          outcomes.begin(), outcomes.end(),
          [a](const auto& ap) { return ap.first == a; });
      if (!found) {
        ClearFttRootHistory();
        return;
      }
      ftt_root_replay_state->ApplyAction(a);
    } else {
      const std::vector<Action> legal = ftt_root_replay_state->LegalActions();
      if (std::find(legal.begin(), legal.end(), a) == legal.end()) {
        ClearFttRootHistory();
        return;
      }
      if (ftt_root_replay_state->CurrentPlayer() == hero_player) {
        const auto* ds = dynamic_cast<const dune_imperium::DuneImperiumState*>(
            ftt_root_replay_state.get());
        if (ds == nullptr) {
          ClearFttRootHistory();
          return;
        }
        dune_ftt::ExtractFttStepInput(*ds, hero_player, {}, &step_buf,
                                      &empty_cands, &v5_obs_buf);
        for (const auto& [coord, pool] : targets) {
          const auto res = coord->EvaluateStepSync(
              pool->RootPreSlot(), step_buf, empty_cands, empty_fields,
              /*reset_slot_before_step=*/false, /*advance_pos=*/true,
              /*copy_from_slot=*/-1);
          if (!res.ok) {
            ClearFttRootHistory();
            return;
          }
        }
        ++ftt_root_pre_steps;
      }
      ftt_root_replay_state->ApplyAction(a);
    }
    ftt_root_replay_history.push_back(a);
  }

  if (ftt_root_replay_state->IsTerminal() ||
      ftt_root_replay_state->IsChanceNode() ||
      ftt_root_replay_state->CurrentPlayer() != hero_player ||
      ftt_root_replay_state->LegalActions() != state.LegalActions()) {
    ClearFttRootHistory();
    return;
  }

  const auto* cur_ds =
      dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
  if (cur_ds == nullptr) {
    ClearFttRootHistory();
    return;
  }
  dune_ftt::ExtractFttStepInput(*cur_ds, hero_player, {}, &step_buf,
                                &empty_cands, &v5_obs_buf);
  for (const auto& [coord, pool] : targets) {
    const auto res = coord->EvaluateStepSync(
        pool->RootPostSlot(), step_buf, empty_cands, empty_fields,
        /*reset_slot_before_step=*/false, /*advance_pos=*/true,
        /*copy_from_slot=*/pool->RootPreSlot());
    if (!res.ok) {
      ClearFttRootHistory();
      return;
    }
    pool->SetRootSnapshot(hero_player, static_cast<int64_t>(target_hist.size()));
  }

  ftt_root_warmed_steps = ftt_root_pre_steps + 1;
  ftt_root_warmed_player = hero_player;
  ftt_root_warmed_valid = true;
}

DuneAdaptiveRolloutSession::DuneAdaptiveRolloutSession(
    const std::string& checkpoint_path,
    const std::string& device_str,
    int hidden_dim,
    int num_blocks,
    int reference_rollouts_per_action,
    int leader_rollouts,
    int target_batch_size,
    uint64_t seed,
    bool use_successive_halving,
    bool fixed_top5_candidates,
    int max_inflight_worlds,
    int num_evaluators,
    int top5_min_budget,
    bool all_buy_candidates,
    bool enable_fp8_trunk,
    bool search_v2)
    : checkpoint_path_(checkpoint_path),
      device_str_(device_str),
      hidden_dim_(hidden_dim),
      num_blocks_(num_blocks),
      reference_rollouts_per_action_(reference_rollouts_per_action),
      leader_rollouts_(leader_rollouts),
      target_batch_size_(target_batch_size),
      seed_(seed),
      use_successive_halving_(use_successive_halving),
      fixed_top5_candidates_(fixed_top5_candidates),
      max_inflight_worlds_(std::max(1, max_inflight_worlds)),
      num_evaluators_(std::max(1, num_evaluators)),
      top5_min_budget_(top5_min_budget),
      all_buy_candidates_(all_buy_candidates),
      enable_fp8_trunk_(enable_fp8_trunk),
      search_v2_(search_v2) {
  const char* env_fp8 = std::getenv("DUNE_ENABLE_FP8_TRUNK");
  if (env_fp8 != nullptr && (std::string(env_fp8) == "1" || std::string(env_fp8) == "true")) {
    enable_fp8_trunk_ = true;
  }
  if (std::getenv("DUNE_ENABLE_FAST_GREEDY") != nullptr &&
      std::getenv("DUNE_DISABLE_FAST_GREEDY") == nullptr) {
    enable_fast_greedy_ = true;
  }
  torch::Device device(torch::kCPU);
  if (device_str == "cuda" && torch::cuda::is_available()) {
    device = torch::Device(torch::kCUDA);
  } else if (device_str == "cpu") {
    device = torch::Device(torch::kCPU);
  } else {
    device = torch::Device(device_str);
  }

  impl_ = std::make_unique<Impl>(device);

  const bool use_cuda_amp = impl_->device.is_cuda();
  if (dune_ftt::IsFttCheckpoint(checkpoint_path_)) {
    dune_ftt::FttConfig ftt_cfg = InitFttEvaluatorPool(
        checkpoint_path_, impl_->ftt_actor, impl_->ftt_slot_pools,
        impl_->ftt_coordinators, impl_->evaluators, num_evaluators_,
        target_batch_size_, impl_->device, use_cuda_amp);
    hidden_dim_ = static_cast<int>(ftt_cfg.d_model);
    num_blocks_ = static_cast<int>(ftt_cfg.num_layers);
    rollout_num_blocks_ = num_blocks_;
    is_ftt_ = true;
    rollout_is_ftt_ = true;
  } else {
    auto loaded = dune_search_session_internal::LoadDuneCheckpointNet(
        checkpoint_path_, impl_->device,
        dune_imperium::kFullPublicInformationStateSize,
        dune_imperium::kNumDistinctPlayerActions,
        hidden_dim_, num_blocks_,
        /*freeze_params=*/true, use_cuda_amp, enable_fp8_trunk_);
    hidden_dim_ = loaded.hidden_dim;
    num_blocks_ = loaded.num_blocks;
    if (loaded.has_json_num_blocks) {
      rollout_num_blocks_ = num_blocks_;
    }
    impl_->model = std::move(loaded.model);

    InitEvaluatorPool(impl_->model, impl_->mutex, impl_->coordinators,
                      impl_->evaluators, num_evaluators_, target_batch_size_,
                      max_inflight_worlds_, impl_->device, use_cuda_amp,
                      loaded.detected_mode, enable_fast_greedy_);
    is_ftt_ = false;
    rollout_is_ftt_ = false;
  }

  ResetSession("initialization");
}

DuneAdaptiveRolloutSession::~DuneAdaptiveRolloutSession() = default;

void DuneAdaptiveRolloutSession::set_superhuman_mode(bool val) {
  superhuman_mode_ = val;
  if (val) {
    full_search_ = true;
    search_v2_ = false;
    win_speed_tiebreak_eps_ = 0.05;
    ceiling_aware_margin_ = true;
    unbiased_stage2_gate_ = true;
    all_buy_candidates_ = true;
    fixed_top5_candidates_ = true;
    use_event_keyed_crn_ = true;
    rescue_optional_abilities_ = false;
    if (impl_ && impl_->device.is_cuda() && !cuda_superhuman_priors_initialized_) {
      dune_search_session_internal::InitCudaSuperhumanPriors(
          ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
          cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
          rollout_is_ftt_, num_evaluators_);
    }
  } else if (!search_v2_) {
    ms_per_rollout_by_round_ = {{20.2, 18.5, 17.3, 15.2, 13.4, 10.6, 8.5, 6.1, 4.3, 3.2, 2.5, 2.0}};
    cuda_superhuman_priors_initialized_ = false;
  }
  if (!val) {
    rescue_optional_abilities_ = false;
  }
}

void DuneAdaptiveRolloutSession::ApplySessionConfig(
    const DuneSearchSessionConfig& cfg) {
  const bool was_superhuman_mode = superhuman_mode_;
  superhuman_mode_ = cfg.superhuman_mode;
  full_search_ = cfg.superhuman_mode ? true : cfg.full_search;
  set_search_v2(cfg.superhuman_mode ? false : cfg.search_v2);
  set_enable_fp8_trunk(cfg.enable_fp8_trunk);
  set_enable_fast_greedy(cfg.enable_fast_greedy);
  enable_three_arm_stage2_ = cfg.enable_three_arm_stage2;
  three_arm_max_s1_gap_ = std::max(0.0, cfg.three_arm_max_s1_gap);
  three_arm_prune_se_ = std::max(0.0, cfg.three_arm_prune_se);
  stage2_early_stop_min_worlds_ = std::max(2, cfg.stage2_early_stop_min_worlds);
  min_override_margin_ = std::max(0.0, cfg.min_override_margin);
  min_override_t_stat_ = std::max(0.0, cfg.min_override_t_stat);
  stage1_futility_stop_margin_ = cfg.stage1_futility_stop_margin;
  stage1_futility_min_worlds_ = std::max(2, cfg.stage1_futility_min_worlds);
  gumbel_q_scale_ = std::max(0.0, cfg.gumbel_q_scale);
  max_agent_decision_ms_ = std::max(1000.0, cfg.max_agent_decision_ms);
  max_other_decision_ms_ = std::max(1000.0, cfg.max_other_decision_ms);
  max_leader_decision_ms_ = std::max(1000.0, cfg.max_leader_decision_ms);
  stage1_max_ref_rollouts_ = std::max(16, cfg.stage1_max_ref_rollouts);
  stage1_top_k_ = std::max(2, cfg.stage1_top_k);
  stage1_budget_frac_ = std::clamp(cfg.stage1_budget_frac, 0.20, 0.75);
  use_weighted_rem_budget_ = cfg.use_weighted_rem_budget;
  enable_reveal_turn_lookahead_ = cfg.enable_reveal_turn_lookahead;
  close_root_time_ext_factor_ = std::clamp(cfg.close_root_time_ext_factor, 1.0, 2.0);
  close_root_s1_gap_ = std::max(0.0, cfg.close_root_s1_gap);
  hybrid_v_next_alpha_agent_early_ = std::clamp(cfg.hybrid_v_next_alpha_agent_early, 0.0, 1.0);
  hybrid_v_next_alpha_agent_late_ = std::clamp(cfg.hybrid_v_next_alpha_agent_late, 0.0, 1.0);
  hybrid_v_next_alpha_combat_ = std::clamp(cfg.hybrid_v_next_alpha_combat, 0.0, 1.0);
  hybrid_v_next_alpha_combat_early_ =
      (cfg.hybrid_v_next_alpha_combat_early < 0.0)
          ? -1.0
          : std::clamp(cfg.hybrid_v_next_alpha_combat_early, 0.0, 1.0);
  high_cert_override_margin_ = std::max(0.0, cfg.high_cert_override_margin);
  high_cert_override_t_stat_ = std::max(0.0, cfg.high_cert_override_t_stat);
  high_cert_combat_only_ = cfg.high_cert_combat_only;
  if (cfg.superhuman_mode) {
    superhuman_mode_ = true;
    if (!was_superhuman_mode) {
      cuda_superhuman_priors_initialized_ = false;
    }
    if (impl_ && impl_->device.is_cuda() && !cuda_superhuman_priors_initialized_) {
      dune_search_session_internal::InitCudaSuperhumanPriors(
          ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
          cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
          rollout_is_ftt_, num_evaluators_);
    }
  } else if (!search_v2_ && was_superhuman_mode) {
    ms_per_rollout_by_round_ = {{20.2, 18.5, 17.3, 15.2, 13.4, 10.6, 8.5, 6.1, 4.3, 3.2, 2.5, 2.0}};
    cuda_superhuman_priors_initialized_ = false;
  }
  unbiased_stage2_gate_ = cfg.unbiased_stage2_gate;
  fixed_top5_candidates_ = cfg.fixed_top5_candidates;
  all_buy_candidates_ = cfg.all_buy_candidates;
  use_event_keyed_crn_ = cfg.use_event_keyed_crn;
  ceiling_aware_margin_ = cfg.ceiling_aware_margin;
  win_speed_tiebreak_eps_ = std::max(0.0, cfg.win_speed_tiebreak_eps);
  kl_policy_tau_ = std::max(0.0, cfg.kl_policy_tau);
  reserve_ms_ = std::max(0.0, cfg.reserve_ms);
  prior_log_ratio_weight_ = std::max(0.0, cfg.prior_log_ratio_weight);
  stage1_high_conf_prior_skip_ = std::max(0.0, cfg.stage1_high_conf_prior_skip);

  enable_macro_space_candidates_ = cfg.enable_macro_space_candidates;
  macro_space_min_round_ = cfg.macro_space_min_round;
  macro_space_collision_only_ = cfg.macro_space_collision_only;
  enable_endgame_ply2_ = cfg.enable_endgame_ply2;
  endgame_ply2_stage2_only_ = cfg.endgame_ply2_stage2_only;
  endgame_ply2_worlds_ = cfg.endgame_ply2_worlds;
  endgame_ply2_margin_ = cfg.endgame_ply2_margin;
  enable_intrigue_belief_ = cfg.enable_intrigue_belief;
  intrigue_belief_age_combat_slope_ = cfg.intrigue_belief_age_combat_slope;
  intrigue_belief_age_endgame_slope_ = cfg.intrigue_belief_age_endgame_slope;
  intrigue_belief_close_pass_combat_penalty_ = cfg.intrigue_belief_close_pass_combat_penalty;
  enable_learned_opponent_belief_ = cfg.enable_learned_opponent_belief;
  learned_belief_sir_candidates_ = std::max(1, cfg.learned_belief_sir_candidates);
  learned_belief_temperature_ = std::max(0.05, cfg.learned_belief_temperature);
  learned_belief_min_round_ = std::max(1, cfg.learned_belief_min_round);
  learned_belief_on_purchases_ = cfg.learned_belief_on_purchases;
  enable_endgame_subgame_resolve_ = cfg.enable_endgame_subgame_resolve;
  endgame_subgame_min_round_ = std::max(1, cfg.endgame_subgame_min_round);
  endgame_subgame_min_vp_ = std::max(1, cfg.endgame_subgame_min_vp);
  endgame_subgame_worlds_ = std::max(1, cfg.endgame_subgame_worlds);
  endgame_subgame_iterations_ = std::max(1, cfg.endgame_subgame_iterations);
  endgame_subgame_pkl_lambda_ = std::max(1e-3, cfg.endgame_subgame_pkl_lambda);
  endgame_subgame_min_margin_ = cfg.endgame_subgame_min_margin;
  rescue_optional_abilities_ = cfg.rescue_optional_abilities;
  if (!cfg.rollout_checkpoint.empty()) {
    set_rollout_checkpoint(cfg.rollout_checkpoint);
  }
}

DuneSearchSessionConfig DuneAdaptiveRolloutSession::GetSessionConfig() const {
  DuneSearchSessionConfig cfg;
  cfg.superhuman_mode = superhuman_mode_;
  cfg.full_search = full_search_;
  cfg.search_v2 = search_v2_;
  cfg.unbiased_stage2_gate = unbiased_stage2_gate_;
  cfg.fixed_top5_candidates = fixed_top5_candidates_;
  cfg.all_buy_candidates = all_buy_candidates_;
  cfg.use_event_keyed_crn = use_event_keyed_crn_;
  cfg.ceiling_aware_margin = ceiling_aware_margin_;
  cfg.win_speed_tiebreak_eps = win_speed_tiebreak_eps_;
  cfg.kl_policy_tau = kl_policy_tau_;
  cfg.reserve_ms = reserve_ms_;
  cfg.prior_log_ratio_weight = prior_log_ratio_weight_;
  cfg.stage1_high_conf_prior_skip = stage1_high_conf_prior_skip_;

  cfg.enable_macro_space_candidates = enable_macro_space_candidates_;
  cfg.macro_space_min_round = macro_space_min_round_;
  cfg.macro_space_collision_only = macro_space_collision_only_;
  cfg.enable_endgame_ply2 = enable_endgame_ply2_;
  cfg.endgame_ply2_stage2_only = endgame_ply2_stage2_only_;
  cfg.endgame_ply2_worlds = endgame_ply2_worlds_;
  cfg.endgame_ply2_margin = endgame_ply2_margin_;
  cfg.enable_intrigue_belief = enable_intrigue_belief_;
  cfg.intrigue_belief_age_combat_slope = intrigue_belief_age_combat_slope_;
  cfg.intrigue_belief_age_endgame_slope = intrigue_belief_age_endgame_slope_;
  cfg.intrigue_belief_close_pass_combat_penalty = intrigue_belief_close_pass_combat_penalty_;
  cfg.enable_learned_opponent_belief = enable_learned_opponent_belief_;
  cfg.learned_belief_sir_candidates = learned_belief_sir_candidates_;
  cfg.learned_belief_temperature = learned_belief_temperature_;
  cfg.learned_belief_min_round = learned_belief_min_round_;
  cfg.learned_belief_on_purchases = learned_belief_on_purchases_;
  cfg.enable_endgame_subgame_resolve = enable_endgame_subgame_resolve_;
  cfg.endgame_subgame_min_round = endgame_subgame_min_round_;
  cfg.endgame_subgame_min_vp = endgame_subgame_min_vp_;
  cfg.endgame_subgame_worlds = endgame_subgame_worlds_;
  cfg.endgame_subgame_iterations = endgame_subgame_iterations_;
  cfg.endgame_subgame_pkl_lambda = endgame_subgame_pkl_lambda_;
  cfg.endgame_subgame_min_margin = endgame_subgame_min_margin_;
  cfg.rescue_optional_abilities = rescue_optional_abilities_;
  cfg.enable_fp8_trunk = enable_fp8_trunk_;
  cfg.enable_fast_greedy = enable_fast_greedy_;
  cfg.enable_three_arm_stage2 = enable_three_arm_stage2_;
  cfg.three_arm_max_s1_gap = three_arm_max_s1_gap_;
  cfg.three_arm_prune_se = three_arm_prune_se_;
  cfg.stage2_early_stop_min_worlds = stage2_early_stop_min_worlds_;
  cfg.min_override_margin = min_override_margin_;
  cfg.min_override_t_stat = min_override_t_stat_;
  cfg.stage1_futility_stop_margin = stage1_futility_stop_margin_;
  cfg.stage1_futility_min_worlds = stage1_futility_min_worlds_;
  cfg.gumbel_q_scale = gumbel_q_scale_;
  cfg.max_agent_decision_ms = max_agent_decision_ms_;
  cfg.max_other_decision_ms = max_other_decision_ms_;
  cfg.max_leader_decision_ms = max_leader_decision_ms_;
  cfg.stage1_max_ref_rollouts = stage1_max_ref_rollouts_;
  cfg.stage1_top_k = stage1_top_k_;
  cfg.stage1_budget_frac = stage1_budget_frac_;
  cfg.use_weighted_rem_budget = use_weighted_rem_budget_;
  cfg.enable_reveal_turn_lookahead = enable_reveal_turn_lookahead_;
  cfg.close_root_time_ext_factor = close_root_time_ext_factor_;
  cfg.close_root_s1_gap = close_root_s1_gap_;
  cfg.hybrid_v_next_alpha_agent_early = hybrid_v_next_alpha_agent_early_;
  cfg.hybrid_v_next_alpha_agent_late = hybrid_v_next_alpha_agent_late_;
  cfg.hybrid_v_next_alpha_combat = hybrid_v_next_alpha_combat_;
  cfg.hybrid_v_next_alpha_combat_early = hybrid_v_next_alpha_combat_early_;
  cfg.high_cert_override_margin = high_cert_override_margin_;
  cfg.high_cert_override_t_stat = high_cert_override_t_stat_;
  cfg.high_cert_combat_only = high_cert_combat_only_;
  cfg.rollout_checkpoint = rollout_checkpoint_path_;
  return cfg;
}

void DuneAdaptiveRolloutSession::set_enable_fast_greedy(bool val) {
  enable_fast_greedy_ = val;
  if (!impl_) return;
  for (auto& ev : impl_->evaluators) {
    if (ev) ev->SetFastGreedyEnabled(val);
  }
  for (auto& ev : impl_->rollout_evaluators) {
    if (ev) ev->SetFastGreedyEnabled(val);
  }
}

void DuneAdaptiveRolloutSession::set_enable_fp8_trunk(bool val) {
  if (enable_fp8_trunk_ == val) return;
  enable_fp8_trunk_ = val;
  cuda_superhuman_priors_initialized_ = false;
  if (!impl_ || !impl_->device.is_cuda()) return;
  const std::vector<int> warmup_sizes =
      dune_search_session_internal::BuildSessionWarmupSizes(target_batch_size_,
                                                            max_inflight_worlds_);
  for (auto& coord : impl_->coordinators) {
    if (coord) {
      coord->SetEnableFp8Trunk(val);
      if (std::getenv("DUNE_DISABLE_SESSION_GRAPH_WARMUP") == nullptr) {
        coord->WarmupCudaGraphs(warmup_sizes);
      }
    }
  }
  for (auto& coord : impl_->rollout_coordinators) {
    if (coord) {
      coord->SetEnableFp8Trunk(val);
      if (std::getenv("DUNE_DISABLE_SESSION_GRAPH_WARMUP") == nullptr) {
        coord->WarmupCudaGraphs(warmup_sizes);
      }
    }
  }
  if (superhuman_mode_) {
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
        cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
        rollout_is_ftt_, num_evaluators_);
  }
}

const std::vector<std::shared_ptr<BatchedNNEvaluator>>&
DuneAdaptiveRolloutSession::ActiveRolloutEvaluators() const {
  return (impl_->rollout_evaluators.empty()) ? impl_->evaluators
                                             : impl_->rollout_evaluators;
}

void DuneAdaptiveRolloutSession::set_rollout_checkpoint(const std::string& path) {
  if (impl_) {
    impl_->ClearFttRootHistory();
    impl_->rollout_evaluators.clear();
    impl_->rollout_coordinators.clear();
    impl_->rollout_ftt_coordinators.clear();
    impl_->rollout_ftt_slot_pools.clear();
    impl_->rollout_model.reset();
    impl_->rollout_ftt_actor.reset();
    impl_->rollout_mutex.reset();
  }
  if (path.empty() || path == checkpoint_path_) {
    rollout_checkpoint_path_ = "";
    rollout_num_blocks_ = num_blocks_;
    rollout_is_ftt_ = is_ftt_;
    cuda_superhuman_priors_initialized_ = false;
    if (superhuman_mode_ && impl_ && impl_->device.is_cuda()) {
      dune_search_session_internal::InitCudaSuperhumanPriors(
          ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
          cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
          rollout_is_ftt_, num_evaluators_);
    }
    return;
  }

  const bool use_cuda_amp = impl_->device.is_cuda();
  if (dune_ftt::IsFttCheckpoint(path)) {
    dune_ftt::FttConfig ftt_cfg = InitFttEvaluatorPool(
        path, impl_->rollout_ftt_actor, impl_->rollout_ftt_slot_pools,
        impl_->rollout_ftt_coordinators, impl_->rollout_evaluators,
        num_evaluators_, target_batch_size_, impl_->device, use_cuda_amp);
    rollout_is_ftt_ = true;
    rollout_num_blocks_ = static_cast<int>(ftt_cfg.num_layers);
  } else {
    auto loaded = dune_search_session_internal::LoadDuneCheckpointNet(
        path, impl_->device,
        dune_imperium::kFullPublicInformationStateSize,
        dune_imperium::kNumDistinctPlayerActions,
        hidden_dim_, num_blocks_,
        /*freeze_params=*/true, use_cuda_amp, enable_fp8_trunk_);
    impl_->rollout_model = std::move(loaded.model);

    InitEvaluatorPool(impl_->rollout_model, impl_->rollout_mutex,
                      impl_->rollout_coordinators, impl_->rollout_evaluators,
                      num_evaluators_, target_batch_size_, max_inflight_worlds_,
                      impl_->device, use_cuda_amp, loaded.detected_mode,
                      enable_fast_greedy_);
    rollout_is_ftt_ = false;
    rollout_num_blocks_ = loaded.num_blocks;
  }

  rollout_checkpoint_path_ = path;
  cuda_superhuman_priors_initialized_ = false;
  if (superhuman_mode_ && impl_ && impl_->device.is_cuda()) {
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
        cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
        rollout_is_ftt_, num_evaluators_);
  }
}

PolicyPriorDetails DuneAdaptiveRolloutSession::PriorWithDetails(const State& state) const {
  if (!impl_ || impl_->evaluators.empty() || !impl_->evaluators.front() || state.IsTerminal()) {
    return {false, {}, {}, 0.0f};
  }
  if (state.IsChanceNode()) {
    PolicyPriorDetails details;
    auto outcomes = state.ChanceOutcomes();
    details.actions.reserve(outcomes.size());
    details.probabilities.reserve(outcomes.size());
    for (const auto& [action, prob] : outcomes) {
      details.actions.push_back(action);
      details.probabilities.push_back(static_cast<float>(prob));
    }
    details.ok = !details.actions.empty();
    details.value = 0.0f;
    return details;
  }
  if (is_ftt_ && !state.IsChanceNode()) {
    impl_->SyncFttRootHistory(state, state.CurrentPlayer());
  }
  open_spiel::CompactEvalResult res = impl_->evaluators.front()->PriorWithDetails(state);
  if (res.ok && !res.actions.empty() &&
      res.actions.size() == res.probabilities.size()) {
    const auto* dune =
        dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
    if (dune != nullptr) {
      const auto remap = dune_imperium::ComputeDominatedCombatCommitRemap(
          *dune, state.CurrentPlayer(), res.actions);
      if (!remap.empty()) {
        std::unordered_map<Action, size_t> action_to_idx;
        action_to_idx.reserve(res.actions.size());
        for (size_t i = 0; i < res.actions.size(); ++i) {
          action_to_idx.emplace(res.actions[i], i);
        }
        for (size_t i = 0; i < res.actions.size(); ++i) {
          auto r_it = remap.find(res.actions[i]);
          if (r_it != remap.end()) {
            auto dst_it = action_to_idx.find(r_it->second);
            if (dst_it != action_to_idx.end()) {
              res.probabilities[dst_it->second] += res.probabilities[i];
              res.probabilities[i] = 0.0f;
            }
          }
        }
      }
    }
  }
  return {res.ok, std::move(res.actions), std::move(res.probabilities), res.value};
}

void DuneAdaptiveRolloutSession::ClearPonderCache() {
  if (impl_) {
    impl_->ponder_cache.clear();
  }
}

size_t DuneAdaptiveRolloutSession::ponder_cache_size() const {
  return impl_ ? impl_->ponder_cache.size() : 0;
}

void DuneAdaptiveRolloutSession::DiscardPendingAction() {
  last_search_state_.reset();
  has_pending_commit_ = false;
}

void DuneAdaptiveRolloutSession::SetExternalFttHistory(
    Player observer,
    const std::vector<const State*>& past_observer_states,
    const State& anchor_state) {
  if (!impl_ || observer < 0 || observer >= 4) {
    return;
  }
  bool changed = false;
  if (dune_ftt::PopulateExternalFttHistory(
          observer, past_observer_states, anchor_state,
          &impl_->external_ftt_histories[observer], &changed) &&
      changed && impl_->ftt_root_warmed_player == observer) {
    impl_->ClearFttRootHistory();
  }
}

void DuneAdaptiveRolloutSession::ClearExternalFttHistory() {
  if (impl_) {
    impl_->ClearExternalFttHistory();
  }
}

bool DuneAdaptiveRolloutSession::ftt_root_history_synced() const {
  return impl_ && impl_->ftt_root_warmed_valid;
}

int DuneAdaptiveRolloutSession::ftt_root_history_steps() const {
  if (!impl_ || !impl_->ftt_root_warmed_valid) {
    return 0;
  }
  return impl_->ftt_root_warmed_steps;
}

void DuneAdaptiveRolloutSession::ResetSession(const std::string& reason) {
  if (impl_) {
    impl_->tree.Reset();
    impl_->ponder_cache.clear();
    impl_->ClearExternalFttHistory();
  }
  has_active_session_ = false;
  has_pending_commit_ = false;
  last_search_state_.reset();
  last_player_ = kInvalidPlayer;
  last_round_ = -1;
  last_hand_ = 0;
  last_intrigues_ = 0;
  last_history_.clear();
  session_new_simulations_completed_ = 0;
  session_elapsed_time_ms_ = 0.0;
  turn_elapsed_search_time_ms_ = 0.0;
  pending_macro_space_hint_ = kInvalidAction;
  if (!search_v2_) {
    if (!superhuman_mode_ || !impl_ || !impl_->device.is_cuda()) {
      ms_per_rollout_by_round_ = {{20.2, 18.5, 17.3, 15.2, 13.4, 10.6, 8.5, 6.1, 4.3, 3.2, 2.5, 2.0}};
      cuda_superhuman_priors_initialized_ = false;
    } else if (!cuda_superhuman_priors_initialized_) {
      dune_search_session_internal::InitCudaSuperhumanPriors(
          ms_per_rollout_by_round_, ms_per_rollout_ema_, rollout_num_blocks_,
          cuda_superhuman_priors_initialized_, enable_fp8_trunk_,
          rollout_is_ftt_, num_evaluators_);
    }
  } else if (!search_v2_round_priors_initialized_) {
    ms_per_rollout_by_round_ = {{15.0, 11.8, 11.1, 8.9, 8.0, 6.5, 5.4, 3.5, 2.5, 2.5, 2.5, 2.5}};
    ms_per_rollout_ema_ = 11.8;
    search_v2_round_priors_initialized_ = true;
  }
  cached_joint_followups_.clear();
  cached_joint_followup_round_ = -1;
  cached_joint_followup_player_ = kInvalidPlayer;
  cached_macro_followups_.clear();
  cached_macro_followup_round_ = -1;
  cached_macro_followup_player_ = kInvalidPlayer;
}

}  // namespace open_spiel
