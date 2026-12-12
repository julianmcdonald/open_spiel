#include "dune_search_session_internal.h"

#include <algorithm>
#include <chrono>

#include "dune_endgame_subgame_resolver.h"
#include "dune_seed_utils.h"

namespace open_spiel {
namespace {

bool IsAgentPrimaryJointState(
    const State& state,
    const dune_imperium::DuneImperiumState& dune_state,
    Player p,
    const std::vector<Action>& legal) {
  if (dune_state.phase() != dune_imperium::GamePhase::kAgentTurns ||
      dune_state.IsPlayerInRevealTurn(p)) {
    return false;
  }
  for (Action a1 : legal) {
    if (dune_imperium::IsConvertSpecimenAction(a1)) continue;
    auto s1 = state.Clone();
    s1->ApplyAction(a1);
    if (!s1->IsTerminal() && !s1->IsChanceNode() && s1->CurrentPlayer() == p) {
      const auto l2 = s1->LegalActions();
      if (!l2.empty() &&
          (std::all_of(l2.begin(), l2.end(), [](Action a) {
             return dune_imperium::IsBoardSpaceAction(a);
           }) ||
           std::all_of(l2.begin(), l2.end(), [](Action a) {
             return dune_imperium::IsGraftSelectionAction(a);
           }))) {
        return true;
      }
    }
  }
  return false;
}

bool HasSubstantiveCombatChoice(const std::vector<Action>& legal) {
  int substantive = 0;
  for (Action a : legal) {
    if (a == dune_imperium::kActionFamilyAtomics ||
        a == dune_imperium::kActionLeaderPeekPaul ||
        dune_imperium::IsConvertSpecimenAction(a)) {
      continue;
    }
    if (++substantive >= 2) return true;
  }
  return false;
}

bool ShouldSearchAdaptiveState(
    const State& state,
    const dune_imperium::DuneImperiumState& dune_state,
    Player p,
    const std::vector<Action>& legal,
    const ActionsAndProbs& raw_prior,
    Action raw_action,
    const dune_imperium::TurnSearchTree& tree,
    bool search_v2,
    bool full_search,
    bool superhuman_mode,
    bool is_agent_primary_joint,
    bool enable_macro_space_candidates,
    bool is_board_space_step,
    Action forced_include_action,
    double remaining_time_ms,
    double available_after_reserve_ms,
    bool allow_combat_commit_step_down = false) {
  bool should_search = false;
  if (search_v2) {
    if (is_agent_primary_joint) {
      should_search = true;
    } else if (dune_imperium::IsPurchaseDecisionState(state)) {
      bool has_buy = false;
      for (Action a : legal) {
        if (dune_imperium::IsCardOrTechAcquisitionAction(a) ||
            a == dune_imperium::kActionTleilaxuAcquire0) {
          has_buy = true;
          break;
        }
      }
      if (has_buy || dune_imperium::IsHighStakesStrategicState(state, p)) {
        should_search = true;
      }
    } else if (dune_imperium::IsHighStakesStrategicState(state, p)) {
      should_search = true;
    } else if (state.CurrentPlayer() == p && legal.size() >= 2) {
      if (remaining_time_ms < 0.0 || available_after_reserve_ms >= 900.0) {
        if (dune_state.phase() == dune_imperium::GamePhase::kCombat) {
          should_search = HasSubstantiveCombatChoice(legal);
        } else if (dune_imperium::IsFullStrategicState(state, p, raw_prior,
                                                       0.025)) {
          should_search = true;
        } else if (dune_state.phase() == dune_imperium::GamePhase::kAgentTurns &&
                   !dune_state.IsPlayerInRevealTurn(p)) {
          const bool has_tree_reuse = tree.HasConfirmedSubtree(raw_action, 16);
          int non_spec = 0;
          for (Action a : legal) {
            if (!dune_imperium::IsConvertSpecimenAction(a)) ++non_spec;
          }
          if (!has_tree_reuse && non_spec >= 2) {
            should_search = true;
          }
        }
      }
    }
    if (!is_agent_primary_joint && remaining_time_ms >= 0.0 &&
        available_after_reserve_ms < 320.0) {
      should_search = false;
    }
  } else {
    should_search = dune_imperium::IsHighStakesStrategicState(state, p);
    const bool blitz_high_stakes_only =
        superhuman_mode && remaining_time_ms >= 0.0 &&
        available_after_reserve_ms <= 4500.0;
    if (full_search && !should_search && state.CurrentPlayer() == p &&
        legal.size() >= 2) {
      if (dune_state.phase() == dune_imperium::GamePhase::kCombat) {
        should_search = HasSubstantiveCombatChoice(legal);
      } else if (dune_imperium::IsPurchaseDecisionState(state)) {
        should_search = true;
      } else if (!blitz_high_stakes_only) {
        bool has_end_or_reveal = false;
        for (Action a : legal) {
          if (a == dune_imperium::kActionEndTurn ||
              a == dune_imperium::kActionReveal) {
            has_end_or_reveal = true;
            break;
          }
        }
        const bool has_tree_reuse = tree.HasConfirmedSubtree(raw_action, 16);
        if (!has_end_or_reveal && !has_tree_reuse) {
          should_search = true;
        } else if (has_end_or_reveal &&
                   dune_imperium::IsFullStrategicState(state, p, raw_prior,
                                                       0.020)) {
          should_search = true;
        }
      }
      if (!should_search && !blitz_high_stakes_only &&
          allow_combat_commit_step_down &&
          dune_imperium::IsCombatCommitState(legal) &&
          dune_imperium::IsCombatCommitAction(raw_action) &&
          ((raw_action - dune_imperium::kActionCombatCommit0) % 13) >= 1 &&
          std::find(legal.begin(), legal.end(), raw_action - 1) != legal.end()) {
        should_search = true;
      }
    }
    if (enable_macro_space_candidates && is_board_space_step &&
        forced_include_action != kInvalidAction &&
        forced_include_action != raw_action) {
      should_search = true;
    }
  }
  return should_search;
}

void PlanV2SearchBudget(
    const State& state,
    const dune_imperium::DuneImperiumState& dune_state,
    Player p,
    const ActionsAndProbs& raw_prior,
    Action raw_action,
    bool is_agent_primary_joint,
    bool is_agent_turn_phase,
    double available_after_reserve_ms,
    double remaining_time_ms,
    double round_ms_est,
    double stage1_high_conf_prior_skip,
    const dune_imperium::SearchV2TuningConfig& search_v2_tuning,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    std::vector<dune_imperium::JointAgentCandidate>& joint_cands,
    DuneSearchResult& result,
    double& target_ms,
    int& ref_rollouts) {
  BatchedNNEvaluator* prior_eval = evaluators.front().get();
  if (is_agent_primary_joint) {
    const size_t max_cands =
        (available_after_reserve_ms < 2500.0) ? 5 : 8;
    joint_cands = dune_imperium::EnumerateJointAgentCandidates(
        state, p, evaluators, raw_prior, max_cands);

    const int hand0 = dune_state.GetPlayerCardsInHand(p);
    const int int0 =
        static_cast<int>(dune_state.GetPlayerIntrigues(p).size());

    if (search_v2_tuning.enable_rem0_turn_reservation) {
      double rem_0 = 0.0;
      double max_rem_sub = 0.0;
      int max_raw_rem = 0;
      for (size_t i = 0; i < joint_cands.size(); ++i) {
        auto b_res = dune_search_session_internal::CountBranchSearchedWeighted(
            state, p, prior_eval, hand0, int0, joint_cands[i].first_action,
            joint_cands[i].graft_action, joint_cands[i].second_action, 3,
            stage1_high_conf_prior_skip, /*allow_non_hs_subsearch=*/true);
        if (i == 0) {
          rem_0 = b_res.weighted_rem;
        }
        max_rem_sub = std::max(max_rem_sub, b_res.weighted_rem);
        max_raw_rem = std::max(max_raw_rem, b_res.raw_rem_count);
      }
      const double p_0 =
          joint_cands.empty() ? 1.0 : joint_cands[0].joint_prior;
      const double eff_rem =
          (p_0 >= 0.70) ? rem_0 : (0.5 * rem_0 + 0.5 * max_rem_sub);

      result.diagnostics.pred_rem_0 = rem_0;
      result.diagnostics.pred_max_rem_sub = max_rem_sub;
      result.diagnostics.pred_eff_rem = eff_rem;
      result.diagnostics.pred_max_raw_rem = max_raw_rem;

      double frac = 0.48;
      if (eff_rem <= 0.05) {
        frac = (max_raw_rem == 0) ? 0.94 : 0.88;
      } else if (eff_rem <= 0.40) {
        frac = (max_raw_rem <= 1) ? 0.84 : 0.78;
      } else if (eff_rem <= 0.85) {
        frac = 0.72;
      } else if (eff_rem <= 1.35) {
        frac = 0.60;
      } else {
        frac = 0.48;
      }
      const double hard_cap_ms = (max_raw_rem == 0) ? 47500.0 : 44500.0;
      target_ms = std::min(hard_cap_ms, frac * available_after_reserve_ms);
    } else {
      const size_t num_check = std::min<size_t>(4, joint_cands.size());
      int max_rem_sub = 0;
      for (size_t i = 0; i < num_check; ++i) {
        int rem = dune_search_session_internal::CountBranchSearchedWeighted(
                      state, p, prior_eval, hand0, int0,
                      joint_cands[i].first_action, joint_cands[i].graft_action,
                      joint_cands[i].second_action, 3,
                      stage1_high_conf_prior_skip,
                      /*allow_non_hs_subsearch=*/true)
                      .raw_rem_count;
        max_rem_sub = std::max(max_rem_sub, rem);
      }
      double frac = 0.85;
      if (max_rem_sub == 1) {
        frac = 0.62;
      } else if (max_rem_sub >= 2) {
        frac = 0.48;
      }
      target_ms = std::min(46000.0, frac * available_after_reserve_ms);
    }
  } else if (is_agent_turn_phase) {
    const int hand0 = dune_state.GetPlayerCardsInHand(p);
    const int int0 =
        static_cast<int>(dune_state.GetPlayerIntrigues(p).size());

    if (search_v2_tuning.enable_rem0_turn_reservation) {
      auto b_res = dune_search_session_internal::CountBranchSearchedWeighted(
          state, p, prior_eval, hand0, int0, raw_action, kInvalidAction,
          kInvalidAction, 2, stage1_high_conf_prior_skip,
          /*allow_non_hs_subsearch=*/true);
      result.diagnostics.pred_rem_0 = b_res.weighted_rem;
      result.diagnostics.pred_max_rem_sub = b_res.weighted_rem;
      result.diagnostics.pred_eff_rem = b_res.weighted_rem;
      result.diagnostics.pred_max_raw_rem = b_res.raw_rem_count;
      double frac = (b_res.weighted_rem >= 0.85)
                        ? 0.58
                        : (b_res.weighted_rem > 0.05 ? 0.78 : 0.90);
      double intra_cap_ms = (b_res.raw_rem_count == 0) ? 44000.0 : 32000.0;
      target_ms = std::min(intra_cap_ms, frac * available_after_reserve_ms);
    } else {
      int rem_sub = dune_search_session_internal::CountBranchSearchedWeighted(
                        state, p, prior_eval, hand0, int0, raw_action,
                        kInvalidAction, kInvalidAction, 2,
                        stage1_high_conf_prior_skip,
                        /*allow_non_hs_subsearch=*/true)
                        .raw_rem_count;
      double frac = (rem_sub >= 1) ? 0.58 : 0.88;
      target_ms = std::min(28000.0, frac * available_after_reserve_ms);
    }
  } else {
    double frac = 0.90;
    target_ms = std::min(30000.0, frac * available_after_reserve_ms);
  }
  result.diagnostics.hard_time_limit_ms = target_ms;
  result.diagnostics.soft_time_limit_ms = remaining_time_ms;
  double plan_ms = 0.82 * target_ms;
  int total_rollout_budget = static_cast<int>(plan_ms / round_ms_est);
  ref_rollouts = std::max(4, total_rollout_budget / 3);
}

bool ShouldUseLearnedOpponentBelief(
    const State& state,
    bool enable_learned_belief,
    int min_round,
    bool on_purchases) {
  if (!enable_learned_belief) {
    return false;
  }
  const auto* dune_state =
      dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);
  if (dune_state == nullptr || dune_state->IsTerminal()) {
    return false;
  }
  if (dune_state->GetCurrentRound() >= std::max(1, min_round)) {
    return true;
  }
  return on_purchases && dune_imperium::IsPurchaseDecisionState(state);
}

}  // namespace

void PopulateLearnedOpponentBeliefParams(
    const State& state,
    Player p,
    bool enable_learned_belief,
    int learned_belief_min_round,
    bool learned_belief_on_purchases,
    bool is_ftt,
    const std::shared_ptr<dune_ftt::DuneFttActorImpl>& ftt_actor,
    const std::vector<std::shared_ptr<dune_ftt::DuneFttBatchedEvaluator>>&
        ftt_coordinators,
    const torch::Device& device,
    dune_search_session_internal::AdaptiveRolloutDispatchParams* params,
    const dune_ftt::ExternalFttHistory* external_history = nullptr) {
  const bool active = ShouldUseLearnedOpponentBelief(
      state, enable_learned_belief, learned_belief_min_round,
      learned_belief_on_purchases);
  if (params != nullptr) {
    params->enable_learned_opponent_belief = active;
  }
  if (params == nullptr || !active || !is_ftt || !ftt_actor ||
      !ftt_actor->HasOpponentBeliefHead()) {
    return;
  }
  const dune_ftt::FttConfig& ftt_cfg =
      (!ftt_coordinators.empty() && ftt_coordinators.front())
          ? ftt_coordinators.front()->Config()
          : ftt_actor->cfg_;
  const torch::ScalarType dtype =
      (!ftt_coordinators.empty() && ftt_coordinators.front())
          ? ftt_coordinators.front()->FloatDtype()
          : torch::kFloat32;
  params->has_learned_belief_logits =
      dune_ftt::PredictFttOpponentBeliefsFromHistory(
          ftt_actor, ftt_cfg, device, dtype, state, p,
          &params->learned_belief_logits, external_history);
}

dune_search_session_internal::AdaptiveRolloutDispatchParams
DuneAdaptiveRolloutSession::BuildAdaptiveV1DispatchParams(
    Player p,
    double remaining_time_ms,
    double target_ms,
    int ref_rollouts,
    double round_ms_est,
    uint64_t decision_seed,
    Action forced_include_action,
    double extended_target_ms) const {
  const int worker_s2_cap = 128 * std::max(1, num_evaluators_);
  dune_search_session_internal::AdaptiveRolloutDispatchParams params;
  params.player = p;
  params.remaining_time_ms = remaining_time_ms;
  params.target_ms = target_ms;
  params.ref_rollouts = ref_rollouts;
  params.round_ms_est = round_ms_est;
  params.decision_seed = decision_seed;
  params.max_inflight_worlds = max_inflight_worlds_;
  params.num_evaluators = num_evaluators_;
  params.top5_min_budget = top5_min_budget_;
  params.full_search = full_search_;
  params.superhuman_mode = superhuman_mode_;
  params.fixed_top5_candidates = fixed_top5_candidates_;
  params.all_buy_candidates = all_buy_candidates_;
  params.use_event_keyed_crn = use_event_keyed_crn_;
  params.use_successive_halving = use_successive_halving_;
  params.unbiased_stage2_gate = unbiased_stage2_gate_;
  params.rescue_optional_abilities = rescue_optional_abilities_;
  params.ceiling_aware_margin = ceiling_aware_margin_;
  params.win_speed_tiebreak_eps = win_speed_tiebreak_eps_;
  params.prior_log_ratio_weight = prior_log_ratio_weight_;
  params.stage1_high_conf_prior_skip = stage1_high_conf_prior_skip_;
  params.enable_macro_space_candidates = enable_macro_space_candidates_;
  params.macro_space_min_round = macro_space_min_round_;
  params.macro_space_collision_only = macro_space_collision_only_;
  params.forced_include_action = forced_include_action;
  params.enable_endgame_ply2 = enable_endgame_ply2_;
  params.endgame_ply2_stage2_only = endgame_ply2_stage2_only_;
  params.endgame_ply2_worlds = endgame_ply2_worlds_;
  params.endgame_ply2_margin = endgame_ply2_margin_;
  params.enable_intrigue_belief = enable_intrigue_belief_;
  params.intrigue_belief_age_combat_slope = intrigue_belief_age_combat_slope_;
  params.intrigue_belief_age_endgame_slope = intrigue_belief_age_endgame_slope_;
  params.intrigue_belief_close_pass_combat_penalty = intrigue_belief_close_pass_combat_penalty_;
  params.enable_learned_opponent_belief = enable_learned_opponent_belief_;
  params.learned_belief_sir_candidates = learned_belief_sir_candidates_;
  params.learned_belief_temperature = learned_belief_temperature_;
  params.enable_three_arm_stage2 = enable_three_arm_stage2_;
  params.three_arm_max_s1_gap = three_arm_max_s1_gap_;
  params.three_arm_prune_se = three_arm_prune_se_;
  params.stage2_early_stop_min_worlds = stage2_early_stop_min_worlds_;
  params.min_override_margin = min_override_margin_;
  params.min_override_t_stat = min_override_t_stat_;
  params.stage1_futility_stop_margin = stage1_futility_stop_margin_;
  params.stage1_futility_min_worlds = stage1_futility_min_worlds_;
  params.gumbel_q_scale = gumbel_q_scale_;
  params.extended_target_ms = extended_target_ms;
  params.stage1_top_k = stage1_top_k_;
  params.stage1_budget_frac = stage1_budget_frac_;
  params.close_root_s1_gap = close_root_s1_gap_;
  params.hybrid_v_next_alpha_agent_early = hybrid_v_next_alpha_agent_early_;
  params.hybrid_v_next_alpha_agent_late = hybrid_v_next_alpha_agent_late_;
  params.hybrid_v_next_alpha_combat = hybrid_v_next_alpha_combat_;
  params.hybrid_v_next_alpha_combat_early = hybrid_v_next_alpha_combat_early_;
  params.high_cert_override_margin = high_cert_override_margin_;
  params.high_cert_override_t_stat = high_cert_override_t_stat_;
  params.high_cert_combat_only = high_cert_combat_only_;
  params.search_v2_tuning = search_v2_tuning_;
  params.search_v2_tuning.s2_inflight_cap =
      std::min(params.search_v2_tuning.s2_inflight_cap, worker_s2_cap);
  params.cancel_flag = &cancel_requested_;
  return params;
}

PonderStepResult DuneAdaptiveRolloutSession::PonderStep(
    const State& state, double chunk_ms) {
  if (!impl_ || impl_->evaluators.empty() || search_v2_ ||
      !use_successive_halving_ || state.IsTerminal() || state.IsChanceNode()) {
    return {0, 0, 0, false, true, 0.0};
  }
  const auto& dune_state =
      static_cast<const dune_imperium::DuneImperiumState&>(state);
  const Player p = state.CurrentPlayer();
  if (p < 0 || p >= 4 ||
      dune_state.phase() == dune_imperium::GamePhase::kLeaderDraft ||
      dune_state.phase() == dune_imperium::GamePhase::kLeaderOfferChance) {
    return {0, 0, 0, false, true, 0.0};
  }

  const std::string cache_key =
      dune_search_session_internal::MakePonderCacheKey(dune_state, p);
  dune_imperium::ResumableSHPonderState* pstate = nullptr;
  for (const auto& entry : impl_->ponder_cache) {
    if (entry && entry->cache_key == cache_key) {
      pstate = entry.get();
      break;
    }
  }
  if (pstate == nullptr) {
    if (impl_->ponder_cache.size() >= 16) {
      impl_->ponder_cache.pop_front();
    }
    auto new_entry = std::make_unique<dune_imperium::ResumableSHPonderState>();
    new_entry->cache_key = cache_key;
    new_entry->player = p;
    new_entry->decision_seed = dune_seed::DeriveSeed(
        seed_, 0x504F4E44ULL, static_cast<uint64_t>(p), search_seed_counter_++);
    impl_->ponder_cache.push_back(std::move(new_entry));
    pstate = impl_->ponder_cache.back().get();
  }

  if (is_ftt_ || rollout_is_ftt_) {
    impl_->SyncFttRootHistory(state, p);
  }

  auto params = BuildAdaptiveV1DispatchParams(
      p, /*remaining_time_ms=*/-1.0, /*target_ms=*/-1.0,
      reference_rollouts_per_action_, /*round_ms_est=*/24.0,
      pstate->decision_seed, kInvalidAction);
  PopulateLearnedOpponentBeliefParams(
      state, p, enable_learned_opponent_belief_, learned_belief_min_round_,
      learned_belief_on_purchases_, is_ftt_, impl_->ftt_actor,
      impl_->ftt_coordinators, impl_->device, &params,
      (p >= 0 && p < 4) ? &impl_->external_ftt_histories[p] : nullptr);
  const auto cfgs =
      dune_search_session_internal::BuildV1RolloutConfigs(state, params);
  const auto chunk_res = dune_imperium::RunSHPonderChunk(
      state, p, *pstate, ActiveRolloutEvaluators(),
      impl_->evaluators.front().get(), chunk_ms, params.ref_rollouts,
      params.min_override_margin,
      params.use_event_keyed_crn
          ? dune_imperium::SearchRolloutCrnMode::kEventKeyedCrn
          : dune_imperium::SearchRolloutCrnMode::kSequential,
      cfgs.effective_top_k, cfgs.eff_inflight, params.full_search,
      params.prior_log_ratio_weight, params.stage1_high_conf_prior_skip,
      cfgs.include_all_buys, params.win_speed_tiebreak_eps,
      params.ceiling_aware_margin, cfgs.macro_cfg, &cfgs.ply2_cfg,
      (cfgs.belief_cfg.enabled || cfgs.belief_cfg.use_learned_belief)
          ? &cfgs.belief_cfg
          : nullptr,
      cfgs.eff_rescue_abilities, cfgs.sh_s2_cfg);
  return {chunk_res.simulations_added, chunk_res.s1_worlds_done,
          chunk_res.s2_worlds_done, chunk_res.stage1_finished, chunk_res.done,
          chunk_res.elapsed_ms};
}

DuneSearchResult DuneAdaptiveRolloutSession::Search(const State& state,
                                                   double remaining_time_ms) {
  if (has_pending_commit_) {
    SpielFatalError("DuneAdaptiveRolloutSession::Search called while a commit is still pending!");
  }
  const auto& dune_state = static_cast<const dune_imperium::DuneImperiumState&>(state);
  Player p = state.CurrentPlayer();

  dune_search_session_internal::SyncAdaptiveTurnTree(
      state, dune_state, p, impl_->tree, has_active_session_, last_player_,
      last_round_, last_hand_, last_intrigues_, last_history_,
      turn_elapsed_search_time_ms_, pending_macro_space_hint_);

  std::unique_ptr<dune_imperium::ResumableSHPonderState> cached_ponder;
  if (!search_v2_ && use_successive_halving_ && p >= 0 && p < 4 &&
      dune_state.phase() != dune_imperium::GamePhase::kLeaderDraft &&
      dune_state.phase() != dune_imperium::GamePhase::kLeaderOfferChance) {
    const std::string cache_key =
        dune_search_session_internal::MakePonderCacheKey(dune_state, p);
    for (auto it = impl_->ponder_cache.begin(); it != impl_->ponder_cache.end(); ++it) {
      if ((*it) && (*it)->cache_key == cache_key) {
        cached_ponder = std::move(*it);
        impl_->ponder_cache.erase(it);
        break;
      }
    }
  }

  has_active_session_ = true;
  last_player_ = p;
  last_round_ = dune_state.GetCurrentRound();
  last_hand_ = (p >= 0 && p < 4) ? dune_state.GetPlayerCardsInHand(p) : 0;
  last_intrigues_ = (p >= 0 && p < 4) ? static_cast<int>(dune_state.GetPlayerIntrigues(p).size()) : 0;
  last_history_ = state.History();

  const auto t_start = std::chrono::steady_clock::now();
  if (is_ftt_ || rollout_is_ftt_) {
    impl_->SyncFttRootHistory(state, p);
  }
  auto [raw_prior, values] = impl_->evaluators.front()->PriorAndEvaluate(state);
  std::vector<Action> legal = state.LegalActions();
  Action raw_action = legal.empty() ? kInvalidAction : dune_imperium::PickGreedyAction(raw_prior, legal);

  bool is_board_space_step = !legal.empty() &&
      std::all_of(legal.begin(), legal.end(), dune_imperium::IsBoardSpaceAction);
  Action forced_include_action = kInvalidAction;
  if (is_board_space_step && pending_macro_space_hint_ != kInvalidAction) {
    forced_include_action = pending_macro_space_hint_;
    pending_macro_space_hint_ = kInvalidAction;
  }

  const auto commit_remap =
      dune_imperium::ComputeDominatedCombatCommitRemap(dune_state, p, legal);
  const ActionsAndProbs effective_prior = commit_remap.empty()
      ? raw_prior
      : dune_imperium::FoldDominatedCombatCommitPrior(raw_prior, commit_remap);
  const Action effective_raw_action = commit_remap.empty()
      ? raw_action
      : dune_imperium::PickGreedyAction(effective_prior, legal);
  if (forced_include_action != kInvalidAction) {
    auto r_it = commit_remap.find(forced_include_action);
    if (r_it != commit_remap.end()) {
      forced_include_action = r_it->second;
    }
  }

  DuneSearchResult result;
  result.raw_policy = raw_prior;
  result.diagnostics.protocol_version = "adaptive_rollout";
  result.diagnostics.searched_seat = p;
  result.diagnostics.round = dune_state.GetCurrentRound();
  result.diagnostics.phase = dune_search_session_internal::LocalPhaseToString(dune_state.phase());
  result.diagnostics.actions = legal;
  result.diagnostics.raw_priors.assign(legal.size(), 0.0);
  result.diagnostics.priors.assign(legal.size(), 0.0);
  for (size_t i = 0; i < legal.size(); ++i) {
    Action a = legal[i];
    for (const auto& ap : raw_prior) {
      if (ap.first == a) {
        result.diagnostics.raw_priors[i] = ap.second;
        break;
      }
    }
    for (const auto& ap : effective_prior) {
      if (ap.first == a) {
        result.diagnostics.priors[i] = ap.second;
        break;
      }
    }
  }
  result.diagnostics.root_value = (p >= 0 && p < static_cast<int>(values.size())) ? values[p] : 0.0;
  result.diagnostics.raw_reference_action = raw_action;
  result.diagnostics.visit_counts.assign(legal.size(), 0);
  result.diagnostics.q_values.assign(legal.size(), result.diagnostics.root_value);

  if (!cached_joint_followups_.empty()) {
    if (p != cached_joint_followup_player_ ||
        dune_state.GetCurrentRound() != cached_joint_followup_round_) {
      cached_joint_followups_.clear();
    } else {
      const auto& cur_hist = state.History();
      cached_joint_followups_.erase(
          std::remove_if(cached_joint_followups_.begin(), cached_joint_followups_.end(),
                         [&](const CachedJointFollowupStep& step) {
                           if (step.expected_history.size() < cur_hist.size()) return true;
                           for (size_t i = 0; i < cur_hist.size(); ++i) {
                             if (step.expected_history[i] != cur_hist[i]) return true;
                           }
                           return false;
                         }),
          cached_joint_followups_.end());
    }
  }

  if (search_v2_ && !cached_joint_followups_.empty()) {
    const auto& cur_hist = state.History();
    for (auto it = cached_joint_followups_.begin(); it != cached_joint_followups_.end(); ++it) {
      if (it->expected_history == cur_hist) {
        auto leg_it = std::find(legal.begin(), legal.end(), it->action);
        if (leg_it != legal.end()) {
          Action hit_action = it->action;
          double hit_q = it->q;
          int hit_visits = it->visits;
          cached_joint_followups_.erase(it);

          result.diagnostics.selected_action = hit_action;
          result.diagnostics.mcts_proposed_action = hit_action;
          result.diagnostics.mcts_overrode_raw = (hit_action != raw_action);
          result.diagnostics.search_accepted = (hit_action != raw_action);
          result.simulations_completed = 0;
          result.used_fallback = false;
          result.fallback_reason = "none";
          result.diagnostics.fallback_reason = "none";
          result.diagnostics.termination_reason = "joint_followup_cache";
          result.policy.clear();
          result.policy.reserve(legal.size());
          for (Action la : legal) {
            result.policy.push_back({la, (la == hit_action) ? 1.0 : 0.0});
          }

          size_t chosen_idx = std::distance(legal.begin(), leg_it);
          result.diagnostics.q_values[chosen_idx] = hit_q;
          result.diagnostics.visit_counts[chosen_idx] = hit_visits;

          result.diagnostics.total_root_visits = hit_visits;
          result.diagnostics.num_covered_actions = 1;

          const auto t_end = std::chrono::steady_clock::now();
          double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
          result.elapsed_time_ms = elapsed_ms;
          result.diagnostics.elapsed_search_time_ms = elapsed_ms;
          session_elapsed_time_ms_ += elapsed_ms;
          turn_elapsed_search_time_ms_ += elapsed_ms;

          last_search_state_ = state.Clone();
          last_search_result_ = result;
          has_pending_commit_ = true;
          return result;
        }
      }
    }
  }

  if (!cached_macro_followups_.empty() &&
      (p != cached_macro_followup_player_ ||
       dune_state.GetCurrentRound() != cached_macro_followup_round_)) {
    cached_macro_followups_.clear();
    cached_macro_followup_player_ = kInvalidPlayer;
    cached_macro_followup_round_ = -1;
  }

  if (!search_v2_ && enable_macro_space_candidates_ &&
      !cached_macro_followups_.empty()) {
    const auto& cur_hist = state.History();
    for (const auto& step : cached_macro_followups_) {
      if (step.expected_history == cur_hist) {
        auto leg_it = std::find(legal.begin(), legal.end(), step.action);
        if (leg_it != legal.end()) {
          const Action hit_action = step.action;
          const double hit_q = step.q;
          const int hit_visits = step.visits;

          result.diagnostics.selected_action = hit_action;
          result.diagnostics.mcts_proposed_action = hit_action;
          result.diagnostics.mcts_overrode_raw = (hit_action != raw_action);
          result.diagnostics.search_accepted = (hit_action != raw_action);
          result.simulations_completed = 0;
          result.used_fallback = false;
          result.fallback_reason = "none";
          result.diagnostics.fallback_reason = "none";
          result.diagnostics.termination_reason = "macro_followup_cache";
          result.policy = raw_prior;

          const size_t chosen_idx = std::distance(legal.begin(), leg_it);
          result.diagnostics.q_values[chosen_idx] = hit_q;
          result.diagnostics.visit_counts[chosen_idx] = hit_visits;

          result.diagnostics.total_root_visits = hit_visits;
          result.diagnostics.num_covered_actions = 1;

          const auto t_end = std::chrono::steady_clock::now();
          const double elapsed_ms =
              std::chrono::duration<double, std::milli>(t_end - t_start).count();
          result.elapsed_time_ms = elapsed_ms;
          result.diagnostics.elapsed_search_time_ms = elapsed_ms;
          session_elapsed_time_ms_ += elapsed_ms;
          turn_elapsed_search_time_ms_ += elapsed_ms;

          last_search_state_ = state.Clone();
          last_search_result_ = result;
          has_pending_commit_ = true;
          return result;
        }
      }
    }
  }

  const bool is_select_card_step =
      !legal.empty() &&
      std::any_of(legal.begin(), legal.end(),
                  dune_imperium::IsSelectAgentCardAction);
  if (is_select_card_step && !cached_macro_followups_.empty()) {
    cached_macro_followups_.clear();
    cached_macro_followup_player_ = kInvalidPlayer;
    cached_macro_followup_round_ = -1;
  }

  bool is_leader = (dune_state.phase() == dune_imperium::GamePhase::kLeaderDraft ||
                    dune_state.phase() == dune_imperium::GamePhase::kLeaderOfferChance);

  if (cancel_requested_.load(std::memory_order_relaxed)) {
    result.diagnostics.selected_action = raw_action;
    result.diagnostics.mcts_proposed_action = raw_action;
    result.used_fallback = true;
    result.fallback_reason = "cancelled";
    result.diagnostics.fallback_reason = "cancelled";
    result.diagnostics.termination_reason = "cancelled";
    result.policy = raw_prior;
  } else if (legal.size() <= 1) {
    result.diagnostics.selected_action = raw_action;
    result.diagnostics.mcts_proposed_action = raw_action;
    result.used_fallback = true;
    result.fallback_reason = (remaining_time_ms == 0.0) ? "live_deadline_reached" : "forced_or_bookkeeping";
    result.diagnostics.fallback_reason = result.fallback_reason;
    result.diagnostics.termination_reason = result.diagnostics.fallback_reason;
    result.policy = raw_prior;
  } else if (is_leader) {
    const double eff_reserve_ms = (remaining_time_ms >= 0.0)
        ? (search_v2_ ? std::min(reserve_ms_, 0.15 * remaining_time_ms)
                      : ((superhuman_mode_ && reserve_ms_ < 8000.0)
                             ? std::min(reserve_ms_, 0.12 * remaining_time_ms)
                             : reserve_ms_))
        : 0.0;
    const double available_after_reserve_ms = (remaining_time_ms >= 0.0)
        ? (remaining_time_ms - eff_reserve_ms)
        : -1.0;

    int effective_leader_rollouts = leader_rollouts_;
    double target_ms = -1.0;
    bool deadline_reached = false;

    if (remaining_time_ms >= 0.0) {
      if (search_v2_ ? (remaining_time_ms <= 50.0 || available_after_reserve_ms <= 0.0)
                     : (available_after_reserve_ms <= 0.0)) {
        deadline_reached = true;
      } else {
        double usable_leader_ms = superhuman_mode_
            ? ((reserve_ms_ > 0.0) ? (0.975 * available_after_reserve_ms)
                                   : (0.985 * remaining_time_ms))
            : ((search_v2_ || full_search_)
                   ? (0.965 * available_after_reserve_ms)
                   : available_after_reserve_ms);
        target_ms = std::min(max_leader_decision_ms_, usable_leader_ms);
        int num_cands = std::max(1, static_cast<int>(legal.size()));
        double leader_ms_est = (search_v2_ || full_search_)
            ? std::max(2.0, ms_per_rollout_by_round_[0])
            : std::max(2.0, ms_per_rollout_ema_);
        double plan_ms = (search_v2_ || full_search_) ? (0.975 * target_ms) : target_ms;
        int total_leader_rollout_budget = static_cast<int>(plan_ms / leader_ms_est);
        const int max_leader_ro = std::max(
            48, static_cast<int>(std::round(48.0 * max_leader_decision_ms_ / 25000.0)));
        if (superhuman_mode_) {
          if (remaining_time_ms <= 1600.0) {
            effective_leader_rollouts = (remaining_time_ms > 120.0) ? 2 : 0;
          } else {
            effective_leader_rollouts = std::clamp(
                static_cast<int>((0.45 * plan_ms) / (leader_ms_est * num_cands)),
                2, max_leader_ro);
          }
        } else {
          effective_leader_rollouts = (search_v2_ || full_search_)
              ? (total_leader_rollout_budget / num_cands)
              : std::min(2 * leader_rollouts_, total_leader_rollout_budget / num_cands);
        }
        if (search_v2_ && target_ms < 4000.0) {
          effective_leader_rollouts = std::clamp(effective_leader_rollouts, 2, 8);
        }
        if (effective_leader_rollouts < 2) {
          if (!search_v2_ || remaining_time_ms <= 50.0) {
            deadline_reached = true;
          } else {
            effective_leader_rollouts = 2;
          }
        }
      }
    }
    result.diagnostics.hard_time_limit_ms = target_ms;
    result.diagnostics.soft_time_limit_ms = remaining_time_ms;

    if (deadline_reached || cancel_requested_.load(std::memory_order_relaxed)) {
      const bool cancelled = cancel_requested_.load(std::memory_order_relaxed);
      result.diagnostics.selected_action = raw_action;
      result.diagnostics.mcts_proposed_action = raw_action;
      result.used_fallback = true;
      result.fallback_reason = cancelled ? "cancelled" : "live_deadline_reached";
      result.diagnostics.fallback_reason = result.fallback_reason;
      result.diagnostics.termination_reason = result.diagnostics.fallback_reason;
      result.policy = raw_prior;
    } else {
      int num_cands = std::max(1, static_cast<int>(legal.size()));
      const int worker_inflight_cap = 128 * std::max(1, num_evaluators_);
      const bool small_caller_cap = (max_inflight_worlds_ > 0 && max_inflight_worlds_ < 32);
      int leader_inflight = search_v2_
          ? std::clamp(effective_leader_rollouts, 2, std::max(2, 192 / num_cands))
          : (superhuman_mode_
                 ? (small_caller_cap
                        ? max_inflight_worlds_
                        : std::min(worker_inflight_cap, std::max(2, 256 / num_cands)))
                 : (full_search_
                        ? std::min(worker_inflight_cap, std::max(max_inflight_worlds_, 384 / num_cands))
                        : max_inflight_worlds_));
      double leader_deadline_ms = superhuman_mode_
          ? target_ms
          : (((search_v2_ || full_search_) && target_ms > 0.0) ? (1.008 * target_ms) : target_ms);
      const uint64_t leader_seed = dune_seed::DeriveSeed(
          seed_, 0x4C454144ULL, static_cast<uint64_t>(p), search_seed_counter_++);
      dune_search_session_internal::RunAdaptiveLeaderRolloutSearch(
          state, p, legal, raw_prior, ActiveRolloutEvaluators(),
          effective_leader_rollouts, leader_deadline_ms, leader_inflight,
          leader_seed, use_event_keyed_crn_, win_speed_tiebreak_eps_,
          ceiling_aware_margin_, remaining_time_ms, search_v2_, result,
          &cancel_requested_);
    }
  } else {
    const double eff_reserve_ms = (remaining_time_ms >= 0.0)
        ? (search_v2_ ? std::min(reserve_ms_, 0.15 * remaining_time_ms)
                      : ((superhuman_mode_ && reserve_ms_ < 8000.0)
                             ? std::min(reserve_ms_, 0.12 * remaining_time_ms)
                             : reserve_ms_))
        : 0.0;
    const double available_after_reserve_ms = (remaining_time_ms >= 0.0)
        ? (remaining_time_ms - eff_reserve_ms)
        : -1.0;

    bool ran_high_stakes = false;
    bool live_deadline_starved = false;

    const bool is_agent_primary_joint =
        search_v2_ && IsAgentPrimaryJointState(state, dune_state, p, legal);
    const bool should_search = ShouldSearchAdaptiveState(
        state, dune_state, p, legal, effective_prior, effective_raw_action,
        impl_->tree, search_v2_, full_search_, superhuman_mode_,
        is_agent_primary_joint, enable_macro_space_candidates_,
        is_board_space_step, forced_include_action, remaining_time_ms,
        available_after_reserve_ms, high_cert_override_margin_ > 0.0);

    if (should_search) {
      if (remaining_time_ms >= 0.0 &&
          (search_v2_ ? (remaining_time_ms <= 50.0 || available_after_reserve_ms <= 0.0)
                      : (available_after_reserve_ms <= 0.0))) {
        live_deadline_starved = true;
      } else {
        int ref_rollouts = reference_rollouts_per_action_;
        double target_ms = -1.0;
        double extended_target_ms = -1.0;
        const bool is_agent_turn_phase =
            (dune_state.phase() == dune_imperium::GamePhase::kAgentTurns &&
             !dune_state.IsPlayerInRevealTurn(p));

        const int r_bucket =
            dune_search_session_internal::ComputeEffectiveRoundBucket(state, p);
        const double round_ms_est = (search_v2_ || full_search_)
            ? std::max(0.4, ms_per_rollout_by_round_[r_bucket])
            : std::max(2.0, ms_per_rollout_ema_);

        std::vector<dune_imperium::JointAgentCandidate> joint_cands;

        if (search_v2_ && remaining_time_ms >= 0.0) {
          PlanV2SearchBudget(
              state, dune_state, p, effective_prior, effective_raw_action,
              is_agent_primary_joint, is_agent_turn_phase,
              available_after_reserve_ms, remaining_time_ms, round_ms_est,
              stage1_high_conf_prior_skip_, search_v2_tuning_, impl_->evaluators,
              joint_cands, result, target_ms, ref_rollouts);
        } else if (!search_v2_ && remaining_time_ms >= 0.0) {
          dune_search_session_internal::V1TimeBudgetOptions budget_opts;
          budget_opts.max_agent_decision_ms = max_agent_decision_ms_;
          budget_opts.max_other_decision_ms = max_other_decision_ms_;
          budget_opts.stage1_max_ref_rollouts = stage1_max_ref_rollouts_;
          budget_opts.use_weighted_rem_budget = use_weighted_rem_budget_;
          budget_opts.enable_reveal_turn_lookahead = enable_reveal_turn_lookahead_;
          budget_opts.stage1_high_conf_prior_skip = stage1_high_conf_prior_skip_;
          budget_opts.close_root_time_ext_factor = close_root_time_ext_factor_;
          dune_search_session_internal::PlanV1SearchBudget(
              state, dune_state, p, legal, effective_prior, is_agent_turn_phase,
              full_search_, superhuman_mode_,
              impl_ && impl_->device.is_cuda(), reserve_ms_,
              reference_rollouts_per_action_, available_after_reserve_ms,
              remaining_time_ms, round_ms_est, impl_->evaluators.front().get(),
              result, target_ms, ref_rollouts, rollout_num_blocks_,
              rollout_is_ftt_, budget_opts, &extended_target_ms);
        }

        if (!search_v2_ && !superhuman_mode_ && remaining_time_ms >= 0.0 && ref_rollouts < 4) {
          live_deadline_starved = true;
        } else if (!search_v2_ && superhuman_mode_ && remaining_time_ms >= 0.0 && ref_rollouts < 4) {
          live_deadline_starved = (remaining_time_ms <= 50.0 || available_after_reserve_ms <= 0.0);
        }
        if (!cancel_requested_.load(std::memory_order_relaxed) &&
            (search_v2_ || remaining_time_ms < 0.0 || ref_rollouts >= 4)) {
          ran_high_stakes = true;
          const uint64_t decision_seed =
              dune_seed::DeriveSeed(seed_, static_cast<uint64_t>(p), search_seed_counter_++);
          auto params = BuildAdaptiveV1DispatchParams(
              p, remaining_time_ms, target_ms, ref_rollouts, round_ms_est,
              decision_seed, forced_include_action, extended_target_ms);
          PopulateLearnedOpponentBeliefParams(
              state, p, enable_learned_opponent_belief_,
              learned_belief_min_round_, learned_belief_on_purchases_, is_ftt_,
              impl_->ftt_actor, impl_->ftt_coordinators, impl_->device,
              &params,
              (p >= 0 && p < 4) ? &impl_->external_ftt_histories[p] : nullptr);

          if (search_v2_) {
            if (is_agent_primary_joint) {
              if (joint_cands.empty()) {
                const size_t max_cands =
                    (remaining_time_ms >= 0.0 && available_after_reserve_ms < 2500.0) ? 5 : 8;
                joint_cands = dune_imperium::EnumerateJointAgentCandidates(
                    state, p, impl_->evaluators, raw_prior, max_cands);
              }
              bool cached_followups_valid = false;
              int chosen_c_idx = 0;
              Action chosen_first = kInvalidAction;
              Action chosen_graft = kInvalidAction;
              Action chosen_second = kInvalidAction;
              double chosen_q = 0.0;
              int chosen_visits = 0;
              dune_search_session_internal::RunAdaptiveV2JointRolloutSearch(
                  state, params, legal, effective_raw_action, effective_prior,
                  &(impl_->tree), ActiveRolloutEvaluators(), joint_cands,
                  result, cached_followups_valid, chosen_c_idx, chosen_first,
                  chosen_graft, chosen_second, chosen_q, chosen_visits);
              if (cached_followups_valid &&
                  !cancel_requested_.load(std::memory_order_relaxed)) {
                cached_joint_followup_round_ = dune_state.GetCurrentRound();
                cached_joint_followup_player_ = p;
                cached_joint_followups_.clear();
                const auto base_hist = state.History();
                if (chosen_graft != kInvalidAction) {
                  auto hist_step1 = base_hist;
                  hist_step1.push_back(chosen_first);
                  cached_joint_followups_.push_back(
                      {hist_step1, chosen_graft, chosen_q, chosen_visits});
                  if (chosen_second != kInvalidAction) {
                    auto hist_step2 = hist_step1;
                    hist_step2.push_back(chosen_graft);
                    cached_joint_followups_.push_back(
                        {hist_step2, chosen_second, chosen_q, chosen_visits});
                  }
                } else if (chosen_second != kInvalidAction) {
                  auto hist_step1 = base_hist;
                  hist_step1.push_back(chosen_first);
                  cached_joint_followups_.push_back(
                      {hist_step1, chosen_second, chosen_q, chosen_visits});
                }
              }
            } else {
              dune_search_session_internal::RunAdaptiveV2SingleRolloutSearch(
                  state, params, legal, effective_prior, &(impl_->tree),
                  ActiveRolloutEvaluators(), result);
            }
          } else {
            if (cached_ponder && cached_ponder->tree) {
              impl_->tree = std::move(*cached_ponder->tree);
              impl_->tree.RebindPublicCardKnowledgeWithoutReset(state);
            }
            dune_search_session_internal::V1MacroFollowupInfo macro_info;
            dune_search_session_internal::RunAdaptiveV1RolloutSearch(
                state, params, legal, effective_prior, &(impl_->tree),
                ActiveRolloutEvaluators(), impl_->evaluators.front().get(),
                result, macro_info, cached_ponder.get());
            bool populated_non_greedy_macro = false;
            if (enable_macro_space_candidates_ && is_select_card_step &&
                macro_info.overridden &&
                macro_info.chosen_second_action != kInvalidAction &&
                !result.used_fallback &&
                !cancel_requested_.load(std::memory_order_relaxed)) {
              auto s_check = state.Clone();
              auto is_legal_in = [](const State& s, Action a) {
                const auto leg = s.LegalActions();
                return std::find(leg.begin(), leg.end(), a) != leg.end();
              };
              if (is_legal_in(*s_check, macro_info.chosen_first_action)) {
                s_check->ApplyAction(macro_info.chosen_first_action);
                bool graft_ok = true;
                if (macro_info.chosen_graft_action != kInvalidAction) {
                  if (!s_check->IsTerminal() && !s_check->IsChanceNode() &&
                      s_check->CurrentPlayer() == p &&
                      is_legal_in(*s_check, macro_info.chosen_graft_action)) {
                    s_check->ApplyAction(macro_info.chosen_graft_action);
                  } else {
                    graft_ok = false;
                  }
                }
                if (graft_ok && !s_check->IsTerminal() &&
                    !s_check->IsChanceNode() &&
                    s_check->CurrentPlayer() == p) {
                  const auto l_space = s_check->LegalActions();
                  if (!l_space.empty() &&
                      std::all_of(l_space.begin(), l_space.end(),
                                  dune_imperium::IsBoardSpaceAction) &&
                      std::find(l_space.begin(), l_space.end(),
                                macro_info.chosen_second_action) !=
                          l_space.end()) {
                    const Action greedy_space = dune_imperium::PickGreedyAction(
                        impl_->evaluators.front()->Prior(*s_check), l_space);
                    if (macro_info.chosen_second_action != greedy_space) {
                      cached_macro_followup_round_ =
                          dune_state.GetCurrentRound();
                      cached_macro_followup_player_ = p;
                      cached_macro_followups_.clear();
                      auto hist_step = state.History();
                      hist_step.push_back(macro_info.chosen_first_action);
                      if (macro_info.chosen_graft_action != kInvalidAction) {
                        cached_macro_followups_.push_back(
                            {hist_step, macro_info.chosen_graft_action,
                             macro_info.chosen_q, macro_info.chosen_visits});
                        hist_step.push_back(macro_info.chosen_graft_action);
                      }
                      cached_macro_followups_.push_back(
                          {hist_step, macro_info.chosen_second_action,
                           macro_info.chosen_q, macro_info.chosen_visits});
                      pending_macro_space_hint_ =
                          macro_info.chosen_second_action;
                      populated_non_greedy_macro = true;
                    }
                  }
                }
              }
            }
            if (is_select_card_step && !populated_non_greedy_macro) {
              cached_macro_followups_.clear();
              cached_macro_followup_player_ = kInvalidPlayer;
              cached_macro_followup_round_ = -1;
              pending_macro_space_hint_ = kInvalidAction;
            }
          }
        }
      }
    }

    if (!ran_high_stakes) {
      if (cached_ponder && cached_ponder->tree) {
        impl_->tree = std::move(*cached_ponder->tree);
        impl_->tree.RebindPublicCardKnowledgeWithoutReset(state);
      }
      dune_search_session_internal::FinalizeTreeReuseOrFallback(
          &(impl_->tree), legal, effective_raw_action, effective_prior,
          search_v2_, live_deadline_starved, remaining_time_ms,
          available_after_reserve_ms, result,
          commit_remap.empty() ? nullptr : &commit_remap);
    }
    if (result.diagnostics.selected_action != raw_action) {
      result.diagnostics.mcts_overrode_raw = true;
    }
  }

  if (enable_endgame_subgame_resolve_ &&
      !cancel_requested_.load(std::memory_order_relaxed) && impl_ &&
      !impl_->evaluators.empty() && impl_->evaluators.front()) {
    dune_imperium::EndgameSubgameResolveConfig subgame_cfg;
    subgame_cfg.enabled = enable_endgame_subgame_resolve_;
    subgame_cfg.min_round = endgame_subgame_min_round_;
    subgame_cfg.min_max_vp = endgame_subgame_min_vp_;
    subgame_cfg.num_belief_worlds = endgame_subgame_worlds_;
    subgame_cfg.max_iterations = endgame_subgame_iterations_;
    subgame_cfg.pkl_lambda = endgame_subgame_pkl_lambda_;
    subgame_cfg.min_override_margin = endgame_subgame_min_margin_;
    if (dune_imperium::IsEligibleEndgameCombatSubgame(state, p, subgame_cfg)) {
      dune_imperium::IntrigueBeliefConfig subgame_belief_cfg;
      subgame_belief_cfg.enabled = enable_intrigue_belief_;
      subgame_belief_cfg.held_age_combat_log_slope =
          intrigue_belief_age_combat_slope_;
      subgame_belief_cfg.held_age_endgame_log_slope =
          intrigue_belief_age_endgame_slope_;
      subgame_belief_cfg.close_pass_combat_log_penalty =
          intrigue_belief_close_pass_combat_penalty_;
      if (subgame_belief_cfg.enabled) {
        const auto ev =
            dune_imperium::ComputeOpponentIntrigueEvidenceFromHistory(state, p);
        subgame_belief_cfg.mean_age = ev.mean_age;
        subgame_belief_cfg.close_passes = ev.close_passes;
      }
      if (ShouldUseLearnedOpponentBelief(
              state, enable_learned_opponent_belief_, learned_belief_min_round_,
              learned_belief_on_purchases_) &&
          is_ftt_ && impl_->ftt_actor &&
          impl_->ftt_actor->HasOpponentBeliefHead()) {
        subgame_belief_cfg.use_learned_belief = true;
        subgame_belief_cfg.learned_sir_candidates =
            learned_belief_sir_candidates_;
        subgame_belief_cfg.learned_temperature = learned_belief_temperature_;
        const dune_ftt::FttConfig& ftt_cfg =
            (!impl_->ftt_coordinators.empty() &&
             impl_->ftt_coordinators.front())
                ? impl_->ftt_coordinators.front()->Config()
                : impl_->ftt_actor->cfg_;
        const torch::ScalarType dtype =
            (!impl_->ftt_coordinators.empty() &&
             impl_->ftt_coordinators.front())
                ? impl_->ftt_coordinators.front()->FloatDtype()
                : torch::kFloat32;
        std::array<float, 3 * open_spiel::dune_ftt::kFttOpponentBeliefDim>
            belief_logits{};
        if (dune_ftt::PredictFttOpponentBeliefsFromHistory(
                impl_->ftt_actor, ftt_cfg, impl_->device, dtype, state, p,
                &belief_logits,
                (p >= 0 && p < 4) ? &impl_->external_ftt_histories[p]
                                  : nullptr)) {
          subgame_belief_cfg.has_learned_logits = true;
          subgame_belief_cfg.learned_logits = belief_logits;
        }
      }
      const Action baseline_a =
          (result.diagnostics.selected_action != kInvalidAction)
              ? result.diagnostics.selected_action
              : raw_action;
      const uint64_t subgame_seed = dune_seed::DeriveSeed(
          seed_, 0x53554247ULL, static_cast<uint64_t>(p),
          search_seed_counter_++);
      const auto subgame_res = dune_imperium::ResolveEndgameCombatSubgame(
          state, p, subgame_cfg, impl_->evaluators.front().get(),
          (subgame_belief_cfg.enabled || subgame_belief_cfg.use_learned_belief)
              ? &subgame_belief_cfg
              : nullptr,
          raw_prior, baseline_a, subgame_seed);
      if (subgame_res.solved) {
        result.policy = subgame_res.resolved_policy;
        if (subgame_res.overrode) {
          result.diagnostics.selected_action = subgame_res.chosen_action;
          result.diagnostics.mcts_proposed_action = subgame_res.chosen_action;
          result.diagnostics.mcts_overrode_raw =
              (subgame_res.chosen_action != raw_action);
        }
      }
    }
  }

  if (cancel_requested_.load(std::memory_order_relaxed)) {
    result.diagnostics.selected_action = raw_action;
    result.diagnostics.mcts_proposed_action = raw_action;
    result.diagnostics.mcts_overrode_raw = false;
    result.policy = raw_prior;
    result.used_fallback = true;
    result.fallback_reason = "cancelled";
    result.diagnostics.fallback_reason = "cancelled";
    result.diagnostics.termination_reason = "cancelled";
  }

  int covered = 0;
  int total_visits = 0;
  for (int v : result.diagnostics.visit_counts) {
    total_visits += v;
    if (v > 0) covered++;
  }
  result.diagnostics.total_root_visits = total_visits;
  result.diagnostics.num_covered_actions = covered;
  result.diagnostics.search_accepted = result.diagnostics.mcts_overrode_raw;

  if (kl_policy_tau_ > 0.0 && !result.used_fallback && total_visits > 0 &&
      !legal.empty()) {
    result.policy = dune_imperium::ComputeKlRegularizedSearchPolicy(
        raw_prior, legal, raw_action, result.diagnostics.visit_counts,
        result.diagnostics.q_values, kl_policy_tau_);
  }

  const auto t_end = std::chrono::steady_clock::now();
  double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  result.elapsed_time_ms = elapsed_ms;
  result.diagnostics.elapsed_search_time_ms = elapsed_ms;
  session_elapsed_time_ms_ += elapsed_ms;
  turn_elapsed_search_time_ms_ += elapsed_ms;
  session_new_simulations_completed_ += result.simulations_completed;
  dune_search_session_internal::UpdateAdaptiveRolloutRateEma(
      state, p, is_leader, remaining_time_ms, elapsed_ms, result, search_v2_,
      superhuman_mode_, ms_per_rollout_ema_, ms_per_rollout_by_round_);

  last_search_state_ = state.Clone();
  last_search_result_ = result;
  has_pending_commit_ = true;
  return result;
}

}  // namespace open_spiel
