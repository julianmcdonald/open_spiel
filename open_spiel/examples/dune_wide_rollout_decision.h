#ifndef OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_DECISION_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_DECISION_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_compound_turn_search.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/examples/dune_wide_rollout_helpers.h"
#include "open_spiel/examples/dune_wide_rollout_types.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {

inline CompoundSearchDecisionResult WideRolloutSearchDecision(
    const State& state, Player search_player, TurnSearchTree* turn_tree,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int reference_rollouts_per_action, double min_override_margin,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kSequential,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true) {
  CompoundSearchOptions opts;
  opts.win_speed_tiebreak_eps = win_speed_tiebreak_eps;
  opts.ceiling_aware_margin = ceiling_aware_margin;
  const auto legal = state.LegalActions();
  if (legal.size() <= 3) {
    return CompoundRolloutSearchDecision(
        state, search_player, turn_tree, evaluators, 3,
        reference_rollouts_per_action, min_override_margin,
        TreeReuseMode::kAdditive, decision_seed, SearchPairingMode::kUnpaired,
        SearchTruncationMode::kTerminal, crn_mode, nullptr, 0.0, opts);
  }
  const int top_k = std::min(6, static_cast<int>(legal.size()));
  const int rollouts_per_action = 3 * reference_rollouts_per_action / top_k;
  SPIEL_CHECK_GE(rollouts_per_action, 1);
  return CompoundRolloutSearchDecision(
      state, search_player, turn_tree, evaluators, top_k, rollouts_per_action,
      min_override_margin, TreeReuseMode::kAdditive, decision_seed,
      SearchPairingMode::kPaired, SearchTruncationMode::kTerminal, crn_mode,
      nullptr, 0.0, opts);
}

inline CompoundSearchDecisionResult PairedPriorSortedRolloutSearchDecision(
    const State& state,
    Player search_player,
    TurnSearchTree* turn_tree,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    int rollouts_per_action,
    double min_override_margin,
    double min_t_stat,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kSequential,
    bool sample_opponent_leader_draft = false,
    double max_time_ms = -1.0,
    int max_inflight_worlds = 32,
    bool resample_from_infostate = true,
    bool use_bounded_pool_when_unclocked = false,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true,
    const std::atomic<bool>* cancel_flag = nullptr) {
  if (turn_tree != nullptr) turn_tree->BindPublicCardKnowledge(state);
  if (ordered_candidates.empty()) {
    return {kInvalidAction, false, 0.0, 0.0, 0, 0, {}, {}};
  }
  if (ordered_candidates.size() == 1 || rollouts_per_action <= 0) {
    return {ordered_candidates.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  }

  const Action raw_action = ordered_candidates.front();
  const auto* dune = dynamic_cast<const dune_imperium::DuneImperiumState*>(&state);

  int prior_rollouts_reused = 0;
  if (turn_tree != nullptr) {
    for (Action cand_a : ordered_candidates) {
      prior_rollouts_reused += turn_tree->GetVisits(cand_a);
    }
  }

  TurnSearchTree local_tree;
  TurnSearchTree* active_tree = (turn_tree != nullptr) ? turn_tree : &local_tree;
  const size_t K = ordered_candidates.size();

  std::vector<std::vector<double>> per_candidate_rollouts(K);
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return BuildCompoundSearchResult(
        raw_action, false, 0.0, 0.0,
        prior_rollouts_reused, /*new_rollouts_executed=*/0,
        ordered_candidates, std::vector<double>(K, 0.0), per_candidate_rollouts,
        rollouts_per_action, /*stage1_kept_worlds=*/0,
        /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
        /*stage1_rollouts_executed=*/0, /*stage2_rollouts_executed=*/0,
        /*stage1_elapsed_ms=*/0.0, /*stage2_elapsed_ms=*/0.0,
        "cancelled");
  }
  for (size_t c_idx = 0; c_idx < K; ++c_idx) {
    per_candidate_rollouts[c_idx].reserve(rollouts_per_action);
  }

  int new_rollouts_executed = 0;

  const auto s1_t0 = std::chrono::steady_clock::now();
  if (max_time_ms <= 0.0 && !use_bounded_pool_when_unclocked) {
    std::vector<RolloutTask> tasks;
    tasks.reserve(K * rollouts_per_action);

    std::vector<std::unique_ptr<State>> base_worlds(rollouts_per_action);
    for (int r = 0; r < rollouts_per_action; ++r) {
      uint64_t wseed = dune_seed::DeriveSeed(decision_seed, r);
      if (dune && resample_from_infostate) {
        std::mt19937_64 wrng(wseed);
        auto rng_func = [&wrng]() {
          return std::generate_canonical<double, 53>(wrng);
        };
        base_worlds[r] = dune->ResampleFromInfostate(search_player, rng_func);
      }
      if (!base_worlds[r]) {
        base_worlds[r] = state.Clone();
      }
    }

    for (size_t c_idx = 0; c_idx < K; ++c_idx) {
      const Action cand_a = ordered_candidates[c_idx];
      const bool is_last_cand = (c_idx + 1 == K);
      for (int r = 0; r < rollouts_per_action; ++r) {
        uint64_t wseed = dune_seed::DeriveSeed(decision_seed, r);
        std::unique_ptr<State> sim_state =
            is_last_cand ? std::move(base_worlds[r]) : base_worlds[r]->Clone();
        sim_state->ApplyAction(cand_a);
        tasks.push_back({c_idx, r, cand_a, std::move(sim_state), wseed + 999});
      }
    }

    new_rollouts_executed = static_cast<int>(tasks.size());

    if (!tasks.empty()) {
      std::vector<std::future<RolloutTrajectory>> futures;
      futures.reserve(tasks.size());

      for (size_t i = 0; i < tasks.size(); ++i) {
        auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[i % evaluators.size()].get();
        if (active_evaluator != nullptr) {
          active_evaluator->AdjustActiveRollouts(1);
        }
      }

      for (size_t i = 0; i < tasks.size(); ++i) {
        auto* s_ptr = tasks[i].sim_state.get();
        uint64_t s_seed = tasks[i].wseed;
        auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[i % evaluators.size()].get();
        futures.push_back(SearchRolloutThreadPool::Instance().Submit(
            [s_ptr, search_player, active_evaluator, s_seed, crn_mode,
             sample_opponent_leader_draft, win_speed_tiebreak_eps]() {
              ActiveRolloutReleaseGuard guard{active_evaluator};
              return SimulateRolloutWithTurnTrajectory(
                  s_ptr, search_player, active_evaluator, s_seed, SearchTruncationMode::kTerminal,
                  crn_mode, sample_opponent_leader_draft, /*deadline=*/nullptr,
                  /*out_steps=*/nullptr, /*out_nn_evals=*/nullptr,
                  /*center_4seat_leaf_values=*/false, win_speed_tiebreak_eps);
            }));
      }

      for (size_t c_idx = 0; c_idx < K; ++c_idx) {
        per_candidate_rollouts[c_idx].resize(rollouts_per_action, 0.0);
      }
      for (size_t i = 0; i < futures.size(); ++i) {
        RolloutTrajectory traj = futures[i].get();
        active_tree->RecordRollout(tasks[i].action, traj.intra_turn_actions, traj.terminal_utility);
        if (tasks[i].c_idx < per_candidate_rollouts.size() &&
            tasks[i].rollout_idx >= 0 &&
            static_cast<size_t>(tasks[i].rollout_idx) < per_candidate_rollouts[tasks[i].c_idx].size()) {
          per_candidate_rollouts[tasks[i].c_idx][tasks[i].rollout_idx] = traj.terminal_utility;
        }
      }
    }
  } else {
    RunPairedDecisionClockedWaves(
        state, dune, search_player, evaluators, ordered_candidates,
        rollouts_per_action, decision_seed, crn_mode,
        sample_opponent_leader_draft, max_time_ms, max_inflight_worlds,
        resample_from_infostate, win_speed_tiebreak_eps, s1_t0, active_tree,
        per_candidate_rollouts, new_rollouts_executed, cancel_flag);
  }
  const auto s1_t1 = std::chrono::steady_clock::now();
  const double stage1_elapsed_ms =
      std::chrono::duration<double, std::milli>(s1_t1 - s1_t0).count();

  const int r_completed = per_candidate_rollouts.empty() ? 0 : static_cast<int>(per_candidate_rollouts[0].size());

  double raw_mean_u = 0.0;
  if (r_completed > 0) {
    for (int r = 0; r < r_completed; ++r) {
      raw_mean_u += per_candidate_rollouts[0][r];
    }
    raw_mean_u /= r_completed;
  }

  Action best_action = raw_action;
  double best_mean_u = raw_mean_u;
  bool overridden = false;
  const double eff_override_margin = ComputeEffectiveOverrideMargin(
      min_override_margin, raw_mean_u, win_speed_tiebreak_eps,
      ceiling_aware_margin);

  for (size_t c_idx = 1; c_idx < K; ++c_idx) {
    Action cand_a = ordered_candidates[c_idx];
    double sum_u = 0.0;
    for (int r = 0; r < r_completed; ++r) {
      sum_u += per_candidate_rollouts[c_idx][r];
    }
    double mean_u = (r_completed > 0) ? (sum_u / r_completed) : 0.0;
    const PairedEbDiffStats eb = (r_completed >= 2)
        ? ComputePairedEbDiffStats(
              per_candidate_rollouts[c_idx].data(),
              per_candidate_rollouts[0].data(),
              r_completed)
        : PairedEbDiffStats{};
    const double mean_d = mean_u - raw_mean_u;
    const double t_stat = (r_completed >= 2) ? eb.t_stat : 0.0;

    if (mean_d > eff_override_margin &&
        t_stat >= min_t_stat &&
        PassesSingleFlipGuard(r_completed, min_t_stat, eb.positive_diff_count) &&
        mean_u > best_mean_u) {
      best_mean_u = mean_u;
      best_action = cand_a;
      overridden = true;
    }
  }

  std::vector<double> candidate_means(K, 0.0);
  for (size_t c_idx = 0; c_idx < K; ++c_idx) {
    double sum = 0.0;
    for (int r = 0; r < r_completed; ++r) {
      sum += per_candidate_rollouts[c_idx][r];
    }
    candidate_means[c_idx] = (r_completed > 0) ? (sum / r_completed) : 0.0;
  }

  const bool was_cancelled =
      (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed));
  if (was_cancelled) {
    best_action = raw_action;
    best_mean_u = raw_mean_u;
    overridden = false;
  }

  return BuildCompoundSearchResult(
      best_action, overridden, raw_mean_u, best_mean_u,
      prior_rollouts_reused, new_rollouts_executed,
      ordered_candidates, candidate_means, per_candidate_rollouts,
      std::max(rollouts_per_action, r_completed), r_completed,
      /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
      /*stage1_rollouts_executed=*/0, /*stage2_rollouts_executed=*/0,
      stage1_elapsed_ms, /*stage2_elapsed_ms=*/0.0,
      was_cancelled ? "cancelled"
                    : ((r_completed < 2) ? "stage1_starved"
                                         : (overridden ? "override" : "gate_failed")));
}

inline CompoundSearchDecisionResult LeaderPickRolloutSearchDecision(
    const State& state,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int rollouts_per_leader,
    double min_override_margin,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kDeckOrderCrn,
    bool sample_opponent_leader_draft = true,
    double max_time_ms = -1.0,
    int max_inflight_worlds = 32,
    const ActionsAndProbs* precomputed_raw_prior = nullptr,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true,
    const std::atomic<bool>* cancel_flag = nullptr) {
  const auto legal = state.LegalActions();
  if (legal.empty()) return {kInvalidAction, false, 0.0, 0.0, 0, 0, {}, {}};
  if (legal.size() == 1) return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  if (evaluators.empty()) {
    return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  }
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    CompoundSearchDecisionResult res;
    res.action = legal.front();
    res.termination_reason = "cancelled";
    return res;
  }

  const ActionsAndProbs raw_prior =
      (precomputed_raw_prior != nullptr && !precomputed_raw_prior->empty())
          ? *precomputed_raw_prior
          : evaluators.front()->Prior(state);
  const auto sorted_candidates = GetSortedCandidatesByPrior(raw_prior, legal);
  std::vector<Action> ordered_candidates;
  ordered_candidates.reserve(sorted_candidates.size());
  for (const auto& item : sorted_candidates) {
    ordered_candidates.push_back(item.first);
  }

  return PairedPriorSortedRolloutSearchDecision(
      state, search_player, /*turn_tree=*/nullptr, evaluators,
      ordered_candidates, rollouts_per_leader, min_override_margin,
      /*min_t_stat=*/1.0, decision_seed, crn_mode, sample_opponent_leader_draft,
      max_time_ms, max_inflight_worlds, /*resample_from_infostate=*/true,
      /*use_bounded_pool_when_unclocked=*/false, win_speed_tiebreak_eps,
      ceiling_aware_margin, cancel_flag);
}

inline CompoundSearchDecisionResult AdaptiveRolloutSearchDecision(
    const State& state,
    Player search_player,
    TurnSearchTree* turn_tree,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int reference_rollouts_per_action,
    double min_override_margin,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kSequential,
    double max_time_ms = -1.0,
    int max_inflight_worlds = 32,
    const ActionsAndProbs* precomputed_raw_prior = nullptr,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true,
    const std::atomic<bool>* cancel_flag = nullptr) {
  const auto legal = state.LegalActions();
  if (legal.empty()) return {kInvalidAction, false, 0.0, 0.0, 0, 0, {}, {}};
  if (legal.size() == 1) return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  if (evaluators.empty()) {
    return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  }
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    CompoundSearchDecisionResult res;
    res.action = legal.front();
    res.termination_reason = "cancelled";
    return res;
  }

  const ActionsAndProbs raw_prior =
      (precomputed_raw_prior != nullptr && !precomputed_raw_prior->empty())
          ? *precomputed_raw_prior
          : evaluators.front()->Prior(state);
  const auto sorted_by_prior = GetSortedCandidatesByPrior(raw_prior, legal);
  auto [ordered_candidates, candidate_priors] =
      SelectDeduplicatedSHCandidatesAndPriors(
          state, search_player, evaluators.front().get(), sorted_by_prior,
          /*fixed_top_k=*/0, /*all_buy_candidates=*/false,
          /*rescue_optional_abilities=*/false);
  if (ordered_candidates.size() <= 1) {
    const Action raw_action = ordered_candidates.empty()
                                  ? (sorted_by_prior.empty()
                                         ? legal.front()
                                         : sorted_by_prior.front().first)
                                  : ordered_candidates.front();
    const double raw_prob =
        candidate_priors.empty() ? 1.0 : candidate_priors.front();
    return MakeSingleCandidateDecisionResult(raw_action, raw_prob);
  }

  const int rollouts_per_action =
      (3 * reference_rollouts_per_action) / static_cast<int>(ordered_candidates.size());
  SPIEL_CHECK_GE(rollouts_per_action, 1);

  return PairedPriorSortedRolloutSearchDecision(
      state, search_player, turn_tree, evaluators, ordered_candidates,
      rollouts_per_action, min_override_margin, /*min_t_stat=*/1.0, decision_seed,
      crn_mode, /*sample_opponent_leader_draft=*/false, max_time_ms, max_inflight_worlds,
      /*resample_from_infostate=*/true, /*use_bounded_pool_when_unclocked=*/false,
      win_speed_tiebreak_eps, ceiling_aware_margin, cancel_flag);
}

inline double ComputePriorPenaltyForCandidate(
    double p0, double pc,
    double prior_log_ratio_weight,
    double gumbel_q_scale) {
  const double log_ratio = std::log(std::max(p0, 1e-6) / std::max(pc, 1e-6));
  if (gumbel_q_scale > 0.0) {
    // AlphaDefect / Gumbel-KL score: argmax_a [log pi(a) + gumbel_q_scale * Q(a)]
    // Equivalent Q-advantage penalty vs raw action 0 (no artificial 4.0 clamp).
    return std::max(0.0, log_ratio) / gumbel_q_scale;
  }
  if (prior_log_ratio_weight <= 0.0) return 0.0;
  return prior_log_ratio_weight * std::clamp(log_ratio, 0.0, 4.0);
}

struct SHCandidateSetup {
  std::vector<Action> ordered_candidates;
  std::vector<double> candidate_priors;
  std::vector<Action> graft_actions;
  std::vector<Action> second_actions;
  std::vector<double> prior_penalty;
  double eff_stage1_high_conf_prior_skip = 0.0;
};

inline SHCandidateSetup BuildSHCandidateSetup(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<Action>& legal,
    const ActionsAndProbs& raw_prior,
    const std::vector<std::pair<Action, double>>& sorted_by_prior,
    BatchedNNEvaluator* prior_eval,
    int fixed_top_k,
    bool all_buy_candidates,
    bool rescue_optional_abilities,
    Action forced_include_action,
    const MacroSpaceConfig& macro_cfg,
    double prior_log_ratio_weight,
    double stage1_high_conf_prior_skip,
    BatchedNNEvaluator* rollout_eval = nullptr,
    double gumbel_q_scale = 0.0,
    bool include_combat_commit_step_down = false) {
  SHCandidateSetup setup;
  setup.eff_stage1_high_conf_prior_skip = stage1_high_conf_prior_skip;

  BatchedNNEvaluator* eff_rollout_eval =
      (rollout_eval != nullptr) ? rollout_eval : prior_eval;
  std::unordered_map<Action, Action> commit_remap;
  const auto pruned_sorted = PruneDominatedCombatCommitCandidates(
      dune, search_player, legal, sorted_by_prior, &commit_remap);
  if (forced_include_action != kInvalidAction) {
    auto r_it = commit_remap.find(forced_include_action);
    if (r_it != commit_remap.end()) {
      forced_include_action = r_it->second;
    }
  }
  size_t forced_idx = static_cast<size_t>(-1);
  auto [ordered_candidates, candidate_priors] =
      SelectDeduplicatedSHCandidatesAndPriors(
          state, search_player, eff_rollout_eval, pruned_sorted,
          fixed_top_k, all_buy_candidates && IsBuyDecisionState(state),
          rescue_optional_abilities, forced_include_action, &forced_idx);

  if (forced_idx != static_cast<size_t>(-1) && forced_idx != 0) {
    setup.eff_stage1_high_conf_prior_skip = 0.0;
  }
  if (include_combat_commit_step_down &&
      forced_include_action == kInvalidAction && !ordered_candidates.empty()) {
    const Action a0 = ordered_candidates[0];
    if (IsCombatCommitAction(a0) && ((a0 - kActionCombatCommit0) % 13) >= 1) {
      const Action a_lo = a0 - 1;
      const bool is_legal_lo =
          std::find(legal.begin(), legal.end(), a_lo) != legal.end();
      const bool is_remapped_lo = commit_remap.count(a_lo) > 0;
      const bool already_present =
          std::find(ordered_candidates.begin(), ordered_candidates.end(),
                    a_lo) != ordered_candidates.end();
      if (is_legal_lo && !is_remapped_lo && !already_present) {
        double p_lo = 1e-6;
        for (const auto& ap : pruned_sorted) {
          if (ap.first == a_lo) {
            p_lo = std::max(ap.second, 1e-6);
            break;
          }
        }
        if (fixed_top_k > 0 &&
            static_cast<int>(ordered_candidates.size()) >= fixed_top_k &&
            ordered_candidates.size() >= 2) {
          ordered_candidates.back() = a_lo;
          candidate_priors.back() = p_lo;
        } else {
          ordered_candidates.push_back(a_lo);
          candidate_priors.push_back(p_lo);
        }
      }
    }
  }

  const size_t K_base = ordered_candidates.size();
  std::vector<Action> graft_actions(K_base, kInvalidAction);
  std::vector<Action> second_actions(K_base, kInvalidAction);
  ExpandMacroSpaceCandidates(
      state, dune, search_player, prior_eval, macro_cfg,
      ordered_candidates, candidate_priors, graft_actions, second_actions);
  DeduplicateExpandedMacroCandidates(
      state, search_player, eff_rollout_eval,
      ordered_candidates, candidate_priors, graft_actions, second_actions);

  const size_t K = ordered_candidates.size();
  std::vector<double> prior_penalty(K, 0.0);
  for (size_t c_idx = 1; c_idx < K; ++c_idx) {
    if (!candidate_priors.empty() && c_idx < candidate_priors.size()) {
      prior_penalty[c_idx] = ComputePriorPenaltyForCandidate(
          candidate_priors[0], candidate_priors[c_idx],
          prior_log_ratio_weight, gumbel_q_scale);
    }
  }

  setup.ordered_candidates = std::move(ordered_candidates);
  setup.candidate_priors = std::move(candidate_priors);
  setup.graft_actions = std::move(graft_actions);
  setup.second_actions = std::move(second_actions);
  setup.prior_penalty = std::move(prior_penalty);
  return setup;
}

inline void ResolveEffectiveEndgamePly2(
    const DuneImperiumState* dune,
    const EndgamePly2Config* ply2_cfg,
    bool has_deadline,
    double max_time_ms,
    const EndgamePly2Config*& eff_ply2_s1,
    const EndgamePly2Config*& eff_ply2_s2) {
  eff_ply2_s1 = nullptr;
  eff_ply2_s2 = nullptr;
  if (ply2_cfg != nullptr && ply2_cfg->enabled && dune != nullptr) {
    int max_vp = 0;
    for (int i = 0; i < 4; ++i) {
      max_vp = std::max(max_vp, dune->GetPlayerVp(i));
    }
    if (dune->GetCurrentRound() >= ply2_cfg->min_round ||
        max_vp >= ply2_cfg->min_table_vp) {
      if (!ply2_cfg->stage2_only && (!has_deadline || max_time_ms >= 5000.0)) {
        eff_ply2_s1 = ply2_cfg;
      }
      if (!has_deadline || max_time_ms >= 2500.0) {
        eff_ply2_s2 = ply2_cfg;
      }
    }
  }
}

struct SHStage1Means {
  double raw_mean_1 = 0.0;
  std::vector<double> mean_1;
  std::vector<double> mean_d_1;
};

inline SHStage1Means ComputeSHStage1Means(
    const std::vector<std::vector<double>>& per_candidate_rollouts,
    int r_stage1_done) {
  const size_t K = per_candidate_rollouts.size();
  SHStage1Means out;
  out.mean_1.assign(K, 0.0);
  out.mean_d_1.assign(K, 0.0);
  if (K == 0 || r_stage1_done <= 0) return out;

  double raw_sum = 0.0;
  for (int r = 0; r < r_stage1_done; ++r) {
    raw_sum += per_candidate_rollouts[0][r];
  }
  out.raw_mean_1 = raw_sum / r_stage1_done;
  out.mean_1[0] = out.raw_mean_1;
  for (size_t c_idx = 1; c_idx < K; ++c_idx) {
    double sum_u = 0.0;
    for (int r = 0; r < r_stage1_done; ++r) {
      sum_u += per_candidate_rollouts[c_idx][r];
    }
    out.mean_1[c_idx] = sum_u / r_stage1_done;
    out.mean_d_1[c_idx] = out.mean_1[c_idx] - out.raw_mean_1;
  }
  return out;
}

struct SHStage1GateOutcome {
  SHStage1Means means;
  size_t best_c_idx = 1;
  size_t second_best_c_idx = 0;
  bool activate_3arm = false;
  bool should_early_stop = false;
  const char* stop_reason = "";
};

inline SHStage1GateOutcome EvaluateSHStage1Gate(
    const std::vector<std::vector<double>>& per_candidate_rollouts,
    int r_stage1_done,
    const std::vector<double>& candidate_priors,
    const std::vector<double>& prior_penalty,
    double stage1_high_conf_prior_skip,
    bool full_clock_stage2,
    bool has_deadline,
    double max_time_ms,
    double stage1_elapsed_ms,
    int s1_waves_completed,
    const SHStage2Config& sh_s2_cfg,
    bool is_combat_or_commit = false,
    const std::vector<Action>* ordered_candidates = nullptr,
    const DuneImperiumState* dune = nullptr) {
  SHStage1GateOutcome out;
  out.means = ComputeSHStage1Means(per_candidate_rollouts, r_stage1_done);
  const size_t K = per_candidate_rollouts.size();

  double highest_penalized_adv_1 = -1e9;
  double second_highest_penalized_adv_1 = -1e9;
  for (size_t c_idx = 1; c_idx < K; ++c_idx) {
    const double penalized_adv_1 = out.means.mean_d_1[c_idx] - prior_penalty[c_idx];
    if (penalized_adv_1 > highest_penalized_adv_1) {
      if (highest_penalized_adv_1 > -1e8) {
        second_highest_penalized_adv_1 = highest_penalized_adv_1;
        out.second_best_c_idx = out.best_c_idx;
      }
      highest_penalized_adv_1 = penalized_adv_1;
      out.best_c_idx = c_idx;
    } else if (penalized_adv_1 > second_highest_penalized_adv_1) {
      second_highest_penalized_adv_1 = penalized_adv_1;
      out.second_best_c_idx = c_idx;
    }
  }

  out.activate_3arm =
      sh_s2_cfg.enable_three_arm_stage2 &&
      K >= 3 &&
      out.second_best_c_idx > 0 &&
      (highest_penalized_adv_1 - second_highest_penalized_adv_1) <=
          sh_s2_cfg.three_arm_max_s1_gap;

  const double best_challenger_adv_1 =
      out.means.mean_d_1[out.best_c_idx] - prior_penalty[out.best_c_idx];
  bool high_conf_skip = (stage1_high_conf_prior_skip > 0.0 &&
                         !candidate_priors.empty() &&
                         candidate_priors[0] >= stage1_high_conf_prior_skip &&
                         best_challenger_adv_1 <= 0.05);
  const bool best_is_combat_pair =
      (ordered_candidates != nullptr &&
       ordered_candidates->size() > out.best_c_idx)
          ? IsHighCertCombatOverridePair(
                dune, (*ordered_candidates)[0],
                (*ordered_candidates)[out.best_c_idx])
          : is_combat_or_commit;
  const bool high_cert_allowed =
      (sh_s2_cfg.high_cert_override_margin > 0.0) &&
      (!sh_s2_cfg.high_cert_combat_only || best_is_combat_pair);
  if (high_conf_skip && high_cert_allowed && r_stage1_done >= 2 &&
      out.best_c_idx < per_candidate_rollouts.size() &&
      best_challenger_adv_1 >= sh_s2_cfg.high_cert_override_margin) {
    const PairedEbDiffStats s1_best_stats = ComputePairedEbDiffStats(
        per_candidate_rollouts[out.best_c_idx].data(),
        per_candidate_rollouts[0].data(), r_stage1_done);
    if (s1_best_stats.t_stat >= 1.5) {
      high_conf_skip = false;
    }
  }
  const bool standard_early_stop = (!full_clock_stage2 && best_challenger_adv_1 <= 0.0);
  const double est_s2_one_wave_ms =
      (s1_waves_completed > 0)
          ? (0.60 * (stage1_elapsed_ms / static_cast<double>(s1_waves_completed)))
          : 0.0;
  const bool tight_clock_futile_stop =
      (full_clock_stage2 && has_deadline && max_time_ms < 4800.0 &&
       ((r_stage1_done >= 16 && best_challenger_adv_1 <= -0.10) ||
        (stage1_elapsed_ms >= 0.68 * max_time_ms && best_challenger_adv_1 <= 0.0) ||
        (est_s2_one_wave_ms > 0.0 &&
         (max_time_ms - stage1_elapsed_ms) < est_s2_one_wave_ms)));

  const int stage1_futility_min_w = std::max(2, sh_s2_cfg.stage1_futility_min_worlds);
  const bool stage1_futility_stop =
      (sh_s2_cfg.stage1_futility_stop_margin > -1e8 &&
       r_stage1_done >= stage1_futility_min_w &&
       best_challenger_adv_1 <= sh_s2_cfg.stage1_futility_stop_margin);

  if (standard_early_stop || high_conf_skip || tight_clock_futile_stop ||
      stage1_futility_stop) {
    out.should_early_stop = true;
    out.stop_reason = high_conf_skip
        ? "stage1_high_conf_skip"
        : ((standard_early_stop || tight_clock_futile_stop)
               ? "early_stop"
               : "stage1_futility_stop");
  }
  return out;
}

inline PonderChunkResult RunSHPonderChunk(
    const State& state,
    Player search_player,
    ResumableSHPonderState& pstate,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    BatchedNNEvaluator* prior_eval_override,
    double chunk_ms,
    int reference_rollouts_per_action,
    double min_override_margin,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kSequential,
    int fixed_top_k = 0,
    int max_inflight_worlds = 32,
    bool full_clock_stage2 = false,
    double prior_log_ratio_weight = 0.0,
    double stage1_high_conf_prior_skip = 0.0,
    bool all_buy_candidates = false,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true,
    const MacroSpaceConfig& macro_cfg = {},
    const EndgamePly2Config* ply2_cfg = nullptr,
    const IntrigueBeliefConfig* belief_cfg = nullptr,
    bool rescue_optional_abilities = false,
    const SHStage2Config& sh_s2_cfg = {}) {
  if (fixed_top_k == 1) {
    SpielFatalError("RunSHPonderChunk: fixed_top_k cannot be 1 (requires at least 2 candidates).");
  }
  if (pstate.early_stopped || pstate.s2_converged) {
    return {0, pstate.s1_worlds_done, pstate.s2_worlds_done,
            pstate.s1_finished, true, 0.0};
  }

  const auto chunk_t0 = std::chrono::steady_clock::now();
  const auto* dune = dynamic_cast<const DuneImperiumState*>(&state);
  BatchedNNEvaluator* prior_eval = (prior_eval_override != nullptr)
      ? prior_eval_override
      : (evaluators.empty() ? nullptr : evaluators.front().get());

  if (pstate.ordered_candidates.empty()) {
    const auto legal = state.LegalActions();
    if (legal.size() <= 1 || evaluators.empty() || prior_eval == nullptr) {
      pstate.s1_finished = true;
      pstate.early_stopped = true;
      pstate.early_stop_reason = "forced_or_empty";
      return {0, 0, 0, true, true, 0.0};
    }
    pstate.raw_prior = prior_eval->Prior(state);
    const auto sorted_by_prior = GetSortedCandidatesByPrior(pstate.raw_prior, legal);
    if (sorted_by_prior.size() <= 1) {
      pstate.s1_finished = true;
      pstate.early_stopped = true;
      pstate.early_stop_reason = "single_candidate";
      return {0, 0, 0, true, true, 0.0};
    }
    SHCandidateSetup setup = BuildSHCandidateSetup(
        state, dune, search_player, legal, pstate.raw_prior, sorted_by_prior,
        prior_eval, fixed_top_k, all_buy_candidates, rescue_optional_abilities,
        kInvalidAction, macro_cfg, prior_log_ratio_weight,
        stage1_high_conf_prior_skip,
        evaluators.empty() ? prior_eval : evaluators.front().get(),
        sh_s2_cfg.gumbel_q_scale,
        sh_s2_cfg.high_cert_override_margin > 0.0);
    if (setup.ordered_candidates.size() <= 1) {
      pstate.s1_finished = true;
      pstate.early_stopped = true;
      pstate.early_stop_reason = "single_candidate";
      return {0, 0, 0, true, true, 0.0};
    }
    pstate.is_combat_or_commit = IsCombatOrCommitState(dune, legal);
    pstate.hybrid_terminal_alpha =
        ResolveHybridTerminalAlpha(state, dune, legal, sh_s2_cfg);
    pstate.ordered_candidates = std::move(setup.ordered_candidates);
    pstate.candidate_priors = std::move(setup.candidate_priors);
    pstate.prior_penalty = std::move(setup.prior_penalty);
    pstate.graft_actions = std::move(setup.graft_actions);
    pstate.second_actions = std::move(setup.second_actions);
    const size_t K = pstate.ordered_candidates.size();
    pstate.s1_target_worlds =
        std::max(2, (3 * reference_rollouts_per_action) / 2 / static_cast<int>(K));
    pstate.per_candidate_rollouts.assign(K, {});
    pstate.tree = std::make_unique<TurnSearchTree>();
    pstate.tree->BindPublicCardKnowledge(state);
  }

  if (!pstate.tree) {
    pstate.tree = std::make_unique<TurnSearchTree>();
    pstate.tree->BindPublicCardKnowledge(state);
  }

  const EndgamePly2Config* eff_ply2_s1 = nullptr;
  const EndgamePly2Config* eff_ply2_s2 = nullptr;
  ResolveEffectiveEndgamePly2(
      dune, ply2_cfg, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
      eff_ply2_s1, eff_ply2_s2);

  auto run_wave_with_progress = [&](const std::vector<size_t>& cand_indices,
                                    int wave_worlds,
                                    int& seed_offset,
                                    int inflight_cap,
                                    const EndgamePly2Config* eff_ply2,
                                    int& sims_added) {
    const auto deadline = (wave_worlds <= 2)
        ? std::chrono::steady_clock::time_point::max()
        : (std::chrono::steady_clock::now() +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(
               std::chrono::duration<double, std::milli>(std::max(chunk_ms * 1.5, 500.0))));
    int kept = RunClockedPairedRolloutStage(
        state, dune, search_player, evaluators, pstate.ordered_candidates,
        cand_indices, wave_worlds, seed_offset, pstate.decision_seed, crn_mode,
        /*sample_opponent_leader_draft=*/false, deadline, pstate.tree.get(),
        pstate.per_candidate_rollouts, sims_added,
        std::min(inflight_cap, wave_worlds), /*resample_from_infostate=*/true,
        &pstate.second_actions, &pstate.graft_actions, win_speed_tiebreak_eps,
        eff_ply2, belief_cfg, /*cancel_flag=*/nullptr,
        /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
        pstate.hybrid_terminal_alpha);
    seed_offset += (kept > 0) ? kept : wave_worlds;
    if (wave_worlds > 2 && kept == 0) {
      kept = RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, pstate.ordered_candidates,
          cand_indices, /*planned_worlds=*/1, seed_offset, pstate.decision_seed,
          crn_mode, /*sample_opponent_leader_draft=*/false,
          std::chrono::steady_clock::time_point::max(), pstate.tree.get(),
          pstate.per_candidate_rollouts, sims_added, 1,
          /*resample_from_infostate=*/true, &pstate.second_actions,
          &pstate.graft_actions, win_speed_tiebreak_eps, eff_ply2, belief_cfg,
          /*cancel_flag=*/nullptr, /*out_next_round_probes=*/nullptr,
          /*capture_boundary_obs=*/false, pstate.hybrid_terminal_alpha);
      seed_offset += (kept > 0) ? kept : 1;
    }
  };

  const size_t K = pstate.ordered_candidates.size();
  const bool caller_small_cap =
      (max_inflight_worlds > 0 && max_inflight_worlds < 64);

  if (!pstate.s1_finished) {
    const int rem_s1 = std::max(0, pstate.s1_target_worlds - pstate.s1_worlds_done);
    int sims_added = 0;
    if (rem_s1 > 0) {
      int wave_worlds = std::min(rem_s1, 2);
      if (pstate.s1_worlds_done > 0 && pstate.s1_elapsed_ms > 0.0) {
        const double ms_per_sim =
            pstate.s1_elapsed_ms /
            static_cast<double>(K * static_cast<size_t>(pstate.s1_worlds_done));
        wave_worlds = std::clamp(
            static_cast<int>(chunk_ms / std::max(0.05, static_cast<double>(K) * ms_per_sim)),
            1, std::min(rem_s1, 16));
      }
      std::vector<size_t> candidate_indices(K);
      std::iota(candidate_indices.begin(), candidate_indices.end(), 0);
      const int s1_eval_scale =
          std::max<int>(1, static_cast<int>(evaluators.size()));
      const int s1_inflight = caller_small_cap
          ? max_inflight_worlds
          : (full_clock_stage2
                 ? std::min(128 * s1_eval_scale,
                            std::max(max_inflight_worlds,
                                     (256 * s1_eval_scale) / static_cast<int>(K)))
                 : max_inflight_worlds);
      run_wave_with_progress(candidate_indices, wave_worlds, pstate.s1_seed_offset,
                             s1_inflight, eff_ply2_s1, sims_added);
    }
    pstate.s1_worlds_done = pstate.per_candidate_rollouts.empty()
        ? 0 : static_cast<int>(pstate.per_candidate_rollouts[0].size());
    const double chunk_elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - chunk_t0).count();
    pstate.s1_elapsed_ms += chunk_elapsed_ms;
    if (pstate.s1_worlds_done >= pstate.s1_target_worlds) {
      pstate.s1_finished = true;
      const SHStage1GateOutcome gate = EvaluateSHStage1Gate(
          pstate.per_candidate_rollouts, pstate.s1_worlds_done,
          pstate.candidate_priors, pstate.prior_penalty,
          stage1_high_conf_prior_skip, full_clock_stage2,
          /*has_deadline=*/false, /*max_time_ms=*/-1.0, pstate.s1_elapsed_ms,
          /*s1_waves_completed=*/0, sh_s2_cfg, pstate.is_combat_or_commit,
          &pstate.ordered_candidates, dune);
      pstate.best_c_idx = gate.best_c_idx;
      pstate.second_best_c_idx = gate.second_best_c_idx;
      pstate.activate_3arm = gate.activate_3arm;
      pstate.early_stopped = gate.should_early_stop;
      pstate.early_stop_reason = gate.stop_reason;
      pstate.s2_seed_offset = std::max(pstate.s1_target_worlds, pstate.s1_seed_offset);
      pstate.active_s2_cands = gate.activate_3arm
          ? std::vector<size_t>{0, gate.best_c_idx, gate.second_best_c_idx}
          : std::vector<size_t>{0, gate.best_c_idx};
    }
    return {sims_added, pstate.s1_worlds_done, pstate.s2_worlds_done,
            pstate.s1_finished, pstate.early_stopped, chunk_elapsed_ms};
  }

  constexpr int kMaxPonderStage2Worlds = 512;
  if (pstate.s2_worlds_done >= kMaxPonderStage2Worlds) {
    pstate.s2_converged = true;
    return {0, pstate.s1_worlds_done, pstate.s2_worlds_done, true, true, 0.0};
  }

  double ms_per_sim = 5.0;
  if (pstate.s2_worlds_done > 0 && pstate.s2_elapsed_ms > 0.0) {
    ms_per_sim = pstate.s2_elapsed_ms /
                 static_cast<double>(std::max<size_t>(1, pstate.active_s2_cands.size()) *
                                     static_cast<size_t>(pstate.s2_worlds_done));
  } else if (pstate.s1_worlds_done > 0 && pstate.s1_elapsed_ms > 0.0) {
    ms_per_sim = pstate.s1_elapsed_ms /
                 static_cast<double>(K * static_cast<size_t>(pstate.s1_worlds_done));
  }

  const int rem_s2 = kMaxPonderStage2Worlds - pstate.s2_worlds_done;
  const int wave_worlds = std::clamp(
      static_cast<int>(chunk_ms / std::max(0.05, static_cast<double>(pstate.active_s2_cands.size()) * ms_per_sim)),
      1, std::min(rem_s2, 32));
  const int worker_s2_cap = 128 * std::max<int>(1, static_cast<int>(evaluators.size()));
  const int s2_inflight = std::min(
      worker_s2_cap,
      caller_small_cap ? max_inflight_worlds : std::max(max_inflight_worlds, 128));

  int sims_added = 0;
  run_wave_with_progress(pstate.active_s2_cands, wave_worlds, pstate.s2_seed_offset,
                         s2_inflight, eff_ply2_s2, sims_added);
  pstate.s2_worlds_done =
      static_cast<int>(pstate.per_candidate_rollouts[0].size()) - pstate.s1_worlds_done;
  const double chunk_elapsed_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - chunk_t0).count();
  pstate.s2_elapsed_ms += chunk_elapsed_ms;

  TryPruneThreeArmStage2(
      pstate.active_s2_cands, pstate.per_candidate_rollouts,
      pstate.s1_worlds_done, pstate.s2_worlds_done,
      pstate.prior_penalty[pstate.best_c_idx],
      pstate.prior_penalty[pstate.second_best_c_idx], sh_s2_cfg);

  const double effective_min_override_margin = std::max(
      0.0, (min_override_margin != 0.15) ? min_override_margin
                                         : sh_s2_cfg.min_override_margin);
  const SHStage1Means s1_means =
      ComputeSHStage1Means(pstate.per_candidate_rollouts, pstate.s1_worlds_done);
  const double base_s2_margin_est = ComputeEffectiveOverrideMargin(
      effective_min_override_margin, s1_means.raw_mean_1,
      win_speed_tiebreak_eps, ceiling_aware_margin);
  if (ShouldEarlyStopTwoArmStage2(
          pstate.active_s2_cands, pstate.per_candidate_rollouts,
          pstate.s1_worlds_done, pstate.s2_worlds_done, base_s2_margin_est,
          pstate.prior_penalty[pstate.best_c_idx], pstate.second_best_c_idx,
          pstate.prior_penalty[pstate.second_best_c_idx], sh_s2_cfg,
          pstate.is_combat_or_commit, &pstate.ordered_candidates, dune) ||
      pstate.s2_worlds_done >= kMaxPonderStage2Worlds) {
    pstate.s2_converged = true;
  }

  return {sims_added, pstate.s1_worlds_done, pstate.s2_worlds_done,
          true, pstate.s2_converged, chunk_elapsed_ms};
}

inline CompoundSearchDecisionResult SuccessiveHalvingRolloutSearchDecision(
    const State& state,
    Player search_player,
    TurnSearchTree* turn_tree,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    int reference_rollouts_per_action,
    double min_override_margin,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode = SearchRolloutCrnMode::kSequential,
    bool unbiased_stage2_gate = false,
    double max_time_ms = -1.0,
    int fixed_top_k = 0,
    int max_inflight_worlds = 32,
    bool use_bounded_pool_when_unclocked = false,
    bool full_clock_stage2 = false,
    double prior_log_ratio_weight = 0.0,
    double stage1_high_conf_prior_skip = 0.0,
    const ActionsAndProbs* precomputed_raw_prior = nullptr,
    bool all_buy_candidates = false,
    double win_speed_tiebreak_eps = 0.0,
    bool ceiling_aware_margin = true,
    const MacroSpaceConfig& macro_cfg = {},
    Action forced_include_action = kInvalidAction,
    BatchedNNEvaluator* prior_eval_override = nullptr,
    const EndgamePly2Config* ply2_cfg = nullptr,
    const IntrigueBeliefConfig* belief_cfg = nullptr,
    bool rescue_optional_abilities = false,
    const SHStage2Config& sh_s2_cfg = {},
    const ResumableSHPonderState* resume_state = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr) {
  if (turn_tree != nullptr) turn_tree->BindPublicCardKnowledge(state);
  if (fixed_top_k == 1) {
    SpielFatalError("SuccessiveHalvingRolloutSearchDecision: fixed_top_k cannot be 1 (requires at least 2 candidates).");
  }
  const auto legal = state.LegalActions();
  if (legal.empty()) return {kInvalidAction, false, 0.0, 0.0, 0, 0, {}, {}};
  if (legal.size() == 1) return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  if (evaluators.empty()) {
    return {legal.front(), false, 0.0, 0.0, 0, 0, {}, {}};
  }
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    CompoundSearchDecisionResult res;
    res.action = legal.front();
    res.termination_reason = "cancelled";
    return res;
  }

  const ActionsAndProbs raw_prior =
      (precomputed_raw_prior != nullptr && !precomputed_raw_prior->empty())
          ? *precomputed_raw_prior
          : evaluators.front()->Prior(state);
  const auto sorted_by_prior = GetSortedCandidatesByPrior(raw_prior, legal);
  if (sorted_by_prior.size() <= 1) {
    Action raw_action = sorted_by_prior.empty() ? legal.front() : sorted_by_prior.front().first;
    return {raw_action, false, 0.0, 0.0, 0, 0, {}, {}};
  }

  BatchedNNEvaluator* prior_eval = (prior_eval_override != nullptr)
      ? prior_eval_override
      : (evaluators.empty() ? nullptr : evaluators.front().get());

  const auto* dune = dynamic_cast<const DuneImperiumState*>(&state);
  const bool is_combat_or_commit = IsCombatOrCommitState(dune, legal);
  const double hybrid_terminal_alpha =
      ResolveHybridTerminalAlpha(state, dune, legal, sh_s2_cfg);
  SHCandidateSetup setup = BuildSHCandidateSetup(
      state, dune, search_player, legal, raw_prior, sorted_by_prior,
      prior_eval, fixed_top_k, all_buy_candidates, rescue_optional_abilities,
      forced_include_action, macro_cfg, prior_log_ratio_weight,
      stage1_high_conf_prior_skip,
      evaluators.empty() ? prior_eval : evaluators.front().get(),
      sh_s2_cfg.gumbel_q_scale,
      sh_s2_cfg.high_cert_override_margin > 0.0);
  std::vector<Action>& ordered_candidates = setup.ordered_candidates;
  std::vector<double>& candidate_priors = setup.candidate_priors;
  std::vector<Action>& graft_actions = setup.graft_actions;
  std::vector<Action>& second_actions = setup.second_actions;
  std::vector<double>& prior_penalty = setup.prior_penalty;
  stage1_high_conf_prior_skip = setup.eff_stage1_high_conf_prior_skip;

  if (ordered_candidates.size() <= 1) {
    const Action raw_action = ordered_candidates.empty()
                                  ? (sorted_by_prior.empty()
                                         ? legal.front()
                                         : sorted_by_prior.front().first)
                                  : ordered_candidates.front();
    const double raw_prob =
        candidate_priors.empty() ? 1.0 : candidate_priors.front();
    return MakeSingleCandidateDecisionResult(raw_action, raw_prob);
  }

  const size_t K = ordered_candidates.size();
  const Action raw_action = ordered_candidates[0];

  int prior_rollouts_reused = 0;
  if (turn_tree != nullptr) {
    for (Action cand_a : ordered_candidates) {
      prior_rollouts_reused += turn_tree->GetVisits(cand_a);
    }
  }

  const bool can_resume =
      (resume_state != nullptr &&
       resume_state->ordered_candidates == ordered_candidates &&
       resume_state->graft_actions == graft_actions &&
       resume_state->second_actions == second_actions &&
       resume_state->per_candidate_rollouts.size() == K &&
       resume_state->s1_worlds_done > 0);
  if (can_resume) {
    decision_seed = resume_state->decision_seed;
  }

  TurnSearchTree local_tree;
  TurnSearchTree* active_tree = (turn_tree != nullptr) ? turn_tree : &local_tree;

  const int total_budget = 3 * reference_rollouts_per_action;
  const int stage1_budget = total_budget / 2;
  const int r_stage1 = std::max(2, stage1_budget / static_cast<int>(K));

  std::vector<std::vector<double>> per_candidate_rollouts(K);
  if (can_resume) {
    per_candidate_rollouts = resume_state->per_candidate_rollouts;
    int ponder_rollouts_reused = 0;
    for (const auto& vec : per_candidate_rollouts) {
      ponder_rollouts_reused += static_cast<int>(vec.size());
    }
    prior_rollouts_reused = std::max(prior_rollouts_reused, ponder_rollouts_reused);
  } else {
    for (size_t c_idx = 0; c_idx < K; ++c_idx) {
      per_candidate_rollouts[c_idx].reserve(r_stage1);
    }
  }

  int new_rollouts_executed = 0;
  const bool has_deadline = (max_time_ms > 0.0);
  const bool use_bounded_stage = has_deadline || use_bounded_pool_when_unclocked;
  const auto start_time = std::chrono::steady_clock::now();
  const double s1_frac_cfg = std::clamp(sh_s2_cfg.stage1_budget_frac, 0.20, 0.75);
  const double s1_deadline_frac = full_clock_stage2
      ? ((has_deadline && max_time_ms <= 2500.0) ? std::max(0.62, s1_frac_cfg) : s1_frac_cfg)
      : 0.50;
  const double final_deadline_frac = 1.00;
  const auto stage1_deadline = has_deadline
      ? (start_time +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
             std::chrono::duration<double, std::milli>(s1_deadline_frac * max_time_ms)))
      : (use_bounded_pool_when_unclocked
             ? std::chrono::steady_clock::time_point::max()
             : std::chrono::steady_clock::time_point{});
  const auto final_deadline = has_deadline
      ? (start_time +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
             std::chrono::duration<double, std::milli>(final_deadline_frac * max_time_ms)))
      : (use_bounded_pool_when_unclocked
             ? std::chrono::steady_clock::time_point::max()
             : std::chrono::steady_clock::time_point{});

  const EndgamePly2Config* eff_ply2_s1 = nullptr;
  const EndgamePly2Config* eff_ply2_s2 = nullptr;
  ResolveEffectiveEndgamePly2(
      dune, ply2_cfg, has_deadline, max_time_ms, eff_ply2_s1, eff_ply2_s2);

  int stage1_planned_worlds = r_stage1;
  int stage1_kept_worlds = 0;
  int s1_waves_completed = 0;
  int r_stage1_done = 0;
  double stage1_elapsed_ms = 0.0;
  int stage1_rollouts_executed = 0;
  SHStage1Means s1_means;
  size_t best_c_idx = 1;
  size_t second_best_c_idx = 0;
  bool activate_3arm = false;
  int s2_seed_start = r_stage1;
  double s1_ms_per_sim_override = -1.0;

  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return BuildCompoundSearchResult(
        raw_action, false, 0.0, 0.0,
        prior_rollouts_reused, /*new_rollouts_executed=*/0,
        ordered_candidates, std::vector<double>(K, 0.0), per_candidate_rollouts,
        r_stage1, /*stage1_kept_worlds=*/0,
        /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
        /*stage1_rollouts_executed=*/0, /*stage2_rollouts_executed=*/0,
        /*stage1_elapsed_ms=*/0.0, /*stage2_elapsed_ms=*/0.0,
        "cancelled", graft_actions[0], second_actions[0]);
  }

  if (can_resume && resume_state->s1_finished && resume_state->early_stopped) {
    r_stage1_done = resume_state->s1_worlds_done;
    s1_means = ComputeSHStage1Means(per_candidate_rollouts, r_stage1_done);
    const char* stop_reason = resume_state->early_stop_reason.empty()
        ? "early_stop"
        : resume_state->early_stop_reason.c_str();
    return BuildCompoundSearchResult(
        raw_action, false, s1_means.raw_mean_1, s1_means.raw_mean_1,
        prior_rollouts_reused, /*new_rollouts_executed=*/0,
        ordered_candidates, s1_means.mean_1, per_candidate_rollouts,
        r_stage1_done, r_stage1_done,
        /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
        /*stage1_rollouts_executed=*/0, /*stage2_rollouts_executed=*/0,
        /*stage1_elapsed_ms=*/0.0, /*stage2_elapsed_ms=*/0.0,
        stop_reason, graft_actions[0], second_actions[0]);
  }

  if (can_resume && resume_state->s1_finished) {
    r_stage1_done = resume_state->s1_worlds_done;
    stage1_planned_worlds = r_stage1_done;
    stage1_kept_worlds = r_stage1_done;
    s1_means = ComputeSHStage1Means(per_candidate_rollouts, r_stage1_done);
    best_c_idx = (resume_state->best_c_idx < K && resume_state->best_c_idx > 0)
        ? resume_state->best_c_idx : 1;
    second_best_c_idx = (resume_state->second_best_c_idx < K)
        ? resume_state->second_best_c_idx : 0;
    activate_3arm = resume_state->activate_3arm &&
                    second_best_c_idx > 0 && second_best_c_idx != best_c_idx;
    s2_seed_start = resume_state->s2_seed_offset;
    if (resume_state->s1_elapsed_ms > 0.0) {
      s1_ms_per_sim_override =
          resume_state->s1_elapsed_ms /
          std::max(1.0, static_cast<double>(K * r_stage1_done));
    }
  } else {
    const auto s1_t0 = std::chrono::steady_clock::now();
    const int pre_s1 = can_resume ? resume_state->s1_worlds_done : 0;
    const int eff_r_stage1 = std::max(r_stage1, pre_s1);
    stage1_planned_worlds = eff_r_stage1;
    const int s1_seed_offset_init = can_resume ? resume_state->s1_seed_offset : 0;

    // --- STAGE 1: Broad Screen ---
    if (!use_bounded_stage) {
      std::vector<size_t> candidate_indices(K);
      std::iota(candidate_indices.begin(), candidate_indices.end(), 0);
      const int rem_s1 = std::max(0, eff_r_stage1 - pre_s1);
      if (rem_s1 > 0) {
        if (!can_resume) {
          RunUnboundedPairedRolloutTasks(
              state, dune, search_player, evaluators, ordered_candidates,
              candidate_indices, eff_r_stage1, /*world_seed_offset=*/0,
              decision_seed, crn_mode, active_tree, per_candidate_rollouts,
              new_rollouts_executed, second_actions, graft_actions,
              win_speed_tiebreak_eps, eff_ply2_s1, belief_cfg,
              hybrid_terminal_alpha);
        } else {
          RunClockedPairedRolloutStage(
              state, dune, search_player, evaluators, ordered_candidates,
              candidate_indices, rem_s1, /*world_seed_offset=*/s1_seed_offset_init,
              decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
              std::chrono::steady_clock::time_point::max(), active_tree,
              per_candidate_rollouts, new_rollouts_executed,
              std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
              &second_actions, &graft_actions, win_speed_tiebreak_eps,
              eff_ply2_s1, belief_cfg, cancel_flag,
              /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
              hybrid_terminal_alpha);
        }
      }
    } else {
      s1_waves_completed = RunSHStage1ClockedWaves(
          state, dune, search_player, evaluators, ordered_candidates,
          eff_r_stage1, decision_seed, crn_mode, has_deadline, full_clock_stage2,
          max_time_ms, s1_deadline_frac, start_time, stage1_deadline,
          final_deadline, s1_t0, max_inflight_worlds, active_tree,
          per_candidate_rollouts, new_rollouts_executed, second_actions,
          graft_actions, win_speed_tiebreak_eps, eff_ply2_s1, belief_cfg,
          s1_seed_offset_init, cancel_flag, hybrid_terminal_alpha);
    }

    const auto s1_t1 = std::chrono::steady_clock::now();
    stage1_elapsed_ms =
        std::chrono::duration<double, std::milli>(s1_t1 - s1_t0).count();
    stage1_rollouts_executed = new_rollouts_executed;

    r_stage1_done = per_candidate_rollouts.empty()
        ? 0
        : static_cast<int>(per_candidate_rollouts[0].size());
    stage1_kept_worlds = r_stage1_done;

    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      const SHStage1Means cancelled_means =
          ComputeSHStage1Means(per_candidate_rollouts, r_stage1_done);
      return BuildCompoundSearchResult(
          raw_action, false, cancelled_means.raw_mean_1, cancelled_means.raw_mean_1,
          prior_rollouts_reused, new_rollouts_executed,
          ordered_candidates, cancelled_means.mean_1, per_candidate_rollouts,
          stage1_planned_worlds, stage1_kept_worlds,
          /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
          stage1_rollouts_executed, /*stage2_rollouts_executed=*/0,
          stage1_elapsed_ms, /*stage2_elapsed_ms=*/0.0,
          "cancelled", graft_actions[0], second_actions[0]);
    }

    if (r_stage1_done < 2) {
      double raw_mean = (r_stage1_done > 0) ? per_candidate_rollouts[0][0] : 0.0;
      std::vector<double> candidate_means(K, 0.0);
      if (r_stage1_done > 0) {
        for (size_t c_idx = 0; c_idx < K; ++c_idx) {
          candidate_means[c_idx] = per_candidate_rollouts[c_idx][0];
        }
      }
      return BuildCompoundSearchResult(
          raw_action, false, raw_mean, raw_mean,
          prior_rollouts_reused, new_rollouts_executed,
          ordered_candidates, candidate_means, per_candidate_rollouts,
          stage1_planned_worlds, stage1_kept_worlds,
          /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
          stage1_rollouts_executed, /*stage2_rollouts_executed=*/0,
          stage1_elapsed_ms, /*stage2_elapsed_ms=*/0.0,
          "stage1_starved", graft_actions[0], second_actions[0]);
    }

    const SHStage1GateOutcome gate = EvaluateSHStage1Gate(
        per_candidate_rollouts, r_stage1_done, candidate_priors, prior_penalty,
        stage1_high_conf_prior_skip, full_clock_stage2, has_deadline,
        max_time_ms, stage1_elapsed_ms, s1_waves_completed, sh_s2_cfg,
        is_combat_or_commit, &ordered_candidates, dune);
    s1_means = gate.means;
    best_c_idx = gate.best_c_idx;
    second_best_c_idx = gate.second_best_c_idx;
    activate_3arm = gate.activate_3arm;

    if (gate.should_early_stop) {
      return BuildCompoundSearchResult(
          raw_action, false, s1_means.raw_mean_1, s1_means.raw_mean_1,
          prior_rollouts_reused, new_rollouts_executed,
          ordered_candidates, s1_means.mean_1, per_candidate_rollouts,
          stage1_planned_worlds, stage1_kept_worlds,
          /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
          stage1_rollouts_executed, /*stage2_rollouts_executed=*/0,
          stage1_elapsed_ms, /*stage2_elapsed_ms=*/0.0,
          gate.stop_reason,
          graft_actions[0], second_actions[0]);
    }

    if (can_resume) {
      s2_seed_start = std::max(
          eff_r_stage1, s1_seed_offset_init + (r_stage1_done - pre_s1));
      if (resume_state->s1_elapsed_ms > 0.0) {
        s1_ms_per_sim_override =
            (resume_state->s1_elapsed_ms + stage1_elapsed_ms) /
            std::max(1.0, static_cast<double>(K * r_stage1_done));
      }
    } else {
      s2_seed_start = r_stage1;
    }
  }

  const double raw_mean_1 = s1_means.raw_mean_1;
  const std::vector<double>& mean_1 = s1_means.mean_1;

  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return BuildCompoundSearchResult(
        raw_action, false, raw_mean_1, raw_mean_1,
        prior_rollouts_reused, new_rollouts_executed,
        ordered_candidates, mean_1, per_candidate_rollouts,
        stage1_planned_worlds, stage1_kept_worlds,
        /*stage2_planned_worlds=*/0, /*stage2_kept_worlds=*/0,
        stage1_rollouts_executed, /*stage2_rollouts_executed=*/0,
        stage1_elapsed_ms, /*stage2_elapsed_ms=*/0.0,
        "cancelled", graft_actions[0], second_actions[0]);
  }

  const double effective_min_override_margin = std::max(
      0.0, (min_override_margin != 0.15) ? min_override_margin
                                         : sh_s2_cfg.min_override_margin);

  // --- STAGE 2: Deep Finale ---
  double effective_max_time_ms = max_time_ms;
  auto effective_final_deadline = final_deadline;
  if (full_clock_stage2 && has_deadline &&
      sh_s2_cfg.extended_max_time_ms > max_time_ms + 1.0 &&
      r_stage1_done >= 2 && best_c_idx > 0 && best_c_idx < K) {
    const double best_adv_1 =
        s1_means.mean_d_1[best_c_idx] - prior_penalty[best_c_idx];
    const double eff_margin_s1 = ComputeEffectiveOverrideMargin(
        effective_min_override_margin, raw_mean_1, win_speed_tiebreak_eps,
        ceiling_aware_margin);
    if (ShouldExtendCloseRootStage2(
            best_adv_1, eff_margin_s1, sh_s2_cfg.close_root_s1_gap)) {
      effective_max_time_ms = sh_s2_cfg.extended_max_time_ms;
      effective_final_deadline =
          start_time +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double, std::milli>(
                  final_deadline_frac * effective_max_time_ms));
    }
  }
  const int stage2_budget = std::max(2, total_budget - static_cast<int>(K) * r_stage1);
  int r_stage2 = std::max(2, stage2_budget / 2);
  if (full_clock_stage2 && has_deadline &&
      (stage1_elapsed_ms > 0.0 || s1_ms_per_sim_override > 0.0)) {
    const double s1_ms_per_sim = (s1_ms_per_sim_override > 0.0)
        ? s1_ms_per_sim_override
        : (stage1_elapsed_ms / std::max(1.0, static_cast<double>(K * r_stage1_done)));
    const double rem_stage2_ms =
        std::max(0.0, 0.968 * effective_max_time_ms - stage1_elapsed_ms);
    const double est_s2_sims = rem_stage2_ms / std::max(0.1, s1_ms_per_sim);
    r_stage2 = std::max(2, static_cast<int>(est_s2_sims / 2.0));
  }
  const std::array<size_t, 2> finalists = {0, best_c_idx};

  const int already_s2 =
      std::max(0, static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done);
  int stage2_planned_worlds = std::max(r_stage2, already_s2);
  int stage2_kept_worlds = 0;
  const auto s2_t0 = std::chrono::steady_clock::now();

  if (can_resume && resume_state->s1_finished && resume_state->s2_converged) {
    stage2_planned_worlds = already_s2;
  } else if (!use_bounded_stage) {
    if (can_resume && resume_state->s1_finished) {
      std::vector<size_t> stage2_cands = resume_state->active_s2_cands;
      if (stage2_cands.empty()) {
        stage2_cands = activate_3arm
            ? std::vector<size_t>{0, best_c_idx, second_best_c_idx}
            : std::vector<size_t>{0, best_c_idx};
      }
      if (stage2_cands.size() <= 2) {
        const int rem_s2 = std::max(0, r_stage2 - already_s2);
        if (rem_s2 > 0) {
          RunClockedPairedRolloutStage(
              state, dune, search_player, evaluators, ordered_candidates,
              stage2_cands, rem_s2, /*world_seed_offset=*/s2_seed_start,
              decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
              std::chrono::steady_clock::time_point::max(), active_tree,
              per_candidate_rollouts, new_rollouts_executed,
              std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
              &second_actions, &graft_actions, win_speed_tiebreak_eps,
              eff_ply2_s2, belief_cfg, cancel_flag,
              /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
              hybrid_terminal_alpha);
        }
      } else {
        const int r_stage2_3 = std::max(2, stage2_budget / 3);
        const int prune_thresh = std::max(2, sh_s2_cfg.three_arm_min_prune_worlds);
        int cur_seed = s2_seed_start;
        if (already_s2 < prune_thresh && r_stage2_3 > already_s2) {
          const int r_prune_rem =
              std::min(r_stage2_3 - already_s2, prune_thresh - already_s2);
          RunClockedPairedRolloutStage(
              state, dune, search_player, evaluators, ordered_candidates,
              stage2_cands, r_prune_rem, /*world_seed_offset=*/cur_seed,
              decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
              std::chrono::steady_clock::time_point::max(), active_tree,
              per_candidate_rollouts, new_rollouts_executed,
              std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
              &second_actions, &graft_actions, win_speed_tiebreak_eps,
              eff_ply2_s2, belief_cfg, cancel_flag,
              /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
              hybrid_terminal_alpha);
          cur_seed += r_prune_rem;
        }
        const int s2_after_prune =
            static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done;
        const size_t prev_sz = stage2_cands.size();
        TryPruneThreeArmStage2(
            stage2_cands, per_candidate_rollouts, r_stage1_done, s2_after_prune,
            prior_penalty[best_c_idx], prior_penalty[second_best_c_idx], sh_s2_cfg);
        int r_rem = 0;
        if (prev_sz == 3 && stage2_cands.size() == 2) {
          const int rem_budget = std::max(0, stage2_budget - 3 * s2_after_prune);
          r_rem = rem_budget / 2;
        } else {
          r_rem = std::max(0, r_stage2_3 - s2_after_prune);
        }
        if (r_rem > 0 &&
            !(cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
          RunClockedPairedRolloutStage(
              state, dune, search_player, evaluators, ordered_candidates,
              stage2_cands, r_rem, /*world_seed_offset=*/cur_seed,
              decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
              std::chrono::steady_clock::time_point::max(), active_tree,
              per_candidate_rollouts, new_rollouts_executed,
              std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
              &second_actions, &graft_actions, win_speed_tiebreak_eps,
              eff_ply2_s2, belief_cfg, cancel_flag,
              /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
              hybrid_terminal_alpha);
        }
        stage2_planned_worlds = s2_after_prune + r_rem;
      }
    } else if (!activate_3arm) {
      std::vector<size_t> stage2_cands(finalists.begin(), finalists.end());
      if (can_resume) {
        RunClockedPairedRolloutStage(
            state, dune, search_player, evaluators, ordered_candidates,
            stage2_cands, r_stage2, /*world_seed_offset=*/s2_seed_start,
            decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
            std::chrono::steady_clock::time_point::max(), active_tree,
            per_candidate_rollouts, new_rollouts_executed,
            std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
            &second_actions, &graft_actions, win_speed_tiebreak_eps,
            eff_ply2_s2, belief_cfg, cancel_flag,
            /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
            hybrid_terminal_alpha);
      } else {
        RunUnboundedPairedRolloutTasks(
            state, dune, search_player, evaluators, ordered_candidates,
            stage2_cands, r_stage2, /*world_seed_offset=*/s2_seed_start,
            decision_seed, crn_mode, active_tree, per_candidate_rollouts,
            new_rollouts_executed, second_actions, graft_actions,
            win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg,
            hybrid_terminal_alpha);
      }
    } else {
      const int r_stage2_3 = std::max(2, stage2_budget / 3);
      const int r_prune = std::min(
          r_stage2_3, std::max(2, sh_s2_cfg.three_arm_min_prune_worlds));
      std::vector<size_t> stage2_cands = {0, best_c_idx, second_best_c_idx};
      if (can_resume) {
        RunClockedPairedRolloutStage(
            state, dune, search_player, evaluators, ordered_candidates,
            stage2_cands, r_prune, /*world_seed_offset=*/s2_seed_start,
            decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
            std::chrono::steady_clock::time_point::max(), active_tree,
            per_candidate_rollouts, new_rollouts_executed,
            std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
            &second_actions, &graft_actions, win_speed_tiebreak_eps,
            eff_ply2_s2, belief_cfg, cancel_flag,
            /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
            hybrid_terminal_alpha);
      } else {
        RunUnboundedPairedRolloutTasks(
            state, dune, search_player, evaluators, ordered_candidates,
            stage2_cands, r_prune, /*world_seed_offset=*/s2_seed_start,
            decision_seed, crn_mode, active_tree, per_candidate_rollouts,
            new_rollouts_executed, second_actions, graft_actions,
            win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg,
            hybrid_terminal_alpha);
      }
      const size_t prev_sz = stage2_cands.size();
      TryPruneThreeArmStage2(
          stage2_cands, per_candidate_rollouts, r_stage1_done, r_prune,
          prior_penalty[best_c_idx], prior_penalty[second_best_c_idx], sh_s2_cfg);
      int r_rem = 0;
      if (prev_sz == 3 && stage2_cands.size() == 2) {
        const int rem_budget = std::max(0, stage2_budget - 3 * r_prune);
        r_rem = rem_budget / 2;
      } else {
        r_rem = std::max(0, r_stage2_3 - r_prune);
      }
      if (r_rem > 0 &&
          !(cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
        if (can_resume) {
          RunClockedPairedRolloutStage(
              state, dune, search_player, evaluators, ordered_candidates,
              stage2_cands, r_rem, /*world_seed_offset=*/s2_seed_start + r_prune,
              decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
              std::chrono::steady_clock::time_point::max(), active_tree,
              per_candidate_rollouts, new_rollouts_executed,
              std::max(1, max_inflight_worlds), /*resample_from_infostate=*/true,
              &second_actions, &graft_actions, win_speed_tiebreak_eps,
              eff_ply2_s2, belief_cfg, cancel_flag,
              /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
              hybrid_terminal_alpha);
        } else {
          RunUnboundedPairedRolloutTasks(
              state, dune, search_player, evaluators, ordered_candidates,
              stage2_cands, r_rem, /*world_seed_offset=*/s2_seed_start + r_prune,
              decision_seed, crn_mode, active_tree, per_candidate_rollouts,
              new_rollouts_executed, second_actions, graft_actions,
              win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg,
              hybrid_terminal_alpha);
        }
      }
      stage2_planned_worlds = r_prune + r_rem;
    }
  } else {
    const std::vector<size_t>* init_s2_cands =
        (can_resume && resume_state->s1_finished && !resume_state->active_s2_cands.empty())
            ? &resume_state->active_s2_cands
            : nullptr;
    RunSHStage2ClockedWaves(
        state, dune, search_player, evaluators, ordered_candidates,
        best_c_idx, r_stage1, r_stage1_done, r_stage2, stage1_elapsed_ms,
        raw_mean_1, effective_min_override_margin, prior_penalty[best_c_idx],
        decision_seed, crn_mode, has_deadline, full_clock_stage2,
        effective_max_time_ms, start_time, effective_final_deadline,
        max_inflight_worlds, active_tree,
        per_candidate_rollouts, new_rollouts_executed, stage2_planned_worlds,
        second_actions, graft_actions, win_speed_tiebreak_eps,
        ceiling_aware_margin, eff_ply2_s2, belief_cfg,
        activate_3arm ? second_best_c_idx : 0, sh_s2_cfg,
        activate_3arm ? prior_penalty[second_best_c_idx] : 0.0,
        s2_seed_start, init_s2_cands, s1_ms_per_sim_override, cancel_flag,
        hybrid_terminal_alpha, is_combat_or_commit);
  }

  const auto s2_t1 = std::chrono::steady_clock::now();
  const double stage2_elapsed_ms =
      std::chrono::duration<double, std::milli>(s2_t1 - s2_t0).count();
  const int stage2_rollouts_executed = new_rollouts_executed - stage1_rollouts_executed;

  const int r_stage2_done = static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done;
  stage2_kept_worlds = r_stage2_done;

  auto compute_all_candidate_means = [&]() {
    std::vector<double> means(K, 0.0);
    for (size_t c_idx = 0; c_idx < K; ++c_idx) {
      if (!per_candidate_rollouts[c_idx].empty()) {
        double c_sum = 0.0;
        for (double v : per_candidate_rollouts[c_idx]) c_sum += v;
        means[c_idx] = c_sum / static_cast<double>(per_candidate_rollouts[c_idx].size());
      } else {
        means[c_idx] = mean_1[c_idx];
      }
    }
    return means;
  };

  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    const int R_tot = static_cast<int>(per_candidate_rollouts[0].size());
    double raw_sum = 0.0;
    for (int r = 0; r < R_tot; ++r) {
      raw_sum += per_candidate_rollouts[0][r];
    }
    const double raw_mean_tot = (R_tot > 0) ? (raw_sum / R_tot) : 0.0;
    std::vector<double> candidate_means = compute_all_candidate_means();
    candidate_means[0] = raw_mean_tot;
    return BuildCompoundSearchResult(
        raw_action, false, raw_mean_tot, raw_mean_tot,
        prior_rollouts_reused, new_rollouts_executed,
        ordered_candidates, candidate_means, per_candidate_rollouts,
        stage1_planned_worlds, stage1_kept_worlds,
        stage2_planned_worlds, stage2_kept_worlds,
        stage1_rollouts_executed, stage2_rollouts_executed,
        stage1_elapsed_ms, stage2_elapsed_ms,
        "cancelled", graft_actions[0], second_actions[0]);
  }

  if (r_stage2_done < 2) {
    const int R_tot = static_cast<int>(per_candidate_rollouts[0].size());
    double raw_sum = 0.0;
    for (int r = 0; r < R_tot; ++r) {
      raw_sum += per_candidate_rollouts[0][r];
    }
    const double raw_mean_tot = (R_tot > 0) ? (raw_sum / R_tot) : 0.0;
    std::vector<double> candidate_means = compute_all_candidate_means();
    candidate_means[0] = raw_mean_tot;
    return BuildCompoundSearchResult(
        raw_action, false, raw_mean_tot, raw_mean_tot,
        prior_rollouts_reused, new_rollouts_executed,
        ordered_candidates, candidate_means, per_candidate_rollouts,
        stage1_planned_worlds, stage1_kept_worlds,
        stage2_planned_worlds, stage2_kept_worlds,
        stage1_rollouts_executed, stage2_rollouts_executed,
        stage1_elapsed_ms, stage2_elapsed_ms,
        "stage2_starved", graft_actions[0], second_actions[0]);
  }

  const size_t total_target_size = per_candidate_rollouts[0].size();
  size_t final_best_c_idx = best_c_idx;
  if (activate_3arm) {
    const bool best_full =
        (per_candidate_rollouts[best_c_idx].size() == total_target_size);
    const bool second_full =
        (per_candidate_rollouts[second_best_c_idx].size() == total_target_size);
    if (best_full && second_full) {
      double sum_b_s2 = 0.0;
      double sum_s_s2 = 0.0;
      for (int r = 0; r < r_stage2_done; ++r) {
        sum_b_s2 += per_candidate_rollouts[best_c_idx][r_stage1_done + r];
        sum_s_s2 += per_candidate_rollouts[second_best_c_idx][r_stage1_done + r];
      }
      const double pen_b = (sum_b_s2 / r_stage2_done) - prior_penalty[best_c_idx];
      const double pen_s = (sum_s_s2 / r_stage2_done) - prior_penalty[second_best_c_idx];
      if (pen_s > pen_b) {
        final_best_c_idx = second_best_c_idx;
      }
    } else if (second_full && !best_full) {
      final_best_c_idx = second_best_c_idx;
    }
  }

  const int R_total = r_stage1_done + r_stage2_done;

  // Stage 2 paired difference with Empirical-Bayes variance floor:
  const PairedEbDiffStats s2_stats = ComputePairedEbDiffStats(
      per_candidate_rollouts[final_best_c_idx].data() + r_stage1_done,
      per_candidate_rollouts[0].data() + r_stage1_done,
      r_stage2_done);
  const double mean_d_stage2 = s2_stats.mean_d;
  const double se_d_stage2 = s2_stats.se_eb;
  const double t_stat_stage2 = s2_stats.t_stat;

  // Total statistics across all R_total rollouts:
  double sum_raw_total = 0.0;
  double sum_best_total = 0.0;
  for (int r = 0; r < R_total; ++r) {
    sum_raw_total += per_candidate_rollouts[0][r];
    sum_best_total += per_candidate_rollouts[final_best_c_idx][r];
  }
  const double raw_mean_total = sum_raw_total / R_total;
  const double best_cand_mean_total = sum_best_total / R_total;
  const PairedEbDiffStats tot_stats = ComputePairedEbDiffStats(
      per_candidate_rollouts[final_best_c_idx].data(),
      per_candidate_rollouts[0].data(),
      R_total);
  const double mean_d_total = tot_stats.mean_d;
  const double t_stat_total = tot_stats.t_stat;

  // Two-Stage Confirmation Override Gate:
  Action best_action = raw_action;
  double best_mean_u = raw_mean_total;
  bool overridden = false;

  const double base_eff_margin = ComputeEffectiveOverrideMargin(
      effective_min_override_margin, raw_mean_total, win_speed_tiebreak_eps,
      ceiling_aware_margin);
  const double effective_margin = base_eff_margin + prior_penalty[final_best_c_idx];
  const double min_override_t_stat = std::max(0.0, sh_s2_cfg.min_override_t_stat);
  bool std_override = false;
  if (!unbiased_stage2_gate) {
    std_override =
        (mean_d_stage2 > 0.0 &&
         mean_d_total > effective_margin &&
         t_stat_total >= min_override_t_stat &&
         PassesSingleFlipGuard(R_total, min_override_t_stat,
                               tot_stats.positive_diff_count));
  } else {
    const int stage2_min_confirm =
        std::min<int>(8, std::max(2, stage2_planned_worlds));
    if (K >= 2 && r_stage2_done >= stage2_min_confirm) {
      std_override =
          (mean_d_stage2 >= effective_margin &&
           t_stat_stage2 >= min_override_t_stat &&
           PassesSingleFlipGuard(r_stage2_done, min_override_t_stat,
                                 s2_stats.positive_diff_count));
    } else {
      std_override =
          (mean_d_stage2 > 0.0 &&
           mean_d_total >= effective_margin &&
           t_stat_total >= min_override_t_stat &&
           PassesSingleFlipGuard(R_total, min_override_t_stat,
                                 tot_stats.positive_diff_count));
    }
  }
  const bool final_is_combat_pair =
      (ordered_candidates.size() > final_best_c_idx)
          ? IsHighCertCombatOverridePair(
                dune, ordered_candidates[0],
                ordered_candidates[final_best_c_idx])
          : is_combat_or_commit;
  const bool high_cert_allowed =
      (sh_s2_cfg.high_cert_override_margin > 0.0) &&
      (!sh_s2_cfg.high_cert_combat_only || final_is_combat_pair);
  bool high_cert_override = false;
  if (high_cert_allowed) {
    const double hc_margin =
        sh_s2_cfg.high_cert_override_margin + prior_penalty[final_best_c_idx];
    const double hc_t = std::max(min_override_t_stat,
                                 sh_s2_cfg.high_cert_override_t_stat);
    const int hc_min_s2 = std::min<int>(8, std::max(2, stage2_planned_worlds));
    if (r_stage2_done >= hc_min_s2) {
      high_cert_override =
          (mean_d_stage2 >= hc_margin &&
           t_stat_stage2 >= hc_t &&
           mean_d_total >= hc_margin &&
           t_stat_total >= hc_t &&
           PassesSingleFlipGuard(r_stage2_done, hc_t,
                                 s2_stats.positive_diff_count));
    }
  }
  const bool should_override = std_override || high_cert_override;

  Action chosen_graft = graft_actions[0];
  Action chosen_second = second_actions[0];
  if (should_override) {
    best_action = ordered_candidates[final_best_c_idx];
    best_mean_u = best_cand_mean_total;
    overridden = true;
    chosen_graft = graft_actions[final_best_c_idx];
    chosen_second = second_actions[final_best_c_idx];
  }

  std::vector<double> candidate_means = compute_all_candidate_means();
  candidate_means[0] = raw_mean_total;
  candidate_means[final_best_c_idx] = best_cand_mean_total;

  return BuildCompoundSearchResult(
      best_action, overridden, raw_mean_total, best_mean_u,
      prior_rollouts_reused, new_rollouts_executed,
      ordered_candidates, candidate_means, per_candidate_rollouts,
      stage1_planned_worlds, stage1_kept_worlds,
      stage2_planned_worlds, stage2_kept_worlds,
      stage1_rollouts_executed, stage2_rollouts_executed,
      stage1_elapsed_ms, stage2_elapsed_ms,
      overridden ? "override" : "stage2_no_override",
      chosen_graft, chosen_second, mean_d_stage2, se_d_stage2);
}

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_DECISION_H_
