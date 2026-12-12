#ifndef OPEN_SPIEL_EXAMPLES_DUNE_SEARCH_SESSION_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_SEARCH_SESSION_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "open_spiel/spiel.h"
#include "dune_puct_is_mcts.h"
#include "dune_search_routing.h"
#include "dune_wide_rollout_search.h"

namespace open_spiel {

namespace dune_search_session_internal {
struct AdaptiveRolloutDispatchParams;
}  // namespace dune_search_session_internal

struct PonderStepResult {
  int simulations_added = 0;
  int s1_worlds_done = 0;
  int s2_worlds_done = 0;
  bool stage1_finished = false;
  bool done = false;
  double elapsed_ms = 0.0;
};

enum class DuneSearchBudgetMode {
  kPolicyOnly = 0,
  kFixedSessionSimulations = 1,
  kTrainingFullFast = 2,
  kLiveDeadline = 3,
  // Training-only, for the agent-turn search policy-iteration lane
  // (dune_search_pi.{h,cc}). The one property that distinguishes it from
  // kFixedSessionSimulations: primary and continuation draw from INDEPENDENT
  // budgets (DuneSearchConfig::pi_primary_simulations and
  // ::pi_continuation_simulations) rather than from one session pool, so the
  // primary cannot consume the continuations' simulations. Under
  // kFixedSessionSimulations the primary spends fixed_session_limit and every
  // continuation then reports fixed_session_limit_exceeded -- which is exactly
  // what the n=100 inference cell measured and why "64-sim search" there meant
  // 64 sims on the primary only.
  //
  // Not reachable from any inference-time or play-time path: nothing outside
  // the search-PI generator constructs a session in this mode.
  kTrainingPolicyIteration = 4
};

struct ControllerDecision {
  Action selected_action = kInvalidAction;
  Action raw_reference_action = kInvalidAction;
  Action mcts_proposed_action = kInvalidAction;
  bool confidence_fallback = false;
  bool mcts_overrode_raw = false;
  bool stability_checkpoint_reached = false;
  bool stability_agreement = false;

  // Per-criterion pass/fail fields
  bool pass_complete_search = false;
  bool pass_min_actions = false;
  bool pass_prior_mass = false;
  bool pass_meaningful_visits = false;
  bool pass_q_margin = false;
  bool pass_stability = false;
};

// Helper function to sample an action from a policy prior.
Action SampleActionFromPrior(const ActionsAndProbs& prior, double r_val);

// Per-activation seed for the kTrainingFullFast Bernoulli roll (WO-16 / search
// finding 8). The four coordinates MUST stay distinguishable: the old code
// collapsed them into `round + seat + episode + decision` and hashed that one
// total, so every tuple sharing a sum (round 3/seat 2 vs round 2/seat 3) drew
// the identical 25% full-search roll. Position-tagged derivation keeps each
// coordinate on its own axis. Exposed for unit testing.
// Deterministic: identical inputs => identical seed.
//
// The collision was latent in dune_search_teacher, the only consumer: it varies
// config.seed per game, and within a game the sum strictly increases. It bites
// any consumer that holds the base seed fixed across sessions — the natural way
// to drive a seeded session — which is why this is a contract, not a comment.
uint64_t DeriveTrainingFullFastSeed(uint64_t config_seed, int round,
                                    Player seat, int episode_id,
                                    int decision_id);

class DuneSearchSession {
 public:
  DuneSearchSession(
      const DuneSearchConfig& config,
      std::shared_ptr<algorithms::Evaluator> evaluator,
      DuneSearchBudgetMode budget_mode);

  DuneSearchSession(
      const DuneSearchConfig& config,
      const std::vector<std::shared_ptr<algorithms::Evaluator>>& evaluators,
      DuneSearchBudgetMode budget_mode);

  DuneSearchResult Search(const State& state, double remaining_time_ms = -1.0);

  // scratch_q_v1 assigns a full/cheap class independently at every root while
  // retaining one session (and therefore one reusable tree) across an agent
  // activation. Historical callers never invoke this setter.
  void SetTrainingPolicyIterationBudgets(int primary_simulations,
                                         int continuation_simulations,
                                         int short_window_simulations);

  ControllerDecision SelectControllerAction(
      const State& state,
      const DuneSearchResult& search_result,
      double r_val);

  DuneSearchResult CommitAction(const ControllerDecision& decision);

  void DiscardPendingAction();

  DuneSearchResult SearchAndSelect(const State& state);
  DuneSearchResult SearchAndSelect(const State& state, double r_val);

  // kLiveDeadline callers MUST route through here: it is the only entry point
  // that forwards a wall-clock budget into Search(). Deliberately NOT an
  // overload of SearchAndSelect — a defaulted `double` there would be
  // ambiguous with the (state, r_val) overload and would silently break
  // py::overload_cast<const State&> in games_dune_imperium.cc:676.
  // `remaining_time_ms` < 0 means "unspecified", in which case Search() falls
  // back to config.relative_time_budget_ms and fatals if that is unusable.
  DuneSearchResult SearchAndSelectWithDeadline(const State& state,
                                               double remaining_time_ms);

  // Setters/Getters for session metadata/diagnostics
  void SetEpisodeId(int episode_id) { episode_id_ = episode_id; }
  void SetUpdateId(int update_id) { update_id_ = update_id; }
  void ResetSession(const std::string& reason);
  void SetExternalFttHistory(
      Player observer,
      const std::vector<const State*>& past_observer_states,
      const State& anchor_state);
  void ClearExternalFttHistory();
  bool ftt_root_history_synced() const;
  int ftt_root_history_steps() const;
  void HandleReRootMismatch(const std::string& reason);
  bool HasActiveSession() const { return has_active_session_; }
  std::shared_ptr<DunePUCTISMCTSBot> GetBot() const { return placement_bot_; }
  std::shared_ptr<DunePUCTISMCTSBot> GetShortBot() const { return short_bot_; }

  int session_new_simulations_completed() const { return session_new_simulations_completed_; }
  int short_sims_completed() const { return short_sims_completed_; }
  int short_cumulative_counter() const { return short_cumulative_counter_; }
  double session_elapsed_time_ms() const { return session_elapsed_time_ms_; }
  bool is_full_session() const { return is_full_session_; }
  std::string last_re_root_status() const { return last_re_root_status_; }
  std::string intermediate_re_root_status() const { return intermediate_re_root_status_; }
  void SetLastRequestedMaxSimsForTesting(int sims) { last_requested_max_sims_ = sims; }
  double kl_policy_tau() const { return kl_policy_tau_; }
  void set_kl_policy_tau(double val) { kl_policy_tau_ = std::max(0.0, val); }

 private:
  // The CONFIGURED hard limits for a decision, i.e. what this decision's budget
  // would have been. Both the searched path and the policy-only fallback path
  // report these, so they cannot drift apart -- before WO-1 the fallback path
  // emitted 0.0/0 and the searched path emitted a hardcoded 52000.0.
  // `is_full_session_` is read live, so these must be called at the point the
  // value is needed, not precomputed.
  int ConfiguredHardSimLimit(bool is_short_window_role,
                             DuneDecisionRole role) const;
  double ConfiguredHardTimeLimitMs(double resolved_live_deadline_ms) const;

  DuneSearchConfig config_;
  std::vector<std::shared_ptr<algorithms::Evaluator>> evaluators_;
  DuneSearchBudgetMode budget_mode_;

  std::shared_ptr<DunePUCTISMCTSBot> placement_bot_;
  std::shared_ptr<DunePUCTISMCTSBot> short_bot_;

  // Session state tracking
  bool has_active_session_ = false;
  std::string session_id_ = "";
  Player active_player_ = kInvalidPlayer;
  int round_ = -1;
  int episode_id_ = 0;
  int update_id_ = 0;
  int decision_id_ = 0;

  std::mt19937_64 rng_;

  // Cumulative budget tracking
  int session_new_simulations_completed_ = 0;
  double session_elapsed_time_ms_ = 0.0;
  double long_agent_elapsed_time_ms_ = 0.0;
  int cumulative_simulations_ = 0;

  // Short window tracking
  DuneDecisionRole last_role_ = DuneDecisionRole::kForcedOrBookkeeping;
  std::chrono::steady_clock::time_point short_window_start_time_;
  int short_sims_completed_ = 0;
  int short_cumulative_counter_ = 0;

  // Training Full/Fast choice (rolled once per placement activation)
  bool is_full_session_ = false;
  bool training_full_fast_rolled_ = false;

  // Re-routing hit/miss status
  std::string last_re_root_status_ = "none";
  std::string intermediate_re_root_status_ = "none";
  bool post_chance_branch_miss_ = false;

  // Clock tracking for live deadline mode
  std::chrono::steady_clock::time_point absolute_live_deadline_;
  bool live_deadline_initialized_ = false;
  // The budget the active session's deadline was actually built from, so
  // telemetry can report the deadline in force rather than a compile-time
  // constant. -1.0 until the session initializes its deadline.
  double live_deadline_budget_ms_ = -1.0;

  std::vector<Action> session_history_;
  std::vector<Action> last_input_history_;
  std::string last_public_card_constraints_;

  std::string last_reset_reason_ = "none";

  // Commit lifecycle state
  bool has_pending_commit_ = false;
  std::unique_ptr<State> last_search_state_;
  DuneSearchResult last_search_result_;
  int last_requested_max_sims_ = 0;
  double kl_policy_tau_ = 0.0;
};

// Factory helper to construct neural network evaluator from checkpoint
std::shared_ptr<algorithms::Evaluator> MakeDuneNNEvaluator(
    const std::string& checkpoint_path,
    const std::string& device_str,
    int hidden_dim = 1024,
    int num_blocks = 4);

void LoadCalibratedParameters(DuneSearchConfig& config);

struct PolicyPriorDetails {
  bool ok = false;
  std::vector<Action> actions;
  std::vector<float> probabilities;
  float value = 0.0f;
};

struct PairedActionEvaluationResult {
  double u_first = 0.0;
  double u_second = 0.0;
  double diff_mean = 0.0;
  double diff_se = 0.0;
  int num_worlds = 0;
};

struct DirectSearchV2RootResult {
  double elapsed_ms = 0.0;
  double stage1_elapsed_ms = 0.0;
  double stage2_elapsed_ms = 0.0;
  int new_rollouts_executed = 0;
  int stage1_rollouts_executed = 0;
  int stage2_rollouts_executed = 0;
  int stage1_planned_worlds = 0;
  int stage1_kept_worlds = 0;
  int stage2_planned_worlds = 0;
  int stage2_kept_worlds = 0;
  std::string termination_reason = "none";
  bool overridden = false;
  bool usable_override = false;
  Action chosen_first_action = kInvalidAction;
  Action chosen_graft_action = kInvalidAction;
  Action chosen_second_action = kInvalidAction;
  Action raw_first_action = kInvalidAction;
  Action raw_graft_action = kInvalidAction;
  Action raw_second_action = kInvalidAction;
  int chosen_candidate_index = 0;
  int num_candidates = 0;
  double est_ms_per_sim_used = 0.0;
};

struct DirectSearchV1SequentialRootResult {
  double elapsed_ms = 0.0;
  int new_rollouts_executed = 0;
  bool overridden = false;
  bool usable_override = false;
  Action chosen_first_action = kInvalidAction;
  Action chosen_graft_action = kInvalidAction;
  Action chosen_second_action = kInvalidAction;
  Action raw_first_action = kInvalidAction;
  Action raw_graft_action = kInvalidAction;
  Action raw_second_action = kInvalidAction;
};

struct EvaluateJointCandidatesResult {
  std::vector<double> mean_utilities;
  std::vector<std::vector<double>> per_candidate_rollouts;
  double elapsed_ms = 0.0;
  int rollouts_executed = 0;
  std::vector<std::vector<double>> per_candidate_next_round_v;
  std::vector<std::vector<bool>> per_candidate_reached_next_round;
  std::vector<std::vector<bool>> per_candidate_reached_next_round_hero;
  std::vector<std::vector<int>> per_candidate_boundary_round;
  std::vector<std::vector<int>> per_candidate_hero_v_round;
  std::vector<std::vector<int>> per_candidate_hero_garrison;
  std::vector<std::vector<int>> per_candidate_hero_intrigue;
  std::vector<std::vector<std::array<std::string, 4>>> per_candidate_boundary_obs;
};

struct DuneSearchSessionConfig {
  bool superhuman_mode = false;
  bool full_search = false;
  bool search_v2 = false;
  bool unbiased_stage2_gate = false;
  bool fixed_top5_candidates = true;
  bool all_buy_candidates = true;
  bool use_event_keyed_crn = true;
  bool ceiling_aware_margin = true;
  double win_speed_tiebreak_eps = 0.0;
  double kl_policy_tau = 0.0;
  double reserve_ms = 10000.0;
  double prior_log_ratio_weight = 0.0;
  double stage1_high_conf_prior_skip = 0.95;

  bool enable_macro_space_candidates = false;
  int macro_space_min_round = 1;
  bool macro_space_collision_only = false;
  bool enable_endgame_ply2 = false;
  bool endgame_ply2_stage2_only = true;
  int endgame_ply2_worlds = 4;
  double endgame_ply2_margin = 0.12;
  bool enable_intrigue_belief = false;
  double intrigue_belief_age_combat_slope = 0.25;
  double intrigue_belief_age_endgame_slope = 0.30;
  double intrigue_belief_close_pass_combat_penalty = -1.20;
  bool enable_learned_opponent_belief = false;
  int learned_belief_sir_candidates = 8;
  double learned_belief_temperature = 1.0;
  int learned_belief_min_round = 1;
  bool learned_belief_on_purchases = true;
  bool enable_endgame_subgame_resolve = false;
  int endgame_subgame_min_round = 7;
  int endgame_subgame_min_vp = 7;
  int endgame_subgame_worlds = 8;
  int endgame_subgame_iterations = 64;
  double endgame_subgame_pkl_lambda = 1.0;
  double endgame_subgame_min_margin = 0.05;
  bool rescue_optional_abilities = false;
  bool enable_fp8_trunk = false;
  bool enable_fast_greedy = false;
  bool enable_three_arm_stage2 = false;
  double three_arm_max_s1_gap = 0.08;
  double three_arm_prune_se = 1.5;
  int stage2_early_stop_min_worlds = 320;
  double min_override_margin = 0.05;
  double min_override_t_stat = 1.00;
  double stage1_futility_stop_margin = -1e9;
  int stage1_futility_min_worlds = 12;
  double gumbel_q_scale = 0.0;
  double max_agent_decision_ms = 49200.0;
  double max_other_decision_ms = 30000.0;
  double max_leader_decision_ms = 25000.0;
  int stage1_max_ref_rollouts = 320;
  int stage1_top_k = 5;
  double stage1_budget_frac = 0.46;
  bool use_weighted_rem_budget = false;
  bool enable_reveal_turn_lookahead = false;
  double close_root_time_ext_factor = 1.0;
  double close_root_s1_gap = 0.12;
  double hybrid_v_next_alpha_agent_early = 1.0;
  double hybrid_v_next_alpha_agent_late = 1.0;
  double hybrid_v_next_alpha_combat = 1.0;
  double hybrid_v_next_alpha_combat_early = -1.0;
  double high_cert_override_margin = 0.0;
  double high_cert_override_t_stat = 3.0;
  bool high_cert_combat_only = false;
  std::string rollout_checkpoint = "";

  static DuneSearchSessionConfig Superhuman() {
    DuneSearchSessionConfig cfg;
    cfg.superhuman_mode = true;
    cfg.full_search = true;
    cfg.search_v2 = false;
    cfg.unbiased_stage2_gate = true;
    cfg.fixed_top5_candidates = true;
    cfg.all_buy_candidates = true;
    cfg.use_event_keyed_crn = true;
    cfg.ceiling_aware_margin = true;
    cfg.win_speed_tiebreak_eps = 0.05;
    cfg.rescue_optional_abilities = false;
    return cfg;
  }
};

class DuneAdaptiveRolloutSession {
 public:
  DuneAdaptiveRolloutSession(
      const std::string& checkpoint_path,
      const std::string& device_str = "cuda",
      int hidden_dim = 2048,
      int num_blocks = 16,
      int reference_rollouts_per_action = 64,
      int leader_rollouts = 32,
      int target_batch_size = 256,
      uint64_t seed = 20261014ULL,
      bool use_successive_halving = true,
      bool fixed_top5_candidates = true,
      int max_inflight_worlds = 192,
      int num_evaluators = 1,
      int top5_min_budget = 576,
      bool all_buy_candidates = true,
      bool enable_fp8_trunk = false,
      bool search_v2 = false);
  ~DuneAdaptiveRolloutSession();

  void ApplySessionConfig(const DuneSearchSessionConfig& cfg);
  DuneSearchSessionConfig GetSessionConfig() const;

  DuneSearchResult Search(const State& state, double remaining_time_ms = -1.0);
  PonderStepResult PonderStep(const State& state, double chunk_ms = 250.0);
  void RequestCancel() { cancel_requested_.store(true, std::memory_order_relaxed); }
  void ClearCancel() { cancel_requested_.store(false, std::memory_order_relaxed); }
  bool cancel_requested() const { return cancel_requested_.load(std::memory_order_relaxed); }
  void ClearPonderCache();
  size_t ponder_cache_size() const;
  PairedActionEvaluationResult EvaluateActionPairTerminal(
      const State& state, Action a_first, Action a_second,
      int num_worlds = 64, uint64_t seed = 20261104ULL);
  PolicyPriorDetails PriorWithDetails(const State& state) const;
  void DiscardPendingAction();
  void ResetSession(const std::string& reason);
  void SetExternalFttHistory(
      Player observer,
      const std::vector<const State*>& past_observer_states,
      const State& anchor_state);
  void ClearExternalFttHistory();
  bool ftt_root_history_synced() const;
  int ftt_root_history_steps() const;
  bool HasActiveSession() const { return has_active_session_; }
  void set_seed(uint64_t seed) { seed_ = seed; search_seed_counter_ = 0; }
  int session_new_simulations_completed() const { return session_new_simulations_completed_; }
  double session_elapsed_time_ms() const { return session_elapsed_time_ms_; }
  double ms_per_rollout_ema() const { return ms_per_rollout_ema_; }
  double turn_elapsed_search_time_ms() const { return turn_elapsed_search_time_ms_; }
  bool fixed_top5_candidates() const { return fixed_top5_candidates_; }
  void set_fixed_top5_candidates(bool val) { fixed_top5_candidates_ = val; }
  int max_inflight_worlds() const { return max_inflight_worlds_; }
  void set_max_inflight_worlds(int val) { max_inflight_worlds_ = std::max(1, val); }
  int num_evaluators() const { return num_evaluators_; }
  int top5_min_budget() const { return top5_min_budget_; }
  void set_top5_min_budget(int val) { top5_min_budget_ = val; }
  bool all_buy_candidates() const { return all_buy_candidates_; }
  void set_all_buy_candidates(bool val) { all_buy_candidates_ = val; }
  double reserve_ms() const { return reserve_ms_; }
  void set_reserve_ms(double val) { reserve_ms_ = std::max(0.0, val); }
  bool full_search() const { return full_search_; }
  void set_full_search(bool val) { full_search_ = val; }
  bool superhuman_mode() const { return superhuman_mode_; }
  void set_superhuman_mode(bool val);
  double win_speed_tiebreak_eps() const { return win_speed_tiebreak_eps_; }
  void set_win_speed_tiebreak_eps(double val) { win_speed_tiebreak_eps_ = std::max(0.0, val); }
  bool ceiling_aware_margin() const { return ceiling_aware_margin_; }
  void set_ceiling_aware_margin(bool val) { ceiling_aware_margin_ = val; }
  bool unbiased_stage2_gate() const { return unbiased_stage2_gate_; }
  void set_unbiased_stage2_gate(bool val) { unbiased_stage2_gate_ = val; }
  double kl_policy_tau() const { return kl_policy_tau_; }
  void set_kl_policy_tau(double val) { kl_policy_tau_ = std::max(0.0, val); }
  double prior_log_ratio_weight() const { return prior_log_ratio_weight_; }
  void set_prior_log_ratio_weight(double val) { prior_log_ratio_weight_ = std::max(0.0, val); }
  double stage1_high_conf_prior_skip() const { return stage1_high_conf_prior_skip_; }
  void set_stage1_high_conf_prior_skip(double val) { stage1_high_conf_prior_skip_ = std::max(0.0, val); }
  bool use_event_keyed_crn() const { return use_event_keyed_crn_; }
  void set_use_event_keyed_crn(bool val) { use_event_keyed_crn_ = val; }
  bool enable_fp8_trunk() const { return enable_fp8_trunk_; }
  void set_enable_fp8_trunk(bool val);
  bool enable_fast_greedy() const { return enable_fast_greedy_; }
  void set_enable_fast_greedy(bool val);
  bool enable_three_arm_stage2() const { return enable_three_arm_stage2_; }
  void set_enable_three_arm_stage2(bool val) { enable_three_arm_stage2_ = val; }
  double three_arm_max_s1_gap() const { return three_arm_max_s1_gap_; }
  void set_three_arm_max_s1_gap(double val) { three_arm_max_s1_gap_ = std::max(0.0, val); }
  double three_arm_prune_se() const { return three_arm_prune_se_; }
  void set_three_arm_prune_se(double val) { three_arm_prune_se_ = std::max(0.0, val); }
  int stage2_early_stop_min_worlds() const { return stage2_early_stop_min_worlds_; }
  void set_stage2_early_stop_min_worlds(int val) { stage2_early_stop_min_worlds_ = std::max(2, val); }
  double min_override_margin() const { return min_override_margin_; }
  void set_min_override_margin(double val) { min_override_margin_ = std::max(0.0, val); }
  double min_override_t_stat() const { return min_override_t_stat_; }
  void set_min_override_t_stat(double val) { min_override_t_stat_ = std::max(0.0, val); }
  double stage1_futility_stop_margin() const { return stage1_futility_stop_margin_; }
  void set_stage1_futility_stop_margin(double val) { stage1_futility_stop_margin_ = val; }
  int stage1_futility_min_worlds() const { return stage1_futility_min_worlds_; }
  void set_stage1_futility_min_worlds(int val) { stage1_futility_min_worlds_ = std::max(2, val); }
  double gumbel_q_scale() const { return gumbel_q_scale_; }
  void set_gumbel_q_scale(double val) { gumbel_q_scale_ = std::max(0.0, val); }
  double max_agent_decision_ms() const { return max_agent_decision_ms_; }
  void set_max_agent_decision_ms(double val) { max_agent_decision_ms_ = std::max(1000.0, val); }
  double max_other_decision_ms() const { return max_other_decision_ms_; }
  void set_max_other_decision_ms(double val) { max_other_decision_ms_ = std::max(1000.0, val); }
  double max_leader_decision_ms() const { return max_leader_decision_ms_; }
  void set_max_leader_decision_ms(double val) { max_leader_decision_ms_ = std::max(1000.0, val); }
  int stage1_max_ref_rollouts() const { return stage1_max_ref_rollouts_; }
  void set_stage1_max_ref_rollouts(int val) { stage1_max_ref_rollouts_ = std::max(16, val); }
  int stage1_top_k() const { return stage1_top_k_; }
  void set_stage1_top_k(int val) { stage1_top_k_ = std::max(2, val); }
  double stage1_budget_frac() const { return stage1_budget_frac_; }
  void set_stage1_budget_frac(double val) { stage1_budget_frac_ = std::clamp(val, 0.20, 0.75); }
  bool use_weighted_rem_budget() const { return use_weighted_rem_budget_; }
  void set_use_weighted_rem_budget(bool val) { use_weighted_rem_budget_ = val; }
  bool enable_reveal_turn_lookahead() const { return enable_reveal_turn_lookahead_; }
  void set_enable_reveal_turn_lookahead(bool val) { enable_reveal_turn_lookahead_ = val; }
  double close_root_time_ext_factor() const { return close_root_time_ext_factor_; }
  void set_close_root_time_ext_factor(double val) { close_root_time_ext_factor_ = std::clamp(val, 1.0, 2.0); }
  double close_root_s1_gap() const { return close_root_s1_gap_; }
  void set_close_root_s1_gap(double val) { close_root_s1_gap_ = std::max(0.0, val); }
  double hybrid_v_next_alpha_agent_early() const { return hybrid_v_next_alpha_agent_early_; }
  void set_hybrid_v_next_alpha_agent_early(double val) { hybrid_v_next_alpha_agent_early_ = std::clamp(val, 0.0, 1.0); }
  double hybrid_v_next_alpha_agent_late() const { return hybrid_v_next_alpha_agent_late_; }
  void set_hybrid_v_next_alpha_agent_late(double val) { hybrid_v_next_alpha_agent_late_ = std::clamp(val, 0.0, 1.0); }
  double hybrid_v_next_alpha_combat() const { return hybrid_v_next_alpha_combat_; }
  void set_hybrid_v_next_alpha_combat(double val) { hybrid_v_next_alpha_combat_ = std::clamp(val, 0.0, 1.0); }
  double hybrid_v_next_alpha_combat_early() const { return hybrid_v_next_alpha_combat_early_; }
  void set_hybrid_v_next_alpha_combat_early(double val) {
    hybrid_v_next_alpha_combat_early_ = (val < 0.0) ? -1.0 : std::clamp(val, 0.0, 1.0);
  }
  double high_cert_override_margin() const { return high_cert_override_margin_; }
  void set_high_cert_override_margin(double val) { high_cert_override_margin_ = std::max(0.0, val); }
  double high_cert_override_t_stat() const { return high_cert_override_t_stat_; }
  void set_high_cert_override_t_stat(double val) { high_cert_override_t_stat_ = std::max(0.0, val); }
  bool high_cert_combat_only() const { return high_cert_combat_only_; }
  void set_high_cert_combat_only(bool val) { high_cert_combat_only_ = val; }
  bool search_v2() const { return search_v2_; }
  void set_search_v2(bool val) {
    search_v2_ = val;
    if (val) {
      superhuman_mode_ = false;
    }
    if (val && !search_v2_round_priors_initialized_) {
      ms_per_rollout_by_round_ = {{15.0, 11.8, 11.1, 8.9, 8.0, 6.5, 5.4, 3.5, 2.5, 2.5, 2.5, 2.5}};
      ms_per_rollout_ema_ = 11.8;
      search_v2_round_priors_initialized_ = true;
    }
  }
  const dune_imperium::SearchV2TuningConfig& search_v2_tuning() const { return search_v2_tuning_; }
  void set_search_v2_tuning(const dune_imperium::SearchV2TuningConfig& cfg) { search_v2_tuning_ = cfg; }
  std::vector<double> GetMsPerRolloutByRound() const {
    return std::vector<double>(ms_per_rollout_by_round_.begin(), ms_per_rollout_by_round_.end());
  }
  void SetMsPerRolloutByRound(const std::vector<double>& vals) {
    for (size_t i = 0; i < std::min(vals.size(), ms_per_rollout_by_round_.size()); ++i) {
      if (vals[i] > 0.0) ms_per_rollout_by_round_[i] = vals[i];
    }
  }
  DirectSearchV2RootResult RunDirectSearchV2Root(
      const State& state, double target_budget_ms, uint64_t decision_seed,
      bool is_purchase = false, int override_ref_rollouts = -1);
  DirectSearchV1SequentialRootResult RunDirectSearchV1SequentialRoot(
      const State& state, double target_budget_ms, uint64_t decision_seed,
      int override_ref_rollouts = -1);
  EvaluateJointCandidatesResult EvaluateJointCandidatesPaired(
      const State& state,
      const std::vector<Action>& first_actions,
      const std::vector<Action>& graft_actions,
      const std::vector<Action>& second_actions,
      int num_worlds,
      uint64_t decision_seed,
      bool capture_next_round_probe = false,
      bool capture_boundary_obs = false);

  void set_rollout_checkpoint(const std::string& path);
  std::string rollout_checkpoint() const { return rollout_checkpoint_path_; }
  int rollout_num_blocks() const { return rollout_num_blocks_; }
  bool is_ftt() const { return is_ftt_; }

  bool enable_macro_space_candidates() const { return enable_macro_space_candidates_; }
  void set_enable_macro_space_candidates(bool val) { enable_macro_space_candidates_ = val; }
  int macro_space_min_round() const { return macro_space_min_round_; }
  void set_macro_space_min_round(int val) { macro_space_min_round_ = val; }
  bool macro_space_collision_only() const { return macro_space_collision_only_; }
  void set_macro_space_collision_only(bool val) { macro_space_collision_only_ = val; }

  bool enable_endgame_ply2() const { return enable_endgame_ply2_; }
  void set_enable_endgame_ply2(bool val) { enable_endgame_ply2_ = val; }
  bool endgame_ply2_stage2_only() const { return endgame_ply2_stage2_only_; }
  void set_endgame_ply2_stage2_only(bool val) { endgame_ply2_stage2_only_ = val; }
  int endgame_ply2_worlds() const { return endgame_ply2_worlds_; }
  void set_endgame_ply2_worlds(int val) { endgame_ply2_worlds_ = val; }
  double endgame_ply2_margin() const { return endgame_ply2_margin_; }
  void set_endgame_ply2_margin(double val) { endgame_ply2_margin_ = val; }

  bool enable_intrigue_belief() const { return enable_intrigue_belief_; }
  void set_enable_intrigue_belief(bool val) { enable_intrigue_belief_ = val; }
  void set_intrigue_belief_params(double age_combat_slope, double age_endgame_slope, double close_pass_combat_penalty) {
    intrigue_belief_age_combat_slope_ = age_combat_slope;
    intrigue_belief_age_endgame_slope_ = age_endgame_slope;
    intrigue_belief_close_pass_combat_penalty_ = close_pass_combat_penalty;
  }
  bool rescue_optional_abilities() const { return rescue_optional_abilities_; }
  void set_rescue_optional_abilities(bool val) { rescue_optional_abilities_ = val; }

  bool enable_learned_opponent_belief() const { return enable_learned_opponent_belief_; }
  void set_enable_learned_opponent_belief(bool val) { enable_learned_opponent_belief_ = val; }
  int learned_belief_sir_candidates() const { return learned_belief_sir_candidates_; }
  void set_learned_belief_sir_candidates(int val) { learned_belief_sir_candidates_ = std::max(1, val); }
  double learned_belief_temperature() const { return learned_belief_temperature_; }
  void set_learned_belief_temperature(double val) { learned_belief_temperature_ = std::max(0.05, val); }
  int learned_belief_min_round() const { return learned_belief_min_round_; }
  void set_learned_belief_min_round(int val) { learned_belief_min_round_ = std::max(1, val); }
  bool learned_belief_on_purchases() const { return learned_belief_on_purchases_; }
  void set_learned_belief_on_purchases(bool val) { learned_belief_on_purchases_ = val; }

  bool enable_endgame_subgame_resolve() const { return enable_endgame_subgame_resolve_; }
  void set_enable_endgame_subgame_resolve(bool val) { enable_endgame_subgame_resolve_ = val; }
  int endgame_subgame_min_round() const { return endgame_subgame_min_round_; }
  void set_endgame_subgame_min_round(int val) { endgame_subgame_min_round_ = std::max(1, val); }
  int endgame_subgame_min_vp() const { return endgame_subgame_min_vp_; }
  void set_endgame_subgame_min_vp(int val) { endgame_subgame_min_vp_ = std::max(1, val); }
  int endgame_subgame_worlds() const { return endgame_subgame_worlds_; }
  void set_endgame_subgame_worlds(int val) { endgame_subgame_worlds_ = std::max(1, val); }
  int endgame_subgame_iterations() const { return endgame_subgame_iterations_; }
  void set_endgame_subgame_iterations(int val) { endgame_subgame_iterations_ = std::max(1, val); }
  double endgame_subgame_pkl_lambda() const { return endgame_subgame_pkl_lambda_; }
  void set_endgame_subgame_pkl_lambda(double val) { endgame_subgame_pkl_lambda_ = std::max(1e-3, val); }
  double endgame_subgame_min_margin() const { return endgame_subgame_min_margin_; }
  void set_endgame_subgame_min_margin(double val) { endgame_subgame_min_margin_ = val; }

  const std::vector<std::shared_ptr<BatchedNNEvaluator>>& ActiveRolloutEvaluators() const;

 private:
  dune_search_session_internal::AdaptiveRolloutDispatchParams BuildAdaptiveV1DispatchParams(
      Player p,
      double remaining_time_ms,
      double target_ms,
      int ref_rollouts,
      double round_ms_est,
      uint64_t decision_seed,
      Action forced_include_action,
      double extended_target_ms = -1.0) const;

  std::string checkpoint_path_;
  std::string device_str_;
  int hidden_dim_;
  int num_blocks_;
  int reference_rollouts_per_action_;
  int leader_rollouts_;
  int target_batch_size_;
  uint64_t seed_;
  bool use_successive_halving_ = true;
  bool fixed_top5_candidates_ = true;
  int max_inflight_worlds_ = 192;
  int num_evaluators_ = 1;
  int top5_min_budget_ = 576;
  bool all_buy_candidates_ = true;
  double reserve_ms_ = 10000.0;
  bool full_search_ = false;
  bool superhuman_mode_ = false;
  double win_speed_tiebreak_eps_ = 0.0;
  bool ceiling_aware_margin_ = true;
  bool unbiased_stage2_gate_ = false;
  double kl_policy_tau_ = 0.0;
  double prior_log_ratio_weight_ = 0.0;
  double stage1_high_conf_prior_skip_ = 0.95;
  bool use_event_keyed_crn_ = true;
  bool enable_fp8_trunk_ = false;
  bool enable_fast_greedy_ = false;
  bool enable_three_arm_stage2_ = false;
  double three_arm_max_s1_gap_ = 0.08;
  double three_arm_prune_se_ = 1.5;
  int stage2_early_stop_min_worlds_ = 320;
  double min_override_margin_ = 0.05;
  double min_override_t_stat_ = 1.00;
  double stage1_futility_stop_margin_ = -1e9;
  int stage1_futility_min_worlds_ = 12;
  double gumbel_q_scale_ = 0.0;
  double max_agent_decision_ms_ = 49200.0;
  double max_other_decision_ms_ = 30000.0;
  double max_leader_decision_ms_ = 25000.0;
  int stage1_max_ref_rollouts_ = 320;
  int stage1_top_k_ = 5;
  double stage1_budget_frac_ = 0.46;
  bool use_weighted_rem_budget_ = false;
  bool enable_reveal_turn_lookahead_ = false;
  double close_root_time_ext_factor_ = 1.0;
  double close_root_s1_gap_ = 0.12;
  double hybrid_v_next_alpha_agent_early_ = 1.0;
  double hybrid_v_next_alpha_agent_late_ = 1.0;
  double hybrid_v_next_alpha_combat_ = 1.0;
  double hybrid_v_next_alpha_combat_early_ = -1.0;
  double high_cert_override_margin_ = 0.0;
  double high_cert_override_t_stat_ = 3.0;
  bool high_cert_combat_only_ = false;
  bool search_v2_ = false;
  bool search_v2_round_priors_initialized_ = false;
  dune_imperium::SearchV2TuningConfig search_v2_tuning_{};
  uint64_t search_seed_counter_ = 0;

  int rollout_num_blocks_ = 16;
  bool is_ftt_ = false;
  bool rollout_is_ftt_ = false;
  std::string rollout_checkpoint_path_ = "";
  bool cuda_superhuman_priors_initialized_ = false;

  bool enable_macro_space_candidates_ = false;
  int macro_space_min_round_ = 1;
  bool macro_space_collision_only_ = false;
  Action pending_macro_space_hint_ = kInvalidAction;

  bool enable_endgame_ply2_ = false;
  bool endgame_ply2_stage2_only_ = true;
  int endgame_ply2_worlds_ = 4;
  double endgame_ply2_margin_ = 0.12;

  bool enable_intrigue_belief_ = false;
  double intrigue_belief_age_combat_slope_ = 0.25;
  double intrigue_belief_age_endgame_slope_ = 0.30;
  double intrigue_belief_close_pass_combat_penalty_ = -1.20;
  bool enable_learned_opponent_belief_ = false;
  int learned_belief_sir_candidates_ = 8;
  double learned_belief_temperature_ = 1.0;
  int learned_belief_min_round_ = 1;
  bool learned_belief_on_purchases_ = true;
  bool enable_endgame_subgame_resolve_ = false;
  int endgame_subgame_min_round_ = 7;
  int endgame_subgame_min_vp_ = 7;
  int endgame_subgame_worlds_ = 8;
  int endgame_subgame_iterations_ = 64;
  double endgame_subgame_pkl_lambda_ = 1.0;
  double endgame_subgame_min_margin_ = 0.05;
  bool rescue_optional_abilities_ = false;

  struct CachedJointFollowupStep {
    std::vector<Action> expected_history;
    Action action = kInvalidAction;
    double q = 0.0;
    int visits = 0;
  };
  int cached_joint_followup_round_ = -1;
  Player cached_joint_followup_player_ = kInvalidPlayer;
  std::vector<CachedJointFollowupStep> cached_joint_followups_;
  int cached_macro_followup_round_ = -1;
  Player cached_macro_followup_player_ = kInvalidPlayer;
  std::vector<CachedJointFollowupStep> cached_macro_followups_;

  bool has_active_session_ = false;
  bool has_pending_commit_ = false;
  Player last_player_ = kInvalidPlayer;
  int last_round_ = -1;
  int last_hand_ = 0;
  int last_intrigues_ = 0;
  std::vector<Action> last_history_;

  int session_new_simulations_completed_ = 0;
  double session_elapsed_time_ms_ = 0.0;
  double turn_elapsed_search_time_ms_ = 0.0;
  double ms_per_rollout_ema_ = 24.0;
  std::array<double, 12> ms_per_rollout_by_round_{
      {20.2, 18.5, 17.3, 15.2, 13.4, 10.6, 8.5, 6.1, 4.3, 3.2, 2.5, 2.0}};

  std::unique_ptr<State> last_search_state_;
  DuneSearchResult last_search_result_;
  std::atomic<bool> cancel_requested_{false};

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace open_spiel

#endif // OPEN_SPIEL_EXAMPLES_DUNE_SEARCH_SESSION_H_
