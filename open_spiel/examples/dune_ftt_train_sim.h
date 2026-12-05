#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_SIM_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_SIM_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/examples/dune_ftt_evaluator.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_network_helpers.h"
#include "open_spiel/examples/dune_semantic_action_descriptors.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace dune_ftt {

struct FttTransition {
  FttStepInput step;
  FttPrivilegedOverlay priv;
  dune_semantic::CandidateActionData cands;
  std::vector<int64_t> field_indices;
  int chosen_cand_idx = 0;
  Action chosen_action = kInvalidAction;
  float behavior_log_prob = 0.0f;
  float v_pub = 0.0f;
  float reward = 0.0f;
  int64_t episode_id = 0;
  int round_number = 1;
  int player = 0;
  bool done = false;
  bool is_learner = true;
  int decision_role = 0;       // 0..6 matching DuneDecisionRole
  bool is_off_policy = false;  // true if overridden by random_leader_draft or purchase_exploration
  std::vector<float> teacher_probs;  // populated when mode == "distill"
  float teacher_value = 0.0f;
  int current_vp = 0;
  std::array<float, 5> future_targets = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

struct FttEpisodeSeatTrajectory {
  int64_t episode_id = 0;
  int seat = 0;
  std::vector<FttTransition> steps;
  float terminal_return = 0.0f;
  int placement = 4;
  int ending_round = 1;
};

struct FttRolloutConfig {
  std::string mode = "vrpo";
  int rollout_games = 64;
  int threads = 32;
  uint64_t master_seed = 11;
  uint64_t start_episode_id = 0;
  int seed_scheme_version = 2;
  double gamma = 1.0;
  float logit_cap = 10.0f;
  bool random_leader_draft = true;
  bool purchase_exploration = false;
  bool deterministic_eval = false;
  std::string terminal_reward_mode = "placement";
  double round7_speed_bonus = 0.0;
  double win_speed_bonus_per_round = 0.0;
  double reward_scale = 4.0;
  double specimen_exchange_penalty = 0.5;
  double family_atomics_penalty = 0.10;
  double plot_intrigue_penalty = 0.03;
  int plot_intrigue_exemption_threshold = 3;
  bool allow_shaping = true;
  float reward_lambda = 1.0f;
  double pool_game_fraction = 0.0;
  int pool_opponents_per_game = 0;
  std::string pool_type = "ftt";
  bool extract_privileged_overlay = true;
};

struct FttRolloutSummary {
  std::vector<FttEpisodeSeatTrajectory> trajectories;
  int games_completed = 0;
  uint64_t total_learner_steps = 0;
  uint64_t total_env_steps = 0;
  double avg_ending_round = 0.0;
  double mean_episode_return = 0.0;
  uint64_t shaping_penalties_applied = 0;
  uint64_t specimen_conversions = 0;
  uint64_t atomics_penalized = 0;
  uint64_t plot_penalized = 0;
  uint64_t next_episode_id = 0;
};

int ClassifyFttDecisionRole(const std::vector<Action>& legal_actions);
std::vector<Action> BuildFttPurchaseExplorationCandidates(
    const std::vector<Action>& legal_actions);

FttRolloutSummary CollectFttRollouts(
    const Game& game,
    const FttRolloutConfig& cfg,
    const std::shared_ptr<DuneFttBatchedEvaluator>& learner_eval,
    const std::vector<std::shared_ptr<DuneFttBatchedEvaluator>>& pool_ftt_evals,
    const std::vector<std::shared_ptr<open_spiel::IGameEvaluator>>& pool_mlp_evals,
    const std::shared_ptr<open_spiel::IGameEvaluator>& teacher_eval = nullptr,
    const std::shared_ptr<DuneFttBatchedEvaluator>& teacher_ftt_eval = nullptr);

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_SIM_H_
