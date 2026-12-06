#include "open_spiel/examples/dune_ftt_train_sim.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/examples/dune_specimen_conversion.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/games/dune_imperium/dune_imperium_content.h"
#include "open_spiel/games/dune_imperium/dune_imperium_content_generated.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

namespace di = ::open_spiel::dune_imperium;

struct FttSeatAssignment {
  std::array<bool, 4> is_learner_seat = {true, true, true, true};
  std::array<size_t, 4> opponent_pool_indices = {0, 0, 0, 0};
};

FttSeatAssignment ComputeFttMixedPoolSeatAssignment(
    uint64_t master_seed,
    uint64_t episode_id,
    size_t pool_size,
    double pool_game_fraction,
    int pool_opponents_per_game) {
  FttSeatAssignment assignment;
  if (pool_size == 0 || pool_game_fraction <= 0.0 ||
      pool_opponents_per_game <= 0) {
    return assignment;
  }
  const uint64_t opp_assign_seed = dune_seed::DeriveSeed(
      master_seed, dune_seed::kDomainTrain, episode_id,
      dune_seed::kStreamOpponentAssign);
  std::mt19937_64 opp_rng = dune_seed::MakeRng64(opp_assign_seed);
  std::uniform_real_distribution<double> u_dist(0.0, 1.0);
  if (u_dist(opp_rng) >= pool_game_fraction) {
    return assignment;
  }
  const int k = std::clamp(pool_opponents_per_game, 1, 3);
  std::array<int, 4> seats = {0, 1, 2, 3};
  for (int i = 0; i < k; ++i) {
    std::uniform_int_distribution<int> seat_dist(i, 3);
    std::swap(seats[i], seats[seat_dist(opp_rng)]);
    assignment.is_learner_seat[seats[i]] = false;
  }
  std::uniform_int_distribution<size_t> opp_dist(0, pool_size - 1);
  for (int p = 0; p < 4; ++p) {
    if (!assignment.is_learner_seat[p]) {
      assignment.opponent_pool_indices[p] = opp_dist(opp_rng);
    }
  }
  return assignment;
}

bool IsPlotIntriguePlayAction(Action action) {
  return action >= di::kActionPlayIntriguePlotCard0 &&
         action < di::kActionPlayIntriguePlotCard0 + di::kMaxIntrigueCards;
}

std::vector<double> ComputeTerminalReturnsLocal(
    const State& state,
    const std::string& reward_mode,
    double round7_speed_bonus,
    double win_speed_bonus_per_round) {
  const std::vector<double> raw_returns = state.Returns();
  const int num_players = state.NumPlayers();
  std::vector<double> terminal_returns = raw_returns;
  if (num_players <= 0 || raw_returns.empty()) {
    return terminal_returns;
  }

  const double max_raw =
      *std::max_element(raw_returns.begin(), raw_returns.end());
  int num_tied_first = 0;
  int sole_winner = -1;
  for (int p = 0; p < num_players; ++p) {
    if (std::abs(raw_returns[p] - max_raw) < 1e-6) {
      ++num_tied_first;
      sole_winner = p;
    }
  }
  if (num_tied_first != 1) {
    sole_winner = -1;
  }

  if (reward_mode == "first_place") {
    const double tied_first_reward =
        static_cast<double>(num_players - num_tied_first) /
        static_cast<double>(std::max(1, num_tied_first));
    for (int p = 0; p < num_players; ++p) {
      if (std::abs(raw_returns[p] - max_raw) < 1e-6) {
        terminal_returns[p] = tied_first_reward;
      } else {
        terminal_returns[p] = -1.0;
      }
    }
  } else if (reward_mode != "placement") {
    SpielFatalError("Unknown terminal_reward_mode: " + reward_mode);
  }

  if (round7_speed_bonus != 0.0 || win_speed_bonus_per_round != 0.0) {
    const auto* dune_state =
        dynamic_cast<const di::DuneImperiumState*>(&state);
    const int rounds_played =
        (dune_state != nullptr) ? dune_state->GetCurrentRound() : 0;
    if (dune_state != nullptr && rounds_played > 0 && sole_winner >= 0 &&
        std::abs(max_raw - 2.25) < 1e-6) {
      if (round7_speed_bonus != 0.0 && rounds_played <= 7) {
        terminal_returns[sole_winner] += round7_speed_bonus;
      }
      if (win_speed_bonus_per_round != 0.0) {
        const int rounds_saved = std::clamp(9 - rounds_played, 0, 4);
        terminal_returns[sole_winner] +=
            win_speed_bonus_per_round * static_cast<double>(rounds_saved);
      }
    }
  }
  return terminal_returns;
}

std::vector<double> SoftmaxCompactLogits(const std::vector<float>& logits,
                                         size_t n_actions) {
  std::vector<double> probs(n_actions, 0.0);
  if (n_actions == 0) {
    return probs;
  }
  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n_actions && i < logits.size(); ++i) {
    if (std::isfinite(logits[i])) {
      max_logit = std::max(max_logit, logits[i]);
    }
  }
  double total_weight = 0.0;
  for (size_t i = 0; i < n_actions; ++i) {
    double w = 0.0;
    if (i < logits.size() && std::isfinite(logits[i]) &&
        std::isfinite(max_logit)) {
      w = std::exp(static_cast<double>(logits[i] - max_logit));
      if (!std::isfinite(w) || w < 0.0) {
        w = 0.0;
      }
    }
    probs[i] = w;
    total_weight += w;
  }
  if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
    const double u = 1.0 / static_cast<double>(n_actions);
    probs.assign(n_actions, u);
    return probs;
  }
  for (double& p : probs) {
    p /= total_weight;
  }
  return probs;
}

std::vector<double> SoftmaxFullActionLogits(
    const std::vector<float>& full_logits,
    const std::vector<Action>& legal_actions) {
  std::vector<float> compact(legal_actions.size(), 0.0f);
  for (size_t i = 0; i < legal_actions.size(); ++i) {
    const Action a = legal_actions[i];
    if (a >= 0 && static_cast<size_t>(a) < full_logits.size()) {
      compact[i] = full_logits[a];
    } else {
      compact[i] = -std::numeric_limits<float>::infinity();
    }
  }
  return SoftmaxCompactLogits(compact, legal_actions.size());
}

struct TrainRolloutScratch {
  std::vector<float> v5_obs_scratch;
  std::vector<float> mlp_obs_scratch;
  FttStepInput step_input;
};

EvalResult EvaluateMlpState(
    const di::DuneImperiumState& dune_state,
    Player player,
    const std::vector<Action>& legal_actions,
    const std::shared_ptr<open_spiel::IGameEvaluator>& eval,
    const dune_semantic::CandidateActionData* v5_cands_opt,
    float logit_cap,
    const std::vector<float>* precomputed_v5_obs_opt = nullptr,
    std::vector<float>* obs_scratch_opt = nullptr) {
  const di::MarketAppendixMode market_mode = eval->MarketMode();
  const di::DeckPoolSemantics deck_sem = eval->DeckPoolSemantics();
  const int obs_size =
      di::GetInformationStateSchema(market_mode, deck_sem).size;

  std::vector<float> local_obs;
  const std::vector<float>* obs_ptr = nullptr;
  if (precomputed_v5_obs_opt != nullptr &&
      market_mode == di::MarketAppendixMode::kFullPublicInformationV5 &&
      deck_sem == di::DeckPoolSemantics::kFixed &&
      static_cast<int>(precomputed_v5_obs_opt->size()) == obs_size) {
    obs_ptr = precomputed_v5_obs_opt;
  } else {
    std::vector<float>& obs =
        (obs_scratch_opt != nullptr) ? *obs_scratch_opt : local_obs;
    obs.assign(obs_size, 0.0f);
    dune_state.InformationStateTensorWithAppendix(
        player, market_mode, absl::MakeSpan(obs), deck_sem);
    obs_ptr = &obs;
  }

  dune_semantic::CandidateActionData local_cands;
  const dune_semantic::CandidateActionData* p_cands = nullptr;
  if (eval->HasSemanticScorer()) {
    const std::string schema = eval->SemanticDescriptorSchema();
    if (v5_cands_opt != nullptr &&
        schema == dune_semantic::kDescriptorSchemaVersionV5) {
      p_cands = v5_cands_opt;
    } else {
      dune_semantic::ExtractCandidateDescriptors(dune_state, legal_actions,
                                                 &local_cands, schema);
      p_cands = &local_cands;
    }
  }

  EvalResult res = eval->EvaluateWithActions(*obs_ptr, p_cands);
  open_spiel::CenterAndCapLegalLogits(res.logits, legal_actions, logit_cap);
  return res;
}

struct HarvestedSnapshotEntry {
  uint64_t episode_id = 0;
  size_t index_in_ep = 0;
  FttRestartSnapshot snapshot;
};

struct WorkerRolloutOutput {
  std::vector<FttEpisodeSeatTrajectory> trajectories;
  std::vector<HarvestedSnapshotEntry> harvested_snapshots;
  int games_completed = 0;
  int restart_games_completed = 0;
  uint64_t total_learner_steps = 0;
  uint64_t total_env_steps = 0;
  double sum_ending_round = 0.0;
  double sum_episode_return = 0.0;
  uint64_t count_episode_returns = 0;
  uint64_t shaping_penalties_applied = 0;
  uint64_t specimen_conversions = 0;
  uint64_t atomics_penalized = 0;
  uint64_t plot_penalized = 0;
};

void RunSingleFttEpisode(
    int worker_id,
    uint64_t episode_id,
    const Game& game,
    const FttRolloutConfig& cfg,
    const std::shared_ptr<DuneFttBatchedEvaluator>& learner_eval,
    const std::vector<std::shared_ptr<DuneFttBatchedEvaluator>>& pool_ftt_evals,
    const std::vector<std::shared_ptr<open_spiel::IGameEvaluator>>& pool_mlp_evals,
    const std::shared_ptr<open_spiel::IGameEvaluator>& teacher_eval,
    const std::shared_ptr<DuneFttBatchedEvaluator>& teacher_ftt_eval,
    const FttRestartPool* restart_pool,
    WorkerRolloutOutput* out,
    TrainRolloutScratch* scratch) {
  const bool use_ftt_pool = (cfg.pool_type == "ftt");
  const size_t pool_size =
      use_ftt_pool ? pool_ftt_evals.size() : pool_mlp_evals.size();
  const FttSeatAssignment seats = ComputeFttMixedPoolSeatAssignment(
      cfg.master_seed, episode_id, pool_size, cfg.pool_game_fraction,
      cfg.pool_opponents_per_game);
  const int pool_k = std::clamp(cfg.pool_opponents_per_game, 1, 3);
  std::array<int, 4> seat_to_pool_slot = {-1, -1, -1, -1};
  int pool_slot_cnt = 0;
  for (int p = 0; p < 4; ++p) {
    if (!seats.is_learner_seat[p]) {
      seat_to_pool_slot[p] = pool_slot_cnt++;
    }
  }

  std::mt19937_64 chance_rng = dune_seed::MakeRng64(dune_seed::DeriveSeed(
      cfg.master_seed, dune_seed::kDomainTrain, episode_id,
      dune_seed::kStreamChance));
  std::array<std::mt19937_64, 4> policy_rng;
  for (int p = 0; p < 4; ++p) {
    policy_rng[p] = dune_seed::MakeRng64(dune_seed::DeriveSeed(
        cfg.master_seed, dune_seed::kDomainTrain, episode_id,
        dune_seed::kStreamPolicyPlayer0 + p));
  }

  bool do_purchase_explore = false;
  int explore_seat = -1;
  int forced_round_1 = -1;
  int forced_round_2 = -1;
  bool forced_round_1_done = false;
  bool forced_round_2_done = false;
  std::mt19937_64 explore_rng;
  if (cfg.purchase_exploration) {
    explore_rng = dune_seed::MakeRng64(dune_seed::DeriveSeed(
        cfg.master_seed, dune_seed::kDomainTrain, episode_id,
        dune_seed::kStreamPurchaseExploration));
    std::uniform_real_distribution<double> u_dist(0.0, 1.0);
    if (u_dist(explore_rng) < 0.10) {
      std::vector<int> learner_seats;
      for (int p = 0; p < 4; ++p) {
        if (seats.is_learner_seat[p]) learner_seats.push_back(p);
      }
      if (!learner_seats.empty()) {
        std::uniform_int_distribution<size_t> s_dist(0,
                                                     learner_seats.size() - 1);
        explore_seat = learner_seats[s_dist(explore_rng)];
        do_purchase_explore = true;
        std::vector<int> rounds = {1, 2, 3, 4, 5, 6};
        std::shuffle(rounds.begin(), rounds.end(), explore_rng);
        forced_round_1 = rounds[0];
        forced_round_2 = rounds[1];
      }
    }
  }

  bool do_synergy_explore = false;
  int synergy_seat = -1;
  FttSynergyFamily synergy_family = FttSynergyFamily::kNone;
  int synergy_forced_count = 0;
  constexpr int kMaxSynergyForced = 4;
  std::mt19937_64 synergy_rng;
  if (cfg.synergy_exploration_prob > 0.0 && cfg.mode != "distill" &&
      !cfg.deterministic_eval) {
    synergy_rng = dune_seed::MakeRng64(dune_seed::DeriveSeed(
        cfg.master_seed, dune_seed::kDomainTrain, episode_id, 0x53594E45ULL));
    std::uniform_real_distribution<double> u_syn(0.0, 1.0);
    if (u_syn(synergy_rng) < cfg.synergy_exploration_prob) {
      std::vector<int> learner_seats;
      for (int p = 0; p < 4; ++p) {
        if (seats.is_learner_seat[p]) learner_seats.push_back(p);
      }
      if (!learner_seats.empty()) {
        std::uniform_int_distribution<size_t> s_dist(0,
                                                     learner_seats.size() - 1);
        synergy_seat = learner_seats[s_dist(synergy_rng)];
        std::uniform_int_distribution<int> f_dist(1, 3);
        synergy_family = static_cast<FttSynergyFamily>(f_dist(synergy_rng));
        do_synergy_explore = true;
      }
    }
  }

  std::array<std::vector<FttTransition>, 4> seat_steps;
  std::array<bool, 4> learner_slot_started = {false, false, false, false};
  std::array<bool, 4> pool_slot_started = {false, false, false, false};

  const bool restarts_enabled =
      (restart_pool != nullptr && cfg.restart_game_fraction > 0.0 &&
       teacher_eval == nullptr && teacher_ftt_eval == nullptr);
  const bool can_restart = restarts_enabled && (restart_pool->Size() > 0);
  std::mt19937_64 restart_rng;
  if (restarts_enabled) {
    restart_rng = dune_seed::MakeRng64(dune_seed::DeriveSeed(
        cfg.master_seed, dune_seed::kDomainTrain, episode_id, 0x52535452ULL));
  }
  const FttRestartSnapshot* restart_snap = nullptr;
  if (can_restart) {
    std::uniform_real_distribution<double> u_dist(0.0, 1.0);
    if (u_dist(restart_rng) < cfg.restart_game_fraction) {
      restart_snap = restart_pool->SampleWeighted(restart_rng);
    }
  }

  std::unique_ptr<State> state = (restart_snap != nullptr)
                                     ? restart_snap->state->Clone()
                                     : game.NewInitialState();
  const auto* dune_state =
      dynamic_cast<const di::DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune_state != nullptr);

  if (restart_snap != nullptr) {
    out->restart_games_completed += 1;
    const dune_semantic::CandidateActionData empty_cands;
    const std::vector<int64_t> empty_fidx;
    for (int p = 0; p < 4; ++p) {
      const auto& prefix = restart_snap->seat_prefix[p];
      if (seats.is_learner_seat[p]) {
        if (!prefix.empty()) {
          const int64_t p_slot_id =
              static_cast<int64_t>(worker_id) * 4 + static_cast<int64_t>(p);
          for (size_t idx = 0; idx < prefix.size(); ++idx) {
            const bool reset_slot = (idx == 0);
            const FttEvalResult warm_res =
                cfg.deterministic_eval
                    ? learner_eval->EvaluateStepSync(
                          p_slot_id, prefix[idx], empty_cands, empty_fidx,
                          reset_slot, /*advance_pos=*/true)
                    : learner_eval->EvaluateStep(
                          p_slot_id, prefix[idx], empty_cands, empty_fidx,
                          reset_slot, /*advance_pos=*/true);
            SPIEL_CHECK_TRUE(warm_res.ok);
          }
          learner_slot_started[p] = true;
        }
        for (const FttStepInput& prefix_step : prefix) {
          FttTransition tr;
          tr.step = prefix_step;
          tr.episode_id = static_cast<int64_t>(episode_id);
          tr.round_number = restart_snap->round_number;
          tr.player = p;
          tr.done = false;
          tr.is_learner = true;
          tr.is_context_prefix = true;
          tr.reward = 0.0f;
          seat_steps[p].push_back(std::move(tr));
        }
      } else if (use_ftt_pool &&
                 seats.opponent_pool_indices[p] < pool_ftt_evals.size() &&
                 pool_ftt_evals[seats.opponent_pool_indices[p]] != nullptr) {
        if (!prefix.empty()) {
          const auto& opp_eval = pool_ftt_evals[seats.opponent_pool_indices[p]];
          const int p_slot = seat_to_pool_slot[p];
          SPIEL_CHECK_GE(p_slot, 0);
          SPIEL_CHECK_LT(p_slot, pool_k);
          const int64_t pool_slot_id =
              static_cast<int64_t>(worker_id) * static_cast<int64_t>(pool_k) +
              static_cast<int64_t>(p_slot);
          for (size_t idx = 0; idx < prefix.size(); ++idx) {
            const bool reset_slot = (idx == 0);
            const FttEvalResult warm_res =
                cfg.deterministic_eval
                    ? opp_eval->EvaluateStepSync(
                          pool_slot_id, prefix[idx], empty_cands, empty_fidx,
                          reset_slot, /*advance_pos=*/true)
                    : opp_eval->EvaluateStep(
                          pool_slot_id, prefix[idx], empty_cands, empty_fidx,
                          reset_slot, /*advance_pos=*/true);
            SPIEL_CHECK_TRUE(warm_res.ok);
          }
          pool_slot_started[p] = true;
        }
      }
    }
  }

  const bool all_learner =
      seats.is_learner_seat[0] && seats.is_learner_seat[1] &&
      seats.is_learner_seat[2] && seats.is_learner_seat[3];
  const bool harvest_snapshots =
      restarts_enabled && (restart_snap == nullptr) && all_learner;
  const int max_prefix = std::max(
      0, static_cast<int>(learner_eval->Config().temporal_window) - 1);
  std::array<std::deque<FttStepInput>, 4> recent_steps;
  constexpr size_t kMaxSnapshotsPerGame = 2;
  std::vector<FttRestartSnapshot> ep_harvested;
  size_t eligible_seen = 0;

  const bool is_distill = (cfg.mode == "distill");
  const bool need_priv = cfg.extract_privileged_overlay;

  int moves = 0;
  while (!state->IsTerminal()) {
    ++moves;
    SPIEL_CHECK_LE(moves, 5000);

    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      const Action action =
          game.GetType().chance_mode == GameType::ChanceMode::kSampledStochastic
              ? outcomes.front().first
              : open_spiel::SampleAction(
                    outcomes,
                    std::uniform_real_distribution<double>(0.0, 1.0)(chance_rng))
                    .first;
      state->ApplyAction(action);
      continue;
    }

    if (state->CurrentPlayer() == kSimultaneousPlayerId) {
      std::vector<Action> joint_action;
      joint_action.reserve(game.NumPlayers());
      for (int p = 0; p < game.NumPlayers(); ++p) {
        const auto p_actions = state->LegalActions(p);
        if (p_actions.empty()) {
          joint_action.push_back(0);
        } else {
          std::uniform_int_distribution<size_t> dis(0, p_actions.size() - 1);
          joint_action.push_back(p_actions[dis(policy_rng[p])]);
        }
      }
      state->ApplyActions(joint_action);
      continue;
    }

    const Player current_player = state->CurrentPlayer();
    SPIEL_CHECK_GE(current_player, 0);
    SPIEL_CHECK_LT(current_player, 4);
    const std::vector<Action> legal_actions = state->LegalActions();
    SPIEL_CHECK_FALSE(legal_actions.empty());

    const bool is_learner = seats.is_learner_seat[current_player];
    const int64_t slot_id =
        static_cast<int64_t>(worker_id) * 4 + static_cast<int64_t>(current_player);

    if (!is_learner && !use_ftt_pool &&
        !pool_mlp_evals.empty()) {
      const size_t opp_idx = seats.opponent_pool_indices[current_player];
      EvalResult opp_res = EvaluateMlpState(
          *dune_state, current_player, legal_actions, pool_mlp_evals[opp_idx],
          /*v5_cands_opt=*/nullptr, cfg.logit_cap,
          /*precomputed_v5_obs_opt=*/nullptr, &scratch->mlp_obs_scratch);
      const std::vector<double> probs =
          SoftmaxFullActionLogits(opp_res.logits, legal_actions);
      std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
      size_t chosen_idx = dist(policy_rng[current_player]);
      if (cfg.random_leader_draft &&
          dune_state->phase() == di::GamePhase::kLeaderDraft) {
        std::uniform_int_distribution<size_t> u_pick(0,
                                                     legal_actions.size() - 1);
        chosen_idx = u_pick(policy_rng[current_player]);
      }
      state->ApplyAction(legal_actions[chosen_idx]);
      ++out->total_env_steps;
      continue;
    }

    dune_semantic::CandidateActionData cands;
    ExtractFttStepInput(*dune_state, current_player, legal_actions,
                        &scratch->step_input, &cands,
                        &scratch->v5_obs_scratch);

    std::vector<int64_t> field_indices(legal_actions.size());
    for (size_t k = 0; k < legal_actions.size(); ++k) {
      field_indices[k] = static_cast<int64_t>(MapActionToFieldIndex(
          *dune_state, current_player, legal_actions[k], scratch->step_input));
    }

    std::vector<double> probs;
    float step_v_pub = 0.0f;
    std::vector<float> distill_teacher_probs;
    float distill_teacher_value = 0.0f;
    size_t chosen_idx = 0;
    bool step_is_off_policy = false;

    if (is_distill && is_learner &&
        (teacher_eval != nullptr || teacher_ftt_eval != nullptr)) {
      if (teacher_ftt_eval != nullptr) {
        const bool reset_slot = !learner_slot_started[current_player];
        learner_slot_started[current_player] = true;
        FttEvalResult t_res = cfg.deterministic_eval
                                  ? teacher_ftt_eval->EvaluateStepSync(
                                        slot_id, scratch->step_input, cands,
                                        field_indices, reset_slot,
                                        /*advance_pos=*/true)
                                  : teacher_ftt_eval->EvaluateStep(
                                        slot_id, scratch->step_input, cands,
                                        field_indices, reset_slot,
                                        /*advance_pos=*/true);
        probs = SoftmaxCompactLogits(t_res.logits, legal_actions.size());
        step_v_pub = t_res.value;
        distill_teacher_value = t_res.value;
      } else {
        EvalResult t_res = EvaluateMlpState(
            *dune_state, current_player, legal_actions, teacher_eval,
            &cands, cfg.logit_cap, &scratch->v5_obs_scratch,
            &scratch->mlp_obs_scratch);
        probs = SoftmaxFullActionLogits(t_res.logits, legal_actions);
        step_v_pub = t_res.value;
        distill_teacher_value = t_res.value;
      }
      std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
      chosen_idx = dist(policy_rng[current_player]);

      if (cfg.random_leader_draft &&
          dune_state->phase() == di::GamePhase::kLeaderDraft) {
        std::uniform_int_distribution<size_t> u_pick(
            0, legal_actions.size() - 1);
        chosen_idx = u_pick(policy_rng[current_player]);
      }

      distill_teacher_probs.resize(probs.size());
      for (size_t k = 0; k < probs.size(); ++k) {
        distill_teacher_probs[k] = static_cast<float>(probs[k]);
      }
    } else {
      FttEvalResult eval_res;
      if (is_learner) {
        const bool reset_slot = !learner_slot_started[current_player];
        learner_slot_started[current_player] = true;
        eval_res = cfg.deterministic_eval
                       ? learner_eval->EvaluateStepSync(
                             slot_id, scratch->step_input, cands, field_indices,
                             reset_slot, /*advance_pos=*/true)
                       : learner_eval->EvaluateStep(
                             slot_id, scratch->step_input, cands, field_indices,
                             reset_slot, /*advance_pos=*/true);
      } else {
        const size_t opp_idx = seats.opponent_pool_indices[current_player];
        const auto& opp_eval = pool_ftt_evals[opp_idx];
        const bool reset_slot = !pool_slot_started[current_player];
        pool_slot_started[current_player] = true;
        const int p_slot = seat_to_pool_slot[current_player];
        SPIEL_CHECK_GE(p_slot, 0);
        SPIEL_CHECK_LT(p_slot, pool_k);
        const int64_t pool_slot_id =
            static_cast<int64_t>(worker_id) * static_cast<int64_t>(pool_k) +
            static_cast<int64_t>(p_slot);
        eval_res = cfg.deterministic_eval
                       ? opp_eval->EvaluateStepSync(
                             pool_slot_id, scratch->step_input, cands,
                             field_indices, reset_slot, /*advance_pos=*/true)
                       : opp_eval->EvaluateStep(
                             pool_slot_id, scratch->step_input, cands,
                             field_indices, reset_slot, /*advance_pos=*/true);
      }

      probs = SoftmaxCompactLogits(eval_res.logits, legal_actions.size());
      std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
      chosen_idx = dist(policy_rng[current_player]);

      if (cfg.random_leader_draft &&
          dune_state->phase() == di::GamePhase::kLeaderDraft) {
        std::uniform_int_distribution<size_t> u_pick(0,
                                                     legal_actions.size() - 1);
        chosen_idx = u_pick(policy_rng[current_player]);
        step_is_off_policy = true;
      }

      if (is_learner && !is_distill && do_purchase_explore &&
          current_player == explore_seat &&
          dune_state->IsPlayerInRevealTurn(current_player)) {
        const int cur_round = dune_state->GetCurrentRound();
        const bool round_eligible =
            (cur_round == forced_round_1 && !forced_round_1_done) ||
            (cur_round == forced_round_2 && !forced_round_2_done);
        if (round_eligible) {
          const auto buy_cands =
              BuildFttPurchaseExplorationCandidates(legal_actions);
          if (buy_cands.size() >= 2) {
            std::uniform_int_distribution<size_t> b_pick(0, buy_cands.size() - 1);
            const Action forced_act = buy_cands[b_pick(explore_rng)];
            for (size_t k = 0; k < legal_actions.size(); ++k) {
              if (legal_actions[k] == forced_act) {
                chosen_idx = k;
                break;
              }
            }
            step_is_off_policy = true;
            if (cur_round == forced_round_1) forced_round_1_done = true;
            else if (cur_round == forced_round_2) forced_round_2_done = true;
          }
        }
      }
      if (is_learner && !is_distill && do_synergy_explore &&
          !step_is_off_policy && current_player == synergy_seat &&
          synergy_forced_count < kMaxSynergyForced &&
          dune_state->GetCurrentRound() <= 6 && legal_actions.size() >= 2) {
        const auto syn_cands = BuildFttSynergyExplorationCandidates(
            *dune_state, current_player, legal_actions, synergy_family);
        if (!syn_cands.empty()) {
          std::uniform_int_distribution<size_t> syn_pick(
              0, syn_cands.size() - 1);
          const Action forced_act = syn_cands[syn_pick(synergy_rng)];
          for (size_t k = 0; k < legal_actions.size(); ++k) {
            if (legal_actions[k] == forced_act) {
              chosen_idx = k;
              step_is_off_policy = true;
              ++synergy_forced_count;
              break;
            }
          }
        }
      }
      step_v_pub = eval_res.value;
    }

    const Action chosen_action = legal_actions[chosen_idx];
    const float behavior_log_prob =
        static_cast<float>(std::log(std::max(1e-12, probs[chosen_idx])));

    if (is_learner) {
      if (harvest_snapshots) {
        const int cur_round = dune_state->GetCurrentRound();
        const auto cur_phase = dune_state->phase();
        if (cur_round >= cfg.restart_min_round &&
            cur_round <= cfg.restart_max_round &&
            legal_actions.size() >= 2 &&
            cur_phase != di::GamePhase::kLeaderDraft &&
            cur_phase != di::GamePhase::kLeaderOfferChance) {
          auto make_snapshot = [&]() -> FttRestartSnapshot {
            FttRestartSnapshot snap;
            snap.state = state->Clone();
            for (int q = 0; q < 4; ++q) {
              snap.seat_prefix[q].assign(recent_steps[q].begin(),
                                         recent_steps[q].end());
            }
            snap.weight = ComputeFttRestartUncertaintyWeight(step_v_pub);
            snap.round_number = cur_round;
            return snap;
          };
          if (ep_harvested.size() < kMaxSnapshotsPerGame) {
            ep_harvested.push_back(make_snapshot());
          } else {
            std::uniform_int_distribution<size_t> r_dist(0, eligible_seen);
            const size_t j = r_dist(restart_rng);
            if (j < kMaxSnapshotsPerGame) {
              ep_harvested[j] = make_snapshot();
            }
          }
          ++eligible_seen;
        }
        if (max_prefix > 0) {
          recent_steps[current_player].push_back(scratch->step_input);
          if (static_cast<int>(recent_steps[current_player].size()) >
              max_prefix) {
            recent_steps[current_player].pop_front();
          }
        }
      }

      FttTransition tr;
      tr.step = scratch->step_input;
      if (need_priv) {
        ExtractFttPrivilegedOverlay(*dune_state, current_player, &tr.priv);
      }
      tr.cands = std::move(cands);
      tr.field_indices = std::move(field_indices);
      tr.chosen_cand_idx = static_cast<int>(chosen_idx);
      tr.chosen_action = chosen_action;
      tr.behavior_log_prob = behavior_log_prob;
      tr.v_pub = step_v_pub;
      tr.episode_id = static_cast<int64_t>(episode_id);
      tr.round_number = dune_state->GetCurrentRound();
      tr.player = current_player;
      tr.done = false;
      tr.is_learner = true;
      tr.decision_role = ClassifyFttDecisionRole(legal_actions);
      tr.is_off_policy = step_is_off_policy;
      if (!distill_teacher_probs.empty()) {
        tr.teacher_probs = std::move(distill_teacher_probs);
        tr.teacher_value = distill_teacher_value;
      }
      tr.current_vp = dune_state->GetPlayerVp(current_player);

      float step_reward = 0.0f;
      if (dune_shaping::IsSpecimenConversionAction(chosen_action)) {
        ++out->specimen_conversions;
        if (cfg.allow_shaping && cfg.specimen_exchange_penalty > 0.0) {
          step_reward -=
              static_cast<float>(cfg.specimen_exchange_penalty) * cfg.reward_lambda;
          ++out->shaping_penalties_applied;
        }
      }
      if (chosen_action == di::kActionFamilyAtomics) {
        const bool atomics_exempt =
            dune_state->IsPlayerInRevealTurn(current_player) &&
            (dune_state->PlayerPersuasion(current_player) > 0);
        if (!atomics_exempt) {
          ++out->atomics_penalized;
          if (cfg.allow_shaping && cfg.family_atomics_penalty > 0.0) {
            step_reward -=
                static_cast<float>(cfg.family_atomics_penalty) * cfg.reward_lambda;
            ++out->shaping_penalties_applied;
          }
        }
      }
      if (IsPlotIntriguePlayAction(chosen_action)) {
        const int hand_size = static_cast<int>(
            dune_state->GetIntrigueHandForTesting(current_player).size());
        if (hand_size < cfg.plot_intrigue_exemption_threshold) {
          ++out->plot_penalized;
          if (cfg.allow_shaping && cfg.plot_intrigue_penalty > 0.0) {
            step_reward -=
                static_cast<float>(cfg.plot_intrigue_penalty) * cfg.reward_lambda;
            ++out->shaping_penalties_applied;
          }
        }
      }
      tr.reward = step_reward;
      seat_steps[current_player].push_back(std::move(tr));
    }

    state->ApplyAction(chosen_action);
    ++out->total_env_steps;
  }

  for (size_t hi = 0; hi < ep_harvested.size(); ++hi) {
    out->harvested_snapshots.push_back(
        {episode_id, hi, std::move(ep_harvested[hi])});
  }

  const std::vector<double> raw_returns = state->Returns();
  const std::vector<double> terminal_returns = ComputeTerminalReturnsLocal(
      *state, cfg.terminal_reward_mode, cfg.round7_speed_bonus,
      cfg.win_speed_bonus_per_round);

  const float reward_scale =
      static_cast<float>(std::max(1e-6, cfg.reward_scale));
  const float max_terminal =
      (cfg.terminal_reward_mode == "first_place" ? 3.0f : 2.25f) +
      static_cast<float>(
          std::max(0.0, cfg.round7_speed_bonus) +
          4.0 * std::max(0.0, cfg.win_speed_bonus_per_round));
  const float effective_scale =
      (max_terminal > reward_scale)
          ? std::max(reward_scale, max_terminal + 0.05f)
          : reward_scale;

  const int ending_round = dune_state->GetCurrentRound();
  std::array<int, 4> final_vp = {0, 0, 0, 0};
  for (int q = 0; q < game.NumPlayers() && q < 4; ++q) {
    final_vp[q] = dune_state->GetPlayerVp(q);
  }
  out->games_completed += 1;
  out->sum_ending_round += static_cast<double>(ending_round);

  for (int p = 0; p < game.NumPlayers() && p < 4; ++p) {
    if (!seats.is_learner_seat[p] || seat_steps[p].empty() ||
        seat_steps[p].back().is_context_prefix) {
      continue;
    }
    seat_steps[p].back().reward += static_cast<float>(terminal_returns[p]);
    seat_steps[p].back().done = true;
    size_t active_steps = 0;
    for (auto& tr : seat_steps[p]) {
      if (!tr.is_context_prefix) {
        tr.reward = std::clamp(tr.reward / effective_scale, -1.0f, 1.0f);
        ++active_steps;
      }
    }

    int better_count = 0;
    for (int q = 0; q < game.NumPlayers(); ++q) {
      if (raw_returns[q] > raw_returns[p] + 1e-6) {
        ++better_count;
      }
    }

    const int placement = 1 + better_count;
    int max_opp_final_vp = 0;
    for (int q = 0; q < game.NumPlayers() && q < 4; ++q) {
      if (q != p) {
        max_opp_final_vp = std::max(max_opp_final_vp, final_vp[q]);
      }
    }
    int next_r_vp = final_vp[p];
    int last_seen_round = ending_round + 1;
    int vp_at_start_of_last_round = final_vp[p];
    for (size_t idx = seat_steps[p].size(); idx > 0; --idx) {
      auto& tr = seat_steps[p][idx - 1];
      if (tr.is_context_prefix) {
        break;
      }
      if (tr.round_number < last_seen_round) {
        next_r_vp = vp_at_start_of_last_round;
        last_seen_round = tr.round_number;
      }
      vp_at_start_of_last_round = tr.current_vp;
      tr.future_targets[0] = std::clamp(
          static_cast<float>(ending_round - tr.round_number) / 10.0f, 0.0f, 1.0f);
      tr.future_targets[1] = std::clamp(
          static_cast<float>(final_vp[p]) / 12.0f, 0.0f, 1.5f);
      tr.future_targets[2] = std::clamp(
          static_cast<float>(final_vp[p] - max_opp_final_vp) / 10.0f, -1.0f, 1.0f);
      tr.future_targets[3] = std::clamp(
          static_cast<float>(next_r_vp - tr.current_vp) / 4.0f, -0.5f, 1.0f);
      tr.future_targets[4] = (placement == 1) ? 1.0f : 0.0f;
    }

    FttEpisodeSeatTrajectory traj;
    traj.episode_id = static_cast<int64_t>(episode_id);
    traj.seat = p;
    traj.steps = std::move(seat_steps[p]);
    traj.terminal_return = std::clamp(
        static_cast<float>(terminal_returns[p]) / effective_scale, -1.0f, 1.0f);
    traj.placement = placement;
    traj.ending_round = ending_round;

    out->total_learner_steps += active_steps;
    out->sum_episode_return += static_cast<double>(traj.terminal_return);
    out->count_episode_returns += 1;
    out->trajectories.push_back(std::move(traj));
  }
}

}  // namespace

std::vector<Action> BuildFttPurchaseExplorationCandidates(
    const std::vector<Action>& legal_actions) {
  namespace di = ::open_spiel::dune_imperium;
  std::vector<Action> candidates;
  for (Action a : legal_actions) {
    if ((a >= di::kActionBuyImperiumRow0 &&
         a < di::kActionBuyImperiumRow0 + 8) ||
        (a >= di::kActionBuyHelenaReserve0 &&
         a < di::kActionBuyHelenaReserve0 + 8) ||
        a == di::kActionBuyReserveArrakisLiaison ||
        a == di::kActionBuyReserveTheSpiceMustFlow ||
        (a >= di::kActionTechAcquire0 && a < di::kActionTechAcquireSkip) ||
        (a >= di::kActionTleilaxuAcquire0 &&
         a < di::kActionTleilaxuAcquireSkip) ||
        (a >= di::kActionTechAcquireWithSolari0 &&
         a < di::kActionTechAcquireWithSolariSkip)) {
      candidates.push_back(a);
    }
  }
  if (candidates.empty()) return {};
  for (Action a : legal_actions) {
    if (a == di::kActionEndTurn || a == di::kActionTechAcquireSkip ||
        a == di::kActionTleilaxuAcquireSkip ||
        a == di::kActionTechAcquireWithSolariSkip) {
      candidates.push_back(a);
    }
  }
  if (candidates.size() < 2) return {};
  return candidates;
}

bool IsFttSynergyFamilyCard(int card_id, FttSynergyFamily family) {
  namespace di = ::open_spiel::dune_imperium;
  switch (family) {
    case FttSynergyFamily::kGraft:
      switch (card_id) {
        case di::kCardInterstellarConspiracy:
        case di::kCardPlannedCoupling:
        case di::kCardReplacementEyes:
        case di::kCardBeneTleilaxResearcher:
        case di::kCardDissectingKit:
        case di::kCardBeguilingPheromones:
        case di::kCardChairdog:
        case di::kCardFaceDancer:
        case di::kCardFaceDancerInitiate:
        case di::kCardGhola:
        case di::kCardGuildImpersonator:
        case di::kCardSligFarmer:
        case di::kCardStitchedHorror:
        case di::kCardTleilaxuInfiltrator:
        case di::kCardTwistedMentat:
        case di::kCardUnnaturalReflexes:
        case di::kCardUsurp:
          return true;
        default:
          return false;
      }
    case FttSynergyFamily::kTleilaxu:
      if (card_id >= di::kCardDissectingKit && card_id <= di::kCardUsurp) {
        return true;
      }
      switch (card_id) {
        case di::kCardBeneTleilaxLab:
        case di::kCardBeneTleilaxResearcher:
        case di::kCardOrganMerchants:
        case di::kCardTleilaxuMaster:
        case di::kCardTleilaxuSurgeon:
        case di::kCardKeysToPower:
        case di::kCardExperimentation:
          return true;
        default:
          return false;
      }
    case FttSynergyFamily::kTrash:
      switch (card_id) {
        case di::kCardGeneManipulation:
        case di::kCardGuildAdministrator:
        case di::kCardBeneGesseritSister:
        case di::kCardFirmGrip:
        case di::kCardReverendMotherMohiam:
        case di::kCardSietchReverendMother:
        case di::kCardShiftingAllegiances:
        case di::kCardMissionariaProtectiva:
        case di::kCardTestOfHumanity:
        case di::kCardBeneTleilaxLab:
        case di::kCardDissectingKit:
        case di::kCardBlankSlate:
        case di::kCardOrganMerchants:
        case di::kCardStitchedHorror:
        case di::kCardSubjectX137:
        case di::kCardFaceDancer:
        case di::kCardFaceDancerInitiate:
        case di::kCardGuildImpersonator:
        case di::kCardTleilaxuMaster:
          return true;
        default:
          return false;
      }
    case FttSynergyFamily::kNone:
    default:
      return false;
  }
}

std::vector<Action> BuildFttSynergyExplorationCandidates(
    const dune_imperium::DuneImperiumState& state,
    Player player,
    const std::vector<Action>& legal_actions,
    FttSynergyFamily family) {
  namespace di = ::open_spiel::dune_imperium;
  std::vector<Action> candidates;
  if (family == FttSynergyFamily::kNone || player < 0 || player >= 4) {
    return candidates;
  }
  auto is_starter_card = [](int cid) {
    return cid == di::kCardDagger || cid == di::kCardDiplomacy ||
           cid == di::kCardExperimentation || cid == di::kCardReconnaissance ||
           cid == di::kCardConvincingArgument || cid == di::kCardSeekAllies;
  };
  for (Action a : legal_actions) {
    if (a >= di::kActionBuyImperiumRow0 &&
        a < di::kActionBuyImperiumRow0 + 8) {
      const int slot = static_cast<int>(a - di::kActionBuyImperiumRow0);
      const int cid = state.GetImperiumRowCardForTesting(slot);
      if (IsFttSynergyFamilyCard(cid, family)) {
        candidates.push_back(a);
      }
    } else if (a >= di::kActionBuyHelenaReserve0 &&
               a < di::kActionBuyHelenaReserve0 + 8) {
      const size_t slot = static_cast<size_t>(a - di::kActionBuyHelenaReserve0);
      const auto& hcards = state.GetHelenaReservedCards(player);
      if (slot < hcards.size() && IsFttSynergyFamilyCard(hcards[slot], family)) {
        candidates.push_back(a);
      }
    } else if (a >= di::kActionTleilaxuAcquire0 &&
               a < di::kActionTleilaxuAcquireSkip) {
      const int slot = static_cast<int>(a - di::kActionTleilaxuAcquire0);
      const int cid = state.GetTleilaxuRowCardForTesting(slot);
      if (family == FttSynergyFamily::kTleilaxu ||
          IsFttSynergyFamilyCard(cid, family)) {
        candidates.push_back(a);
      }
    } else if (family == FttSynergyFamily::kTrash) {
      if (a >= di::kActionTrashHandCard0 &&
          a < di::kActionTrashHandCard0 + di::kTrashActionCardSpan) {
        const int cid = static_cast<int>(a - di::kActionTrashHandCard0);
        if (is_starter_card(cid)) {
          candidates.push_back(a);
        }
      } else if (a >= di::kActionTrashDiscardCard0 &&
                 a < di::kActionTrashDiscardCard0 + di::kTrashActionCardSpan) {
        const int cid = static_cast<int>(a - di::kActionTrashDiscardCard0);
        if (is_starter_card(cid)) {
          candidates.push_back(a);
        }
      }
    }
  }
  return candidates;
}

int ClassifyFttDecisionRole(const std::vector<Action>& legal_actions) {
  namespace di = ::open_spiel::dune_imperium;
  if (legal_actions.size() <= 1) {
    return 0;
  }

  // 1. Leader selection
  for (Action a : legal_actions) {
    if (a >= di::kActionLeaderPick0 && a < di::kActionBuyHelenaReserve0) {
      return 1;
    }
  }

  // 4. Purchase
  bool has_purchase = false;
  bool all_purchase_or_end_turn = true;
  for (Action a : legal_actions) {
    const bool is_purchase_action =
        (a >= di::kActionBuyImperiumRow0 &&
         a < di::kActionBuyImperiumRow0 + 8) ||
        (a >= di::kActionBuyHelenaReserve0 &&
         a < di::kActionBuyHelenaReserve0 + 8) ||
        (a == di::kActionBuyReserveArrakisLiaison) ||
        (a == di::kActionBuyReserveTheSpiceMustFlow) ||
        (a >= di::kActionTechAcquire0 && a <= di::kActionTechAcquireSkip) ||
        (a >= di::kActionTleilaxuAcquire0 &&
         a <= di::kActionTleilaxuAcquireSkip) ||
        (a >= di::kActionTechAcquireWithSolari0 &&
         a <= di::kActionTechAcquireWithSolariSkip);
    if (is_purchase_action) {
      has_purchase = true;
    }
    if (!is_purchase_action && a != di::kActionEndTurn) {
      all_purchase_or_end_turn = false;
      break;
    }
  }
  if (has_purchase && all_purchase_or_end_turn) {
    return 4;
  }

  // 5. CombatIntrigue
  for (Action a : legal_actions) {
    if (a == di::kActionCombatPass ||
        (a >= di::kActionPlayIntrigueCombatCard0 &&
         a < di::kActionPlayIntrigueCombatCard0 + di::kMaxIntrigueCards) ||
        (a >= di::kActionCombatCommit0 && a < di::kActionCombatCommit0 + 48)) {
      return 5;
    }
  }

  // 2. AgentPrimary vs 3. AgentContinuation
  bool has_agent_card_play = false;
  bool has_space_place = false;
  for (Action a : legal_actions) {
    if ((a >= di::kActionSelectAgentCard0 &&
         a < di::kActionSelectAgentCard0 + 256) ||
        a == di::kActionPlayKwisatzHaderach) {
      has_agent_card_play = true;
    }
    if (a >= di::kActionAgentSpaceConspire &&
        a <= di::kActionAgentSpaceSietchTabr) {
      has_space_place = true;
    }
  }
  if (has_agent_card_play && !has_space_place) {
    return 2;
  }
  if (has_space_place) {
    return 3;
  }

  // 6. OtherOptional fallback
  return 6;
}

FttRolloutSummary CollectFttRollouts(
    const Game& game,
    const FttRolloutConfig& cfg,
    const std::shared_ptr<DuneFttBatchedEvaluator>& learner_eval,
    const std::vector<std::shared_ptr<DuneFttBatchedEvaluator>>& pool_ftt_evals,
    const std::vector<std::shared_ptr<open_spiel::IGameEvaluator>>& pool_mlp_evals,
    const std::shared_ptr<open_spiel::IGameEvaluator>& teacher_eval,
    const std::shared_ptr<DuneFttBatchedEvaluator>& teacher_ftt_eval,
    FttRestartPool* restart_pool) {
  SPIEL_CHECK_TRUE(learner_eval != nullptr);
  SPIEL_CHECK_FALSE(teacher_eval != nullptr && teacher_ftt_eval != nullptr);
  const int num_games = std::max(0, cfg.rollout_games);
  const int num_threads = std::max(1, std::min(cfg.threads, std::max(1, num_games)));

  if (cfg.deterministic_eval) {
    learner_eval->ResetAllSlots();
    if (teacher_ftt_eval) {
      teacher_ftt_eval->ResetAllSlots();
    }
    for (const auto& pe : pool_ftt_evals) {
      if (pe) pe->ResetAllSlots();
    }
  }

  std::atomic<int> next_game_offset{0};
  std::vector<WorkerRolloutOutput> worker_outputs(num_threads);
  std::vector<std::thread> workers;
  workers.reserve(num_threads);

  for (int w = 0; w < num_threads; ++w) {
    workers.emplace_back([&, w]() {
      WorkerRolloutOutput& w_out = worker_outputs[w];
      TrainRolloutScratch scratch;
      while (true) {
        const int g = next_game_offset.fetch_add(1, std::memory_order_relaxed);
        if (g >= num_games) {
          break;
        }
        const uint64_t ep_id = cfg.start_episode_id + static_cast<uint64_t>(g);
        RunSingleFttEpisode(w, ep_id, game, cfg, learner_eval, pool_ftt_evals,
                            pool_mlp_evals, teacher_eval, teacher_ftt_eval,
                            restart_pool, &w_out, &scratch);
      }
    });
  }

  for (auto& th : workers) {
    th.join();
  }

  FttRolloutSummary summary;
  summary.next_episode_id =
      cfg.start_episode_id + static_cast<uint64_t>(num_games);

  double sum_round = 0.0;
  double sum_ret = 0.0;
  uint64_t count_ret = 0;

  std::vector<HarvestedSnapshotEntry> merged_harvested;
  for (auto& w_out : worker_outputs) {
    summary.games_completed += w_out.games_completed;
    summary.restart_games_completed += w_out.restart_games_completed;
    summary.total_learner_steps += w_out.total_learner_steps;
    summary.total_env_steps += w_out.total_env_steps;
    summary.shaping_penalties_applied += w_out.shaping_penalties_applied;
    summary.specimen_conversions += w_out.specimen_conversions;
    summary.atomics_penalized += w_out.atomics_penalized;
    summary.plot_penalized += w_out.plot_penalized;
    sum_round += w_out.sum_ending_round;
    sum_ret += w_out.sum_episode_return;
    count_ret += w_out.count_episode_returns;
    for (auto& traj : w_out.trajectories) {
      summary.trajectories.push_back(std::move(traj));
    }
    for (auto& h : w_out.harvested_snapshots) {
      merged_harvested.push_back(std::move(h));
    }
  }

  if (restart_pool != nullptr && !merged_harvested.empty()) {
    std::sort(merged_harvested.begin(), merged_harvested.end(),
              [](const HarvestedSnapshotEntry& a,
                 const HarvestedSnapshotEntry& b) {
                if (a.episode_id != b.episode_id) {
                  return a.episode_id < b.episode_id;
                }
                return a.index_in_ep < b.index_in_ep;
              });
    std::vector<FttRestartSnapshot> batch;
    batch.reserve(merged_harvested.size());
    for (auto& entry : merged_harvested) {
      batch.push_back(std::move(entry.snapshot));
    }
    summary.restart_snapshots_harvested = static_cast<int>(batch.size());
    restart_pool->AddBatch(std::move(batch));
  }

  std::sort(summary.trajectories.begin(), summary.trajectories.end(),
            [](const FttEpisodeSeatTrajectory& a,
               const FttEpisodeSeatTrajectory& b) {
              if (a.episode_id != b.episode_id) {
                return a.episode_id < b.episode_id;
              }
              return a.seat < b.seat;
            });

  summary.avg_ending_round =
      summary.games_completed > 0
          ? sum_round / static_cast<double>(summary.games_completed)
          : 0.0;
  summary.mean_episode_return =
      count_ret > 0 ? sum_ret / static_cast<double>(count_ret) : 0.0;
  return summary;
}

}  // namespace dune_ftt
}  // namespace open_spiel
