#include "open_spiel/examples/dune_wide_rollout_search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#include <ATen/Parallel.h>

#include "open_spiel/examples/dune_compound_turn_stats.h"
#include "open_spiel/examples/dune_endgame_subgame_resolver.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_ftt_search_evaluator.h"
#include "open_spiel/examples/dune_network.h"
#include "open_spiel/examples/dune_search_session.h"
#include "open_spiel/examples/dune_search_session_internal.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

void CheckSameResult(const CompoundSearchDecisionResult& lhs,
                     const CompoundSearchDecisionResult& rhs) {
  SPIEL_CHECK_EQ(lhs.action, rhs.action);
  SPIEL_CHECK_EQ(lhs.overridden, rhs.overridden);
  SPIEL_CHECK_EQ(lhs.raw_mean_utility, rhs.raw_mean_utility);
  SPIEL_CHECK_EQ(lhs.chosen_mean_utility, rhs.chosen_mean_utility);
  SPIEL_CHECK_EQ(lhs.prior_rollouts_reused, rhs.prior_rollouts_reused);
  SPIEL_CHECK_EQ(lhs.new_rollouts_executed, rhs.new_rollouts_executed);
  SPIEL_CHECK_TRUE(lhs.candidate_utilities == rhs.candidate_utilities);
  SPIEL_CHECK_TRUE(lhs.candidate_rollout_utilities ==
                   rhs.candidate_rollout_utilities);
}

void CheckSameTree(const TurnSearchNode& lhs, const TurnSearchNode& rhs) {
  SPIEL_CHECK_EQ(lhs.visits, rhs.visits);
  SPIEL_CHECK_EQ(lhs.utility_sum, rhs.utility_sum);
  SPIEL_CHECK_EQ(lhs.children.size(), rhs.children.size());
  for (const auto& [action, child] : lhs.children) {
    auto it = rhs.children.find(action);
    SPIEL_CHECK_TRUE(it != rhs.children.end());
    CheckSameTree(*child, *it->second);
  }
}

std::vector<Action> Actions(int count) {
  std::vector<Action> actions;
  for (int i = 0; i < count; ++i) actions.push_back(10 + i);
  return actions;
}

class PayoffState : public State {
 public:
  PayoffState(std::shared_ptr<const Game> game, std::vector<Action> actions,
              Action boosted_action = kInvalidAction, double advantage = 1.0,
              double noise_size = 10.0)
      : State(game), actions_(std::move(actions)),
        boosted_action_(boosted_action), advantage_(advantage),
        noise_size_(noise_size) {}

  Player CurrentPlayer() const override {
    return phase_ == 3 ? kTerminalPlayerId : (phase_ == 1 ? kChancePlayerId : 0);
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return actions_;
    if (phase_ == 1) return {0, 1};
    if (phase_ == 2) return {99};
    return {};
  }
  ActionsAndProbs ChanceOutcomes() const override { return {{0, 0.5}, {1, 0.5}}; }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "WidePayoffState"; }
  bool IsTerminal() const override { return phase_ == 3; }
  std::vector<double> Returns() const override {
    const double value = noise_ + (selected_ == boosted_action_ ? advantage_ : 0.0);
    return {value, -value, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<PayoffState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    if (phase_ == 0) selected_ = action;
    if (phase_ == 1) noise_ = action == 0 ? -noise_size_ : noise_size_;
    ++phase_;
  }

 private:
  std::vector<Action> actions_;
  Action boosted_action_;
  double advantage_;
  double noise_size_;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
  double noise_ = 0.0;
};

class FixedPriorEvaluator : public BatchedNNEvaluator {
 public:
  explicit FixedPriorEvaluator(bool tied = false)
      : BatchedNNEvaluator(nullptr, 10.0f), tied_(tied) {}
  ActionsAndProbs Prior(const State& state) override {
    ActionsAndProbs prior{{999, 1.0}};
    for (Action action : state.LegalActions()) {
      prior.emplace_back(action, tied_ ? 0.1 : 1.0 / action);
    }
    return prior;
  }

 private:
  bool tied_;
};

void SeedTree(TurnSearchTree* tree, const std::vector<Action>& actions) {
  if (!actions.empty()) tree->RecordRollout(actions[0], {99}, 10000.0);
  if (actions.size() > 1) tree->RecordRollout(actions[1], {99}, -1000.0);
}

void NativeLegacyDelegationTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  for (int count : {0, 1, 2, 3}) {
    const auto actions = Actions(count);
    PayoffState state(game, actions);
    for (int rollouts : {1, 7}) {
      TurnSearchTree reference_tree;
      TurnSearchTree wide_tree;
      SeedTree(&reference_tree, actions);
      SeedTree(&wide_tree, actions);
      const auto expected = CompoundRolloutSearchDecision(
          state, 0, &reference_tree, evaluators, 3, rollouts, 0.15,
          TreeReuseMode::kAdditive, 314, SearchPairingMode::kUnpaired,
          SearchTruncationMode::kTerminal);
      const auto actual = WideRolloutSearchDecision(
          state, 0, &wide_tree, evaluators, rollouts, 0.15, 314);
      CheckSameResult(expected, actual);
      CheckSameTree(*reference_tree.current_node(), *wide_tree.current_node());
    }
  }
}

void NativeWideBudgetAndPairingTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  for (int count : {4, 5, 6, 9}) {
    const auto actions = Actions(count);
    const int candidate_count = std::min(count, 6);
    const int expected_per_action = count == 4 ? 48 : count == 5 ? 38 : 32;
    const Action winner = actions[candidate_count - 1];
    PayoffState state(game, actions, winner);
    TurnSearchTree tree;
    const auto result = WideRolloutSearchDecision(
        state, 0, &tree, evaluators, 64, 0.15, 27);
    SPIEL_CHECK_EQ(result.action, winner);
    SPIEL_CHECK_TRUE(result.overridden);
    SPIEL_CHECK_EQ(result.new_rollouts_executed,
                   candidate_count * expected_per_action);
    SPIEL_CHECK_EQ(result.prior_rollouts_reused, 0);
    SPIEL_CHECK_EQ(result.candidate_utilities.size(), candidate_count);
    SPIEL_CHECK_FLOAT_EQ(result.chosen_mean_utility - result.raw_mean_utility, 1.0);
    const auto& raw_rollouts = result.candidate_rollout_utilities[0].second;
    int visits = 0;
    for (int i = 0; i < count; ++i) {
      const int expected_visits = i < candidate_count ? expected_per_action : 0;
      SPIEL_CHECK_EQ(tree.GetVisits(actions[i]), expected_visits);
      visits += tree.GetVisits(actions[i]);
      if (i >= candidate_count) continue;
      const auto& [action, rollouts] = result.candidate_rollout_utilities[i];
      SPIEL_CHECK_EQ(action, actions[i]);
      SPIEL_CHECK_EQ(rollouts.size(), expected_per_action);
      for (int r = 0; r < expected_per_action; ++r) {
        SPIEL_CHECK_EQ(rollouts[r] - raw_rollouts[r], action == winner ? 1.0 : 0.0);
      }
    }
    SPIEL_CHECK_EQ(visits, result.new_rollouts_executed);
    tree.Advance(result.action);
    SPIEL_CHECK_EQ(tree.GetVisits(99), expected_per_action);
  }
}

void NativeWideCompoundParityTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  for (int count : {4, 5, 6, 9}) {
    const auto actions = Actions(count);
    PayoffState state(game, actions, actions[std::min(count, 6) - 1]);
    for (int reference_rollouts : {2, 7, 64}) {
      const int top_k = std::min(count, 6);
      const int per_action = 3 * reference_rollouts / top_k;
      TurnSearchTree reference_tree;
      TurnSearchTree wide_tree;
      SeedTree(&reference_tree, actions);
      SeedTree(&wide_tree, actions);
      const auto expected = CompoundRolloutSearchDecision(
          state, 0, &reference_tree, evaluators, top_k, per_action, 0.15,
          TreeReuseMode::kAdditive, 27, SearchPairingMode::kPaired,
          SearchTruncationMode::kTerminal);
      const auto actual = WideRolloutSearchDecision(
          state, 0, &wide_tree, evaluators, reference_rollouts, 0.15, 27);
      CheckSameResult(expected, actual);
      CheckSameTree(*reference_tree.current_node(), *wide_tree.current_node());
      SPIEL_CHECK_EQ(actual.prior_rollouts_reused, 2);
      SPIEL_CHECK_EQ(actual.new_rollouts_executed, top_k * per_action);
      SPIEL_CHECK_EQ(actual.action, actions.front());
    }
  }
}

void RawRetentionAndMarginTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>(true)};
  const auto actions = Actions(9);
  PayoffState winner_state(game, actions, 18);
  const auto winner = WideRolloutSearchDecision(
      winner_state, 0, nullptr, evaluators, 64, 0.15, 17);
  SPIEL_CHECK_EQ(winner.action, 18);
  SPIEL_CHECK_TRUE(winner.overridden);
  const std::vector<Action> expected_candidates{10, 18, 17, 16, 15, 14};
  SPIEL_CHECK_EQ(winner.candidate_utilities.size(), expected_candidates.size());
  for (size_t i = 0; i < expected_candidates.size(); ++i) {
    SPIEL_CHECK_EQ(winner.candidate_utilities[i].first, expected_candidates[i]);
  }
  PayoffState tied_state(game, actions);
  const auto tied = WideRolloutSearchDecision(
      tied_state, 0, nullptr, evaluators, 64, 0.15, 17);
  SPIEL_CHECK_EQ(tied.action, 10);
  SPIEL_CHECK_FALSE(tied.overridden);
  PayoffState margin_state(game, actions, 18, 0.25, 0.0);
  const auto at_margin = WideRolloutSearchDecision(
      margin_state, 0, nullptr, evaluators, 64, 0.25, 17);
  SPIEL_CHECK_EQ(at_margin.action, 10);
  SPIEL_CHECK_FALSE(at_margin.overridden);

  const std::vector<std::shared_ptr<BatchedNNEvaluator>> ranked_evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  const auto excluded = WideRolloutSearchDecision(
      winner_state, 0, nullptr, ranked_evaluators, 64, 0.15, 17);
  SPIEL_CHECK_EQ(excluded.action, 10);
  SPIEL_CHECK_FALSE(excluded.overridden);
  for (const auto& [action, utility] : excluded.candidate_utilities) {
    SPIEL_CHECK_NE(action, 18);
  }
}

void NativeSuccessiveHalvingTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  const auto actions = Actions(6);

  // Case 1: Raw action is already best -> Early stop after Stage 1.
  {
    PayoffState raw_best_state(game, actions, actions[0], /*advantage=*/1.0, /*noise_size=*/0.0);
    TurnSearchTree tree;
    const auto result = SuccessiveHalvingRolloutSearchDecision(
        raw_best_state, 0, &tree, evaluators, 64, 0.15, 42);
    SPIEL_CHECK_EQ(result.action, actions[0]);
    SPIEL_CHECK_FALSE(result.overridden);
    // K=6, total_budget=192, stage1_budget=96, r_stage1=16 -> 96 rollouts executed
    SPIEL_CHECK_EQ(result.new_rollouts_executed, 96);
  }

  // Case 2: Challenger is best and beats margin -> Two-stage confirmation.
  {
    const Action winner = actions[2];
    PayoffState winner_state(game, actions, winner, /*advantage=*/1.0, /*noise_size=*/0.0);
    TurnSearchTree tree;
    const auto result = SuccessiveHalvingRolloutSearchDecision(
        winner_state, 0, &tree, evaluators, 64, 0.15, 42);
    SPIEL_CHECK_EQ(result.action, winner);
    SPIEL_CHECK_TRUE(result.overridden);
    // Stage 1: 96 rollouts. Stage 2: finalists={0, 2}, stage2_budget=96, r_stage2=48. 2*48=96.
    // Total = 96 + 96 = 192 rollouts executed.
    SPIEL_CHECK_EQ(result.new_rollouts_executed, 192);
  }

  // Case 3: Challenger is best, unbiased_stage2_gate = true confirms override.
  {
    const Action winner = actions[2];
    PayoffState winner_state(game, actions, winner, /*advantage=*/1.0, /*noise_size=*/0.0);
    TurnSearchTree tree;
    const auto result = SuccessiveHalvingRolloutSearchDecision(
        winner_state, 0, &tree, evaluators, 64, 0.15, 42,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true);
    SPIEL_CHECK_EQ(result.action, winner);
    SPIEL_CHECK_TRUE(result.overridden);
    SPIEL_CHECK_EQ(result.new_rollouts_executed, 192);
  }

  // Case 4: K = 2 candidate confirmation with unbiased_stage2_gate = true.
  {
    const auto actions2 = Actions(2);
    const Action winner2 = actions2[1];
    PayoffState winner2_state(game, actions2, winner2, /*advantage=*/1.0, /*noise_size=*/0.0);
    TurnSearchTree tree2;
    const auto result2 = SuccessiveHalvingRolloutSearchDecision(
        winner2_state, 0, &tree2, evaluators, 64, 0.15, 42,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true);
    SPIEL_CHECK_EQ(result2.action, winner2);
    SPIEL_CHECK_TRUE(result2.overridden);
    SPIEL_CHECK_EQ(result2.new_rollouts_executed, 192);
  }
}

void ComputeMeanPairedCorrelationTest() {
  // Test 1: Empty or single-candidate returns default
  {
    const auto stats0 = ComputeMeanPairedCorrelation(std::vector<std::vector<double>>{});
    SPIEL_CHECK_EQ(stats0.pair_count, 0);
    SPIEL_CHECK_FLOAT_EQ(stats0.sum_corr, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats0.mean_paired_corr, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats0.sum_diff_var, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats0.mean_paired_diff_var, 0.0);

    const auto stats1 = ComputeMeanPairedCorrelation(std::vector<std::vector<double>>{{1.0, 2.0}});
    SPIEL_CHECK_EQ(stats1.pair_count, 0);
  }

  // Test 2: Perfect positive correlation (r = 1.0, diff_var = 0.0)
  {
    const std::vector<double> c0 = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> c1 = {11.0, 12.0, 13.0, 14.0};
    const auto stats = ComputeMeanPairedCorrelation(std::vector<std::vector<double>>{c0, c1});
    SPIEL_CHECK_EQ(stats.pair_count, 1);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_corr, 1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_corr, 1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_diff_var, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_diff_var, 0.0);
  }

  // Test 3: Anti-correlation (r = -1.0)
  {
    const std::vector<double> c0 = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> c1 = {4.0, 3.0, 2.0, 1.0};
    const auto stats = ComputeMeanPairedCorrelation(std::vector<std::vector<double>>{c0, c1});
    SPIEL_CHECK_EQ(stats.pair_count, 1);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_corr, -1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_corr, -1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_diff_var, 20.0 / 3.0);
  }

  // Test 4: Multi-candidate pairing and overload with vector<pair<Action, vector<double>>>
  {
    const std::vector<double> c0 = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> c1 = {11.0, 12.0, 13.0, 14.0};
    const std::vector<double> c2 = {4.0, 3.0, 2.0, 1.0};
    const std::vector<std::pair<Action, std::vector<double>>> candidate_rollouts = {
        {10, c0}, {20, c1}, {30, c2}};
    const auto stats = ComputeMeanPairedCorrelation(candidate_rollouts);
    SPIEL_CHECK_EQ(stats.pair_count, 2);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_corr, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_corr, 0.0);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_diff_var, 20.0 / 3.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_diff_var, 10.0 / 3.0);
  }

  // Test 5: Zero-variance candidate excluded from corr_pair_count and mean_paired_corr,
  // but included in diff_var_pair_count and mean_paired_diff_var.
  {
    const std::vector<double> c0 = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> c1 = {11.0, 12.0, 13.0, 14.0};
    const std::vector<double> c2 = {5.0, 5.0, 5.0, 5.0};
    const std::vector<std::vector<double>> candidate_rollouts = {c0, c1, c2};
    const auto stats = ComputeMeanPairedCorrelation(candidate_rollouts);
    SPIEL_CHECK_EQ(stats.pair_count, 1);
    SPIEL_CHECK_EQ(stats.corr_pair_count, 1);
    SPIEL_CHECK_EQ(stats.diff_var_pair_count, 2);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_corr, 1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_corr, 1.0);
    SPIEL_CHECK_FLOAT_EQ(stats.sum_diff_var, 5.0 / 3.0);
    SPIEL_CHECK_FLOAT_EQ(stats.mean_paired_diff_var, (5.0 / 3.0) / 2.0);
  }
}

void CurrentChanceStreamIdTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune_state = dynamic_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune_state != nullptr);

  // 1. Initial setup refills: 5 Imperium row slots (stream 1)
  for (int slot = 0; slot < 5; ++slot) {
    SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 1);
    SPIEL_CHECK_GT(dune_state->CurrentChanceDeckRemainingSize(), 0);
    const auto outcomes = dune_state->ChanceOutcomes();
    SPIEL_CHECK_FALSE(outcomes.empty());
    dune_state->ApplyAction(outcomes.front().first);
  }

  // 2. Initial setup refills: 2 Tleilaxu row slots (stream 2)
  for (int slot = 0; slot < 2; ++slot) {
    SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 2);
    SPIEL_CHECK_GT(dune_state->CurrentChanceDeckRemainingSize(), 0);
    const auto outcomes = dune_state->ChanceOutcomes();
    SPIEL_CHECK_FALSE(outcomes.empty());
    dune_state->ApplyAction(outcomes.front().first);
  }

  // 3. Initial setup refills: 3 Tech stack slots (streams 3, 4, 5)
  for (int stack = 0; stack < 3; ++stack) {
    SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 3 + stack);
    SPIEL_CHECK_GT(dune_state->CurrentChanceDeckRemainingSize(), 0);
    const auto outcomes = dune_state->ChanceOutcomes();
    SPIEL_CHECK_FALSE(outcomes.empty());
    dune_state->ApplyAction(outcomes.front().first);
  }

  // 4. Now initial setup is complete, phase is kLeaderOfferChance -> stream 6
  SPIEL_CHECK_TRUE(dune_state->phase() == GamePhase::kLeaderOfferChance);
  SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 6);

  // 5. In kRoundStart, if conflict not yet revealed -> stream 0
  dune_state->SetPhaseForTesting(GamePhase::kRoundStart);
  dune_state->SetRoundStartConflictDoneForTesting(false);
  SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 0);
  SPIEL_CHECK_GT(dune_state->CurrentChanceDeckRemainingSize(), 0);

  // 6. If conflict is revealed and imperium slot refill is pending -> stream 1
  dune_state->SetRoundStartConflictDoneForTesting(true);
  dune_state->SetPendingImperiumSlotForTesting(1);
  SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 1);
  SPIEL_CHECK_GT(dune_state->CurrentChanceDeckRemainingSize(), 0);

  // 7. Clear imperium slot, set pending player draw player for seats 0..3 -> streams 10..13
  dune_state->SetPendingImperiumSlotForTesting(kInvalidCard);
  for (int p = 0; p < kNumPlayers; ++p) {
    dune_state->SetPendingPlayerDrawPlayerForTesting(p);
    SPIEL_CHECK_EQ(dune_state->CurrentChanceStreamId(), 10 + p);
  }
}

class CrnTestDuneState : public DuneImperiumState {
 public:
  explicit CrnTestDuneState(const std::shared_ptr<const Game>& game)
      : DuneImperiumState(game) {
    SetPendingImperiumSlotForTesting(kInvalidCard);
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<CrnTestDuneState>(*this);
  }

  void SetBranchB(bool is_branch_b) {
    is_branch_b_ = is_branch_b;
  }

  bool IsTerminal() const override {
    return done_ || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (done_) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  ActionsAndProbs ChanceOutcomes() const override {
    const int stream = CurrentChanceStreamId();
    if (stream == 0) {
      return {{1, 0.5}, {2, 0.5}};
    }
    if (stream >= 10 && stream <= 13) {
      return {{10, 0.25}, {11, 0.25}, {12, 0.25}, {13, 0.25}};
    }
    return DuneImperiumState::ChanceOutcomes();
  }

 protected:
  void DoApplyAction(Action action) override {
    history_actions_.push_back(action);
    step_++;
    if (!is_branch_b_) {
      if (step_ == 1) {
        SetRoundStartConflictDoneForTesting(true);
        SetPendingPlayerDrawPlayerForTesting(1);
      } else if (step_ >= 2) {
        done_ = true;
      }
    } else {
      if (step_ == 1) {
        SetRoundStartConflictDoneForTesting(false);
        SetPendingPlayerDrawPlayerForTesting(-1);
      } else if (step_ == 2) {
        SetRoundStartConflictDoneForTesting(true);
        SetPendingPlayerDrawPlayerForTesting(1);
      } else if (step_ >= 3) {
        done_ = true;
      }
    }
  }

 public:
  const std::vector<Action>& history_actions() const { return history_actions_; }

 private:
  bool is_branch_b_ = false;
  int step_ = 0;
  bool done_ = false;
  std::vector<Action> history_actions_;
};

void DeckOrderCrnAlignmentAndParityTest(const std::shared_ptr<const Game>& game) {
  int crn_matches = 0;
  int seq_mismatches = 0;
  const int num_seeds = 50;

  for (uint64_t seed = 1; seed <= num_seeds; ++seed) {
    // 1. Test kDeckOrderCrn:
    CrnTestDuneState state_a_crn(game);
    state_a_crn.SetPhaseForTesting(GamePhase::kRoundStart);
    state_a_crn.SetRoundStartConflictDoneForTesting(false);
    state_a_crn.SetPendingPlayerDrawPlayerForTesting(-1);
    state_a_crn.SetRoundNumberForTesting(1);
    state_a_crn.SetBranchB(false);

    CrnTestDuneState state_b_crn(game);
    state_b_crn.SetPhaseForTesting(GamePhase::kRoundStart);
    state_b_crn.SetRoundStartConflictDoneForTesting(true);
    state_b_crn.SetPendingPlayerDrawPlayerForTesting(0);
    state_b_crn.SetRoundNumberForTesting(1);
    state_b_crn.SetBranchB(true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_crn, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_crn, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);

    SPIEL_CHECK_EQ(state_a_crn.history_actions().size(), 2);
    SPIEL_CHECK_EQ(state_b_crn.history_actions().size(), 3);
    SPIEL_CHECK_EQ(state_a_crn.history_actions()[0], state_b_crn.history_actions()[1]);
    SPIEL_CHECK_EQ(state_a_crn.history_actions()[1], state_b_crn.history_actions()[2]);
    crn_matches++;

    // 2. Test kSequential:
    CrnTestDuneState state_a_seq(game);
    state_a_seq.SetPhaseForTesting(GamePhase::kRoundStart);
    state_a_seq.SetRoundStartConflictDoneForTesting(false);
    state_a_seq.SetPendingPlayerDrawPlayerForTesting(-1);
    state_a_seq.SetRoundNumberForTesting(1);
    state_a_seq.SetBranchB(false);

    CrnTestDuneState state_b_seq(game);
    state_b_seq.SetPhaseForTesting(GamePhase::kRoundStart);
    state_b_seq.SetRoundStartConflictDoneForTesting(true);
    state_b_seq.SetPendingPlayerDrawPlayerForTesting(0);
    state_b_seq.SetRoundNumberForTesting(1);
    state_b_seq.SetBranchB(true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_seq, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential);
    SimulateRolloutWithTurnTrajectory(
        &state_b_seq, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential);

    if (state_a_seq.history_actions()[0] != state_b_seq.history_actions()[1] ||
        state_a_seq.history_actions()[1] != state_b_seq.history_actions()[2]) {
      seq_mismatches++;
    }
  }

  SPIEL_CHECK_EQ(crn_matches, num_seeds);
  SPIEL_CHECK_GT(seq_mismatches, 0);
}

class NativeReshuffleCrnTestState : public DuneImperiumState {
 public:
  NativeReshuffleCrnTestState(const std::shared_ptr<const Game>& game, bool is_branch_b)
      : DuneImperiumState(game), is_branch_b_(is_branch_b) {
    SetPhaseForTesting(GamePhase::kRoundStart);
    SetRoundStartConflictDoneForTesting(true);
    SetPendingImperiumSlotForTesting(kInvalidCard);
    SetPendingPlayerDrawPlayerForTesting(0);
    // Real native discard pile with distinct cards for player 0:
    SetPlayerDiscardForTesting(0, {10, 11, 12, 13});
    if (!is_branch_b_) {
      // Branch A: 1 card in draw deck, hand size 2
      SetPlayerDrawDeckForTesting(0, {9});
      SetPlayerHandForTesting(0, {1, 2});
    } else {
      // Branch B: 0 cards in draw deck (already drew card 9), hand size 3
      SetPlayerDrawDeckForTesting(0, {});
      SetPlayerHandForTesting(0, {1, 2, 9});
    }
    initial_history_size_ = History().size();
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<NativeReshuffleCrnTestState>(*this);
  }

  bool is_done() const {
    return static_cast<int>(History().size() - initial_history_size_) >=
           (is_branch_b_ ? 2 : 3);
  }

  bool IsTerminal() const override {
    return is_done() || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (is_done()) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  std::vector<Action> history_actions() const {
    const std::vector<Action> hist = History();
    return std::vector<Action>(hist.begin() + initial_history_size_, hist.end());
  }

 private:
  bool is_branch_b_ = false;
  size_t initial_history_size_ = 0;
};

void ReshuffleEpochCrnTest(const std::shared_ptr<const Game>& game) {
  int crn_matches = 0;
  int seq_mismatches = 0;
  const int num_seeds = 50;

  for (uint64_t seed = 1; seed <= num_seeds; ++seed) {
    // 1. Test kDeckOrderCrn:
    NativeReshuffleCrnTestState state_a_crn(game, /*is_branch_b=*/false);
    NativeReshuffleCrnTestState state_b_crn(game, /*is_branch_b=*/true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_crn, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_crn, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);

    SPIEL_CHECK_EQ(state_a_crn.history_actions().size(), 3);
    SPIEL_CHECK_EQ(state_b_crn.history_actions().size(), 2);
    // Draw 0 in Branch A was card 9 from draw deck before reshuffle:
    SPIEL_CHECK_EQ(state_a_crn.history_actions()[0], 9);
    // Under CRN, draw 1 of Branch A (first reshuffled card) must match draw 0 of Branch B!
    SPIEL_CHECK_EQ(state_a_crn.history_actions()[1], state_b_crn.history_actions()[0]);
    // Draw 2 of Branch A (second reshuffled card) must match draw 1 of Branch B!
    SPIEL_CHECK_EQ(state_a_crn.history_actions()[2], state_b_crn.history_actions()[1]);
    crn_matches++;

    // 2. Test kSequential:
    NativeReshuffleCrnTestState state_a_seq(game, /*is_branch_b=*/false);
    NativeReshuffleCrnTestState state_b_seq(game, /*is_branch_b=*/true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_seq, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential);
    SimulateRolloutWithTurnTrajectory(
        &state_b_seq, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential);

    if (state_a_seq.history_actions()[1] != state_b_seq.history_actions()[0] ||
        state_a_seq.history_actions()[2] != state_b_seq.history_actions()[1]) {
      seq_mismatches++;
    }
  }

  SPIEL_CHECK_EQ(crn_matches, num_seeds);
  SPIEL_CHECK_GT(seq_mismatches, 0);
}

class InsertedCardEventKeyedCrnTestState : public DuneImperiumState {
 public:
  InsertedCardEventKeyedCrnTestState(const std::shared_ptr<const Game>& game,
                                     bool is_branch_a)
      : DuneImperiumState(game), is_branch_a_(is_branch_a) {
    SetPhaseForTesting(GamePhase::kRoundStart);
    SetRoundStartConflictDoneForTesting(true);
    SetPendingImperiumSlotForTesting(kInvalidCard);
    SetPendingPlayerDrawPlayerForTesting(0);
    SetPlayerDrawDeckForTesting(0, {});
    if (is_branch_a_) {
      // Branch A: extra card 45 inserted into discard pile
      SetPlayerDiscardForTesting(0, {10, 11, 12, 13, 45});
      SetPlayerHandForTesting(0, {});  // draws 5 cards (target hand size 5)
    } else {
      // Branch B: 4 cards in discard pile
      SetPlayerDiscardForTesting(0, {10, 11, 12, 13});
      SetPlayerHandForTesting(0, {1});  // draws 4 cards (target hand size 5)
    }
    initial_history_size_ = History().size();
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<InsertedCardEventKeyedCrnTestState>(*this);
  }

  bool is_done() const {
    return static_cast<int>(History().size() - initial_history_size_) >=
           (is_branch_a_ ? 5 : 4);
  }

  bool IsTerminal() const override {
    return is_done() || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (is_done()) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  std::vector<Action> history_actions() const {
    const std::vector<Action> hist = History();
    return std::vector<Action>(hist.begin() + initial_history_size_, hist.end());
  }

 private:
  bool is_branch_a_ = true;
  size_t initial_history_size_ = 0;
};

class MidRoundReshuffleCrnTestState : public DuneImperiumState {
 public:
  MidRoundReshuffleCrnTestState(const std::shared_ptr<const Game>& game,
                                bool is_branch_b)
      : DuneImperiumState(game), is_branch_b_(is_branch_b) {
    SetPendingImperiumSlotForTesting(kInvalidCard);
    SetPlayerDiscardForTesting(0, {10, 11, 12, 13});
    SetPlayerDrawDeckForTesting(0, {});
    SetPlayerHandForTesting(0, {1, 2, 3});

    if (!is_branch_b_) {
      // Branch A: triggers mid-round reshuffle via DrawPlayerCards before rollout starts
      SetPhaseForTesting(GamePhase::kAgentTurns);
      DrawPlayerCardsForTesting(0, 2);
      SPIEL_CHECK_EQ(deck_reshuffle_count(0), 1);
    } else {
      // Branch B: reshuffles at kRoundStart during rollout
      SetPhaseForTesting(GamePhase::kRoundStart);
      SetRoundStartConflictDoneForTesting(true);
      SetPendingPlayerDrawPlayerForTesting(0);
      SPIEL_CHECK_EQ(deck_reshuffle_count(0), 0);
    }
    initial_history_size_ = History().size();
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<MidRoundReshuffleCrnTestState>(*this);
  }

  bool is_done() const {
    return static_cast<int>(History().size() - initial_history_size_) >= 2;
  }

  bool IsTerminal() const override {
    return is_done() || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (is_done()) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  std::vector<Action> history_actions() const {
    const std::vector<Action> hist = History();
    return std::vector<Action>(hist.begin() + initial_history_size_, hist.end());
  }

 private:
  bool is_branch_b_ = false;
  size_t initial_history_size_ = 0;
};

void EventKeyedCrnExtraDrawAndInsertedCardTest(
    const std::shared_ptr<const Game>& game) {
  const int num_seeds = 50;

  // 1. Inserted card test:
  // Branch A has card 45 inserted into discard {10, 11, 12, 13, 45}.
  // Branch B has discard {10, 11, 12, 13}.
  // Relative order of the 4 shared cards {10, 11, 12, 13} must be 100% identical under kEventKeyedCrn.
  int event_keyed_matches_part1 = 0;
  int deck_order_mismatches_part1 = 0;
  for (uint64_t seed = 1; seed <= num_seeds; ++seed) {
    InsertedCardEventKeyedCrnTestState state_a_evk(game, /*is_branch_a=*/true);
    InsertedCardEventKeyedCrnTestState state_b_evk(game, /*is_branch_a=*/false);

    SimulateRolloutWithTurnTrajectory(
        &state_a_evk, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_evk, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);

    SPIEL_CHECK_EQ(state_a_evk.history_actions().size(), 5);
    SPIEL_CHECK_EQ(state_b_evk.history_actions().size(), 4);

    std::vector<Action> shared_a_evk;
    for (Action a : state_a_evk.history_actions()) {
      if (a != 45) shared_a_evk.push_back(a);
    }
    SPIEL_CHECK_EQ(shared_a_evk.size(), 4);
    if (shared_a_evk == state_b_evk.history_actions()) {
      event_keyed_matches_part1++;
    }

    // Compare against kDeckOrderCrn (which suffers desync from the extra card draw)
    InsertedCardEventKeyedCrnTestState state_a_doc(game, /*is_branch_a=*/true);
    InsertedCardEventKeyedCrnTestState state_b_doc(game, /*is_branch_a=*/false);

    SimulateRolloutWithTurnTrajectory(
        &state_a_doc, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_doc, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);

    std::vector<Action> shared_a_doc;
    for (Action a : state_a_doc.history_actions()) {
      if (a != 45) shared_a_doc.push_back(a);
    }
    if (shared_a_doc != state_b_doc.history_actions()) {
      deck_order_mismatches_part1++;
    }
  }
  SPIEL_CHECK_EQ(event_keyed_matches_part1, num_seeds);
  SPIEL_CHECK_GT(deck_order_mismatches_part1, 0);

  // 2. Mid-round reshuffle synchronization test:
  // Branch A reshuffles mid-round via DrawPlayerCards before rollout starts (deck_reshuffle_count(0) == 1).
  // Branch B reshuffles at kRoundStart during rollout.
  // Both synchronize to effective_epoch == 1 and draw the exact same sequence of cards.
  int event_keyed_matches_part2 = 0;
  int deck_order_mismatches_part2 = 0;
  for (uint64_t seed = 1; seed <= num_seeds; ++seed) {
    MidRoundReshuffleCrnTestState state_a_evk(game, /*is_branch_b=*/false);
    MidRoundReshuffleCrnTestState state_b_evk(game, /*is_branch_b=*/true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_evk, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_evk, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);

    SPIEL_CHECK_EQ(state_a_evk.history_actions().size(), 2);
    SPIEL_CHECK_EQ(state_b_evk.history_actions().size(), 2);
    if (state_a_evk.history_actions() == state_b_evk.history_actions()) {
      event_keyed_matches_part2++;
    }

    // Compare against kDeckOrderCrn (which desynchronizes because Branch A's reshuffle occurred before rollout)
    MidRoundReshuffleCrnTestState state_a_doc(game, /*is_branch_b=*/false);
    MidRoundReshuffleCrnTestState state_b_doc(game, /*is_branch_b=*/true);

    SimulateRolloutWithTurnTrajectory(
        &state_a_doc, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);
    SimulateRolloutWithTurnTrajectory(
        &state_b_doc, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kDeckOrderCrn);

    if (state_a_doc.history_actions() != state_b_doc.history_actions()) {
      deck_order_mismatches_part2++;
    }
  }
  SPIEL_CHECK_EQ(event_keyed_matches_part2, num_seeds);
  SPIEL_CHECK_GT(deck_order_mismatches_part2, 0);
}

class PaulPeekCrnTestState : public DuneImperiumState {
 public:
  PaulPeekCrnTestState(const std::shared_ptr<const Game>& game)
      : DuneImperiumState(game) {
    SetPendingImperiumSlotForTesting(kInvalidCard);
    SetPlayerDiscardForTesting(0, {});
    SetPlayerDrawDeckForTesting(0, {10, 11});
    SetPlayerHandForTesting(0, {});
    SetPhaseForTesting(GamePhase::kAgentTurns);
    SetPendingPaulPeekPlayerForTesting(0);
    initial_history_size_ = History().size();
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<PaulPeekCrnTestState>(*this);
  }

  void ApplyAction(Action action) override {
    DuneImperiumState::ApplyAction(action);
    if (!peek_processed_) {
      peek_processed_ = true;
      // After Paul peeks at the top card, player 0 draws 2 cards:
      // card 1 is drawn deterministically from player_deck_top_cards_[0] (the peeked card),
      // card 2 is drawn from player_draw_decks_[0] via chance node on stream 10.
      DrawPlayerCardsForTesting(0, 2);
    }
  }

  bool is_done() const {
    return static_cast<int>(History().size() - initial_history_size_) >= 2;
  }

  bool IsTerminal() const override {
    return is_done() || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (is_done()) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  std::vector<Action> history_actions() const {
    const std::vector<Action> hist = History();
    return std::vector<Action>(hist.begin() + initial_history_size_, hist.end());
  }

 private:
  bool peek_processed_ = false;
  size_t initial_history_size_ = 0;
};

class PaulPeekCrnDuplicateCardTestState : public DuneImperiumState {
 public:
  PaulPeekCrnDuplicateCardTestState(const std::shared_ptr<const Game>& game)
      : DuneImperiumState(game) {
    SetPendingImperiumSlotForTesting(kInvalidCard);
    SetPlayerDiscardForTesting(0, {});
    SetPlayerDrawDeckForTesting(0, {0, 0, 2});
    SetPlayerHandForTesting(0, {});
    SetPhaseForTesting(GamePhase::kAgentTurns);
    SetPendingPaulPeekPlayerForTesting(0);
    initial_history_size_ = History().size();
  }

  std::unique_ptr<State> Clone() const override {
    return std::make_unique<PaulPeekCrnDuplicateCardTestState>(*this);
  }

  void ApplyAction(Action action) override {
    DuneImperiumState::ApplyAction(action);
    if (!peek_processed_) {
      peek_processed_ = true;
      DrawPlayerCardsForTesting(0, 2);
    }
  }

  bool is_done() const {
    return static_cast<int>(History().size() - initial_history_size_) >= 2;
  }

  bool IsTerminal() const override {
    return is_done() || DuneImperiumState::IsTerminal();
  }

  Player CurrentPlayer() const override {
    if (is_done()) return kTerminalPlayerId;
    return DuneImperiumState::CurrentPlayer();
  }

  std::vector<Action> history_actions() const {
    const std::vector<Action> hist = History();
    return std::vector<Action>(hist.begin() + initial_history_size_, hist.end());
  }

 private:
  bool peek_processed_ = false;
  size_t initial_history_size_ = 0;
};

void PaulPeekCrnCardSamplingTest(const std::shared_ptr<const Game>& game) {
  // Part 1: Distinct cards {10, 11} over 50 seeds
  const int num_seeds = 50;
  for (uint64_t seed = 1; seed <= num_seeds; ++seed) {
    PaulPeekCrnTestState state(game);
    SimulateRolloutWithTurnTrajectory(
        &state, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);

    const auto hist = state.history_actions();
    SPIEL_CHECK_EQ(hist.size(), 2);
    // Action 0 was Paul peek chance node: chose card 10 or 11
    SPIEL_CHECK_TRUE(hist[0] == 10 || hist[0] == 11);
    // Action 1 was the subsequent chance node draw in the same epoch: must be the other card!
    const Action expected_second = (hist[0] == 10) ? 11 : 10;
    SPIEL_CHECK_EQ(hist[1], expected_second);
    // Player hand should have both cards
    const auto hand = state.GetPlayerHandForTesting(0);
    SPIEL_CHECK_EQ(hand.size(), 2);
    SPIEL_CHECK_TRUE(std::find(hand.begin(), hand.end(), 10) != hand.end());
    SPIEL_CHECK_TRUE(std::find(hand.begin(), hand.end(), 11) != hand.end());
  }

  // Part 2: Duplicate cards {0, 0, 2} over 2,000 seeds under event-keyed CRN
  int conditional_first_is_zero = 0;
  int second_is_zero = 0;
  int second_is_two = 0;
  const int num_duplicate_seeds = 2000;
  for (uint64_t seed = 1; seed <= num_duplicate_seeds; ++seed) {
    PaulPeekCrnDuplicateCardTestState state(game);
    SimulateRolloutWithTurnTrajectory(
        &state, 0, nullptr, seed,
        SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kEventKeyedCrn);

    const auto hist = state.history_actions();
    SPIEL_CHECK_EQ(hist.size(), 2);
    if (hist[0] == 0) {
      conditional_first_is_zero++;
      if (hist[1] == 0) {
        second_is_zero++;
      } else if (hist[1] == 2) {
        second_is_two++;
      } else {
        SPIEL_CHECK_TRUE(false);
      }
    }
  }
  SPIEL_CHECK_GT(conditional_first_is_zero, 1000);
  SPIEL_CHECK_EQ(second_is_zero + second_is_two, conditional_first_is_zero);
  const double frac_zero = static_cast<double>(second_is_zero) / conditional_first_is_zero;
  std::cout << "[PaulPeekCrnCardSamplingTest] conditional_first_is_zero=" << conditional_first_is_zero
            << " second_is_zero=" << second_is_zero << " (" << frac_zero * 100.0 << "%)"
            << " second_is_two=" << second_is_two << " (" << (1.0 - frac_zero) * 100.0 << "%)\n";
  SPIEL_CHECK_GE(frac_zero, 0.45);
  SPIEL_CHECK_LE(frac_zero, 0.55);
}

void CrnDiagnostic30RootsBenchmark(const std::shared_ptr<const Game>& game) {
  std::cout << "\n=== Running 30-Root CRN Diagnostic Benchmark ===" << std::endl;
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};

  // 1. Generate 30 mid-game high-stakes root states from real games:
  std::vector<std::unique_ptr<State>> roots;
  uint64_t game_seed = 20261030ULL;
  while (roots.size() < 30) {
    auto state = game->NewInitialState();
    std::mt19937_64 rng(game_seed++);
    while (!state->IsTerminal()) {
      if (state->IsChanceNode()) {
        auto outcomes = state->ChanceOutcomes();
        double u = std::generate_canonical<double, 53>(rng);
        Action a = open_spiel::SampleAction(outcomes, u).first;
        state->ApplyAction(a);
        continue;
      }
      const auto* dune = dynamic_cast<const DuneImperiumState*>(state.get());
      if (dune && dune->GetCurrentRound() >= 3 &&
          dune->phase() == GamePhase::kAgentTurns) {
        auto legals = state->LegalActions();
        if (legals.size() >= 3) {
          roots.push_back(state->Clone());
          if (roots.size() >= 30) break;
        }
      }
      auto legals = state->LegalActions();
      if (legals.empty()) break;
      std::uniform_int_distribution<size_t> dist(0, legals.size() - 1);
      state->ApplyAction(legals[dist(rng)]);
    }
  }
  SPIEL_CHECK_EQ(roots.size(), 30);
  std::cout << "Successfully sampled " << roots.size()
            << " mid-game roots (Round >= 3, kAgentTurns, >= 3 legal actions)."
            << std::endl;

  struct ModeStats {
    std::string name;
    double mean_paired_corr = 0.0;
    double mean_paired_diff_var = 0.0;
    int pair_count = 0;
    double elapsed_ms = 0.0;
  };

  std::vector<ModeStats> results;
  const std::vector<SearchRolloutCrnMode> modes = {
      SearchRolloutCrnMode::kSequential,
      SearchRolloutCrnMode::kDeckOrderCrn,
      SearchRolloutCrnMode::kEventKeyedCrn};

  for (auto mode : modes) {
    const auto t0 = std::chrono::steady_clock::now();
    double total_sum_corr = 0.0;
    int total_corr_pairs = 0;
    double total_sum_diff_var = 0.0;
    int total_diff_var_pairs = 0;

    for (size_t r = 0; r < roots.size(); ++r) {
      const uint64_t dec_seed = 10007ULL + r * 137ULL;
      const auto legals = roots[r]->LegalActions();
      const std::vector<Action> candidates(
          legals.begin(), legals.begin() + std::min<size_t>(3, legals.size()));
      const Player seat = roots[r]->CurrentPlayer();
      const auto result = PairedPriorSortedRolloutSearchDecision(
          *roots[r], seat, /*turn_tree=*/nullptr, evaluators,
          candidates, /*rollouts_per_action=*/16,
          /*min_override_margin=*/0.15, /*min_t_stat=*/1.0, dec_seed,
          mode, /*sample_opponent_leader_draft=*/false,
          /*max_time_ms=*/-1.0, /*max_inflight_worlds=*/32,
          /*resample_from_infostate=*/false);
      const auto stats =
          ComputeMeanPairedCorrelation(result.candidate_rollout_utilities);
      total_sum_corr += stats.sum_corr;
      total_corr_pairs += stats.corr_pair_count;
      total_sum_diff_var += stats.sum_diff_var;
      total_diff_var_pairs += stats.diff_var_pair_count;
    }

    const double elapsed = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    std::string mode_str = (mode == SearchRolloutCrnMode::kSequential)
                               ? "sequential"
                               : (mode == SearchRolloutCrnMode::kDeckOrderCrn)
                                     ? "deck_order"
                                     : "event_keyed";
    const double mean_corr =
        total_corr_pairs > 0 ? (total_sum_corr / total_corr_pairs) : 0.0;
    const double mean_diff_var = total_diff_var_pairs > 0
                                     ? (total_sum_diff_var / total_diff_var_pairs)
                                     : 0.0;
    results.push_back(
        {mode_str, mean_corr, mean_diff_var, total_corr_pairs, elapsed});
  }

  std::cout << "\n--- Diagnostic Results (30 roots, 16 rollouts/candidate, K=3) ---"
            << std::endl;
  for (const auto& r : results) {
    std::cout << "Mode: " << r.name
              << " | mean_paired_corr: " << r.mean_paired_corr
              << " | mean_paired_diff_var: " << r.mean_paired_diff_var
              << " | pairs: " << r.pair_count
              << " | time: " << r.elapsed_ms << " ms" << std::endl;
  }
}


class SlowDeadlineState : public State {
 public:
  SlowDeadlineState(std::shared_ptr<const Game> game, std::vector<Action> actions)
      : State(game), actions_(std::move(actions)) {}

  Player CurrentPlayer() const override {
    return step_ >= 4 ? kTerminalPlayerId : (step_ % 2 == 1 ? kChancePlayerId : 0);
  }
  std::vector<Action> LegalActions() const override {
    if (step_ >= 4) return {};
    return actions_;
  }
  ActionsAndProbs ChanceOutcomes() const override {
    return {{0, 0.5}, {1, 0.5}};
  }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "SlowDeadlineState"; }
  bool IsTerminal() const override { return step_ >= 4; }
  std::vector<double> Returns() const override { return {1.0, -1.0, 0.0, 0.0}; }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<SlowDeadlineState>(*this);
  }

 protected:
  void DoApplyAction(Action /*action*/) override {
    ++step_;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

 private:
  std::vector<Action> actions_;
  int step_ = 0;
};

class SleepingPayoffState : public State {
 public:
  SleepingPayoffState(std::shared_ptr<const Game> game, std::vector<Action> actions,
                      Action boosted_action = kInvalidAction, double advantage = 1.0,
                      int sleep_ms_per_step = 2)
      : State(game), actions_(std::move(actions)),
        boosted_action_(boosted_action), advantage_(advantage),
        sleep_ms_(sleep_ms_per_step) {}

  Player CurrentPlayer() const override {
    return phase_ == 3 ? kTerminalPlayerId : (phase_ == 1 ? kChancePlayerId : 0);
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return actions_;
    if (phase_ == 1) return {0, 1};
    if (phase_ == 2) return {99};
    return {};
  }
  ActionsAndProbs ChanceOutcomes() const override { return {{0, 0.5}, {1, 0.5}}; }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "SleepingPayoffState"; }
  bool IsTerminal() const override { return phase_ == 3; }
  std::vector<double> Returns() const override {
    const double value = (selected_ == boosted_action_ ? advantage_ : 0.0);
    return {value, -value, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<SleepingPayoffState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    if (sleep_ms_ > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
    }
    if (phase_ == 0) selected_ = action;
    ++phase_;
  }

 private:
  std::vector<Action> actions_;
  Action boosted_action_;
  double advantage_;
  int sleep_ms_;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
};

void Stage1OverAllocationStage2ReservationTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  const auto actions = Actions(2);
  const Action raw = actions[0];
  const Action challenger = actions[1];

  SleepingPayoffState state(game, actions, challenger, /*advantage=*/1.0, /*sleep_ms_per_step=*/2);
  TurnSearchTree tree;
  const auto result = SuccessiveHalvingRolloutSearchDecision(
      state, 0, &tree, evaluators, /*reference_rollouts_per_action=*/400,
      /*min_override_margin=*/0.15, /*decision_seed=*/42,
      SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/false,
      /*max_time_ms=*/120.0);

  SPIEL_CHECK_TRUE(result.overridden);
  SPIEL_CHECK_EQ(result.action, challenger);
  SPIEL_CHECK_EQ(result.termination_reason, "override");
  SPIEL_CHECK_GE(result.stage1_kept_worlds, 2);
  SPIEL_CHECK_LT(result.stage1_kept_worlds, result.stage1_planned_worlds);
  SPIEL_CHECK_GE(result.stage2_kept_worlds, 2);
}

class PrefixState : public State {
 public:
  PrefixState(std::shared_ptr<const Game> game, std::vector<Action> actions,
              int world_id = 0)
      : State(game), actions_(std::move(actions)), world_id_(world_id) {}

  Player CurrentPlayer() const override {
    return phase_ == 3 ? kTerminalPlayerId : (phase_ == 1 ? kChancePlayerId : 0);
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return actions_;
    if (phase_ == 1) return {0, 1};
    if (phase_ == 2) return {99};
    return {};
  }
  ActionsAndProbs ChanceOutcomes() const override { return {{0, 0.5}, {1, 0.5}}; }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "PrefixState"; }
  bool IsTerminal() const override { return phase_ == 3; }
  std::vector<double> Returns() const override {
    const double val = (world_id_ >= 2) ? 9999.0 : 1.0;
    return {val, -val, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    auto copy = std::make_unique<PrefixState>(*this);
    // In PairedPriorSortedRolloutSearchDecision with 2 candidates, each world launches 2 rollouts
    copy->world_id_ = (global_clone_counter_++) / 2;
    return copy;
  }

  static void ResetCloneCounter() { global_clone_counter_ = 0; }

 protected:
  void DoApplyAction(Action action) override {
    if (world_id_ == 1 && phase_ > 0) {
      // Sleep across steps past the 40ms deadline
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    if (phase_ == 0) selected_ = action;
    ++phase_;
  }

 private:
  std::vector<Action> actions_;
  int world_id_;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
  inline static std::atomic<int> global_clone_counter_{0};
};

void ContiguousPrefixOrderingTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  const auto actions = Actions(2);

  PrefixState::ResetCloneCounter();
  PrefixState state(game, actions);
  TurnSearchTree tree;

  const auto result = PairedPriorSortedRolloutSearchDecision(
      state, 0, &tree, evaluators, actions, /*rollouts_per_action=*/8,
      /*min_override_margin=*/0.15, /*min_t_stat=*/1.0, /*decision_seed=*/42,
      SearchRolloutCrnMode::kSequential, /*sample_opponent_leader_draft=*/false,
      /*max_time_ms=*/40.0, /*max_inflight_worlds=*/32);

  SPIEL_CHECK_EQ(result.stage1_kept_worlds, 1);
  SPIEL_CHECK_EQ(result.candidate_rollout_utilities[0].second.size(), 1);
  SPIEL_CHECK_EQ(result.candidate_rollout_utilities[0].second[0], 1.0);
  SPIEL_CHECK_EQ(tree.GetVisits(actions[0]), 1);
  SPIEL_CHECK_EQ(tree.GetVisits(actions[1]), 1);
}

void DepthGuardTest() {
  const auto temp_dir = std::filesystem::temp_directory_path() / "depth_guard_test";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  open_spiel::SetErrorHandler([](const std::string& err) {
    throw std::runtime_error(err);
  });

  try {
    // 1. Deep checkpoint (13 blocks) into shallow model (12 blocks) triggers SpielFatalError
    const auto deep_pt = (temp_dir / "model_13.pt").string();
    auto deep_model = std::make_shared<SharedDunePolicyValueNetImpl>(
        /*input_dim=*/5000, /*hidden_dim=*/16, /*action_dim=*/100, /*num_blocks=*/13);
    torch::save(deep_model, deep_pt);

    auto shallow_model = std::make_shared<SharedDunePolicyValueNetImpl>(
        /*input_dim=*/5000, /*hidden_dim=*/16, /*action_dim=*/100, /*num_blocks=*/12);

    bool caught_deep = false;
    try {
      LoadModelCheckpointRobust(shallow_model, deep_pt, torch::kCPU);
    } catch (const std::runtime_error& e) {
      caught_deep = true;
      SPIEL_CHECK_TRUE(std::string(e.what()).find("exceeding model num_blocks") != std::string::npos);
    }
    SPIEL_CHECK_TRUE(caught_deep);

    // 2. Mismatched sidecar JSON (declared 16 != model 12) triggers SpielFatalError
    const auto shallow_pt = (temp_dir / "model_12.pt").string();
    const auto shallow_json = (temp_dir / "model_12.json").string();
    torch::save(shallow_model, shallow_pt);
    {
      std::ofstream out(shallow_json);
      out << "{\"num_blocks\": 16}\n";
    }

    bool caught_json_mismatch = false;
    try {
      LoadModelCheckpointRobust(shallow_model, shallow_pt, torch::kCPU);
    } catch (const std::runtime_error& e) {
      caught_json_mismatch = true;
      SPIEL_CHECK_TRUE(std::string(e.what()).find("does not match model num_blocks") != std::string::npos);
    }
    SPIEL_CHECK_TRUE(caught_json_mismatch);

    // 3. Symlink to pt with mismatched sidecar JSON triggers SpielFatalError
    const auto symlink_pt = (temp_dir / "symlink_12.pt").string();
    std::filesystem::create_symlink(shallow_pt, symlink_pt);

    bool caught_symlink_mismatch = false;
    try {
      LoadModelCheckpointRobust(shallow_model, symlink_pt, torch::kCPU);
    } catch (const std::runtime_error& e) {
      caught_symlink_mismatch = true;
      SPIEL_CHECK_TRUE(std::string(e.what()).find("does not match model num_blocks") != std::string::npos);
    }
    SPIEL_CHECK_TRUE(caught_symlink_mismatch);

    // 4. Matching sidecar JSON (declared 12 == model 12) loads cleanly without error
    {
      std::ofstream out(shallow_json);
      out << "{\"num_blocks\": 12}\n";
    }
    LoadModelCheckpointRobust(shallow_model, shallow_pt, torch::kCPU);
    LoadModelCheckpointRobust(shallow_model, symlink_pt, torch::kCPU);

    // 5. Matching deep model (13 blocks into 13 blocks) loads cleanly with matching sidecar
    const auto deep_json = (temp_dir / "model_13.json").string();
    {
      std::ofstream out(deep_json);
      out << "{\"num_blocks\": 13}\n";
    }
    LoadModelCheckpointRobust(deep_model, deep_pt, torch::kCPU);
  } catch (...) {
    open_spiel::SetErrorHandler([](const std::string& err) {
      std::cerr << "Fatal Error: " << err << std::endl;
      std::exit(1);
    });
    std::filesystem::remove_all(temp_dir);
    throw;
  }

  open_spiel::SetErrorHandler([](const std::string& err) {
    std::cerr << "Fatal Error: " << err << std::endl;
    std::exit(1);
  });
  std::filesystem::remove_all(temp_dir);
}

class AdaptiveIntrigueKnowledgeProbe : public DuneImperiumState {
 public:
  AdaptiveIntrigueKnowledgeProbe(const DuneImperiumState& source,
                                  std::shared_ptr<std::atomic<int>> checks,
                                  std::shared_ptr<std::atomic<int>> worker_checks,
                                  Player observer, std::thread::id owner)
      : DuneImperiumState(source), checks_(std::move(checks)),
        worker_checks_(std::move(worker_checks)), observer_(observer),
        owner_(owner) {}
  std::unique_ptr<State> Clone() const override {
    auto clean = DuneImperiumState::Clone();
    return std::make_unique<AdaptiveIntrigueKnowledgeProbe>(
        *static_cast<DuneImperiumState*>(clean.get()), checks_, worker_checks_, observer_, owner_);
  }
  std::unique_ptr<State> ResampleFromInfostate(
      Player player, std::function<double()> rng) const override {
    auto sampled = DuneImperiumState::ResampleFromInfostate(player, rng);
    auto* world = static_cast<DuneImperiumState*>(sampled.get());
    SPIEL_CHECK_TRUE(world->SteamIntrigueSimulationForSearch());
    if (checks_->fetch_add(1) == 0) {
      auto draw = sampled->Clone();
      auto* drawn = static_cast<DuneImperiumState*>(draw.get());
      drawn->DrawIntrigueCardsForTesting(player, 2);
      drawn->ApplyAction(13);
      drawn->ApplyAction(13);
      auto later = drawn->DuneImperiumState::ResampleFromInfostate(player, rng);
      SPIEL_CHECK_TRUE(static_cast<DuneImperiumState*>(later.get())
                           ->GetIntrigueHandForTesting(player) == std::vector<int>({13, 13}));

      auto offer = sampled->Clone();
      auto* ceremony = static_cast<DuneImperiumState*>(offer.get());
      ceremony->BeginImperiumCeremonyPeekForTesting(player);
      ceremony->ApplyAction(13);
      ceremony->ApplyAction(31);
      const auto legal = ceremony->LegalActions();
      SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(), kActionImperiumCeremonyAccept)
                       != legal.end());
      ceremony->ApplyAction(kActionImperiumCeremonyAccept);
      ceremony->ApplyAction(kActionIntrigueChoiceModeB);
      auto after_choice = ceremony->DuneImperiumState::ResampleFromInfostate(player, rng);
      auto* retained = static_cast<DuneImperiumState*>(after_choice.get());
      SPIEL_CHECK_TRUE(retained->GetIntrigueHandForTesting(player) == std::vector<int>({31}));
      SPIEL_CHECK_TRUE(retained->GetIntrigueDeckTopCardsForTesting() == std::vector<int>({13}));
    }
    return sampled;
  }
  void ApplyAction(Action action) override {
    if (std::this_thread::get_id() != owner_ && worker_checks_->fetch_add(1) == 0) {
      SPIEL_CHECK_TRUE(SteamIntrigueSimulationForSearch());
      auto descendant = Clone();
      auto* probe = static_cast<DuneImperiumState*>(descendant.get());
      SPIEL_CHECK_TRUE(probe->SteamIntrigueSimulationForSearch());
      auto drain = [](DuneImperiumState* value) {
        for (int step = 0; value->IsChanceNode(); ++step) {
          SPIEL_CHECK_LT(step, 40);
          const auto outcomes = value->ChanceOutcomes();
          SPIEL_CHECK_FALSE(outcomes.empty());
          value->ApplyAction(outcomes.front().first);
        }
      };
      auto draw = [&](DuneImperiumState* value, Player player) {
        drain(value);
        value->DrawIntrigueCardsForTesting(player, 1);
        SPIEL_CHECK_TRUE(value->IsChanceNode());
        const auto operation = value->GetPendingIntrigueOperationForSteam();
        SPIEL_CHECK_EQ(std::get<0>(operation), "hand_draw");
        SPIEL_CHECK_EQ(std::get<3>(operation), player);
        const auto outcomes = value->ChanceOutcomes();
        SPIEL_CHECK_TRUE(std::any_of(outcomes.begin(), outcomes.end(), [](const auto& item) {
          return item.first == 13;
        }));
        value->ApplyAction(13);
      };
      draw(probe, observer_);
      const auto own_hand = probe->GetIntrigueHandForTesting(observer_);
      std::mt19937 rng(9173);
      auto later = probe->DuneImperiumState::ResampleFromInfostate(observer_, [&]() {
        return std::generate_canonical<double, 53>(rng);
      });
      SPIEL_CHECK_TRUE(static_cast<DuneImperiumState*>(later.get())
                           ->GetIntrigueHandForTesting(observer_) == own_hand);

      auto opponent_state = Clone();
      auto* opponent_probe = static_cast<DuneImperiumState*>(opponent_state.get());
      const Player opponent = (observer_ + 1) % kNumPlayers;
      drain(opponent_probe);
      const auto before_facts = opponent_probe->GetSteamIntrigueKnowledgeView(observer_);
      draw(opponent_probe, opponent);
      const auto after_facts = opponent_probe->GetSteamIntrigueKnowledgeView(observer_);
      SPIEL_CHECK_TRUE(before_facts == after_facts);
    }
    DuneImperiumState::ApplyAction(action);
  }
 private:
  std::shared_ptr<std::atomic<int>> checks_;
  std::shared_ptr<std::atomic<int>> worker_checks_;
  Player observer_;
  std::thread::id owner_;
};

void AdaptiveSimulatedIntrigueKnowledgeTest() {
  auto source = LoadGame("dune_imperium")->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(source.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!source->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    source->ApplyAction(source->IsChanceNode() ? source->ChanceOutcomes().front().first
                                              : source->LegalActions().front());
  }
  const Player player = source->CurrentPlayer();
  for (int p = 0; p < kNumPlayers; ++p) dune->SetPlayerIntriguesForTesting(p, {});
  dune->SetIntrigueDrawDeckForTesting({13, 13, 31, 44, 50});
  dune->SetIntrigueDeckTopCardsForTesting({});
  dune->SetIntrigueDeckBottomCardsForTesting({});
  SPIEL_CHECK_TRUE(dune->BeginSteamIntrigueKnowledge(player, {}));
  SPIEL_CHECK_FALSE(dune->SteamIntrigueSimulationForSearch());
  const auto before = source->Serialize();
  const auto facts_before = dune->GetSteamIntrigueKnowledgeView(player);
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_adaptive_intrigue_info_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, 16, kNumDistinctPlayerActions, 1);
    torch::save(model, checkpoint);
    const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
    std::ofstream metadata(temp_dir / "tiny.json");
    metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
             << ",\"hidden_dim\":16,\"num_blocks\":1,"
             << "\"market_appendix_mode\":\"none\","
             << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
             << "\"enable_semantic_scorer\":false}";
    metadata.close();
    auto checks = std::make_shared<std::atomic<int>>(0);
    auto worker_checks = std::make_shared<std::atomic<int>>(0);
    auto clean_source = dune->Clone();
    AdaptiveIntrigueKnowledgeProbe state(
        *static_cast<DuneImperiumState*>(clean_source.get()), checks, worker_checks,
        player, std::this_thread::get_id());
    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", 16, 1, 4, 2, 16, 1138,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/1, /*num_evaluators=*/1);
    session.set_reserve_ms(0.0);
    const auto result = session.Search(state, 5000.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_GT(checks->load(), 0);
    SPIEL_CHECK_GT(worker_checks->load(), 0);
    SPIEL_CHECK_GT(result.simulations_completed, 0);
    SPIEL_CHECK_GT(result.diagnostics.stage1_kept_worlds, 0);
    SPIEL_CHECK_FALSE(result.policy.empty());
    SPIEL_CHECK_EQ(state.Serialize(), before);
    SPIEL_CHECK_FALSE(state.SteamIntrigueSimulationForSearch());
    SPIEL_CHECK_TRUE(state.GetSteamIntrigueKnowledgeView(player) == facts_before);
    std::cout << "Adaptive simulated intrigue: " << result.simulations_completed
              << " completed rollouts, " << result.diagnostics.stage1_kept_worlds
              << " stage-1 worlds, " << checks->load() << " root samples, "
              << worker_checks->load() << " worker actions seen\n";
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void AdaptivePublicKnowledgeCorrectionTest() {
  auto state = LoadGame("dune_imperium")->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }
  const Player mover = state->CurrentPlayer();
  const Player opponent = (mover + 1) % kNumPlayers;
  const auto opponent_hand = dune->GetPlayerHandForTesting(opponent);
  SPIEL_CHECK_GT(opponent_hand.size(), 1);
  SPIEL_CHECK_TRUE(dune->SynchronizePublicHandKnowledge(opponent, {opponent_hand.front()}));

  Action prefix = kInvalidAction;
  std::unique_ptr<State> descendant;
  for (Action action : state->LegalActions()) {
    if (action < kActionSelectAgentCard0 ||
        action >= kActionSelectAgentCard0 + kNumImperiumCardIds) continue;
    auto next = state->Clone();
    next->ApplyAction(action);
    if (!next->IsChanceNode() && next->CurrentPlayer() == mover &&
        next->LegalActions().size() > 1) {
      prefix = action;
      descendant = std::move(next);
      break;
    }
  }
  SPIEL_CHECK_TRUE(descendant != nullptr);
  auto corrected_descendant = descendant->Clone();
  auto* corrected = static_cast<DuneImperiumState*>(corrected_descendant.get());
  SPIEL_CHECK_TRUE(corrected->SynchronizePublicHandKnowledge(opponent, opponent_hand));
  SPIEL_CHECK_NE(static_cast<DuneImperiumState*>(descendant.get())
      ->PublicCardKnowledgeRecordDigest(), corrected->PublicCardKnowledgeRecordDigest());

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_adaptive_public_card_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
      model->policy_head->bias.index_put_({prefix}, 10.0);
      model->policy_head->bias.index_put_({kActionReveal}, 9.0);
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }
    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/4, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/1138,
        /*use_successive_halving=*/false, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/1, /*num_evaluators=*/1);
    const auto initial = session.Search(*state);
    session.DiscardPendingAction();
    SPIEL_CHECK_GT(initial.simulations_completed, 0);

    auto recaptured = state->Clone();
    SPIEL_CHECK_TRUE(static_cast<DuneImperiumState*>(recaptured.get())
        ->SynchronizePublicHandKnowledge(opponent, {opponent_hand.front()}));
    const double before_recapture = session.turn_elapsed_search_time_ms();
    const auto repeated = session.Search(*recaptured, /*remaining_time_ms=*/0.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_EQ(repeated.diagnostics.termination_reason, "tree_reuse");
    SPIEL_CHECK_GT(repeated.diagnostics.inherited_root_visits, 0);
    SPIEL_CHECK_EQ(repeated.simulations_completed, 0);
    SPIEL_CHECK_FLOAT_EQ(session.turn_elapsed_search_time_ms(),
                         before_recapture + repeated.elapsed_time_ms);

    const double before_action = session.turn_elapsed_search_time_ms();
    const auto ordinary = session.Search(*descendant, /*remaining_time_ms=*/0.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_EQ(ordinary.diagnostics.termination_reason, "tree_reuse");
    SPIEL_CHECK_GT(ordinary.diagnostics.inherited_root_visits, 0);
    SPIEL_CHECK_EQ(ordinary.simulations_completed, 0);
    SPIEL_CHECK_FLOAT_EQ(session.turn_elapsed_search_time_ms(),
                         before_action + ordinary.elapsed_time_ms);

    const double before_same_history = session.turn_elapsed_search_time_ms();
    const auto same_history = session.Search(*corrected_descendant, /*remaining_time_ms=*/0.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_EQ(same_history.diagnostics.inherited_root_visits, 0);
    SPIEL_CHECK_EQ(same_history.simulations_completed, 0);
    SPIEL_CHECK_EQ(same_history.fallback_reason, "live_deadline_reached");
    SPIEL_CHECK_FLOAT_EQ(session.turn_elapsed_search_time_ms(),
                         before_same_history + same_history.elapsed_time_ms);

    session.ResetSession("descendant correction fixture");
    session.Search(*state);
    session.DiscardPendingAction();
    const double before_correction = session.turn_elapsed_search_time_ms();
    const auto advanced_correction = session.Search(
        *corrected_descendant, /*remaining_time_ms=*/0.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_EQ(advanced_correction.diagnostics.inherited_root_visits, 0);
    SPIEL_CHECK_EQ(advanced_correction.simulations_completed, 0);
    SPIEL_CHECK_EQ(advanced_correction.fallback_reason, "live_deadline_reached");
    SPIEL_CHECK_FLOAT_EQ(session.turn_elapsed_search_time_ms(),
                         before_correction + advanced_correction.elapsed_time_ms);
  } catch (...) {
    std::filesystem::remove_all(temp_dir);
    at::set_num_threads(previous_cpu_threads);
    throw;
  }
  std::filesystem::remove_all(temp_dir);
  at::set_num_threads(previous_cpu_threads);
}

class ThrowingRolloutState : public State {
 public:
  ThrowingRolloutState(std::shared_ptr<const Game> game, std::vector<Action> actions,
                       int throw_world_id = 1, int sleep_ms = 2)
      : State(game), actions_(std::move(actions)),
        throw_world_id_(throw_world_id), sleep_ms_(sleep_ms) {}

  Player CurrentPlayer() const override {
    return phase_ == 3 ? kTerminalPlayerId : (phase_ == 1 ? kChancePlayerId : 0);
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return actions_;
    if (phase_ == 1) return {0, 1};
    if (phase_ == 2) return {99};
    return {};
  }
  ActionsAndProbs ChanceOutcomes() const override { return {{0, 0.5}, {1, 0.5}}; }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "ThrowingRolloutState"; }
  bool IsTerminal() const override { return phase_ == 3; }
  std::vector<double> Returns() const override {
    return {1.0, -1.0, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    auto copy = std::make_unique<ThrowingRolloutState>(*this);
    copy->world_id_ = (global_clone_counter_++) / num_cands_;
    return copy;
  }

  static void ResetCloneCounter(int num_cands = 2) {
    global_clone_counter_ = 0;
    num_cands_ = num_cands;
  }

 protected:
  void DoApplyAction(Action action) override {
    if (world_id_ == throw_world_id_ && phase_ > 0) {
      throw std::runtime_error("simulated rollout exception");
    }
    if (sleep_ms_ > 0 && phase_ > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
    }
    if (phase_ == 0) selected_ = action;
    ++phase_;
  }

 private:
  std::vector<Action> actions_;
  int throw_world_id_;
  int sleep_ms_;
  int world_id_ = 0;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
  inline static std::atomic<int> global_clone_counter_{0};
  inline static int num_cands_{2};
};

void ClockedExceptionSafetyTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};
  const auto actions = Actions(2);

  // 1. SuccessiveHalvingRolloutSearchDecision (50 iterations)
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    bool caught = false;
    try {
      ThrowingRolloutState::ResetCloneCounter(2);
      ThrowingRolloutState state(game, actions, /*throw_world_id=*/1, /*sleep_ms=*/2);
      TurnSearchTree tree;
      SuccessiveHalvingRolloutSearchDecision(
          state, 0, &tree, evaluators, /*reference_rollouts_per_action=*/16,
          /*min_override_margin=*/0.15, /*decision_seed=*/42 + i,
          SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/false,
          /*max_time_ms=*/500.0);
    } catch (const std::runtime_error& e) {
      caught = true;
      SPIEL_CHECK_EQ(std::string(e.what()), "simulated rollout exception");
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    SPIEL_CHECK_TRUE(caught);
    SPIEL_CHECK_LT(elapsed_ms, 1000.0);
  }

  // 2. PairedPriorSortedRolloutSearchDecision (50 iterations)
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    bool caught = false;
    try {
      ThrowingRolloutState::ResetCloneCounter(2);
      ThrowingRolloutState state(game, actions, /*throw_world_id=*/1, /*sleep_ms=*/2);
      TurnSearchTree tree;
      PairedPriorSortedRolloutSearchDecision(
          state, 0, &tree, evaluators, actions, /*rollouts_per_action=*/16,
          /*min_override_margin=*/0.15, /*min_t_stat=*/1.0, /*decision_seed=*/42 + i,
          SearchRolloutCrnMode::kSequential, /*sample_opponent_leader_draft=*/false,
          /*max_time_ms=*/500.0);
    } catch (const std::runtime_error& e) {
      caught = true;
      SPIEL_CHECK_EQ(std::string(e.what()), "simulated rollout exception");
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    SPIEL_CHECK_TRUE(caught);
    SPIEL_CHECK_LT(elapsed_ms, 1000.0);
  }
}

class NormalizedJointPriorEvaluator : public BatchedNNEvaluator {
 public:
  NormalizedJointPriorEvaluator() : BatchedNNEvaluator(nullptr, 10.0f) {}
  ActionsAndProbs Prior(const State& state) override {
    ActionsAndProbs prior;
    const auto legal = state.LegalActions();
    if (legal.empty()) return prior;
    double s = 0.0;
    for (size_t i = 0; i < legal.size(); ++i) {
      const Action a = legal[i];
      const double w = (a >= kActionSelectAgentCard0) ? (1.0 / (1.0 + 0.1 * i)) : 0.1;
      prior.emplace_back(a, w);
      s += w;
    }
    for (auto& ap : prior) ap.second /= s;
    return prior;
  }
};

void SearchV2JointCandidateEnumerationAndRolloutTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }

  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<NormalizedJointPriorEvaluator>()};
  const ActionsAndProbs root_prior = evaluators.front()->Prior(*state);

  auto candidates = EnumerateJointAgentCandidates(
      *state, state->CurrentPlayer(), evaluators, root_prior, /*max_candidates=*/8);

  SPIEL_CHECK_FALSE(candidates.empty());
  SPIEL_CHECK_LE(candidates.size(), 8);

  Action greedy_root = PickGreedyAction(root_prior, state->LegalActions());
  SPIEL_CHECK_EQ(candidates[0].first_action, greedy_root);

  bool found_joint_pair = false;
  for (const auto& cand : candidates) {
    SPIEL_CHECK_NE(cand.first_action, kInvalidAction);
    SPIEL_CHECK_GE(cand.joint_prior, 0.0);
    if (cand.second_action != kInvalidAction) {
      SPIEL_CHECK_TRUE(IsBoardSpaceAction(cand.second_action));
      found_joint_pair = true;
    }
  }
  SPIEL_CHECK_TRUE(found_joint_pair);

  TurnSearchTree tree;
  auto joint_res = SearchV2JointPlacementDecision(
      *state, state->CurrentPlayer(), &tree, evaluators,
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*max_time_ms=*/-1.0, /*max_inflight_worlds=*/16,
      /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0,
      /*precomputed_raw_prior=*/&root_prior);

  SPIEL_CHECK_NE(joint_res.chosen_first_action, kInvalidAction);
  SPIEL_CHECK_GT(joint_res.base.new_rollouts_executed, 0);
  SPIEL_CHECK_FALSE(joint_res.joint_candidates.empty());
}

void SearchV2JointFollowupCacheTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_search_v2_cache_test_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }

    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/8, /*leader_rollouts=*/4,
        /*target_batch_size=*/16, /*seed=*/1138,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1,
        /*top5_min_budget=*/576, /*all_buy_candidates=*/true,
        /*enable_fp8_trunk=*/false, /*search_v2=*/true);

    SPIEL_CHECK_TRUE(session.search_v2());

    const auto res0 = session.Search(*state, 2000.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_NE(res0.diagnostics.selected_action, kInvalidAction);

    if (res0.diagnostics.selected_action >= kActionSelectAgentCard0 &&
        res0.diagnostics.selected_action < kActionSelectAgentCard0 + kNumImperiumCardIds) {
      state->ApplyAction(res0.diagnostics.selected_action);

      const auto t0 = std::chrono::steady_clock::now();
      const auto res1 = session.Search(*state, 2000.0);
      const double elapsed_cache_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();

      SPIEL_CHECK_EQ(res1.diagnostics.termination_reason, "joint_followup_cache");
      SPIEL_CHECK_EQ(res1.simulations_completed, 0);
      SPIEL_CHECK_LT(elapsed_cache_ms, 50.0);
      SPIEL_CHECK_FALSE(res1.policy.empty());
      session.DiscardPendingAction();

      session.ResetSession("test_invalidation");
      const auto res_after_reset = session.Search(*state, 2000.0);
      session.DiscardPendingAction();
      SPIEL_CHECK_NE(res_after_reset.diagnostics.termination_reason, "joint_followup_cache");
    }
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void SearchV2TightClockAntiStarvationTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_search_v2_clock_test_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }

    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/16, /*leader_rollouts=*/8,
        /*target_batch_size=*/16, /*seed=*/20261105,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/16, /*num_evaluators=*/1,
        /*top5_min_budget=*/576, /*all_buy_candidates=*/true,
        /*enable_fp8_trunk=*/false, /*search_v2=*/true);

    {
      auto s_clone = state->Clone();
      session.ResetSession("tight_clock_2000ms");
      const auto res_2000 = session.Search(*s_clone, 2000.0);
      session.DiscardPendingAction();
      SPIEL_CHECK_NE(res_2000.fallback_reason, "live_deadline_reached");
      if (res_2000.simulations_completed > 0) {
        SPIEL_CHECK_GE(res_2000.diagnostics.stage1_kept_worlds, 2);
      }
    }

    {
      auto s_clone = state->Clone();
      session.ResetSession("tight_clock_800ms");
      const auto res_800 = session.Search(*s_clone, 800.0);
      session.DiscardPendingAction();
      SPIEL_CHECK_NE(res_800.fallback_reason, "live_deadline_reached");
      if (res_800.simulations_completed > 0) {
        SPIEL_CHECK_GE(res_800.diagnostics.stage1_kept_worlds, 2);
      }
    }
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

class SyntheticSameCardJointState : public State {
 public:
  SyntheticSameCardJointState(std::shared_ptr<const Game> game, Action card_a, Action card_b,
                              Action space_a, Action space_b)
      : State(game), card_a_(card_a), card_b_(card_b), space_a_(space_a), space_b_(space_b) {}

  Player CurrentPlayer() const override {
    return phase_ >= 2 ? kTerminalPlayerId : 0;
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return {card_a_, card_b_};
    if (phase_ == 1) return {space_a_, space_b_};
    return {};
  }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "SyntheticSameCardJointState"; }
  bool IsTerminal() const override { return phase_ >= 2; }
  std::vector<double> Returns() const override {
    if (first_ == card_a_ && second_ == space_b_) {
      return {1.0, -1.0, 0.0, 0.0};
    }
    if (first_ == card_a_ && second_ == space_a_) {
      return {0.1, -0.1, 0.0, 0.0};
    }
    return {-0.5, 0.5, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<SyntheticSameCardJointState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    if (phase_ == 0) {
      first_ = action;
      phase_ = 1;
    } else if (phase_ == 1) {
      second_ = action;
      phase_ = 2;
    }
  }

 private:
  Action card_a_;
  Action card_b_;
  Action space_a_;
  Action space_b_;
  int phase_ = 0;
  Action first_ = kInvalidAction;
  Action second_ = kInvalidAction;
};

class SameCardMockEvaluator : public BatchedNNEvaluator {
 public:
  SameCardMockEvaluator(Action card_a, Action card_b, Action space_a, Action space_b)
      : BatchedNNEvaluator(nullptr, 10.0f),
        card_a_(card_a), card_b_(card_b), space_a_(space_a), space_b_(space_b) {}

  ActionsAndProbs Prior(const State& state) override {
    const auto legal = state.LegalActions();
    ActionsAndProbs prior;
    if (legal.size() == 2 && legal[0] == card_a_ && legal[1] == card_b_) {
      prior.emplace_back(card_a_, 0.75);
      prior.emplace_back(card_b_, 0.25);
    } else if (legal.size() == 2 && legal[0] == space_a_ && legal[1] == space_b_) {
      prior.emplace_back(space_a_, 0.70);
      prior.emplace_back(space_b_, 0.30);
    } else {
      for (Action a : legal) prior.emplace_back(a, 1.0 / std::max<size_t>(1, legal.size()));
    }
    return prior;
  }

 private:
  Action card_a_;
  Action card_b_;
  Action space_a_;
  Action space_b_;
};

void SearchV2SameCardSpaceOverrideChosenUtilityTest(const std::shared_ptr<const Game>& game) {
  Action card_0 = kActionSelectAgentCard0 + 0;
  Action card_1 = kActionSelectAgentCard0 + 1;
  Action space_a = kInvalidAction;
  Action space_b = kInvalidAction;
  for (Action a = 0; a < kNumDistinctPlayerActions; ++a) {
    if (IsBoardSpaceAction(a)) {
      if (space_a == kInvalidAction) space_a = a;
      else if (space_b == kInvalidAction) { space_b = a; break; }
    }
  }
  SPIEL_CHECK_NE(space_a, kInvalidAction);
  SPIEL_CHECK_NE(space_b, kInvalidAction);

  SyntheticSameCardJointState state(game, card_0, card_1, space_a, space_b);
  auto eval = std::make_shared<SameCardMockEvaluator>(card_0, card_1, space_a, space_b);
  TurnSearchTree tree;

  auto joint_res = SearchV2JointPlacementDecision(
      state, /*search_player=*/0, &tree, {eval},
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*max_time_ms=*/-1.0, /*max_inflight_worlds=*/16,
      /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0);

  SPIEL_CHECK_TRUE(joint_res.base.overridden);
  SPIEL_CHECK_EQ(joint_res.chosen_first_action, joint_res.raw_first_action);
  SPIEL_CHECK_EQ(joint_res.chosen_first_action, card_0);
  SPIEL_CHECK_EQ(joint_res.chosen_second_action, space_b);
  SPIEL_CHECK_EQ(joint_res.raw_second_action, space_a);
  SPIEL_CHECK_LT(std::abs(joint_res.base.raw_mean_utility - 0.1), 1e-6);
  SPIEL_CHECK_LT(std::abs(joint_res.base.chosen_mean_utility - 1.0), 1e-6);
}

class SevenActionPayoffState : public State {
 public:
  SevenActionPayoffState(std::shared_ptr<const Game> game) : State(game) {}

  Player CurrentPlayer() const override {
    return phase_ == 1 ? kTerminalPlayerId : 0;
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return {10, 11, 12, 13, 14, 15, 16};
    return {};
  }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "SevenActionPayoffState"; }
  bool IsTerminal() const override { return phase_ == 1; }
  std::vector<double> Returns() const override {
    double val = 0.0;
    if (action_ == 11) val = 0.60;
    else if (action_ == 12) val = 0.58;
    else if (action_ == 10) val = 0.0;
    else val = -0.50;
    return {val, -val, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<SevenActionPayoffState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    action_ = action;
    phase_ = 1;
  }

 private:
  int phase_ = 0;
  Action action_ = kInvalidAction;
};

class SevenActionEvaluator : public BatchedNNEvaluator {
 public:
  SevenActionEvaluator() : BatchedNNEvaluator(nullptr, 10.0f) {}
  ActionsAndProbs Prior(const State& state) override {
    return {
      {10, 0.40},
      {11, 0.10},
      {12, 0.10},
      {13, 0.10},
      {14, 0.10},
      {15, 0.10},
      {16, 0.10}
    };
  }
};

void SearchV2UnclockedLegacyParityAndOptIn3ArmTest(const std::shared_ptr<const Game>& game) {
  SevenActionPayoffState state(game);
  auto eval = std::make_shared<SevenActionEvaluator>();
  std::vector<Action> candidates = {10, 11, 12, 13, 14, 15, 16};
  std::vector<double> cand_priors = {0.40, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10};

  // Case 1: Legacy parity (unclocked_c96_3arm_mode = false)
  SearchV2TuningConfig legacy_cfg{};
  legacy_cfg.unclocked_c96_3arm_mode = false;
  legacy_cfg.enable_conditional_3arm_stage2 = true;
  TurnSearchTree tree1;
  int chosen_c_idx1 = -1;
  auto res_legacy = SearchV2SuccessiveHalvingDecision(
      state, /*search_player=*/0, &tree1, {eval}, candidates, cand_priors,
      /*reference_rollouts_per_action=*/64, /*min_override_margin=*/0.10,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*max_time_ms=*/-1.0, /*max_inflight_worlds=*/16,
      /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0,
      /*second_actions=*/nullptr, /*graft_actions=*/nullptr,
      /*est_ms_per_sim=*/20.0, &chosen_c_idx1, legacy_cfg);

  SPIEL_CHECK_EQ(res_legacy.stage1_planned_worlds, 13);
  SPIEL_CHECK_EQ(res_legacy.stage2_planned_worlds, 50);

  int over_13_count = 0;
  for (const auto& kv : res_legacy.candidate_rollout_utilities) {
    if (kv.second.size() > 13) {
      ++over_13_count;
      SPIEL_CHECK_TRUE(kv.first == 10 || kv.first == 11);
    }
  }
  SPIEL_CHECK_EQ(over_13_count, 2);

  // Case 2: Opt-in C96 3-arm mode (unclocked_c96_3arm_mode = true)
  SearchV2TuningConfig optin_cfg{};
  optin_cfg.unclocked_c96_3arm_mode = true;
  optin_cfg.s1_budget_frac = 0.28;
  optin_cfg.enable_conditional_3arm_stage2 = true;
  optin_cfg.unclocked_3arm_min_s2_worlds = 24;
  TurnSearchTree tree2;
  int chosen_c_idx2 = -1;
  auto res_optin = SearchV2SuccessiveHalvingDecision(
      state, /*search_player=*/0, &tree2, {eval}, candidates, cand_priors,
      /*reference_rollouts_per_action=*/96, /*min_override_margin=*/0.10,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*max_time_ms=*/-1.0, /*max_inflight_worlds=*/16,
      /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0,
      /*second_actions=*/nullptr, /*graft_actions=*/nullptr,
      /*est_ms_per_sim=*/20.0, &chosen_c_idx2, optin_cfg);

  SPIEL_CHECK_EQ(res_optin.stage1_planned_worlds, 12);
  SPIEL_CHECK_EQ(res_optin.stage2_planned_worlds, 68);

  int exactly_80_count = 0;
  for (const auto& kv : res_optin.candidate_rollout_utilities) {
    if (kv.second.size() == 80) {
      ++exactly_80_count;
      SPIEL_CHECK_TRUE(kv.first == 10 || kv.first == 11 || kv.first == 12);
    }
  }
  SPIEL_CHECK_EQ(exactly_80_count, 3);
}

void PendingJointOverrideStage2ConfirmedOnlyTest(const std::shared_ptr<const Game>& game) {
  Action space_a = kInvalidAction;
  Action space_b = kInvalidAction;
  for (Action a = 0; a < kNumDistinctPlayerActions; ++a) {
    if (IsBoardSpaceAction(a)) {
      if (space_a == kInvalidAction) space_a = a;
      else if (space_b == kInvalidAction) { space_b = a; break; }
    }
  }
  SPIEL_CHECK_NE(space_a, kInvalidAction);
  SPIEL_CHECK_NE(space_b, kInvalidAction);
  Action card_0 = kActionSelectAgentCard0 + 0;
  Action card_1 = kActionSelectAgentCard0 + 1;

  // Subtest (a) Real DuneImperiumState card-consumption invariant + post-Clear() metadata
  {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0;; ++steps) {
      SPIEL_CHECK_LT(steps, 1000);
      if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
      state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                               : state->LegalActions().front());
    }

    Player p = state->CurrentPlayer();
    Action target_card_act = kInvalidAction;
    for (Action a : state->LegalActions()) {
      if (a >= kActionSelectAgentCard0 && a < kActionSelectAgentCard0 + kNumImperiumCardIds) {
        auto clone = state->Clone();
        clone->ApplyAction(a);
        if (!clone->IsTerminal() && !clone->IsChanceNode() && clone->CurrentPlayer() == p) {
          auto l2 = clone->LegalActions();
          if (l2.size() >= 2 && std::all_of(l2.begin(), l2.end(), [](Action x) { return IsBoardSpaceAction(x); })) {
            target_card_act = a;
            break;
          }
        }
      }
    }
    SPIEL_CHECK_NE(target_card_act, kInvalidAction);
    int inv_before = ComputeAgentTurnHandPlusPlayed(dune, p);
    int hand_before = dune->GetPlayerCardsInHand(p);
    state->ApplyAction(target_card_act);
    int inv_after = ComputeAgentTurnHandPlusPlayed(dune, p);
    int hand_after = dune->GetPlayerCardsInHand(p);
    SPIEL_CHECK_EQ(inv_after, inv_before);
    SPIEL_CHECK_LT(hand_after, hand_before);
  }

  // Subtest (b) Same-card space override
  {
    PendingJointAgentOverride pending;
    pending.active = true;
    pending.root_uid = 0xABC123ULL;
    pending.stage1_kept_worlds = 12;
    pending.root_hand_size = 5;
    pending.root_intrigue_count = 1;
    pending.chosen_first_action = card_0;
    pending.expected_graft_action = kInvalidAction;
    pending.expected_second_action = space_b;
    pending.chosen_candidate_index = 1;
    pending.joint_candidates = {
        {card_0, kInvalidAction, space_a, 0.5},
        {card_0, kInvalidAction, space_b, 0.3}
    };
    pending.per_candidate_rollouts = {
        std::vector<double>(48, 0.2),
        std::vector<double>(48, 0.6)
    };

    auto follow = AdvancePendingJointAgentOverride(
        &pending, {space_a, space_b}, space_a, /*cur_hand_size=*/5, /*cur_intrigue_count=*/1, /*saw_chance_node=*/false);

    SPIEL_CHECK_TRUE(follow.execute_override);
    SPIEL_CHECK_EQ(follow.forced_action, space_b);
    SPIEL_CHECK_TRUE(follow.emit_aux_target);
    SPIEL_CHECK_EQ(follow.challenger_action, space_a);
    SPIEL_CHECK_EQ(follow.shared_s2_worlds, 36);
    SPIEL_CHECK_EQ(follow.root_uid, 0xABC123ULL);
    SPIEL_CHECK_TRUE(follow.same_card_as_raw);
    SPIEL_CHECK_FALSE(pending.active);
  }

  // Subtest (c) Stage-1-only cross-card space alternative
  {
    PendingJointAgentOverride pending;
    pending.active = true;
    pending.root_uid = 0xDEF456ULL;
    pending.stage1_kept_worlds = 12;
    pending.root_hand_size = 5;
    pending.root_intrigue_count = 1;
    pending.chosen_first_action = card_1;
    pending.expected_graft_action = kInvalidAction;
    pending.expected_second_action = space_b;
    pending.chosen_candidate_index = 1;
    pending.joint_candidates = {
        {card_0, kInvalidAction, space_a, 0.5},
        {card_1, kInvalidAction, space_b, 0.3},
        {card_1, kInvalidAction, space_a, 0.2}
    };
    pending.per_candidate_rollouts = {
        std::vector<double>(48, 0.2),
        std::vector<double>(48, 0.6),
        std::vector<double>(12, 0.1)
    };

    auto follow = AdvancePendingJointAgentOverride(
        &pending, {space_a, space_b}, space_a, /*cur_hand_size=*/5, /*cur_intrigue_count=*/1, /*saw_chance_node=*/false);

    SPIEL_CHECK_TRUE(follow.execute_override);
    SPIEL_CHECK_EQ(follow.forced_action, space_b);
    SPIEL_CHECK_FALSE(follow.emit_aux_target);
    SPIEL_CHECK_FALSE(follow.same_card_as_raw);
  }

  // Subtest (d) Graft vs Space 2-step sequence
  {
    PendingJointAgentOverride pending;
    pending.active = true;
    pending.root_uid = 0x789ULL;
    pending.stage1_kept_worlds = 12;
    pending.root_hand_size = 5;
    pending.root_intrigue_count = 1;
    pending.chosen_first_action = card_1;
    pending.expected_graft_action = kActionSelectGraftPartner0 + 1;
    pending.expected_second_action = space_b;
    pending.chosen_candidate_index = 1;
    pending.joint_candidates = {
        {card_0, kActionPlayAgentSolo, space_a, 0.4},
        {card_1, kActionSelectGraftPartner0 + 1, space_b, 0.3},
        {card_1, kActionPlayAgentSolo, space_a, 0.15},
        {card_1, kActionSelectGraftPartner0 + 1, space_a, 0.15}
    };
    pending.per_candidate_rollouts = {
        std::vector<double>(48, 0.1),
        std::vector<double>(48, 0.6),
        std::vector<double>(48, 0.2),
        std::vector<double>(48, 0.2)
    };

    auto follow1 = AdvancePendingJointAgentOverride(
        &pending, {kActionPlayAgentSolo, kActionSelectGraftPartner0 + 1}, kActionPlayAgentSolo,
        /*cur_hand_size=*/5, /*cur_intrigue_count=*/1, /*saw_chance_node=*/false);

    SPIEL_CHECK_TRUE(follow1.is_graft_step);
    SPIEL_CHECK_EQ(follow1.forced_action, kActionSelectGraftPartner0 + 1);
    SPIEL_CHECK_TRUE(follow1.emit_aux_target);
    SPIEL_CHECK_TRUE(pending.active);
    SPIEL_CHECK_EQ(pending.executed_graft_action, kActionSelectGraftPartner0 + 1);

    auto follow2 = AdvancePendingJointAgentOverride(
        &pending, {space_a, space_b}, space_a,
        /*cur_hand_size=*/5, /*cur_intrigue_count=*/1, /*saw_chance_node=*/false);

    SPIEL_CHECK_FALSE(follow2.is_graft_step);
    SPIEL_CHECK_EQ(follow2.forced_action, space_b);
    SPIEL_CHECK_TRUE(follow2.emit_aux_target);
    SPIEL_CHECK_FALSE(pending.active);
  }

  // Subtest (e) Stochastic tree-break guard
  {
    PendingJointAgentOverride pending1;
    pending1.active = true;
    pending1.root_uid = 0x111ULL;
    pending1.root_hand_size = 5;
    pending1.root_intrigue_count = 1;
    pending1.expected_second_action = space_b;
    auto follow1 = AdvancePendingJointAgentOverride(
        &pending1, {space_a, space_b}, space_a,
        /*cur_hand_size=*/5, /*cur_intrigue_count=*/1, /*saw_chance_node=*/true);
    SPIEL_CHECK_FALSE(follow1.execute_override);
    SPIEL_CHECK_FALSE(pending1.active);

    PendingJointAgentOverride pending2;
    pending2.active = true;
    pending2.root_uid = 0x222ULL;
    pending2.root_hand_size = 5;
    pending2.root_intrigue_count = 1;
    pending2.expected_second_action = space_b;
    auto follow2 = AdvancePendingJointAgentOverride(
        &pending2, {space_a, space_b}, space_a,
        /*cur_hand_size=*/6, /*cur_intrigue_count=*/1, /*saw_chance_node=*/false);
    SPIEL_CHECK_FALSE(follow2.execute_override);
    SPIEL_CHECK_FALSE(pending2.active);
  }
}

class DeterministicWorldTableState : public State {
 public:
  DeterministicWorldTableState(
      std::shared_ptr<const Game> game,
      std::vector<Action> actions,
      Action challenger_action,
      double base_raw_return,
      std::vector<double> world_diffs)
      : State(game),
        actions_(std::move(actions)),
        challenger_action_(challenger_action),
        base_raw_return_(base_raw_return),
        world_diffs_(std::move(world_diffs)),
        counters_(std::make_shared<std::array<std::atomic<int>, 2048>>()) {
    for (auto& c : *counters_) c.store(0, std::memory_order_relaxed);
  }

  Player CurrentPlayer() const override {
    return phase_ >= 1 ? kTerminalPlayerId : 0;
  }
  std::vector<Action> LegalActions() const override {
    if (phase_ == 0) return actions_;
    return {};
  }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "DeterministicWorldTableState"; }
  bool IsTerminal() const override { return phase_ >= 1; }
  std::vector<double> Returns() const override {
    double u = base_raw_return_;
    if (selected_ == challenger_action_ && !world_diffs_.empty()) {
      const size_t idx =
          static_cast<size_t>(std::max(0, world_idx_)) % world_diffs_.size();
      u += world_diffs_[idx];
    }
    return {u, -u, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<DeterministicWorldTableState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    if (phase_ == 0) {
      selected_ = action;
      if (action >= 0 && action < 2048) {
        world_idx_ = (*counters_)[action].fetch_add(1, std::memory_order_relaxed);
      }
      phase_ = 1;
    }
  }

 private:
  std::vector<Action> actions_;
  Action challenger_action_;
  double base_raw_return_;
  std::vector<double> world_diffs_;
  std::shared_ptr<std::array<std::atomic<int>, 2048>> counters_;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
  int world_idx_ = 0;
};

class BuyMenuPriorEvaluator : public BatchedNNEvaluator {
 public:
  explicit BuyMenuPriorEvaluator(ActionsAndProbs prior)
      : BatchedNNEvaluator(nullptr, 10.0f), prior_(std::move(prior)) {}
  ActionsAndProbs Prior(const State&) override { return prior_; }

 private:
  ActionsAndProbs prior_;
};

void WideRolloutAndSessionFixesTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};

  // 1. B4: Single-world flip rejection + finite Empirical-Bayes t-stat in wide search
  {
    const std::vector<Action> actions = {10, 11};
    std::vector<double> single_flip_12(12, 0.0);
    single_flip_12[0] = 2.4;  // mean_d = 0.20 > 0.15, sample t = 1.0, pos_count = 1
    DeterministicWorldTableState s_flip_paired(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.50,
        single_flip_12);
    const auto res_flip_paired = PairedPriorSortedRolloutSearchDecision(
        s_flip_paired, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        actions, /*rollouts_per_action=*/12, /*min_override_margin=*/0.15,
        /*min_t_stat=*/1.0, /*decision_seed=*/42);
    SPIEL_CHECK_FALSE(res_flip_paired.overridden);
    SPIEL_CHECK_EQ(res_flip_paired.action, 10);

    // Same single-world flip in SuccessiveHalvingRolloutSearchDecision (K=2, ref=8 -> 6+6=12)
    std::vector<double> single_flip_12_sh(12, 0.0);
    single_flip_12_sh[0] = 2.4;  // Stage 1 mean_d = +0.40, pooled mean_d = +0.20, pos_count = 1
    DeterministicWorldTableState s_flip_sh(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.50,
        single_flip_12_sh);
    const auto res_flip_sh = SuccessiveHalvingRolloutSearchDecision(
        s_flip_sh, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42);
    SPIEL_CHECK_FALSE(res_flip_sh.overridden);
    SPIEL_CHECK_EQ(res_flip_sh.action, 10);

    // Zero sample variance at N=8, mean_d=0.30 -> se_eb = 0.20 / 8 = 0.025 -> t_stat = 12.0 (not 100.0!)
    std::vector<double> const_diff_8(8, 0.30);
    DeterministicWorldTableState s_eb_pass(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.50,
        const_diff_8);
    const auto res_eb_pass = PairedPriorSortedRolloutSearchDecision(
        s_eb_pass, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        actions, /*rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*min_t_stat=*/11.5, /*decision_seed=*/42);
    SPIEL_CHECK_TRUE(res_eb_pass.overridden);
    SPIEL_CHECK_EQ(res_eb_pass.action, 11);

    DeterministicWorldTableState s_eb_reject(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.50,
        const_diff_8);
    const auto res_eb_reject = PairedPriorSortedRolloutSearchDecision(
        s_eb_reject, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        actions, /*rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*min_t_stat=*/12.5, /*decision_seed=*/42);
    SPIEL_CHECK_FALSE(res_eb_reject.overridden);
    SPIEL_CHECK_EQ(res_eb_reject.action, 10);
  }

  // 2. B3: Ceiling-aware margin near +2.25 in PairedPriorSorted & SuccessiveHalving
  {
    const std::vector<Action> actions = {10, 11};
    // q_raw = 2.15, q_cand = 2.25 -> diff = +0.10 (< 0.15 raw margin, > 0.045 ceiling-aware margin)
    std::vector<double> endgame_diffs(24, 0.10);

    SHStage2Config raw_margin_15_cfg;
    raw_margin_15_cfg.min_override_margin = 0.15;

    DeterministicWorldTableState s_locked(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/2.15,
        endgame_diffs);
    const auto res_locked = SuccessiveHalvingRolloutSearchDecision(
        s_locked, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/false, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
        /*ceiling_aware_margin=*/false, /*macro_cfg=*/{},
        /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
        /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
        /*rescue_optional_abilities=*/false, raw_margin_15_cfg);
    SPIEL_CHECK_FALSE(res_locked.overridden);

    DeterministicWorldTableState s_unlocked(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/2.15,
        endgame_diffs);
    const auto res_unlocked = SuccessiveHalvingRolloutSearchDecision(
        s_unlocked, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/false, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
        /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
        /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
        /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
        /*rescue_optional_abilities=*/false, raw_margin_15_cfg);
    SPIEL_CHECK_TRUE(res_unlocked.overridden);
    SPIEL_CHECK_EQ(res_unlocked.action, 11);
  }

  // 3. B5: K == 2 unbiased_stage2_gate rejects Stage-1 fluke and confirms genuine Stage-2 win
  {
    const std::vector<Action> actions = {10, 11};
    // K=2, ref=8 -> total_budget=24, r_stage1 = 6, r_stage2 = 6.
    // Stage 1 (0..5) has +1.00 fluke; Stage 2 (6..11) has +0.05 (< 0.15 margin).
    std::vector<double> stage1_fluke(12, 0.05);
    for (int i = 0; i < 6; ++i) stage1_fluke[i] = 1.00;
    SHStage2Config margin_15_cfg;
    margin_15_cfg.min_override_margin = 0.15;

    DeterministicWorldTableState s_pooled(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.20,
        stage1_fluke);
    const auto res_pooled = SuccessiveHalvingRolloutSearchDecision(
        s_pooled, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/false, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
        /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
        /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
        /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
        /*rescue_optional_abilities=*/false, margin_15_cfg);
    SPIEL_CHECK_TRUE(res_pooled.overridden);

    DeterministicWorldTableState s_unbiased(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.20,
        stage1_fluke);
    const auto res_unbiased = SuccessiveHalvingRolloutSearchDecision(
        s_unbiased, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
        /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
        /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
        /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
        /*rescue_optional_abilities=*/false, margin_15_cfg);
    SPIEL_CHECK_FALSE(res_unbiased.overridden);
    SPIEL_CHECK_EQ(res_unbiased.action, 10);

    // Genuine Stage 2 win (+0.30 across all 12 worlds) passes unbiased_stage2_gate
    std::vector<double> genuine_win(12, 0.30);
    DeterministicWorldTableState s_genuine(
        game, actions, /*challenger_action=*/11, /*base_raw_return=*/0.20,
        genuine_win);
    const auto res_genuine = SuccessiveHalvingRolloutSearchDecision(
        s_genuine, /*search_player=*/0, /*turn_tree=*/nullptr, evaluators,
        /*reference_rollouts_per_action=*/8, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true);
    SPIEL_CHECK_TRUE(res_genuine.overridden);
    SPIEL_CHECK_EQ(res_genuine.action, 11);
  }

  // 4. B8: SelectOrderedCandidatesAndPriors & SuccessiveHalving include Tech/Tleilaxu buys, exclude Skips
  {
    const std::vector<Action> buy_legals = {
        kActionEndTurn,
        kActionBuyImperiumRow0 + 0,
        kActionBuyImperiumRow0 + 1,
        kActionBuyImperiumRow0 + 2,
        kActionBuyImperiumRow0 + 3,
        kActionBuyImperiumRow0 + 4,
        kActionTechAcquire0,
        kActionTechAcquireSkip,
        kActionTleilaxuAcquire0,
        kActionTleilaxuAcquire0 + 1,
        kActionTleilaxuAcquireSkip,
        kActionIntrigueChoiceTech0,
        kActionIntrigueChoiceTechSkip,
        kActionTechAcquireWithSolari0,
        kActionTechAcquireWithSolariSkip};
    ActionsAndProbs buy_prior = {
        {kActionEndTurn, 0.30},
        {kActionBuyImperiumRow0 + 0, 0.20},
        {kActionBuyImperiumRow0 + 1, 0.15},
        {kActionBuyImperiumRow0 + 2, 0.15},
        {kActionBuyImperiumRow0 + 3, 0.10},
        {kActionBuyImperiumRow0 + 4, 0.02},
        {kActionTechAcquire0, 0.01},
        {kActionTechAcquireSkip, 0.01},
        {kActionTleilaxuAcquire0, 0.01},
        {kActionTleilaxuAcquire0 + 1, 0.01},
        {kActionTleilaxuAcquireSkip, 0.01},
        {kActionIntrigueChoiceTech0, 0.01},
        {kActionIntrigueChoiceTechSkip, 0.01},
        {kActionTechAcquireWithSolari0, 0.005},
        {kActionTechAcquireWithSolariSkip, 0.005}};

    auto [cands_top5_only, priors_top5_only] =
        SelectOrderedCandidatesAndPriors(buy_prior, buy_legals, /*fixed_top_k=*/5,
                                         /*all_buy_candidates=*/false);
    SPIEL_CHECK_EQ(cands_top5_only.size(), 5);

    auto [cands_all_buys, priors_all_buys] =
        SelectOrderedCandidatesAndPriors(buy_prior, buy_legals, /*fixed_top_k=*/5,
                                         /*all_buy_candidates=*/true);
    auto has_act = [&](Action a) {
      return std::find(cands_all_buys.begin(), cands_all_buys.end(), a) !=
             cands_all_buys.end();
    };
    SPIEL_CHECK_TRUE(has_act(kActionBuyImperiumRow0 + 4));
    SPIEL_CHECK_TRUE(has_act(kActionTechAcquire0));
    SPIEL_CHECK_TRUE(has_act(kActionTleilaxuAcquire0 + 1));
    SPIEL_CHECK_TRUE(has_act(kActionIntrigueChoiceTech0));
    SPIEL_CHECK_TRUE(has_act(kActionTechAcquireWithSolari0));
    // Skips and Reclaimed Forces (90) must NOT be pulled in as buy candidates
    SPIEL_CHECK_FALSE(has_act(kActionTechAcquireSkip));
    SPIEL_CHECK_FALSE(has_act(kActionTleilaxuAcquire0));
    SPIEL_CHECK_FALSE(has_act(kActionTleilaxuAcquireSkip));
    SPIEL_CHECK_FALSE(has_act(kActionIntrigueChoiceTechSkip));
    SPIEL_CHECK_FALSE(has_act(kActionTechAcquireWithSolariSkip));

    // Also verify SuccessiveHalvingRolloutSearchDecision evaluates a low-prior Tech buy winner
    DeterministicWorldTableState s_tech_buy(
        game, buy_legals, /*challenger_action=*/kActionTechAcquireWithSolari0,
        /*base_raw_return=*/0.10, std::vector<double>(32, 1.00));
    std::vector<std::shared_ptr<BatchedNNEvaluator>> buy_evals = {
        std::make_shared<BuyMenuPriorEvaluator>(buy_prior)};
    const auto res_tech_buy = SuccessiveHalvingRolloutSearchDecision(
        s_tech_buy, /*search_player=*/0, /*turn_tree=*/nullptr, buy_evals,
        /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
        /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/5,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/true);
    SPIEL_CHECK_TRUE(res_tech_buy.overridden);
    SPIEL_CHECK_EQ(res_tech_buy.action, kActionTechAcquireWithSolari0);
  }

  // 5. B0 + B6: DuneAdaptiveRolloutSession Superhuman profile, KL policy output, and joint_followup_cache policy
  {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0;; ++steps) {
      SPIEL_CHECK_LT(steps, 1000);
      if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
      state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                               : state->LegalActions().front());
    }

    const auto temp_dir = std::filesystem::temp_directory_path() /
        ("dune_playtime_fixes_session_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(temp_dir);
    const int previous_cpu_threads = at::get_num_threads();
    at::set_num_threads(1);
    try {
      const auto checkpoint = (temp_dir / "tiny.pt").string();
      auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
          kLegacyInformationStateSize, /*hidden_dim=*/16,
          kNumDistinctPlayerActions, /*num_blocks=*/1);
      {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model->parameters()) parameter.zero_();
      }
      torch::save(model, checkpoint);
      {
        const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
        std::ofstream metadata(temp_dir / "tiny.json");
        metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
                 << ",\"hidden_dim\":16,\"num_blocks\":1,"
                 << "\"market_appendix_mode\":\"none\","
                 << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
                 << "\"enable_semantic_scorer\":false}\n";
      }

      DuneAdaptiveRolloutSession sh_session(
          checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
          /*reference_rollouts_per_action=*/4, /*leader_rollouts=*/2,
          /*target_batch_size=*/16, /*seed=*/20261110ULL,
          /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
          /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
      sh_session.ApplySessionConfig(DuneSearchSessionConfig::Superhuman());
      SPIEL_CHECK_TRUE(sh_session.superhuman_mode());
      SPIEL_CHECK_TRUE(sh_session.full_search());
      SPIEL_CHECK_FALSE(sh_session.search_v2());
      SPIEL_CHECK_TRUE(sh_session.unbiased_stage2_gate());
      SPIEL_CHECK_TRUE(sh_session.ceiling_aware_margin());
      SPIEL_CHECK_TRUE(sh_session.all_buy_candidates());
      SPIEL_CHECK_TRUE(sh_session.fixed_top5_candidates());
      SPIEL_CHECK_TRUE(sh_session.use_event_keyed_crn());
      SPIEL_CHECK_FLOAT_EQ(sh_session.win_speed_tiebreak_eps(), 0.05);

      sh_session.set_kl_policy_tau(0.25);
      sh_session.set_reserve_ms(0.0);
      const auto sh_res = sh_session.Search(*state, 5000.0);
      sh_session.DiscardPendingAction();
      SPIEL_CHECK_GT(sh_res.simulations_completed, 0);
      SPIEL_CHECK_EQ(sh_res.policy.size(), state->LegalActions().size());
      double kl_sum = 0.0;
      for (const auto& [act, prob] : sh_res.policy) {
        SPIEL_CHECK_GT(prob, 0.0);
        SPIEL_CHECK_TRUE(std::isfinite(prob));
        kl_sum += prob;
      }
      SPIEL_CHECK_LT(std::abs(kl_sum - 1.0), 1e-6);

      // B6: joint_followup_cache hit updates result.policy to one-hot on selected_action
      DuneAdaptiveRolloutSession v2_session(
          checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
          /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
          /*target_batch_size=*/16, /*seed=*/1138,
          /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
          /*max_inflight_worlds=*/4, /*num_evaluators=*/1,
          /*top5_min_budget=*/576, /*all_buy_candidates=*/true,
          /*enable_fp8_trunk=*/false, /*search_v2=*/true);
      auto v2_state = state->Clone();
      const auto r0 = v2_session.Search(*v2_state, 3000.0);
      v2_session.DiscardPendingAction();
      if (r0.diagnostics.selected_action >= kActionSelectAgentCard0 &&
          r0.diagnostics.selected_action < kActionSelectAgentCard0 + kNumImperiumCardIds) {
        v2_state->ApplyAction(r0.diagnostics.selected_action);
        const auto r1 = v2_session.Search(*v2_state, 3000.0);
        v2_session.DiscardPendingAction();
        SPIEL_CHECK_EQ(r1.diagnostics.termination_reason, "joint_followup_cache");
        const auto leg1 = v2_state->LegalActions();
        SPIEL_CHECK_EQ(r1.policy.size(), leg1.size());
        double cache_prob_sum = 0.0;
        for (const auto& [act, prob] : r1.policy) {
          if (act == r1.diagnostics.selected_action) {
            SPIEL_CHECK_FLOAT_EQ(prob, 1.0);
          } else {
            SPIEL_CHECK_FLOAT_EQ(prob, 0.0);
          }
          cache_prob_sum += prob;
        }
        SPIEL_CHECK_FLOAT_EQ(cache_prob_sum, 1.0);
        const bool expected_override =
            (r1.diagnostics.selected_action != r1.diagnostics.raw_reference_action);
        SPIEL_CHECK_EQ(r1.diagnostics.mcts_overrode_raw, expected_override);
        SPIEL_CHECK_EQ(r1.diagnostics.search_accepted, expected_override);
      }
    } catch (...) {
      at::set_num_threads(previous_cpu_threads);
      std::filesystem::remove_all(temp_dir);
      throw;
    }
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
  }

  // 7. PendingJointAgentOverride ceiling-aware follow-up confirmation with win_speed_tiebreak_eps
  {
    PendingJointAgentOverride pending;
    pending.active = true;
    pending.root_uid = 4242ULL;
    pending.stage1_kept_worlds = 16;
    pending.root_hand_size = 5;
    pending.root_intrigue_count = 1;
    pending.chosen_first_action = 100;
    pending.expected_graft_action = kInvalidAction;
    pending.expected_second_action = kActionAgentSpaceConspire + 1;
    pending.chosen_candidate_index = 1;

    JointAgentCandidate alt_cand;
    alt_cand.first_action = 100;
    alt_cand.graft_action = kInvalidAction;
    alt_cand.second_action = kActionAgentSpaceConspire;
    alt_cand.joint_prior = 0.60;

    JointAgentCandidate chosen_cand;
    chosen_cand.first_action = 100;
    chosen_cand.graft_action = kInvalidAction;
    chosen_cand.second_action = kActionAgentSpaceConspire + 1;
    chosen_cand.joint_prior = 0.25;

    pending.joint_candidates = {alt_cand, chosen_cand};
    // Alt wins solo in Round 8 (+2.25 + 2*0.05 = 2.35); Chosen wins solo in Round 7 (+2.25 + 3*0.05 = 2.40).
    // Diff is +0.05 (< flat 0.10 total margin, >= ceiling-aware 0.03 margin).
    pending.per_candidate_rollouts = {
        std::vector<double>(48, 2.35),
        std::vector<double>(48, 2.40),
    };

    PendingJointAgentOverride pending_no_ceil = pending;
    const std::vector<Action> space_legals = {
        kActionAgentSpaceConspire, kActionAgentSpaceConspire + 1};
    auto res_no_ceil = AdvancePendingJointAgentOverride(
        &pending_no_ceil, space_legals, kActionAgentSpaceConspire,
        /*cur_hand_size=*/5, /*cur_intrigue_count=*/1,
        /*saw_chance_node=*/false, /*min_s2_worlds=*/24,
        /*win_speed_tiebreak_eps=*/0.05, /*ceiling_aware_margin=*/false);
    SPIEL_CHECK_TRUE(res_no_ceil.execute_override);
    SPIEL_CHECK_FALSE(res_no_ceil.emit_aux_target);

    auto res_ceil = AdvancePendingJointAgentOverride(
        &pending, space_legals, kActionAgentSpaceConspire,
        /*cur_hand_size=*/5, /*cur_intrigue_count=*/1,
        /*saw_chance_node=*/false, /*min_s2_worlds=*/24,
        /*win_speed_tiebreak_eps=*/0.05, /*ceiling_aware_margin=*/true);
    SPIEL_CHECK_TRUE(res_ceil.execute_override);
    SPIEL_CHECK_TRUE(res_ceil.emit_aux_target);
    SPIEL_CHECK_FLOAT_NEAR(res_ceil.chosen_mean_q - res_ceil.challenger_mean_q, 0.05, 1e-6);
  }

  // 8. Progressive Stage-1 waves under full_clock_stage2 avoid lockstep starvation when r_stage1 over-estimates budget
  {
    const auto actions5 = Actions(5);
    const Action challenger = actions5[1];
    SleepingPayoffState slow_state(
        game, actions5, challenger, /*advantage=*/1.0, /*sleep_ms_per_step=*/2);
    TurnSearchTree tree;
    const auto tight_res = SuccessiveHalvingRolloutSearchDecision(
        slow_state, /*search_player=*/0, &tree, evaluators,
        /*reference_rollouts_per_action=*/400, /*min_override_margin=*/0.15,
        /*decision_seed=*/9911ULL, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/false, /*max_time_ms=*/220.0,
        /*top_k_candidates=*/0, /*max_inflight_worlds=*/64,
        /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/true);
    SPIEL_CHECK_GE(tight_res.stage1_kept_worlds, 2);
    SPIEL_CHECK_NE(tight_res.termination_reason, "stage1_starved");
    SPIEL_CHECK_EQ(tight_res.action, challenger);
    SPIEL_CHECK_TRUE(tight_res.overridden);
  }
}

void EndgamePly2NonClairvoyanceTest(const std::shared_ptr<const Game>& game) {
  auto state_a = game->NewInitialState();
  auto* dune_a = static_cast<DuneImperiumState*>(state_a.get());
  for (int steps = 0; steps < 1000; ++steps) {
    if (!state_a->IsChanceNode() && dune_a->phase() == GamePhase::kAgentTurns &&
        state_a->CurrentPlayer() == 0) {
      break;
    }
    state_a->ApplyAction(state_a->IsChanceNode() ? state_a->ChanceOutcomes().front().first
                                                 : state_a->LegalActions().front());
  }
  dune_a->SetRoundNumberForTesting(7);

  auto state_b = state_a->Clone();
  auto* dune_b = static_cast<DuneImperiumState*>(state_b.get());

  // Opponent 1 holds Ambush (0, combat) in state A vs Windfall (59, plot) in state B
  dune_a->SetPlayerIntrigueHandForTesting(1, {0});
  dune_b->SetPlayerIntrigueHandForTesting(1, {59});

  // Verify that InformationStateString for observer player 0 is bit-for-bit identical!
  SPIEL_CHECK_EQ(state_a->InformationStateString(0), state_b->InformationStateString(0));

  EndgamePly2Config ply2_cfg;
  ply2_cfg.enabled = true;
  ply2_cfg.stage2_only = false;
  ply2_cfg.min_round = 6;
  ply2_cfg.inner_worlds = 2;
  ply2_cfg.margin = 0.05;
  ply2_cfg.max_top1_prior = 0.99;
  ply2_cfg.min_top2_prior = 0.01;

  auto evaluator = std::make_shared<FixedPriorEvaluator>();

  const uint64_t test_seed = 0x12345678ULL;
  auto traj_a = SimulateRolloutWithTurnTrajectory(
      state_a.get(), 0, evaluator.get(), test_seed,
      SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential,
      /*sample_opponent_leader_draft=*/false, /*deadline=*/nullptr,
      /*out_steps=*/nullptr, /*out_nn_evals=*/nullptr,
      /*center_4seat_leaf_values=*/false, /*win_speed_tiebreak_eps=*/0.0,
      &ply2_cfg);

  auto traj_b = SimulateRolloutWithTurnTrajectory(
      state_b.get(), 0, evaluator.get(), test_seed,
      SearchTruncationMode::kTerminal, SearchRolloutCrnMode::kSequential,
      /*sample_opponent_leader_draft=*/false, /*deadline=*/nullptr,
      /*out_steps=*/nullptr, /*out_nn_evals=*/nullptr,
      /*center_4seat_leaf_values=*/false, /*win_speed_tiebreak_eps=*/0.0,
      &ply2_cfg);

  SPIEL_CHECK_EQ(traj_a.intra_turn_actions, traj_b.intra_turn_actions);
  SPIEL_CHECK_FLOAT_NEAR(traj_a.terminal_utility, traj_b.terminal_utility, 1e-9);
}

class AgentCardPriorEvaluator : public BatchedNNEvaluator {
 public:
  explicit AgentCardPriorEvaluator() : BatchedNNEvaluator(nullptr, 10.0f) {}
  ActionsAndProbs Prior(const State& state) override {
    ActionsAndProbs prior;
    auto legals = state.LegalActions();
    for (size_t i = 0; i < legals.size(); ++i) {
      Action a = legals[i];
      if (IsSelectAgentCardAction(a)) {
        prior.push_back({a, 0.8 - 0.01 * i});
      } else if (IsBoardSpaceAction(a)) {
        prior.push_back({a, 0.5 - 0.01 * i});
      } else {
        prior.push_back({a, 0.01});
      }
    }
    double sum = 0.0;
    for (auto& ap : prior) sum += ap.second;
    if (sum > 0.0) {
      for (auto& ap : prior) ap.second /= sum;
    }
    return prior;
  }
};

void MacroSpaceCandidateExpansionTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0; steps < 1000; ++steps) {
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
        state->CurrentPlayer() == 0) {
      break;
    }
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }
  dune->SetRoundNumberForTesting(6);

  auto legals = state->LegalActions();
  bool has_card_play = std::any_of(legals.begin(), legals.end(), [](Action a) {
    return IsSelectAgentCardAction(a);
  });
  SPIEL_CHECK_TRUE(has_card_play);

  MacroSpaceConfig macro_cfg;
  macro_cfg.enabled = true;
  macro_cfg.min_round = 1;

  auto evaluator = std::make_shared<AgentCardPriorEvaluator>();
  std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {evaluator};

  TurnSearchTree tree;
  auto res = SuccessiveHalvingRolloutSearchDecision(
      *state, 0, &tree, evaluators,
      /*reference_rollouts_per_action=*/4, /*min_override_margin=*/0.15,
      /*decision_seed=*/42ULL, SearchRolloutCrnMode::kSequential,
      /*unbiased_stage2_gate=*/false, /*max_time_ms=*/-1.0,
      /*fixed_top_k=*/0, /*max_inflight_worlds=*/4,
      /*use_bounded_pool_when_unclocked=*/false,
      /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
      /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
      /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
      /*ceiling_aware_margin=*/true,
      macro_cfg);

  SPIEL_CHECK_NE(res.chosen_second_action, kInvalidAction);
  SPIEL_CHECK_TRUE(IsBoardSpaceAction(res.chosen_second_action));

  SPIEL_CHECK_TRUE(tree.current_node() != nullptr);
  auto it = tree.current_node()->children.find(res.action);
  SPIEL_CHECK_TRUE(it != tree.current_node()->children.end());
  SPIEL_CHECK_GE(it->second->visits, 1);
  bool has_space_child = false;
  for (const auto& [child_act, child_node] : it->second->children) {
    if (IsBoardSpaceAction(child_act)) {
      has_space_child = true;
      break;
    }
  }
  SPIEL_CHECK_TRUE(has_space_child);
}

class ControlledMacroPriorEvaluator : public BatchedNNEvaluator {
 public:
  ControlledMacroPriorEvaluator(
      std::unordered_map<Action, double> root_weights,
      std::unordered_map<Action, std::unordered_map<Action, double>>
          per_card_space_weights)
      : BatchedNNEvaluator(nullptr, 10.0f),
        root_weights_(std::move(root_weights)),
        per_card_space_weights_(std::move(per_card_space_weights)) {}

  ActionsAndProbs Prior(const State& state) override {
    const auto legals = state.LegalActions();
    if (legals.empty()) return {};

    const bool is_space_step =
        std::all_of(legals.begin(), legals.end(), IsBoardSpaceAction);
    const std::unordered_map<Action, double>* weight_map = &root_weights_;
    if (is_space_step) {
      const auto& hist = state.History();
      for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
        if (IsSelectAgentCardAction(*it)) {
          auto card_it = per_card_space_weights_.find(*it);
          if (card_it != per_card_space_weights_.end()) {
            weight_map = &card_it->second;
          }
          break;
        }
      }
    }

    ActionsAndProbs prior;
    prior.reserve(legals.size());
    double sum = 0.0;
    for (Action a : legals) {
      double w = 1e-9;
      auto wit = weight_map->find(a);
      if (wit != weight_map->end()) {
        w = std::max(0.0, wit->second);
      }
      prior.push_back({a, w});
      sum += w;
    }
    if (sum > 0.0) {
      for (auto& ap : prior) ap.second /= sum;
    } else {
      const double u = 1.0 / static_cast<double>(legals.size());
      for (auto& ap : prior) ap.second = u;
    }
    return prior;
  }

 private:
  std::unordered_map<Action, double> root_weights_;
  std::unordered_map<Action, std::unordered_map<Action, double>>
      per_card_space_weights_;
};

void MacroSpaceCollisionAndBackupDelayExpansionTest(
    const std::shared_ptr<const Game>& game) {
  auto make_r3_state = [&](int agents_available) {
    auto s = game->NewInitialState();
    auto* d = static_cast<DuneImperiumState*>(s.get());
    for (int steps = 0; steps < 1000; ++steps) {
      if (!s->IsChanceNode() && d->phase() == GamePhase::kAgentTurns &&
          s->CurrentPlayer() == 0) {
        break;
      }
      s->ApplyAction(s->IsChanceNode() ? s->ChanceOutcomes().front().first
                                       : s->LegalActions().front());
    }
    d->SetRoundNumberForTesting(3);
    d->SetCurrentPlayerForTesting(0);
    d->SetPlayerAgentsRemainingForTesting(0, agents_available);
    d->SetPlayerSolariForTesting(0, 8);
    d->SetPlayerSpiceForTesting(0, 4);
    d->SetPlayerWaterForTesting(0, 2);
    d->SetPlayerHandForTesting(
        0, {kCardSignetRing, kCardFoldspace, kCardDiplomacy});
    return s;
  };

  const Action act_sr = kActionSelectAgentCard0 + kCardSignetRing;
  const Action act_fs = kActionSelectAgentCard0 + kCardFoldspace;
  const Action act_dip = kActionSelectAgentCard0 + kCardDiplomacy;

  // Case A1: Standard collision (Signet Ring -> Swordmaster, Foldspace greedy
  // is Swordmaster with alt PlaceAgent[Foldspace] = 0.39). With agents == 1,
  // backup-delay Card 0 expansion is disabled so only Foldspace alt expands.
  {
    auto state = make_r3_state(/*agents_available=*/1);
    auto* dune = static_cast<const DuneImperiumState*>(state.get());
    std::unordered_map<Action, double> sr_w = {
        {kActionAgentSpaceSwordmaster, 0.90},
        {kActionAgentSpaceArrakeen, 0.04},
        {kActionAgentSpaceHighCouncil, 0.03},
        {kActionAgentSpaceMentat, 0.03},
    };
    std::unordered_map<Action, double> fs_w = {
        {kActionAgentSpaceSwordmaster, 0.60},
        {kActionAgentSpaceFoldspace, 0.39},
        {kActionAgentSpaceArrakeen, 0.01},
    };
    std::unordered_map<Action, double> dip_w = {
        {kActionAgentSpaceConspire, 0.92},
        {kActionAgentSpaceWealth, 0.08},
    };
    ControlledMacroPriorEvaluator eval(
        {{act_sr, 0.70}, {act_fs, 0.20}, {act_dip, 0.10}},
        {{act_sr, sr_w}, {act_fs, fs_w}, {act_dip, dip_w}});

    MacroSpaceConfig cfg;
    cfg.enabled = true;
    cfg.min_round = 1;
    cfg.collision_only = true;

    std::vector<Action> ordered = {act_sr, act_fs, act_dip};
    std::vector<double> priors = {0.70, 0.20, 0.10};
    std::vector<Action> grafts(3, kInvalidAction);
    std::vector<Action> seconds(3, kInvalidAction);
    ExpandMacroSpaceCandidates(*state, dune, 0, &eval, cfg, ordered, priors,
                               grafts, seconds);

    SPIEL_CHECK_EQ(ordered.size(), 4u);
    SPIEL_CHECK_EQ(ordered[1], act_fs);
    SPIEL_CHECK_EQ(seconds[1], kActionAgentSpaceSwordmaster);
    SPIEL_CHECK_EQ(ordered[3], act_fs);
    SPIEL_CHECK_EQ(seconds[3], kActionAgentSpaceFoldspace);
  }

  // Case A2: Softmax-collapsed collision on Turn 1 (agents == 2 vs agents == 1).
  // Even when alt raw space prob is only 0.02, p_cond >= 0.35 expands with
  // agents_available >= 2, and does NOT expand with agents_available == 1.
  {
    std::unordered_map<Action, double> sr_w = {
        {kActionAgentSpaceSwordmaster, 0.99},
    };
    std::unordered_map<Action, double> fs_w = {
        {kActionAgentSpaceSwordmaster, 0.96},
        {kActionAgentSpaceFoldspace, 0.02},
        {kActionAgentSpaceArrakeen, 0.01},
        {kActionAgentSpaceHighCouncil, 0.005},
    };
    std::unordered_map<Action, double> dip_w = {
        {kActionAgentSpaceConspire, 0.95},
        {kActionAgentSpaceWealth, 0.02},
    };
    ControlledMacroPriorEvaluator eval(
        {{act_sr, 0.75}, {act_fs, 0.20}, {act_dip, 0.05}},
        {{act_sr, sr_w}, {act_fs, fs_w}, {act_dip, dip_w}});

    MacroSpaceConfig cfg;
    cfg.enabled = true;
    cfg.min_round = 1;
    cfg.collision_only = true;

    {
      auto state2 = make_r3_state(/*agents_available=*/2);
      auto* dune2 = static_cast<const DuneImperiumState*>(state2.get());
      std::vector<Action> ordered = {act_sr, act_fs, act_dip};
      std::vector<double> priors = {0.75, 0.20, 0.05};
      std::vector<Action> grafts(3, kInvalidAction);
      std::vector<Action> seconds(3, kInvalidAction);
      ExpandMacroSpaceCandidates(*state2, dune2, 0, &eval, cfg, ordered, priors,
                                 grafts, seconds);
      SPIEL_CHECK_EQ(ordered.size(), 4u);
      SPIEL_CHECK_EQ(ordered[3], act_fs);
      SPIEL_CHECK_EQ(seconds[3], kActionAgentSpaceFoldspace);
    }
    {
      auto state1 = make_r3_state(/*agents_available=*/1);
      auto* dune1 = static_cast<const DuneImperiumState*>(state1.get());
      std::vector<Action> ordered = {act_sr, act_fs, act_dip};
      std::vector<double> priors = {0.75, 0.20, 0.05};
      std::vector<Action> grafts(3, kInvalidAction);
      std::vector<Action> seconds(3, kInvalidAction);
      ExpandMacroSpaceCandidates(*state1, dune1, 0, &eval, cfg, ordered, priors,
                                 grafts, seconds);
      SPIEL_CHECK_EQ(ordered.size(), 3u);
    }
  }

  // Case B: No collision + low alt (< 0.20) adds 0 extra arms in collision_only;
  // strong alt (>= 0.20, joint >= 0.03) expands without collision.
  // Also verifies non-space root actions (e.g. kActionReveal) do not consume
  // the 3-agent-card check quota, and Card 0 having l_space.size() == 1 still
  // records claimed_spaces to trigger collision detection for Card 1.
  {
    auto state = make_r3_state(/*agents_available=*/1);
    auto* dune = static_cast<const DuneImperiumState*>(state.get());
    std::unordered_map<Action, double> sr_w = {
        {kActionAgentSpaceSwordmaster, 0.95},
        {kActionAgentSpaceArrakeen, 0.02},
        {kActionAgentSpaceCarthag, 0.02},
        {kActionAgentSpaceHighCouncil, 0.01},
    };
    std::unordered_map<Action, double> dip_w = {
        {kActionAgentSpaceConspire, 0.95},
        {kActionAgentSpaceWealth, 0.03},
        {kActionAgentSpaceSecrets, 0.02},
    };
    std::unordered_map<Action, double> fs_w = {
        {kActionAgentSpaceFoldspace, 0.70},
        {kActionAgentSpaceArrakeen, 0.25},
    };
    ControlledMacroPriorEvaluator eval_no_coll(
        {{kActionReveal, 0.01}, {act_sr, 0.70}, {act_dip, 0.29}},
        {{act_sr, sr_w}, {act_dip, dip_w}});
    MacroSpaceConfig cfg;
    cfg.enabled = true;
    cfg.min_round = 1;
    cfg.collision_only = true;
    {
      std::vector<Action> ordered = {kActionReveal, act_sr, act_dip};
      std::vector<double> priors = {0.01, 0.70, 0.29};
      std::vector<Action> grafts(3, kInvalidAction);
      std::vector<Action> seconds(3, kInvalidAction);
      ExpandMacroSpaceCandidates(*state, dune, 0, &eval_no_coll, cfg, ordered,
                                 priors, grafts, seconds);
      SPIEL_CHECK_EQ(ordered.size(), 3u);
    }

    // Card 0 behind non-space action still allows Card 1 and Card 2 (3 cards total).
    // Give fs_w strong non-greedy alt (Arrakeen = 0.25 -> joint 0.20 * 0.25 = 0.05).
    ControlledMacroPriorEvaluator eval_skip_nonspace(
        {{kActionReveal, 0.01}, {act_sr, 0.60}, {act_dip, 0.19}, {act_fs, 0.20}},
        {{act_sr, sr_w}, {act_dip, dip_w}, {act_fs, fs_w}});
    {
      std::vector<Action> ordered = {kActionReveal, act_sr, act_dip, act_fs};
      std::vector<double> priors = {0.01, 0.60, 0.19, 0.20};
      std::vector<Action> grafts(4, kInvalidAction);
      std::vector<Action> seconds(4, kInvalidAction);
      ExpandMacroSpaceCandidates(*state, dune, 0, &eval_skip_nonspace, cfg,
                                 ordered, priors, grafts, seconds);
      SPIEL_CHECK_EQ(ordered.size(), 5u);
      SPIEL_CHECK_EQ(ordered[4], act_fs);
      SPIEL_CHECK_EQ(seconds[4], kActionAgentSpaceArrakeen);
    }

    // Single legal space on Card 0 (occupy all other spaces reachable by Dagger
    // except Swordmaster) still registers Swordmaster in claimed_spaces.
    auto single_state = game->NewInitialState();
    auto* sdune = static_cast<DuneImperiumState*>(single_state.get());
    for (int steps = 0; steps < 1000; ++steps) {
      if (!single_state->IsChanceNode() && sdune->phase() == GamePhase::kAgentTurns &&
          single_state->CurrentPlayer() == 0) {
        break;
      }
      single_state->ApplyAction(single_state->IsChanceNode()
                                    ? single_state->ChanceOutcomes().front().first
                                    : single_state->LegalActions().front());
    }
    sdune->SetRoundNumberForTesting(3);
    sdune->SetCurrentPlayerForTesting(0);
    sdune->SetPlayerAgentsRemainingForTesting(0, 1);
    sdune->SetPlayerSolariForTesting(0, 8);
    sdune->SetPlayerHandForTesting(0, {kCardDagger, kCardFoldspace});
    const Action act_dagger = kActionSelectAgentCard0 + kCardDagger;
    {
      auto probe = single_state->Clone();
      probe->ApplyAction(act_dagger);
      for (Action sp : probe->LegalActions()) {
        if (IsBoardSpaceAction(sp) && sp != kActionAgentSpaceSwordmaster) {
          sdune->SetAgentSpaceOwnerForTesting(
              static_cast<int>(sp - kActionAgentSpaceConspire), 1);
        }
      }
    }
    ControlledMacroPriorEvaluator eval_single(
        {{act_dagger, 0.70}, {act_fs, 0.30}},
        {{act_fs,
          {{kActionAgentSpaceSwordmaster, 0.75},
           {kActionAgentSpaceFoldspace, 0.15},
           {kActionAgentSpaceArrakeen, 0.05}}}});
    std::vector<Action> ordered = {act_dagger, act_fs};
    std::vector<double> priors = {0.70, 0.30};
    std::vector<Action> grafts(2, kInvalidAction);
    std::vector<Action> seconds(2, kInvalidAction);
    ExpandMacroSpaceCandidates(*single_state, sdune, 0, &eval_single, cfg,
                               ordered, priors, grafts, seconds);
    SPIEL_CHECK_EQ(seconds[0], kActionAgentSpaceSwordmaster);
    SPIEL_CHECK_EQ(ordered.size(), 3u);
    SPIEL_CHECK_EQ(ordered[2], act_fs);
    SPIEL_CHECK_EQ(seconds[2], kActionAgentSpaceFoldspace);
  }

  // Case C: Backup-delay Card 0 expansion when agents_available == 2 and a
  // lower-prior card shares Card 0's greedy space (Swordmaster), clamping
  // candidate_priors[0] from 0.96 -> 0.90.
  {
    auto state = make_r3_state(/*agents_available=*/2);
    auto* dune = static_cast<const DuneImperiumState*>(state.get());
    std::unordered_map<Action, double> sr_w = {
        {kActionAgentSpaceSwordmaster, 0.98},
        {kActionAgentSpaceArrakeen, 0.015},
        {kActionAgentSpaceHighCouncil, 0.002},
    };
    std::unordered_map<Action, double> fs_w = {
        {kActionAgentSpaceSwordmaster, 0.98},
        {kActionAgentSpaceFoldspace, 0.005},
        {kActionAgentSpaceArrakeen, 0.005},
        {kActionAgentSpaceHighCouncil, 0.005},
        {kActionAgentSpaceCarthag, 0.005},
    };
    ControlledMacroPriorEvaluator eval(
        {{act_sr, 0.96}, {act_fs, 0.04}},
        {{act_sr, sr_w}, {act_fs, fs_w}});
    MacroSpaceConfig cfg;
    cfg.enabled = true;
    cfg.min_round = 1;
    cfg.collision_only = true;

    std::vector<Action> ordered = {act_sr, act_fs};
    std::vector<double> priors = {0.96, 0.04};
    std::vector<Action> grafts(2, kInvalidAction);
    std::vector<Action> seconds(2, kInvalidAction);
    ExpandMacroSpaceCandidates(*state, dune, 0, &eval, cfg, ordered, priors,
                               grafts, seconds);

    SPIEL_CHECK_EQ(ordered.size(), 3u);
    SPIEL_CHECK_EQ(ordered[2], act_sr);
    SPIEL_CHECK_EQ(seconds[2], kActionAgentSpaceArrakeen);
    SPIEL_CHECK_FLOAT_NEAR(priors[0], 0.90, 1e-9);
  }
}

void PopulateDiagnosticsAndV1MacroFollowupCacheTest(
    const std::shared_ptr<const Game>& game) {
  // 1. Duplicate root action diagnostics pick max visits (breaking ties by max Q)
  // regardless of candidate order in CompoundSearchDecisionResult.
  {
    const Action a0 = 10;
    const Action a1 = 11;
    const Action a2 = 12;
    const std::vector<Action> legal = {a0, a1, a2};
    auto check_diag_order = [&](bool stage2_last) {
      DuneSearchResult res;
      res.diagnostics.actions = legal;
      res.diagnostics.visit_counts.assign(legal.size(), 0);
      res.diagnostics.q_values.assign(legal.size(), 0.0);

      CompoundSearchDecisionResult c_res;
      c_res.candidate_utilities = {
          {a0, 0.10},
          stage2_last ? std::pair<Action, double>{a1, 0.05}
                      : std::pair<Action, double>{a1, 0.45},
          {a2, -0.20},
          stage2_last ? std::pair<Action, double>{a1, 0.45}
                      : std::pair<Action, double>{a1, 0.05},
      };
      c_res.candidate_rollout_utilities = {
          {a0, std::vector<double>(32, 0.10)},
          stage2_last ? std::pair<Action, std::vector<double>>{a1, std::vector<double>(8, 0.05)}
                      : std::pair<Action, std::vector<double>>{a1, std::vector<double>(32, 0.45)},
          {a2, std::vector<double>(8, -0.20)},
          stage2_last ? std::pair<Action, std::vector<double>>{a1, std::vector<double>(32, 0.45)}
                      : std::pair<Action, std::vector<double>>{a1, std::vector<double>(8, 0.05)},
      };
      dune_search_session_internal::PopulateCandidateDiagnosticsByAction(
          res, legal, c_res);
      SPIEL_CHECK_EQ(res.diagnostics.visit_counts[1], 32);
      SPIEL_CHECK_FLOAT_NEAR(res.diagnostics.q_values[1], 0.45, 1e-9);
    };
    check_diag_order(/*stage2_last=*/true);
    check_diag_order(/*stage2_last=*/false);
  }

  // 2. End-to-end DuneAdaptiveRolloutSession test: config roundtrip,
  // non-greedy Step-2 macro_followup_cache hit, preview survival, reset invalidation,
  // and greedy-space non-caching.
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_v1_macro_cache_test_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    auto write_tiny_ckpt = [&](const std::string& name, float sw_bias, float wealth_bias) {
      const auto ckpt_path = (temp_dir / (name + ".pt")).string();
      auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
          kLegacyInformationStateSize, /*hidden_dim=*/16,
          kNumDistinctPlayerActions, /*num_blocks=*/1);
      {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model->parameters()) parameter.zero_();
        auto p_bias = model->policy_head->bias;
        p_bias[kActionSelectAgentCard0 + kCardFoldspace] = 8.0f;
        p_bias[kActionAgentSpaceSwordmaster] = sw_bias;
        p_bias[kActionAgentSpaceWealth] = wealth_bias;
        p_bias[kActionAgentRewardInfluenceEmperor] = 5.0f;
        p_bias[kActionEndTurn] = 5.0f;
        p_bias[kActionReveal] = 5.0f;
        p_bias[kActionAgentPass] = 5.0f;
        p_bias[kActionCombatCommit0] = 5.0f;
      }
      torch::save(model, ckpt_path);
      {
        const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
        std::ofstream metadata(temp_dir / (name + ".json"));
        metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
                 << ",\"hidden_dim\":16,\"num_blocks\":1,"
                 << "\"market_appendix_mode\":\"none\","
                 << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
                 << "\"enable_semantic_scorer\":false}\n";
      }
      return ckpt_path;
    };

    auto make_r10_state = [&]() {
      auto state = game->NewInitialState();
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      for (int steps = 0; steps < 1000; ++steps) {
        if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
            state->CurrentPlayer() == 0) {
          break;
        }
        state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                                 : state->LegalActions().front());
      }
      dune->SetRoundNumberForTesting(10);
      dune->SetCurrentPlayerForTesting(0);
      dune->SetFirstPlayerForTesting(0);
      dune->SetPlayerAgentsRemainingForTesting(0, 1);
      dune->SetPlayerVpForTesting(0, 9);
      dune->SetPlayerSolariForTesting(0, 8);
      dune->SetPlayerSpiceForTesting(0, 0);
      dune->SetPlayerWaterForTesting(0, 0);
      dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 1);
      dune->SetPlayerTroopsInGarrisonForTesting(0, 0);
      dune->SetPlayerDreadnoughtsInGarrisonForTesting(0, 0);
      dune->SetPlayerTroopsInCombatForTesting(0, 0);
      dune->SetPlayerDreadnoughtsInCombatForTesting(0, 0);
      dune->SetPlayerIntrigueHandForTesting(0, {});
      dune->SetPlayerHandForTesting(0, {kCardFoldspace, kCardConvincingArgument});
      dune->SetPlayerDrawDeckForTesting(
          0, {kCardConvincingArgument, kCardConvincingArgument});
      for (int slot = 0; slot < 5; ++slot) {
        dune->SetImperiumRowCardForTesting(slot, kCardDagger);
      }
      for (int opp = 1; opp < 4; ++opp) {
        dune->SetPlayerVpForTesting(opp, 9);
        dune->SetPlayerSpiceForTesting(opp, 20);
        dune->SetPlayerSolariForTesting(opp, 0);
        dune->SetPlayerWaterForTesting(opp, 0);
        dune->SetPlayerAgentsRemainingForTesting(opp, 0);
        dune->SetPlayerRevealedForTesting(opp, true);
        dune->SetRevealDoneForTesting(opp, true);
        dune->SetPlayerHandForTesting(opp, {});
        dune->SetPlayerDrawDeckForTesting(opp, {});
        dune->SetPlayerIntrigueHandForTesting(opp, {});
        dune->SetPlayerTroopsInGarrisonForTesting(opp, 0);
        dune->SetPlayerDreadnoughtsInGarrisonForTesting(opp, 0);
        dune->SetPlayerTroopsInCombatForTesting(opp, 0);
        dune->SetPlayerDreadnoughtsInCombatForTesting(opp, 0);
      }
      return state;
    };

    const auto non_greedy_ckpt = write_tiny_ckpt("macro_non_greedy", 5.0f, 4.4f);
    DuneAdaptiveRolloutSession session(
        non_greedy_ckpt, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261212ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
    SPIEL_CHECK_FALSE(session.macro_space_collision_only());

    DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
    cfg.enable_macro_space_candidates = true;
    cfg.macro_space_min_round = 1;
    cfg.macro_space_collision_only = true;
    cfg.reserve_ms = 0.0;
    cfg.prior_log_ratio_weight = 0.0;
    cfg.min_override_margin = 0.05;
    cfg.min_override_t_stat = 1.0;
    cfg.stage1_high_conf_prior_skip = 0.95;
    session.ApplySessionConfig(cfg);
    SPIEL_CHECK_TRUE(session.macro_space_collision_only());
    SPIEL_CHECK_TRUE(session.GetSessionConfig().macro_space_collision_only);

    session.set_macro_space_collision_only(false);
    SPIEL_CHECK_FALSE(session.macro_space_collision_only());
    session.set_macro_space_collision_only(true);
    SPIEL_CHECK_TRUE(session.macro_space_collision_only());

    auto root_state = make_r10_state();
    const auto res_root = session.Search(*root_state, -1.0);
    SPIEL_CHECK_FALSE(res_root.used_fallback);
    SPIEL_CHECK_EQ(res_root.diagnostics.selected_action,
                   kActionSelectAgentCard0 + kCardFoldspace);
    SPIEL_CHECK_TRUE(res_root.diagnostics.mcts_overrode_raw);
    session.DiscardPendingAction();

    auto step2_state = root_state->Clone();
    step2_state->ApplyAction(kActionSelectAgentCard0 + kCardFoldspace);
    const auto res_step2 = session.Search(*step2_state, -1.0);
    SPIEL_CHECK_EQ(res_step2.diagnostics.termination_reason,
                   "macro_followup_cache");
    SPIEL_CHECK_EQ(res_step2.simulations_completed, 0);
    SPIEL_CHECK_EQ(res_step2.diagnostics.selected_action,
                   kActionAgentSpaceWealth);
    SPIEL_CHECK_TRUE(res_step2.diagnostics.mcts_overrode_raw);
    SPIEL_CHECK_TRUE(res_step2.policy == res_step2.raw_policy);
    SPIEL_CHECK_EQ(PickGreedyAction(res_step2.raw_policy, step2_state->LegalActions()),
                   kActionAgentSpaceSwordmaster);
    session.DiscardPendingAction();

    // Hop-2 preview (after Wealth) misses cleanly, and re-querying Step 2 still
    // hits macro_followup_cache (important for Steam Bridge preview reuse).
    auto step3_state = step2_state->Clone();
    step3_state->ApplyAction(kActionAgentSpaceWealth);
    const auto res_step3 = session.Search(*step3_state, -1.0);
    SPIEL_CHECK_NE(res_step3.diagnostics.termination_reason,
                   "macro_followup_cache");
    session.DiscardPendingAction();

    const auto res_step2_again = session.Search(*step2_state, -1.0);
    SPIEL_CHECK_EQ(res_step2_again.diagnostics.termination_reason,
                   "macro_followup_cache");
    SPIEL_CHECK_EQ(res_step2_again.diagnostics.selected_action,
                   kActionAgentSpaceWealth);
    session.DiscardPendingAction();

    // Round change clears the cached macro follow-up.
    auto wrong_round_state = step2_state->Clone();
    static_cast<DuneImperiumState*>(wrong_round_state.get())->SetRoundNumberForTesting(9);
    const auto res_wrong_round = session.Search(*wrong_round_state, -1.0);
    SPIEL_CHECK_NE(res_wrong_round.diagnostics.termination_reason,
                   "macro_followup_cache");
    session.DiscardPendingAction();

    // ResetSession also clears the cached macro follow-up on the exact Step-2 state.
    const auto res_reseed = session.Search(*root_state, -1.0);
    SPIEL_CHECK_EQ(res_reseed.diagnostics.selected_action,
                   kActionSelectAgentCard0 + kCardFoldspace);
    session.DiscardPendingAction();
    session.ResetSession("test_clear_macro");
    const auto res_after_reset = session.Search(*step2_state, -1.0);
    SPIEL_CHECK_NE(res_after_reset.diagnostics.termination_reason,
                   "macro_followup_cache");
    session.DiscardPendingAction();

    // Greedy-space checkpoint must NOT populate macro_followup_cache.
    const auto greedy_ckpt = write_tiny_ckpt("macro_greedy", 4.0f, 8.0f);
    DuneAdaptiveRolloutSession greedy_session(
        greedy_ckpt, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261213ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
    greedy_session.ApplySessionConfig(cfg);

    auto greedy_root = make_r10_state();
    const auto res_g_root = greedy_session.Search(*greedy_root, -1.0);
    SPIEL_CHECK_EQ(res_g_root.diagnostics.selected_action,
                   kActionSelectAgentCard0 + kCardFoldspace);
    greedy_session.DiscardPendingAction();

    auto greedy_step2 = greedy_root->Clone();
    greedy_step2->ApplyAction(kActionSelectAgentCard0 + kCardFoldspace);
    const auto res_g_step2 = greedy_session.Search(*greedy_step2, -1.0);
    SPIEL_CHECK_NE(res_g_step2.diagnostics.termination_reason,
                   "macro_followup_cache");
    greedy_session.DiscardPendingAction();
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void IntrigueBeliefReweightingPreservesMultisetTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());

  dune->SetPlayerIntrigueHandForTesting(0, {1});
  dune->SetPlayerIntrigueHandForTesting(1, {0, 8});
  dune->SetPlayerIntrigueHandForTesting(2, {2});
  dune->SetPlayerIntrigueHandForTesting(3, {3});
  dune->SetIntrigueDrawDeckForTesting({5, 6, 10, 14, 59});

  std::multiset<int> before_multiset;
  for (int p = 1; p < 4; ++p) {
    for (int cid : dune->GetIntrigueHandForTesting(p)) before_multiset.insert(cid);
  }
  for (int cid : dune->GetIntrigueDrawDeckForTesting()) before_multiset.insert(cid);

  IntrigueBeliefConfig belief_cfg;
  belief_cfg.enabled = true;
  belief_cfg.mean_age[1] = 2.0;
  belief_cfg.close_passes[1] = 3;
  belief_cfg.held_age_combat_log_slope = 0.25;
  belief_cfg.held_age_endgame_log_slope = 0.30;
  belief_cfg.close_pass_combat_log_penalty = -1.20;

  auto cloned = state->Clone();
  auto* cloned_dune = static_cast<DuneImperiumState*>(cloned.get());
  ApplyOpponentIntrigueBeliefReweighting(*cloned_dune, 0, belief_cfg, 123456ULL);

  // 1. Hand sizes 100% preserved
  SPIEL_CHECK_EQ(cloned_dune->GetIntrigueHandForTesting(1).size(), 2);
  SPIEL_CHECK_EQ(cloned_dune->GetIntrigueHandForTesting(2).size(), 1);
  SPIEL_CHECK_EQ(cloned_dune->GetIntrigueHandForTesting(3).size(), 1);
  SPIEL_CHECK_EQ(cloned_dune->GetIntrigueHandForTesting(0).size(), 1);

  // 2. Multiset 100% preserved
  std::multiset<int> after_multiset;
  for (int p = 1; p < 4; ++p) {
    for (int cid : cloned_dune->GetIntrigueHandForTesting(p)) after_multiset.insert(cid);
  }
  for (int cid : cloned_dune->GetIntrigueDrawDeckForTesting()) after_multiset.insert(cid);
  SPIEL_CHECK_TRUE(before_multiset == after_multiset);

  // 3. Observer hand untouched
  SPIEL_CHECK_EQ(cloned_dune->GetIntrigueHandForTesting(0)[0], 1);

  // 4. Combat frequency shift
  IntrigueBeliefConfig neutral_cfg = belief_cfg;
  neutral_cfg.close_passes[1] = 0;
  neutral_cfg.mean_age[1] = 0.0;

  int penalty_combat_count = 0;
  int neutral_combat_count = 0;
  const int trials = 200;
  for (int t = 0; t < trials; ++t) {
    auto sim_pen = state->Clone();
    ApplyOpponentIntrigueBeliefReweighting(*static_cast<DuneImperiumState*>(sim_pen.get()), 0, belief_cfg, 1000ULL + t);
    for (int cid : static_cast<DuneImperiumState*>(sim_pen.get())->GetIntrigueHandForTesting(1)) {
      const auto* ic = FindIntrigueCardById(cid);
      if (ic && (ic->phase_mask & kIntriguePhaseCombatMask) != 0) ++penalty_combat_count;
    }

    auto sim_neu = state->Clone();
    ApplyOpponentIntrigueBeliefReweighting(*static_cast<DuneImperiumState*>(sim_neu.get()), 0, neutral_cfg, 1000ULL + t);
    for (int cid : static_cast<DuneImperiumState*>(sim_neu.get())->GetIntrigueHandForTesting(1)) {
      const auto* ic = FindIntrigueCardById(cid);
      if (ic && (ic->phase_mask & kIntriguePhaseCombatMask) != 0) ++neutral_combat_count;
    }
  }

  SPIEL_CHECK_LT(penalty_combat_count, neutral_combat_count);
}

void OptionalAbilityRescueTest(const std::shared_ptr<const Game>& game) {
  SPIEL_CHECK_TRUE(IsRescuableOptionalAbilityAction(kActionPlayKwisatzHaderach, false));
  SPIEL_CHECK_TRUE(IsRescuableOptionalAbilityAction(142, false));
  SPIEL_CHECK_TRUE(IsRescuableOptionalAbilityAction(632, false));
  SPIEL_CHECK_TRUE(IsRescuableOptionalAbilityAction(2338, false));
  SPIEL_CHECK_FALSE(IsRescuableOptionalAbilityAction(741, false));
  SPIEL_CHECK_FALSE(IsRescuableOptionalAbilityAction(kActionFamilyAtomics, false));
  SPIEL_CHECK_FALSE(IsRescuableOptionalAbilityAction(823, false));

  SPIEL_CHECK_TRUE(IsRescuableOptionalAbilityAction(kActionFamilyAtomics, true));
  SPIEL_CHECK_FALSE(IsRescuableOptionalAbilityAction(632, true));
  SPIEL_CHECK_FALSE(IsRescuableOptionalAbilityAction(2338, true));

  // Non-buy state: Spy Satellites (632) ranked #7 is pruned when rescue=false and rescued when rescue=true.
  const std::vector<Action> non_buy_legals = {600, 601, 602, 603, 604, 605, 632};
  const ActionsAndProbs non_buy_prior = {
      {600, 0.30}, {601, 0.25}, {602, 0.20}, {603, 0.12},
      {604, 0.08}, {605, 0.04}, {632, 0.01}};
  std::vector<std::shared_ptr<BatchedNNEvaluator>> non_buy_evals = {
      std::make_shared<BuyMenuPriorEvaluator>(non_buy_prior)};

  DeterministicWorldTableState s_non_buy_off(
      game, non_buy_legals, /*challenger_action=*/632,
      /*base_raw_return=*/0.10, std::vector<double>(32, 1.00));
  const auto res_off = SuccessiveHalvingRolloutSearchDecision(
      s_non_buy_off, /*search_player=*/0, /*turn_tree=*/nullptr, non_buy_evals,
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/5,
      /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
      /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
      /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
      /*all_buy_candidates=*/true, /*win_speed_tiebreak_eps=*/0.0,
      /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
      /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
      /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
      /*rescue_optional_abilities=*/false);
  SPIEL_CHECK_FALSE(res_off.overridden);
  SPIEL_CHECK_EQ(res_off.action, 600);

  DeterministicWorldTableState s_non_buy_on(
      game, non_buy_legals, /*challenger_action=*/632,
      /*base_raw_return=*/0.10, std::vector<double>(32, 1.00));
  const auto res_on = SuccessiveHalvingRolloutSearchDecision(
      s_non_buy_on, /*search_player=*/0, /*turn_tree=*/nullptr, non_buy_evals,
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/5,
      /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
      /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
      /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
      /*all_buy_candidates=*/true, /*win_speed_tiebreak_eps=*/0.0,
      /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
      /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
      /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
      /*rescue_optional_abilities=*/true);
  SPIEL_CHECK_TRUE(res_on.overridden);
  SPIEL_CHECK_EQ(res_on.action, 632);

  // Off-reveal specimen (741) and Atomics (1591) stay pruned when rescue=true.
  const std::vector<Action> excl_legals = {600, 601, 602, 603, 604, 741, kActionFamilyAtomics};
  const ActionsAndProbs excl_prior = {
      {600, 0.30}, {601, 0.25}, {602, 0.20}, {603, 0.12},
      {604, 0.11}, {741, 0.01}, {kActionFamilyAtomics, 0.01}};
  std::vector<std::shared_ptr<BatchedNNEvaluator>> excl_evals = {
      std::make_shared<BuyMenuPriorEvaluator>(excl_prior)};
  DeterministicWorldTableState s_excl(
      game, excl_legals, /*challenger_action=*/kActionFamilyAtomics,
      /*base_raw_return=*/0.10, std::vector<double>(32, 1.00));
  const auto res_excl = SuccessiveHalvingRolloutSearchDecision(
      s_excl, /*search_player=*/0, /*turn_tree=*/nullptr, excl_evals,
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/5,
      /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
      /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
      /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
      /*all_buy_candidates=*/true, /*win_speed_tiebreak_eps=*/0.0,
      /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
      /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
      /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
      /*rescue_optional_abilities=*/true);
  SPIEL_CHECK_FALSE(res_excl.overridden);
  SPIEL_CHECK_EQ(res_excl.action, 600);

  // Buy state: FamilyAtomics (1591) ranked #7 is rescued when rescue=true.
  const std::vector<Action> buy_legals = {10, 11, 12, 13, 14, 15, kActionFamilyAtomics};
  const ActionsAndProbs buy_prior = {
      {10, 0.30}, {11, 0.25}, {12, 0.20}, {13, 0.12},
      {14, 0.10}, {15, 0.02}, {kActionFamilyAtomics, 0.01}};
  std::vector<std::shared_ptr<BatchedNNEvaluator>> buy_evals = {
      std::make_shared<BuyMenuPriorEvaluator>(buy_prior)};
  DeterministicWorldTableState s_buy_atomics(
      game, buy_legals, /*challenger_action=*/kActionFamilyAtomics,
      /*base_raw_return=*/0.10, std::vector<double>(32, 1.00));
  const auto res_buy_atomics = SuccessiveHalvingRolloutSearchDecision(
      s_buy_atomics, /*search_player=*/0, /*turn_tree=*/nullptr, buy_evals,
      /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
      /*decision_seed=*/42, SearchRolloutCrnMode::kSequential,
      /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/5,
      /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
      /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
      /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
      /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
      /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
      /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
      /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
      /*rescue_optional_abilities=*/true);
  SPIEL_CHECK_TRUE(res_buy_atomics.overridden);
  SPIEL_CHECK_EQ(res_buy_atomics.action, kActionFamilyAtomics);
}

void Cuda32bPriorAndWaveFloorTest(const std::shared_ptr<const Game>& game) {
  // 1. InitCudaSuperhumanPriors for 16, 24, and 32 blocks
  {
    constexpr std::array<double, 12> kExpected16 = {
        {8.5, 5.2, 4.6, 4.1, 3.6, 3.0, 2.5, 2.0, 1.6, 1.3, 1.1, 0.9}};
    constexpr std::array<double, 12> kExpected32 = {
        {26.5, 25.3, 22.4, 20.4, 15.9, 13.6, 9.1, 6.0, 3.2, 1.7, 1.0, 0.8}};

    std::array<double, 12> ms16{};
    double ema16 = 0.0;
    bool init16 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(ms16, ema16, 16, init16);
    SPIEL_CHECK_TRUE(init16);
    SPIEL_CHECK_FLOAT_NEAR(ema16, 4.0, 1e-9);
    for (size_t i = 0; i < 12; ++i) {
      SPIEL_CHECK_FLOAT_NEAR(ms16[i], kExpected16[i], 1e-9);
    }

    std::array<double, 12> ms24{};
    double ema24 = 0.0;
    bool init24 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(ms24, ema24, 24, init24);
    SPIEL_CHECK_TRUE(init24);
    SPIEL_CHECK_FLOAT_NEAR(ema24, 6.0, 1e-9);
    for (size_t i = 0; i < 12; ++i) {
      SPIEL_CHECK_FLOAT_NEAR(ms24[i], kExpected16[i] * 1.5, 1e-9);
    }

    std::array<double, 12> ms32{};
    double ema32 = 0.0;
    bool init32 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(ms32, ema32, 32, init32);
    SPIEL_CHECK_TRUE(init32);
    SPIEL_CHECK_FLOAT_NEAR(ema32, 8.6, 1e-9);
    for (size_t i = 0; i < 12; ++i) {
      SPIEL_CHECK_FLOAT_NEAR(ms32[i], kExpected32[i], 1e-9);
    }
  }

  // 2. PlanV1SearchBudget wave floor scaling at Round 3 (16b vs 32b)
  {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0;; ++steps) {
      SPIEL_CHECK_LT(steps, 1000);
      if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
      state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                               : state->LegalActions().front());
    }
    dune->SetRoundNumberForTesting(3);
    const Player p = state->CurrentPlayer();
    const auto legal = state->LegalActions();
    ActionsAndProbs raw_prior;
    for (Action a : legal) {
      raw_prior.emplace_back(a, 1.0 / static_cast<double>(legal.size()));
    }

    DuneSearchResult res16;
    double target16 = 0.0;
    int ref16 = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *state, *dune, p, legal, raw_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/10000.0,
        /*reference_rollouts_per_action=*/32,
        /*available_after_reserve_ms=*/750.0,
        /*remaining_time_ms=*/50000.0, /*round_ms_est=*/8.2,
        /*prior_eval=*/nullptr, res16, target16, ref16, /*rollout_num_blocks=*/16);
    SPIEL_CHECK_GE(ref16, 4);

    DuneSearchResult res32_starve;
    double target32_starve = 0.0;
    int ref32_starve = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *state, *dune, p, legal, raw_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/10000.0,
        /*reference_rollouts_per_action=*/32,
        /*available_after_reserve_ms=*/750.0,
        /*remaining_time_ms=*/50000.0, /*round_ms_est=*/20.4,
        /*prior_eval=*/nullptr, res32_starve, target32_starve, ref32_starve,
        /*rollout_num_blocks=*/32);
    SPIEL_CHECK_EQ(ref32_starve, 0);

    DuneSearchResult res32_ok;
    double target32_ok = 0.0;
    int ref32_ok = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *state, *dune, p, legal, raw_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/10000.0,
        /*reference_rollouts_per_action=*/32,
        /*available_after_reserve_ms=*/1200.0,
        /*remaining_time_ms=*/50000.0, /*round_ms_est=*/20.4,
        /*prior_eval=*/nullptr, res32_ok, target32_ok, ref32_ok,
        /*rollout_num_blocks=*/32);
    SPIEL_CHECK_GE(target32_ok, 860.0);
    SPIEL_CHECK_GE(ref32_ok, 4);
  }

  // 3. Stage-1 tight-budget w0 == 2 verification on <= 1600 ms
  {
    const auto actions2 = Actions(2);
    const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
        std::make_shared<FixedPriorEvaluator>()};
    SleepingPayoffState slow_state(
        game, actions2, actions2[1], /*advantage=*/1.0, /*sleep_ms_per_step=*/55);
    std::vector<std::vector<double>> per_candidate_rollouts(actions2.size());
    int new_rollouts_executed = 0;
    const auto now = std::chrono::steady_clock::now();
    const int waves = RunSHStage1ClockedWaves(
        slow_state, /*dune=*/nullptr, /*search_player=*/0, evaluators,
        actions2, /*r_stage1=*/10, /*decision_seed=*/4242ULL,
        SearchRolloutCrnMode::kSequential, /*has_deadline=*/true,
        /*full_clock_stage2=*/true, /*max_time_ms=*/600.0,
        /*s1_deadline_frac=*/0.50, now,
        now + std::chrono::milliseconds(300),
        now + std::chrono::milliseconds(600), now,
        /*max_inflight_worlds=*/64, /*active_tree=*/nullptr,
        per_candidate_rollouts, new_rollouts_executed,
        /*second_actions=*/{}, /*graft_actions=*/{},
        /*win_speed_tiebreak_eps=*/0.0,
        /*eff_ply2_s1=*/nullptr, /*belief_cfg=*/nullptr);
    SPIEL_CHECK_EQ(waves, 1);
    SPIEL_CHECK_EQ(per_candidate_rollouts[0].size(), 2u);
  }
}

class MultiActionWorldTableState : public State {
 public:
  MultiActionWorldTableState(
      std::shared_ptr<const Game> game,
      std::vector<Action> actions,
      std::vector<std::vector<double>> per_action_returns,
      int sleep_ms_per_rollout = 0)
      : State(game),
        actions_(std::move(actions)),
        per_action_returns_(std::move(per_action_returns)),
        sleep_ms_per_rollout_(sleep_ms_per_rollout),
        counters_(std::make_shared<std::array<std::atomic<int>, 2048>>()) {
    for (auto& c : *counters_) c.store(0, std::memory_order_relaxed);
  }

  Player CurrentPlayer() const override {
    return phase_ >= 1 ? kTerminalPlayerId : 0;
  }
  std::vector<Action> LegalActions() const override {
    return phase_ == 0 ? actions_ : std::vector<Action>{};
  }
  std::string ActionToString(Player, Action action) const override {
    return std::to_string(action);
  }
  std::string ToString() const override { return "MultiActionWorldTableState"; }
  bool IsTerminal() const override { return phase_ >= 1; }
  std::vector<double> Returns() const override {
    double u = 0.0;
    for (size_t i = 0; i < actions_.size(); ++i) {
      if (actions_[i] == selected_ && i < per_action_returns_.size() &&
          !per_action_returns_[i].empty()) {
        const size_t idx =
            static_cast<size_t>(std::max(0, world_idx_)) % per_action_returns_[i].size();
        u = per_action_returns_[i][idx];
        break;
      }
    }
    return {u, -u, 0.0, 0.0};
  }
  std::unique_ptr<State> Clone() const override {
    return std::make_unique<MultiActionWorldTableState>(*this);
  }

 protected:
  void DoApplyAction(Action action) override {
    if (phase_ == 0) {
      if (sleep_ms_per_rollout_ > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_per_rollout_));
      }
      selected_ = action;
      if (action >= 0 && action < 2048) {
        world_idx_ = (*counters_)[action].fetch_add(1, std::memory_order_relaxed);
      }
      phase_ = 1;
    }
  }

 private:
  std::vector<Action> actions_;
  std::vector<std::vector<double>> per_action_returns_;
  int sleep_ms_per_rollout_ = 0;
  std::shared_ptr<std::array<std::atomic<int>, 2048>> counters_;
  int phase_ = 0;
  Action selected_ = kInvalidAction;
  int world_idx_ = 0;
};

void Stage2ThreeArmAndPlumbingTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};

  // 1. Default SHStage2Config matches legacy 2-arm Stage 2 bit-for-bit.
  {
    const std::vector<Action> actions = {10, 11, 12};
    // ref=32, K=3 -> total=96, stage1=48 (r_stage1=16), stage2=48 (r_stage2=24).
    std::vector<std::vector<double>> table(3, std::vector<double>(48, 0.0));
    for (int r = 0; r < 16; ++r) {
      table[1][r] = 0.25;
      table[2][r] = 0.22;
    }
    for (int r = 16; r < 48; ++r) {
      table[1][r] = 0.02;
      table[2][r] = 0.60;
    }

    MultiActionWorldTableState s_legacy(game, actions, table);
    TurnSearchTree tree_legacy;
    const auto res_legacy = SuccessiveHalvingRolloutSearchDecision(
        s_legacy, 0, &tree_legacy, evaluators,
        /*reference_rollouts_per_action=*/32, /*min_override_margin=*/0.15,
        /*decision_seed=*/101ULL, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true);

    MultiActionWorldTableState s_default_cfg(game, actions, table);
    TurnSearchTree tree_default_cfg;
    const SHStage2Config default_cfg{};
    const auto res_default_cfg = SuccessiveHalvingRolloutSearchDecision(
        s_default_cfg, 0, &tree_default_cfg, evaluators,
        /*reference_rollouts_per_action=*/32, /*min_override_margin=*/0.15,
        /*decision_seed=*/101ULL, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.0, /*precomputed_raw_prior=*/nullptr,
        /*all_buy_candidates=*/false, /*win_speed_tiebreak_eps=*/0.0,
        /*ceiling_aware_margin=*/true, /*macro_cfg=*/{},
        /*forced_include_action=*/kInvalidAction, /*prior_eval_override=*/nullptr,
        /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr,
        /*rescue_optional_abilities=*/false, default_cfg);

    CheckSameResult(res_legacy, res_default_cfg);
    CheckSameTree(*tree_legacy.current_node(), *tree_default_cfg.current_node());
    SPIEL_CHECK_FALSE(res_legacy.overridden);
    SPIEL_CHECK_EQ(res_legacy.action, 10);
  }

  // 2. Conditional 3-arm Stage 2 activates when #2 is within three_arm_max_s1_gap
  //    and recovers true best challenger when Stage 1 mis-ranks #1 and #2.
  {
    const std::vector<Action> actions = {10, 11, 12};
    // ref=32 -> total=96, s1=48 (r_stage1=16), s2=48.
    std::vector<std::vector<double>> table(3, std::vector<double>(64, 0.0));
    for (int r = 0; r < 16; ++r) {
      table[1][r] = 0.30;
      table[2][r] = 0.26;  // Stage-1 gap = 0.04
    }
    for (int r = 16; r < 64; ++r) {
      table[1][r] = 0.02;
      table[2][r] = 0.60;  // True Stage-2 winner
    }

    // Legacy 2-arm drops action 12 and fails Stage-2 confirmation on 11.
    MultiActionWorldTableState s_2arm(game, actions, table);
    const auto res_2arm = SuccessiveHalvingRolloutSearchDecision(
        s_2arm, 0, nullptr, evaluators, 32, 0.15, 202ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true);
    SPIEL_CHECK_FALSE(res_2arm.overridden);
    SPIEL_CHECK_EQ(res_2arm.action, 10);

    // Gap too tight (0.02 < 0.04) -> stays 2-arm, does not recover 12.
    SHStage2Config tight_gap_cfg;
    tight_gap_cfg.enable_three_arm_stage2 = true;
    tight_gap_cfg.three_arm_max_s1_gap = 0.02;
    MultiActionWorldTableState s_tight(game, actions, table);
    const auto res_tight = SuccessiveHalvingRolloutSearchDecision(
        s_tight, 0, nullptr, evaluators, 32, 0.15, 202ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        -1.0, 0, 32, false, false, 0.0, 0.0, nullptr, false, 0.0, true, {},
        kInvalidAction, nullptr, nullptr, nullptr, false, tight_gap_cfg);
    SPIEL_CHECK_FALSE(res_tight.overridden);
    SPIEL_CHECK_EQ(res_tight.action, 10);
    SPIEL_CHECK_EQ(res_tight.candidate_rollout_utilities[2].second.size(), 16u);

    // Gap allows 3-arm (0.08 >= 0.04) -> recovers action 12.
    SHStage2Config three_arm_cfg;
    three_arm_cfg.enable_three_arm_stage2 = true;
    three_arm_cfg.three_arm_max_s1_gap = 0.08;
    three_arm_cfg.three_arm_min_prune_worlds = 8;
    three_arm_cfg.three_arm_prune_se = 1.5;
    MultiActionWorldTableState s_3arm(game, actions, table);
    const auto res_3arm = SuccessiveHalvingRolloutSearchDecision(
        s_3arm, 0, nullptr, evaluators, 32, 0.15, 202ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        -1.0, 0, 32, false, false, 0.0, 0.0, nullptr, false, 0.0, true, {},
        kInvalidAction, nullptr, nullptr, nullptr, false, three_arm_cfg);
    SPIEL_CHECK_TRUE(res_3arm.overridden);
    SPIEL_CHECK_EQ(res_3arm.action, 12);
  }

  // 3. Mid-Stage-2 paired pruning drops clearly inferior 3rd arm after
  //    three_arm_min_prune_worlds and preserves accurate candidate_utilities.
  {
    const std::vector<Action> actions = {10, 11, 12};
    // ref=48 -> total=144, s1=72 (r_stage1=24), s2=72.
    // r_prune=8 -> 3*8=24 rollouts, remaining 48/2=24 worlds for finalists {10, 12}.
    std::vector<std::vector<double>> table(3, std::vector<double>(80, 0.0));
    for (int r = 0; r < 24; ++r) {
      table[1][r] = 0.35;
      table[2][r] = 0.30;  // gap = 0.05 <= 0.10
    }
    for (int r = 24; r < 80; ++r) {
      table[1][r] = 0.01;
      table[2][r] = 0.80;
    }

    SHStage2Config prune_cfg;
    prune_cfg.enable_three_arm_stage2 = true;
    prune_cfg.three_arm_max_s1_gap = 0.10;
    prune_cfg.three_arm_min_prune_worlds = 8;
    prune_cfg.three_arm_prune_se = 1.5;

    MultiActionWorldTableState s_prune(game, actions, table);
    const auto res_prune = SuccessiveHalvingRolloutSearchDecision(
        s_prune, 0, nullptr, evaluators, 48, 0.15, 303ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        -1.0, 0, 32, false, false, 0.0, 0.0, nullptr, false, 0.0, true, {},
        kInvalidAction, nullptr, nullptr, nullptr, false, prune_cfg);
    SPIEL_CHECK_TRUE(res_prune.overridden);
    SPIEL_CHECK_EQ(res_prune.action, 12);
    SPIEL_CHECK_EQ(res_prune.candidate_rollout_utilities[0].second.size(), 56u);
    SPIEL_CHECK_EQ(res_prune.candidate_rollout_utilities[1].second.size(), 32u);
    SPIEL_CHECK_EQ(res_prune.candidate_rollout_utilities[2].second.size(), 56u);
    SPIEL_CHECK_LT(res_prune.candidate_rollout_utilities[1].second.size(),
                   res_prune.candidate_rollout_utilities[2].second.size());
    for (size_t i = 0; i < 3; ++i) {
      double sum = 0.0;
      for (double v : res_prune.candidate_rollout_utilities[i].second) sum += v;
      const double expected_mean =
          sum / static_cast<double>(res_prune.candidate_rollout_utilities[i].second.size());
      SPIEL_CHECK_FLOAT_NEAR(res_prune.candidate_utilities[i].second, expected_mean, 1e-9);
    }
  }

  // 4. stage2_early_stop_min_worlds triggers Stage-2 early stop when lowered.
  {
    const std::vector<Action> actions = {10, 11};
    std::vector<std::vector<double>> table(2, std::vector<double>(256, 0.0));
    for (int r = 0; r < 256; ++r) {
      table[1][r] = 1.0;
    }

    SHStage2Config early_cfg;
    early_cfg.stage2_early_stop_min_worlds = 8;
    MultiActionWorldTableState s_fast(game, actions, table, /*sleep_ms_per_rollout=*/25);
    const auto res_fast = SuccessiveHalvingRolloutSearchDecision(
        s_fast, 0, nullptr, evaluators, /*reference_rollouts_per_action=*/2,
        /*min_override_margin=*/0.15, /*decision_seed=*/404ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/1100.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/1,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/true,
        0.0, 0.0, nullptr, false, 0.0, true, {}, kInvalidAction, nullptr,
        nullptr, nullptr, false, early_cfg);

    SHStage2Config default_early_cfg;
    default_early_cfg.stage2_early_stop_min_worlds = 320;
    MultiActionWorldTableState s_slow(game, actions, table, /*sleep_ms_per_rollout=*/25);
    const auto res_slow = SuccessiveHalvingRolloutSearchDecision(
        s_slow, 0, nullptr, evaluators, /*reference_rollouts_per_action=*/2,
        /*min_override_margin=*/0.15, /*decision_seed=*/404ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/1100.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/1,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/true,
        0.0, 0.0, nullptr, false, 0.0, true, {}, kInvalidAction, nullptr,
        nullptr, nullptr, false, default_early_cfg);

    SPIEL_CHECK_TRUE(res_fast.overridden);
    SPIEL_CHECK_EQ(res_fast.action, 11);
    SPIEL_CHECK_GE(res_fast.stage2_kept_worlds, 8);
    SPIEL_CHECK_LT(res_fast.stage2_kept_worlds, res_slow.stage2_kept_worlds);
  }

  // 5. DuneSearchSessionConfig defaults, FP8 0.72 prior scaling (24b/32b), and
  //    DuneAdaptiveRolloutSession ApplySessionConfig/GetSessionConfig round-trip.
  {
    const auto sh_def = DuneSearchSessionConfig::Superhuman();
    SPIEL_CHECK_FALSE(sh_def.enable_fp8_trunk);
    SPIEL_CHECK_FALSE(sh_def.enable_fast_greedy);
    SPIEL_CHECK_FALSE(sh_def.enable_three_arm_stage2);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.three_arm_max_s1_gap, 0.08, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.three_arm_prune_se, 1.5, 1e-9);
    SPIEL_CHECK_EQ(sh_def.stage2_early_stop_min_worlds, 320);

    std::array<double, 12> ms16_fp8{};
    double ema16_fp8 = 0.0;
    bool init16_fp8 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ms16_fp8, ema16_fp8, 16, init16_fp8, /*enable_fp8_trunk=*/true);
    SPIEL_CHECK_FLOAT_NEAR(ema16_fp8, 4.0, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(ms16_fp8[0], 8.5, 1e-9);

    std::array<double, 12> ms24_fp8{};
    double ema24_fp8 = 0.0;
    bool init24_fp8 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ms24_fp8, ema24_fp8, 24, init24_fp8, /*enable_fp8_trunk=*/true);
    SPIEL_CHECK_FLOAT_NEAR(ema24_fp8, 6.0 * 0.72, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(ms24_fp8[0], 8.5 * 1.5 * 0.72, 1e-9);

    std::array<double, 12> ms32_fp8{};
    double ema32_fp8 = 0.0;
    bool init32_fp8 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ms32_fp8, ema32_fp8, 32, init32_fp8, /*enable_fp8_trunk=*/true);
    SPIEL_CHECK_FLOAT_NEAR(ema32_fp8, 8.6 * 0.72, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(ms32_fp8[0], 26.5 * 0.72, 1e-9);

    const auto temp_dir = std::filesystem::temp_directory_path() /
        ("dune_stage2_3arm_session_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(temp_dir);
    const int previous_cpu_threads = at::get_num_threads();
    at::set_num_threads(1);
    try {
      const auto checkpoint = (temp_dir / "tiny.pt").string();
      auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
          kLegacyInformationStateSize, /*hidden_dim=*/16,
          kNumDistinctPlayerActions, /*num_blocks=*/1);
      {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model->parameters()) parameter.zero_();
      }
      torch::save(model, checkpoint);
      {
        const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
        std::ofstream metadata(temp_dir / "tiny.json");
        metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
                 << ",\"hidden_dim\":16,\"num_blocks\":1,"
                 << "\"market_appendix_mode\":\"none\","
                 << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
                 << "\"enable_semantic_scorer\":false}\n";
      }

      DuneAdaptiveRolloutSession session(
          checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
          /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
          /*target_batch_size=*/16, /*seed=*/20261128ULL,
          /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
          /*max_inflight_worlds=*/4, /*num_evaluators=*/1);

      DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
      cfg.enable_fp8_trunk = true;
      cfg.enable_fast_greedy = true;
      cfg.enable_three_arm_stage2 = true;
      cfg.three_arm_max_s1_gap = 0.12;
      cfg.three_arm_prune_se = 2.0;
      cfg.stage2_early_stop_min_worlds = 64;
      session.ApplySessionConfig(cfg);

      SPIEL_CHECK_TRUE(session.enable_fp8_trunk());
      SPIEL_CHECK_TRUE(session.enable_fast_greedy());
      SPIEL_CHECK_TRUE(session.enable_three_arm_stage2());
      SPIEL_CHECK_FLOAT_NEAR(session.three_arm_max_s1_gap(), 0.12, 1e-9);
      SPIEL_CHECK_FLOAT_NEAR(session.three_arm_prune_se(), 2.0, 1e-9);
      SPIEL_CHECK_EQ(session.stage2_early_stop_min_worlds(), 64);

      const DuneSearchSessionConfig roundtrip = session.GetSessionConfig();
      SPIEL_CHECK_TRUE(roundtrip.enable_fp8_trunk);
      SPIEL_CHECK_TRUE(roundtrip.enable_fast_greedy);
      SPIEL_CHECK_TRUE(roundtrip.enable_three_arm_stage2);
      SPIEL_CHECK_FLOAT_NEAR(roundtrip.three_arm_max_s1_gap, 0.12, 1e-9);
      SPIEL_CHECK_FLOAT_NEAR(roundtrip.three_arm_prune_se, 2.0, 1e-9);
      SPIEL_CHECK_EQ(roundtrip.stage2_early_stop_min_worlds, 64);

      auto state = game->NewInitialState();
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      for (int steps = 0;; ++steps) {
        SPIEL_CHECK_LT(steps, 1000);
        if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
        state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                                 : state->LegalActions().front());
      }
      session.set_reserve_ms(0.0);
      const auto res = session.Search(*state, 5000.0);
      session.DiscardPendingAction();
      SPIEL_CHECK_GT(res.simulations_completed, 0);
    } catch (...) {
      at::set_num_threads(previous_cpu_threads);
      std::filesystem::remove_all(temp_dir);
      throw;
    }
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
  }
}

void OverrideGateThresholdConfigTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};

  // 1. Verify production defaults in SHStage2Config and DuneSearchSessionConfig.
  {
    const SHStage2Config sh_def{};
    SPIEL_CHECK_FLOAT_NEAR(sh_def.min_override_margin, 0.05, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.min_override_t_stat, 1.00, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.stage1_futility_stop_margin, -1e9, 1.0);
    SPIEL_CHECK_EQ(sh_def.stage1_futility_min_worlds, 12);

    const auto sess_def = DuneSearchSessionConfig::Superhuman();
    SPIEL_CHECK_FLOAT_NEAR(sess_def.min_override_margin, 0.05, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.min_override_t_stat, 1.00, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.stage1_futility_stop_margin, -1e9, 1.0);
    SPIEL_CHECK_EQ(sess_def.stage1_futility_min_worlds, 12);
  }

  // 2. Stage-2 override gate sensitivity to (min_override_margin, min_override_t_stat).
  // K=2, ref=32 -> r_stage1=24, r_stage2=24.
  // Stage 2: 12 worlds at +0.4375 and 12 worlds at -0.21875 -> mean_d = +0.109375, t_stat ~ 1.587.
  const std::vector<Action> actions = {10, 11};
  std::vector<std::vector<double>> table(2, std::vector<double>(48, 0.0));
  for (int r = 0; r < 24; ++r) {
    table[1][r] = 0.109375;
  }
  for (int r = 24; r < 36; ++r) {
    table[1][r] = 0.4375;
  }
  for (int r = 36; r < 48; ++r) {
    table[1][r] = -0.21875;
  }

  auto run_gate = [&](double pos_margin, double cfg_margin, double cfg_t_stat) {
    MultiActionWorldTableState s(game, actions, table);
    SHStage2Config cfg;
    cfg.min_override_margin = cfg_margin;
    cfg.min_override_t_stat = cfg_t_stat;
    return SuccessiveHalvingRolloutSearchDecision(
        s, 0, nullptr, evaluators, /*reference_rollouts_per_action=*/32,
        pos_margin, /*decision_seed=*/505ULL, SearchRolloutCrnMode::kSequential,
        /*unbiased_stage2_gate=*/true, /*max_time_ms=*/-1.0, /*fixed_top_k=*/0,
        /*max_inflight_worlds=*/32, /*use_bounded_pool_when_unclocked=*/false,
        /*full_clock_stage2=*/false, 0.0, 0.0, nullptr, false, 0.0, true, {},
        kInvalidAction, nullptr, nullptr, nullptr, false, cfg);
  };

  // Default (0.15, 1.25): margin 0.109375 < 0.15 -> NO override.
  const auto res_default = run_gate(0.15, 0.15, 1.25);
  SPIEL_CHECK_FALSE(res_default.overridden);
  SPIEL_CHECK_EQ(res_default.action, 10);

  // Relaxed margin (0.08) but stricter t_stat (1.75): t ~ 1.587 < 1.75 -> NO override.
  const auto res_high_t = run_gate(0.15, 0.08, 1.75);
  SPIEL_CHECK_FALSE(res_high_t.overridden);
  SPIEL_CHECK_EQ(res_high_t.action, 10);

  // (0.10, 1.50): both satisfied -> OVERRIDE.
  const auto res_mid = run_gate(0.15, 0.10, 1.50);
  SPIEL_CHECK_TRUE(res_mid.overridden);
  SPIEL_CHECK_EQ(res_mid.action, 11);

  // (0.08, 1.25) via cfg and positional margin: both satisfied -> OVERRIDE.
  const auto res_low_cfg = run_gate(0.15, 0.08, 1.25);
  SPIEL_CHECK_TRUE(res_low_cfg.overridden);
  SPIEL_CHECK_EQ(res_low_cfg.action, 11);

  const auto res_low_pos = run_gate(0.08, 0.15, 1.25);
  SPIEL_CHECK_TRUE(res_low_pos.overridden);
  SPIEL_CHECK_EQ(res_low_pos.action, 11);
}

void Stage1FutilityStopTest(const std::shared_ptr<const Game>& game) {
  const std::vector<std::shared_ptr<BatchedNNEvaluator>> evaluators = {
      std::make_shared<FixedPriorEvaluator>()};

  // 1. On full_clock_stage2=true with max_time_ms >= 5000.0 and Stage-1 challenger
  //    trailing raw by -0.20 (<= -0.15):
  //    - sentinel -1e9 proceeds to Stage 2
  //    - -0.15 with min_worlds=12 stops after Stage 1 with stage1_futility_stop
  //    - -0.15 with min_worlds=30 (> r_stage1_done=24) proceeds to Stage 2
  const std::vector<Action> actions = {10, 11};
  std::vector<std::vector<double>> table(2, std::vector<double>(48, 0.0));
  for (int r = 0; r < 48; ++r) {
    table[1][r] = -0.20;
  }

  auto run_futility = [&](double stop_margin, int min_worlds) {
    MultiActionWorldTableState s(game, actions, table);
    SHStage2Config cfg;
    cfg.stage2_early_stop_min_worlds = 8;
    cfg.stage1_futility_stop_margin = stop_margin;
    cfg.stage1_futility_min_worlds = min_worlds;
    return SuccessiveHalvingRolloutSearchDecision(
        s, 0, nullptr, evaluators, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/606ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/5500.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/8,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/true,
        0.0, 0.0, nullptr, false, 0.0, true, {}, kInvalidAction, nullptr,
        nullptr, nullptr, false, cfg);
  };

  const auto res_no_stop = run_futility(-1e9, 12);
  SPIEL_CHECK_GT(res_no_stop.stage2_rollouts_executed, 0);
  SPIEL_CHECK_NE(res_no_stop.termination_reason, "stage1_futility_stop");

  const auto res_stop = run_futility(-0.15, 12);
  SPIEL_CHECK_EQ(res_stop.termination_reason, "stage1_futility_stop");
  SPIEL_CHECK_EQ(res_stop.stage2_rollouts_executed, 0);
  SPIEL_CHECK_EQ(res_stop.stage2_planned_worlds, 0);
  SPIEL_CHECK_EQ(res_stop.stage2_kept_worlds, 0);
  SPIEL_CHECK_FLOAT_NEAR(res_stop.stage2_elapsed_ms, 0.0, 1e-9);
  SPIEL_CHECK_FALSE(res_stop.overridden);
  SPIEL_CHECK_EQ(res_stop.action, 10);

  const auto res_min_worlds_guard = run_futility(-0.15, 30);
  SPIEL_CHECK_GT(res_min_worlds_guard.stage2_rollouts_executed, 0);
  SPIEL_CHECK_NE(res_min_worlds_guard.termination_reason, "stage1_futility_stop");

  // 2. DuneAdaptiveRolloutSession ApplySessionConfig/GetSessionConfig & setter round-trip.
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_futility_session_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }

    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261129ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);

    DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
    cfg.min_override_margin = 0.08;
    cfg.min_override_t_stat = 1.60;
    cfg.stage1_futility_stop_margin = -0.25;
    cfg.stage1_futility_min_worlds = 16;
    session.ApplySessionConfig(cfg);

    SPIEL_CHECK_FLOAT_NEAR(session.min_override_margin(), 0.08, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.min_override_t_stat(), 1.60, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.stage1_futility_stop_margin(), -0.25, 1e-9);
    SPIEL_CHECK_EQ(session.stage1_futility_min_worlds(), 16);

    const DuneSearchSessionConfig roundtrip = session.GetSessionConfig();
    SPIEL_CHECK_FLOAT_NEAR(roundtrip.min_override_margin, 0.08, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(roundtrip.min_override_t_stat, 1.60, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(roundtrip.stage1_futility_stop_margin, -0.25, 1e-9);
    SPIEL_CHECK_EQ(roundtrip.stage1_futility_min_worlds, 16);

    session.set_min_override_margin(-0.5);
    session.set_min_override_t_stat(-1.0);
    session.set_stage1_futility_stop_margin(-0.10);
    session.set_stage1_futility_min_worlds(1);
    SPIEL_CHECK_FLOAT_NEAR(session.min_override_margin(), 0.0, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.min_override_t_stat(), 0.0, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.stage1_futility_stop_margin(), -0.10, 1e-9);
    SPIEL_CHECK_EQ(session.stage1_futility_min_worlds(), 2);
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void ResumablePonderCacheAndKeyParityTest(const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0;; ++steps) {
    SPIEL_CHECK_LT(steps, 1000);
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns) break;
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }
  dune->SetCurrentPlayerForTesting(0);
  dune->SetPlayerAgentsRemainingForTesting(0, 2);
  dune->SetPlayerTroopsInGarrisonForTesting(0, 1);
  dune->SetPlayerHandForTesting(0, {kCardReconnaissance});
  dune->SetPlayerDrawDeckForTesting(0, {kCardConvincingArgument, kCardDagger});

  state->ApplyAction(kActionSelectAgentCard0 + kCardReconnaissance);
  state->ApplyAction(kActionAgentSpaceArrakeen);
  state->ApplyAction(kActionAgentRewardCardDraw);
  SPIEL_CHECK_TRUE(state->IsChanceNode());
  SPIEL_CHECK_EQ(dune->pending_player_draw_player(), 0);

  const auto outcomes = state->ChanceOutcomes();
  SPIEL_CHECK_GE(outcomes.size(), 2u);
  const Action c1 = outcomes[0].first;
  const Action c2 = outcomes[1].first;
  SPIEL_CHECK_NE(c1, c2);

  auto probe_state = state->Clone();
  probe_state->ApplyAction(c1);
  SPIEL_CHECK_FALSE(probe_state->IsChanceNode());
  SPIEL_CHECK_EQ(probe_state->CurrentPlayer(), 0);
  SPIEL_CHECK_GE(probe_state->LegalActions().size(), 2u);

  auto steam_state = state->Clone();
  steam_state->ApplyAction(c2);
  auto* steam_d = static_cast<DuneImperiumState*>(steam_state.get());
  {
    auto hand = steam_d->GetPlayerHandForTesting(0);
    auto it = std::find(hand.begin(), hand.end(), static_cast<int>(c2));
    SPIEL_CHECK_TRUE(it != hand.end());
    *it = static_cast<int>(c1);
    steam_d->SetPlayerHandForTesting(0, hand);

    auto deck = steam_d->GetPlayerDrawDeckForTesting(0);
    auto dit = std::find(deck.begin(), deck.end(), static_cast<int>(c1));
    SPIEL_CHECK_TRUE(dit != deck.end());
    *dit = static_cast<int>(c2);
    steam_d->SetPlayerDrawDeckForTesting(0, deck);
  }
  const auto* probe_d = static_cast<const DuneImperiumState*>(probe_state.get());
  SPIEL_CHECK_TRUE(probe_state->History() != steam_state->History());
  SPIEL_CHECK_EQ(probe_d->ObservationString(0), steam_d->ObservationString(0));
  SPIEL_CHECK_EQ(probe_d->PublicCardKnowledgeDigest(),
                 steam_d->PublicCardKnowledgeDigest());

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_ponder_cache_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }

    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/8, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261129ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
    session.set_reserve_ms(0.0);

    PonderStepResult chunk;
    int prev_s1 = 0;
    for (int iter = 0; iter < 64 && !chunk.stage1_finished; ++iter) {
      chunk = session.PonderStep(*probe_state, 200.0);
      SPIEL_CHECK_EQ(session.ponder_cache_size(), 1u);
      SPIEL_CHECK_GT(chunk.simulations_added, 0);
      SPIEL_CHECK_GT(chunk.s1_worlds_done, prev_s1);
      prev_s1 = chunk.s1_worlds_done;
    }
    SPIEL_CHECK_TRUE(chunk.stage1_finished);
    if (!chunk.done) {
      const auto s2_chunk = session.PonderStep(*probe_state, 200.0);
      SPIEL_CHECK_GT(s2_chunk.s2_worlds_done, 0);
    }

    const auto res = session.Search(*steam_state, 2000.0);
    SPIEL_CHECK_EQ(session.ponder_cache_size(), 0u);
    SPIEL_CHECK_FALSE(res.used_fallback);
    SPIEL_CHECK_GT(res.diagnostics.inherited_root_visits, 0);
    session.DiscardPendingAction();

    const auto re_ponder1 = session.PonderStep(*probe_state, 200.0);
    SPIEL_CHECK_GT(re_ponder1.simulations_added, 0);
    SPIEL_CHECK_EQ(session.ponder_cache_size(), 1u);
    session.ClearPonderCache();
    SPIEL_CHECK_EQ(session.ponder_cache_size(), 0u);

    const auto re_ponder2 = session.PonderStep(*probe_state, 200.0);
    SPIEL_CHECK_GT(re_ponder2.simulations_added, 0);
    SPIEL_CHECK_EQ(session.ponder_cache_size(), 1u);
    session.ResetSession("test");
    SPIEL_CHECK_EQ(session.ponder_cache_size(), 0u);
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void FttCheckpointSessionAndEvaluatorTest(
    const std::shared_ptr<const Game>& game) {
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_ftt_search_test_" + std::to_string(getpid()) + "_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    dune_ftt::FttConfig cfg;
    cfg.d_model = 64;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.ffn_mult = 2;
    cfg.entity_embed_dim = 16;
    cfg.temporal_window = 8;
    cfg.use_privileged_critic = false;
    cfg.enable_q_head = false;

    auto actor = std::make_shared<dune_ftt::DuneFttActorImpl>(cfg);
    const std::string ckpt_path = (temp_dir / "tiny_ftt.pt").string();
    dune_ftt::SaveFttCheckpoint(ckpt_path, actor, nullptr, nullptr, cfg);
    SPIEL_CHECK_TRUE(dune_ftt::IsFttCheckpoint(ckpt_path));

    auto state = game->NewInitialState();
    while (state->IsChanceNode()) {
      auto outs = state->ChanceOutcomes();
      SPIEL_CHECK_FALSE(outs.empty());
      state->ApplyAction(outs.front().first);
    }
    SPIEL_CHECK_FALSE(state->IsTerminal());
    SPIEL_CHECK_GE(state->CurrentPlayer(), 0);
    const std::vector<Action> legal = state->LegalActions();
    SPIEL_CHECK_FALSE(legal.empty());

    auto nn_eval = MakeDuneNNEvaluator(ckpt_path, "cpu");
    SPIEL_CHECK_TRUE(nn_eval != nullptr);

    ActionsAndProbs prior = nn_eval->Prior(*state);
    SPIEL_CHECK_EQ(prior.size(), legal.size());
    double prior_sum = 0.0;
    for (size_t i = 0; i < legal.size(); ++i) {
      SPIEL_CHECK_EQ(prior[i].first, legal[i]);
      SPIEL_CHECK_TRUE(std::isfinite(prior[i].second));
      SPIEL_CHECK_GE(prior[i].second, 0.0);
      prior_sum += prior[i].second;
    }
    SPIEL_CHECK_LT(std::abs(prior_sum - 1.0), 1e-3);

    std::vector<double> vals = nn_eval->Evaluate(*state);
    SPIEL_CHECK_EQ(vals.size(), 4u);
    for (double v : vals) {
      SPIEL_CHECK_TRUE(std::isfinite(v));
      SPIEL_CHECK_GE(v, -1.001);
      SPIEL_CHECK_LE(v, 1.001);
    }

    auto [pa_policy, pa_vals] = nn_eval->PriorAndEvaluate(*state);
    SPIEL_CHECK_EQ(pa_policy.size(), legal.size());
    SPIEL_CHECK_EQ(pa_vals.size(), 4u);

    DuneAdaptiveRolloutSession session(
        ckpt_path, "cpu", /*hidden_dim=*/64, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/2, /*leader_rollouts=*/2,
        /*target_batch_size=*/4, /*seed=*/20261202ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/2, /*num_evaluators=*/1);
    SPIEL_CHECK_TRUE(session.is_ftt());

    PolicyPriorDetails details = session.PriorWithDetails(*state);
    SPIEL_CHECK_TRUE(details.ok);
    SPIEL_CHECK_TRUE(details.actions == legal);
    SPIEL_CHECK_EQ(details.probabilities.size(), legal.size());
    double details_sum = 0.0;
    for (float prob : details.probabilities) {
      SPIEL_CHECK_TRUE(std::isfinite(prob));
      SPIEL_CHECK_GE(prob, 0.0f);
      details_sum += prob;
    }
    SPIEL_CHECK_LT(std::abs(details_sum - 1.0), 1e-3);
    SPIEL_CHECK_TRUE(std::isfinite(details.value));

    DuneSearchResult s_res = session.Search(*state, /*remaining_time_ms=*/-1.0);
    SPIEL_CHECK_NE(s_res.diagnostics.selected_action, kInvalidAction);
    SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(),
                               s_res.diagnostics.selected_action) !=
                     legal.end());
    session.DiscardPendingAction();

    std::array<double, 12> ftt_ms{};
    double ftt_ema = 0.0;
    bool ftt_init = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ftt_ms, ftt_ema, 6, ftt_init, /*enable_fp8_trunk=*/false, /*is_ftt=*/true);
    SPIEL_CHECK_TRUE(ftt_init);
    SPIEL_CHECK_EQ(ftt_ms[1], 24.8);
    SPIEL_CHECK_EQ(ftt_ema, 14.1);
    SPIEL_CHECK_GT(ftt_ms[0], 20.0);
    SPIEL_CHECK_LT(ftt_ms[0], 30.0);
    SPIEL_CHECK_GT(ftt_ms[0], ftt_ms[5]);
    SPIEL_CHECK_GT(ftt_ms[5], ftt_ms[9]);
    SPIEL_CHECK_GT(ftt_ema, 12.0);
    SPIEL_CHECK_LT(ftt_ema, 20.0);

    std::array<double, 12> ftt_ms_e2{};
    double ftt_ema_e2 = 0.0;
    bool ftt_init_e2 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ftt_ms_e2, ftt_ema_e2, 6, ftt_init_e2, /*enable_fp8_trunk=*/false,
        /*is_ftt=*/true, /*num_evaluators=*/2);
    SPIEL_CHECK_TRUE(ftt_init_e2);
    SPIEL_CHECK_EQ(ftt_ms_e2[1], 20.0);
    SPIEL_CHECK_EQ(ftt_ema_e2, 12.2);

    std::array<double, 12> ftt_ms12_e2{};
    double ftt_ema12_e2 = 0.0;
    bool ftt_init12_e2 = false;
    dune_search_session_internal::InitCudaSuperhumanPriors(
        ftt_ms12_e2, ftt_ema12_e2, 12, ftt_init12_e2, /*enable_fp8_trunk=*/false,
        /*is_ftt=*/true, /*num_evaluators=*/2);
    SPIEL_CHECK_TRUE(ftt_init12_e2);
    SPIEL_CHECK_LT(std::abs(ftt_ms12_e2[1] - 35.0), 1e-12);
    SPIEL_CHECK_LT(std::abs(ftt_ema12_e2 - 21.35), 1e-12);

    SPIEL_CHECK_EQ(DuneSearchSessionConfig::Superhuman().prior_log_ratio_weight, 0.0);
    SPIEL_CHECK_EQ(session.prior_log_ratio_weight(), 0.0);

    // Root KV-Cache Warm-Up Parity:
    // 1) Non-trivial temporal divergence check at a deep decision state S_0.
    std::unique_ptr<State> s0 = game->NewInitialState();
    std::array<int, 4> player_decisions = {0, 0, 0, 0};
    Player hero = kInvalidPlayer;
    for (int step_idx = 0; step_idx < 500; ++step_idx) {
      SPIEL_CHECK_FALSE(s0->IsTerminal());
      if (s0->IsChanceNode()) {
        const auto outs = s0->ChanceOutcomes();
        SPIEL_CHECK_FALSE(outs.empty());
        s0->ApplyAction(outs.front().first);
        continue;
      }
      const Player cur = s0->CurrentPlayer();
      const auto cur_legal = s0->LegalActions();
      SPIEL_CHECK_GE(cur, 0);
      SPIEL_CHECK_LT(cur, 4);
      SPIEL_CHECK_FALSE(cur_legal.empty());
      if (player_decisions[cur] >= 4 && cur_legal.size() >= 2) {
        hero = cur;
        break;
      }
      player_decisions[cur] += 1;
      s0->ApplyAction(cur_legal.front());
    }
    SPIEL_CHECK_NE(hero, kInvalidPlayer);

    std::shared_ptr<dune_ftt::DuneFttActorImpl> seq_actor;
    dune_ftt::FttConfig seq_cfg;
    dune_ftt::LoadFttCheckpoint(ckpt_path, &seq_actor, nullptr, nullptr,
                                &seq_cfg, torch::kCPU);
    SPIEL_CHECK_TRUE(seq_actor != nullptr);
    seq_actor->eval();
    seq_actor->PrepareInferenceCache(torch::kFloat32);

    struct SeqGroundTruth {
      std::vector<float> probs;
      float value = 0.0f;
    };
    const torch::Tensor zero_slot = torch::zeros(
        {1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));

    auto eval_single_step = [&](const dune_imperium::DuneImperiumState& ds,
                                Player p,
                                const std::vector<Action>& legal_acts,
                                dune_ftt::FttKvCache& kv_cache,
                                bool advance_pos) -> SeqGroundTruth {
      torch::NoGradGuard no_grad;
      dune_ftt::FttStepInput step;
      dune_semantic::CandidateActionData cands;
      std::vector<float> v5_obs;
      dune_ftt::ExtractFttStepInput(ds, p, legal_acts, &step, &cands, &v5_obs);
      std::vector<int64_t> field_indices(legal_acts.size());
      for (size_t k = 0; k < legal_acts.size(); ++k) {
        field_indices[k] = static_cast<int64_t>(
            dune_ftt::MapActionToFieldIndex(ds, p, legal_acts[k], step));
      }
      dune_ftt::FttStepBatch batch = dune_ftt::PackFttStepBatchToDevice(
          {&step}, torch::kCPU, torch::kFloat32);
      dune_ftt::FttPackedCandidates cands_dev =
          dune_ftt::PackFttCandidatesToDevice({&cands}, {field_indices},
                                              torch::kCPU, torch::kFloat32);
      dune_ftt::FttActorStepOutput out = seq_actor->ForwardStep(
          batch, cands_dev, kv_cache, zero_slot, advance_pos);
      SeqGroundTruth res;
      torch::Tensor v_cpu =
          out.v_pub.to(torch::kCPU, torch::kFloat32).contiguous();
      res.value = v_cpu.numel() > 0 ? v_cpu.data_ptr<float>()[0] : 0.0f;
      if (out.cand_logits.defined() && out.cand_logits.numel() > 0) {
        torch::Tensor logits_cpu =
            out.cand_logits.to(torch::kCPU, torch::kFloat32).contiguous();
        const float* ptr = logits_cpu.data_ptr<float>();
        std::vector<float> logits(ptr, ptr + logits_cpu.numel());
        dune_ftt::FttLogitsToProbs(logits, &res.probs);
      }
      return res;
    };

    auto compute_seq_ground_truth = [&](const State& target) -> SeqGroundTruth {
      dune_ftt::FttKvCache kv_cache;
      kv_cache.Allocate(1, seq_cfg, torch::kCPU, torch::kFloat32);
      kv_cache.ResetAll();

      const Player target_player = target.CurrentPlayer();
      std::unique_ptr<State> replay = game->NewInitialState();
      for (Action a : target.History()) {
        if (!replay->IsChanceNode() &&
            replay->CurrentPlayer() == target_player) {
          const auto* ds = dynamic_cast<const dune_imperium::DuneImperiumState*>(
              replay.get());
          SPIEL_CHECK_TRUE(ds != nullptr);
          (void)eval_single_step(*ds, target_player, {}, kv_cache,
                                 /*advance_pos=*/true);
        }
        replay->ApplyAction(a);
      }
      const auto* target_ds =
          dynamic_cast<const dune_imperium::DuneImperiumState*>(&target);
      SPIEL_CHECK_TRUE(target_ds != nullptr);
      return eval_single_step(*target_ds, target_player, target.LegalActions(),
                              kv_cache, /*advance_pos=*/false);
    };

    auto max_abs_prob_diff_d = [](const std::vector<float>& lhs,
                                  const std::vector<double>& rhs) -> double {
      SPIEL_CHECK_EQ(lhs.size(), rhs.size());
      double max_d = 0.0;
      for (size_t i = 0; i < lhs.size(); ++i) {
        max_d = std::max(max_d, std::abs(static_cast<double>(lhs[i]) - rhs[i]));
      }
      return max_d;
    };
    auto max_abs_prob_diff_f = [](const std::vector<float>& lhs,
                                  const std::vector<float>& rhs) -> double {
      SPIEL_CHECK_EQ(lhs.size(), rhs.size());
      double max_d = 0.0;
      for (size_t i = 0; i < lhs.size(); ++i) {
        max_d =
            std::max(max_d, std::abs(static_cast<double>(lhs[i] - rhs[i])));
      }
      return max_d;
    };

    const SeqGroundTruth seq_0 = compute_seq_ground_truth(*s0);
    dune_ftt::FttKvCache cold_cache;
    cold_cache.Allocate(1, seq_cfg, torch::kCPU, torch::kFloat32);
    cold_cache.ResetAll();
    const auto* s0_ds =
        dynamic_cast<const dune_imperium::DuneImperiumState*>(s0.get());
    SPIEL_CHECK_TRUE(s0_ds != nullptr);
    const SeqGroundTruth cold_0 = eval_single_step(
        *s0_ds, hero, s0->LegalActions(), cold_cache, /*advance_pos=*/false);
    const double cold_prob_diff =
        max_abs_prob_diff_f(seq_0.probs, cold_0.probs);
    const double cold_val_diff =
        std::abs(static_cast<double>(seq_0.value - cold_0.value));
    SPIEL_CHECK_TRUE(cold_prob_diff > 1e-5 || cold_val_diff > 1e-5);

    // 2) Root parity at S_0 for PriorWithDetails and Search.
    const PolicyPriorDetails details_0 = session.PriorWithDetails(*s0);
    SPIEL_CHECK_TRUE(details_0.ok);
    SPIEL_CHECK_LT(max_abs_prob_diff_f(seq_0.probs, details_0.probabilities),
                   1e-3);
    SPIEL_CHECK_LT(
        std::abs(static_cast<double>(seq_0.value - details_0.value)), 1e-3);

    const DuneSearchResult s_res_0 =
        session.Search(*s0, /*remaining_time_ms=*/-1.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_LT(
        max_abs_prob_diff_d(seq_0.probs, s_res_0.diagnostics.raw_priors), 1e-3);
    SPIEL_CHECK_LT(
        std::abs(static_cast<double>(seq_0.value) -
                 s_res_0.diagnostics.root_value),
        1e-3);

    // 3) Incremental fast-path (S_1) and rewind parity (S_1_alt).
    auto advance_to_next_hero_decision =
        [&](const State& base, Action first_action) -> std::unique_ptr<State> {
      std::unique_ptr<State> next = base.Clone();
      next->ApplyAction(first_action);
      for (int step_idx = 0; step_idx < 100; ++step_idx) {
        if (next->IsTerminal()) {
          return nullptr;
        }
        if (next->IsChanceNode()) {
          const auto outs = next->ChanceOutcomes();
          if (outs.empty()) return nullptr;
          next->ApplyAction(outs.front().first);
          continue;
        }
        const auto leg = next->LegalActions();
        if (leg.empty()) return nullptr;
        if (next->CurrentPlayer() == hero && leg.size() >= 2) {
          return next;
        }
        next->ApplyAction(leg.front());
      }
      return nullptr;
    };

    std::unique_ptr<State> s1;
    std::unique_ptr<State> s1_alt;
    for (Action cand_act : s0->LegalActions()) {
      std::unique_ptr<State> reached =
          advance_to_next_hero_decision(*s0, cand_act);
      if (!reached) continue;
      if (!s1) {
        s1 = std::move(reached);
      } else {
        s1_alt = std::move(reached);
        break;
      }
    }
    SPIEL_CHECK_TRUE(s1 != nullptr);
    SPIEL_CHECK_TRUE(s1_alt != nullptr);

    const SeqGroundTruth seq_1 = compute_seq_ground_truth(*s1);
    const DuneSearchResult s_res_1 =
        session.Search(*s1, /*remaining_time_ms=*/-1.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_LT(
        max_abs_prob_diff_d(seq_1.probs, s_res_1.diagnostics.raw_priors), 1e-3);
    SPIEL_CHECK_LT(
        std::abs(static_cast<double>(seq_1.value) -
                 s_res_1.diagnostics.root_value),
        1e-3);

    const SeqGroundTruth seq_1_alt = compute_seq_ground_truth(*s1_alt);
    const DuneSearchResult s_res_1_alt =
        session.Search(*s1_alt, /*remaining_time_ms=*/-1.0);
    session.DiscardPendingAction();
    SPIEL_CHECK_LT(
        max_abs_prob_diff_d(seq_1_alt.probs,
                            s_res_1_alt.diagnostics.raw_priors),
        1e-3);
    SPIEL_CHECK_LT(
        std::abs(static_cast<double>(seq_1_alt.value) -
                 s_res_1_alt.diagnostics.root_value),
        1e-3);

    // 4) Stateful 4-seat DuneFttNNEvaluator parity on s0, sequential s1, and
    // reset on a fresh NewInitialState().
    auto check_nn_eval_matches_session = [&](const State& target) {
      const Player target_p = target.CurrentPlayer();
      SPIEL_CHECK_GE(target_p, 0);
      SPIEL_CHECK_LT(target_p, 4);
      const PolicyPriorDetails sess_det = session.PriorWithDetails(target);
      SPIEL_CHECK_TRUE(sess_det.ok);
      auto [ev_policy, ev_vals] = nn_eval->PriorAndEvaluate(target);
      SPIEL_CHECK_EQ(ev_policy.size(), sess_det.actions.size());
      SPIEL_CHECK_EQ(ev_vals.size(), 4u);
      for (size_t i = 0; i < ev_policy.size(); ++i) {
        SPIEL_CHECK_EQ(ev_policy[i].first, sess_det.actions[i]);
        SPIEL_CHECK_LT(
            std::abs(ev_policy[i].second -
                     static_cast<double>(sess_det.probabilities[i])),
            1e-4);
      }
      SPIEL_CHECK_LT(
          std::abs(ev_vals[target_p] - static_cast<double>(sess_det.value)),
          1e-4);
    };

    check_nn_eval_matches_session(*s0);
    check_nn_eval_matches_session(*s1);

    std::unique_ptr<State> fresh_state = game->NewInitialState();
    while (fresh_state->IsChanceNode()) {
      const auto outs = fresh_state->ChanceOutcomes();
      SPIEL_CHECK_FALSE(outs.empty());
      fresh_state->ApplyAction(outs.front().first);
    }
    SPIEL_CHECK_FALSE(fresh_state->IsTerminal());
    check_nn_eval_matches_session(*fresh_state);

    // 5) FTT R1 agent-turn budget check with 3500 ms remaining does not starve.
    std::unique_ptr<State> r1_state = game->NewInitialState();
    auto* r1_dune = static_cast<DuneImperiumState*>(r1_state.get());
    for (int steps = 0;; ++steps) {
      SPIEL_CHECK_LT(steps, 1000);
      if (!r1_state->IsChanceNode() &&
          r1_dune->phase() == GamePhase::kAgentTurns) {
        break;
      }
      r1_state->ApplyAction(r1_state->IsChanceNode()
                                ? r1_state->ChanceOutcomes().front().first
                                : r1_state->LegalActions().front());
    }
    SPIEL_CHECK_EQ(r1_dune->GetCurrentRound(), 1);
    const Player r1_player = r1_state->CurrentPlayer();
    const std::vector<Action> r1_legal = r1_state->LegalActions();
    SPIEL_CHECK_FALSE(r1_legal.empty());
    const ActionsAndProbs r1_prior = nn_eval->Prior(*r1_state);
    FixedPriorEvaluator r1_prior_eval(/*tied=*/true);
    DuneSearchResult r1_budget_res;
    double r1_target_ms = 0.0;
    int r1_ref_rollouts = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *r1_state, *r1_dune, r1_player, r1_legal, r1_prior,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/10000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/3500.0,
        /*remaining_time_ms=*/3500.0, /*round_ms_est=*/ftt_ms[1],
        /*prior_eval=*/&r1_prior_eval, r1_budget_res, r1_target_ms,
        r1_ref_rollouts, /*rollout_num_blocks=*/6, /*rollout_is_ftt=*/true);
    SPIEL_CHECK_GE(r1_ref_rollouts, 4);
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

class TablePriorEvaluator : public BatchedNNEvaluator {
 public:
  explicit TablePriorEvaluator(std::unordered_map<Action, double> weights)
      : BatchedNNEvaluator(nullptr, 10.0f), weights_(std::move(weights)) {}

  ActionsAndProbs Prior(const State& state) override {
    const auto legal = state.LegalActions();
    ActionsAndProbs out;
    out.reserve(legal.size());
    if (legal.empty()) return out;
    double sum = 0.0;
    for (Action a : legal) {
      auto it = weights_.find(a);
      double w = (it != weights_.end()) ? it->second : 1e-6;
      out.push_back({a, w});
      sum += w;
    }
    if (sum > 0.0) {
      for (auto& kv : out) {
        kv.second /= sum;
      }
    }
    return out;
  }

 private:
  std::unordered_map<Action, double> weights_;
};

std::unique_ptr<State> BuildCleanPostPlacementTurnForPlayer0(
    const std::shared_ptr<const Game>& game, bool consume_atomics) {
  auto state = game->NewInitialState();
  auto* dune = static_cast<DuneImperiumState*>(state.get());
  for (int steps = 0; steps < 1000; ++steps) {
    if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
        state->CurrentPlayer() == 0) {
      break;
    }
    state->ApplyAction(state->IsChanceNode() ? state->ChanceOutcomes().front().first
                                             : state->LegalActions().front());
  }
  SPIEL_CHECK_FALSE(state->IsChanceNode());
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);
  SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);

  const auto start_legals = state->LegalActions();
  Action first_card = kInvalidAction;
  for (Action a : start_legals) {
    if (IsSelectAgentCardAction(a)) {
      first_card = a;
      break;
    }
  }
  SPIEL_CHECK_NE(first_card, kInvalidAction);
  state->ApplyAction(first_card);

  for (int steps = 0; steps < 100; ++steps) {
    SPIEL_CHECK_FALSE(state->IsTerminal());
    if (state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
      continue;
    }
    SPIEL_CHECK_EQ(state->CurrentPlayer(), 0);
    const auto legals = state->LegalActions();
    const bool only_end_or_atomics =
        !legals.empty() &&
        std::find(legals.begin(), legals.end(), kActionEndTurn) != legals.end() &&
        std::all_of(legals.begin(), legals.end(), [](Action a) {
          return a == kActionEndTurn || a == kActionFamilyAtomics;
        });
    if (only_end_or_atomics) {
      break;
    }
    Action chosen = kInvalidAction;
    if (std::find(legals.begin(), legals.end(), kActionPlayAgentSolo) != legals.end()) {
      chosen = kActionPlayAgentSolo;
    }
    if (chosen == kInvalidAction) {
      for (Action a : legals) {
        if (IsBoardSpaceAction(a)) {
          chosen = a;
          break;
        }
      }
    }
    if (chosen == kInvalidAction) {
      for (Action a : {kActionTrashSkip, kActionTechAcquireSkip,
                       kActionTleilaxuAcquireSkip, kActionShippingRecallSkip,
                       kActionSpaceDreadnoughtSkip, kActionIntrigueChoiceSkip}) {
        if (std::find(legals.begin(), legals.end(), a) != legals.end()) {
          chosen = a;
          break;
        }
      }
    }
    if (chosen == kInvalidAction) {
      for (Action a : legals) {
        if (a != kActionEndTurn && a != kActionFamilyAtomics) {
          chosen = a;
          break;
        }
      }
    }
    SPIEL_CHECK_NE(chosen, kInvalidAction);
    state->ApplyAction(chosen);
  }

  dune->SetSpecimensForTesting(0, 0);
  dune->SetPlayerIntriguesForTesting(0, {});

  if (consume_atomics) {
    const auto pre_legals = state->LegalActions();
    if (std::find(pre_legals.begin(), pre_legals.end(), kActionFamilyAtomics) !=
        pre_legals.end()) {
      state->ApplyAction(kActionFamilyAtomics);
      while (!state->IsTerminal() && state->IsChanceNode()) {
        state->ApplyAction(state->ChanceOutcomes().front().first);
      }
    }
    SPIEL_CHECK_TRUE((state->LegalActions() == std::vector<Action>{kActionEndTurn}));
  } else {
    SPIEL_CHECK_TRUE((state->LegalActions() ==
                      std::vector<Action>{kActionEndTurn, kActionFamilyAtomics}));
  }
  return state;
}

void RootCandidateTranspositionDeduplicationTest(
    const std::shared_ptr<const Game>& game) {
  const Action commit0 = kActionCombatCommit0;
  const Action commit1 = kActionCombatCommit0 + 1;
  const Action commit2 = kActionCombatCommit0 + 2;
  const Action commit4 = kActionCombatCommit0 + 4;
  const Action convert1 = kActionConvertSpecimenToTroop0 + 1;
  const Action convert2 = kActionConvertSpecimenToTroop0 + 2;

  // Case 1: Deploy + Influence fold + top-K backfill.
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 1);
    dune->SetPendingInfluenceForTesting(0, Faction::kEmperor, 1);
    dune->SetPlayerTroopsInGarrisonForTesting(0, 2);
    dune->SetPlayerTroopsGainedThisTurnForTesting(0, 0);
    dune->BeginPendingCombatCommitForTesting(0);

    TablePriorEvaluator eval({
        {commit2, 0.45},
        {kActionAgentRewardInfluenceEmperor, 0.35},
        {commit1, 0.12},
        {commit0, 0.08},
    });
    const auto legal = state->LegalActions();
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    auto [cands, priors] = SelectDeduplicatedSHCandidatesAndPriors(
        *state, 0, &eval, sorted, /*fixed_top_k=*/2,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands.size(), 2);
    SPIEL_CHECK_EQ(cands[0], commit2);
    SPIEL_CHECK_EQ(cands[1], commit1);
    SPIEL_CHECK_LT(std::abs(priors[0] - 0.80), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors[1] - 0.12), 1e-4);

    // Forced-include that already folded into index 0 must neither re-append
    // nor double-count prior mass nor clear stage1_high_conf_prior_skip.
    const auto setup_folded = BuildSHCandidateSetup(
        *state, dune, /*search_player=*/0, legal, raw_prior, sorted, &eval,
        /*fixed_top_k=*/2, /*all_buy_candidates=*/false,
        /*rescue_optional_abilities=*/false,
        /*forced_include_action=*/kActionAgentRewardInfluenceEmperor,
        MacroSpaceConfig{}, /*prior_log_ratio_weight=*/0.02,
        /*stage1_high_conf_prior_skip=*/0.90, &eval);
    SPIEL_CHECK_EQ(setup_folded.ordered_candidates.size(), 2);
    SPIEL_CHECK_EQ(setup_folded.ordered_candidates[0], commit2);
    SPIEL_CHECK_EQ(setup_folded.ordered_candidates[1], commit1);
    SPIEL_CHECK_LT(std::abs(setup_folded.candidate_priors[0] - 0.80), 1e-4);
    SPIEL_CHECK_LT(std::abs(setup_folded.eff_stage1_high_conf_prior_skip - 0.90), 1e-9);

    // Distinct forced-include below top-2 appends cleanly and clears skip.
    const auto setup_distinct = BuildSHCandidateSetup(
        *state, dune, /*search_player=*/0, legal, raw_prior, sorted, &eval,
        /*fixed_top_k=*/2, /*all_buy_candidates=*/false,
        /*rescue_optional_abilities=*/false,
        /*forced_include_action=*/commit0,
        MacroSpaceConfig{}, /*prior_log_ratio_weight=*/0.02,
        /*stage1_high_conf_prior_skip=*/0.90, &eval);
    SPIEL_CHECK_EQ(setup_distinct.ordered_candidates.size(), 3);
    SPIEL_CHECK_EQ(setup_distinct.ordered_candidates[0], commit2);
    SPIEL_CHECK_EQ(setup_distinct.ordered_candidates[1], commit1);
    SPIEL_CHECK_EQ(setup_distinct.ordered_candidates[2], commit0);
    SPIEL_CHECK_LT(std::abs(setup_distinct.candidate_priors[2] - 0.08), 1e-4);
    SPIEL_CHECK_LT(std::abs(setup_distinct.eff_stage1_high_conf_prior_skip), 1e-9);
  }

  // Case 2: Level-4 Bene Gesserit draws an intrigue card (chance boundary) -> no fold.
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerInfluenceForTesting(0, Faction::kBeneGesserit, 3);
    dune->SetPendingInfluenceForTesting(0, Faction::kBeneGesserit, 1);
    dune->SetPlayerTroopsInGarrisonForTesting(0, 2);
    dune->SetPlayerTroopsGainedThisTurnForTesting(0, 0);
    dune->BeginPendingCombatCommitForTesting(0);

    TablePriorEvaluator eval({
        {commit2, 0.50},
        {kActionAgentRewardInfluenceBeneGesserit, 0.40},
        {commit0, 0.09},
        {commit1, 0.01},
    });
    const auto legal = state->LegalActions();
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    auto [cands, priors] = SelectDeduplicatedSHCandidatesAndPriors(
        *state, 0, &eval, sorted, /*fixed_top_k=*/2,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands.size(), 2);
    SPIEL_CHECK_EQ(cands[0], commit2);
    SPIEL_CHECK_EQ(cands[1], kActionAgentRewardInfluenceBeneGesserit);
    SPIEL_CHECK_LT(std::abs(priors[0] - 0.50), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors[1] - 0.40), 1e-4);
  }

  // Case 3: Level-4 Emperor grants +2 troops unlocking Commit4 -> no fold.
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 3);
    dune->SetPendingInfluenceForTesting(0, Faction::kEmperor, 1);
    dune->SetPlayerTroopsInGarrisonForTesting(0, 2);
    dune->SetPlayerTroopsGainedThisTurnForTesting(0, 0);
    dune->BeginPendingCombatCommitForTesting(0);

    TablePriorEvaluator eval({
        {commit4, 0.60},
        {commit2, 0.50},
        {kActionAgentRewardInfluenceEmperor, 0.40},
        {commit0, 0.09},
        {commit1, 0.01},
    });
    const auto legal = state->LegalActions();
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    auto [cands, priors] = SelectDeduplicatedSHCandidatesAndPriors(
        *state, 0, &eval, sorted, /*fixed_top_k=*/2,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands.size(), 2);
    SPIEL_CHECK_EQ(cands[0], commit2);
    SPIEL_CHECK_EQ(cands[1], kActionAgentRewardInfluenceEmperor);
    SPIEL_CHECK_LT(std::abs(priors[0] - 0.50), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors[1] - 0.40), 1e-4);
  }

  // Case 4: Specimen splits (1 + 1 == 2) + Influence permutation, plus EndTurn separation.
  {
    auto state_pending =
        BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune_p = static_cast<DuneImperiumState*>(state_pending.get());
    dune_p->SetSpecimensForTesting(0, 2);
    dune_p->SetPlayerInfluenceForTesting(0, Faction::kSpacingGuild, 0);
    dune_p->SetPendingInfluenceForTesting(0, Faction::kSpacingGuild, 1);

    TablePriorEvaluator eval_p({
        {convert1, 0.45},
        {convert2, 0.35},
        {kActionAgentRewardInfluenceSpacingGuild, 0.20},
    });
    const auto legal_p = state_pending->LegalActions();
    const auto raw_p = eval_p.Prior(*state_pending);
    const auto sorted_p = GetSortedCandidatesByPrior(raw_p, legal_p);
    auto [cands_p, priors_p] = SelectDeduplicatedSHCandidatesAndPriors(
        *state_pending, 0, &eval_p, sorted_p, /*fixed_top_k=*/5,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands_p.size(), 1);
    SPIEL_CHECK_EQ(cands_p[0], convert1);
    SPIEL_CHECK_LT(std::abs(priors_p[0] - 1.00), 1e-4);

    auto state_free =
        BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune_f = static_cast<DuneImperiumState*>(state_free.get());
    dune_f->SetSpecimensForTesting(0, 2);

    TablePriorEvaluator eval_f({
        {convert1, 0.45},
        {convert2, 0.35},
        {kActionEndTurn, 0.20},
    });
    const auto legal_f = state_free->LegalActions();
    const auto raw_f = eval_f.Prior(*state_free);
    const auto sorted_f = GetSortedCandidatesByPrior(raw_f, legal_f);
    auto [cands_f, priors_f] = SelectDeduplicatedSHCandidatesAndPriors(
        *state_free, 0, &eval_f, sorted_f, /*fixed_top_k=*/5,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands_f.size(), 2);
    SPIEL_CHECK_EQ(cands_f[0], convert1);
    SPIEL_CHECK_EQ(cands_f[1], kActionEndTurn);
    SPIEL_CHECK_LT(std::abs(priors_f[0] - 0.80), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors_f[1] - 0.20), 1e-4);
  }

  // Case 5: Two commuting Plot Intrigues (A -> B == B -> A, sorting |intr_disc=[...]).
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerInfluenceForTesting(0, Faction::kSpacingGuild, 0);
    dune->SetPlayerIntriguesForTesting(
        0, {kIntrigueGuildAuthorization, kIntrigueCharisma});

    const Action play_ga =
        kActionPlayIntriguePlotCard0 + kIntrigueGuildAuthorization;
    const Action play_charisma = kActionPlayIntriguePlotCard0 + kIntrigueCharisma;
    TablePriorEvaluator eval({
        {play_ga, 0.50},
        {play_charisma, 0.35},
        {kActionEndTurn, 0.15},
    });
    const auto legal = state->LegalActions();
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    auto [cands, priors] = SelectDeduplicatedSHCandidatesAndPriors(
        *state, 0, &eval, sorted, /*fixed_top_k=*/5,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands.size(), 2);
    SPIEL_CHECK_EQ(cands[0], play_ga);
    SPIEL_CHECK_EQ(cands[1], kActionEndTurn);
    SPIEL_CHECK_LT(std::abs(priors[0] - 0.85), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors[1] - 0.15), 1e-4);
  }

  // Case 6: Pre-Atomics chain folds while immediate Family Atomics stays separate.
  {
    auto state =
        BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/false);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetSpecimensForTesting(0, 2);
    dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 0);
    dune->SetPendingInfluenceForTesting(0, Faction::kEmperor, 1);

    TablePriorEvaluator eval({
        {convert1, 0.40},
        {kActionAgentRewardInfluenceEmperor, 0.30},
        {convert2, 0.15},
        {kActionFamilyAtomics, 0.15},
    });
    const auto legal = state->LegalActions();
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    auto [cands, priors] = SelectDeduplicatedSHCandidatesAndPriors(
        *state, 0, &eval, sorted, /*fixed_top_k=*/5,
        /*all_buy_candidates=*/false, /*rescue_optional_abilities=*/false);
    SPIEL_CHECK_EQ(cands.size(), 2);
    SPIEL_CHECK_EQ(cands[0], convert1);
    SPIEL_CHECK_EQ(cands[1], kActionFamilyAtomics);
    SPIEL_CHECK_LT(std::abs(priors[0] - 0.85), 1e-4);
    SPIEL_CHECK_LT(std::abs(priors[1] - 0.15), 1e-4);
  }

  // Case 7: Pure commutation K==1 "single_candidate" exit + CheckLiveDeadlineFallback.
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetSpecimensForTesting(0, 0);
    dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 0);
    dune->SetPlayerInfluenceForTesting(0, Faction::kFremen, 0);
    dune->SetPendingInfluenceForTesting(0, Faction::kEmperor, 1);
    dune->SetPendingInfluenceForTesting(0, Faction::kFremen, 1);

    auto eval = std::make_shared<TablePriorEvaluator>(
        std::unordered_map<Action, double>{
            {kActionAgentRewardInfluenceEmperor, 0.55},
            {kActionAgentRewardInfluenceFremen, 0.45},
        });
    std::vector<std::shared_ptr<BatchedNNEvaluator>> evals = {eval};

    TurnSearchTree sh_tree;
    const auto sh_res = SuccessiveHalvingRolloutSearchDecision(
        *state, 0, &sh_tree, evals,
        /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
        /*decision_seed=*/42ULL);
    SPIEL_CHECK_EQ(sh_res.action, kActionAgentRewardInfluenceEmperor);
    SPIEL_CHECK_EQ(sh_res.new_rollouts_executed, 0);
    SPIEL_CHECK_FALSE(sh_res.overridden);
    SPIEL_CHECK_EQ(sh_res.termination_reason, "single_candidate");

    TurnSearchTree ad_tree;
    const auto ad_res = AdaptiveRolloutSearchDecision(
        *state, 0, &ad_tree, evals,
        /*reference_rollouts_per_action=*/16, /*min_override_margin=*/0.15,
        /*decision_seed=*/42ULL);
    SPIEL_CHECK_EQ(ad_res.action, kActionAgentRewardInfluenceEmperor);
    SPIEL_CHECK_EQ(ad_res.new_rollouts_executed, 0);
    SPIEL_CHECK_FALSE(ad_res.overridden);
    SPIEL_CHECK_EQ(ad_res.termination_reason, "single_candidate");

    DuneSearchResult sr_v1;
    dune_search_session_internal::CheckLiveDeadlineFallback(
        sr_v1, sh_res, /*remaining_time_ms=*/10.0, /*is_leader=*/false,
        /*search_v2=*/false, /*num_cands=*/2);
    SPIEL_CHECK_FALSE(sr_v1.used_fallback);
    SPIEL_CHECK_EQ(sr_v1.fallback_reason, "none");

    DuneSearchResult sr_v2;
    dune_search_session_internal::CheckLiveDeadlineFallback(
        sr_v2, sh_res, /*remaining_time_ms=*/10.0, /*is_leader=*/true,
        /*search_v2=*/true, /*num_cands=*/2);
    SPIEL_CHECK_FALSE(sr_v2.used_fallback);
    SPIEL_CHECK_EQ(sr_v2.fallback_reason, "none");
  }

  // Case 8: DeduplicateExpandedMacroCandidates same-root skip and clamp <= 1.0.
  {
    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetSpecimensForTesting(0, 0);
    dune->SetPlayerInfluenceForTesting(0, Faction::kEmperor, 0);
    dune->SetPlayerInfluenceForTesting(0, Faction::kFremen, 0);
    dune->SetPendingInfluenceForTesting(0, Faction::kEmperor, 1);
    dune->SetPendingInfluenceForTesting(0, Faction::kFremen, 1);

    TablePriorEvaluator eval({
        {kActionAgentRewardInfluenceEmperor, 0.55},
        {kActionAgentRewardInfluenceFremen, 0.45},
    });

    // Subcase 8a: same-root macro collision does not double-count prior mass.
    {
      std::vector<Action> cands = {
          kActionAgentRewardInfluenceEmperor,
          kActionAgentRewardInfluenceEmperor,
      };
      std::vector<double> priors = {0.80, 0.24};
      std::vector<Action> grafts = {kInvalidAction, kInvalidAction};
      std::vector<Action> seconds = {
          kActionAgentRewardInfluenceFremen,
          kInvalidAction,
      };
      DeduplicateExpandedMacroCandidates(
          *state, 0, &eval, cands, priors, grafts, seconds);
      SPIEL_CHECK_EQ(cands.size(), 1);
      SPIEL_CHECK_EQ(cands[0], kActionAgentRewardInfluenceEmperor);
      SPIEL_CHECK_EQ(seconds[0], kActionAgentRewardInfluenceFremen);
      SPIEL_CHECK_LT(std::abs(priors[0] - 0.80), 1e-6);
    }

    // Subcase 8b: distinct-root macro collision folds and clamps to <= 1.0.
    {
      std::vector<Action> cands = {
          kActionAgentRewardInfluenceEmperor,
          kActionAgentRewardInfluenceFremen,
      };
      std::vector<double> priors = {0.60, 0.50};
      std::vector<Action> grafts = {kInvalidAction, kInvalidAction};
      std::vector<Action> seconds = {
          kActionAgentRewardInfluenceFremen,
          kActionAgentRewardInfluenceEmperor,
      };
      DeduplicateExpandedMacroCandidates(
          *state, 0, &eval, cands, priors, grafts, seconds);
      SPIEL_CHECK_EQ(cands.size(), 1);
      SPIEL_CHECK_EQ(cands[0], kActionAgentRewardInfluenceEmperor);
      SPIEL_CHECK_LT(std::abs(priors[0] - 1.0), 1e-6);
    }
  }
}

void GumbelPriorPenaltyAndStage1GateTest(const std::shared_ptr<const Game>& game) {
  // 1. Verify legacy clamped formula when gumbel_q_scale == 0.0.
  SPIEL_CHECK_FLOAT_NEAR(
      ComputePriorPenaltyForCandidate(0.45, 0.42, 0.0, 0.0), 0.0, 1e-12);
  SPIEL_CHECK_FLOAT_NEAR(
      ComputePriorPenaltyForCandidate(0.30, 0.50, 0.02, 0.0), 0.0, 1e-12);
  {
    const double expected_near_tie = 0.02 * std::clamp(std::log(0.45 / 0.42), 0.0, 4.0);
    SPIEL_CHECK_FLOAT_NEAR(
        ComputePriorPenaltyForCandidate(0.45, 0.42, 0.02, 0.0),
        expected_near_tie, 1e-12);
  }
  {
    // Strong prior vs rare action hits the legacy 4.0 clamp: 0.02 * 4.0 = 0.08.
    const double legacy_capped =
        ComputePriorPenaltyForCandidate(0.95, 0.002, 0.02, 0.0);
    SPIEL_CHECK_FLOAT_NEAR(legacy_capped, 0.08, 1e-12);
  }

  // 2. Verify unclamped Gumbel/KL penalty when gumbel_q_scale = 20.0.
  {
    const double gumbel_near_tie =
        ComputePriorPenaltyForCandidate(0.45, 0.42, 0.02, 20.0);
    SPIEL_CHECK_LT(std::abs(gumbel_near_tie - (std::log(0.45 / 0.42) / 20.0)), 1e-9);
    SPIEL_CHECK_LT(gumbel_near_tie, 0.004);

    const double gumbel_rare =
        ComputePriorPenaltyForCandidate(0.95, 0.002, 0.02, 20.0);
    const double expected_rare = std::log(0.95 / 0.002) / 20.0;
    SPIEL_CHECK_LT(std::abs(gumbel_rare - expected_rare), 1e-9);
    SPIEL_CHECK_GT(gumbel_rare, 0.30);
    SPIEL_CHECK_GT(gumbel_rare, 0.08);
  }

  // 3. Verify EvaluateSHStage1Gate selection/rejection aligns with
  //    log(pi_c) + gumbel_q_scale * Q_c.
  {
    // 3 candidates: raw (0.95), challenger A (0.048, Q diff +0.20), rare B (0.002, Q diff +0.25).
    // With gumbel_q_scale = 20.0:
    //   pen_A = log(0.95 / 0.048) / 20 ~ 0.1493 -> adv_A = 0.20 - 0.1493 = +0.0507 > 0
    //   pen_B = log(0.95 / 0.002) / 20 ~ 0.3082 -> adv_B = 0.25 - 0.3082 = -0.0582 < 0
    // Under legacy clamped (weight=0.02), B had pen = 0.08 so B beat A (0.17 vs 0.1403);
    // under Gumbel, A wins and B is penalized properly.
    const std::vector<double> priors = {0.95, 0.048, 0.002};
    const std::vector<std::vector<double>> rollouts = {
        std::vector<double>(16, 0.0),
        std::vector<double>(16, 0.20),
        std::vector<double>(16, 0.25),
    };
    SHStage2Config sh_cfg;
    sh_cfg.gumbel_q_scale = 20.0;

    std::vector<double> gumbel_pen(3, 0.0);
    std::vector<double> legacy_pen(3, 0.0);
    for (size_t i = 1; i < 3; ++i) {
      gumbel_pen[i] = ComputePriorPenaltyForCandidate(priors[0], priors[i], 0.02, 20.0);
      legacy_pen[i] = ComputePriorPenaltyForCandidate(priors[0], priors[i], 0.02, 0.0);
    }

    const auto gate_legacy = EvaluateSHStage1Gate(
        rollouts, 16, priors, legacy_pen, /*stage1_high_conf_prior_skip=*/0.0,
        /*full_clock_stage2=*/true, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, SHStage2Config{});
    SPIEL_CHECK_EQ(gate_legacy.best_c_idx, 2u);
    SPIEL_CHECK_FALSE(gate_legacy.should_early_stop);

    const auto gate_gumbel = EvaluateSHStage1Gate(
        rollouts, 16, priors, gumbel_pen, /*stage1_high_conf_prior_skip=*/0.0,
        /*full_clock_stage2=*/true, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, sh_cfg);
    SPIEL_CHECK_EQ(gate_gumbel.best_c_idx, 1u);
    SPIEL_CHECK_FALSE(gate_gumbel.should_early_stop);

    // If only rare B (+0.25) challenges raw (0.95 vs 0.002), Gumbel rejects B on
    // non-full_clock_stage2 because log(0.002) + 20*0.25 < log(0.95) + 20*0.0.
    const std::vector<double> two_priors = {0.95, 0.002};
    const std::vector<std::vector<double>> two_rollouts = {
        std::vector<double>(16, 0.0),
        std::vector<double>(16, 0.25),
    };
    const std::vector<double> two_pen = {
        0.0, ComputePriorPenaltyForCandidate(0.95, 0.002, 0.02, 20.0)};
    const auto gate_reject = EvaluateSHStage1Gate(
        two_rollouts, 16, two_priors, two_pen, /*stage1_high_conf_prior_skip=*/0.0,
        /*full_clock_stage2=*/false, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, sh_cfg);
    SPIEL_CHECK_TRUE(gate_reject.should_early_stop);

    // End-to-end SuccessiveHalvingRolloutSearchDecision respects gumbel_q_scale.
    const std::vector<Action> actions = {10, 11};
    std::vector<std::vector<double>> table(2, std::vector<double>(48, 0.0));
    for (int r = 0; r < 48; ++r) table[1][r] = 0.25;
    auto eval = std::make_shared<TablePriorEvaluator>(
        std::unordered_map<Action, double>{{10, 0.95}, {11, 0.002}});
    MultiActionWorldTableState s_legacy(game, actions, table);
    SHStage2Config sh_legacy;
    sh_legacy.min_override_margin = 0.05;
    sh_legacy.gumbel_q_scale = 0.0;
    const auto res_legacy = SuccessiveHalvingRolloutSearchDecision(
        s_legacy, 0, nullptr, {eval}, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/707ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/-1.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/16,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/false,
        /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0,
        nullptr, false, 0.0, true, {}, kInvalidAction, nullptr, nullptr,
        nullptr, false, sh_legacy);
    SPIEL_CHECK_TRUE(res_legacy.overridden);
    SPIEL_CHECK_EQ(res_legacy.action, 11);

    MultiActionWorldTableState s_gumbel(game, actions, table);
    SHStage2Config sh_gumbel;
    sh_gumbel.min_override_margin = 0.05;
    sh_gumbel.gumbel_q_scale = 20.0;
    const auto res_gumbel = SuccessiveHalvingRolloutSearchDecision(
        s_gumbel, 0, nullptr, {eval}, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/707ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/-1.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/16,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/false,
        /*prior_log_ratio_weight=*/0.02, /*stage1_high_conf_prior_skip=*/0.0,
        nullptr, false, 0.0, true, {}, kInvalidAction, nullptr, nullptr,
        nullptr, false, sh_gumbel);
    SPIEL_CHECK_FALSE(res_gumbel.overridden);
    SPIEL_CHECK_EQ(res_gumbel.action, 10);
  }

  // 4. Config defaults and DuneAdaptiveRolloutSession round-trip.
  {
    const SHStage2Config sh_def{};
    SPIEL_CHECK_FLOAT_NEAR(sh_def.gumbel_q_scale, 0.0, 1e-12);
    const auto sess_def = DuneSearchSessionConfig::Superhuman();
    SPIEL_CHECK_FLOAT_NEAR(sess_def.gumbel_q_scale, 0.0, 1e-12);
  }
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_gumbel_session_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }
    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261205ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
    SPIEL_CHECK_FLOAT_NEAR(session.gumbel_q_scale(), 0.0, 1e-12);
    DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
    cfg.gumbel_q_scale = 20.0;
    session.ApplySessionConfig(cfg);
    SPIEL_CHECK_FLOAT_NEAR(session.gumbel_q_scale(), 20.0, 1e-12);
    const DuneSearchSessionConfig roundtrip = session.GetSessionConfig();
    SPIEL_CHECK_FLOAT_NEAR(roundtrip.gumbel_q_scale, 20.0, 1e-12);
    session.set_gumbel_q_scale(-5.0);
    SPIEL_CHECK_FLOAT_NEAR(session.gumbel_q_scale(), 0.0, 1e-12);
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void LearnedOpponentBeliefSirDeterminizationTest(
    const std::shared_ptr<const Game>& game) {
  std::unique_ptr<State> state = game->NewInitialState();
  auto* dune = dynamic_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune != nullptr);
  for (int step = 0;
       step < 200 && !state->IsTerminal() &&
       dune->phase() != GamePhase::kAgentTurns;
       ++step) {
    if (state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    } else {
      const auto leg = state->LegalActions();
      if (leg.empty()) break;
      state->ApplyAction(leg.front());
    }
  }
  while (state->IsChanceNode() && !state->IsTerminal()) {
    state->ApplyAction(state->ChanceOutcomes().front().first);
  }
  SPIEL_CHECK_TRUE(!dune->IsTerminal());
  SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
  SPIEL_CHECK_FALSE(dune->GetPlayerHandForTesting(1).empty());
  SPIEL_CHECK_FALSE(dune->GetPlayerDrawDeckForTesting(1).empty());

  dune->SetPlayerIntrigueHandForTesting(0, {1});
  dune->SetPlayerIntrigueHandForTesting(1, {0});
  dune->SetPlayerIntrigueHandForTesting(2, {2});
  dune->SetPlayerIntrigueHandForTesting(3, {3});
  dune->SetIntrigueDrawDeckForTesting({5, 14, 20, 29, 43});

  // Identify a card in opponent 1's hidden hand+draw pool (preferring unique/low count).
  int favored_card = -1;
  {
    std::mt19937_64 tmp_rng(777ULL);
    auto rf = [&tmp_rng]() {
      return std::generate_canonical<double, 53>(tmp_rng);
    };
    auto probe = dune->ResampleFromInfostate(0, rf);
    auto* pd = dynamic_cast<DuneImperiumState*>(probe.get());
    SPIEL_CHECK_TRUE(pd != nullptr);
    const auto& h1 = pd->GetPlayerHandForTesting(1);
    const auto& d1 = pd->GetPlayerDrawDeckForTesting(1);
    for (int c : h1) {
      const int cnt = static_cast<int>(std::count(h1.begin(), h1.end(), c) +
                                       std::count(d1.begin(), d1.end(), c));
      if (cnt == 1) {
        favored_card = c;
        break;
      }
    }
    if (favored_card < 0 && !h1.empty()) {
      favored_card = h1.front();
    }
  }
  SPIEL_CHECK_GE(favored_card, 0);

  IntrigueBeliefConfig sir_cfg;
  sir_cfg.use_learned_belief = true;
  sir_cfg.learned_sir_candidates = 16;
  sir_cfg.learned_temperature = 0.4;
  sir_cfg.has_learned_logits = true;
  sir_cfg.learned_logits.fill(-4.0f);
  sir_cfg.learned_logits[favored_card] = 6.0f;
  sir_cfg.learned_logits[kLearnedBeliefCardIds + 0] = 6.0f;

  IntrigueBeliefConfig uni_cfg = sir_cfg;
  uni_cfg.use_learned_belief = false;

  int sir_hits = 0;
  int uni_hits = 0;
  const auto obs_hand_before = dune->GetPlayerHandForTesting(0);
  for (int t = 0; t < 80; ++t) {
    const uint64_t seed = 9000ULL + static_cast<uint64_t>(t);
    auto w_sir = SampleBeliefGuidedWorld(*dune, 0, &sir_cfg, seed);
    auto w_uni = SampleBeliefGuidedWorld(*dune, 0, &uni_cfg, seed);
    SPIEL_CHECK_TRUE(w_sir != nullptr && w_uni != nullptr);
    auto* ds = dynamic_cast<DuneImperiumState*>(w_sir.get());
    auto* du = dynamic_cast<DuneImperiumState*>(w_uni.get());
    SPIEL_CHECK_TRUE(ds->GetPlayerHandForTesting(0) == obs_hand_before);

    const auto& sh1 = ds->GetPlayerHandForTesting(1);
    const auto& uh1 = du->GetPlayerHandForTesting(1);
    const auto& si1 = ds->GetIntrigueHandForTesting(1);
    const auto& ui1 = du->GetIntrigueHandForTesting(1);
    if (std::find(sh1.begin(), sh1.end(), favored_card) != sh1.end() &&
        std::find(si1.begin(), si1.end(), 0) != si1.end()) {
      ++sir_hits;
    }
    if (std::find(uh1.begin(), uh1.end(), favored_card) != uh1.end() &&
        std::find(ui1.begin(), ui1.end(), 0) != ui1.end()) {
      ++uni_hits;
    }
  }
  SPIEL_CHECK_GT(sir_hits, uni_hits);
}

class SubgameLeafTestEvaluator : public open_spiel::algorithms::Evaluator {
 public:
  SubgameLeafTestEvaluator(Player hero, Action favored_history_action)
      : hero_(hero), favored_action_(favored_history_action) {}

  std::vector<double> Evaluate(const State& state) override {
    const auto hist = state.History();
    const bool played_favored =
        std::find(hist.begin(), hist.end(), favored_action_) != hist.end();
    std::vector<double> vals(kNumPlayers, played_favored ? -0.2 : 0.1);
    if (hero_ >= 0 && hero_ < kNumPlayers) {
      vals[hero_] = played_favored ? 0.6 : -0.3;
    }
    return vals;
  }

  ActionsAndProbs Prior(const State& state) override {
    const auto leg = state.LegalActions();
    ActionsAndProbs out;
    out.reserve(leg.size());
    const double p = leg.empty() ? 0.0 : (1.0 / static_cast<double>(leg.size()));
    for (Action a : leg) {
      out.push_back({a, p});
    }
    return out;
  }

 private:
  Player hero_;
  Action favored_action_;
};

void NarrowEndgameSafeSubgameResolverTest(
    const std::shared_ptr<const Game>& game) {
  std::unique_ptr<State> state = game->NewInitialState();
  auto* dune = dynamic_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune != nullptr);
  for (int step = 0;
       step < 200 && !state->IsTerminal() &&
       dune->phase() != GamePhase::kAgentTurns;
       ++step) {
    if (state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    } else {
      const auto leg = state->LegalActions();
      if (leg.empty()) break;
      state->ApplyAction(leg.front());
    }
  }
  while (state->IsChanceNode() && !state->IsTerminal()) {
    state->ApplyAction(state->ChanceOutcomes().front().first);
  }
  SPIEL_CHECK_TRUE(!dune->IsTerminal());
  SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
  const Player hero = dune->CurrentPlayer();
  SPIEL_CHECK_GE(hero, 0);

  // Non-combat state or disabled config must not be eligible.
  EndgameSubgameResolveConfig off_cfg;
  SPIEL_CHECK_FALSE(IsEligibleEndgameCombatSubgame(*state, hero, off_cfg));

  dune->SetPhaseForTesting(GamePhase::kCombat);
  dune->SetPlayerTroopsInCombatForTesting(hero, 2);
  dune->SetPlayerTroopsInCombatForTesting((hero + 1) % 4, 2);
  dune->SetPlayerIntrigueHandForTesting(hero, {0});  // 0 = Ambush (kCombat)
  const auto leg = state->LegalActions();
  const Action ambush_act = kActionPlayIntrigueCombatCard0 + 0;
  SPIEL_CHECK_TRUE(std::find(leg.begin(), leg.end(), ambush_act) != leg.end());
  SPIEL_CHECK_TRUE(
      std::find(leg.begin(), leg.end(), kActionCombatPass) != leg.end());

  // Low VP + high threshold -> ineligible.
  dune->SetPlayerVpForTesting(hero, 1);
  EndgameSubgameResolveConfig gate_cfg;
  gate_cfg.enabled = true;
  gate_cfg.min_round = 9;
  gate_cfg.min_max_vp = 7;
  SPIEL_CHECK_FALSE(IsEligibleEndgameCombatSubgame(*state, hero, gate_cfg));

  // Endgame VP >= 7 -> eligible!
  dune->SetPlayerVpForTesting(hero, 8);
  SPIEL_CHECK_TRUE(IsEligibleEndgameCombatSubgame(*state, hero, gate_cfg));

  gate_cfg.num_belief_worlds = 4;
  gate_cfg.max_tree_depth = 6;
  gate_cfg.max_iterations = 24;
  gate_cfg.pkl_lambda = 0.5;
  gate_cfg.min_override_margin = 0.05;

  SubgameLeafTestEvaluator eval(hero, ambush_act);
  const ActionsAndProbs root_prior = {{kActionCombatPass, 0.8}, {ambush_act, 0.2}};
  const auto res = ResolveEndgameCombatSubgame(
      *state, hero, gate_cfg, &eval, /*belief_cfg=*/nullptr, root_prior,
      /*baseline_action=*/kActionCombatPass, 4242ULL);
  SPIEL_CHECK_TRUE(res.solved);
  SPIEL_CHECK_TRUE(res.overrode);
  SPIEL_CHECK_EQ(res.chosen_action, ambush_act);
  double p_sum = 0.0;
  for (const auto& ap : res.resolved_policy) {
    SPIEL_CHECK_TRUE(std::isfinite(ap.second) && ap.second > 0.0);
    p_sum += ap.second;
  }
  SPIEL_CHECK_FLOAT_NEAR(p_sum, 1.0, 1e-6);

  // Tight safety gate blocks override when threshold exceeds value gain.
  gate_cfg.min_override_margin = 2.0;
  const auto res_safe = ResolveEndgameCombatSubgame(
      *state, hero, gate_cfg, &eval, /*belief_cfg=*/nullptr, root_prior,
      /*baseline_action=*/kActionCombatPass, 4242ULL);
  SPIEL_CHECK_TRUE(res_safe.solved);
  SPIEL_CHECK_FALSE(res_safe.overrode);
  SPIEL_CHECK_EQ(res_safe.chosen_action, kActionCombatPass);
}

void TimeBudget75sAndStockfishAllocationTest(
    const std::shared_ptr<const Game>& game) {
  auto build_agent_space_state = [&](int card_id, int garrison_troops) {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0; steps < 1000; ++steps) {
      if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
          state->CurrentPlayer() == 0) {
        break;
      }
      state->ApplyAction(state->IsChanceNode()
                             ? state->ChanceOutcomes().front().first
                             : state->LegalActions().front());
    }
    dune->SetTroopsForTesting(0, garrison_troops, 0);
    dune->SetPlayerSpiceForTesting(0, 0);
    dune->SetPlayerSolariForTesting(0, 0);
    dune->SetPlayerWaterForTesting(0, 0);
    dune->SetSpecimensForTesting(0, 0);
    dune->SetPlayerIntriguesForTesting(0, {});
    dune->SetAtomicsUsedForTesting(0, true);
    dune->SetPlayerHandForTesting(0, {card_id});
    const auto legals = state->LegalActions();
    Action card_act = kInvalidAction;
    for (Action a : legals) {
      if (IsSelectAgentCardAction(a)) {
        card_act = a;
        break;
      }
    }
    SPIEL_CHECK_NE(card_act, kInvalidAction);
    state->ApplyAction(card_act);
    while (!state->IsTerminal() && state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    }
    const auto post_card_legals = state->LegalActions();
    if (std::find(post_card_legals.begin(), post_card_legals.end(),
                  kActionPlayAgentSolo) != post_card_legals.end()) {
      state->ApplyAction(kActionPlayAgentSolo);
      while (!state->IsTerminal() && state->IsChanceNode()) {
        state->ApplyAction(state->ChanceOutcomes().front().first);
      }
    }
    return state;
  };

  auto build_reveal_state = [&](int persuasion) {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0; steps < 1000; ++steps) {
      if (!state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
          state->CurrentPlayer() == 0) {
        break;
      }
      state->ApplyAction(state->IsChanceNode()
                             ? state->ChanceOutcomes().front().first
                             : state->LegalActions().front());
    }
    dune->SetTroopsForTesting(0, 0, 0);
    dune->SetPlayerSpiceForTesting(0, 0);
    dune->SetPlayerSolariForTesting(0, 0);
    dune->SetPlayerWaterForTesting(0, 0);
    dune->SetSpecimensForTesting(0, 0);
    dune->SetPlayerIntriguesForTesting(0, {});
    dune->SetAtomicsUsedForTesting(0, true);
    dune->SetPlayerHandForTesting(0, {});
    const auto pre_legals = state->LegalActions();
    SPIEL_CHECK_TRUE(std::find(pre_legals.begin(), pre_legals.end(),
                               kActionReveal) != pre_legals.end());
    state->ApplyAction(kActionReveal);
    while (!state->IsTerminal() && state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    }
    dune->SetImperiumRowForTesting({
        kCardKwisatzHaderach, kCardKwisatzHaderach, kCardKwisatzHaderach,
        kCardKwisatzHaderach, kCardKwisatzHaderach});
    dune->SetTleilaxuRowForTesting({});
    dune->SetPlayerPersuasionForTesting(0, persuasion);
    const auto rev_legals = state->LegalActions();
    SPIEL_CHECK_TRUE(
        std::find(rev_legals.begin(), rev_legals.end(),
                  kActionBuyReserveArrakisLiaison) != rev_legals.end());
    return state;
  };

  // Build 0-followup Agent state and prior favoring 0-followup spaces.
  auto agent_0 = build_agent_space_state(kCardDiplomacy, /*garrison_troops=*/0);
  auto* dune_0 = static_cast<DuneImperiumState*>(agent_0.get());
  dune_0->SetAgentSpaceOwnerForTesting(3, 1);  // Foldspace
  dune_0->SetAgentSpaceOwnerForTesting(5, 1);  // Secrets
  dune_0->SetAgentSpaceOwnerForTesting(6, 1);  // Hardy Warriors
  dune_0->SetAgentSpaceOwnerForTesting(7, 1);  // Stillsuits
  FixedPriorEvaluator uniform_eval(/*tied=*/true);
  std::unordered_map<Action, double> zero_weights;
  int zero_count = 0;
  for (Action a : agent_0->LegalActions()) {
    if (!IsBoardSpaceAction(a)) continue;
    const auto br = dune_search_session_internal::CountBranchSearchedWeighted(
        *agent_0, 0, &uniform_eval, dune_0->GetPlayerCardsInHand(0), 0, a,
        kInvalidAction, kInvalidAction, 3, 0.0, true);
    if (br.raw_rem_count == 0) {
      zero_weights[a] = 1.0;
      zero_count++;
      if (zero_count >= 5) break;
    }
  }
  SPIEL_CHECK_GE(zero_count, 1);
  TablePriorEvaluator eval_zero(zero_weights);
  const auto agent_0_legal = agent_0->LegalActions();
  const auto agent_0_prior = eval_zero.Prior(*agent_0);

  auto rev_1buy = build_reveal_state(/*persuasion=*/2);
  auto* dune_rev_1 = static_cast<DuneImperiumState*>(rev_1buy.get());
  auto rev_2buy = build_reveal_state(/*persuasion=*/4);
  auto* dune_rev_2 = static_cast<DuneImperiumState*>(rev_2buy.get());
  TablePriorEvaluator eval_buy(
      {{kActionBuyReserveArrakisLiaison, 0.90}, {kActionEndTurn, 0.10}});
  const auto rev_1_legal = rev_1buy->LegalActions();
  const auto rev_1_prior = eval_buy.Prior(*rev_1buy);
  const auto rev_2_legal = rev_2buy->LegalActions();
  const auto rev_2_prior = eval_buy.Prior(*rev_2buy);

  // 1. Legacy defaults still enforce 49.2 s / 30 s / 320 caps and no extension.
  {
    DuneSearchResult r_agent;
    double target_agent = 0.0;
    double ext_agent = 0.0;
    int ref_agent = 0;
    dune_search_session_internal::V1TimeBudgetOptions legacy_opts;
    dune_search_session_internal::PlanV1SearchBudget(
        *agent_0, *dune_0, 0, agent_0_legal, agent_0_prior,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_zero, r_agent, target_agent, ref_agent,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, legacy_opts,
        &ext_agent);
    SPIEL_CHECK_FLOAT_NEAR(target_agent, 49200.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(ext_agent, target_agent, 1e-6);
    SPIEL_CHECK_EQ(ref_agent, 320);

    DuneSearchResult r_rev;
    double target_rev = 0.0;
    double ext_rev = 0.0;
    int ref_rev = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *rev_1buy, *dune_rev_1, 0, rev_1_legal, rev_1_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_buy, r_rev, target_rev, ref_rev,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, legacy_opts,
        &ext_rev);
    SPIEL_CHECK_FLOAT_NEAR(target_rev, 30000.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(ext_rev, target_rev, 1e-6);
    SPIEL_CHECK_EQ(ref_rev, 320);
  }

  // 2. Lifted caps (82,000 ms, 640 ref rollouts) break old 49.2 s / 30 s / 320 ceilings.
  {
    dune_search_session_internal::V1TimeBudgetOptions lifted_opts;
    lifted_opts.max_agent_decision_ms = 82000.0;
    lifted_opts.max_other_decision_ms = 82000.0;
    lifted_opts.stage1_max_ref_rollouts = 640;

    DuneSearchResult r_agent;
    double target_agent = 0.0;
    int ref_agent = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *agent_0, *dune_0, 0, agent_0_legal, agent_0_prior,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_zero, r_agent, target_agent, ref_agent,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, lifted_opts);
    SPIEL_CHECK_GT(target_agent, 70000.0);
    SPIEL_CHECK_GT(ref_agent, 320);

    DuneSearchResult r_rev;
    double target_rev = 0.0;
    int ref_rev = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *rev_1buy, *dune_rev_1, 0, rev_1_legal, rev_1_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_buy, r_rev, target_rev, ref_rev,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, lifted_opts);
    SPIEL_CHECK_GT(target_rev, 70000.0);
    SPIEL_CHECK_GT(ref_rev, 320);
  }

  // 3. Confidence/stakes-weighted remaining-prompt allocation + 5. Close-root extension.
  {
    auto agent_1 =
        build_agent_space_state(kCardReconnaissance, /*garrison_troops=*/2);
    auto* dune_1 = static_cast<DuneImperiumState*>(agent_1.get());
    Action a_one = kInvalidAction;
    const Action sub_a0 = kActionCombatCommit0;
    const Action sub_a1 = kActionCombatCommit0 + 1;
    for (Action a : agent_1->LegalActions()) {
      if (!IsBoardSpaceAction(a)) continue;
      const auto br = dune_search_session_internal::CountBranchSearchedWeighted(
          *agent_1, 0, &uniform_eval, dune_1->GetPlayerCardsInHand(0), 0, a,
          kInvalidAction, kInvalidAction, 3, 0.0, true);
      if (br.raw_rem_count == 1) {
        auto sim = agent_1->Clone();
        sim->ApplyAction(a);
        while (!sim->IsTerminal() && sim->IsChanceNode()) {
          sim->ApplyAction(sim->ChanceOutcomes().front().first);
        }
        const auto sub_legals = sim->LegalActions();
        if (sim->CurrentPlayer() == 0 &&
            std::find(sub_legals.begin(), sub_legals.end(), sub_a0) !=
                sub_legals.end() &&
            std::find(sub_legals.begin(), sub_legals.end(), sub_a1) !=
                sub_legals.end()) {
          a_one = a;
          break;
        }
      }
    }
    SPIEL_CHECK_NE(a_one, kInvalidAction);

    TablePriorEvaluator eval_high_conf = [&]() {
      std::unordered_map<Action, double> w{
          {a_one, 0.90}, {sub_a0, 0.98}, {sub_a1, 0.005}};
      int zc = 0;
      for (Action a : agent_1->LegalActions()) {
        if (a == a_one || !IsBoardSpaceAction(a)) continue;
        const auto br0 = dune_search_session_internal::CountBranchSearchedWeighted(
            *agent_1, 0, &uniform_eval, dune_1->GetPlayerCardsInHand(0), 0, a,
            kInvalidAction, kInvalidAction, 1, 0.0, true);
        if (br0.raw_rem_count == 0) {
          w[a] = 0.02;
          if (++zc >= 4) break;
        }
      }
      return TablePriorEvaluator(std::move(w));
    }();
    TablePriorEvaluator eval_uncertain(
        {{a_one, 0.90}, {sub_a0, 0.50}, {sub_a1, 0.50}});
    for (Action b : agent_1->LegalActions()) {
      if (b != a_one && IsBoardSpaceAction(b) && b >= 600 && b < 622 &&
          agent_1->LegalActions().size() > 1) {
        const auto br_b = dune_search_session_internal::CountBranchSearchedWeighted(
            *agent_1, 0, &eval_high_conf, dune_1->GetPlayerCardsInHand(0), 0, b,
            kInvalidAction, kInvalidAction, 2, 0.95, true,
            /*stakes_weighted=*/true);
        if (br_b.weighted_rem > 0.25) {
          dune_1->SetAgentSpaceOwnerForTesting(b - 600, 1);
        }
      }
    }
    const auto a1_legal = agent_1->LegalActions();
    const auto a1_prior_hc = eval_high_conf.Prior(*agent_1);
    const auto a1_prior_unc = eval_uncertain.Prior(*agent_1);

    dune_search_session_internal::V1TimeBudgetOptions unweighted_opts;
    unweighted_opts.max_agent_decision_ms = 82000.0;
    unweighted_opts.max_other_decision_ms = 82000.0;
    unweighted_opts.use_weighted_rem_budget = false;
    unweighted_opts.close_root_time_ext_factor = 1.4;

    DuneSearchResult r_unw;
    double target_unw = 0.0;
    double ext_unw = 0.0;
    int ref_unw = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *agent_1, *dune_1, 0, a1_legal, a1_prior_hc,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_high_conf, r_unw, target_unw, ref_unw,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, unweighted_opts,
        &ext_unw);
    SPIEL_CHECK_LE(target_unw, 0.54 * 82000.0 + 1.0);
    const double usable_ms = 0.980 * 82000.0;
    const double expected_floor = std::max(3500.0 * 1.0, 0.22 * usable_ms);
    SPIEL_CHECK_GT(ext_unw, target_unw);
    SPIEL_CHECK_GE(usable_ms - ext_unw, expected_floor - 1e-6);

    dune_search_session_internal::V1TimeBudgetOptions weighted_opts =
        unweighted_opts;
    weighted_opts.use_weighted_rem_budget = true;

    DuneSearchResult r_whc;
    double target_whc = 0.0;
    int ref_whc = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *agent_1, *dune_1, 0, a1_legal, a1_prior_hc,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_high_conf, r_whc, target_whc, ref_whc,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, weighted_opts);
    SPIEL_CHECK_GT(target_whc, 0.80 * 82000.0);

    DuneSearchResult r_wunc;
    double target_wunc = 0.0;
    int ref_wunc = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *agent_1, *dune_1, 0, a1_legal, a1_prior_unc,
        /*is_agent_turn_phase=*/true, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_uncertain, r_wunc, target_wunc, ref_wunc,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, weighted_opts);
    SPIEL_CHECK_LT(target_wunc, 0.65 * 82000.0);
  }

  // 4. Reveal-turn lookahead keeps > 70 s for 1 buy and splits cleanly for 2 buys.
  {
    dune_search_session_internal::V1TimeBudgetOptions rev_opts;
    rev_opts.max_other_decision_ms = 82000.0;
    rev_opts.enable_reveal_turn_lookahead = true;

    DuneSearchResult r_rev1;
    double target_rev1 = 0.0;
    int ref_rev1 = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *rev_1buy, *dune_rev_1, 0, rev_1_legal, rev_1_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_buy, r_rev1, target_rev1, ref_rev1,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, rev_opts);
    SPIEL_CHECK_GT(target_rev1, 70000.0);

    DuneSearchResult r_rev2;
    double target_rev2 = 0.0;
    int ref_rev2 = 0;
    dune_search_session_internal::PlanV1SearchBudget(
        *rev_2buy, *dune_rev_2, 0, rev_2_legal, rev_2_prior,
        /*is_agent_turn_phase=*/false, /*full_search=*/true,
        /*superhuman_mode=*/true, /*is_cuda=*/true, /*reserve_ms=*/8000.0,
        /*reference_rollouts_per_action=*/64,
        /*available_after_reserve_ms=*/82000.0, /*remaining_time_ms=*/90000.0,
        /*round_ms_est=*/6.0, &eval_buy, r_rev2, target_rev2, ref_rev2,
        /*rollout_num_blocks=*/12, /*rollout_is_ftt=*/true, rev_opts);
    SPIEL_CHECK_LT(target_rev2, 0.65 * 82000.0);
  }

  // 5. ShouldExtendCloseRootStage2 unit behavior.
  {
    SPIEL_CHECK_TRUE(ShouldExtendCloseRootStage2(0.08, 0.05, 0.12));
    SPIEL_CHECK_TRUE(ShouldExtendCloseRootStage2(-0.02, 0.05, 0.12));
    SPIEL_CHECK_FALSE(ShouldExtendCloseRootStage2(-0.15, 0.05, 0.12));
  }

  // 6. DuneAdaptiveRolloutSession ApplySessionConfig / GetSessionConfig round-trip & clamping.
  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_time_budget_session_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }
    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261208ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);

    DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
    cfg.max_agent_decision_ms = 75000.0;
    cfg.max_other_decision_ms = 68000.0;
    cfg.max_leader_decision_ms = 40000.0;
    cfg.stage1_max_ref_rollouts = 640;
    cfg.stage1_top_k = 7;
    cfg.stage1_budget_frac = 0.40;
    cfg.use_weighted_rem_budget = true;
    cfg.enable_reveal_turn_lookahead = true;
    cfg.close_root_time_ext_factor = 1.35;
    cfg.close_root_s1_gap = 0.10;
    cfg.enable_learned_opponent_belief = true;
    cfg.learned_belief_min_round = 6;
    cfg.learned_belief_on_purchases = true;
    session.ApplySessionConfig(cfg);

    const DuneSearchSessionConfig rt = session.GetSessionConfig();
    SPIEL_CHECK_FLOAT_NEAR(rt.max_agent_decision_ms, 75000.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(rt.max_other_decision_ms, 68000.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(rt.max_leader_decision_ms, 40000.0, 1e-6);
    SPIEL_CHECK_EQ(rt.stage1_max_ref_rollouts, 640);
    SPIEL_CHECK_EQ(rt.stage1_top_k, 7);
    SPIEL_CHECK_FLOAT_NEAR(rt.stage1_budget_frac, 0.40, 1e-9);
    SPIEL_CHECK_TRUE(rt.use_weighted_rem_budget);
    SPIEL_CHECK_TRUE(rt.enable_reveal_turn_lookahead);
    SPIEL_CHECK_FLOAT_NEAR(rt.close_root_time_ext_factor, 1.35, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(rt.close_root_s1_gap, 0.10, 1e-9);
    SPIEL_CHECK_TRUE(rt.enable_learned_opponent_belief);
    SPIEL_CHECK_EQ(rt.learned_belief_min_round, 6);
    SPIEL_CHECK_TRUE(rt.learned_belief_on_purchases);

    session.set_max_agent_decision_ms(10.0);
    session.set_max_other_decision_ms(50.0);
    session.set_max_leader_decision_ms(20.0);
    session.set_stage1_max_ref_rollouts(1);
    session.set_stage1_top_k(1);
    session.set_stage1_budget_frac(0.99);
    session.set_close_root_time_ext_factor(5.0);
    session.set_close_root_s1_gap(-0.5);
    session.set_learned_belief_min_round(0);
    session.set_learned_belief_on_purchases(false);
    SPIEL_CHECK_FLOAT_NEAR(session.max_agent_decision_ms(), 1000.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(session.max_other_decision_ms(), 1000.0, 1e-6);
    SPIEL_CHECK_FLOAT_NEAR(session.max_leader_decision_ms(), 1000.0, 1e-6);
    SPIEL_CHECK_EQ(session.stage1_max_ref_rollouts(), 16);
    SPIEL_CHECK_EQ(session.stage1_top_k(), 2);
    SPIEL_CHECK_FLOAT_NEAR(session.stage1_budget_frac(), 0.75, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.close_root_time_ext_factor(), 2.0, 1e-9);
    SPIEL_CHECK_FLOAT_NEAR(session.close_root_s1_gap(), 0.0, 1e-9);
    SPIEL_CHECK_EQ(session.learned_belief_min_round(), 1);
    SPIEL_CHECK_FALSE(session.learned_belief_on_purchases());
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void NoSubstantiveCombatChoiceSkipsSearchTest(
    const std::shared_ptr<const Game>& game) {
  std::unique_ptr<State> state = game->NewInitialState();
  auto* dune = dynamic_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune != nullptr);
  for (int step = 0;
       step < 200 && !state->IsTerminal() &&
       dune->phase() != GamePhase::kAgentTurns;
       ++step) {
    if (state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    } else {
      const auto leg = state->LegalActions();
      if (leg.empty()) break;
      state->ApplyAction(leg.front());
    }
  }
  while (state->IsChanceNode() && !state->IsTerminal()) {
    state->ApplyAction(state->ChanceOutcomes().front().first);
  }
  SPIEL_CHECK_TRUE(!dune->IsTerminal());
  SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
  const Player hero = dune->CurrentPlayer();
  SPIEL_CHECK_GE(hero, 0);

  dune->SetLeaderForTesting(hero, static_cast<int>(LeaderId::kPaulAtreides));
  dune->SetPhaseForTesting(GamePhase::kCombat);
  dune->SetPlayerTroopsInCombatForTesting(hero, 1);
  dune->SetPlayerTroopsInCombatForTesting((hero + 1) % 4, 1);
  // Plot intrigue only (no combat intrigues): combat options must be pass + Paul peek only.
  dune->SetPlayerIntrigueHandForTesting(hero, {kIntrigueBribery});

  const auto legal = state->LegalActions();
  SPIEL_CHECK_EQ(legal.size(), 2u);
  SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(), kActionCombatPass) !=
                   legal.end());
  SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(),
                             kActionLeaderPeekPaul) != legal.end());
  SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(),
                             kActionFamilyAtomics) == legal.end());

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_no_combat_choice_skip_" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int previous_cpu_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const auto checkpoint = (temp_dir / "tiny.pt").string();
    auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
        kLegacyInformationStateSize, /*hidden_dim=*/16,
        kNumDistinctPlayerActions, /*num_blocks=*/1);
    {
      torch::NoGradGuard no_grad;
      for (auto& parameter : model->parameters()) parameter.zero_();
    }
    torch::save(model, checkpoint);
    {
      const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
      std::ofstream metadata(temp_dir / "tiny.json");
      metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
               << ",\"hidden_dim\":16,\"num_blocks\":1,"
               << "\"market_appendix_mode\":\"none\","
               << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
               << "\"enable_semantic_scorer\":false}\n";
    }
    DuneAdaptiveRolloutSession session(
        checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
        /*target_batch_size=*/16, /*seed=*/20261209ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
        /*max_inflight_worlds=*/4, /*num_evaluators=*/1);

    DuneSearchSessionConfig cfg = DuneSearchSessionConfig::Superhuman();
    session.ApplySessionConfig(cfg);
    const auto res_v1 = session.Search(*state, 42000.0);
    SPIEL_CHECK_EQ(res_v1.simulations_completed, 0);
    SPIEL_CHECK_TRUE(res_v1.used_fallback);

    session.DiscardPendingAction();
    cfg.search_v2 = true;
    session.ApplySessionConfig(cfg);
    const auto res_v2 = session.Search(*state, 42000.0);
    SPIEL_CHECK_EQ(res_v2.simulations_completed, 0);
    SPIEL_CHECK_TRUE(res_v2.used_fallback);
  } catch (...) {
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(previous_cpu_threads);
  std::filesystem::remove_all(temp_dir);
}

void HistoryReplayDivergenceSafetyTest(
    const std::shared_ptr<const Game>& game) {
  auto state = game->NewInitialState();
  auto* dune = dynamic_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune != nullptr);

  // Reproduce the Steam Bridge pre-game [t] injection: fill tech market
  // before initial setup deals tech slots so AdvanceInitialSetup skips those
  // 3 chance nodes, making state->History() omit the 3 tech deals.
  dune->SetTechMarketForTesting(0, kTechDisposalFacility);
  dune->SetTechMarketForTesting(1, kTechHoltzmanEngine);
  dune->SetTechMarketForTesting(2, kTechMinimicFilm);

  std::vector<std::unique_ptr<State>> all_pre_states;
  for (int steps = 0;
       steps < 400 && !state->IsTerminal() &&
       !( !state->IsChanceNode() && dune->phase() == GamePhase::kAgentTurns &&
          dune->GetCurrentRound() >= 2 );
       ++steps) {
    if (state->IsChanceNode()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    } else {
      const auto legal = state->LegalActions();
      SPIEL_CHECK_FALSE(legal.empty());
      all_pre_states.push_back(state->Clone());
      state->ApplyAction(legal.front());
    }
  }
  while (!state->IsTerminal() && state->IsChanceNode()) {
    state->ApplyAction(state->ChanceOutcomes().front().first);
  }
  SPIEL_CHECK_FALSE(state->IsTerminal());
  SPIEL_CHECK_GE(state->CurrentPlayer(), 0);
  const Player hero = state->CurrentPlayer();
  std::vector<const State*> past_ptrs;
  for (const auto& st : all_pre_states) {
    if (st && !st->IsChanceNode() && st->CurrentPlayer() == hero) {
      past_ptrs.push_back(st.get());
    }
  }
  SPIEL_CHECK_GE(past_ptrs.size(), 1u);

  // Must not throw SpielFatalError on diverged initial-setup history.
  const auto ev =
      ComputeOpponentIntrigueEvidenceFromHistory(*state, hero);
  for (int p = 0; p < 4; ++p) {
    SPIEL_CHECK_GE(ev.mean_age[p], 0.0);
    SPIEL_CHECK_GE(ev.close_passes[p], 0);
  }

  // Verify PredictFttOpponentBeliefsFromHistory returns false without external
  // history, and succeeds with finite logits when external history is supplied.
  dune_ftt::FttConfig ftt_cfg;
  ftt_cfg.d_model = 16;
  ftt_cfg.num_layers = 1;
  ftt_cfg.num_heads = 2;
  ftt_cfg.ffn_mult = 2;
  ftt_cfg.entity_embed_dim = 8;
  ftt_cfg.temporal_window = 4;
  ftt_cfg.use_privileged_critic = false;
  ftt_cfg.enable_q_head = false;
  ftt_cfg.opponent_belief_dim = dune_ftt::kFttOpponentBeliefDim;
  auto ftt_actor = std::make_shared<dune_ftt::DuneFttActorImpl>(ftt_cfg);
  ftt_actor->to(torch::kCPU);
  ftt_actor->eval();
  std::array<float, 3 * dune_ftt::kFttOpponentBeliefDim> logits{};
  const bool ok = dune_ftt::PredictFttOpponentBeliefsFromHistory(
      ftt_actor, ftt_cfg, torch::kCPU, torch::kFloat32, *state, hero, &logits);
  SPIEL_CHECK_FALSE(ok);

  dune_ftt::ExternalFttHistory ext_hist;
  SPIEL_CHECK_TRUE(dune_ftt::PopulateExternalFttHistory(
      hero, past_ptrs, *state, &ext_hist));
  const bool ext_ok = dune_ftt::PredictFttOpponentBeliefsFromHistory(
      ftt_actor, ftt_cfg, torch::kCPU, torch::kFloat32, *state, hero, &logits,
      &ext_hist);
  SPIEL_CHECK_TRUE(ext_ok);
  for (float v : logits) {
    SPIEL_CHECK_TRUE(std::isfinite(v));
  }

  // Build a child state extending anchor_state to test suffix extension parity.
  std::unique_ptr<State> child_state = state->Clone();
  if (!child_state->IsTerminal() && !child_state->IsChanceNode()) {
    const auto cl = child_state->LegalActions();
    if (!cl.empty()) {
      child_state->ApplyAction(cl.front());
      for (int s = 0; s < 200 && !child_state->IsTerminal(); ++s) {
        if (child_state->IsChanceNode()) {
          child_state->ApplyAction(child_state->ChanceOutcomes().front().first);
        } else if (child_state->CurrentPlayer() == hero) {
          break;
        } else {
          const auto ol = child_state->LegalActions();
          if (ol.empty()) break;
          child_state->ApplyAction(ol.front());
        }
      }
    }
  }
  const bool has_hero_child =
      (!child_state->IsTerminal() && !child_state->IsChanceNode() &&
       child_state->CurrentPlayer() == hero &&
       child_state->History().size() > state->History().size());

  const auto temp_dir = std::filesystem::temp_directory_path() /
      ("dune_ext_ftt_sync_" + std::to_string(getpid()) + "_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp_dir);
  const int prev_threads = at::get_num_threads();
  at::set_num_threads(1);
  try {
    const std::string ckpt_path = (temp_dir / "tiny_ext_ftt.pt").string();
    dune_ftt::SaveFttCheckpoint(ckpt_path, ftt_actor, nullptr, nullptr, ftt_cfg);

    DuneAdaptiveRolloutSession session(
        ckpt_path, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
        /*reference_rollouts_per_action=*/2, /*leader_rollouts=*/2,
        /*target_batch_size=*/4, /*seed=*/20261212ULL,
        /*use_successive_halving=*/true, /*fixed_top5_candidates=*/false,
        /*max_inflight_worlds=*/2, /*num_evaluators=*/1);
    const PolicyPriorDetails unsynced = session.PriorWithDetails(*state);
    SPIEL_CHECK_TRUE(unsynced.ok);
    SPIEL_CHECK_FALSE(session.ftt_root_history_synced());
    SPIEL_CHECK_EQ(session.ftt_root_history_steps(), 0);

    session.SetExternalFttHistory(hero, past_ptrs, *state);
    const PolicyPriorDetails synced = session.PriorWithDetails(*state);
    SPIEL_CHECK_TRUE(synced.ok);
    SPIEL_CHECK_TRUE(session.ftt_root_history_synced());
    SPIEL_CHECK_EQ(session.ftt_root_history_steps(),
                   static_cast<int>(past_ptrs.size()) + 1);

    if (has_hero_child) {
      SPIEL_CHECK_TRUE(dune_ftt::PredictFttOpponentBeliefsFromHistory(
          ftt_actor, ftt_cfg, torch::kCPU, torch::kFloat32, *child_state,
          hero, &logits, &ext_hist));
      const PolicyPriorDetails child_synced =
          session.PriorWithDetails(*child_state);
      SPIEL_CHECK_TRUE(child_synced.ok);
      SPIEL_CHECK_TRUE(session.ftt_root_history_synced());
      SPIEL_CHECK_EQ(session.ftt_root_history_steps(),
                     static_cast<int>(past_ptrs.size()) + 2);
    }

    DuneSearchConfig scfg;
    scfg.model_checkpoint_path = ckpt_path;
    scfg.max_simulations = 1;
    auto nn_eval = MakeDuneNNEvaluator(ckpt_path, "cpu");
    DuneSearchSession search_session(
        scfg, nn_eval, DuneSearchBudgetMode::kPolicyOnly);
    (void)search_session.Search(*state);
    search_session.DiscardPendingAction();
    SPIEL_CHECK_FALSE(search_session.ftt_root_history_synced());
    SPIEL_CHECK_EQ(search_session.ftt_root_history_steps(), 0);

    search_session.SetExternalFttHistory(hero, past_ptrs, *state);
    (void)search_session.Search(*state);
    search_session.DiscardPendingAction();
    SPIEL_CHECK_TRUE(search_session.ftt_root_history_synced());
    SPIEL_CHECK_EQ(search_session.ftt_root_history_steps(),
                   static_cast<int>(past_ptrs.size()) + 1);

    // Regression: fresh DuneSearchSession triggers ResetSession("new_placement_activation")
    // on the first kAgentPrimary Search() call and must still preserve external history.
    DuneSearchSession fresh_search_session(
        scfg, nn_eval, DuneSearchBudgetMode::kPolicyOnly);
    fresh_search_session.SetExternalFttHistory(hero, past_ptrs, *state);
    (void)fresh_search_session.Search(*state);
    fresh_search_session.DiscardPendingAction();
    SPIEL_CHECK_TRUE(fresh_search_session.ftt_root_history_synced());
    SPIEL_CHECK_EQ(fresh_search_session.ftt_root_history_steps(),
                   static_cast<int>(past_ptrs.size()) + 1);
  } catch (...) {
    at::set_num_threads(prev_threads);
    std::filesystem::remove_all(temp_dir);
    throw;
  }
  at::set_num_threads(prev_threads);
  std::filesystem::remove_all(temp_dir);
}

void CombatCommitDominancePruningTest(
    const std::shared_ptr<const Game>& game) {
  auto commit_action = [](int d, int t) -> Action {
    return kActionCombatCommit0 + d * 13 + t;
  };
  int non_intrigue_conflict_id = -1;
  int intrigue_conflict_id = -1;
  for (int cid = 0; cid < 30; ++cid) {
    const ConflictCard* c = FindConflictById(cid);
    if (c == nullptr) continue;
    bool has_intr = false;
    for (int rank = 0; rank < 3; ++rank) {
      const int nc = std::min(c->rewards[rank].num_choices, 4);
      for (int i = 0; i < nc; ++i) {
        if (c->rewards[rank].choices[i].intrigue_draws > 0) {
          has_intr = true;
        }
      }
    }
    if (has_intr && intrigue_conflict_id < 0) intrigue_conflict_id = cid;
    if (!has_intr && non_intrigue_conflict_id < 0) non_intrigue_conflict_id = cid;
  }
  SPIEL_CHECK_GE(non_intrigue_conflict_id, 0);
  SPIEL_CHECK_GE(intrigue_conflict_id, 0);

  auto prepare_clean_commit_state = [&](int garrison_t, int gained_t,
                                        int garrison_d = 0,
                                        int gained_d = 0) {
    auto state =
        BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetLeaderForTesting(0, static_cast<int>(LeaderId::kPaulAtreides));
    dune->SetPlayerAgentsRemainingForTesting(0, 0);
    dune->SetPlayerHandForTesting(0, {});
    dune->SetPlayerIntriguesForTesting(0, {});
    dune->SetTechTilesOwnedForTesting(0, {});
    dune->SetPlayerRevealedForTesting(0, false);
    dune->SetPlayerTroopsInCombatForTesting(0, 0);
    dune->SetPlayerDreadnoughtsInCombatForTesting(0, 0);
    dune->SetCombatCardBonusForTesting(0, 0);
    dune->SetCombatIntrigueBonusForTesting(0, 0);
    dune->SetSpecimensForTesting(0, 0);
    dune->SetCurrentConflictForTesting(non_intrigue_conflict_id);
    for (int opp = 1; opp < 4; ++opp) {
      dune->SetLeaderForTesting(opp, static_cast<int>(LeaderId::kPaulAtreides));
      dune->SetPlayerRevealedForTesting(opp, true);
      SPIEL_CHECK_FALSE(dune->IsPlayerRevealDone(opp));
      dune->SetPlayerTroopsInCombatForTesting(opp, 0);
      dune->SetPlayerDreadnoughtsInCombatForTesting(opp, 0);
      dune->SetCombatCardBonusForTesting(opp, 0);
      dune->SetCombatIntrigueBonusForTesting(opp, 0);
      dune->SetPlayerIntriguesForTesting(opp, {});
    }
    dune->SetPlayerTroopsInGarrisonForTesting(0, garrison_t);
    dune->SetPlayerTroopsGainedThisTurnForTesting(0, gained_t);
    dune->SetPlayerDreadnoughtsInGarrisonForTesting(0, garrison_d);
    dune->SetPlayerDreadnoughtsGainedThisTurnForTesting(0, gained_d);
    dune->BeginPendingCombatCommitForTesting(0);
    return state;
  };

  // Case 1: Unopposed 1st place (Round 4 Experimentation scenario).
  // Opponents revealed with 0 units, pending research reward = 1, agents = 0.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/1,
                                            /*garrison_d=*/1, /*gained_d=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPendingRewardResearchForTesting(0, 1);
    const auto legal = state->LegalActions();
    SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(), commit_action(1, 2)) !=
                     legal.end());
    const auto remap = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
    SPIEL_CHECK_EQ(remap.at(commit_action(1, 1)), commit_action(1, 0));
    SPIEL_CHECK_EQ(remap.at(commit_action(1, 2)), commit_action(1, 0));
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 0)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 1)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(1, 0)), 0u);

    TablePriorEvaluator eval({
        {commit_action(0, 2), 0.62},
        {commit_action(0, 1), 0.15},
        {commit_action(1, 0), 0.13},
        {commit_action(0, 0), 0.10},
    });
    const auto raw_prior = eval.Prior(*state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, legal);
    const auto setup = BuildSHCandidateSetup(
        *state, dune, /*search_player=*/0, legal, raw_prior, sorted, &eval,
        /*fixed_top_k=*/5, /*all_buy_candidates=*/false,
        /*rescue_optional_abilities=*/false, /*forced_include_action=*/kInvalidAction,
        MacroSpaceConfig{}, /*prior_log_ratio_weight=*/0.02,
        /*stage1_high_conf_prior_skip=*/0.95, &eval);
    SPIEL_CHECK_TRUE(std::find(setup.ordered_candidates.begin(),
                               setup.ordered_candidates.end(),
                               commit_action(0, 2)) ==
                     setup.ordered_candidates.end());
    SPIEL_CHECK_EQ(setup.ordered_candidates[0], commit_action(0, 1));
    SPIEL_CHECK_LT(std::abs(setup.candidate_priors[0] - 0.77), 1e-4);

    // Also verify FinalizeTreeReuseOrFallback refuses dominated commits even
    // when the inherited tree has high utility/visits on commit(0, 2).
    TurnSearchTree tree;
    for (int r = 0; r < 24; ++r) {
      tree.RecordRollout(commit_action(0, 2), {}, 2.0);
      tree.RecordRollout(commit_action(0, 1), {}, 1.0);
    }
    const ActionsAndProbs eff_prior =
        FoldDominatedCombatCommitPrior(raw_prior, remap);
    DuneSearchResult fb_res;
    fb_res.diagnostics.visit_counts.assign(legal.size(), 0);
    fb_res.diagnostics.q_values.assign(legal.size(), 0.0);
    dune_search_session_internal::FinalizeTreeReuseOrFallback(
        &tree, legal, commit_action(0, 1), eff_prior, /*search_v2=*/false,
        /*live_deadline_starved=*/false, 1000.0, 1000.0, fb_res, &remap);
    SPIEL_CHECK_NE(fb_res.diagnostics.selected_action, commit_action(0, 2));
    SPIEL_CHECK_EQ(fb_res.diagnostics.selected_action, commit_action(0, 1));
  }

  // Case 2: Locked 2nd place (cannot beat Opp 1=12 even with Dagger +1 sword).
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerTroopsInCombatForTesting(1, 6);  // 12 strength, 0 intrigues
    dune->SetPlayerHandForTesting(0, {kCardDagger, kCardConvincingArgument});
    const auto legal = state->LegalActions();
    const auto remap = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 0)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 1)), 0u);
  }

  // Case 3: Agents remaining > 0 blocks 2nd-place pruning.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerTroopsInCombatForTesting(1, 6);
    dune->SetPlayerAgentsRemainingForTesting(0, 1);
    const auto legal = state->LegalActions();
    const auto remap = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_TRUE(remap.empty());
  }

  // Case 4: Tie-for-1st denial preserved; solo-1st over-commit pruned.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/4, /*gained_t=*/4);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerTroopsInCombatForTesting(1, 2);  // 4 strength, 0 intrigues
    const auto legal = state->LegalActions();
    const auto remap = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 2)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 3)), 0u);
    SPIEL_CHECK_EQ(remap.at(commit_action(0, 4)), commit_action(0, 3));
  }

  // Case 5: Hopeless 4th place (Opp=12, 10, 8; all 0 intrigues).
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerTroopsInCombatForTesting(1, 6);  // 12
    dune->SetPlayerTroopsInCombatForTesting(2, 5);  // 10
    dune->SetPlayerTroopsInCombatForTesting(3, 4);  // 8
    const auto legal = state->LegalActions();
    const auto remap_no_intr = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap_no_intr.at(commit_action(0, 1)), commit_action(0, 0));
    SPIEL_CHECK_EQ(remap_no_intr.at(commit_action(0, 2)), commit_action(0, 0));

    // With combat intrigue (+2 max -> 4+2=6 < 8): t=1 preserved for intrigue
    // combat entry, t=2 still pruned to t=1.
    dune->SetPlayerIntriguesForTesting(0, {kIntrigueTiebreaker});
    const auto remap_with_intr = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap_with_intr.count(commit_action(0, 1)), 0u);
    SPIEL_CHECK_EQ(remap_with_intr.at(commit_action(0, 2)), commit_action(0, 1));
  }

  // Case 6: Opponent not finished revealing -> no pruning.
  {
    // (6a) Opponent 1 has not revealed yet.
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerRevealedForTesting(1, false);
    const auto legal = state->LegalActions();
    SPIEL_CHECK_TRUE(ComputeDominatedCombatCommitRemap(*dune, 0, legal).empty());

    // (6b) Opponent 1 has revealed=true and is currently in their reveal turn.
    auto active_rev_state =
        prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* active_rev_dune =
        static_cast<DuneImperiumState*>(active_rev_state.get());
    active_rev_dune->SetCurrentPlayerForTesting(1);
    SPIEL_CHECK_TRUE(active_rev_dune->IsPlayerInRevealTurn(1));
    SPIEL_CHECK_TRUE(
        ComputeDominatedCombatCommitRemap(*active_rev_dune, 0,
                                          active_rev_state->LegalActions())
            .empty());
  }

  // Case 7: Active opponent with intrigue.
  {
    // (7a) Opp 1 has 3 troops (6 str) + 1 intrigue -> opp_min = 0 -> no pruning.
    auto state_a = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune_a = static_cast<DuneImperiumState*>(state_a.get());
    dune_a->SetPlayerTroopsInCombatForTesting(1, 3);
    dune_a->SetPlayerIntriguesForTesting(1, {kIntrigueAmbush});
    SPIEL_CHECK_TRUE(
        ComputeDominatedCombatCommitRemap(*dune_a, 0, state_a->LegalActions())
            .empty());

    // (7b) Opp 1 has 7 troops (14 str) + 1 intrigue -> opp_min = 8 > 4.
    // d=1,t=1 NOT pruned into d=1,t=0 (protects against Cannon Turrets);
    // d=0,t=2 IS pruned into d=0,t=1.
    auto state_b = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0,
                                              /*garrison_d=*/1, /*gained_d=*/0);
    auto* dune_b = static_cast<DuneImperiumState*>(state_b.get());
    dune_b->SetPlayerTroopsInCombatForTesting(1, 7);
    dune_b->SetPlayerIntriguesForTesting(1, {kIntrigueAmbush});
    const auto remap_b =
        ComputeDominatedCombatCommitRemap(*dune_b, 0, state_b->LegalActions());
    SPIEL_CHECK_EQ(remap_b.count(commit_action(1, 1)), 0u);
    SPIEL_CHECK_EQ(remap_b.at(commit_action(0, 2)), commit_action(0, 1));
  }

  // Case 8: Multi-troop trigger guards and boundary preservation.
  {
    // Intrigues & Negotiated Withdrawal block pruning.
    for (int intr_id : {kIntrigueGruesomeSacrifice, kIntrigueEconomicPositioning,
                        kIntrigueStagedIncident, kIntrigueHarvestCells,
                        kIntrigueDiversion}) {
      auto state = prepare_clean_commit_state(/*garrison_t=*/3, /*gained_t=*/1);
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      dune->SetPlayerIntriguesForTesting(0, {intr_id});
      SPIEL_CHECK_TRUE(
          ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions())
              .empty());
    }
    {
      auto state = prepare_clean_commit_state(/*garrison_t=*/3, /*gained_t=*/1);
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      dune->SetPlayerHandForTesting(0, {kCardNegotiatedWithdrawal});
      SPIEL_CHECK_TRUE(
          ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions())
              .empty());
    }

    // Active Desert Ambush blocks pruning.
    {
      auto state = game->NewInitialState();
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      for (int steps = 0;
           steps < 400 && !state->IsTerminal() &&
           dune->phase() != GamePhase::kAgentTurns;
           ++steps) {
        state->ApplyAction(state->IsChanceNode()
                               ? state->ChanceOutcomes().front().first
                               : state->LegalActions().front());
      }
      while (state->IsChanceNode() && !state->IsTerminal()) {
        state->ApplyAction(state->ChanceOutcomes().front().first);
      }
      SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
      const Player p0 = state->CurrentPlayer();
      dune->SetPlayerHandForTesting(p0, {kCardDesertAmbush});
      dune->SetPlayerTroopsInGarrisonForTesting(p0, 3);
      for (int opp = 0; opp < 4; ++opp) {
        if (opp != p0) {
          dune->SetPlayerRevealedForTesting(opp, true);
          dune->SetPlayerTroopsInCombatForTesting(opp, 0);
          dune->SetPlayerDreadnoughtsInCombatForTesting(opp, 0);
        }
      }
      state->ApplyAction(kActionSelectAgentCard0 + kCardDesertAmbush);
      const auto post_card_legal = state->LegalActions();
      if (std::find(post_card_legal.begin(), post_card_legal.end(),
                    kActionPlayAgentSolo) != post_card_legal.end()) {
        state->ApplyAction(kActionPlayAgentSolo);
      }
      Action space_act = kActionAgentSpaceImperialBasin;
      const auto space_legals = state->LegalActions();
      SPIEL_CHECK_TRUE(std::find(space_legals.begin(), space_legals.end(),
                                 space_act) != space_legals.end());
      state->ApplyAction(space_act);
      SPIEL_CHECK_TRUE(dune->IsDesertAmbushActiveFor(p0));
      SPIEL_CHECK_EQ(dune->PendingCombatCommitPlayer(), p0);
      dune->SetCurrentConflictForTesting(non_intrigue_conflict_id);
      SPIEL_CHECK_TRUE(
          ComputeDominatedCombatCommitRemap(*dune, p0, state->LegalActions())
              .empty());
    }

    // Unflipped Baron protects t >= 4 while still pruning t = 2, 3.
    {
      auto state = prepare_clean_commit_state(/*garrison_t=*/4, /*gained_t=*/4);
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      dune->SetLeaderForTesting(0,
                                static_cast<int>(LeaderId::kVladimirHarkonnen));
      SPIEL_CHECK_FALSE(dune->IsVladimirRevealed(0));
      const auto remap =
          ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions());
      SPIEL_CHECK_EQ(remap.count(commit_action(0, 4)), 0u);
      SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
      SPIEL_CHECK_EQ(remap.at(commit_action(0, 3)), commit_action(0, 1));
    }

    // Intrigue-awarding conflict preserves t=3 across the Harvest Cells boundary.
    {
      auto state = prepare_clean_commit_state(/*garrison_t=*/3, /*gained_t=*/3);
      auto* dune = static_cast<DuneImperiumState*>(state.get());
      dune->SetCurrentConflictForTesting(intrigue_conflict_id);
      const auto remap =
          ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions());
      SPIEL_CHECK_EQ(remap.count(commit_action(0, 3)), 0u);
      SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
    }
  }

  // Case 9: Non-commit tech actions at the same node are never pruned.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetTechTileOwnedForTesting(0, kTechTrainingDrones);
    const auto legal = state->LegalActions();
    SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(),
                               kActionTechTrainingDrones) != legal.end());
    const auto remap = ComputeDominatedCombatCommitRemap(*dune, 0, legal);
    SPIEL_CHECK_EQ(remap.count(kActionTechTrainingDrones), 0u);
    SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
  }

  // Case 10: Multi-opponent Cannon Turrets protection on opp_min.
  {
    // (10a) Opp 1 has 1 dreadnought + 4 reveal swords (0 intrigues), Opp 2 has
    // 6 troops + 1 intrigue, Opp 3 has 4 troops (0 intrigues). Opp 2 can bounce
    // Opp 1's dreadnought via Cannon Turrets, dropping Opp 1's min strength to 0.
    auto state_a = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune_a = static_cast<DuneImperiumState*>(state_a.get());
    dune_a->SetPlayerDreadnoughtsInCombatForTesting(1, 1);
    dune_a->SetCombatCardBonusForTesting(1, 4);
    dune_a->SetPlayerTroopsInCombatForTesting(2, 6);
    dune_a->SetPlayerIntriguesForTesting(2, {kIntrigueAmbush});
    dune_a->SetPlayerTroopsInCombatForTesting(3, 4);
    const auto remap_a =
        ComputeDominatedCombatCommitRemap(*dune_a, 0, state_a->LegalActions());
    SPIEL_CHECK_EQ(remap_a.count(commit_action(0, 1)), 0u);

    // (10b) Opp 1 has 3 troops + 1 dreadnought + 1 intrigue, Opp 2 has 6 troops
    // + 1 intrigue, Opp 3 has 4 troops (0 intrigues). Both Opp 1's own retreats
    // and Opp 2's Cannon Turrets can reduce Opp 1 to 0 strength.
    auto state_b = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    auto* dune_b = static_cast<DuneImperiumState*>(state_b.get());
    dune_b->SetPlayerTroopsInCombatForTesting(1, 3);
    dune_b->SetPlayerDreadnoughtsInCombatForTesting(1, 1);
    dune_b->SetPlayerIntriguesForTesting(1, {kIntrigueAmbush});
    dune_b->SetPlayerTroopsInCombatForTesting(2, 6);
    dune_b->SetPlayerIntriguesForTesting(2, {kIntrigueAmbush});
    dune_b->SetPlayerTroopsInCombatForTesting(3, 4);
    const auto remap_b =
        ComputeDominatedCombatCommitRemap(*dune_b, 0, state_b->LegalActions());
    SPIEL_CHECK_EQ(remap_b.count(commit_action(0, 1)), 0u);
  }

  // Case 11: Pre-combat intrigue draw guard protects 2, 3, and 4 troop thresholds.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/3, /*gained_t=*/3);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetPlayerHandForTesting(0, {kCardEmbeddedAgent});
    const auto remap =
        ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions());
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 2)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 3)), 0u);
  }

  // Case 12: Non-Immortality supply-cap guard blocks pruning at >= 10 total troops.
  {
    const auto no_imm_game = LoadGame(
        "dune_imperium", {{"enable_immortality", GameParameter(false)}});
    auto state =
        BuildCleanPostPlacementTurnForPlayer0(no_imm_game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    SPIEL_CHECK_EQ(dune->enabled_expansions_mask() & kExpansionImmortality, 0u);
    dune->SetLeaderForTesting(0, static_cast<int>(LeaderId::kPaulAtreides));
    dune->SetPlayerAgentsRemainingForTesting(0, 0);
    dune->SetPlayerHandForTesting(0, {});
    dune->SetPlayerIntriguesForTesting(0, {});
    dune->SetTechTilesOwnedForTesting(0, {});
    dune->SetPlayerRevealedForTesting(0, false);
    dune->SetPlayerTroopsInCombatForTesting(0, 0);
    dune->SetPlayerDreadnoughtsInCombatForTesting(0, 0);
    dune->SetCombatCardBonusForTesting(0, 0);
    dune->SetCombatIntrigueBonusForTesting(0, 0);
    dune->SetSpecimensForTesting(0, 0);
    dune->SetCurrentConflictForTesting(non_intrigue_conflict_id);
    for (int opp = 1; opp < 4; ++opp) {
      dune->SetLeaderForTesting(opp, static_cast<int>(LeaderId::kPaulAtreides));
      dune->SetPlayerRevealedForTesting(opp, true);
      dune->SetPlayerTroopsInCombatForTesting(opp, 0);
      dune->SetPlayerDreadnoughtsInCombatForTesting(opp, 0);
      dune->SetCombatCardBonusForTesting(opp, 0);
      dune->SetCombatIntrigueBonusForTesting(opp, 0);
      dune->SetPlayerIntriguesForTesting(opp, {});
    }
    dune->SetPlayerTroopsInGarrisonForTesting(0, 10);
    dune->SetPlayerTroopsGainedThisTurnForTesting(0, 0);
    dune->BeginPendingCombatCommitForTesting(0);
    SPIEL_CHECK_TRUE(
        ComputeDominatedCombatCommitRemap(*dune, 0, state->LegalActions())
            .empty());
  }

  // Case 13: PriorWithDetails folds dominated combat-commit mass onto t_lo.
  {
    auto state = prepare_clean_commit_state(/*garrison_t=*/2, /*gained_t=*/0);
    const auto temp_dir = std::filesystem::temp_directory_path() /
        ("dune_commit_prior_fold_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(temp_dir);
    const int previous_cpu_threads = at::get_num_threads();
    at::set_num_threads(1);
    try {
      const auto checkpoint = (temp_dir / "tiny.pt").string();
      auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
          kLegacyInformationStateSize, /*hidden_dim=*/16,
          kNumDistinctPlayerActions, /*num_blocks=*/1);
      {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model->parameters()) parameter.zero_();
      }
      torch::save(model, checkpoint);
      {
        const auto schema = GetInformationStateSchema(MarketAppendixMode::kNone);
        std::ofstream metadata(temp_dir / "tiny.json");
        metadata << "{\"observation_dim\":" << kLegacyInformationStateSize
                 << ",\"hidden_dim\":16,\"num_blocks\":1,"
                 << "\"market_appendix_mode\":\"none\","
                 << "\"feature_schema_sha256\":\"" << schema.sha256 << "\","
                 << "\"enable_semantic_scorer\":false}\n";
      }
      DuneAdaptiveRolloutSession session(
          checkpoint, "cpu", /*hidden_dim=*/16, /*num_blocks=*/1,
          /*reference_rollouts_per_action=*/6, /*leader_rollouts=*/2,
          /*target_batch_size=*/16, /*seed=*/20261209ULL,
          /*use_successive_halving=*/true, /*fixed_top5_candidates=*/true,
          /*max_inflight_worlds=*/4, /*num_evaluators=*/1);
      const auto details = session.PriorWithDetails(*state);
      SPIEL_CHECK_TRUE(details.ok);
      SPIEL_CHECK_EQ(details.actions.size(), details.probabilities.size());
      float p0 = -1.0f;
      float p1 = -1.0f;
      float p2 = -1.0f;
      float total_prob = 0.0f;
      for (size_t i = 0; i < details.actions.size(); ++i) {
        total_prob += details.probabilities[i];
        if (details.actions[i] == commit_action(0, 0)) p0 = details.probabilities[i];
        if (details.actions[i] == commit_action(0, 1)) p1 = details.probabilities[i];
        if (details.actions[i] == commit_action(0, 2)) p2 = details.probabilities[i];
      }
      SPIEL_CHECK_GE(p0, 0.0f);
      SPIEL_CHECK_GE(p1, 0.0f);
      SPIEL_CHECK_GE(p2, 0.0f);
      SPIEL_CHECK_LT(p2, 1e-6f);
      SPIEL_CHECK_GT(p1, p0 + 0.1f);
      SPIEL_CHECK_LT(std::abs(p1 - 2.0f * p0), 1e-5f);
      SPIEL_CHECK_LT(std::abs(total_prob - 1.0f), 1e-4f);
    } catch (...) {
      at::set_num_threads(previous_cpu_threads);
      std::filesystem::remove_all(temp_dir);
      throw;
    }
    at::set_num_threads(previous_cpu_threads);
    std::filesystem::remove_all(temp_dir);
  }

  // Case 14: Real trajectory end-of-round (never calls SetPlayerRevealedForTesting
  // or SetRevealDoneForTesting): 3 opponents actually reveal and EndTurn while
  // reveal_done_ stays false until FinishRevealTurns().
  {
    auto state = game->NewInitialState();
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    for (int steps = 0;
         steps < 400 && !state->IsTerminal() &&
         dune->phase() != GamePhase::kAgentTurns;
         ++steps) {
      state->ApplyAction(state->IsChanceNode()
                             ? state->ChanceOutcomes().front().first
                             : state->LegalActions().front());
    }
    while (state->IsChanceNode() && !state->IsTerminal()) {
      state->ApplyAction(state->ChanceOutcomes().front().first);
    }
    SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
    dune->SetCurrentConflictForTesting(non_intrigue_conflict_id);

    const Player first_p = state->CurrentPlayer();
    const Player hero = (first_p + 3) % kNumPlayers;
    for (int step = 0; step < 3; ++step) {
      const Player opp = (first_p + step) % kNumPlayers;
      dune->SetLeaderForTesting(opp, static_cast<int>(LeaderId::kPaulAtreides));
      dune->SetPlayerHandForTesting(opp, {});
      dune->SetPlayerIntriguesForTesting(opp, {});
      dune->SetTechTilesOwnedForTesting(opp, {});
      dune->SetPlayerPersuasionForTesting(opp, 0);
      dune->SetPlayerTroopsInGarrisonForTesting(opp, 0);
      dune->SetPlayerTroopsInCombatForTesting(opp, 0);
      dune->SetPlayerDreadnoughtsInCombatForTesting(opp, 0);
    }
    dune->SetLeaderForTesting(hero, static_cast<int>(LeaderId::kPaulAtreides));
    dune->SetPlayerHandForTesting(hero, {kCardExperimentation});
    dune->SetPlayerIntriguesForTesting(hero, {});
    dune->SetTechTilesOwnedForTesting(hero, {});
    dune->SetPlayerAgentsRemainingForTesting(hero, 1);
    dune->SetPlayerTroopsInGarrisonForTesting(hero, 2);
    dune->SetPlayerTroopsInCombatForTesting(hero, 0);
    dune->SetPlayerDreadnoughtsInCombatForTesting(hero, 0);

    auto all_opponents_revealed = [&]() {
      for (int opp = 0; opp < kNumPlayers; ++opp) {
        if (opp != hero && !dune->IsPlayerRevealed(opp)) return false;
      }
      return true;
    };
    for (int steps = 0;
         steps < 64 && !state->IsTerminal() &&
         !(state->CurrentPlayer() == hero && all_opponents_revealed());
         ++steps) {
      if (state->IsChanceNode()) {
        state->ApplyAction(state->ChanceOutcomes().front().first);
        continue;
      }
      const Player cur = state->CurrentPlayer();
      SPIEL_CHECK_NE(cur, hero);
      const auto cur_legal = state->LegalActions();
      if (std::find(cur_legal.begin(), cur_legal.end(), kActionReveal) !=
          cur_legal.end()) {
        state->ApplyAction(kActionReveal);
      } else {
        SPIEL_CHECK_TRUE(
            std::find(cur_legal.begin(), cur_legal.end(), kActionEndTurn) !=
            cur_legal.end());
        state->ApplyAction(kActionEndTurn);
      }
    }

    SPIEL_CHECK_EQ(state->CurrentPlayer(), hero);
    SPIEL_CHECK_TRUE(dune->phase() == GamePhase::kAgentTurns);
    for (int opp = 0; opp < kNumPlayers; ++opp) {
      if (opp == hero) continue;
      SPIEL_CHECK_TRUE(dune->IsPlayerRevealed(opp));
      SPIEL_CHECK_FALSE(dune->IsPlayerRevealDone(opp));
      SPIEL_CHECK_FALSE(dune->IsPlayerInRevealTurn(opp));
      SPIEL_CHECK_EQ(dune->TroopsInCombat(opp), 0);
    }

    state->ApplyAction(kActionSelectAgentCard0 + kCardExperimentation);
    const auto post_card_legal = state->LegalActions();
    if (std::find(post_card_legal.begin(), post_card_legal.end(),
                  kActionPlayAgentSolo) != post_card_legal.end()) {
      state->ApplyAction(kActionPlayAgentSolo);
    }
    const auto space_legal = state->LegalActions();
    SPIEL_CHECK_TRUE(std::find(space_legal.begin(), space_legal.end(),
                               kActionAgentSpaceImperialBasin) !=
                     space_legal.end());
    state->ApplyAction(kActionAgentSpaceImperialBasin);

    SPIEL_CHECK_EQ(dune->PendingCombatCommitPlayer(), hero);
    const auto commit_legal = state->LegalActions();
    const auto remap =
        ComputeDominatedCombatCommitRemap(*dune, hero, commit_legal);
    SPIEL_CHECK_EQ(remap.at(commit_action(0, 2)), commit_action(0, 1));
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 0)), 0u);
    SPIEL_CHECK_EQ(remap.count(commit_action(0, 1)), 0u);
  }
}

void Phase2HybridAndHighCertGateTest(const std::shared_ptr<const Game>& game) {
  auto commit_action = [](int d, int t) -> Action {
    return kActionCombatCommit0 + d * 13 + t;
  };

  // 1. Default configs leave all Phase 2 knobs off (pure terminal 1.0).
  {
    const SHStage2Config sh_def{};
    SPIEL_CHECK_FLOAT_NEAR(sh_def.hybrid_v_next_alpha_agent_early, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.hybrid_v_next_alpha_agent_late, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.hybrid_v_next_alpha_combat, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.hybrid_v_next_alpha_combat_early, -1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.high_cert_override_margin, 0.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sh_def.high_cert_override_t_stat, 3.0, 1e-12);
    SPIEL_CHECK_FALSE(sh_def.high_cert_combat_only);

    const auto sess_def = DuneSearchSessionConfig::Superhuman();
    SPIEL_CHECK_FLOAT_NEAR(sess_def.hybrid_v_next_alpha_agent_early, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.hybrid_v_next_alpha_agent_late, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.hybrid_v_next_alpha_combat, 1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.hybrid_v_next_alpha_combat_early, -1.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.high_cert_override_margin, 0.0, 1e-12);
    SPIEL_CHECK_FLOAT_NEAR(sess_def.high_cert_override_t_stat, 3.0, 1e-12);
    SPIEL_CHECK_FALSE(sess_def.high_cert_combat_only);
  }

  // 2. Bucket-aware ResolveHybridTerminalAlpha keeps purchases strictly at 1.0.
  {
    SHStage2Config cfg;
    cfg.hybrid_v_next_alpha_agent_early = 0.20;
    cfg.hybrid_v_next_alpha_agent_late = 0.30;
    cfg.hybrid_v_next_alpha_combat = 0.35;

    auto state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* dune = static_cast<DuneImperiumState*>(state.get());
    dune->SetRoundNumberForTesting(3);
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*state, dune, state->LegalActions(), cfg),
        0.20, 1e-12);

    dune->SetRoundNumberForTesting(6);
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*state, dune, state->LegalActions(), cfg),
        0.30, 1e-12);

    // Purchase state must always resolve to 1.0 (pure terminal rollouts).
    auto buy_state = game->NewInitialState();
    auto* bdune = static_cast<DuneImperiumState*>(buy_state.get());
    for (int steps = 0; steps < 1000; ++steps) {
      if (!buy_state->IsChanceNode() &&
          bdune->phase() == GamePhase::kAgentTurns &&
          buy_state->CurrentPlayer() == 0) {
        break;
      }
      buy_state->ApplyAction(buy_state->IsChanceNode()
                                 ? buy_state->ChanceOutcomes().front().first
                                 : buy_state->LegalActions().front());
    }
    bdune->SetAtomicsUsedForTesting(0, true);
    bdune->SetPlayerHandForTesting(0, {});
    buy_state->ApplyAction(kActionReveal);
    while (!buy_state->IsTerminal() && buy_state->IsChanceNode()) {
      buy_state->ApplyAction(buy_state->ChanceOutcomes().front().first);
    }
    bdune->SetPlayerPersuasionForTesting(0, 10);
    const auto buy_legal = buy_state->LegalActions();
    SPIEL_CHECK_TRUE(IsBuyDecisionState(*buy_state));
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*buy_state, bdune, buy_legal, cfg),
        1.0, 1e-12);

    // Pending CombatCommit (even mid agent-turn) resolves to combat alpha.
    auto commit_state = BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/true);
    auto* cdune = static_cast<DuneImperiumState*>(commit_state.get());
    cdune->SetRoundNumberForTesting(3);
    cdune->SetPlayerTroopsInGarrisonForTesting(0, 6);
    cdune->SetPlayerTroopsGainedThisTurnForTesting(0, 4);
    cdune->SetPlayerDreadnoughtsInGarrisonForTesting(0, 0);
    for (int opp = 1; opp < 4; ++opp) {
      cdune->SetPlayerRevealedForTesting(opp, false);
    }
    cdune->BeginPendingCombatCommitForTesting(0);
    const auto c_legal = commit_state->LegalActions();
    SPIEL_CHECK_TRUE(IsCombatCommitState(c_legal));
    SPIEL_CHECK_TRUE(std::find(c_legal.begin(), c_legal.end(),
                               commit_action(0, 6)) != c_legal.end());
    SPIEL_CHECK_TRUE(
        ComputeDominatedCombatCommitRemap(*cdune, 0, c_legal).empty());
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*commit_state, cdune, c_legal, cfg),
        0.35, 1e-12);

    SHStage2Config cfg_early_zero = cfg;
    cfg_early_zero.hybrid_v_next_alpha_combat_early = 0.0;
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*commit_state, cdune, c_legal, cfg_early_zero),
        0.0, 1e-12);
    cdune->SetRoundNumberForTesting(6);
    SPIEL_CHECK_FLOAT_NEAR(
        ResolveHybridTerminalAlpha(*commit_state, cdune, c_legal, cfg_early_zero),
        0.35, 1e-12);
    cdune->SetRoundNumberForTesting(3);

    // 3. BuildSHCandidateSetup injects a0 - 1 when ranked outside top-5.
    TablePriorEvaluator eval({
        {commit_action(0, 2), 0.78},
        {commit_action(0, 3), 0.08},
        {commit_action(0, 4), 0.06},
        {commit_action(0, 5), 0.04},
        {commit_action(0, 6), 0.03},
        {commit_action(0, 1), 0.005},
        {commit_action(0, 0), 0.005},
    });
    const auto raw_prior = eval.Prior(*commit_state);
    const auto sorted = GetSortedCandidatesByPrior(raw_prior, c_legal);

    const auto setup_off = BuildSHCandidateSetup(
        *commit_state, cdune, /*search_player=*/0, c_legal, raw_prior, sorted,
        &eval, /*fixed_top_k=*/5, /*all_buy_candidates=*/false,
        /*rescue_optional_abilities=*/false, kInvalidAction,
        MacroSpaceConfig{}, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.95, &eval, 0.0,
        /*include_combat_commit_step_down=*/false);
    SPIEL_CHECK_TRUE(std::find(setup_off.ordered_candidates.begin(),
                               setup_off.ordered_candidates.end(),
                               commit_action(0, 1)) ==
                     setup_off.ordered_candidates.end());

    const auto setup_on = BuildSHCandidateSetup(
        *commit_state, cdune, /*search_player=*/0, c_legal, raw_prior, sorted,
        &eval, /*fixed_top_k=*/5, /*all_buy_candidates=*/false,
        /*rescue_optional_abilities=*/false, kInvalidAction,
        MacroSpaceConfig{}, /*prior_log_ratio_weight=*/0.0,
        /*stage1_high_conf_prior_skip=*/0.95, &eval, 0.0,
        /*include_combat_commit_step_down=*/true);
    SPIEL_CHECK_EQ(setup_on.ordered_candidates.size(), 5);
    SPIEL_CHECK_TRUE(std::find(setup_on.ordered_candidates.begin(),
                               setup_on.ordered_candidates.end(),
                               commit_action(0, 1)) !=
                     setup_on.ordered_candidates.end());
  }

  // 4. High-certainty small-edge override gate suppresses skip/futility for clean +0.03.
  {
    const std::vector<double> priors = {0.96, 0.04};
    const std::vector<double> pen = {0.0, 0.0};
    const std::vector<std::vector<double>> clean_rollouts = {
        std::vector<double>(24, 0.0),
        std::vector<double>(24, 0.03),
    };
    SHStage2Config sh_hc;
    sh_hc.min_override_margin = 0.05;
    sh_hc.min_override_t_stat = 1.0;
    sh_hc.high_cert_override_margin = 0.015;
    sh_hc.high_cert_override_t_stat = 3.0;
    sh_hc.high_cert_combat_only = false;
    sh_hc.stage2_early_stop_min_worlds = 8;

    const auto gate_suppressed = EvaluateSHStage1Gate(
        clean_rollouts, 16, priors, pen, /*stage1_high_conf_prior_skip=*/0.95,
        /*full_clock_stage2=*/true, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, sh_hc,
        /*is_combat_or_commit=*/false);
    SPIEL_CHECK_FALSE(gate_suppressed.should_early_stop);

    const std::vector<size_t> s2_cands = {0, 1};
    SPIEL_CHECK_FALSE(ShouldEarlyStopTwoArmStage2(
        s2_cands, clean_rollouts, /*r_stage1_done=*/16, /*s2_done=*/8,
        /*base_s2_margin_est=*/0.05, 0.0, 0, 0.0, sh_hc, false));

    const std::vector<Action> actions = {10, 11};
    std::vector<std::vector<double>> clean_table(2, std::vector<double>(48, 0.0));
    for (int r = 0; r < 48; ++r) clean_table[1][r] = 0.03;
    auto eval = std::make_shared<TablePriorEvaluator>(
        std::unordered_map<Action, double>{{10, 0.96}, {11, 0.04}});

    // Clean +0.03 (t_stage2 = 3.6 >= 3.0) overrides even with prior=0.96 and std_margin=0.05.
    MultiActionWorldTableState s_clean(game, actions, clean_table);
    const auto res_clean = SuccessiveHalvingRolloutSearchDecision(
        s_clean, 0, nullptr, {eval}, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/808ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/-1.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/16,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/false,
        /*prior_log_ratio_weight=*/0.0, /*stage1_high_conf_prior_skip=*/0.95,
        nullptr, false, 0.0, true, {}, kInvalidAction, nullptr, nullptr,
        nullptr, false, sh_hc);
    SPIEL_CHECK_TRUE(res_clean.overridden);
    SPIEL_CHECK_EQ(res_clean.action, 11);

    // Noisy +0.03 (alternating +0.18 / -0.12 -> t_stage2 < 3.0) does NOT override.
    std::vector<std::vector<double>> noisy_table(2, std::vector<double>(48, 0.0));
    for (int r = 0; r < 48; ++r) {
      noisy_table[1][r] = (r % 2 == 0) ? 0.18 : -0.12;
    }
    MultiActionWorldTableState s_noisy(game, actions, noisy_table);
    const auto res_noisy = SuccessiveHalvingRolloutSearchDecision(
        s_noisy, 0, nullptr, {eval}, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/808ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/-1.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/16,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/false,
        /*prior_log_ratio_weight=*/0.0, /*stage1_high_conf_prior_skip=*/0.95,
        nullptr, false, 0.0, true, {}, kInvalidAction, nullptr, nullptr,
        nullptr, false, sh_hc);
    SPIEL_CHECK_FALSE(res_noisy.overridden);
    SPIEL_CHECK_EQ(res_noisy.action, 10);

    // When high_cert_combat_only=true, non-combat state keeps standard skip & margin=0.05.
    SHStage2Config sh_combat_only = sh_hc;
    sh_combat_only.high_cert_combat_only = true;
    MultiActionWorldTableState s_noncombat(game, actions, clean_table);
    const auto res_noncombat = SuccessiveHalvingRolloutSearchDecision(
        s_noncombat, 0, nullptr, {eval}, /*reference_rollouts_per_action=*/32,
        /*min_override_margin=*/0.15, /*decision_seed=*/808ULL,
        SearchRolloutCrnMode::kSequential, /*unbiased_stage2_gate=*/true,
        /*max_time_ms=*/-1.0, /*fixed_top_k=*/0, /*max_inflight_worlds=*/16,
        /*use_bounded_pool_when_unclocked=*/false, /*full_clock_stage2=*/false,
        /*prior_log_ratio_weight=*/0.0, /*stage1_high_conf_prior_skip=*/0.95,
        nullptr, false, 0.0, true, {}, kInvalidAction, nullptr, nullptr,
        nullptr, false, sh_combat_only);
    SPIEL_CHECK_FALSE(res_noncombat.overridden);
    SPIEL_CHECK_EQ(res_noncombat.action, 10);
  }

  // 5. high_cert_combat_only=true restricts 0.015 margin and skip suppression
  //    to genuine combat action pairs (never FamilyAtomics or Specimen convert).
  {
    auto commit_state =
        BuildCleanPostPlacementTurnForPlayer0(game, /*consume_atomics=*/false);
    auto* cdune = static_cast<DuneImperiumState*>(commit_state.get());
    cdune->SetPlayerTroopsInGarrisonForTesting(0, 2);
    cdune->SetPlayerTroopsGainedThisTurnForTesting(0, 0);
    cdune->BeginPendingCombatCommitForTesting(0);
    const auto legal = commit_state->LegalActions();
    SPIEL_CHECK_TRUE(std::find(legal.begin(), legal.end(),
                               kActionFamilyAtomics) != legal.end());

    SPIEL_CHECK_TRUE(IsHighCertCombatOverridePair(
        cdune, commit_action(0, 2), commit_action(0, 1)));
    SPIEL_CHECK_FALSE(IsHighCertCombatOverridePair(
        cdune, commit_action(0, 2), kActionFamilyAtomics));
    SPIEL_CHECK_FALSE(IsHighCertCombatOverridePair(
        cdune, commit_action(0, 2), kActionConvertSpecimenToTroop0 + 1));
    SPIEL_CHECK_FALSE(IsHighCertCombatOverridePair(
        cdune, commit_action(0, 2), kActionAgentRewardCardDraw));

    SHStage2Config sh_combat_only;
    sh_combat_only.min_override_margin = 0.05;
    sh_combat_only.min_override_t_stat = 1.0;
    sh_combat_only.high_cert_override_margin = 0.015;
    sh_combat_only.high_cert_override_t_stat = 3.0;
    sh_combat_only.high_cert_combat_only = true;
    sh_combat_only.stage2_early_stop_min_worlds = 8;

    const std::vector<double> priors = {0.96, 0.04};
    const std::vector<double> pen = {0.0, 0.0};
    const std::vector<std::vector<double>> clean_rollouts = {
        std::vector<double>(80, 0.0),
        std::vector<double>(80, 0.03),
    };
    const std::vector<size_t> s2_cands = {0, 1};
    const std::vector<Action> cands_atomics = {commit_action(0, 2),
                                               kActionFamilyAtomics};
    const std::vector<Action> cands_commit = {commit_action(0, 2),
                                              commit_action(0, 1)};

    // Challenger FamilyAtomics must NOT trigger skip suppression or 0.015 floor.
    const auto gate_atomics = EvaluateSHStage1Gate(
        clean_rollouts, 16, priors, pen, /*stage1_high_conf_prior_skip=*/0.95,
        /*full_clock_stage2=*/true, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, sh_combat_only,
        /*is_combat_or_commit=*/true, &cands_atomics, cdune);
    SPIEL_CHECK_TRUE(gate_atomics.should_early_stop);
    SPIEL_CHECK_TRUE(ShouldEarlyStopTwoArmStage2(
        s2_cands, clean_rollouts, /*r_stage1_done=*/16, /*s2_done=*/64,
        /*base_s2_margin_est=*/0.05, 0.0, 0, 0.0, sh_combat_only,
        /*is_combat_or_commit=*/true, &cands_atomics, cdune));

    // Genuine CombatCommit challenger DOES keep skip suppression and 0.015 floor.
    const auto gate_commit = EvaluateSHStage1Gate(
        clean_rollouts, 16, priors, pen, /*stage1_high_conf_prior_skip=*/0.95,
        /*full_clock_stage2=*/true, /*has_deadline=*/false, /*max_time_ms=*/-1.0,
        /*stage1_elapsed_ms=*/10.0, /*s1_waves_completed=*/1, sh_combat_only,
        /*is_combat_or_commit=*/true, &cands_commit, cdune);
    SPIEL_CHECK_FALSE(gate_commit.should_early_stop);
    SPIEL_CHECK_FALSE(ShouldEarlyStopTwoArmStage2(
        s2_cands, clean_rollouts, /*r_stage1_done=*/16, /*s2_done=*/64,
        /*base_s2_margin_est=*/0.05, 0.0, 0, 0.0, sh_combat_only,
        /*is_combat_or_commit=*/true, &cands_commit, cdune));
  }
}

}  // namespace
}  // namespace dune_imperium
}  // namespace open_spiel

int main(int argc, char** argv) {
  using namespace open_spiel::dune_imperium;
  if (argc > 1 && std::string(argv[1]) == "adaptive-intrigue-info") {
    AdaptiveSimulatedIntrigueKnowledgeTest();
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "public-card-adaptive") {
    AdaptivePublicKnowledgeCorrectionTest();
    return 0;
  }
  const auto game = open_spiel::LoadGame("dune_imperium");
  if (argc > 1 && std::string(argv[1]) == "play-time-fixes") {
    WideRolloutAndSessionFixesTest(game);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "ponder") {
    ResumablePonderCacheAndKeyParityTest(game);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "ftt-search") {
    FttCheckpointSessionAndEvaluatorTest(game);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "transposition") {
    RootCandidateTranspositionDeduplicationTest(game);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "gumbel-prior") {
    GumbelPriorPenaltyAndStage1GateTest(game);
    return 0;
  }
  NativeLegacyDelegationTest(game);
  NativeWideBudgetAndPairingTest(game);
  NativeWideCompoundParityTest(game);
  RawRetentionAndMarginTest(game);
  NativeSuccessiveHalvingTest(game);
  ComputeMeanPairedCorrelationTest();
  CurrentChanceStreamIdTest(game);
  DeckOrderCrnAlignmentAndParityTest(game);
  ReshuffleEpochCrnTest(game);
  EventKeyedCrnExtraDrawAndInsertedCardTest(game);
  PaulPeekCrnCardSamplingTest(game);
  CrnDiagnostic30RootsBenchmark(game);
  Stage1OverAllocationStage2ReservationTest(game);
  ContiguousPrefixOrderingTest(game);
  DepthGuardTest();
  AdaptivePublicKnowledgeCorrectionTest();
  AdaptiveSimulatedIntrigueKnowledgeTest();
  ClockedExceptionSafetyTest(game);
  SearchV2JointCandidateEnumerationAndRolloutTest(game);
  SearchV2JointFollowupCacheTest(game);
  SearchV2TightClockAntiStarvationTest(game);
  SearchV2SameCardSpaceOverrideChosenUtilityTest(game);
  SearchV2UnclockedLegacyParityAndOptIn3ArmTest(game);
  PendingJointOverrideStage2ConfirmedOnlyTest(game);
  std::cout << "[RUNNING] WideRolloutAndSessionFixesTest" << std::endl;
  WideRolloutAndSessionFixesTest(game);
  std::cout << "[RUNNING] EndgamePly2NonClairvoyanceTest" << std::endl;
  EndgamePly2NonClairvoyanceTest(game);
  std::cout << "[RUNNING] MacroSpaceCandidateExpansionTest" << std::endl;
  MacroSpaceCandidateExpansionTest(game);
  std::cout << "[RUNNING] MacroSpaceCollisionAndBackupDelayExpansionTest" << std::endl;
  MacroSpaceCollisionAndBackupDelayExpansionTest(game);
  std::cout << "[RUNNING] PopulateDiagnosticsAndV1MacroFollowupCacheTest" << std::endl;
  PopulateDiagnosticsAndV1MacroFollowupCacheTest(game);
  std::cout << "[RUNNING] IntrigueBeliefReweightingPreservesMultisetTest" << std::endl;
  IntrigueBeliefReweightingPreservesMultisetTest(game);
  std::cout << "[RUNNING] OptionalAbilityRescueTest" << std::endl;
  OptionalAbilityRescueTest(game);
  std::cout << "[RUNNING] Cuda32bPriorAndWaveFloorTest" << std::endl;
  Cuda32bPriorAndWaveFloorTest(game);
  std::cout << "[RUNNING] Stage2ThreeArmAndPlumbingTest" << std::endl;
  Stage2ThreeArmAndPlumbingTest(game);
  std::cout << "[RUNNING] OverrideGateThresholdConfigTest" << std::endl;
  OverrideGateThresholdConfigTest(game);
  std::cout << "[RUNNING] Stage1FutilityStopTest" << std::endl;
  Stage1FutilityStopTest(game);
  std::cout << "[RUNNING] ResumablePonderCacheAndKeyParityTest" << std::endl;
  ResumablePonderCacheAndKeyParityTest(game);
  std::cout << "[RUNNING] FttCheckpointSessionAndEvaluatorTest" << std::endl;
  FttCheckpointSessionAndEvaluatorTest(game);
  std::cout << "[RUNNING] RootCandidateTranspositionDeduplicationTest" << std::endl;
  RootCandidateTranspositionDeduplicationTest(game);
  std::cout << "[RUNNING] GumbelPriorPenaltyAndStage1GateTest" << std::endl;
  GumbelPriorPenaltyAndStage1GateTest(game);
  std::cout << "[RUNNING] LearnedOpponentBeliefSirDeterminizationTest" << std::endl;
  LearnedOpponentBeliefSirDeterminizationTest(game);
  std::cout << "[RUNNING] NarrowEndgameSafeSubgameResolverTest" << std::endl;
  NarrowEndgameSafeSubgameResolverTest(game);
  std::cout << "[RUNNING] TimeBudget75sAndStockfishAllocationTest" << std::endl;
  TimeBudget75sAndStockfishAllocationTest(game);
  std::cout << "[RUNNING] NoSubstantiveCombatChoiceSkipsSearchTest" << std::endl;
  NoSubstantiveCombatChoiceSkipsSearchTest(game);
  std::cout << "[RUNNING] HistoryReplayDivergenceSafetyTest" << std::endl;
  HistoryReplayDivergenceSafetyTest(game);
  std::cout << "[RUNNING] CombatCommitDominancePruningTest" << std::endl;
  CombatCommitDominancePruningTest(game);
  std::cout << "[RUNNING] Phase2HybridAndHighCertGateTest" << std::endl;
  Phase2HybridAndHighCertGateTest(game);
  std::cout << "[ALL TESTS PASSED]" << std::endl;
}
