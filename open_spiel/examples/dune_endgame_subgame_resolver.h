#ifndef OPEN_SPIEL_EXAMPLES_DUNE_ENDGAME_SUBGAME_RESOLVER_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_ENDGAME_SUBGAME_RESOLVER_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/examples/dune_compound_turn_stats.h"
#include "open_spiel/examples/dune_compound_turn_tree.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace dune_imperium {

struct EndgameSubgameResolveConfig {
  bool enabled = false;
  int min_round = 7;
  int min_max_vp = 7;
  int num_belief_worlds = 8;
  int max_tree_depth = 16;
  int max_iterations = 64;
  double pkl_lambda = 1.0;
  double min_override_margin = 0.05;
};

struct EndgameSubgameResolveResult {
  bool solved = false;
  bool overrode = false;
  Action chosen_action = kInvalidAction;
  Action baseline_action = kInvalidAction;
  double chosen_value = 0.0;
  double baseline_value = 0.0;
  int worlds_used = 0;
  int iterations_run = 0;
  int infostates_expanded = 0;
  ActionsAndProbs resolved_policy;
  std::vector<double> root_action_values;
};

inline bool IsEligibleEndgameCombatSubgame(
    const State& state,
    Player hero,
    const EndgameSubgameResolveConfig& cfg) {
  if (!cfg.enabled || state.IsTerminal() || state.IsChanceNode() ||
      hero < 0 || hero >= kNumPlayers || state.CurrentPlayer() != hero) {
    return false;
  }
  const auto* dune = dynamic_cast<const DuneImperiumState*>(&state);
  if (dune == nullptr || dune->phase() != GamePhase::kCombat) {
    return false;
  }
  if (state.LegalActions().size() < 2) {
    return false;
  }
  int max_vp = 0;
  for (int q = 0; q < kNumPlayers; ++q) {
    max_vp = std::max(max_vp, dune->GetPlayerVp(q));
  }
  return dune->GetCurrentRound() >= cfg.min_round || max_vp >= cfg.min_max_vp;
}

namespace internal_subgame {

struct SubgameInfostate {
  Player player = kInvalidPlayer;
  std::vector<Action> actions;
  std::vector<double> ref_mu;
  std::vector<double> log_sigma;
  std::vector<double> sigma;
  std::vector<double> sigma_sum;
  std::vector<double> iter_cf_q;
  double iter_cf_weight = 0.0;
  int update_count = 0;
};

struct SubgameNode {
  bool is_leaf = false;
  Player acting_player = kInvalidPlayer;
  int infostate_id = -1;
  std::array<double, kNumPlayers> leaf_values{{0.0, 0.0, 0.0, 0.0}};
  std::vector<int> child_node_ids;
};

struct SubgameWorldTree {
  int root_idx = -1;
  std::vector<SubgameNode> nodes;
};

inline void SoftmaxInPlace(const std::vector<double>& logits,
                           std::vector<double>* probs) {
  probs->resize(logits.size());
  if (logits.empty()) return;
  double max_l = logits[0];
  for (size_t i = 1; i < logits.size(); ++i) {
    max_l = std::max(max_l, logits[i]);
  }
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double e = std::exp(std::clamp(logits[i] - max_l, -50.0, 50.0));
    (*probs)[i] = e;
    sum += e;
  }
  if (sum > 0.0 && std::isfinite(sum)) {
    for (double& p : *probs) p /= sum;
  } else {
    const double u = 1.0 / static_cast<double>(logits.size());
    std::fill(probs->begin(), probs->end(), u);
  }
}

inline std::vector<double> ExtractNormalizedPrior(
    const State& state,
    const std::vector<Action>& legals,
    open_spiel::algorithms::Evaluator* evaluator,
    const ActionsAndProbs* precomputed_prior) {
  std::vector<double> probs(legals.size(), 1e-6);
  const ActionsAndProbs* src_ptr = nullptr;
  ActionsAndProbs eval_prior;
  if (precomputed_prior != nullptr && !precomputed_prior->empty()) {
    src_ptr = precomputed_prior;
  } else if (evaluator != nullptr) {
    eval_prior = evaluator->Prior(state);
    if (!eval_prior.empty()) {
      src_ptr = &eval_prior;
    }
  }
  if (src_ptr != nullptr) {
    for (size_t i = 0; i < legals.size(); ++i) {
      for (const auto& ap : *src_ptr) {
        if (ap.first == legals[i]) {
          probs[i] = std::max(1e-6, ap.second);
          break;
        }
      }
    }
  }
  double sum = 0.0;
  for (double p : probs) sum += p;
  if (sum > 0.0 && std::isfinite(sum)) {
    for (double& p : probs) p /= sum;
  } else {
    const double u = 1.0 / static_cast<double>(std::max<size_t>(1, legals.size()));
    std::fill(probs.begin(), probs.end(), u);
  }
  return probs;
}

inline std::string BuildSubgameInfostateKey(
    const State& state,
    Player acting_player,
    const std::vector<Action>& legals,
    const std::vector<Action>& public_trace) {
  std::ostringstream oss;
  oss << "p=" << acting_player << "|i=";
  if (const auto* dune = dynamic_cast<const DuneImperiumState*>(&state)) {
    std::vector<int> intr = dune->GetIntrigueHandForTesting(acting_player);
    std::sort(intr.begin(), intr.end());
    for (size_t i = 0; i < intr.size(); ++i) {
      if (i > 0) oss << ',';
      oss << intr[i];
    }
  }
  oss << "|l=";
  for (size_t i = 0; i < legals.size(); ++i) {
    if (i > 0) oss << ',';
    oss << legals[i];
  }
  oss << "|t=";
  for (size_t i = 0; i < public_trace.size(); ++i) {
    if (i > 0) oss << ',';
    oss << public_trace[i];
  }
  return oss.str();
}

inline std::array<double, kNumPlayers> EvaluateLeafUtilities(
    const State& state,
    open_spiel::algorithms::Evaluator* evaluator) {
  std::array<double, kNumPlayers> u{{0.0, 0.0, 0.0, 0.0}};
  if (state.IsTerminal()) {
    const std::vector<double> ret = state.Returns();
    for (int q = 0; q < kNumPlayers; ++q) {
      const double raw =
          (static_cast<size_t>(q) < ret.size()) ? ret[q] : 0.0;
      u[q] = raw / kValueToLadderScale;
    }
    return u;
  }
  if (evaluator != nullptr) {
    const std::vector<double> vals = evaluator->Evaluate(state);
    if (!vals.empty()) {
      double sum = 0.0;
      const int n = std::min<int>(kNumPlayers, static_cast<int>(vals.size()));
      for (int q = 0; q < n; ++q) sum += vals[q];
      const double mean_v = sum / static_cast<double>(std::max(1, n));
      for (int q = 0; q < n; ++q) {
        u[q] = vals[q] - mean_v;
      }
    }
  }
  return u;
}

inline int BuildWorldTreeRecursive(
    const State& root_state,
    int depth,
    int world_idx,
    int max_tree_depth,
    uint64_t seed,
    const ActionsAndProbs* root_prior,
    open_spiel::algorithms::Evaluator* evaluator,
    std::vector<Action>* public_trace,
    SubgameWorldTree* tree,
    std::unordered_map<std::string, int>* key_to_id,
    std::vector<SubgameInfostate>* infostates) {
  static constexpr int kMaxNodesPerWorld = 512;
  const int node_idx = static_cast<int>(tree->nodes.size());
  tree->nodes.emplace_back();

  std::unique_ptr<State> cur = root_state.Clone();
  int chance_steps = 0;
  while (cur->IsChanceNode() && !cur->IsTerminal() && chance_steps < 8) {
    const ActionsAndProbs outcomes = cur->ChanceOutcomes();
    if (outcomes.empty()) break;
    std::mt19937_64 crng(dune_seed::DeriveSeed(
        seed, 0x43484E43ULL, static_cast<uint64_t>(world_idx),
        static_cast<uint64_t>(node_idx * 16 + chance_steps)));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(crng);
    double cum = 0.0;
    Action picked = outcomes.back().first;
    for (const auto& ap : outcomes) {
      cum += ap.second;
      if (r <= cum) {
        picked = ap.first;
        break;
      }
    }
    cur->ApplyAction(picked);
    ++chance_steps;
  }

  const auto* dune = dynamic_cast<const DuneImperiumState*>(cur.get());
  const bool in_combat = (dune != nullptr && dune->phase() == GamePhase::kCombat);
  const Player acting_p = cur->CurrentPlayer();
  std::vector<Action> legals;
  if (!cur->IsTerminal() && !cur->IsChanceNode() && acting_p >= 0 &&
      acting_p < kNumPlayers) {
    legals = cur->LegalActions();
  }

  const bool hit_cap = static_cast<int>(tree->nodes.size()) >= kMaxNodesPerWorld;
  const bool is_leaf = cur->IsTerminal() || !in_combat ||
                       depth >= max_tree_depth || legals.empty() || hit_cap;
  if (is_leaf) {
    tree->nodes[node_idx].is_leaf = true;
    tree->nodes[node_idx].leaf_values = EvaluateLeafUtilities(*cur, evaluator);
    return node_idx;
  }

  const std::string key = BuildSubgameInfostateKey(
      *cur, acting_p, legals, *public_trace);
  int info_id = -1;
  auto it = key_to_id->find(key);
  if (it != key_to_id->end()) {
    info_id = it->second;
  } else {
    info_id = static_cast<int>(infostates->size());
    (*key_to_id)[key] = info_id;
    SubgameInfostate info;
    info.player = acting_p;
    info.actions = legals;
    info.ref_mu = ExtractNormalizedPrior(
        *cur, legals, evaluator, (depth == 0) ? root_prior : nullptr);
    info.log_sigma.resize(legals.size());
    for (size_t i = 0; i < legals.size(); ++i) {
      info.log_sigma[i] = std::log(std::max(1e-12, info.ref_mu[i]));
    }
    info.sigma = info.ref_mu;
    info.sigma_sum.assign(legals.size(), 0.0);
    info.iter_cf_q.assign(legals.size(), 0.0);
    infostates->push_back(std::move(info));
  }

  tree->nodes[node_idx].is_leaf = false;
  tree->nodes[node_idx].acting_player = acting_p;
  tree->nodes[node_idx].infostate_id = info_id;

  std::vector<int> child_ids;
  child_ids.reserve(legals.size());
  for (Action a : legals) {
    std::unique_ptr<State> child = cur->Clone();
    child->ApplyAction(a);
    public_trace->push_back(a);
    const int cid = BuildWorldTreeRecursive(
        *child, depth + 1, world_idx, max_tree_depth, seed, root_prior,
        evaluator, public_trace, tree, key_to_id, infostates);
    public_trace->pop_back();
    child_ids.push_back(cid);
  }
  tree->nodes[node_idx].child_node_ids = std::move(child_ids);
  return node_idx;
}

inline std::array<double, kNumPlayers> TraverseEval(
    const SubgameWorldTree& tree,
    int node_idx,
    const std::array<double, kNumPlayers>& reach,
    double world_weight,
    bool accumulate_q,
    std::vector<SubgameInfostate>* infostates) {
  const SubgameNode& node = tree.nodes[node_idx];
  if (node.is_leaf) {
    return node.leaf_values;
  }
  const int info_id = node.infostate_id;
  const Player p = node.acting_player;
  const size_t k_cnt = node.child_node_ids.size();
  const std::vector<double> sigma_copy = (*infostates)[info_id].sigma;

  std::vector<std::array<double, kNumPlayers>> child_vals(k_cnt);
  std::array<double, kNumPlayers> node_val{{0.0, 0.0, 0.0, 0.0}};
  for (size_t a = 0; a < k_cnt; ++a) {
    std::array<double, kNumPlayers> next_reach = reach;
    next_reach[p] *= sigma_copy[a];
    child_vals[a] = TraverseEval(
        tree, node.child_node_ids[a], next_reach, world_weight, accumulate_q,
        infostates);
    for (int q = 0; q < kNumPlayers; ++q) {
      node_val[q] += sigma_copy[a] * child_vals[a][q];
    }
  }

  if (accumulate_q) {
    double cf_reach_opp = world_weight;
    for (int q = 0; q < kNumPlayers; ++q) {
      if (q != p) {
        cf_reach_opp *= reach[q];
      }
    }
    SubgameInfostate& info = (*infostates)[info_id];
    for (size_t a = 0; a < k_cnt; ++a) {
      info.iter_cf_q[a] += cf_reach_opp * child_vals[a][p];
    }
    info.iter_cf_weight += cf_reach_opp;
  }
  return node_val;
}

}  // namespace internal_subgame

inline EndgameSubgameResolveResult ResolveEndgameCombatSubgame(
    const State& root_state,
    Player hero,
    const EndgameSubgameResolveConfig& cfg,
    open_spiel::algorithms::Evaluator* evaluator,
    const IntrigueBeliefConfig* belief_cfg,
    const ActionsAndProbs& root_prior,
    Action baseline_action,
    uint64_t seed) {
  EndgameSubgameResolveResult res;
  if (!IsEligibleEndgameCombatSubgame(root_state, hero, cfg)) {
    return res;
  }
  const auto* dune = dynamic_cast<const DuneImperiumState*>(&root_state);
  if (dune == nullptr) {
    return res;
  }

  const std::vector<Action> root_legals = root_state.LegalActions();
  if (root_legals.size() < 2) {
    return res;
  }
  Action eff_baseline = baseline_action;
  if (std::find(root_legals.begin(), root_legals.end(), eff_baseline) ==
      root_legals.end()) {
    eff_baseline = root_legals.front();
  }
  res.baseline_action = eff_baseline;
  res.chosen_action = eff_baseline;

  const int num_worlds = std::max(1, cfg.num_belief_worlds);
  const int max_depth = std::max(1, cfg.max_tree_depth);
  const int max_iters = std::max(1, cfg.max_iterations);
  const double pkl_lambda = std::max(1e-3, cfg.pkl_lambda);

  std::vector<internal_subgame::SubgameWorldTree> worlds(num_worlds);
  std::unordered_map<std::string, int> key_to_id;
  std::vector<internal_subgame::SubgameInfostate> infostates;
  std::vector<Action> trace_buf;

  int built_worlds = 0;
  for (int w = 0; w < num_worlds; ++w) {
    const uint64_t wseed =
        dune_seed::DeriveSeed(seed, 0x454E4447ULL, static_cast<uint64_t>(w));
    std::unique_ptr<State> wstate =
        SampleBeliefGuidedWorld(*dune, hero, belief_cfg, wseed);
    if (!wstate) {
      wstate = root_state.Clone();
    }
    trace_buf.clear();
    worlds[w].root_idx = internal_subgame::BuildWorldTreeRecursive(
        *wstate, /*depth=*/0, w, max_depth, seed, &root_prior, evaluator,
        &trace_buf, &worlds[w], &key_to_id, &infostates);
    ++built_worlds;
  }

  if (infostates.empty() || worlds[0].root_idx < 0 ||
      worlds[0].nodes[worlds[0].root_idx].is_leaf) {
    return res;
  }

  const int root_info_id = worlds[0].nodes[worlds[0].root_idx].infostate_id;
  const double w_weight = 1.0 / static_cast<double>(built_worlds);
  const std::array<double, kNumPlayers> unit_reach{{1.0, 1.0, 1.0, 1.0}};

  for (int t = 0; t < max_iters; ++t) {
    for (auto& info : infostates) {
      std::fill(info.iter_cf_q.begin(), info.iter_cf_q.end(), 0.0);
      info.iter_cf_weight = 0.0;
    }
    for (int w = 0; w < built_worlds; ++w) {
      (void)internal_subgame::TraverseEval(
          worlds[w], worlds[w].root_idx, unit_reach, w_weight,
          /*accumulate_q=*/true, &infostates);
    }

    const double alpha_t = 2.0 / static_cast<double>(t + 2);
    for (auto& info : infostates) {
      if (info.iter_cf_weight <= 1e-12) {
        continue;
      }
      for (size_t a = 0; a < info.actions.size(); ++a) {
        const double q_a = info.iter_cf_q[a] / info.iter_cf_weight;
        const double target_l =
            std::log(std::max(1e-12, info.ref_mu[a])) + q_a / pkl_lambda;
        info.log_sigma[a] =
            (1.0 - alpha_t) * info.log_sigma[a] + alpha_t * target_l;
      }
      internal_subgame::SoftmaxInPlace(info.log_sigma, &info.sigma);
      for (size_t a = 0; a < info.actions.size(); ++a) {
        info.sigma_sum[a] += info.sigma[a];
      }
      info.update_count += 1;
    }
  }

  // Evaluate average policy on every root action across all sampled worlds.
  for (auto& info : infostates) {
    if (info.update_count > 0) {
      double s = 0.0;
      for (size_t a = 0; a < info.actions.size(); ++a) {
        info.sigma[a] =
            info.sigma_sum[a] / static_cast<double>(info.update_count);
        s += info.sigma[a];
      }
      if (s > 0.0 && std::isfinite(s)) {
        for (double& p : info.sigma) p /= s;
      } else {
        info.sigma = info.ref_mu;
      }
    }
  }

  const auto& root_info = infostates[root_info_id];
  const size_t num_root_actions = root_info.actions.size();
  res.root_action_values.assign(num_root_actions, 0.0);
  res.resolved_policy.reserve(num_root_actions);
  for (size_t a = 0; a < num_root_actions; ++a) {
    res.resolved_policy.push_back({root_info.actions[a], root_info.sigma[a]});
  }

  for (int w = 0; w < built_worlds; ++w) {
    const auto& rnode = worlds[w].nodes[worlds[w].root_idx];
    for (size_t a = 0; a < std::min(num_root_actions, rnode.child_node_ids.size());
         ++a) {
      std::array<double, kNumPlayers> child_reach = unit_reach;
      child_reach[hero] = 1.0;
      const auto cv = internal_subgame::TraverseEval(
          worlds[w], rnode.child_node_ids[a], child_reach, w_weight,
          /*accumulate_q=*/false, &infostates);
      res.root_action_values[a] += w_weight * cv[hero];
    }
  }

  size_t baseline_idx = 0;
  size_t best_idx = 0;
  for (size_t a = 0; a < num_root_actions; ++a) {
    if (root_info.actions[a] == eff_baseline) {
      baseline_idx = a;
    }
    if (res.root_action_values[a] > res.root_action_values[best_idx]) {
      best_idx = a;
    }
  }

  res.baseline_value = res.root_action_values[baseline_idx];
  res.chosen_value = res.root_action_values[best_idx];
  const double gain = res.chosen_value - res.baseline_value;
  res.overrode = (root_info.actions[best_idx] != eff_baseline) &&
                 (gain >= cfg.min_override_margin);
  res.chosen_action =
      res.overrode ? root_info.actions[best_idx] : eff_baseline;
  res.chosen_value =
      res.overrode ? res.chosen_value : res.baseline_value;
  res.solved = true;
  res.worlds_used = built_worlds;
  res.iterations_run = max_iters;
  res.infostates_expanded = static_cast<int>(infostates.size());
  return res;
}

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_ENDGAME_SUBGAME_RESOLVER_H_
