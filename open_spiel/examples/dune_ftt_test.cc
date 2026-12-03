#include <ATen/autocast_mode.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"
#include "open_spiel/examples/dune_ftt_evaluator.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_ftt_optimizer.h"
#include "open_spiel/examples/dune_ftt_train_sim.h"
#include "open_spiel/examples/dune_ftt_train_update.h"
#include "open_spiel/examples/dune_network_helpers.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/games/dune_imperium/dune_imperium_content.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/json.h"

namespace open_spiel {
namespace dune_ftt {
namespace {

[[noreturn]] void FailCheck(const char* file, int line, const std::string& msg) {
  std::ostringstream oss;
  oss << file << ":" << line << ": " << msg;
  throw std::runtime_error(oss.str());
}

#define FTT_CHECK(cond)                                                 \
  do {                                                                  \
    if (!(cond)) {                                                      \
      FailCheck(__FILE__, __LINE__, std::string("Check failed: ") + #cond); \
    }                                                                   \
  } while (false)

#define FTT_CHECK_MSG(cond, msg)                                        \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::ostringstream _ftt_oss;                                      \
      _ftt_oss << "Check failed: " << #cond << " (" << (msg) << ")";    \
      FailCheck(__FILE__, __LINE__, _ftt_oss.str());                    \
    }                                                                   \
  } while (false)

FttConfig MakeTinyCpuConfig(int64_t temporal_window = 4) {
  FttConfig cfg;
  cfg.d_model = 32;
  cfg.num_layers = 2;
  cfg.num_heads = 4;
  cfg.ffn_mult = 2;
  cfg.entity_embed_dim = 16;
  cfg.temporal_window = temporal_window;
  cfg.max_rope_len = 64;
  cfg.use_privileged_critic = true;
  cfg.enable_q_head = true;
  return cfg;
}

Action SampleChanceAction(const State& state, std::mt19937_64* rng) {
  const auto outcomes = state.ChanceOutcomes();
  FTT_CHECK(!outcomes.empty());
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double r = dist(*rng);
  double acc = 0.0;
  for (const auto& [act, prob] : outcomes) {
    acc += prob;
    if (r <= acc) {
      return act;
    }
  }
  return outcomes.back().first;
}

template <size_t N>
void VerifyFiniteArray(const float (&arr)[N], const char* name) {
  for (size_t i = 0; i < N; ++i) {
    FTT_CHECK_MSG(std::isfinite(arr[i]), std::string(name) + "[" + std::to_string(i) + "]");
  }
}

template <size_t R, size_t C>
void VerifyFiniteArray2D(const float (&arr)[R][C], const char* name) {
  for (size_t i = 0; i < R; ++i) {
    for (size_t j = 0; j < C; ++j) {
      FTT_CHECK_MSG(std::isfinite(arr[i][j]),
                    std::string(name) + "[" + std::to_string(i) + "][" + std::to_string(j) + "]");
    }
  }
}

template <size_t D0, size_t D1, size_t D2>
void VerifyFiniteArray3D(const float (&arr)[D0][D1][D2], const char* name) {
  for (size_t i = 0; i < D0; ++i) {
    for (size_t j = 0; j < D1; ++j) {
      for (size_t k = 0; k < D2; ++k) {
        FTT_CHECK_MSG(std::isfinite(arr[i][j][k]), name);
      }
    }
  }
}

void VerifyStepInputValid(const FttStepInput& s) {
  for (int i = 0; i < 4; ++i) {
    FTT_CHECK(s.player_leader_ids[i] >= 0 && s.player_leader_ids[i] <= kFttNumLeaderIds);
    FTT_CHECK(s.player_helena_reserve_ids[i] >= 0 &&
              s.player_helena_reserve_ids[i] <= kFttNumCardIds);
    for (int j = 0; j < 4; ++j) {
      FTT_CHECK(s.player_known_topdeck_ids[i][j] >= 0 &&
                s.player_known_topdeck_ids[i][j] <= kFttNumCardIds);
    }
  }
  for (int i = 0; i < 5; ++i) {
    FTT_CHECK(s.market_card_ids[i] >= 0 && s.market_card_ids[i] <= kFttNumCardIds);
  }
  for (int i = 0; i < 3; ++i) {
    FTT_CHECK(s.tleilaxu_imp_card_ids[i] >= 0 &&
              s.tleilaxu_imp_card_ids[i] <= kFttNumCardIds);
    FTT_CHECK(s.tech_ids[i] >= 0 && s.tech_ids[i] <= kFttNumTechIds);
  }
  FTT_CHECK(s.active_conflict_id >= 0 && s.active_conflict_id <= kFttNumConflictIds);
  for (int i = 0; i < 8; ++i) {
    FTT_CHECK(s.hand_slot_card_ids[i] >= 0 && s.hand_slot_card_ids[i] <= kFttNumCardIds);
  }
  for (int i = 0; i < 4; ++i) {
    FTT_CHECK(s.intrigue_slot_ids[i] >= 0 && s.intrigue_slot_ids[i] <= kFttNumIntrigueIds);
    FTT_CHECK(s.global_pending_intrigue_ids[i] >= 0 &&
              s.global_pending_intrigue_ids[i] <= kFttNumIntrigueIds);
  }
  FTT_CHECK(s.global_pending_card_id >= 0 && s.global_pending_card_id <= kFttNumCardIds);

  VerifyFiniteArray2D(s.player_scalars, "player_scalars");
  VerifyFiniteArray2D(s.player_self_card_bags, "player_self_card_bags");
  VerifyFiniteArray3D(s.player_opp_card_bags, "player_opp_card_bags");
  VerifyFiniteArray2D(s.opp_known_hand_bags, "opp_known_hand_bags");
  VerifyFiniteArray2D(s.opp_ilesa_candidates, "opp_ilesa_candidates");
  VerifyFiniteArray2D(s.player_tech_owned, "player_tech_owned");
  VerifyFiniteArray2D(s.player_tech_flipped, "player_tech_flipped");
  VerifyFiniteArray(s.self_intrigue_bag, "self_intrigue_bag");
  VerifyFiniteArray2D(s.space_scalars, "space_scalars");
  VerifyFiniteArray2D(s.market_scalars, "market_scalars");
  VerifyFiniteArray2D(s.reserve_scalars, "reserve_scalars");
  VerifyFiniteArray2D(s.tleilaxu_scalars, "tleilaxu_scalars");
  VerifyFiniteArray2D(s.tech_scalars, "tech_scalars");
  VerifyFiniteArray2D(s.faction_scalars, "faction_scalars");
  VerifyFiniteArray(s.conflict_scalars, "conflict_scalars");
  VerifyFiniteArray2D(s.hand_slot_scalars, "hand_slot_scalars");
  VerifyFiniteArray2D(s.intrigue_slot_scalars, "intrigue_slot_scalars");
  VerifyFiniteArray(s.global_scalars, "global_scalars");
}

void VerifyTensorShapeAndFinite(const torch::Tensor& t,
                                const std::vector<int64_t>& expected_shape,
                                torch::ScalarType expected_dtype) {
  FTT_CHECK(t.defined());
  FTT_CHECK(t.scalar_type() == expected_dtype);
  FTT_CHECK(t.sizes().vec() == expected_shape);
  if (expected_dtype == torch::kFloat32 && t.numel() > 0) {
    FTT_CHECK(torch::isfinite(t).all().item<bool>());
  }
}

struct CollectedStepSample {
  std::unique_ptr<State> state;
  Player player = 0;
  FttStepInput step;
  FttPrivilegedOverlay priv;
  dune_semantic::CandidateActionData cands;
  std::vector<int64_t> field_indices;
};

std::vector<CollectedStepSample> CollectRandomDecisionSamples(
    const Game& game, int target_count, uint64_t seed) {
  std::vector<CollectedStepSample> out;
  std::mt19937_64 rng(seed);
  int game_idx = 0;
  while (static_cast<int>(out.size()) < target_count) {
    auto state = game.NewInitialState();
    int moves = 0;
    while (!state->IsTerminal() && static_cast<int>(out.size()) < target_count) {
      ++moves;
      FTT_CHECK(moves <= 5000);
      if (state->IsChanceNode()) {
        state->ApplyAction(SampleChanceAction(*state, &rng));
        continue;
      }
      const Player player = state->CurrentPlayer();
      const auto* di_state =
          dynamic_cast<const dune_imperium::DuneImperiumState*>(state.get());
      FTT_CHECK(di_state != nullptr);
      const std::vector<Action> legal = state->LegalActions();
      FTT_CHECK(!legal.empty());

      if ((moves + game_idx) % 3 == 0) {
        CollectedStepSample sample;
        sample.state = state->Clone();
        sample.player = player;
        ExtractFttStepInput(*di_state, player, legal, &sample.step, &sample.cands);
        ExtractFttPrivilegedOverlay(*di_state, player, &sample.priv);
        sample.field_indices.resize(legal.size());
        for (size_t i = 0; i < legal.size(); ++i) {
          sample.field_indices[i] =
              MapActionToFieldIndex(*di_state, player, legal[i], sample.step);
        }
        out.push_back(std::move(sample));
      }

      std::uniform_int_distribution<size_t> act_dist(0, legal.size() - 1);
      state->ApplyAction(legal[act_dist(rng)]);
    }
    ++game_idx;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. TestFieldCompletenessAndActionMapping
// ---------------------------------------------------------------------------
void TestFieldCompletenessAndActionMapping() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  // Verify all 5 static content tables.
  {
    const torch::Tensor card_tbl = BuildCardContentTable();
    const torch::Tensor intr_tbl = BuildIntrigueContentTable();
    const torch::Tensor tech_tbl = BuildTechContentTable();
    const torch::Tensor space_tbl = BuildSpaceContentTable();
    const torch::Tensor conf_tbl = BuildConflictContentTable();

    VerifyTensorShapeAndFinite(card_tbl, {127, 24}, torch::kFloat32);
    VerifyTensorShapeAndFinite(intr_tbl, {63, 8}, torch::kFloat32);
    VerifyTensorShapeAndFinite(tech_tbl, {19, 6}, torch::kFloat32);
    VerifyTensorShapeAndFinite(space_tbl, {22, 32}, torch::kFloat32);
    VerifyTensorShapeAndFinite(conf_tbl, {23, 20}, torch::kFloat32);
  }

  std::vector<CollectedStepSample> batch_samples;
  int64_t total_decision_nodes = 0;

  for (int g = 0; g < 10; ++g) {
    std::mt19937_64 rng(10000ULL + static_cast<uint64_t>(g) * 97ULL);
    std::unique_ptr<State> state = game->NewInitialState();
    int moves = 0;
    while (!state->IsTerminal()) {
      ++moves;
      FTT_CHECK(moves <= 5000);
      if (state->IsChanceNode()) {
        state->ApplyAction(SampleChanceAction(*state, &rng));
        continue;
      }

      const Player player = state->CurrentPlayer();
      FTT_CHECK(player >= 0 && player < 4);
      const auto* di_state =
          dynamic_cast<const dune_imperium::DuneImperiumState*>(state.get());
      FTT_CHECK(di_state != nullptr);

      const std::vector<Action> legal = state->LegalActions();
      FTT_CHECK(!legal.empty());

      FttStepInput step;
      dune_semantic::CandidateActionData cands;
      ExtractFttStepInput(*di_state, player, legal, &step, &cands);
      VerifyStepInputValid(step);
      FTT_CHECK(cands.size() == legal.size());

      std::vector<int64_t> fidx(legal.size());
      for (size_t i = 0; i < legal.size(); ++i) {
        const int idx = MapActionToFieldIndex(*di_state, player, legal[i], step);
        FTT_CHECK_MSG(idx >= 0 && idx < kFttNumFields,
                      "action=" + std::to_string(legal[i]) + " mapped to " +
                          std::to_string(idx));
        fidx[i] = idx;
      }

      if (batch_samples.size() < 16 && (total_decision_nodes % 13 == 0)) {
        CollectedStepSample s;
        s.state = state->Clone();
        s.player = player;
        s.step = step;
        s.cands = cands;
        s.field_indices = fidx;
        batch_samples.push_back(std::move(s));
      }

      ++total_decision_nodes;
      std::uniform_int_distribution<size_t> act_dist(0, legal.size() - 1);
      state->ApplyAction(legal[act_dist(rng)]);
    }
  }
  FTT_CHECK(total_decision_nodes > 100);
  FTT_CHECK(batch_samples.size() == 16);

  // Verify PackFttStepBatch and both overloads of PackFttCandidates.
  const int64_t N = static_cast<int64_t>(batch_samples.size());
  std::vector<const FttStepInput*> step_ptrs;
  std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
  std::vector<const dune_imperium::DuneImperiumState*> state_ptrs;
  std::vector<Player> players;
  std::vector<std::vector<int64_t>> field_indices_per_row;
  int64_t expected_m = 0;
  for (const auto& s : batch_samples) {
    step_ptrs.push_back(&s.step);
    cand_ptrs.push_back(&s.cands);
    state_ptrs.push_back(
        static_cast<const dune_imperium::DuneImperiumState*>(s.state.get()));
    players.push_back(s.player);
    field_indices_per_row.push_back(s.field_indices);
    expected_m += static_cast<int64_t>(s.cands.size());
  }

  const FttStepBatch batch = PackFttStepBatch(step_ptrs);
  VerifyTensorShapeAndFinite(batch.player_leader_ids, {N, 4}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.player_helena_reserve_ids, {N, 4}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.player_known_topdeck_ids, {N, 4, 4}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.player_scalars, {N, 4, kFttPlayerScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.player_self_card_bags, {N, 5, kFttNumCardIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.player_opp_card_bags, {N, 3, 4, kFttNumCardIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.opp_known_hand_bags, {N, 3, kFttNumCardIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.opp_ilesa_candidates, {N, 3, kFttNumCardIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.player_tech_owned, {N, 4, kFttNumTechIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.player_tech_flipped, {N, 4, kFttNumTechIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.self_intrigue_bag, {N, kFttNumIntrigueIds},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.space_scalars, {N, 22, kFttSpaceScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.market_card_ids, {N, 5}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.market_scalars, {N, 5, kFttMarketScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.reserve_scalars, {N, 2, kFttMarketScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.tleilaxu_imp_card_ids, {N, 3}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.tleilaxu_scalars, {N, 3, kFttMarketScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.tech_ids, {N, 3}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.tech_scalars, {N, 3, kFttMarketScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.faction_scalars, {N, 4, kFttFactionScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.active_conflict_id, {N}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.conflict_scalars, {N, kFttConflictScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.hand_slot_card_ids, {N, 8}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.hand_slot_scalars, {N, 8, kFttHandIntrigueScalarDim},
                             torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.intrigue_slot_ids, {N, 4}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.intrigue_slot_scalars,
                             {N, 4, kFttHandIntrigueScalarDim}, torch::kFloat32);
  VerifyTensorShapeAndFinite(batch.global_pending_card_id, {N}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.global_pending_intrigue_ids, {N, 4}, torch::kInt64);
  VerifyTensorShapeAndFinite(batch.global_scalars, {N, kFttGlobalScalarDim},
                             torch::kFloat32);

  const FttPackedCandidates cands_over1 =
      PackFttCandidates(state_ptrs.data(), players, step_ptrs, cand_ptrs);
  const FttPackedCandidates cands_over2 =
      PackFttCandidates(cand_ptrs, field_indices_per_row);

  for (const auto* pc : {&cands_over1, &cands_over2}) {
    VerifyTensorShapeAndFinite(pc->row_idx, {expected_m}, torch::kInt64);
    VerifyTensorShapeAndFinite(pc->action_id, {expected_m}, torch::kInt64);
    VerifyTensorShapeAndFinite(pc->field_idx, {expected_m}, torch::kInt64);
    VerifyTensorShapeAndFinite(pc->sem_feats,
                               {expected_m, dune_semantic::kSemanticFeatDim},
                               torch::kFloat32);
    VerifyTensorShapeAndFinite(pc->card_id, {expected_m}, torch::kInt64);
    VerifyTensorShapeAndFinite(pc->space_id, {expected_m}, torch::kInt64);
    VerifyTensorShapeAndFinite(pc->v5_ctx, {expected_m, dune_semantic::kV5CtxDim},
                               torch::kFloat32);
    VerifyTensorShapeAndFinite(pc->v5_item_id, {expected_m}, torch::kInt64);
    FTT_CHECK(static_cast<int64_t>(pc->row_offsets.size()) == N + 1);
    FTT_CHECK(pc->row_offsets.front() == 0);
    FTT_CHECK(pc->row_offsets.back() == expected_m);
  }
  FTT_CHECK(torch::equal(cands_over1.field_idx, cands_over2.field_idx));
  FTT_CHECK(torch::equal(cands_over1.action_id, cands_over2.action_id));
}

// ---------------------------------------------------------------------------
// 2. TestStrictActorPrivacyAndPrivilegedCritic
// ---------------------------------------------------------------------------
void TestStrictActorPrivacyAndPrivilegedCritic() {
  torch::manual_seed(2026);
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
  auto actor = std::make_shared<DuneFttActorImpl>(cfg);
  auto critic = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
  actor->to(torch::kCPU);
  critic->to(torch::kCPU);
  actor->eval();
  critic->eval();
  torch::NoGradGuard no_grad;

  std::mt19937_64 game_rng(314159);
  std::mt19937_64 resample_rng(271828);
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  int sampled_states = 0;
  int priv_diffs_observed = 0;
  int critic_output_diffs_observed = 0;
  int game_idx = 0;

  while (sampled_states < 20) {
    auto state = game->NewInitialState();
    int decision_steps = 0;
    int moves = 0;
    while (!state->IsTerminal() && sampled_states < 20) {
      ++moves;
      FTT_CHECK(moves <= 5000);
      if (state->IsChanceNode()) {
        state->ApplyAction(SampleChanceAction(*state, &game_rng));
        continue;
      }

      ++decision_steps;
      const Player player = state->CurrentPlayer();
      const std::vector<Action> legal = state->LegalActions();
      FTT_CHECK(!legal.empty());

      if (decision_steps >= 15 && (decision_steps % 6 == 0)) {
        const auto* di_orig =
            dynamic_cast<const dune_imperium::DuneImperiumState*>(state.get());
        FTT_CHECK(di_orig != nullptr);

        FttStepInput step_orig;
        dune_semantic::CandidateActionData cands_orig;
        ExtractFttStepInput(*di_orig, player, legal, &step_orig, &cands_orig);

        FttPrivilegedOverlay priv_orig;
        ExtractFttPrivilegedOverlay(*di_orig, player, &priv_orig);

        const auto* state_ptr = di_orig;
        const FttStepBatch batch_orig = PackFttStepBatch({&step_orig});
        const FttPackedCandidates pc_orig =
            PackFttCandidates(&state_ptr, {player}, {&step_orig}, {&cands_orig});
        const torch::Tensor ep_id = torch::ones({1, 1}, torch::kInt64);
        const FttActorSequenceOutput out_orig =
            actor->ForwardSequence(1, 1, batch_orig, pc_orig, ep_id);

        const FttPrivilegedBatch pbatch_orig =
            PackFttPrivilegedBatch({&priv_orig});
        const FttCriticOutput cout_orig =
            critic->Forward(batch_orig, pbatch_orig, &pc_orig);

        for (int r = 0; r < 4; ++r) {
          std::unique_ptr<State> resampled = state->ResampleFromInfostate(
              player, [&]() { return u01(resample_rng); });
          const auto* di_res =
              dynamic_cast<const dune_imperium::DuneImperiumState*>(resampled.get());
          FTT_CHECK(di_res != nullptr);
          const std::vector<Action> legal_res = resampled->LegalActions();
          FTT_CHECK(legal_res == legal);

          FttStepInput step_res;
          dune_semantic::CandidateActionData cands_res;
          ExtractFttStepInput(*di_res, player, legal_res, &step_res, &cands_res);

          // Bitwise-identical actor features across infostate resampling.
          FTT_CHECK_MSG(std::memcmp(&step_orig, &step_res, sizeof(FttStepInput)) == 0,
                        "FttStepInput differed after ResampleFromInfostate at state " +
                            std::to_string(sampled_states) + " resample " +
                            std::to_string(r));

          const auto* res_ptr = di_res;
          const FttStepBatch batch_res = PackFttStepBatch({&step_res});
          const FttPackedCandidates pc_res =
              PackFttCandidates(&res_ptr, {player}, {&step_res}, {&cands_res});
          const FttActorSequenceOutput out_res =
              actor->ForwardSequence(1, 1, batch_res, pc_res, ep_id);

          const float v_diff =
              (out_orig.v_pub - out_res.v_pub).abs().max().item<float>();
          FTT_CHECK(v_diff < 1e-6f);
          if (out_orig.cand_logits.numel() > 0) {
            const float l_diff =
                (out_orig.cand_logits - out_res.cand_logits).abs().max().item<float>();
            FTT_CHECK(l_diff < 1e-6f);
          }

          FttPrivilegedOverlay priv_res;
          ExtractFttPrivilegedOverlay(*di_res, player, &priv_res);
          if (std::memcmp(&priv_orig, &priv_res, sizeof(FttPrivilegedOverlay)) != 0) {
            ++priv_diffs_observed;
            const FttPrivilegedBatch pbatch_res =
                PackFttPrivilegedBatch({&priv_res});
            const FttCriticOutput cout_res =
                critic->Forward(batch_orig, pbatch_res, &pc_orig);
            FTT_CHECK(torch::isfinite(cout_res.v_priv).all().item<bool>());
            const float cv_diff =
                (cout_orig.v_priv - cout_res.v_priv).abs().max().item<float>();
            float cq_diff = 0.0f;
            if (cout_orig.q_priv.defined() && cout_orig.q_priv.numel() > 0) {
              FTT_CHECK(torch::isfinite(cout_res.q_priv).all().item<bool>());
              cq_diff =
                  (cout_orig.q_priv - cout_res.q_priv).abs().max().item<float>();
            }
            if (cv_diff > 1e-9f || cq_diff > 1e-9f) {
              ++critic_output_diffs_observed;
            }
          }
        }
        ++sampled_states;
      }

      std::uniform_int_distribution<size_t> act_dist(0, legal.size() - 1);
      state->ApplyAction(legal[act_dist(game_rng)]);
    }
    ++game_idx;
    FTT_CHECK(game_idx < 30);
  }
  FTT_CHECK(sampled_states == 20);
  FTT_CHECK(priv_diffs_observed > 0);
  FTT_CHECK(critic_output_diffs_observed > 0);
}

// ---------------------------------------------------------------------------
// 3. TestKvCacheParityAndWindowEviction
// ---------------------------------------------------------------------------
void TestKvCacheParityAndWindowEviction() {
  torch::manual_seed(3030);
  const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
  auto actor = std::make_shared<DuneFttActorImpl>(cfg);
  actor->to(torch::kCPU);
  actor->eval();
  torch::NoGradGuard no_grad;

  constexpr int64_t B = 3;
  constexpr int64_t T = 10;  // T=10 > W=4 exercises sliding-window eviction

  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::vector<CollectedStepSample> samples =
      CollectRandomDecisionSamples(*game, static_cast<int>(B * T), 424242);
  FTT_CHECK(static_cast<int64_t>(samples.size()) == B * T);

  // Staggered episode_ids:
  // slot 0: resets at t=5
  // slot 1: never resets (wraps W=4 multiple times)
  // slot 2: resets at t=3 and t=7
  const int64_t ep_table[B][T] = {
      {1, 1, 1, 1, 1, 2, 2, 2, 2, 2},
      {10, 10, 10, 10, 10, 10, 10, 10, 10, 10},
      {20, 20, 20, 21, 21, 21, 21, 22, 22, 22},
  };

  std::vector<const FttStepInput*> seq_steps;
  std::vector<const dune_semantic::CandidateActionData*> seq_cands;
  std::vector<std::vector<int64_t>> seq_fidx;
  std::vector<int64_t> ep_flat;
  seq_steps.reserve(B * T);
  seq_cands.reserve(B * T);
  seq_fidx.reserve(B * T);
  ep_flat.reserve(B * T);

  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = 0; t < T; ++t) {
      const auto& s = samples[b * T + t];
      seq_steps.push_back(&s.step);
      seq_cands.push_back(&s.cands);
      seq_fidx.push_back(s.field_indices);
      ep_flat.push_back(ep_table[b][t]);
    }
  }

  const FttStepBatch seq_batch = PackFttStepBatch(seq_steps);
  const FttPackedCandidates seq_pc = PackFttCandidates(seq_cands, seq_fidx);
  const torch::Tensor ep_ids =
      torch::tensor(ep_flat, torch::kInt64).view({B, T});

  const FttActorSequenceOutput seq_out =
      actor->ForwardSequence(B, T, seq_batch, seq_pc, ep_ids);

  FttKvCache cache;
  cache.Allocate(B, cfg, torch::kCPU, torch::kFloat32);
  const torch::Tensor all_slots = torch::tensor({0, 1, 2}, torch::kInt64);

  double max_v_diff = 0.0;
  double max_logit_diff = 0.0;

  for (int64_t t = 0; t < T; ++t) {
    std::vector<int64_t> reset_slots;
    for (int64_t b = 0; b < B; ++b) {
      if (t == 0 || ep_table[b][t] != ep_table[b][t - 1]) {
        reset_slots.push_back(b);
      }
    }
    if (!reset_slots.empty()) {
      cache.ResetSlots(reset_slots);
    }

    std::vector<const FttStepInput*> step_ptrs;
    std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
    std::vector<std::vector<int64_t>> fidx_rows;
    for (int64_t b = 0; b < B; ++b) {
      const auto& s = samples[b * T + t];
      step_ptrs.push_back(&s.step);
      cand_ptrs.push_back(&s.cands);
      fidx_rows.push_back(s.field_indices);
    }

    const FttStepBatch step_batch = PackFttStepBatch(step_ptrs);
    const FttPackedCandidates step_pc = PackFttCandidates(cand_ptrs, fidx_rows);
    const FttActorStepOutput step_out =
        actor->ForwardStep(step_batch, step_pc, cache, all_slots, /*advance_pos=*/true);

    const torch::Tensor seq_v_t = seq_out.v_pub.select(1, t);
    max_v_diff = std::max(
        max_v_diff, (step_out.v_pub - seq_v_t).abs().max().item<double>());

    for (int64_t b = 0; b < B; ++b) {
      const int64_t seq_row = b * T + t;
      const int64_t seq_beg = seq_pc.row_offsets[seq_row];
      const int64_t seq_end = seq_pc.row_offsets[seq_row + 1];
      const int64_t step_beg = step_pc.row_offsets[b];
      const int64_t step_end = step_pc.row_offsets[b + 1];
      FTT_CHECK(seq_end - seq_beg == step_end - step_beg);
      if (step_end > step_beg) {
        const torch::Tensor sl_seq =
            seq_out.cand_logits.narrow(0, seq_beg, seq_end - seq_beg);
        const torch::Tensor sl_step =
            step_out.cand_logits.narrow(0, step_beg, step_end - step_beg);
        max_logit_diff = std::max(
            max_logit_diff, (sl_seq - sl_step).abs().max().item<double>());
      }
    }
  }

  FTT_CHECK_MSG(max_v_diff < 1e-4, "max_v_diff=" + std::to_string(max_v_diff));
  FTT_CHECK_MSG(max_logit_diff < 1e-4,
                "max_logit_diff=" + std::to_string(max_logit_diff));
}

// ---------------------------------------------------------------------------
// 4. TestEpisodeBoundaryIsolationAndSpatialMode
// ---------------------------------------------------------------------------
void TestEpisodeBoundaryIsolationAndSpatialMode() {
  torch::manual_seed(4040);
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");

  // Part A: Episode boundary isolation with W=4, B=2, T=8, reset at t_reset=4.
  {
    const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    actor->to(torch::kCPU);
    actor->eval();
    torch::NoGradGuard no_grad;

    constexpr int64_t B = 2;
    constexpr int64_t T = 8;
    constexpr int64_t t_reset = 4;

    std::vector<CollectedStepSample> samples_a =
        CollectRandomDecisionSamples(*game, static_cast<int>(B * T), 7777);
    std::vector<CollectedStepSample> samples_b =
        CollectRandomDecisionSamples(*game, static_cast<int>(B * T), 8888);

    std::vector<FttStepInput> steps_a(B * T);
    std::vector<FttStepInput> steps_b(B * T);
    std::vector<const FttStepInput*> ptrs_a(B * T);
    std::vector<const FttStepInput*> ptrs_b(B * T);
    std::vector<const dune_semantic::CandidateActionData*> cands_a(B * T);
    std::vector<const dune_semantic::CandidateActionData*> cands_b(B * T);
    std::vector<std::vector<int64_t>> fidx_a(B * T);
    std::vector<std::vector<int64_t>> fidx_b(B * T);
    std::vector<int64_t> ep_ids_vec(B * T);

    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = 0; t < T; ++t) {
        const int64_t idx = b * T + t;
        steps_a[idx] = samples_a[idx].step;
        if (t < t_reset) {
          // Perturb t < t_reset with another valid step + +5.0f scalar shift.
          steps_b[idx] = samples_b[idx].step;
          for (int p = 0; p < 4; ++p) {
            for (int k = 0; k < kFttPlayerScalarDim; ++k) {
              steps_b[idx].player_scalars[p][k] += 5.0f;
            }
          }
          for (int k = 0; k < kFttGlobalScalarDim; ++k) {
            steps_b[idx].global_scalars[k] += 5.0f;
          }
          cands_b[idx] = &samples_b[idx].cands;
          fidx_b[idx] = samples_b[idx].field_indices;
        } else {
          // Keep t >= t_reset identical between A and B.
          steps_b[idx] = samples_a[idx].step;
          cands_b[idx] = &samples_a[idx].cands;
          fidx_b[idx] = samples_a[idx].field_indices;
        }
        ptrs_a[idx] = &steps_a[idx];
        ptrs_b[idx] = &steps_b[idx];
        cands_a[idx] = &samples_a[idx].cands;
        fidx_a[idx] = samples_a[idx].field_indices;
        ep_ids_vec[idx] = (t < t_reset) ? (100 + b) : (200 + b);
      }
    }

    const FttStepBatch batch_a = PackFttStepBatch(ptrs_a);
    const FttStepBatch batch_b = PackFttStepBatch(ptrs_b);
    const FttPackedCandidates pc_a = PackFttCandidates(cands_a, fidx_a);
    const FttPackedCandidates pc_b = PackFttCandidates(cands_b, fidx_b);
    const torch::Tensor ep_ids =
        torch::tensor(ep_ids_vec, torch::kInt64).view({B, T});

    const FttActorSequenceOutput out_a =
        actor->ForwardSequence(B, T, batch_a, pc_a, ep_ids);
    const FttActorSequenceOutput out_b =
        actor->ForwardSequence(B, T, batch_b, pc_b, ep_ids);

    for (int64_t b = 0; b < B; ++b) {
      for (int64_t t = t_reset; t < T; ++t) {
        const float v_diff = std::abs(out_a.v_pub[b][t].item<float>() -
                                      out_b.v_pub[b][t].item<float>());
        FTT_CHECK_MSG(v_diff < 1e-6f, "Boundary leak in v_pub: " + std::to_string(v_diff));
        const int64_t r = b * T + t;
        const int64_t beg_a = pc_a.row_offsets[r];
        const int64_t end_a = pc_a.row_offsets[r + 1];
        const int64_t beg_b = pc_b.row_offsets[r];
        const int64_t end_b = pc_b.row_offsets[r + 1];
        FTT_CHECK(end_a - beg_a == end_b - beg_b);
        if (end_a > beg_a) {
          const float l_diff =
              (out_a.cand_logits.narrow(0, beg_a, end_a - beg_a) -
               out_b.cand_logits.narrow(0, beg_b, end_b - beg_b))
                  .abs()
                  .max()
                  .item<float>();
          FTT_CHECK_MSG(l_diff < 1e-6f,
                        "Boundary leak in cand_logits: " + std::to_string(l_diff));
        }
      }
    }
  }

  // Part B: Spatial-only mode (temporal_window = 1).
  {
    const FttConfig spatial_cfg = MakeTinyCpuConfig(/*temporal_window=*/1);
    auto actor = std::make_shared<DuneFttActorImpl>(spatial_cfg);
    actor->to(torch::kCPU);
    actor->eval();
    torch::NoGradGuard no_grad;

    for (size_t l = 0; l < actor->blocks->size(); ++l) {
      FTT_CHECK(!actor->blocks->ptr<FttBlockImpl>(l)->has_temporal_);
    }

    constexpr int64_t B = 2;
    constexpr int64_t T = 4;
    std::vector<CollectedStepSample> samples =
        CollectRandomDecisionSamples(*game, static_cast<int>(B * T), 9999);

    std::vector<const FttStepInput*> seq_steps;
    std::vector<const dune_semantic::CandidateActionData*> seq_cands;
    std::vector<std::vector<int64_t>> seq_fidx;
    for (int64_t i = 0; i < B * T; ++i) {
      seq_steps.push_back(&samples[i].step);
      seq_cands.push_back(&samples[i].cands);
      seq_fidx.push_back(samples[i].field_indices);
    }

    const FttStepBatch seq_batch = PackFttStepBatch(seq_steps);
    const FttPackedCandidates seq_pc = PackFttCandidates(seq_cands, seq_fidx);
    const torch::Tensor ep_ids = torch::ones({B, T}, torch::kInt64);
    const FttActorSequenceOutput seq_out =
        actor->ForwardSequence(B, T, seq_batch, seq_pc, ep_ids);

    FttKvCache cache;
    cache.Allocate(B, spatial_cfg, torch::kCPU, torch::kFloat32);
    FTT_CHECK(cache.k_cache.empty());
    FTT_CHECK(cache.v_cache.empty());
    const torch::Tensor slots = torch::tensor({0, 1}, torch::kInt64);

    for (int64_t t = 0; t < T; ++t) {
      std::vector<const FttStepInput*> st_steps;
      std::vector<const dune_semantic::CandidateActionData*> st_cands;
      std::vector<std::vector<int64_t>> st_fidx;
      for (int64_t b = 0; b < B; ++b) {
        const auto& s = samples[b * T + t];
        st_steps.push_back(&s.step);
        st_cands.push_back(&s.cands);
        st_fidx.push_back(s.field_indices);
      }
      const FttStepBatch sb = PackFttStepBatch(st_steps);
      const FttPackedCandidates spc = PackFttCandidates(st_cands, st_fidx);
      const FttActorStepOutput step_out =
          actor->ForwardStep(sb, spc, cache, slots, /*advance_pos=*/true);

      const float v_diff =
          (step_out.v_pub - seq_out.v_pub.select(1, t)).abs().max().item<float>();
      FTT_CHECK(v_diff < 1e-5f);
      for (int64_t b = 0; b < B; ++b) {
        const int64_t r = b * T + t;
        const int64_t seq_beg = seq_pc.row_offsets[r];
        const int64_t seq_end = seq_pc.row_offsets[r + 1];
        const int64_t st_beg = spc.row_offsets[b];
        const int64_t st_end = spc.row_offsets[b + 1];
        FTT_CHECK(seq_end - seq_beg == st_end - st_beg);
        if (st_end > st_beg) {
          const float l_diff =
              (seq_out.cand_logits.narrow(0, seq_beg, seq_end - seq_beg) -
               step_out.cand_logits.narrow(0, st_beg, st_end - st_beg))
                  .abs()
                  .max()
                  .item<float>();
          FTT_CHECK(l_diff < 1e-5f);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. TestMuonAdamWOptimizer
// ---------------------------------------------------------------------------
void TestMuonAdamWOptimizer() {
  torch::manual_seed(5050);

  // Part A: NewtonSchulz5 orthogonality on tall [32, 16] and wide [16, 32] Gaussian matrices.
  {
    const torch::Tensor tall = torch::randn({32, 16}, torch::kFloat32);
    const torch::Tensor tall_orth = DuneMuonAdamW::NewtonSchulz5(tall);
    FTT_CHECK(tall_orth.sizes() == tall.sizes());
    const torch::Tensor gram_tall = torch::matmul(tall_orth.t(), tall_orth);
    const double err_tall =
        (gram_tall - torch::eye(16, torch::kFloat32)).norm().item<double>() /
        std::sqrt(16.0);
    FTT_CHECK_MSG(err_tall < 0.45, "err_tall=" + std::to_string(err_tall));
    const torch::Tensor sv_tall = torch::linalg_svdvals(tall_orth);
    FTT_CHECK(sv_tall.min().item<double>() > 0.5);
    FTT_CHECK(sv_tall.max().item<double>() < 1.35);

    const torch::Tensor tall_orth_12 = DuneMuonAdamW::NewtonSchulz5(tall, /*steps=*/12);
    const torch::Tensor gram_tall_12 = torch::matmul(tall_orth_12.t(), tall_orth_12);
    const double err_tall_12 =
        (gram_tall_12 - torch::eye(16, torch::kFloat32)).norm().item<double>() /
        std::sqrt(16.0);
    FTT_CHECK_MSG(err_tall_12 < 0.45, "err_tall_12=" + std::to_string(err_tall_12));
    const torch::Tensor sv_tall_12 = torch::linalg_svdvals(tall_orth_12);
    FTT_CHECK(sv_tall_12.min().item<double>() > 0.5);
    FTT_CHECK(sv_tall_12.max().item<double>() < 1.35);

    const torch::Tensor wide = torch::randn({16, 32}, torch::kFloat32);
    const torch::Tensor wide_orth = DuneMuonAdamW::NewtonSchulz5(wide);
    FTT_CHECK(wide_orth.sizes() == wide.sizes());
    const torch::Tensor gram_wide = torch::matmul(wide_orth, wide_orth.t());
    const double err_wide =
        (gram_wide - torch::eye(16, torch::kFloat32)).norm().item<double>() /
        std::sqrt(16.0);
    FTT_CHECK_MSG(err_wide < 0.45, "err_wide=" + std::to_string(err_wide));
    const torch::Tensor sv_wide = torch::linalg_svdvals(wide_orth);
    FTT_CHECK(sv_wide.min().item<double>() > 0.5);
    FTT_CHECK(sv_wide.max().item<double>() < 1.35);
  }

  // Part B: Parameter partition & schedule verification.
  const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
  auto actor = std::make_shared<DuneFttActorImpl>(cfg);
  auto critic = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
  actor->to(torch::kCPU);
  critic->to(torch::kCPU);

  FttOptimConfig opt_cfg;
  opt_cfg.use_muon = true;
  opt_cfg.muon_lr = 2e-5;
  opt_cfg.adam_lr = 2e-5;
  DuneMuonAdamW opt(actor, critic, opt_cfg);

  std::unordered_set<void*> unique_trainable;
  for (const auto& mod :
       std::vector<std::shared_ptr<torch::nn::Module>>{actor, critic}) {
    for (const auto& p : mod->parameters(/*recurse=*/true)) {
      if (p.defined() && p.requires_grad()) {
        unique_trainable.insert(static_cast<void*>(p.unsafeGetTensorImpl()));
      }
    }
  }
  FTT_CHECK(opt.MuonParamCount() > 0);
  FTT_CHECK(opt.AdamParamCount() > 0);
  FTT_CHECK(opt.MuonParamCount() + opt.AdamParamCount() ==
            static_cast<int64_t>(unique_trainable.size()));

  bool saw_attn = false;
  bool saw_ffn = false;
  bool saw_action_head = false;
  bool saw_q_head = false;
  for (const std::string& name : opt.MuonParamNames()) {
    FTT_CHECK_MSG(name.find("emb") == std::string::npos, name);
    FTT_CHECK_MSG(name.find("norm") == std::string::npos, name);
    FTT_CHECK_MSG(!(name.find("head") != std::string::npos &&
                    name.find("out") != std::string::npos),
                  name);
    if (name.find("attn") != std::string::npos) saw_attn = true;
    if (name.find("ffn") != std::string::npos) saw_ffn = true;
    if (name.find("action_head") != std::string::npos) saw_action_head = true;
    if (name.find("q_head") != std::string::npos) saw_q_head = true;
  }
  FTT_CHECK(saw_attn && saw_ffn && saw_action_head && saw_q_head);

  FTT_CHECK(std::abs(DuneMuonAdamW::ComputeInvSqrtSchedule(1, 100) - 1.0) < 1e-12);
  FTT_CHECK(std::abs(DuneMuonAdamW::ComputeInvSqrtSchedule(100, 100) - 1.0) < 1e-12);
  FTT_CHECK(std::abs(DuneMuonAdamW::ComputeInvSqrtSchedule(400, 100) - 0.5) < 1e-12);
  FTT_CHECK(std::abs(DuneMuonAdamW::ComputeInvSqrtSchedule(9, 0) - (1.0 / 3.0)) < 1e-12);

  // Part C: 10 synthetic gradient descent steps -> finite decreasing loss.
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::vector<CollectedStepSample> samples =
      CollectRandomDecisionSamples(*game, 4, 5151);

  std::vector<const FttStepInput*> step_ptrs;
  std::vector<const FttPrivilegedOverlay*> priv_ptrs;
  std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
  std::vector<std::vector<int64_t>> fidx_rows;
  for (const auto& s : samples) {
    step_ptrs.push_back(&s.step);
    priv_ptrs.push_back(&s.priv);
    cand_ptrs.push_back(&s.cands);
    fidx_rows.push_back(s.field_indices);
  }
  const FttStepBatch batch = PackFttStepBatch(step_ptrs);
  const FttPrivilegedBatch pbatch = PackFttPrivilegedBatch(priv_ptrs);
  const FttPackedCandidates pc = PackFttCandidates(cand_ptrs, fidx_rows);
  const torch::Tensor ep_ids = torch::ones({2, 2}, torch::kInt64);

  actor->train();
  critic->train();
  double first_loss = 0.0;
  double last_loss = 0.0;
  for (int step = 0; step < 10; ++step) {
    opt.ZeroGrad(true);
    const FttActorSequenceOutput a_out =
        actor->ForwardSequence(2, 2, batch, pc, ep_ids);
    const FttCriticOutput c_out = critic->Forward(batch, pbatch, &pc);
    torch::Tensor loss = a_out.v_pub.pow(2).mean() +
                         a_out.cand_logits.pow(2).mean() +
                         0.5f * c_out.v_priv.pow(2).mean() +
                         0.5f * c_out.q_priv.pow(2).mean();
    const double loss_val = loss.item<double>();
    FTT_CHECK(std::isfinite(loss_val));
    if (step == 0) first_loss = loss_val;
    last_loss = loss_val;
    loss.backward();
    opt.ClipGradNorm(1.0);
    opt.Step();
  }
  FTT_CHECK_MSG(last_loss < first_loss,
                "first_loss=" + std::to_string(first_loss) +
                    " last_loss=" + std::to_string(last_loss));

  // Part D: Optimizer Save/Load round-trip.
  const std::string opt_path = "/tmp/dune_ftt_opt_test.pt";
  std::filesystem::remove(opt_path);
  opt.SetLrScale(0.37);
  opt.Save(opt_path);
  FTT_CHECK(std::filesystem::exists(opt_path));

  auto actor2 = std::make_shared<DuneFttActorImpl>(cfg);
  auto critic2 = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
  actor2->to(torch::kCPU);
  critic2->to(torch::kCPU);
  {
    torch::NoGradGuard no_grad;
    actor2->CopyParametersFrom(*actor);
    auto src_p = critic->named_parameters(true);
    for (auto& item : critic2->named_parameters(true)) {
      const auto* sp = src_p.find(item.key());
      FTT_CHECK(sp != nullptr);
      item.value().copy_(*sp);
    }
  }
  DuneMuonAdamW opt2(actor2, critic2, opt_cfg);
  opt2.Load(opt_path);
  FTT_CHECK(std::abs(opt2.LrScale() - opt.LrScale()) < 1e-12);
  FTT_CHECK(opt2.StepCount() == opt.StepCount());

  // Advance both optimizers identically for one step and compare parameters.
  actor->train();
  critic->train();
  actor2->train();
  critic2->train();

  auto run_one_step = [&](const std::shared_ptr<DuneFttActorImpl>& a,
                          const std::shared_ptr<DuneFttPrivilegedCriticImpl>& c,
                          DuneMuonAdamW& o) {
    o.ZeroGrad(true);
    const FttActorSequenceOutput ao = a->ForwardSequence(2, 2, batch, pc, ep_ids);
    const FttCriticOutput co = c->Forward(batch, pbatch, &pc);
    torch::Tensor l = ao.v_pub.pow(2).mean() + ao.cand_logits.pow(2).mean() +
                      0.5f * co.v_priv.pow(2).mean() +
                      0.5f * co.q_priv.pow(2).mean();
    l.backward();
    o.ClipGradNorm(1.0);
    o.Step();
  };

  run_one_step(actor, critic, opt);
  run_one_step(actor2, critic2, opt2);
  FTT_CHECK(opt2.StepCount() == opt.StepCount());

  {
    torch::NoGradGuard no_grad;
    auto p1 = actor->named_parameters(true);
    for (const auto& item : actor2->named_parameters(true)) {
      const auto* t1 = p1.find(item.key());
      FTT_CHECK(t1 != nullptr);
      const float diff = (*t1 - item.value()).abs().max().item<float>();
      FTT_CHECK_MSG(diff < 1e-6f, item.key() + " diff=" + std::to_string(diff));
    }
    auto cp1 = critic->named_parameters(true);
    for (const auto& item : critic2->named_parameters(true)) {
      const auto* t1 = cp1.find(item.key());
      FTT_CHECK(t1 != nullptr);
      const float diff = (*t1 - item.value()).abs().max().item<float>();
      FTT_CHECK_MSG(diff < 1e-6f, item.key() + " diff=" + std::to_string(diff));
    }
  }
  std::filesystem::remove(opt_path);
}

// ---------------------------------------------------------------------------
// 6. TestCenterAndCapVrpoGaeAndCheckpointRoundTrip
// ---------------------------------------------------------------------------
void TestCenterAndCapVrpoGaeAndCheckpointRoundTrip() {
  torch::manual_seed(6060);

  // Part A: CenterAndCapPackedLogits shift invariance, capping, and empty handling.
  {
    const torch::Tensor raw =
        torch::tensor({1.0f, 3.0f, 5.0f, -4.0f, 10.0f}, torch::kFloat32);
    const torch::Tensor shifted = torch::tensor(
        {1.0f + 17.25f, 3.0f + 17.25f, 5.0f + 17.25f, -4.0f - 9.5f, 10.0f - 9.5f},
        torch::kFloat32);
    const torch::Tensor row_idx = torch::tensor({0, 0, 0, 1, 1}, torch::kInt64);

    const float cap = 5.0f;
    const torch::Tensor out_raw = CenterAndCapPackedLogits(raw, row_idx, 2, cap);
    const torch::Tensor out_shifted =
        CenterAndCapPackedLogits(shifted, row_idx, 2, cap);
    FTT_CHECK((out_raw - out_shifted).abs().max().item<float>() < 1e-5f);
    FTT_CHECK((out_raw.abs() <= cap).all().item<bool>());
    FTT_CHECK(CenterAndCapPackedLogits(raw.to(torch::kBFloat16), row_idx, 2, cap)
                  .scalar_type() == torch::kFloat32);

    // Extreme spread still bounded within [-cap, +cap].
    const torch::Tensor extreme =
        torch::tensor({-1000.0f, 1000.0f}, torch::kFloat32);
    const torch::Tensor extreme_rows = torch::tensor({0, 0}, torch::kInt64);
    const torch::Tensor out_ext =
        CenterAndCapPackedLogits(extreme, extreme_rows, 1, 10.0f);
    FTT_CHECK((out_ext.abs() <= 10.0f).all().item<bool>());

    // Empty inputs.
    const torch::Tensor empty_l = torch::empty({0}, torch::kFloat32);
    const torch::Tensor empty_r = torch::empty({0}, torch::kInt64);
    FTT_CHECK(CenterAndCapPackedLogits(empty_l, empty_r, 0, 10.0f).numel() == 0);
    FTT_CHECK(CenterAndCapPackedLogits(empty_l, empty_r, 2, 10.0f).numel() == 0);
  }

  // Part B: ComputeVrpoExpectedSarsa on hand-calculated 2-step tensors.
  {
    const std::vector<int64_t> row_offsets = {0, 2, 5};
    const torch::Tensor row_idx = torch::tensor({0, 0, 1, 1, 1}, torch::kInt64);
    const torch::Tensor actor_logits = torch::tensor(
        {0.0f, std::log(3.0f), 0.0f, 0.0f, 0.0f}, torch::kFloat32);
    const torch::Tensor q_priv =
        torch::tensor({2.0f, 6.0f, 3.0f, 6.0f, 9.0f}, torch::kFloat32);
    const torch::Tensor chosen_offset = torch::tensor({1, 2}, torch::kInt64);
    const torch::Tensor rewards = torch::tensor({1.5f, 2.5f}, torch::kFloat32);
    const torch::Tensor dones = torch::tensor({0.0f, 1.0f}, torch::kFloat32);
    const float gamma = 0.9f;

    const VrpoExpectedSarsaResult res = ComputeVrpoExpectedSarsa(
        q_priv, actor_logits, row_idx, row_offsets, chosen_offset, rewards,
        dones, gamma);

    // Expected: V_exp = [0.25*2 + 0.75*6, (3+6+9)/3] = [5.0, 6.0]
    FTT_CHECK(std::abs(res.v_expected[0].item<float>() - 5.0f) < 1e-5f);
    FTT_CHECK(std::abs(res.v_expected[1].item<float>() - 6.0f) < 1e-5f);
    // Expected: adv_vrpo = [6.0 - 5.0, 3.0 - 6.0] = [1.0, -3.0]
    FTT_CHECK(std::abs(res.adv_vrpo[0].item<float>() - 1.0f) < 1e-5f);
    FTT_CHECK(std::abs(res.adv_vrpo[1].item<float>() - (-3.0f)) < 1e-5f);
    // Expected: q_targets = [1.5 + 0.9 * 6.0, 2.5] = [6.9, 2.5]
    FTT_CHECK(std::abs(res.q_targets[0].item<float>() - 6.9f) < 1e-5f);
    FTT_CHECK(std::abs(res.q_targets[1].item<float>() - 2.5f) < 1e-5f);

    // Check sum_a pi(a) * (q(a) - V_exp) == 0 for both rows.
    const torch::Tensor pi0 =
        torch::softmax(actor_logits.narrow(0, 0, 2), 0);
    const float sum0 =
        (pi0 * (q_priv.narrow(0, 0, 2) - res.v_expected[0])).sum().item<float>();
    const torch::Tensor pi1 =
        torch::softmax(actor_logits.narrow(0, 2, 3), 0);
    const float sum1 =
        (pi1 * (q_priv.narrow(0, 2, 3) - res.v_expected[1])).sum().item<float>();
    FTT_CHECK(std::abs(sum0) < 1e-5f);
    FTT_CHECK(std::abs(sum1) < 1e-5f);
  }

  // Part C: ComputeTrajectoryGae across all 4 flag combinations.
  {
    const std::vector<float> rewards = {0.0f, 1.0f, 2.0f};
    const std::vector<float> values = {0.5f, 1.0f, 1.5f};
    const std::vector<int> rounds = {1, 2, 2};
    const float gamma = 0.9f;
    const float gae_lambda = 0.5f;

    const FttAdvantageTargets tt_false_dec_false = ComputeTrajectoryGae(
        rewards, values, rounds, gamma, gae_lambda, false, false);
    const FttAdvantageTargets tt_false_dec_true = ComputeTrajectoryGae(
        rewards, values, rounds, gamma, gae_lambda, false, true);
    const FttAdvantageTargets tt_true_dec_false = ComputeTrajectoryGae(
        rewards, values, rounds, gamma, gae_lambda, true, false);
    const FttAdvantageTargets tt_true_dec_true = ComputeTrajectoryGae(
        rewards, values, rounds, gamma, gae_lambda, true, true);

    const float expected_mc[3] = {2.52f, 2.8f, 2.0f};
    const float expected_adv_std[3] = {1.10875f, 1.575f, 0.5f};
    const float expected_adv_tt[3] = {1.21f, 1.80f, 0.5f};

    for (int t = 0; t < 3; ++t) {
      FTT_CHECK(std::abs(tt_false_dec_false.mc_return[t] - expected_mc[t]) < 1e-5f);
      FTT_CHECK(std::abs(tt_true_dec_true.mc_return[t] - expected_mc[t]) < 1e-5f);

      FTT_CHECK(std::abs(tt_false_dec_false.adv_actor[t] - expected_adv_std[t]) < 1e-5f);
      FTT_CHECK(std::abs(tt_false_dec_true.adv_actor[t] - expected_adv_std[t]) < 1e-5f);
      FTT_CHECK(std::abs(tt_true_dec_false.adv_actor[t] - expected_adv_tt[t]) < 1e-5f);
      FTT_CHECK(std::abs(tt_true_dec_true.adv_actor[t] - expected_adv_tt[t]) < 1e-5f);

      FTT_CHECK(std::abs(tt_false_dec_false.ret_critic[t] -
                         (values[t] + expected_adv_std[t])) < 1e-5f);
      FTT_CHECK(std::abs(tt_true_dec_false.ret_critic[t] -
                         (values[t] + expected_adv_tt[t])) < 1e-5f);
      FTT_CHECK(std::abs(tt_false_dec_true.ret_critic[t] - expected_mc[t]) < 1e-5f);
      FTT_CHECK(std::abs(tt_true_dec_true.ret_critic[t] - expected_mc[t]) < 1e-5f);
    }
  }

  // Part D: SaveFttCheckpoint -> LoadFttCheckpoint round-trip.
  {
    const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    auto ema_actor = std::make_shared<DuneFttActorImpl>(cfg);
    auto critic = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
    actor->to(torch::kCPU);
    ema_actor->to(torch::kCPU);
    critic->to(torch::kCPU);
    // Keep ema_actor distinct from actor so round-trip proves both load independently.
    ema_actor->UpdateEmaFrom(*actor, 0.5);

    const std::string base = "/tmp/dune_ftt_test_ckpt";
    const std::string pt_file = base + ".pt";
    const std::string json_file = base + ".json";
    std::filesystem::remove(pt_file);
    std::filesystem::remove(json_file);

    SaveFttCheckpoint(base, actor, ema_actor, critic, cfg);
    FTT_CHECK(std::filesystem::exists(pt_file));
    FTT_CHECK(std::filesystem::exists(json_file));

    std::ifstream ifs(json_file);
    FTT_CHECK(static_cast<bool>(ifs));
    const std::string jstr((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    auto parsed = json::FromString(jstr);
    FTT_CHECK(parsed.has_value() && parsed->IsObject());
    const auto& obj = parsed->GetObject();
    FTT_CHECK(obj.count("model_sha256") == 1 && !obj.at("model_sha256").GetString().empty());
    FTT_CHECK(obj.count("model_file_size") == 1 && obj.at("model_file_size").GetInt() > 0);
    FTT_CHECK(obj.count("d_model") == 1 && obj.at("d_model").GetInt() == cfg.d_model);
    FTT_CHECK(obj.count("num_layers") == 1 &&
              obj.at("num_layers").GetInt() == cfg.num_layers);
    FTT_CHECK(obj.count("temporal_window") == 1 &&
              obj.at("temporal_window").GetInt() == cfg.temporal_window);

    std::shared_ptr<DuneFttActorImpl> loaded_actor;
    std::shared_ptr<DuneFttActorImpl> loaded_ema;
    std::shared_ptr<DuneFttPrivilegedCriticImpl> loaded_critic;
    FttConfig loaded_cfg;
    LoadFttCheckpoint(base, &loaded_actor, &loaded_ema, &loaded_critic,
                      &loaded_cfg, torch::kCPU);
    FTT_CHECK(loaded_actor != nullptr);
    FTT_CHECK(loaded_ema != nullptr);
    FTT_CHECK(loaded_critic != nullptr);
    FTT_CHECK(loaded_cfg.d_model == cfg.d_model);
    FTT_CHECK(loaded_cfg.num_layers == cfg.num_layers);
    FTT_CHECK(loaded_cfg.temporal_window == cfg.temporal_window);

    std::shared_ptr<const Game> game = LoadGame("dune_imperium");
    std::vector<CollectedStepSample> samples =
        CollectRandomDecisionSamples(*game, 4, 6262);
    std::vector<const FttStepInput*> step_ptrs;
    std::vector<const FttPrivilegedOverlay*> priv_ptrs;
    std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
    std::vector<std::vector<int64_t>> fidx_rows;
    for (const auto& s : samples) {
      step_ptrs.push_back(&s.step);
      priv_ptrs.push_back(&s.priv);
      cand_ptrs.push_back(&s.cands);
      fidx_rows.push_back(s.field_indices);
    }
    const FttStepBatch batch = PackFttStepBatch(step_ptrs);
    const FttPrivilegedBatch pbatch = PackFttPrivilegedBatch(priv_ptrs);
    const FttPackedCandidates pc = PackFttCandidates(cand_ptrs, fidx_rows);
    const torch::Tensor ep_ids = torch::ones({2, 2}, torch::kInt64);

    torch::NoGradGuard no_grad;
    actor->eval();
    ema_actor->eval();
    critic->eval();
    loaded_actor->eval();
    loaded_ema->eval();
    loaded_critic->eval();

    const FttActorSequenceOutput a_orig =
        actor->ForwardSequence(2, 2, batch, pc, ep_ids);
    const FttActorSequenceOutput a_load =
        loaded_actor->ForwardSequence(2, 2, batch, pc, ep_ids);
    FTT_CHECK((a_orig.v_pub - a_load.v_pub).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((a_orig.cand_logits - a_load.cand_logits).abs().max().item<float>() < 1e-6f);

    const FttActorSequenceOutput e_orig =
        ema_actor->ForwardSequence(2, 2, batch, pc, ep_ids);
    const FttActorSequenceOutput e_load =
        loaded_ema->ForwardSequence(2, 2, batch, pc, ep_ids);
    FTT_CHECK((e_orig.v_pub - e_load.v_pub).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((e_orig.cand_logits - e_load.cand_logits).abs().max().item<float>() < 1e-6f);

    const FttCriticOutput c_orig = critic->Forward(batch, pbatch, &pc);
    const FttCriticOutput c_load = loaded_critic->Forward(batch, pbatch, &pc);
    FTT_CHECK((c_orig.v_priv - c_load.v_priv).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((c_orig.q_priv - c_load.q_priv).abs().max().item<float>() < 1e-6f);

    std::filesystem::remove(pt_file);
    std::filesystem::remove(json_file);
  }
}

void VerifyFusedTrainingKernelsParity(const torch::Device& cuda_dev) {
  torch::AutoGradMode grad_guard(true);
  for (torch::ScalarType dtype : {torch::kFloat32, torch::kBFloat16}) {
    const double tol = (dtype == torch::kFloat32) ? 1e-5 : 6.5e-2;
    const double mean_tol = (dtype == torch::kFloat32) ? 1e-6 : 5e-3;
    const auto opts = torch::TensorOptions().device(cuda_dev).dtype(dtype);
    const char* tag = (dtype == torch::kFloat32) ? "FP32" : "BF16";

    auto check_parity = [&](const torch::Tensor& actual,
                            const torch::Tensor& expected,
                            const char* label) {
      const torch::Tensor abs_err =
          (actual.detach().to(torch::kFloat32) -
           expected.detach().to(torch::kFloat32))
              .abs();
      const double max_diff = abs_err.max().item<double>();
      const double mean_diff = abs_err.mean().item<double>();
      FTT_CHECK_MSG(max_diff < tol,
                    std::string(tag) + " " + label +
                        " max_diff=" + std::to_string(max_diff));
      FTT_CHECK_MSG(mean_diff < mean_tol,
                    std::string(tag) + " " + label +
                        " mean_diff=" + std::to_string(mean_diff));
    };

    // 1. Fused SwiGLU forward + backward parity (including non-contiguous grad_out).
    {
      torch::Tensor gu_base = torch::randn({3, 7, 64}, opts);
      torch::Tensor gu_ref = gu_base.detach().clone().set_requires_grad(true);
      torch::Tensor gu_fused = gu_base.detach().clone().set_requires_grad(true);

      auto chunks = gu_ref.chunk(2, /*dim=*/-1);
      torch::Tensor out_ref = torch::silu(chunks[0]) * chunks[1];
      torch::Tensor out_fused = FttFusedSwiGluFn::apply(gu_fused);

      check_parity(out_fused, out_ref, "SwiGLU fwd");

      torch::Tensor dy_nc = torch::randn({7, 3, 32}, opts).transpose(0, 1);
      FTT_CHECK(!dy_nc.is_contiguous());
      torch::autograd::backward({out_ref}, {dy_nc});
      torch::autograd::backward({out_fused}, {dy_nc});

      check_parity(gu_fused.grad(), gu_ref.grad(), "SwiGLU bwd");

      // No-grad and 0-row safety.
      torch::Tensor gu_nograd = torch::randn({2, 64}, opts);
      torch::Tensor out_nograd = FttFusedSwiGluFn::apply(gu_nograd);
      FTT_CHECK(out_nograd.sizes() == (std::vector<int64_t>{2, 32}));
      torch::Tensor gu_empty = torch::empty({0, 64}, opts);
      torch::Tensor out_empty = torch::empty({0, 32}, opts);
      LaunchFttSwiGluFwdKernel(gu_empty, out_empty);
      torch::Tensor dgu_empty = torch::empty({0, 64}, opts);
      LaunchFttSwiGluBwdKernel(out_empty, gu_empty, dgu_empty);
    }

    // 2. Fused TempQkvPermuteRope forward + backward parity (including non-contiguous dq/dk/dv).
    {
      constexpr int64_t B = 2;
      constexpr int64_t T = 5;
      constexpr int64_t F = 4;
      constexpr int64_t H = 3;
      constexpr int64_t head_dim = 64;

      RotaryEmbedding rope(head_dim, /*max_rope_len=*/32);
      rope->to(cuda_dev);
      torch::Tensor pos_bf = torch::randint(
          0, 16, {B * F, T},
          torch::TensorOptions().device(cuda_dev).dtype(torch::kInt64));
      torch::Tensor pos_flat = pos_bf.reshape({-1});
      torch::Tensor cos_bf = rope->cos_cached.index_select(0, pos_flat)
                                 .view({B * F, 1, T, head_dim})
                                 .to(dtype)
                                 .contiguous();
      torch::Tensor sin_bf = rope->sin_cached.index_select(0, pos_flat)
                                 .view({B * F, 1, T, head_dim})
                                 .to(dtype)
                                 .contiguous();

      torch::Tensor qkv_base = torch::randn({B, T, F, 3 * H * head_dim}, opts);
      torch::Tensor qkv_ref = qkv_base.detach().clone().set_requires_grad(true);
      torch::Tensor qkv_fused =
          qkv_base.detach().clone().set_requires_grad(true);

      torch::Tensor qkv_perm = qkv_ref.view({B, T, F, 3, H, head_dim})
                                   .permute({3, 0, 2, 4, 1, 5})
                                   .contiguous()
                                   .view({3, B * F, H, T, head_dim});
      torch::Tensor q_ref = rope->Apply(qkv_perm[0], pos_bf);
      torch::Tensor k_ref = rope->Apply(qkv_perm[1], pos_bf);
      torch::Tensor v_ref = qkv_perm[2];

      auto fused_outs = FttFusedTempQkvPermuteRopeFn::apply(
          qkv_fused, cos_bf, sin_bf, B, T, F, H, head_dim);
      FTT_CHECK(fused_outs.size() == 3);
      torch::Tensor q_fused = fused_outs[0];
      torch::Tensor k_fused = fused_outs[1];
      torch::Tensor v_fused = fused_outs[2];

      check_parity(q_fused, q_ref, "TempQkv q");
      check_parity(k_fused, k_ref, "TempQkv k");
      const double v_diff = (v_fused.detach().to(torch::kFloat32) -
                             v_ref.detach().to(torch::kFloat32))
                                .abs()
                                .max()
                                .item<double>();
      FTT_CHECK_MSG(v_diff < 1e-6,
                    std::string(tag) + " TempQkv v_diff=" +
                        std::to_string(v_diff));

      torch::Tensor dq_nc =
          torch::randn({B * F, T, H, head_dim}, opts).transpose(1, 2);
      torch::Tensor dk_nc =
          torch::randn({B * F, T, H, head_dim}, opts).transpose(1, 2);
      torch::Tensor dv_nc =
          torch::randn({B * F, T, H, head_dim}, opts).transpose(1, 2);
      FTT_CHECK(!dq_nc.is_contiguous() && !dk_nc.is_contiguous() &&
                !dv_nc.is_contiguous());

      torch::autograd::backward({q_ref, k_ref, v_ref}, {dq_nc, dk_nc, dv_nc});
      torch::autograd::backward({q_fused, k_fused, v_fused},
                                {dq_nc, dk_nc, dv_nc});

      check_parity(qkv_fused.grad(), qkv_ref.grad(), "TempQkv bwd");

      // Partial undefined grad_outputs (only q receives gradient).
      qkv_ref.grad().zero_();
      qkv_fused.grad().zero_();
      torch::Tensor q_ref2 = rope->Apply(
          qkv_ref.view({B, T, F, 3, H, head_dim})
              .permute({3, 0, 2, 4, 1, 5})
              .contiguous()
              .view({3, B * F, H, T, head_dim})[0],
          pos_bf);
      auto fused_outs2 = FttFusedTempQkvPermuteRopeFn::apply(
          qkv_fused, cos_bf, sin_bf, B, T, F, H, head_dim);
      torch::autograd::backward({q_ref2}, {dq_nc});
      torch::autograd::backward({fused_outs2[0]}, {dq_nc});
      check_parity(qkv_fused.grad(), qkv_ref.grad(), "TempQkv partial_bwd");
    }
  }
}

// ---------------------------------------------------------------------------
// 7. TestRowMajorPackingAndCudaKernelParity
// ---------------------------------------------------------------------------
void TestRowMajorPackingAndCudaKernelParity() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  // 1. CPU test (always runs): row-major packing & view building across all 29 fields.
  {
    std::vector<CollectedStepSample> samples =
        CollectRandomDecisionSamples(*game, 5, 7070);
    FTT_CHECK(samples.size() == 5);
    std::vector<const FttStepInput*> step_ptrs;
    step_ptrs.reserve(samples.size());
    for (const auto& s : samples) {
      step_ptrs.push_back(&s.step);
    }

    const FttStepBatch ref = PackFttStepBatch(step_ptrs);
    torch::Tensor f_cpu = torch::empty(
        {5, kFttPackedStepFloatStride},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    torch::Tensor i_cpu = torch::empty(
        {5, kFttPackedStepIntStride},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    PackFttStepBatchRowMajorCpu(
        step_ptrs, f_cpu.data_ptr<float>(), i_cpu.data_ptr<int64_t>());
    const FttStepBatch views = BuildStepBatchViewsFromRowMajor(f_cpu, i_cpu);

    auto check_eq = [](const torch::Tensor& a, const torch::Tensor& b,
                       const char* name) {
      FTT_CHECK_MSG(a.defined() && b.defined(), name);
      FTT_CHECK_MSG(a.sizes() == b.sizes(), name);
      FTT_CHECK_MSG(a.scalar_type() == b.scalar_type(), name);
      FTT_CHECK_MSG(torch::equal(a, b), name);
    };

    check_eq(views.player_leader_ids, ref.player_leader_ids, "player_leader_ids");
    check_eq(views.player_helena_reserve_ids, ref.player_helena_reserve_ids,
             "player_helena_reserve_ids");
    check_eq(views.player_known_topdeck_ids, ref.player_known_topdeck_ids,
             "player_known_topdeck_ids");
    check_eq(views.player_scalars, ref.player_scalars, "player_scalars");
    check_eq(views.player_self_card_bags, ref.player_self_card_bags,
             "player_self_card_bags");
    check_eq(views.player_opp_card_bags, ref.player_opp_card_bags,
             "player_opp_card_bags");
    check_eq(views.opp_known_hand_bags, ref.opp_known_hand_bags,
             "opp_known_hand_bags");
    check_eq(views.opp_ilesa_candidates, ref.opp_ilesa_candidates,
             "opp_ilesa_candidates");
    check_eq(views.player_tech_owned, ref.player_tech_owned, "player_tech_owned");
    check_eq(views.player_tech_flipped, ref.player_tech_flipped,
             "player_tech_flipped");
    check_eq(views.self_intrigue_bag, ref.self_intrigue_bag, "self_intrigue_bag");
    check_eq(views.space_scalars, ref.space_scalars, "space_scalars");
    check_eq(views.market_card_ids, ref.market_card_ids, "market_card_ids");
    check_eq(views.market_scalars, ref.market_scalars, "market_scalars");
    check_eq(views.reserve_scalars, ref.reserve_scalars, "reserve_scalars");
    check_eq(views.tleilaxu_imp_card_ids, ref.tleilaxu_imp_card_ids,
             "tleilaxu_imp_card_ids");
    check_eq(views.tleilaxu_scalars, ref.tleilaxu_scalars, "tleilaxu_scalars");
    check_eq(views.tech_ids, ref.tech_ids, "tech_ids");
    check_eq(views.tech_scalars, ref.tech_scalars, "tech_scalars");
    check_eq(views.faction_scalars, ref.faction_scalars, "faction_scalars");
    check_eq(views.active_conflict_id, ref.active_conflict_id,
             "active_conflict_id");
    check_eq(views.conflict_scalars, ref.conflict_scalars, "conflict_scalars");
    check_eq(views.hand_slot_card_ids, ref.hand_slot_card_ids,
             "hand_slot_card_ids");
    check_eq(views.hand_slot_scalars, ref.hand_slot_scalars, "hand_slot_scalars");
    check_eq(views.intrigue_slot_ids, ref.intrigue_slot_ids, "intrigue_slot_ids");
    check_eq(views.intrigue_slot_scalars, ref.intrigue_slot_scalars,
             "intrigue_slot_scalars");
    check_eq(views.global_pending_card_id, ref.global_pending_card_id,
             "global_pending_card_id");
    check_eq(views.global_pending_intrigue_ids, ref.global_pending_intrigue_ids,
             "global_pending_intrigue_ids");
    check_eq(views.global_scalars, ref.global_scalars, "global_scalars");

    // Empty B == 0 verification.
    const torch::Tensor empty_f = torch::empty(
        {0, kFttPackedStepFloatStride},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    const torch::Tensor empty_i = torch::empty(
        {0, kFttPackedStepIntStride},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    const FttStepBatch empty_views =
        BuildStepBatchViewsFromRowMajor(empty_f, empty_i);
    FTT_CHECK(empty_views.player_leader_ids.sizes() ==
              (std::vector<int64_t>{0, 4}));
    FTT_CHECK(empty_views.active_conflict_id.sizes() ==
              (std::vector<int64_t>{0}));
    FTT_CHECK(empty_views.global_scalars.sizes() ==
              (std::vector<int64_t>{0, kFttGlobalScalarDim}));
  }

  // 2. CUDA test (runs when CUDA + custom FTT kernels are available).
  if (!(torch::cuda::is_available() && FttCudaKernelsAvailable())) {
    return;
  }

  torch::manual_seed(7171);
  const torch::Device cuda_dev(torch::kCUDA, 0);

  FttConfig cfg;
  cfg.d_model = 256;
  cfg.num_layers = 2;
  cfg.num_heads = 4;  // head_dim = 64
  cfg.ffn_mult = 2;
  cfg.entity_embed_dim = 32;
  cfg.temporal_window = 4;
  cfg.max_rope_len = 64;
  cfg.use_privileged_critic = true;
  cfg.enable_q_head = true;

  auto actor_fp32 = std::make_shared<DuneFttActorImpl>(cfg);
  actor_fp32->to(cuda_dev);
  actor_fp32->eval();
  actor_fp32->PrepareInferenceCache(torch::kFloat32);

  auto actor_bf16 = std::make_shared<DuneFttActorImpl>(cfg);
  actor_bf16->CopyParametersFrom(*actor_fp32);
  actor_bf16->to(cuda_dev);
  actor_bf16->eval();
  actor_bf16->ConvertWeightsForInference(torch::kBFloat16);

  torch::NoGradGuard no_grad;

  constexpr int64_t B = 2;
  constexpr int64_t T = 6;
  std::vector<CollectedStepSample> seq_samples =
      CollectRandomDecisionSamples(*game, static_cast<int>(B * T), 7272);
  FTT_CHECK(static_cast<int64_t>(seq_samples.size()) == B * T);

  const int64_t ep_table[B][T] = {
      {1, 1, 1, 2, 2, 2},        // boundary reset at t=3
      {10, 10, 10, 10, 10, 10},  // continuous across W=4 eviction
  };

  std::vector<const FttStepInput*> seq_steps;
  std::vector<const dune_semantic::CandidateActionData*> seq_cands;
  std::vector<std::vector<int64_t>> seq_fidx;
  std::vector<int64_t> ep_flat;
  seq_steps.reserve(B * T);
  seq_cands.reserve(B * T);
  seq_fidx.reserve(B * T);
  ep_flat.reserve(B * T);
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = 0; t < T; ++t) {
      const auto& s = seq_samples[b * T + t];
      seq_steps.push_back(&s.step);
      seq_cands.push_back(&s.cands);
      seq_fidx.push_back(s.field_indices);
      ep_flat.push_back(ep_table[b][t]);
    }
  }

  const FttStepBatch seq_batch_f32 =
      PackFttStepBatchToDevice(seq_steps, cuda_dev, torch::kFloat32);
  const FttPackedCandidates seq_cands_f32 =
      PackFttCandidatesToDevice(seq_cands, seq_fidx, cuda_dev, torch::kFloat32);
  const torch::Tensor ep_ids_dev =
      torch::tensor(ep_flat, torch::kInt64).view({B, T}).to(cuda_dev);

  const FttActorSequenceOutput seq_out = actor_fp32->ForwardSequence(
      B, T, seq_batch_f32, seq_cands_f32, ep_ids_dev);
  const torch::Tensor seq_v_cpu = seq_out.v_pub.to(torch::kCPU, torch::kFloat32);
  const torch::Tensor seq_logits_cpu =
      seq_out.cand_logits.to(torch::kCPU, torch::kFloat32);

  auto verify_step_parity = [&](const std::shared_ptr<DuneFttActorImpl>& actor_mod,
                                torch::ScalarType dtype,
                                double tol,
                                const char* tag) {
    FttKvCache cache;
    cache.Allocate(4, cfg, cuda_dev, dtype);
    const torch::Tensor slots_dev =
        torch::tensor({0, 1, -1},
                      torch::TensorOptions().dtype(torch::kInt64))
            .to(cuda_dev);

    double max_v_diff = 0.0;
    double max_l_diff = 0.0;
    for (int64_t t = 0; t < T; ++t) {
      std::vector<int64_t> reset_slots;
      for (int64_t b = 0; b < B; ++b) {
        if (t == 0 || ep_table[b][t] != ep_table[b][t - 1]) {
          reset_slots.push_back(b);
        }
      }
      if (!reset_slots.empty()) {
        cache.ResetSlots(reset_slots);
      }

      // Include a slot=-1 padded row at index 2 for ForwardStepTrunk.
      std::vector<const FttStepInput*> step_ptrs = {
          &seq_samples[0 * T + t].step,
          &seq_samples[1 * T + t].step,
          &seq_samples[0].step,
      };
      std::vector<const dune_semantic::CandidateActionData*> cand_ptrs = {
          &seq_samples[0 * T + t].cands,
          &seq_samples[1 * T + t].cands,
      };
      std::vector<std::vector<int64_t>> fidx_rows = {
          seq_samples[0 * T + t].field_indices,
          seq_samples[1 * T + t].field_indices,
      };

      const FttStepBatch step_batch =
          PackFttStepBatchToDevice(step_ptrs, cuda_dev, dtype);
      const FttPackedCandidates step_cands =
          PackFttCandidatesToDevice(cand_ptrs, fidx_rows, cuda_dev, dtype);

      const FttTrunkStepOutput trunk = actor_mod->ForwardStepTrunk(
          step_batch, cache, slots_dev, /*advance_pos=*/true);
      const torch::Tensor step_logits = actor_mod->ForwardActionHeadStep(
          trunk.hidden_h.narrow(0, 0, B), step_cands);

      const torch::Tensor step_v_cpu =
          trunk.v_pub.narrow(0, 0, B).to(torch::kCPU, torch::kFloat32);
      const torch::Tensor step_l_cpu =
          step_logits.to(torch::kCPU, torch::kFloat32);

      max_v_diff = std::max(
          max_v_diff,
          (step_v_cpu - seq_v_cpu.select(1, t)).abs().max().item<double>());

      for (int64_t b = 0; b < B; ++b) {
        const int64_t seq_row = b * T + t;
        const int64_t seq_beg = seq_cands_f32.row_offsets[seq_row];
        const int64_t seq_end = seq_cands_f32.row_offsets[seq_row + 1];
        const int64_t st_beg = step_cands.row_offsets[b];
        const int64_t st_end = step_cands.row_offsets[b + 1];
        FTT_CHECK(seq_end - seq_beg == st_end - st_beg);
        if (st_end > st_beg) {
          const torch::Tensor sl_seq =
              seq_logits_cpu.narrow(0, seq_beg, seq_end - seq_beg);
          const torch::Tensor sl_step =
              step_l_cpu.narrow(0, st_beg, st_end - st_beg);
          max_l_diff = std::max(
              max_l_diff, (sl_seq - sl_step).abs().max().item<double>());
        }
      }
    }

    FTT_CHECK_MSG(max_v_diff < tol,
                  std::string(tag) + " max_v_diff=" + std::to_string(max_v_diff));
    FTT_CHECK_MSG(max_l_diff < tol,
                  std::string(tag) + " max_l_diff=" + std::to_string(max_l_diff));

    // Verify unused KV cache slots 2 and 3 stayed untouched (all zero).
    FTT_CHECK(cache.step_pos.narrow(0, 2, 2).abs().max().item<int64_t>() == 0);
    FTT_CHECK(cache.valid_len.narrow(0, 2, 2).abs().max().item<int64_t>() == 0);
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      FTT_CHECK(
          cache.k_cache[l].narrow(0, 2, 2).abs().max().item<float>() == 0.0f);
      FTT_CHECK(
          cache.v_cache[l].narrow(0, 2, 2).abs().max().item<float>() == 0.0f);
    }
  };

  verify_step_parity(actor_fp32, torch::kFloat32, 1e-4, "FP32");
  verify_step_parity(actor_bf16, torch::kBFloat16, 3e-2, "BF16");

  // 2b. INT8 KV-cache sequential parity & CUDA CopySlots parity.
  {
    FttConfig int8_cfg;
    int8_cfg.d_model = 128;
    int8_cfg.num_layers = 2;
    int8_cfg.num_heads = 2;  // head_dim = 64
    int8_cfg.ffn_mult = 2;
    int8_cfg.entity_embed_dim = 32;
    int8_cfg.temporal_window = 8;
    int8_cfg.max_rope_len = 64;
    int8_cfg.use_privileged_critic = true;
    int8_cfg.enable_q_head = true;

    auto actor_i8 = std::make_shared<DuneFttActorImpl>(int8_cfg);
    actor_i8->to(cuda_dev);
    actor_i8->eval();
    actor_i8->ConvertWeightsForInference(torch::kBFloat16);

    constexpr int64_t kInt8Steps = 16;
    std::vector<CollectedStepSample> i8_samples =
        CollectRandomDecisionSamples(*game, static_cast<int>(kInt8Steps), 7474);
    FTT_CHECK(static_cast<int64_t>(i8_samples.size()) == kInt8Steps);

    FttKvCache cache_bf16;
    cache_bf16.Allocate(4, int8_cfg, cuda_dev, torch::kBFloat16,
                        /*use_int8_kv=*/false);
    FttKvCache cache_int8;
    cache_int8.Allocate(4, int8_cfg, cuda_dev, torch::kBFloat16,
                        /*use_int8_kv=*/true);
    FTT_CHECK(!cache_bf16.is_int8_kv_);
    FTT_CHECK(cache_int8.is_int8_kv_);
    FTT_CHECK(cache_int8.k_cache[0].scalar_type() == torch::kInt8);
    FTT_CHECK(cache_int8.k_scale[0].scalar_type() == torch::kBFloat16);

    const torch::Tensor slot0_dev =
        torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt64))
            .to(cuda_dev);

    double max_abs_logit_diff = 0.0;
    double max_abs_prob_diff = 0.0;
    double max_abs_val_diff = 0.0;
    for (int64_t t = 0; t < kInt8Steps; ++t) {
      std::vector<const FttStepInput*> step_ptrs = {&i8_samples[t].step};
      std::vector<const dune_semantic::CandidateActionData*> cand_ptrs = {
          &i8_samples[t].cands};
      std::vector<std::vector<int64_t>> fidx_rows = {
          i8_samples[t].field_indices};

      const FttStepBatch step_batch =
          PackFttStepBatchToDevice(step_ptrs, cuda_dev, torch::kBFloat16);
      const FttPackedCandidates step_cands = PackFttCandidatesToDevice(
          cand_ptrs, fidx_rows, cuda_dev, torch::kBFloat16);

      const FttTrunkStepOutput tr_bf16 = actor_i8->ForwardStepTrunk(
          step_batch, cache_bf16, slot0_dev, /*advance_pos=*/true);
      const FttTrunkStepOutput tr_int8 = actor_i8->ForwardStepTrunk(
          step_batch, cache_int8, slot0_dev, /*advance_pos=*/true);

      const torch::Tensor lg_bf16 =
          actor_i8->ForwardActionHeadStep(tr_bf16.hidden_h, step_cands)
              .to(torch::kCPU, torch::kFloat32);
      const torch::Tensor lg_int8 =
          actor_i8->ForwardActionHeadStep(tr_int8.hidden_h, step_cands)
              .to(torch::kCPU, torch::kFloat32);

      const torch::Tensor v_bf16 = tr_bf16.v_pub.to(torch::kCPU, torch::kFloat32);
      const torch::Tensor v_int8 = tr_int8.v_pub.to(torch::kCPU, torch::kFloat32);
      max_abs_val_diff = std::max(
          max_abs_val_diff, (v_bf16 - v_int8).abs().max().item<double>());

      if (lg_bf16.numel() > 0) {
        max_abs_logit_diff = std::max(
            max_abs_logit_diff, (lg_bf16 - lg_int8).abs().max().item<double>());
        const torch::Tensor p_bf16 = torch::softmax(lg_bf16, 0);
        const torch::Tensor p_int8 = torch::softmax(lg_int8, 0);
        max_abs_prob_diff = std::max(
            max_abs_prob_diff, (p_bf16 - p_int8).abs().max().item<double>());
      }
    }
    FTT_CHECK_MSG(max_abs_logit_diff < 0.08,
                  "INT8-KV max_abs_logit_diff=" +
                      std::to_string(max_abs_logit_diff));
    FTT_CHECK_MSG(max_abs_prob_diff < 0.02,
                  "INT8-KV max_abs_prob_diff=" +
                      std::to_string(max_abs_prob_diff));
    FTT_CHECK_MSG(max_abs_val_diff < 0.02,
                  "INT8-KV max_abs_val_diff=" +
                      std::to_string(max_abs_val_diff));

    for (bool use_int8_kv : {false, true}) {
      FttKvCache copy_cache;
      copy_cache.Allocate(4, int8_cfg, cuda_dev, torch::kBFloat16, use_int8_kv);
      for (int64_t t = 0; t < 5; ++t) {
        std::vector<const FttStepInput*> step_ptrs = {&i8_samples[t].step};
        const FttStepBatch step_batch =
            PackFttStepBatchToDevice(step_ptrs, cuda_dev, torch::kBFloat16);
        actor_i8->ForwardStepTrunk(step_batch, copy_cache, slot0_dev,
                                   /*advance_pos=*/true);
      }

      copy_cache.CopySlots({0}, {3});

      const torch::Tensor slot3_dev =
          torch::tensor({3}, torch::TensorOptions().dtype(torch::kInt64))
              .to(cuda_dev);
      for (int64_t t = 5; t < 9; ++t) {
        std::vector<const FttStepInput*> step_ptrs = {&i8_samples[t].step};
        std::vector<const dune_semantic::CandidateActionData*> cand_ptrs = {
            &i8_samples[t].cands};
        std::vector<std::vector<int64_t>> fidx_rows = {
            i8_samples[t].field_indices};
        const FttStepBatch step_batch =
            PackFttStepBatchToDevice(step_ptrs, cuda_dev, torch::kBFloat16);
        const FttPackedCandidates step_cands = PackFttCandidatesToDevice(
            cand_ptrs, fidx_rows, cuda_dev, torch::kBFloat16);

        const FttTrunkStepOutput tr0 = actor_i8->ForwardStepTrunk(
            step_batch, copy_cache, slot0_dev, /*advance_pos=*/true);
        const FttTrunkStepOutput tr3 = actor_i8->ForwardStepTrunk(
            step_batch, copy_cache, slot3_dev, /*advance_pos=*/true);

        const torch::Tensor lg0 =
            actor_i8->ForwardActionHeadStep(tr0.hidden_h, step_cands)
                .to(torch::kCPU, torch::kFloat32);
        const torch::Tensor lg3 =
            actor_i8->ForwardActionHeadStep(tr3.hidden_h, step_cands)
                .to(torch::kCPU, torch::kFloat32);
        const torch::Tensor v0 = tr0.v_pub.to(torch::kCPU, torch::kFloat32);
        const torch::Tensor v3 = tr3.v_pub.to(torch::kCPU, torch::kFloat32);

        const double v_diff = (v0 - v3).abs().max().item<double>();
        FTT_CHECK_MSG(v_diff < 1e-6,
                      std::string(use_int8_kv ? "INT8" : "BF16") +
                          " CopySlots v_diff=" + std::to_string(v_diff));
        if (lg0.numel() > 0) {
          const double l_diff = (lg0 - lg3).abs().max().item<double>();
          FTT_CHECK_MSG(l_diff < 1e-6,
                        std::string(use_int8_kv ? "INT8" : "BF16") +
                            " CopySlots l_diff=" + std::to_string(l_diff));
        }
      }
    }
  }

  // 3. CUDA Graph replay via DuneFttBatchedEvaluator (B=4 then B=10 -> bucket 16).
  {
    std::vector<CollectedStepSample> eval_samples =
        CollectRandomDecisionSamples(*game, 14, 7373);
    FTT_CHECK(eval_samples.size() == 14);

    auto actor_eval = std::make_shared<DuneFttActorImpl>(cfg);
    actor_eval->CopyParametersFrom(*actor_fp32);

    auto actor_eager = std::make_shared<DuneFttActorImpl>(cfg);
    actor_eager->CopyParametersFrom(*actor_fp32);
    actor_eager->to(cuda_dev);
    actor_eager->eval();
    actor_eager->ConvertWeightsForInference(torch::kBFloat16);

    FttKvCache eager_cache;
    eager_cache.Allocate(16, cfg, cuda_dev, torch::kBFloat16);

    DuneFttBatchedEvaluator evaluator(
        actor_eval, cfg, cuda_dev, /*max_slots=*/16, /*max_batch_size=*/32,
        /*timeout_ms=*/50, /*rollout_amp=*/true, /*allow_tf32=*/true,
        /*enable_cuda_graphs=*/true);

    auto run_eval_wave = [&](int batch_n, int sample_offset,
                             bool reset_all_slots) {
      std::vector<FttEvalResult> results(batch_n);
      std::vector<std::thread> threads;
      threads.reserve(batch_n);
      std::mutex start_mu;
      std::condition_variable start_cv;
      int ready_count = 0;
      bool go = false;

      for (int i = 0; i < batch_n; ++i) {
        const auto& s = eval_samples[sample_offset + i];
        const bool reset_slot = reset_all_slots || (i >= 4);
        threads.emplace_back([&, i, reset_slot]() {
          {
            std::unique_lock<std::mutex> lk(start_mu);
            ++ready_count;
            start_cv.notify_all();
            start_cv.wait(lk, [&]() { return go; });
          }
          results[i] = evaluator.EvaluateStep(
              /*slot_id=*/i, s.step, s.cands, s.field_indices,
              /*reset_slot_before_step=*/reset_slot, /*advance_pos=*/true);
        });
      }
      {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&]() { return ready_count == batch_n; });
        go = true;
      }
      start_cv.notify_all();
      for (auto& th : threads) {
        th.join();
      }

      // Matching eager ForwardStep on CUDA BF16.
      std::vector<int64_t> eager_resets;
      std::vector<const FttStepInput*> step_ptrs;
      std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
      std::vector<std::vector<int64_t>> fidx_rows;
      std::vector<int64_t> slot_ids;
      for (int i = 0; i < batch_n; ++i) {
        if (reset_all_slots || (i >= 4)) {
          eager_resets.push_back(i);
        }
        const auto& s = eval_samples[sample_offset + i];
        step_ptrs.push_back(&s.step);
        cand_ptrs.push_back(&s.cands);
        fidx_rows.push_back(s.field_indices);
        slot_ids.push_back(i);
      }
      if (!eager_resets.empty()) {
        eager_cache.ResetSlots(eager_resets);
      }
      const FttStepBatch sb =
          PackFttStepBatchToDevice(step_ptrs, cuda_dev, torch::kBFloat16);
      const FttPackedCandidates pc =
          PackFttCandidatesToDevice(cand_ptrs, fidx_rows, cuda_dev,
                                    torch::kBFloat16);
      const torch::Tensor slots_dev =
          torch::tensor(slot_ids, torch::kInt64).to(cuda_dev);
      const FttActorStepOutput eager_out = actor_eager->ForwardStep(
          sb, pc, eager_cache, slots_dev, /*advance_pos=*/true);
      const torch::Tensor eager_v =
          eager_out.v_pub.to(torch::kCPU, torch::kFloat32);
      const torch::Tensor eager_l =
          eager_out.cand_logits.to(torch::kCPU, torch::kFloat32);
      const float* eager_l_ptr =
          eager_l.numel() > 0 ? eager_l.data_ptr<float>() : nullptr;

      for (int i = 0; i < batch_n; ++i) {
        FTT_CHECK(results[i].ok);
        FTT_CHECK(std::isfinite(results[i].value));
        const float v_diff =
            std::abs(results[i].value - eager_v[i].item<float>());
        FTT_CHECK_MSG(v_diff < 3e-2f,
                      "eval v_diff=" + std::to_string(v_diff));
        const int64_t beg = pc.row_offsets[i];
        const int64_t end = pc.row_offsets[i + 1];
        FTT_CHECK(static_cast<int64_t>(results[i].logits.size()) == end - beg);
        for (int64_t k = 0; k < end - beg; ++k) {
          FTT_CHECK(std::isfinite(results[i].logits[k]));
          const float l_diff =
              std::abs(results[i].logits[k] - eager_l_ptr[beg + k]);
          FTT_CHECK_MSG(l_diff < 3e-2f,
                        "eval l_diff=" + std::to_string(l_diff));
        }
      }
    };

    run_eval_wave(/*batch_n=*/4, /*sample_offset=*/0, /*reset_all_slots=*/true);
    run_eval_wave(/*batch_n=*/10, /*sample_offset=*/4, /*reset_all_slots=*/false);
    FTT_CHECK(evaluator.GetStats().requests == 14);
    evaluator.Shutdown();
  }

  // 4. CUDA fused QKV/SwiGLU training-mode vs cached eval-mode parity + backward grads.
  {
    torch::AutoGradMode grad_guard(true);
    auto actor_train = std::make_shared<DuneFttActorImpl>(cfg);
    actor_train->CopyParametersFrom(*actor_fp32);
    actor_train->to(cuda_dev);
    actor_train->train();

    const FttActorSequenceOutput train_out = actor_train->ForwardSequence(
        B, T, seq_batch_f32, seq_cands_f32, ep_ids_dev);
    const double train_v_diff =
        (train_out.v_pub.detach().to(torch::kCPU, torch::kFloat32) - seq_v_cpu)
            .abs()
            .max()
            .item<double>();
    const double train_l_diff =
        (train_out.cand_logits.detach().to(torch::kCPU, torch::kFloat32) -
         seq_logits_cpu)
            .abs()
            .max()
            .item<double>();
    FTT_CHECK_MSG(train_v_diff < 1e-5,
                  "CUDA train vs cached eval v_pub diff=" +
                      std::to_string(train_v_diff));
    FTT_CHECK_MSG(train_l_diff < 1e-5,
                  "CUDA train vs cached eval cand_logits diff=" +
                      std::to_string(train_l_diff));

    torch::Tensor loss =
        train_out.cand_logits.pow(2).mean() + train_out.v_pub.pow(2).mean();
    loss.backward();

    auto check_grad_finite = [](const torch::Tensor& p, const char* name) {
      FTT_CHECK_MSG(p.grad().defined(), std::string(name) + " grad undefined");
      FTT_CHECK_MSG(torch::isfinite(p.grad()).all().item<bool>(),
                    std::string(name) + " grad non-finite");
    };
    for (size_t l = 0; l < actor_train->blocks->size(); ++l) {
      auto blk = actor_train->blocks->ptr<FttBlockImpl>(l);
      if (blk->has_temporal_ && blk->temporal_attn) {
        check_grad_finite(blk->temporal_attn->q_proj->weight,
                          "temporal.q_proj");
        check_grad_finite(blk->temporal_attn->k_proj->weight,
                          "temporal.k_proj");
        check_grad_finite(blk->temporal_attn->v_proj->weight,
                          "temporal.v_proj");
      }
      check_grad_finite(blk->field_attn->q_proj->weight, "field.q_proj");
      check_grad_finite(blk->field_attn->k_proj->weight, "field.k_proj");
      check_grad_finite(blk->field_attn->v_proj->weight, "field.v_proj");
      check_grad_finite(blk->ffn->w_gate->weight, "ffn.w_gate");
      check_grad_finite(blk->ffn->w_up->weight, "ffn.w_up");
    }
  }

  // 5. Direct FP32 + BF16 forward/backward parity for fused SwiGLU & TempQkvPermuteRope.
  VerifyFusedTrainingKernelsParity(cuda_dev);
}

// ---------------------------------------------------------------------------
// 8. TestTrainingBugFixesAndOptimizations
// ---------------------------------------------------------------------------
void TestTrainingBugFixesAndOptimizations() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  // 1. PackFttPrivilegedBatchToDevice vs PackFttPrivilegedBatch exact equality
  // on CPU (and CUDA if available) with FttStagingBuffers{pinned=true} and N=0.
  {
    std::vector<CollectedStepSample> samples =
        CollectRandomDecisionSamples(*game, 5, 8080);
    FTT_CHECK(samples.size() == 5);
    std::vector<const FttPrivilegedOverlay*> priv_ptrs;
    priv_ptrs.reserve(samples.size());
    for (const auto& s : samples) {
      priv_ptrs.push_back(&s.priv);
    }
    const FttPrivilegedBatch ref = PackFttPrivilegedBatch(priv_ptrs);

    auto check_priv_batch = [&](const FttPrivilegedBatch& got,
                                torch::Device expected_dev) {
      auto check_field = [&](const torch::Tensor& g, const torch::Tensor& r,
                             const char* name) {
        FTT_CHECK_MSG(g.defined() && r.defined(), name);
        FTT_CHECK_MSG(g.device() == expected_dev, name);
        FTT_CHECK_MSG(g.sizes() == r.sizes(), name);
        FTT_CHECK_MSG(g.scalar_type() == r.scalar_type(), name);
        FTT_CHECK_MSG(torch::equal(g.to(torch::kCPU), r), name);
      };
      check_field(got.opp_private_card_bags, ref.opp_private_card_bags,
                  "opp_private_card_bags");
      check_field(got.opp_intrigue_bags, ref.opp_intrigue_bags,
                  "opp_intrigue_bags");
      check_field(got.opp_ilesa_set_aside_ids, ref.opp_ilesa_set_aside_ids,
                  "opp_ilesa_set_aside_ids");
      check_field(got.opp_vladimir_secrets, ref.opp_vladimir_secrets,
                  "opp_vladimir_secrets");
    };

    auto check_empty_priv = [&](const FttPrivilegedBatch& empty_b,
                                torch::Device expected_dev) {
      FTT_CHECK(empty_b.opp_private_card_bags.device() == expected_dev);
      FTT_CHECK(empty_b.opp_private_card_bags.sizes() ==
                (std::vector<int64_t>{0, 3, 2, kFttNumCardIds}));
      FTT_CHECK(empty_b.opp_intrigue_bags.sizes() ==
                (std::vector<int64_t>{0, 3, kFttNumIntrigueIds}));
      FTT_CHECK(empty_b.opp_ilesa_set_aside_ids.sizes() ==
                (std::vector<int64_t>{0, 3}));
      FTT_CHECK(empty_b.opp_vladimir_secrets.sizes() ==
                (std::vector<int64_t>{0, 3, dune_imperium::kNumFactions}));
    };

    FttStagingBuffers cpu_staging;
    cpu_staging.pinned = true;
    const FttPrivilegedBatch cpu_got = PackFttPrivilegedBatchToDevice(
        priv_ptrs, torch::kCPU, torch::kFloat32, &cpu_staging);
    check_priv_batch(cpu_got, torch::kCPU);

    std::vector<const FttPrivilegedOverlay*> empty_privs;
    const FttPrivilegedBatch cpu_empty = PackFttPrivilegedBatchToDevice(
        empty_privs, torch::kCPU, torch::kFloat32, &cpu_staging);
    check_empty_priv(cpu_empty, torch::kCPU);

    if (torch::cuda::is_available()) {
      const torch::Device cuda_dev(torch::kCUDA, 0);
      FttStagingBuffers cuda_staging;
      cuda_staging.pinned = true;
      const FttPrivilegedBatch cuda_got = PackFttPrivilegedBatchToDevice(
          priv_ptrs, cuda_dev, torch::kFloat32, &cuda_staging);
      check_priv_batch(cuda_got, cuda_dev);

      const FttPrivilegedBatch cuda_empty = PackFttPrivilegedBatchToDevice(
          empty_privs, cuda_dev, torch::kFloat32, &cuda_staging);
      check_empty_priv(cuda_empty, cuda_dev);
    }
  }

  // 2. Overlapping chunk context + gradient accumulation on a 12-step trajectory (W=4).
  {
    std::vector<CollectedStepSample> samples =
        CollectRandomDecisionSamples(*game, 24, 8181);
    FTT_CHECK(samples.size() == 24);
    if (samples[4].cands.size() < 2) {
      for (size_t i = 12; i < samples.size(); ++i) {
        if (samples[i].cands.size() >= 2) {
          std::swap(samples[4], samples[i]);
          break;
        }
      }
    }
    FTT_CHECK(samples[4].cands.size() >= 2);
    samples.resize(12);

    const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    auto ema_actor = std::make_shared<DuneFttActorImpl>(cfg);
    auto critic = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
    actor->to(torch::kCPU);
    ema_actor->to(torch::kCPU);
    critic->to(torch::kCPU);

    // 2a. Clean vs perturbed step 2 (chunk 0 tail) and step 0 (outside W=4),
    // plus explicit overlapping chunk [1, 7, ...] (3 warm-up + 4 active steps),
    // using a 1-layer W=4 actor so multi-hop layer propagation doesn't reach t=0->4.
    {
      FttConfig seq_cfg = cfg;
      seq_cfg.num_layers = 1;
      auto actor_seq = std::make_shared<DuneFttActorImpl>(seq_cfg);
      actor_seq->to(torch::kCPU);
      torch::NoGradGuard no_grad;
      actor_seq->eval();

      auto perturb_step = [](FttStepInput* s) {
        for (int p = 0; p < 4; ++p) {
          for (int k = 0; k < kFttPlayerScalarDim; ++k) {
            s->player_scalars[p][k] += 5.0f;
          }
        }
        for (int k = 0; k < kFttGlobalScalarDim; ++k) {
          s->global_scalars[k] += 5.0f;
        }
      };

      std::vector<FttStepInput> steps_clean(12);
      std::vector<const dune_semantic::CandidateActionData*> cands_12(12);
      std::vector<std::vector<int64_t>> fidx_12(12);
      for (int i = 0; i < 12; ++i) {
        steps_clean[i] = samples[i].step;
        cands_12[i] = &samples[i].cands;
        fidx_12[i] = samples[i].field_indices;
      }
      std::vector<FttStepInput> steps_p0 = steps_clean;
      std::vector<FttStepInput> steps_p2 = steps_clean;
      perturb_step(&steps_p0[0]);
      perturb_step(&steps_p2[2]);

      auto run_seq = [&](std::vector<FttStepInput>& st_vec, int start_idx,
                         int len) {
        std::vector<const FttStepInput*> ptrs(len);
        std::vector<const dune_semantic::CandidateActionData*> c_ptrs(len);
        std::vector<std::vector<int64_t>> f_rows(len);
        for (int i = 0; i < len; ++i) {
          ptrs[i] = &st_vec[start_idx + i];
          c_ptrs[i] = cands_12[start_idx + i];
          f_rows[i] = fidx_12[start_idx + i];
        }
        const FttStepBatch sb = PackFttStepBatch(ptrs);
        const FttPackedCandidates pc = PackFttCandidates(c_ptrs, f_rows);
        const torch::Tensor ep = torch::ones({1, len}, torch::kInt64);
        return std::make_pair(actor_seq->ForwardSequence(1, len, sb, pc, ep), pc);
      };

      const auto [out12_clean, pc12] = run_seq(steps_clean, 0, 12);
      const auto [out12_p0, pc12_p0] = run_seq(steps_p0, 0, 12);
      const auto [out12_p2, pc12_p2] = run_seq(steps_p2, 0, 12);
      (void)pc12_p0;
      (void)pc12_p2;

      const int64_t beg4 = pc12.row_offsets[4];
      const int64_t end4 = pc12.row_offsets[5];
      FTT_CHECK(end4 - beg4 >= 2);
      const torch::Tensor l4_clean =
          out12_clean.cand_logits.narrow(0, beg4, end4 - beg4);
      const torch::Tensor l4_p0 =
          out12_p0.cand_logits.narrow(0, beg4, end4 - beg4);
      const torch::Tensor l4_p2 =
          out12_p2.cand_logits.narrow(0, beg4, end4 - beg4);

      const float diff_p0_12 = (l4_clean - l4_p0).abs().max().item<float>();
      const float diff_p2_12 = (l4_clean - l4_p2).abs().max().item<float>();
      FTT_CHECK_MSG(diff_p0_12 < 1e-6f,
                    "step 0 leaked into step 4: " + std::to_string(diff_p0_12));
      FTT_CHECK_MSG(diff_p2_12 > 1e-6f,
                    "step 2 did not affect step 4: " + std::to_string(diff_p2_12));

      // Overlapping chunk input [1, 7, ...]: 3 warm-up steps (1..3) + 4 active steps (4..7).
      const auto [out7_clean, pc7] = run_seq(steps_clean, 1, 7);
      const auto [out7_p0, pc7_p0] = run_seq(steps_p0, 1, 7);
      const auto [out7_p2, pc7_p2] = run_seq(steps_p2, 1, 7);
      (void)pc7_p0;
      (void)pc7_p2;

      const int64_t chunk_beg4 = pc7.row_offsets[3];
      const int64_t chunk_end4 = pc7.row_offsets[4];
      FTT_CHECK(chunk_end4 - chunk_beg4 == end4 - beg4);

      const torch::Tensor c4_clean =
          out7_clean.cand_logits.narrow(0, chunk_beg4, chunk_end4 - chunk_beg4);
      const torch::Tensor c4_p0 =
          out7_p0.cand_logits.narrow(0, chunk_beg4, chunk_end4 - chunk_beg4);
      const torch::Tensor c4_p2 =
          out7_p2.cand_logits.narrow(0, chunk_beg4, chunk_end4 - chunk_beg4);

      const float diff_p0_7 = (c4_clean - c4_p0).abs().max().item<float>();
      const float diff_p2_7 = (c4_clean - c4_p2).abs().max().item<float>();
      FTT_CHECK(diff_p0_7 < 1e-6f);
      FTT_CHECK_MSG(diff_p2_7 > 1e-6f,
                    "overlapping chunk step 2 did not affect step 4: " +
                        std::to_string(diff_p2_7));

      for (int s_idx = 4; s_idx < 8; ++s_idx) {
        const int64_t c_idx = s_idx - 1;
        const int64_t b12 = pc12.row_offsets[s_idx];
        const int64_t e12 = pc12.row_offsets[s_idx + 1];
        const int64_t b7 = pc7.row_offsets[c_idx];
        const int64_t e7 = pc7.row_offsets[c_idx + 1];
        FTT_CHECK(e12 - b12 == e7 - b7);
        if (e12 > b12) {
          const float overlap_diff =
              (out12_clean.cand_logits.narrow(0, b12, e12 - b12) -
               out7_clean.cand_logits.narrow(0, b7, e7 - b7))
                  .abs()
                  .max()
                  .item<float>();
          FTT_CHECK_MSG(overlap_diff < 1e-5f,
                        "overlap mismatch at step " + std::to_string(s_idx) +
                            ": " + std::to_string(overlap_diff));
        }
      }
    }

    // 2b. RunFttUpdate in both "vrpo" and "distill" with seq_chunk_len=4,
    // microbatch_seqs=2, grad_accum_steps=2.
    FttEpisodeSeatTrajectory traj;
    traj.episode_id = 42;
    traj.seat = 0;
    traj.terminal_return = 1.0f;
    traj.placement = 1;
    traj.ending_round = 3;
    traj.steps.resize(12);
    for (int i = 0; i < 12; ++i) {
      FttTransition& tr = traj.steps[i];
      tr.step = samples[i].step;
      tr.priv = samples[i].priv;
      tr.cands = samples[i].cands;
      tr.field_indices = samples[i].field_indices;
      tr.chosen_cand_idx = 0;
      tr.chosen_action =
          tr.cands.actions.empty() ? kInvalidAction : tr.cands.actions[0];
      tr.behavior_log_prob = -1.0f;
      tr.v_pub = 0.05f * static_cast<float>(i);
      tr.reward = (i == 11) ? 1.0f : 0.0f;
      tr.episode_id = 42;
      tr.round_number = 1 + (i / 4);
      tr.player = 0;
      tr.done = (i == 11);
      tr.is_learner = true;
      const size_t k_cnt = tr.cands.size();
      tr.teacher_probs.assign(
          k_cnt, k_cnt > 0 ? (1.0f / static_cast<float>(k_cnt)) : 0.0f);
      tr.teacher_value = 0.25f;
    }

    FttOptimConfig opt_cfg;
    opt_cfg.use_muon = true;
    opt_cfg.muon_lr = 1e-4;
    opt_cfg.adam_lr = 1e-4;
    DuneMuonAdamW opt(actor, critic, opt_cfg);

    for (const std::string& mode_name :
         std::vector<std::string>{"vrpo", "ppo", "distill"}) {
      FttUpdateConfig ucfg;
      ucfg.mode = mode_name;
      ucfg.use_privileged_critic = true;
      ucfg.seq_chunk_len = 4;
      ucfg.microbatch_seqs = 2;
      ucfg.grad_accum_steps = 2;
      ucfg.epochs = 1;
      ucfg.train_amp = false;
      ucfg.global_update =
          (mode_name == "vrpo") ? 1 : ((mode_name == "ppo") ? 2 : 3);

      torch::Tensor v_out_before;
      if (mode_name == "ppo") {
        v_out_before = critic->value_out->weight.detach().clone();
      }

      const FttUpdateStats st = RunFttUpdate(
          {traj}, ucfg, actor, ema_actor, critic, opt, torch::kCPU);
      FTT_CHECK(st.valid_steps == 12);
      FTT_CHECK(st.num_sequences == 3);
      FTT_CHECK(st.epochs_run == 1);
      FTT_CHECK(st.minibatches_run > 0);
      FTT_CHECK(std::isfinite(st.loss));
      FTT_CHECK(std::isfinite(st.policy_loss));
      FTT_CHECK(std::isfinite(st.value_loss));
      FTT_CHECK(std::isfinite(st.q_loss));
      FTT_CHECK(std::isfinite(st.entropy));
      FTT_CHECK(std::isfinite(st.grad_norm));
      if (mode_name == "ppo") {
        FTT_CHECK(st.q_loss == 0.0);
        FTT_CHECK(
            (critic->value_out->weight.detach() - v_out_before)
                .abs()
                .max()
                .item<float>() > 0.0f);
      }
    }
  }

  // 3. CUDA-only checks: batched DuneMuonAdamW & persistent CUDA Graph RefreshWeights.
  if (!torch::cuda::is_available()) {
    return;
  }

  const torch::Device cuda_dev(torch::kCUDA, 0);

  {
    std::vector<CollectedStepSample> opt_samples =
        CollectRandomDecisionSamples(*game, 4, 8282);
    std::vector<const FttStepInput*> step_ptrs;
    std::vector<const FttPrivilegedOverlay*> priv_ptrs;
    std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
    std::vector<std::vector<int64_t>> fidx_rows;
    for (const auto& s : opt_samples) {
      step_ptrs.push_back(&s.step);
      priv_ptrs.push_back(&s.priv);
      cand_ptrs.push_back(&s.cands);
      fidx_rows.push_back(s.field_indices);
    }

    auto test_cuda_optim_dtype = [&](bool use_amp, const char* tag) {
      torch::manual_seed(8383);
      if (use_amp) {
        at::autocast::set_autocast_dtype(at::kCUDA, at::ScalarType::BFloat16);
      }
      const FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
      auto actor = std::make_shared<DuneFttActorImpl>(cfg);
      auto critic = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
      actor->to(cuda_dev);
      critic->to(cuda_dev);

      const torch::ScalarType input_dtype =
          use_amp ? torch::kBFloat16 : torch::kFloat32;
      const FttStepBatch batch =
          PackFttStepBatchToDevice(step_ptrs, cuda_dev, input_dtype);
      const FttPrivilegedBatch pbatch =
          PackFttPrivilegedBatchToDevice(priv_ptrs, cuda_dev, input_dtype);
      const FttPackedCandidates pc =
          PackFttCandidatesToDevice(cand_ptrs, fidx_rows, cuda_dev, input_dtype);
      const torch::Tensor ep_ids =
          torch::ones({2, 2}, torch::kInt64).to(cuda_dev);

      FttOptimConfig opt_cfg;
      opt_cfg.use_muon = true;
      opt_cfg.muon_lr = 1e-3;
      opt_cfg.adam_lr = 1e-3;
      DuneMuonAdamW opt(actor, critic, opt_cfg);

      actor->train();
      critic->train();
      double first_loss = 0.0;
      double last_loss = 0.0;
      for (int step = 0; step < 5; ++step) {
        opt.ZeroGrad(true);
        FttActorSequenceOutput a_out;
        FttCriticOutput c_out;
        {
          open_spiel::AutocastGuard autocast_guard(
              cuda_dev.type(), use_amp, /*clear_cache_on_exit=*/false);
          a_out = actor->ForwardSequence(2, 2, batch, pc, ep_ids);
          c_out = critic->Forward(batch, pbatch, &pc);
        }
        torch::Tensor loss =
            (a_out.v_pub.to(torch::kFloat32) - 0.5f).pow(2).mean() +
            (a_out.cand_logits.to(torch::kFloat32) - 1.0f).pow(2).mean() +
            0.5f * (c_out.v_priv.to(torch::kFloat32) - 0.5f).pow(2).mean() +
            0.5f * (c_out.q_priv.to(torch::kFloat32) - 1.0f).pow(2).mean();
        const double l_val = loss.item<double>();
        FTT_CHECK_MSG(std::isfinite(l_val), tag);
        if (step == 0) first_loss = l_val;
        last_loss = l_val;
        loss.backward();
        opt.ClipGradNorm(1.0);
        opt.Step();
      }
      FTT_CHECK_MSG(last_loss < first_loss,
                    std::string(tag) + " first_loss=" +
                        std::to_string(first_loss) +
                        " last_loss=" + std::to_string(last_loss));

      const std::string opt_path = "/tmp/dune_ftt_cuda_opt_test.pt";
      std::filesystem::remove(opt_path);
      opt.SetLrScale(0.5);
      opt.Save(opt_path);
      FTT_CHECK(std::filesystem::exists(opt_path));

      auto actor2 = std::make_shared<DuneFttActorImpl>(cfg);
      auto critic2 = std::make_shared<DuneFttPrivilegedCriticImpl>(cfg);
      actor2->to(cuda_dev);
      critic2->to(cuda_dev);
      {
        torch::NoGradGuard no_grad;
        actor2->CopyParametersFrom(*actor);
        auto src_p = critic->named_parameters(true);
        for (auto& item : critic2->named_parameters(true)) {
          const auto* sp = src_p.find(item.key());
          FTT_CHECK(sp != nullptr);
          item.value().copy_(*sp);
        }
      }
      DuneMuonAdamW opt2(actor2, critic2, opt_cfg);
      opt2.Load(opt_path);
      FTT_CHECK(std::abs(opt2.LrScale() - opt.LrScale()) < 1e-12);
      FTT_CHECK(opt2.StepCount() == opt.StepCount());

      auto run_one = [&](const std::shared_ptr<DuneFttActorImpl>& a,
                         const std::shared_ptr<DuneFttPrivilegedCriticImpl>& c,
                         DuneMuonAdamW& o) {
        o.ZeroGrad(true);
        FttActorSequenceOutput ao;
        FttCriticOutput co;
        {
          open_spiel::AutocastGuard autocast_guard(
              cuda_dev.type(), use_amp, /*clear_cache_on_exit=*/false);
          ao = a->ForwardSequence(2, 2, batch, pc, ep_ids);
          co = c->Forward(batch, pbatch, &pc);
        }
        torch::Tensor l =
            (ao.v_pub.to(torch::kFloat32) - 0.5f).pow(2).mean() +
            (ao.cand_logits.to(torch::kFloat32) - 1.0f).pow(2).mean() +
            0.5f * (co.v_priv.to(torch::kFloat32) - 0.5f).pow(2).mean() +
            0.5f * (co.q_priv.to(torch::kFloat32) - 1.0f).pow(2).mean();
        l.backward();
        o.ClipGradNorm(1.0);
        o.Step();
      };
      actor2->train();
      critic2->train();
      run_one(actor, critic, opt);
      run_one(actor2, critic2, opt2);

      {
        torch::NoGradGuard no_grad;
        const float diff_tol = use_amp ? 5e-4f : 1e-4f;
        auto p1 = actor->named_parameters(true);
        for (const auto& item : actor2->named_parameters(true)) {
          const auto* t1 = p1.find(item.key());
          FTT_CHECK(t1 != nullptr);
          const float diff =
              (*t1 - item.value()).to(torch::kFloat32).abs().max().item<float>();
          FTT_CHECK_MSG(diff < diff_tol,
                        std::string(tag) + " " + item.key() +
                            " diff=" + std::to_string(diff));
        }
        auto cp1 = critic->named_parameters(true);
        for (const auto& item : critic2->named_parameters(true)) {
          const auto* t1 = cp1.find(item.key());
          FTT_CHECK(t1 != nullptr);
          const float diff =
              (*t1 - item.value()).to(torch::kFloat32).abs().max().item<float>();
          FTT_CHECK_MSG(diff < diff_tol,
                        std::string(tag) + " " + item.key() +
                            " diff=" + std::to_string(diff));
        }
      }
      if (use_amp) {
        at::autocast::clear_cache();
      }
      std::filesystem::remove(opt_path);
    };

    test_cuda_optim_dtype(true, "CUDA_AMP_BF16");
    test_cuda_optim_dtype(false, "CUDA_FP32");
  }

  {
    torch::manual_seed(8484);
    FttConfig cfg;
    cfg.d_model = 256;
    cfg.num_layers = 2;
    cfg.num_heads = 4;  // head_dim = 64
    cfg.ffn_mult = 2;
    cfg.entity_embed_dim = 32;
    cfg.temporal_window = 4;
    cfg.max_rope_len = 64;
    cfg.use_privileged_critic = true;
    cfg.enable_q_head = true;

    std::vector<CollectedStepSample> eval_samples =
        CollectRandomDecisionSamples(*game, 8, 8585);
    FTT_CHECK(eval_samples.size() == 8);

    auto actor_eval = std::make_shared<DuneFttActorImpl>(cfg);
    auto actor_eager = std::make_shared<DuneFttActorImpl>(cfg);
    actor_eager->CopyParametersFrom(*actor_eval);
    actor_eager->to(cuda_dev);
    actor_eager->eval();
    actor_eager->ConvertWeightsForInference(torch::kBFloat16);

    FttKvCache eager_cache;
    eager_cache.Allocate(8, cfg, cuda_dev, torch::kBFloat16);

    DuneFttBatchedEvaluator evaluator(
        actor_eval, cfg, cuda_dev, /*max_slots=*/8, /*max_batch_size=*/16,
        /*timeout_ms=*/50, /*rollout_amp=*/true, /*allow_tf32=*/true,
        /*enable_cuda_graphs=*/true);

    auto run_wave_and_check = [&](int batch_n, int sample_offset,
                                  bool reset_slots) {
      std::vector<FttEvalResult> results(batch_n);
      std::vector<std::thread> threads;
      threads.reserve(batch_n);
      std::mutex start_mu;
      std::condition_variable start_cv;
      int ready_count = 0;
      bool go = false;

      for (int i = 0; i < batch_n; ++i) {
        const auto& s = eval_samples[sample_offset + i];
        threads.emplace_back([&, i]() {
          {
            std::unique_lock<std::mutex> lk(start_mu);
            ++ready_count;
            start_cv.notify_all();
            start_cv.wait(lk, [&]() { return go; });
          }
          results[i] = evaluator.EvaluateStep(
              /*slot_id=*/i, s.step, s.cands, s.field_indices,
              /*reset_slot_before_step=*/reset_slots, /*advance_pos=*/true);
        });
      }
      {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&]() { return ready_count == batch_n; });
        go = true;
      }
      start_cv.notify_all();
      for (auto& th : threads) {
        th.join();
      }

      torch::NoGradGuard no_grad;
      if (reset_slots) {
        std::vector<int64_t> resets;
        for (int i = 0; i < batch_n; ++i) resets.push_back(i);
        eager_cache.ResetSlots(resets);
      }
      std::vector<const FttStepInput*> step_ptrs;
      std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
      std::vector<std::vector<int64_t>> fidx_rows;
      std::vector<int64_t> slot_ids;
      for (int i = 0; i < batch_n; ++i) {
        const auto& s = eval_samples[sample_offset + i];
        step_ptrs.push_back(&s.step);
        cand_ptrs.push_back(&s.cands);
        fidx_rows.push_back(s.field_indices);
        slot_ids.push_back(i);
      }
      const FttStepBatch sb =
          PackFttStepBatchToDevice(step_ptrs, cuda_dev, torch::kBFloat16);
      const FttPackedCandidates pc =
          PackFttCandidatesToDevice(cand_ptrs, fidx_rows, cuda_dev,
                                    torch::kBFloat16);
      const torch::Tensor slots_dev =
          torch::tensor(slot_ids, torch::kInt64).to(cuda_dev);
      const FttActorStepOutput eager_out = actor_eager->ForwardStep(
          sb, pc, eager_cache, slots_dev, /*advance_pos=*/true);
      const torch::Tensor eager_v =
          eager_out.v_pub.to(torch::kCPU, torch::kFloat32);
      const torch::Tensor eager_l =
          eager_out.cand_logits.to(torch::kCPU, torch::kFloat32);
      const float* eager_l_ptr =
          eager_l.numel() > 0 ? eager_l.data_ptr<float>() : nullptr;

      for (int i = 0; i < batch_n; ++i) {
        FTT_CHECK(results[i].ok);
        FTT_CHECK(std::isfinite(results[i].value));
        const float v_diff =
            std::abs(results[i].value - eager_v[i].item<float>());
        FTT_CHECK_MSG(v_diff < 3e-2f,
                      "refresh v_diff=" + std::to_string(v_diff));
        const int64_t beg = pc.row_offsets[i];
        const int64_t end = pc.row_offsets[i + 1];
        FTT_CHECK(static_cast<int64_t>(results[i].logits.size()) == end - beg);
        for (int64_t k = 0; k < end - beg; ++k) {
          FTT_CHECK(std::isfinite(results[i].logits[k]));
          const float l_diff =
              std::abs(results[i].logits[k] - eager_l_ptr[beg + k]);
          FTT_CHECK_MSG(l_diff < 3e-2f,
                        "refresh l_diff=" + std::to_string(l_diff));
        }
      }
    };

    run_wave_and_check(/*batch_n=*/4, /*sample_offset=*/0, /*reset_slots=*/true);

    {
      torch::NoGradGuard no_grad;
      actor_eval->value_out->weight.add_(0.05f);
      actor_eager->value_out->weight.add_(0.05f);
    }
    torch::cuda::synchronize();
    evaluator.RefreshWeights(*actor_eval);

    run_wave_and_check(/*batch_n=*/4, /*sample_offset=*/4, /*reset_slots=*/false);
    evaluator.Shutdown();
  }
}

// ---------------------------------------------------------------------------
// 9. TestPpoStabilizersAndNoPrivCritic
// ---------------------------------------------------------------------------
void TestPpoStabilizersAndNoPrivCritic() {
  namespace di = ::open_spiel::dune_imperium;

  // 1. BuildFttPurchaseExplorationCandidates parity checks.
  {
    const auto c1 = BuildFttPurchaseExplorationCandidates(
        {di::kActionBuyReserveArrakisLiaison, di::kActionEndTurn,
         di::kActionFamilyAtomics});
    FTT_CHECK(c1.size() == 2);
    FTT_CHECK(c1[0] == di::kActionBuyReserveArrakisLiaison);
    FTT_CHECK(c1[1] == di::kActionEndTurn);

    const auto c2 = BuildFttPurchaseExplorationCandidates(
        {di::kActionEndTurn, di::kActionFamilyAtomics});
    FTT_CHECK(c2.empty());

    const auto c3 = BuildFttPurchaseExplorationCandidates(
        {di::kActionTechAcquire0, di::kActionTechAcquireSkip});
    FTT_CHECK(c3.size() == 2);
    FTT_CHECK(c3[0] == di::kActionTechAcquire0);
    FTT_CHECK(c3[1] == di::kActionTechAcquireSkip);
  }

  // 2. ClassifyFttDecisionRole for roles 0..6.
  {
    FTT_CHECK(ClassifyFttDecisionRole({}) == 0);
    FTT_CHECK(ClassifyFttDecisionRole({di::kActionEndTurn}) == 0);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionLeaderPick0, di::kActionLeaderPick0 + 1}) == 1);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionSelectAgentCard0,
                   di::kActionSelectAgentCard0 + 1}) == 2);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionAgentSpaceConspire,
                   di::kActionAgentSpaceSietchTabr}) == 3);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionSelectAgentCard0,
                   di::kActionAgentSpaceConspire}) == 3);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionBuyImperiumRow0, di::kActionEndTurn}) == 4);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionTechAcquire0, di::kActionTechAcquireSkip}) == 4);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionCombatPass, di::kActionCombatCommit0}) == 5);
    FTT_CHECK(ClassifyFttDecisionRole(
                  {di::kActionFamilyAtomics, di::kActionEndTurn}) == 6);
  }

  // 3. RunFttUpdate in mode="ppo" with use_privileged_critic=false (critic=nullptr),
  // phase_stratified_advantage_norm=true, acpo_surrogate_clip_neg=1.5,
  // acpo_surrogate_clip_pos=2.5, mixed trivial + nontrivial + off-policy steps.
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  std::vector<CollectedStepSample> raw_samples =
      CollectRandomDecisionSamples(*game, 24, 9191);
  std::vector<CollectedStepSample> multi_samples;
  for (auto& s : raw_samples) {
    if (s.cands.size() >= 2) {
      multi_samples.push_back(std::move(s));
    }
  }
  FTT_CHECK(multi_samples.size() >= 8);

  auto make_trivial_cand = [](FttTransition* tr) {
    if (tr->cands.size() <= 1) return;
    tr->cands.actions.resize(1);
    tr->cands.features.resize(dune_semantic::kSemanticFeatDim);
    tr->cands.card_ids.resize(1);
    tr->cands.space_ids.resize(1);
    tr->cands.supported.resize(1);
    tr->cands.roles.resize(1);
    tr->cands.v5_item_ids.resize(1);
    tr->cands.v5_families.resize(1);
    tr->cands.v5_ctx_features.resize(dune_semantic::kV5CtxDim);
    tr->field_indices.resize(1);
    tr->chosen_cand_idx = 0;
    tr->chosen_action = tr->cands.actions[0];
    tr->behavior_log_prob = 0.0f;
  };

  auto make_transition = [&](const CollectedStepSample& s, int64_t ep_id,
                             int round_num, float reward, bool done,
                             int role, bool is_off_policy,
                             float behavior_lp) {
    FttTransition tr;
    tr.step = s.step;
    tr.cands = s.cands;
    tr.field_indices = s.field_indices;
    tr.chosen_cand_idx = 0;
    tr.chosen_action = tr.cands.actions[0];
    tr.behavior_log_prob = behavior_lp;
    tr.v_pub = 0.0f;
    tr.reward = reward;
    tr.episode_id = ep_id;
    tr.round_number = round_num;
    tr.player = 0;
    tr.done = done;
    tr.is_learner = true;
    tr.decision_role = role;
    tr.is_off_policy = is_off_policy;
    return tr;
  };

  // 3a. Mixed trivial + nontrivial + off-policy + on-policy steps with no critic.
  {
    torch::manual_seed(9292);
    FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    cfg.use_privileged_critic = false;
    cfg.enable_q_head = false;
    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    auto ema_actor = std::make_shared<DuneFttActorImpl>(cfg);
    actor->to(torch::kCPU);
    ema_actor->to(torch::kCPU);
    ema_actor->CopyParametersFrom(*actor);

    FttOptimConfig opt_cfg;
    opt_cfg.use_muon = true;
    opt_cfg.muon_lr = 1e-3;
    opt_cfg.adam_lr = 1e-3;
    DuneMuonAdamW opt(actor, opt_cfg);

    FttEpisodeSeatTrajectory traj;
    traj.episode_id = 100;
    traj.seat = 0;
    for (int i = 0; i < 8; ++i) {
      const bool trivial = (i % 3 == 0);
      const bool off_pol = (i % 2 == 1);
      const int role = (i < 4) ? 2 : 4;
      FttTransition tr = make_transition(
          multi_samples[i], 100, 1 + (i / 2), (i == 7) ? 1.0f : -0.25f * i,
          i == 7, role, off_pol, -1.0f);
      if (trivial) {
        make_trivial_cand(&tr);
      }
      traj.steps.push_back(std::move(tr));
    }

    FttUpdateConfig ucfg;
    ucfg.mode = "ppo";
    ucfg.use_privileged_critic = false;
    ucfg.phase_stratified_advantage_norm = true;
    ucfg.acpo_surrogate_clip_neg = 1.5;
    ucfg.acpo_surrogate_clip_pos = 2.5;
    ucfg.seq_chunk_len = 8;
    ucfg.microbatch_seqs = 2;
    ucfg.grad_accum_steps = 1;
    ucfg.epochs = 1;
    ucfg.train_amp = false;
    ucfg.global_update = 1;

    const torch::Tensor actor_v_before =
        actor->value_out->weight.detach().clone();
    std::vector<torch::Tensor> action_before;
    for (const auto& p : actor->parameters()) {
      action_before.push_back(p.detach().clone());
    }

    const FttUpdateStats st = RunFttUpdate(
        {traj}, ucfg, actor, ema_actor, /*critic=*/nullptr, opt, torch::kCPU);
    FTT_CHECK(st.valid_steps == 8);
    FTT_CHECK(std::isfinite(st.loss));
    FTT_CHECK(std::isfinite(st.policy_loss));
    FTT_CHECK(std::isfinite(st.value_loss));
    FTT_CHECK(st.q_loss == 0.0);
    FTT_CHECK(std::isfinite(st.entropy));
    FTT_CHECK(std::isfinite(st.approx_kl));
    FTT_CHECK(std::isfinite(st.grad_norm));
    FTT_CHECK((actor->value_out->weight.detach() - actor_v_before)
                  .abs()
                  .max()
                  .item<float>() > 0.0f);
    double max_param_delta = 0.0;
    size_t pidx = 0;
    for (const auto& p : actor->parameters()) {
      const double d =
          (p.detach() - action_before[pidx++]).abs().max().item<double>();
      max_param_delta = std::max(max_param_delta, d);
    }
    FTT_CHECK(max_param_delta > 0.0);
  }

  // 3b. All nontrivial steps off-policy => approx_kl == 0.0, and extreme
  // negative advantage + large positive log_ratio respects 3.0 * 1.5 bound.
  {
    torch::manual_seed(9393);
    FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    cfg.use_privileged_critic = false;
    cfg.enable_q_head = false;
    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    actor->to(torch::kCPU);

    FttOptimConfig opt_cfg;
    opt_cfg.use_muon = true;
    opt_cfg.muon_lr = 1e-4;
    opt_cfg.adam_lr = 1e-4;
    DuneMuonAdamW opt(actor, opt_cfg);

    // 6 single-step trajectories in role 2: 1 extreme negative (-100.0) and
    // 5 positive (+1.0), all nontrivial and all is_off_policy=true with
    // behavior_log_prob=-15.0 (so ratio >> 3.0).
    // With z_neg ~ -2.23 clamped to -1.5 and kMaxOffPolicyRatio = 3.0,
    // negative surrogate magnitude per row is <= 3.0 * 1.5 = 4.5.
    std::vector<FttEpisodeSeatTrajectory> trajs;
    for (int i = 0; i < 6; ++i) {
      FttEpisodeSeatTrajectory tr_ep;
      tr_ep.episode_id = 200 + i;
      tr_ep.seat = 0;
      const float rew = (i == 0) ? -100.0f : 1.0f;
      tr_ep.steps.push_back(make_transition(
          multi_samples[i], 200 + i, 1, rew, true, 2,
          /*is_off_policy=*/true, /*behavior_lp=*/-15.0f));
      trajs.push_back(std::move(tr_ep));
    }

    FttUpdateConfig ucfg;
    ucfg.mode = "ppo";
    ucfg.use_privileged_critic = false;
    ucfg.phase_stratified_advantage_norm = true;
    ucfg.acpo_surrogate_clip_neg = 1.5;
    ucfg.acpo_surrogate_clip_pos = 2.5;
    ucfg.ppo_clip_eps = 0.2;
    ucfg.seq_chunk_len = 4;
    ucfg.microbatch_seqs = 8;
    ucfg.grad_accum_steps = 1;
    ucfg.epochs = 1;
    ucfg.train_amp = false;
    ucfg.target_kl = 0.02;
    ucfg.global_update = 1;

    const FttUpdateStats st = RunFttUpdate(
        trajs, ucfg, actor, /*ema_actor=*/nullptr, /*critic=*/nullptr, opt,
        torch::kCPU);
    FTT_CHECK(std::isfinite(st.policy_loss));
    FTT_CHECK(st.q_loss == 0.0);
    FTT_CHECK(st.approx_kl == 0.0);
    FTT_CHECK(!st.early_stopped);
    FTT_CHECK_MSG(st.policy_loss <= 3.0 * 1.5 + 1e-4,
                  "policy_loss exceeded off-policy + DAZ-PPO bound: " +
                      std::to_string(st.policy_loss));
  }
}

// ---------------------------------------------------------------------------
// 10. TestHlGaussCategoricalValueHead
// ---------------------------------------------------------------------------
void TestHlGaussCategoricalValueHead() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  FTT_CHECK(game != nullptr);

  std::vector<CollectedStepSample> samples =
      CollectRandomDecisionSamples(*game, 16, 9401);
  std::vector<CollectedStepSample> multi_samples;
  for (auto& s : samples) {
    if (s.cands.size() >= 2) {
      multi_samples.push_back(std::move(s));
    }
  }
  FTT_CHECK(multi_samples.size() >= 8);

  std::vector<const FttStepInput*> step_ptrs;
  std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
  std::vector<std::vector<int64_t>> fidx_rows;
  for (int i = 0; i < 6; ++i) {
    step_ptrs.push_back(&multi_samples[i].step);
    cand_ptrs.push_back(&multi_samples[i].cands);
    fidx_rows.push_back(multi_samples[i].field_indices);
  }
  const FttStepBatch batch = PackFttStepBatch(step_ptrs);
  const FttPackedCandidates pc = PackFttCandidates(cand_ptrs, fidx_rows);
  const torch::Tensor ep_ids =
      torch::tensor({{1, 1, 1}, {2, 2, 2}}, torch::kInt64);

  // 1. 51-bin ForwardSequence vs ForwardStepTrunk parity on CPU.
  {
    torch::manual_seed(9402);
    FttConfig cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    cfg.use_privileged_critic = false;
    cfg.enable_q_head = false;
    cfg.categorical_value_bins = 51;
    cfg.categorical_value_min = -1.0f;
    cfg.categorical_value_max = 1.0f;

    auto actor = std::make_shared<DuneFttActorImpl>(cfg);
    actor->to(torch::kCPU);
    actor->eval();

    FTT_CHECK(actor->HasCategoricalValueHead());
    FTT_CHECK(!actor->value_out);
    FTT_CHECK(static_cast<bool>(actor->cat_value_out));
    FTT_CHECK(actor->cat_value_centers.defined());
    FTT_CHECK(actor->cat_value_centers.sizes() == std::vector<int64_t>{51});
    FTT_CHECK(actor->cat_value_centers.scalar_type() == torch::kFloat32);

    bool has_value_out_param = false;
    bool has_cat_value_out_weight = false;
    for (const auto& item : actor->named_parameters(/*recurse=*/true)) {
      if (item.key().rfind("value_out.", 0) == 0) {
        has_value_out_param = true;
      }
      if (item.key() == "cat_value_out.weight") {
        has_cat_value_out_weight = true;
      }
    }
    FTT_CHECK(!has_value_out_param);
    FTT_CHECK(has_cat_value_out_weight);

    torch::NoGradGuard no_grad;
    const FttActorSequenceOutput seq_out =
        actor->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    VerifyTensorShapeAndFinite(seq_out.v_pub, {2, 3}, torch::kFloat32);
    VerifyTensorShapeAndFinite(seq_out.v_pub_cat_logits, {2, 3, 51},
                               torch::kFloat32);

    FttKvCache cache;
    cache.Allocate(/*batch_slots=*/2, cfg, torch::kCPU, torch::kFloat32);
    const torch::Tensor slots = torch::tensor({0, 1}, torch::kInt64);
    double max_v_diff = 0.0;
    for (int64_t t = 0; t < 3; ++t) {
      std::vector<const FttStepInput*> step_t = {
          &multi_samples[t].step,
          &multi_samples[3 + t].step,
      };
      const FttStepBatch batch_t = PackFttStepBatch(step_t);
      const FttTrunkStepOutput trunk =
          actor->ForwardStepTrunk(batch_t, cache, slots, /*advance_pos=*/true);
      VerifyTensorShapeAndFinite(trunk.v_pub, {2}, torch::kFloat32);
      const double d =
          (trunk.v_pub - seq_out.v_pub.select(1, t)).abs().max().item<double>();
      max_v_diff = std::max(max_v_diff, d);
    }
    FTT_CHECK_MSG(max_v_diff < 1e-4,
                  "51-bin ForwardStepTrunk vs ForwardSequence v_pub diff=" +
                      std::to_string(max_v_diff));
  }

  // 2. Analytical warm-start ConvertFttActorToCategoricalValue parity +
  // 3. Checkpoint save/load round-trip (51-bin + EMA and 0-bin legacy).
  {
    torch::manual_seed(9403);
    FttConfig scalar_cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    scalar_cfg.use_privileged_critic = false;
    scalar_cfg.enable_q_head = false;
    scalar_cfg.categorical_value_bins = 0;

    auto scalar_actor = std::make_shared<DuneFttActorImpl>(scalar_cfg);
    scalar_actor->to(torch::kCPU);
    {
      torch::NoGradGuard no_grad;
      // Scale scalar head slightly so v_pub spans non-trivial game values in [-0.55, 0.55].
      scalar_actor->value_out->weight.normal_(0.0, 0.15);
      scalar_actor->value_out->bias.fill_(0.05);
    }
    scalar_actor->eval();

    auto cat_actor = ConvertFttActorToCategoricalValue(
        *scalar_actor, /*num_bins=*/51, /*vmin=*/-1.0f, /*vmax=*/1.0f,
        /*init_sigma=*/0.25, torch::kCPU);
    cat_actor->eval();

    torch::NoGradGuard no_grad;
    const FttActorSequenceOutput scalar_out =
        scalar_actor->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    const FttActorSequenceOutput cat_out =
        cat_actor->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);

    FTT_CHECK(!scalar_out.v_pub_cat_logits.defined());
    VerifyTensorShapeAndFinite(cat_out.v_pub_cat_logits, {2, 3, 51},
                               torch::kFloat32);

    const float max_logit_diff =
        (cat_out.cand_logits - scalar_out.cand_logits).abs().max().item<float>();
    FTT_CHECK_MSG(max_logit_diff < 1e-5f,
                  "Warm-start policy logit diff=" +
                      std::to_string(max_logit_diff));

    const float max_val_diff =
        (cat_out.v_pub - scalar_out.v_pub).abs().max().item<float>();
    FTT_CHECK_MSG(max_val_diff <= 0.025f,
                  "Warm-start expected value diff=" +
                      std::to_string(max_val_diff));

    // 3a. 51-bin actor + EMA checkpoint round-trip.
    FttConfig cat_cfg = cat_actor->cfg_;
    auto cat_ema = std::make_shared<DuneFttActorImpl>(cat_cfg);
    cat_ema->to(torch::kCPU);
    cat_ema->CopyParametersFrom(*cat_actor);
    {
      cat_ema->cat_value_out->weight.add_(0.02f);
    }
    cat_ema->eval();

    const std::string cat_base = "/tmp/dune_ftt_hl_gauss_ckpt";
    std::filesystem::remove(cat_base + ".pt");
    std::filesystem::remove(cat_base + ".json");
    SaveFttCheckpoint(cat_base, cat_actor, cat_ema, /*critic=*/nullptr, cat_cfg);

    {
      std::ifstream ifs(cat_base + ".json");
      FTT_CHECK(static_cast<bool>(ifs));
      const std::string jstr((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
      auto parsed = json::FromString(jstr);
      FTT_CHECK(parsed.has_value() && parsed->IsObject());
      const auto& obj = parsed->GetObject();
      FTT_CHECK(obj.count("categorical_value_bins") == 1 &&
                obj.at("categorical_value_bins").GetInt() == 51);
      FTT_CHECK(obj.count("categorical_value_min") == 1);
      FTT_CHECK(obj.count("categorical_value_max") == 1);
    }

    std::shared_ptr<DuneFttActorImpl> loaded_cat;
    std::shared_ptr<DuneFttActorImpl> loaded_cat_ema;
    FttConfig loaded_cat_cfg;
    LoadFttCheckpoint(cat_base, &loaded_cat, &loaded_cat_ema, nullptr,
                      &loaded_cat_cfg, torch::kCPU);
    FTT_CHECK(loaded_cat != nullptr);
    FTT_CHECK(loaded_cat_ema != nullptr);
    FTT_CHECK(loaded_cat_cfg.categorical_value_bins == 51);
    FTT_CHECK(std::abs(loaded_cat_cfg.categorical_value_min - (-1.0f)) < 1e-6f);
    FTT_CHECK(std::abs(loaded_cat_cfg.categorical_value_max - 1.0f) < 1e-6f);
    loaded_cat->eval();
    loaded_cat_ema->eval();

    const FttActorSequenceOutput cat_load_out =
        loaded_cat->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    const FttActorSequenceOutput ema_orig_out =
        cat_ema->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    const FttActorSequenceOutput ema_load_out =
        loaded_cat_ema->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);

    FTT_CHECK((cat_load_out.cand_logits - cat_out.cand_logits).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((cat_load_out.v_pub - cat_out.v_pub).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((cat_load_out.v_pub_cat_logits - cat_out.v_pub_cat_logits).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((ema_load_out.v_pub - ema_orig_out.v_pub).abs().max().item<float>() < 1e-6f);
    FTT_CHECK((ema_load_out.v_pub_cat_logits - ema_orig_out.v_pub_cat_logits).abs().max().item<float>() < 1e-6f);

    std::filesystem::remove(cat_base + ".pt");
    std::filesystem::remove(cat_base + ".json");

    // 3b. 0-bin legacy checkpoint round-trip check.
    const std::string leg_base = "/tmp/dune_ftt_legacy_hl_check_ckpt";
    std::filesystem::remove(leg_base + ".pt");
    std::filesystem::remove(leg_base + ".json");
    SaveFttCheckpoint(leg_base, scalar_actor, nullptr, nullptr, scalar_cfg);
    std::shared_ptr<DuneFttActorImpl> loaded_leg;
    FttConfig loaded_leg_cfg;
    LoadFttCheckpoint(leg_base, &loaded_leg, nullptr, nullptr, &loaded_leg_cfg,
                      torch::kCPU);
    FTT_CHECK(loaded_leg != nullptr);
    FTT_CHECK(loaded_leg_cfg.categorical_value_bins == 0);
    FTT_CHECK(!loaded_leg->HasCategoricalValueHead());
    loaded_leg->eval();
    const FttActorSequenceOutput leg_load_out =
        loaded_leg->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    FTT_CHECK(!leg_load_out.v_pub_cat_logits.defined());
    FTT_CHECK((leg_load_out.v_pub - scalar_out.v_pub).abs().max().item<float>() < 1e-6f);
    std::filesystem::remove(leg_base + ".pt");
    std::filesystem::remove(leg_base + ".json");
  }

  // 4. PPO RunFttUpdate + Partial AdamW migration (0-bin -> 51-bin).
  {
    torch::manual_seed(9404);
    FttConfig scalar_cfg = MakeTinyCpuConfig(/*temporal_window=*/4);
    scalar_cfg.use_privileged_critic = false;
    scalar_cfg.enable_q_head = false;
    scalar_cfg.categorical_value_bins = 0;

    auto actor_0 = std::make_shared<DuneFttActorImpl>(scalar_cfg);
    actor_0->to(torch::kCPU);

    FttOptimConfig opt_cfg;
    opt_cfg.use_muon = true;
    opt_cfg.muon_lr = 1e-3;
    opt_cfg.adam_lr = 1e-3;
    DuneMuonAdamW opt_0(actor_0, opt_cfg);

    FttEpisodeSeatTrajectory traj;
    traj.episode_id = 400;
    traj.seat = 0;
    for (int i = 0; i < 8; ++i) {
      FttTransition tr;
      tr.step = multi_samples[i].step;
      tr.cands = multi_samples[i].cands;
      tr.field_indices = multi_samples[i].field_indices;
      tr.chosen_cand_idx = 0;
      tr.chosen_action = tr.cands.actions[0];
      tr.behavior_log_prob = -1.0f;
      tr.v_pub = 0.0f;
      tr.reward = (i == 7) ? 0.75f : -0.1f;
      tr.episode_id = 400;
      tr.round_number = 1 + (i / 2);
      tr.player = 0;
      tr.done = (i == 7);
      tr.is_learner = true;
      tr.decision_role = (i < 4) ? 2 : 4;
      tr.is_off_policy = false;
      traj.steps.push_back(std::move(tr));
    }

    FttUpdateConfig ucfg_0;
    ucfg_0.mode = "ppo";
    ucfg_0.use_privileged_critic = false;
    ucfg_0.seq_chunk_len = 8;
    ucfg_0.microbatch_seqs = 2;
    ucfg_0.grad_accum_steps = 1;
    ucfg_0.epochs = 1;
    ucfg_0.train_amp = false;
    ucfg_0.global_update = 1;

    const FttUpdateStats st_0 = RunFttUpdate(
        {traj}, ucfg_0, actor_0, /*ema_actor=*/nullptr, /*critic=*/nullptr,
        opt_0, torch::kCPU);
    FTT_CHECK(std::isfinite(st_0.loss));
    FTT_CHECK(opt_0.StepCount() >= 1);
    FTT_CHECK(opt_0.AdamParamStateStep(actor_0->value_fc1->weight) >= 1);
    FTT_CHECK(opt_0.AdamParamStateStep(actor_0->action_head->out_proj->weight) >= 1);

    const std::string opt_path = "/tmp/dune_ftt_hl_gauss_opt.pt";
    std::filesystem::remove(opt_path);
    opt_0.Save(opt_path);

    auto actor_51 = ConvertFttActorToCategoricalValue(
        *actor_0, /*num_bins=*/51, /*vmin=*/-1.0f, /*vmax=*/1.0f,
        /*init_sigma=*/0.25, torch::kCPU);

    {
      DuneMuonAdamW opt_strict(actor_51, opt_cfg);
      bool threw = false;
      try {
        opt_strict.Load(opt_path, /*allow_partial_mismatch=*/false);
      } catch (const std::exception&) {
        threw = true;
      }
      FTT_CHECK_MSG(threw,
                    "Expected DuneMuonAdamW::Load(path, false) to throw on "
                    "value_out -> cat_value_out shape mismatch");
    }

    DuneMuonAdamW opt_51(actor_51, opt_cfg);
    opt_51.Load(opt_path, /*allow_partial_mismatch=*/true);
    std::filesystem::remove(opt_path);

    FTT_CHECK(opt_51.StepCount() == opt_0.StepCount());
    FTT_CHECK(opt_51.AdamParamStateStep(actor_51->value_fc1->weight) >= 1);
    FTT_CHECK(opt_51.AdamParamStateStep(actor_51->action_head->out_proj->weight) >= 1);
    FTT_CHECK(opt_51.AdamParamStateStep(actor_51->cat_value_out->weight) == -1);
    FTT_CHECK(opt_51.AdamParamStateStep(actor_51->cat_value_out->bias) == -1);

    double muon_mom_sum = 0.0;
    for (const auto& mb : opt_51.MuonMomentumBuffers()) {
      if (mb.defined()) {
        muon_mom_sum += mb.abs().sum().item<double>();
      }
    }
    FTT_CHECK(muon_mom_sum > 0.0);

    const torch::Tensor cat_w_before =
        actor_51->cat_value_out->weight.detach().clone();

    FttUpdateConfig ucfg_51 = ucfg_0;
    ucfg_51.categorical_value_bins = 51;
    ucfg_51.categorical_value_min = -1.0;
    ucfg_51.categorical_value_max = 1.0;
    ucfg_51.categorical_value_sigma_ratio = 0.75;
    ucfg_51.value_coef = 0.08;
    ucfg_51.global_update = 2;

    const FttUpdateStats st_51 = RunFttUpdate(
        {traj}, ucfg_51, actor_51, /*ema_actor=*/nullptr, /*critic=*/nullptr,
        opt_51, torch::kCPU);
    FTT_CHECK(std::isfinite(st_51.loss));
    FTT_CHECK(std::isfinite(st_51.value_loss));
    FTT_CHECK(std::isfinite(st_51.expl_var));
    FTT_CHECK(opt_51.AdamParamStateStep(actor_51->cat_value_out->weight) >= 1);

    const float cat_w_delta =
        (actor_51->cat_value_out->weight.detach() - cat_w_before)
            .abs()
            .max()
            .item<float>();
    FTT_CHECK_MSG(cat_w_delta > 0.0f,
                  "Expected non-zero cat_value_out->weight delta after PPO "
                  "RunFttUpdate");
  }

  // 5. Fused train-mode vs cached eval-mode parity + multi-chunk, multi-epoch
  // EMA magnet KL RunFttUpdate (51-bin PPO).
  {
    torch::manual_seed(9405);
    FttConfig cfg_51 = MakeTinyCpuConfig(/*temporal_window=*/4);
    cfg_51.use_privileged_critic = false;
    cfg_51.enable_q_head = false;
    cfg_51.categorical_value_bins = 51;
    cfg_51.categorical_value_min = -1.0f;
    cfg_51.categorical_value_max = 1.0f;

    auto actor_51 = std::make_shared<DuneFttActorImpl>(cfg_51);
    actor_51->to(torch::kCPU);
    actor_51->train();

    auto ema_51 = std::make_shared<DuneFttActorImpl>(cfg_51);
    ema_51->to(torch::kCPU);
    ema_51->CopyParametersFrom(*actor_51);
    ema_51->eval();
    ema_51->PrepareInferenceCache(torch::kFloat32);

    const FttActorSequenceOutput train_out =
        actor_51->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    FttActorSequenceOutput eval_out;
    {
      torch::NoGradGuard no_grad;
      eval_out = ema_51->ForwardSequence(/*B=*/2, /*T=*/3, batch, pc, ep_ids);
    }
    const double v_diff =
        (train_out.v_pub.detach() - eval_out.v_pub).abs().max().item<double>();
    const double l_diff =
        (train_out.cand_logits.detach() - eval_out.cand_logits)
            .abs()
            .max()
            .item<double>();
    FTT_CHECK_MSG(v_diff < 1e-5,
                  "CPU train vs cached eval v_pub diff=" +
                      std::to_string(v_diff));
    FTT_CHECK_MSG(l_diff < 1e-5,
                  "CPU train vs cached eval cand_logits diff=" +
                      std::to_string(l_diff));

    {
      torch::Tensor fwd_loss =
          train_out.cand_logits.pow(2).mean() + train_out.v_pub.pow(2).mean();
      fwd_loss.backward();
      for (size_t l = 0; l < actor_51->blocks->size(); ++l) {
        auto blk = actor_51->blocks->ptr<FttBlockImpl>(l);
        if (blk->has_temporal_ && blk->temporal_attn) {
          FTT_CHECK(blk->temporal_attn->q_proj->weight.grad().defined());
          FTT_CHECK(torch::isfinite(blk->temporal_attn->q_proj->weight.grad())
                        .all()
                        .item<bool>());
        }
        FTT_CHECK(blk->field_attn->q_proj->weight.grad().defined());
        FTT_CHECK(torch::isfinite(blk->field_attn->q_proj->weight.grad())
                      .all()
                      .item<bool>());
        FTT_CHECK(blk->ffn->w_gate->weight.grad().defined());
        FTT_CHECK(torch::isfinite(blk->ffn->w_gate->weight.grad())
                      .all()
                      .item<bool>());
      }
    }

    // Perturb ema_51 action head so magnet_kl > 0 from microbatch 0, and run
    // 18 chunks (> B_ema=16 and > 1 microbatch) across 2 shuffled epochs.
    {
      torch::NoGradGuard no_grad;
      ema_51->action_head->out_proj->weight.add_(0.05f);
      ema_51->InvalidateInferenceCache();
    }

    std::vector<FttEpisodeSeatTrajectory> trajs;
    trajs.reserve(18);
    for (int ti = 0; ti < 18; ++ti) {
      FttEpisodeSeatTrajectory traj;
      traj.episode_id = 500 + ti;
      traj.seat = ti % 4;
      for (int s = 0; s < 2; ++s) {
        const auto& src =
            multi_samples[(ti * 2 + s) % static_cast<int>(multi_samples.size())];
        FttTransition tr;
        tr.step = src.step;
        tr.cands = src.cands;
        tr.field_indices = src.field_indices;
        tr.chosen_cand_idx = 0;
        tr.chosen_action = tr.cands.actions[0];
        tr.behavior_log_prob = -1.0f;
        tr.v_pub = 0.0f;
        tr.reward = (s == 1) ? ((ti % 2 == 0) ? 0.8f : -0.4f) : -0.05f;
        tr.episode_id = traj.episode_id;
        tr.round_number = 1 + s;
        tr.player = traj.seat;
        tr.done = (s == 1);
        tr.is_learner = true;
        tr.decision_role = 2;
        tr.is_off_policy = false;
        traj.steps.push_back(std::move(tr));
      }
      trajs.push_back(std::move(traj));
    }

    FttOptimConfig opt_cfg;
    opt_cfg.use_muon = true;
    opt_cfg.muon_lr = 1e-3;
    opt_cfg.adam_lr = 1e-3;
    DuneMuonAdamW opt(actor_51, opt_cfg);

    const torch::Tensor cat_w_before =
        actor_51->cat_value_out->weight.detach().clone();
    const torch::Tensor out_w_before =
        actor_51->action_head->out_proj->weight.detach().clone();
    const torch::Tensor gate_w_before =
        actor_51->blocks->ptr<FttBlockImpl>(0)->ffn->w_gate->weight.detach().clone();

    FttUpdateConfig ucfg;
    ucfg.mode = "ppo";
    ucfg.use_privileged_critic = false;
    ucfg.seq_chunk_len = 2;
    ucfg.microbatch_seqs = 2;
    ucfg.grad_accum_steps = 1;
    ucfg.epochs = 2;
    ucfg.train_amp = false;
    ucfg.target_kl = 0.0;
    ucfg.ema_magnet_kl_coef = 0.02;
    ucfg.categorical_value_bins = 51;
    ucfg.categorical_value_min = -1.0;
    ucfg.categorical_value_max = 1.0;
    ucfg.categorical_value_sigma_ratio = 0.75;
    ucfg.value_coef = 0.08;
    ucfg.global_update = 3;

    const FttUpdateStats st =
        RunFttUpdate(trajs, ucfg, actor_51, ema_51, /*critic=*/nullptr, opt,
                     torch::kCPU);
    FTT_CHECK(st.epochs_run == 2);
    FTT_CHECK(st.minibatches_run == 18);
    FTT_CHECK(std::isfinite(st.loss));
    FTT_CHECK(std::isfinite(st.magnet_kl) && st.magnet_kl > 0.0);

    FTT_CHECK(
        (actor_51->cat_value_out->weight.detach() - cat_w_before)
            .abs()
            .max()
            .item<float>() > 0.0f);
    FTT_CHECK(
        (actor_51->action_head->out_proj->weight.detach() - out_w_before)
            .abs()
            .max()
            .item<float>() > 0.0f);
    FTT_CHECK(
        (actor_51->blocks->ptr<FttBlockImpl>(0)->ffn->w_gate->weight.detach() -
         gate_w_before)
            .abs()
            .max()
            .item<float>() > 0.0f);
  }
}

template <typename Fn>
bool RunTest(const char* name, Fn fn) {
  try {
    fn();
    std::cout << "[PASS] " << name << std::endl;
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << name << ": " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "[FAIL] " << name << ": unknown exception" << std::endl;
    return false;
  }
}

}  // namespace
}  // namespace dune_ftt
}  // namespace open_spiel

int main() {
  at::set_num_threads(2);
  at::set_num_interop_threads(1);

  int failures = 0;
  if (!open_spiel::dune_ftt::RunTest(
          "TestFieldCompletenessAndActionMapping",
          open_spiel::dune_ftt::TestFieldCompletenessAndActionMapping)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestStrictActorPrivacyAndPrivilegedCritic",
          open_spiel::dune_ftt::TestStrictActorPrivacyAndPrivilegedCritic)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestKvCacheParityAndWindowEviction",
          open_spiel::dune_ftt::TestKvCacheParityAndWindowEviction)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestEpisodeBoundaryIsolationAndSpatialMode",
          open_spiel::dune_ftt::TestEpisodeBoundaryIsolationAndSpatialMode)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestMuonAdamWOptimizer",
          open_spiel::dune_ftt::TestMuonAdamWOptimizer)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestCenterAndCapVrpoGaeAndCheckpointRoundTrip",
          open_spiel::dune_ftt::TestCenterAndCapVrpoGaeAndCheckpointRoundTrip)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestRowMajorPackingAndCudaKernelParity",
          open_spiel::dune_ftt::TestRowMajorPackingAndCudaKernelParity)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestTrainingBugFixesAndOptimizations",
          open_spiel::dune_ftt::TestTrainingBugFixesAndOptimizations)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestPpoStabilizersAndNoPrivCritic",
          open_spiel::dune_ftt::TestPpoStabilizersAndNoPrivCritic)) {
    ++failures;
  }
  if (!open_spiel::dune_ftt::RunTest(
          "TestHlGaussCategoricalValueHead",
          open_spiel::dune_ftt::TestHlGaussCategoricalValueHead)) {
    ++failures;
  }

  return failures == 0 ? 0 : 1;
}
