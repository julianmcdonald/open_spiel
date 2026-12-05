// Head-to-head evaluation binary for Round 8 DuneFTT vs MLP (and FTT vs FTT,
// MLP vs MLP) matchups.
//
// Supports all 4 matchup combinations (`ftt` vs `mlp`, `mlp` vs `ftt`,
// `ftt` vs `ftt`, `mlp` vs `mlp`) with deterministic per-episode seeding
// matching `dune_population_eval` so paired 1v3 / 3v1 banks align bit-for-bit
// on `candidate_seat` and `seed`.

#include <ATen/autocast_mode.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/flags/flag.h"
#include "open_spiel/abseil-cpp/absl/flags/parse.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/examples/dune_ftt_evaluator.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_network.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/examples/dune_semantic_action_descriptors.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/json.h"

// ---------------------------------------------------------------------------
// Flags (parity with scripts/train/run_ftt_pipeline.py::build_ftt_eval_cmd)
// ---------------------------------------------------------------------------
ABSL_FLAG(std::string, model_checkpoint, "",
          "Path to the candidate model checkpoint (.pt).");
ABSL_FLAG(std::string, model_type, "ftt",
          "Candidate model type: ftt | mlp.");
ABSL_FLAG(std::string, opponent_checkpoints, "",
          "Comma-separated list of 1 or 3 opponent checkpoint paths.");
ABSL_FLAG(std::string, opp_type, "mlp",
          "Opponent model type: ftt | mlp.");
ABSL_FLAG(int, num_games, 256,
          "Total number of evaluation games to play.");
ABSL_FLAG(int64_t, base_seed, 1,
          "Base seed for deterministic evaluation.");
ABSL_FLAG(bool, greedy, true,
          "If true, use argmax policy; if false, sample from softmax.");
ABSL_FLAG(bool, deterministic_eval, false,
          "If true, use batch-1 serialized inference.");
ABSL_FLAG(double, candidate_logit_cap, 10.0,
          "Tanh cap on legal-centered logits for the candidate model.");
ABSL_FLAG(double, opponent_logit_cap, 10.0,
          "Tanh cap on legal-centered logits for opponent models.");
ABSL_FLAG(bool, enable_semantic_scorer, true,
          "Enable semantic action descriptor scoring.");
ABSL_FLAG(bool, rollout_amp, true,
          "Use BF16 AMP autocast in CUDA evaluator forward passes.");
ABSL_FLAG(bool, allow_tf32, true,
          "Allow TF32 in CUDA matmuls/convolutions.");
ABSL_FLAG(int, threads, 0,
          "Number of game worker threads (<= 0 auto-sizes).");
ABSL_FLAG(std::string, domain, "EVAL_BASELINE",
          "Evaluation domain: EVAL_BASELINE, EVAL_DEV, or EVAL_FINAL.");
ABSL_FLAG(std::string, output_dir, "",
          "Output directory for games.jsonl, aggregate.json, and market_diagnostics.json.");

// Candidate FTT architecture hints (overridden by sidecar JSON via LoadFttCheckpoint).
ABSL_FLAG(int, d_model, 256, "Candidate FTT hidden width.");
ABSL_FLAG(int, num_layers, 6, "Candidate FTT block count.");
ABSL_FLAG(int, num_heads, 4, "Candidate FTT attention head count.");
ABSL_FLAG(int, ffn_mult, 2, "Candidate FTT SwiGLU FFN width multiplier.");
ABSL_FLAG(int, temporal_window, 32, "Candidate FTT temporal window.");

// Opponent FTT architecture hints (overridden by sidecar JSON via LoadFttCheckpoint).
ABSL_FLAG(int, opp_d_model, 256, "Opponent FTT hidden width.");
ABSL_FLAG(int, opp_num_layers, 6, "Opponent FTT block count.");
ABSL_FLAG(int, opp_num_heads, 4, "Opponent FTT attention head count.");
ABSL_FLAG(int, opp_ffn_mult, 2, "Opponent FTT SwiGLU FFN width multiplier.");
ABSL_FLAG(int, opp_temporal_window, 32, "Opponent FTT temporal window.");

// MLP fallback architecture dimensions when sidecar lacks them.
ABSL_FLAG(int, num_blocks, 32, "Candidate MLP fallback residual block count.");
ABSL_FLAG(int, hidden_dim, 2048, "Candidate MLP fallback hidden width.");
ABSL_FLAG(int, opp_num_blocks, 32, "Opponent MLP fallback residual block count.");
ABSL_FLAG(int, opp_hidden_dim, 2048, "Opponent MLP fallback hidden width.");

// Optional CPU/batching overrides for local testing.
ABSL_FLAG(bool, use_cpu, false,
          "Force CPU execution even when CUDA is available.");
ABSL_FLAG(int, eval_batch_size, 0,
          "Override evaluator batch size (<= 0 auto-sizes).");
ABSL_FLAG(bool, mlp_fp8_trunk, false,
          "Enable FP8 trunk cache on MLP evaluator.");
ABSL_FLAG(bool, enable_cuda_graphs, true,
          "Enable CUDA graph capture in FTT batched evaluator.");
ABSL_FLAG(bool, ftt_fp8_infer, false,
          "Enable FP8 linear inference cache for both FTT candidate and opponents.");
ABSL_FLAG(bool, cand_ftt_fp8_infer, false,
          "Enable FP8 linear inference cache for the FTT candidate.");
ABSL_FLAG(bool, opp_ftt_fp8_infer, false,
          "Enable FP8 linear inference cache for FTT opponents.");
ABSL_FLAG(bool, cand_stateless, false,
          "Reset candidate FTT KV-cache before every decision (single-step memory ablation).");
ABSL_FLAG(bool, opp_stateless, false,
          "Reset opponent FTT KV-cache before every decision (single-step memory ablation).");

namespace open_spiel {
namespace {

namespace di = ::open_spiel::dune_imperium;

struct FttSideEvaluator {
  std::shared_ptr<dune_ftt::DuneFttBatchedEvaluator> evaluator;
};

struct MlpSideEvaluator {
  std::shared_ptr<IGameEvaluator> evaluator;
  di::MarketAppendixMode market_mode = di::MarketAppendixMode::kNone;
  di::DeckPoolSemantics deck_pool_semantics = di::DeckPoolSemantics::kLegacy;
  int input_dim = 0;
  bool has_semantic_scorer = false;
  std::string semantic_descriptor_schema =
      dune_semantic::kDescriptorSchemaVersionV3;
  float logit_cap = 10.0f;
};

struct SideEvaluator {
  bool is_ftt = true;
  std::shared_ptr<FttSideEvaluator> ftt;
  std::shared_ptr<MlpSideEvaluator> mlp;
};

struct GameRecord {
  int episode_id = 0;
  int seat = 0;
  int candidate_seat = 0;
  uint64_t seed = 0;
  double game_return = 0.0;
  int placement = 4;
  int ending_round = -1;
};

struct EpisodeScratch {
  std::vector<float> obs_scratch;
  std::vector<float> v5_obs_scratch;
  dune_ftt::FttStepInput step_input;
  dune_semantic::CandidateActionData cands;
  std::vector<int64_t> field_indices;
  std::vector<float> compact_logits;
};

uint64_t ResolveEvalDomain(const std::string& domain_str) {
  if (domain_str == "EVAL_BASELINE") return dune_seed::kDomainEvalBaseline;
  if (domain_str == "EVAL_DEV") return dune_seed::kDomainEvalDev;
  if (domain_str == "EVAL_FINAL") return dune_seed::kDomainEvalFinal;
  SpielFatalError("Unknown --domain: '" + domain_str +
                  "'. Expected EVAL_BASELINE, EVAL_DEV, or EVAL_FINAL.");
}

std::vector<std::string> SplitCommaSeparated(const std::string& value) {
  std::vector<std::string> items;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(item.begin(),
               std::find_if(item.begin(), item.end(),
                            [](unsigned char ch) { return !std::isspace(ch); }));
    item.erase(std::find_if(item.rbegin(), item.rend(),
                            [](unsigned char ch) { return !std::isspace(ch); })
                   .base(),
               item.end());
    if (!item.empty()) {
      items.push_back(std::move(item));
    }
  }
  return items;
}

std::shared_ptr<SideEvaluator> LoadFttSide(
    const std::string& ckpt_path,
    double logit_cap,
    int max_slots,
    int batch_size,
    int timeout_ms,
    bool rollout_amp,
    bool allow_tf32,
    bool enable_cuda_graphs,
    bool use_fp8_infer,
    torch::Device device) {
  std::shared_ptr<dune_ftt::DuneFttActorImpl> actor;
  dune_ftt::FttConfig ftt_cfg;
  dune_ftt::LoadFttCheckpoint(ckpt_path, &actor, nullptr, nullptr, &ftt_cfg,
                              device);
  if (logit_cap >= 0.0) {
    ftt_cfg.logit_cap = static_cast<float>(logit_cap);
    actor->cfg_.logit_cap = ftt_cfg.logit_cap;
  }
  actor->eval();
  for (auto& param : actor->parameters()) {
    param.set_requires_grad(false);
  }

  auto side = std::make_shared<SideEvaluator>();
  side->is_ftt = true;
  side->ftt = std::make_shared<FttSideEvaluator>();
  side->ftt->evaluator = std::make_shared<dune_ftt::DuneFttBatchedEvaluator>(
      std::move(actor), ftt_cfg, device, /*max_slots=*/std::max(1, max_slots),
      std::max(1, batch_size), std::max(0, timeout_ms), rollout_amp, allow_tf32,
      enable_cuda_graphs, use_fp8_infer);
  return side;
}

std::shared_ptr<SideEvaluator> LoadMlpSide(
    const std::string& ckpt_path,
    int fallback_hidden_dim,
    int fallback_num_blocks,
    int default_obs_size,
    int action_size,
    double logit_cap,
    int batch_size,
    int timeout_ms,
    bool deterministic_eval,
    bool rollout_amp,
    bool allow_tf32,
    bool mlp_fp8_trunk,
    torch::Device device,
    std::mutex* eval_mutex,
    std::shared_mutex* sync_mutex) {
  DetectedModelDimensions detected;
  if (!DetectModelDimensions(ckpt_path, &detected,
                             /*require_sidecar_json=*/true)) {
    SpielFatalError("Failed to detect model dimensions for MLP checkpoint: " +
                    ckpt_path);
  }

  const int hidden_dim =
      detected.hidden_dim > 0 ? detected.hidden_dim : fallback_hidden_dim;
  const int num_blocks =
      detected.num_blocks > 0 ? detected.num_blocks : fallback_num_blocks;
  int input_dim = detected.has_input_dim && detected.input_dim > 0
                      ? static_cast<int>(detected.input_dim)
                      : default_obs_size;

  const di::MarketAppendixMode market_mode =
      detected.market_mode.empty()
          ? di::MarketAppendixMode::kNone
          : di::ParseMarketAppendixMode(detected.market_mode);
  if (di::IsExtendedInformationStateSize(input_dim)) {
    if (market_mode == di::MarketAppendixMode::kNone) {
      SpielFatalError("Expanded MLP checkpoint " + ckpt_path +
                      " has absent or invalid market_appendix_mode: '" +
                      detected.market_mode + "'");
    }
    SPIEL_CHECK_EQ(
        input_dim,
        di::GetInformationStateSchema(market_mode, detected.deck_pool_semantics)
            .size);
  }

  const bool ckpt_has_scorer = CheckpointHasSemanticScorer(ckpt_path, device);
  if (di::IsFullPublicInformationStateSize(input_dim) && !ckpt_has_scorer) {
    SpielFatalError(
        "Full public information MLP checkpoint requires semantic scorer: " +
        ckpt_path);
  }
  const std::string schema =
      detected.semantic_descriptor_schema.empty()
          ? std::string(dune_semantic::kDescriptorSchemaVersionV3)
          : detected.semantic_descriptor_schema;

  auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
      input_dim, hidden_dim, action_size, num_blocks,
      detected.use_nonlinear_value_head, /*with_aux_heads=*/false,
      /*head_init_seed=*/0, /*with_semantic_scorer=*/ckpt_has_scorer,
      /*enable_zone_encoder=*/detected.enable_zone_encoder, schema);
  model->SetSemanticDescriptorSchema(schema);
  if (detected.slot_indexed_out_layer_f && model->semantic_scorer_ != nullptr) {
    model->semantic_scorer_->EnableF(true);
  }
  model->eval();
  LoadModelCheckpointRobust(model, ckpt_path, device);
  model->market_appendix_mode_ = market_mode;
  model->deck_pool_semantics_ = detected.deck_pool_semantics;
  model->to(device);
  bool fp8_prepared = false;
  if (mlp_fp8_trunk && device.is_cuda()) {
    model->set_use_fp8_trunk(true);
    fp8_prepared = true;
  }
  for (auto& param : model->parameters()) {
    param.set_requires_grad(false);
  }
  if (!fp8_prepared) {
    if (model->use_fp8_trunk()) {
      model->PrepareFp8Cache();
    } else if (model->bf16_inference_cache_ready()) {
      model->RefreshBf16InferenceCache();
    }
  }

  auto mlp = std::make_shared<MlpSideEvaluator>();
  mlp->market_mode = market_mode;
  mlp->deck_pool_semantics = detected.deck_pool_semantics;
  mlp->input_dim = input_dim;
  mlp->has_semantic_scorer = ckpt_has_scorer;
  mlp->semantic_descriptor_schema = schema;
  mlp->logit_cap = static_cast<float>(logit_cap);

  if (deterministic_eval) {
    mlp->evaluator = std::make_shared<DeterministicEvaluator>(
        model, device, eval_mutex, sync_mutex, nullptr, rollout_amp);
  } else {
    mlp->evaluator = std::make_shared<BatchedEvaluator>(
        model, std::max(1, batch_size), std::max(0, timeout_ms), device,
        sync_mutex, /*logit_cap=*/0.0f, /*device_synchronize=*/false,
        /*high_priority_stream=*/false, /*emit_batch_membership=*/false,
        rollout_amp, allow_tf32, /*critic_model=*/nullptr,
        /*clear_autocast_cache_per_batch=*/false);
  }

  auto side = std::make_shared<SideEvaluator>();
  side->is_ftt = false;
  side->mlp = std::move(mlp);
  return side;
}

Action SelectActionFromCompactLogits(const std::vector<float>& compact_logits,
                                     const std::vector<Action>& legal_actions,
                                     bool greedy,
                                     std::mt19937_64& rng) {
  SPIEL_CHECK_FALSE(legal_actions.empty());
  if (greedy || legal_actions.size() == 1) {
    Action best_action = legal_actions.front();
    float best_logit = -std::numeric_limits<float>::infinity();
    bool has_finite = false;
    for (size_t i = 0; i < legal_actions.size(); ++i) {
      const Action a = legal_actions[i];
      const float v = i < compact_logits.size()
                          ? compact_logits[i]
                          : -std::numeric_limits<float>::infinity();
      if (!std::isfinite(v)) {
        continue;
      }
      if (!has_finite || v > best_logit ||
          (v == best_logit && a < best_action)) {
        best_logit = v;
        best_action = a;
        has_finite = true;
      }
    }
    if (!has_finite) {
      best_action =
          *std::min_element(legal_actions.begin(), legal_actions.end());
    }
    return best_action;
  }

  double max_logit = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < legal_actions.size() && i < compact_logits.size();
       ++i) {
    if (std::isfinite(compact_logits[i])) {
      max_logit = std::max(max_logit, static_cast<double>(compact_logits[i]));
    }
  }

  std::vector<double> probs(legal_actions.size(), 0.0);
  double sum = 0.0;
  for (size_t i = 0; i < legal_actions.size(); ++i) {
    double w = 0.0;
    if (i < compact_logits.size() && std::isfinite(compact_logits[i]) &&
        std::isfinite(max_logit)) {
      w = std::exp(static_cast<double>(compact_logits[i]) - max_logit);
      if (!std::isfinite(w) || w < 0.0) {
        w = 0.0;
      }
    }
    probs[i] = w;
    sum += w;
  }

  if (!(sum > 0.0) || !std::isfinite(sum)) {
    const double u = 1.0 / static_cast<double>(legal_actions.size());
    probs.assign(legal_actions.size(), u);
  } else {
    for (double& p : probs) {
      p /= sum;
    }
  }

  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double r = dist(rng);
  double cumulative = 0.0;
  for (size_t i = 0; i < legal_actions.size(); ++i) {
    cumulative += probs[i];
    if (r < cumulative) {
      return legal_actions[i];
    }
  }
  return legal_actions.back();
}

int ComputePlacementFromReturns(const std::vector<double>& returns,
                                int seat) {
  if (seat < 0 || static_cast<size_t>(seat) >= returns.size()) {
    return 4;
  }
  const double r = returns[seat];
  if (std::abs(r - 2.25) < 1e-4) return 1;
  if (std::abs(r - 0.25) < 1e-4) return 2;
  if (std::abs(r - (-0.75)) < 1e-4) return 3;
  if (std::abs(r - (-1.75)) < 1e-4) return 4;
  int better = 0;
  for (size_t p = 0; p < returns.size(); ++p) {
    if (returns[p] > r + 1e-6) {
      ++better;
    }
  }
  return 1 + better;
}

void RunSingleEpisode(
    int worker_id,
    int episode_id,
    const Game& game,
    uint64_t base_seed,
    uint64_t domain,
    bool greedy,
    bool deterministic_eval,
    bool cand_stateless,
    bool opp_stateless,
    const std::shared_ptr<SideEvaluator>& cand_side,
    const std::vector<std::shared_ptr<SideEvaluator>>& opp_sides,
    const std::array<size_t, 3>& opp_slot_eval_idx,
    EpisodeScratch* scratch,
    GameRecord* out_record) {
  const int num_players = game.NumPlayers();
  const int candidate_seat = episode_id % num_players;

  std::array<size_t, 4> seat_to_opp_idx{0, 0, 0, 0};
  std::array<int, 4> seat_to_opp_slot{-1, -1, -1, -1};
  int opp_k = 0;
  for (int p = 0; p < num_players; ++p) {
    if (p != candidate_seat) {
      seat_to_opp_slot[p] = opp_k;
      seat_to_opp_idx[p] = opp_slot_eval_idx[opp_k];
      ++opp_k;
    }
  }

  const uint64_t chance_seed = dune_seed::DeriveSeed(
      base_seed, domain, static_cast<uint64_t>(episode_id),
      dune_seed::kStreamChance);
  std::mt19937 chance_rng = dune_seed::MakeRng32(chance_seed);

  std::array<std::mt19937_64, 4> policy_rngs;
  for (int p = 0; p < 4; ++p) {
    const uint64_t pseed = dune_seed::DeriveSeed(
        base_seed, domain, static_cast<uint64_t>(episode_id),
        dune_seed::kStreamPolicyPlayer0 + static_cast<uint64_t>(p));
    policy_rngs[p] = dune_seed::MakeRng64(pseed);
  }

  bool cand_slot_started = false;
  std::array<bool, 3> opp_slot_started{false, false, false};

  std::unique_ptr<State> state = game.NewInitialState();
  const auto* dune_state =
      dynamic_cast<const di::DuneImperiumState*>(state.get());
  SPIEL_CHECK_TRUE(dune_state != nullptr);

  int moves = 0;
  while (!state->IsTerminal()) {
    ++moves;
    if (moves > 5000) {
      SpielFatalError("Possible infinite loop in dune_ftt_eval episode " +
                      std::to_string(episode_id));
    }

    if (state->IsChanceNode()) {
      const auto outcomes = state->ChanceOutcomes();
      const Action action =
          game.GetType().chance_mode == GameType::ChanceMode::kSampledStochastic
              ? outcomes.front().first
              : SampleAction(outcomes, chance_rng).first;
      state->ApplyAction(action);
      continue;
    }

    if (state->CurrentPlayer() == kSimultaneousPlayerId) {
      std::vector<Action> joint_action;
      joint_action.reserve(num_players);
      for (int p = 0; p < num_players; ++p) {
        const auto p_actions = state->LegalActions(p);
        if (p_actions.empty()) {
          joint_action.push_back(0);
        } else {
          std::uniform_int_distribution<size_t> dist(0, p_actions.size() - 1);
          joint_action.push_back(p_actions[dist(policy_rngs[p])]);
        }
      }
      state->ApplyActions(joint_action);
      continue;
    }

    const Player current_player = state->CurrentPlayer();
    SPIEL_CHECK_GE(current_player, 0);
    SPIEL_CHECK_LT(current_player, num_players);
    const std::vector<Action> legal_actions = state->LegalActions();
    SPIEL_CHECK_FALSE(legal_actions.empty());

    const bool is_candidate = (current_player == candidate_seat);
    const std::shared_ptr<SideEvaluator>& active_side =
        is_candidate ? cand_side : opp_sides[seat_to_opp_idx[current_player]];

    if (active_side->is_ftt) {
      dune_ftt::ExtractFttStepInput(*dune_state, current_player, legal_actions,
                                    &scratch->step_input, &scratch->cands,
                                    &scratch->v5_obs_scratch);
      scratch->field_indices.resize(legal_actions.size());
      for (size_t k = 0; k < legal_actions.size(); ++k) {
        scratch->field_indices[k] = static_cast<int64_t>(
            dune_ftt::MapActionToFieldIndex(*dune_state, current_player,
                                            legal_actions[k],
                                            scratch->step_input));
      }

      int64_t slot_id = 0;
      bool reset_slot = false;
      if (is_candidate) {
        slot_id = static_cast<int64_t>(worker_id);
        reset_slot = cand_stateless || !cand_slot_started;
        cand_slot_started = true;
      } else {
        const int opp_slot_idx = seat_to_opp_slot[current_player];
        SPIEL_CHECK_GE(opp_slot_idx, 0);
        SPIEL_CHECK_LT(opp_slot_idx, 3);
        slot_id = static_cast<int64_t>(worker_id) * 3 + opp_slot_idx;
        reset_slot = opp_stateless || !opp_slot_started[opp_slot_idx];
        opp_slot_started[opp_slot_idx] = true;
      }

      const dune_ftt::FttEvalResult eval_res =
          deterministic_eval
              ? active_side->ftt->evaluator->EvaluateStepSync(
                    slot_id, scratch->step_input, scratch->cands,
                    scratch->field_indices, reset_slot, /*advance_pos=*/true)
              : active_side->ftt->evaluator->EvaluateStep(
                    slot_id, scratch->step_input, scratch->cands,
                    scratch->field_indices, reset_slot, /*advance_pos=*/true);
      if (!eval_res.ok) {
        SpielFatalError("FTT evaluator returned ok=false at episode " +
                        std::to_string(episode_id));
      }
      scratch->compact_logits.assign(eval_res.logits.begin(),
                                     eval_res.logits.end());
    } else {
      const MlpSideEvaluator& mlp = *active_side->mlp;
      scratch->obs_scratch.assign(mlp.input_dim, 0.0f);
      dune_state->InformationStateTensorWithAppendix(
          current_player, mlp.market_mode, absl::MakeSpan(scratch->obs_scratch),
          mlp.deck_pool_semantics);

      const dune_semantic::CandidateActionData* cand_ptr = nullptr;
      if (mlp.has_semantic_scorer) {
        dune_semantic::ExtractCandidateDescriptors(
            *dune_state, legal_actions, &scratch->cands,
            mlp.semantic_descriptor_schema);
        cand_ptr = &scratch->cands;
      }

      EvalResult res =
          mlp.evaluator->EvaluateWithActions(scratch->obs_scratch, cand_ptr);
      if (!res.ok) {
        SpielFatalError("MLP evaluator returned ok=false at episode " +
                        std::to_string(episode_id));
      }
      CenterAndCapLegalLogits(res.logits, legal_actions, mlp.logit_cap);

      scratch->compact_logits.resize(legal_actions.size());
      for (size_t k = 0; k < legal_actions.size(); ++k) {
        const Action a = legal_actions[k];
        if (a >= 0 && static_cast<size_t>(a) < res.logits.size()) {
          scratch->compact_logits[k] = res.logits[a];
        } else {
          scratch->compact_logits[k] =
              -std::numeric_limits<float>::infinity();
        }
      }
    }

    const Action chosen_action = SelectActionFromCompactLogits(
        scratch->compact_logits, legal_actions, greedy,
        policy_rngs[current_player]);
    state->ApplyAction(chosen_action);
  }

  const std::vector<double> returns = state->Returns();
  out_record->episode_id = episode_id;
  out_record->seat = candidate_seat;
  out_record->candidate_seat = candidate_seat;
  out_record->seed = chance_seed;
  out_record->game_return = returns[candidate_seat];
  out_record->placement = ComputePlacementFromReturns(returns, candidate_seat);
  out_record->ending_round = dune_state->GetCurrentRound();
}

int RunEval() {
  const std::string cand_ckpt = absl::GetFlag(FLAGS_model_checkpoint);
  const std::string model_type = absl::GetFlag(FLAGS_model_type);
  const std::string opp_ckpts_str = absl::GetFlag(FLAGS_opponent_checkpoints);
  const std::string opp_type = absl::GetFlag(FLAGS_opp_type);
  const int num_games = absl::GetFlag(FLAGS_num_games);
  const int64_t base_seed_raw = absl::GetFlag(FLAGS_base_seed);
  const bool greedy = absl::GetFlag(FLAGS_greedy);
  const bool deterministic_eval = absl::GetFlag(FLAGS_deterministic_eval);
  const double cand_logit_cap = absl::GetFlag(FLAGS_candidate_logit_cap);
  const double opp_logit_cap = absl::GetFlag(FLAGS_opponent_logit_cap);
  const bool rollout_amp = absl::GetFlag(FLAGS_rollout_amp);
  const bool allow_tf32 = absl::GetFlag(FLAGS_allow_tf32);
  const std::string domain_str = absl::GetFlag(FLAGS_domain);
  const std::string output_dir = absl::GetFlag(FLAGS_output_dir);
  const bool use_cpu = absl::GetFlag(FLAGS_use_cpu);
  const int requested_batch_size = absl::GetFlag(FLAGS_eval_batch_size);
  const bool mlp_fp8_trunk = absl::GetFlag(FLAGS_mlp_fp8_trunk);
  const bool enable_cuda_graphs =
      !deterministic_eval && absl::GetFlag(FLAGS_enable_cuda_graphs);
  const bool ftt_fp8_infer = absl::GetFlag(FLAGS_ftt_fp8_infer);
  const bool cand_ftt_fp8_infer =
      ftt_fp8_infer || absl::GetFlag(FLAGS_cand_ftt_fp8_infer);
  const bool opp_ftt_fp8_infer =
      ftt_fp8_infer || absl::GetFlag(FLAGS_opp_ftt_fp8_infer);
  const bool cand_stateless = absl::GetFlag(FLAGS_cand_stateless);
  const bool opp_stateless = absl::GetFlag(FLAGS_opp_stateless);

  if (base_seed_raw < 0) {
    std::cerr << "Error: --base_seed must be non-negative.\n";
    return 1;
  }
  const uint64_t base_seed = static_cast<uint64_t>(base_seed_raw);
  const uint64_t domain = ResolveEvalDomain(domain_str);

  if (num_games < 0) {
    std::cerr << "Error: --num_games must be >= 0.\n";
    return 1;
  }
  if (cand_ckpt.empty()) {
    std::cerr << "Error: --model_checkpoint is required.\n";
    return 1;
  }
  if (model_type != "ftt" && model_type != "mlp") {
    std::cerr << "Error: --model_type must be 'ftt' or 'mlp' (got '"
              << model_type << "').\n";
    return 1;
  }
  if (opp_type != "ftt" && opp_type != "mlp") {
    std::cerr << "Error: --opp_type must be 'ftt' or 'mlp' (got '"
              << opp_type << "').\n";
    return 1;
  }

  const std::vector<std::string> parsed_opps =
      SplitCommaSeparated(opp_ckpts_str);
  if (parsed_opps.size() != 1 && parsed_opps.size() != 3) {
    std::cerr << "Error: --opponent_checkpoints must contain 1 or 3 "
                 "comma-separated paths (got "
              << parsed_opps.size() << ").\n";
    return 1;
  }
  std::array<std::string, 3> opp_slot_paths;
  if (parsed_opps.size() == 1) {
    opp_slot_paths = {parsed_opps[0], parsed_opps[0], parsed_opps[0]};
  } else {
    opp_slot_paths = {parsed_opps[0], parsed_opps[1], parsed_opps[2]};
  }

  const bool use_cuda = !use_cpu && torch::cuda::is_available();
  const torch::Device device(use_cuda ? torch::kCUDA : torch::kCPU);

  at::globalContext().setDeterministicAlgorithms(deterministic_eval,
                                                 /*silent=*/true);
  if (use_cuda) {
    at::globalContext().setAllowTF32CuBLAS(allow_tf32);
    at::globalContext().setAllowTF32CuDNN(allow_tf32);
    at::set_num_threads(1);
  } else {
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    at::set_num_threads(static_cast<int>(std::min<unsigned int>(hw, 8u)));
  }
  at::set_num_interop_threads(1);

  unsigned int hw_threads = std::thread::hardware_concurrency();
  if (hw_threads == 0) hw_threads = 4;
  int num_threads = absl::GetFlag(FLAGS_threads);
  if (num_threads <= 0) {
    if (use_cuda) {
      num_threads = std::max<int>(
          static_cast<int>(hw_threads) * 4,
          std::min(256, std::max(1, num_games)));
    } else {
      num_threads = static_cast<int>(std::min<unsigned int>(hw_threads, 32u));
    }
  }
  if (num_games > 0) {
    num_threads = std::min(num_threads, num_games);
  }
  num_threads = std::max(1, num_threads);

  int cand_batch_size = 1;
  int opp_batch_size = 1;
  int timeout_ms = use_cuda ? 1 : 2;
  if (requested_batch_size > 0) {
    cand_batch_size = requested_batch_size;
    opp_batch_size = requested_batch_size;
  } else if (!deterministic_eval) {
    if (use_cuda) {
      cand_batch_size = std::min(64, std::max(1, num_threads / 4));
      opp_batch_size = std::min(128, std::max(1, num_threads / 2));
    } else {
      cand_batch_size = std::min(32, std::max(1, num_threads));
      opp_batch_size = std::min(32, std::max(1, num_threads));
    }
  }

  torch::NoGradGuard no_grad_guard;

  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  const int default_obs_size =
      static_cast<int>(game->InformationStateTensorSize());
  const int action_size = game->NumDistinctActions();

  std::mutex eval_mutex;
  std::shared_mutex sync_mutex;

  std::shared_ptr<SideEvaluator> cand_side;
  if (model_type == "ftt") {
    cand_side = LoadFttSide(cand_ckpt, cand_logit_cap, std::max(1, num_threads),
                            cand_batch_size, timeout_ms, rollout_amp,
                            allow_tf32, enable_cuda_graphs, cand_ftt_fp8_infer,
                            device);
  } else {
    cand_side = LoadMlpSide(
        cand_ckpt, absl::GetFlag(FLAGS_hidden_dim),
        absl::GetFlag(FLAGS_num_blocks), default_obs_size, action_size,
        cand_logit_cap, cand_batch_size, timeout_ms, deterministic_eval,
        rollout_amp, allow_tf32, mlp_fp8_trunk, device, &eval_mutex,
        &sync_mutex);
  }

  std::vector<std::shared_ptr<SideEvaluator>> unique_opp_sides;
  std::array<size_t, 3> opp_slot_eval_idx{0, 0, 0};
  std::unordered_map<std::string, size_t> opp_path_to_idx;
  for (size_t i = 0; i < opp_slot_paths.size(); ++i) {
    const std::string& p = opp_slot_paths[i];
    auto it = opp_path_to_idx.find(p);
    if (it != opp_path_to_idx.end()) {
      opp_slot_eval_idx[i] = it->second;
      continue;
    }
    std::shared_ptr<SideEvaluator> opp_side;
    if (opp_type == "ftt") {
      opp_side = LoadFttSide(p, opp_logit_cap, std::max(1, num_threads) * 3,
                             opp_batch_size, timeout_ms, rollout_amp,
                             allow_tf32, enable_cuda_graphs, opp_ftt_fp8_infer,
                             device);
    } else {
      opp_side = LoadMlpSide(
          p, absl::GetFlag(FLAGS_opp_hidden_dim),
          absl::GetFlag(FLAGS_opp_num_blocks), default_obs_size, action_size,
          opp_logit_cap, opp_batch_size, timeout_ms, deterministic_eval,
          rollout_amp, allow_tf32, mlp_fp8_trunk, device, &eval_mutex,
          &sync_mutex);
    }
    const size_t new_idx = unique_opp_sides.size();
    unique_opp_sides.push_back(std::move(opp_side));
    opp_path_to_idx.emplace(p, new_idx);
    opp_slot_eval_idx[i] = new_idx;
  }

  std::cout << "=== Dune FTT Head-to-Head Evaluator ===\n"
            << "Candidate (" << model_type << "): " << cand_ckpt << "\n"
            << "Opponents (" << opp_type << "): " << opp_ckpts_str
            << " (unique=" << unique_opp_sides.size() << ")\n"
            << "Domain: " << domain_str << " | BaseSeed: " << base_seed
            << " | Games: " << num_games << "\n"
            << "Device: " << (use_cuda ? "CUDA" : "CPU")
            << " | Threads: " << num_threads
            << " | Mode: " << (deterministic_eval ? "deterministic" : "batched")
            << " | Greedy: " << (greedy ? "true" : "false") << "\n"
            << std::flush;

  if (deterministic_eval) {
    if (cand_side->is_ftt) {
      cand_side->ftt->evaluator->ResetAllSlots();
    }
    for (const auto& opp : unique_opp_sides) {
      if (opp->is_ftt) {
        opp->ftt->evaluator->ResetAllSlots();
      }
    }
  }

  std::vector<GameRecord> records(num_games);
  std::atomic<int> next_episode{0};
  const auto start_tp = std::chrono::steady_clock::now();

  if (num_games > 0) {
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (int w = 0; w < num_threads; ++w) {
      workers.emplace_back([&, w]() {
        torch::NoGradGuard worker_no_grad;
        EpisodeScratch scratch;
        while (true) {
          const int ep = next_episode.fetch_add(1, std::memory_order_relaxed);
          if (ep >= num_games) {
            break;
          }
          RunSingleEpisode(w, ep, *game, base_seed, domain, greedy,
                           deterministic_eval, cand_stateless, opp_stateless,
                           cand_side, unique_opp_sides, opp_slot_eval_idx,
                           &scratch, &records[ep]);
        }
      });
    }
    for (auto& th : workers) {
      th.join();
    }
  }

  if (cand_side->is_ftt) {
    const dune_ftt::FttEvaluatorStats st =
        cand_side->ftt->evaluator->GetStats();
    std::cout << absl::StrFormat(
                     "FTT Evaluator [candidate]: requests=%llu batches=%llu "
                     "avg_batch_size=%.2f max_batch_size=%llu\n",
                     static_cast<unsigned long long>(st.requests),
                     static_cast<unsigned long long>(st.batches),
                     st.avg_batch_size,
                     static_cast<unsigned long long>(st.max_batch_size))
              << std::flush;
  }
  for (size_t i = 0; i < unique_opp_sides.size(); ++i) {
    if (unique_opp_sides[i]->is_ftt) {
      const dune_ftt::FttEvaluatorStats st =
          unique_opp_sides[i]->ftt->evaluator->GetStats();
      std::cout << absl::StrFormat(
                       "FTT Evaluator [opponent_%zu]: requests=%llu "
                       "batches=%llu avg_batch_size=%.2f max_batch_size=%llu\n",
                       i, static_cast<unsigned long long>(st.requests),
                       static_cast<unsigned long long>(st.batches),
                       st.avg_batch_size,
                       static_cast<unsigned long long>(st.max_batch_size))
                << std::flush;
    }
  }

  const auto end_tp = std::chrono::steady_clock::now();
  const double elapsed_secs =
      std::chrono::duration<double>(end_tp - start_tp).count();

  int first_place_count = 0;
  double sum_return = 0.0;
  int64_t sum_ending_round = 0;
  for (int i = 0; i < num_games; ++i) {
    if (records[i].placement == 1) {
      ++first_place_count;
    }
    sum_return += records[i].game_return;
    sum_ending_round += static_cast<int64_t>(records[i].ending_round);
  }

  const double first_place_rate =
      num_games > 0
          ? static_cast<double>(first_place_count) / static_cast<double>(num_games)
          : 0.0;
  const double mean_return =
      num_games > 0 ? sum_return / static_cast<double>(num_games) : 0.0;
  const double overall_avg_round_finished =
      num_games > 0
          ? static_cast<double>(sum_ending_round) / static_cast<double>(num_games)
          : 0.0;

  std::cout << absl::StrFormat(
                   "Completed %d games in %.2fs | 1st=%.2f%% (%d/%d) | "
                   "mean_return=%.4f | overall_avg_round_finished=%.4f\n",
                   num_games, elapsed_secs, first_place_rate * 100.0,
                   first_place_count, num_games, mean_return,
                   overall_avg_round_finished)
            << std::flush;

  if (!output_dir.empty()) {
    const std::filesystem::path out_root(output_dir);
    std::filesystem::create_directories(out_root);

    {
      const std::filesystem::path games_path = out_root / "games.jsonl";
      std::ofstream ofs(games_path, std::ios::out | std::ios::trunc);
      if (!ofs) {
        std::cerr << "Error: cannot open " << games_path << " for writing.\n";
        return 1;
      }
      for (int i = 0; i < num_games; ++i) {
        const GameRecord& rec = records[i];
        ofs << "{\"episode_id\":" << rec.episode_id
            << ",\"seat\":" << rec.seat
            << ",\"candidate_seat\":" << rec.candidate_seat
            << ",\"seed\":" << rec.seed
            << ",\"return\":" << absl::StrFormat("%.4f", rec.game_return)
            << ",\"placement\":" << rec.placement
            << ",\"ending_round\":" << rec.ending_round << "}\n";
      }
      ofs.flush();
      if (!ofs) {
        std::cerr << "Error: failed writing " << games_path << ".\n";
        return 1;
      }
    }

    {
      json::Object agg;
      agg["num_games"] = num_games;
      agg["first_place_rate"] = first_place_rate;
      agg["mean_return"] = mean_return;
      agg["overall_avg_round_finished"] = overall_avg_round_finished;
      agg["model_type"] = model_type;
      agg["opp_type"] = opp_type;
      agg["elapsed_seconds"] = elapsed_secs;
      agg["model_checkpoint"] = cand_ckpt;
      agg["opponent_checkpoints"] = opp_ckpts_str;
      agg["domain"] = domain_str;
      agg["base_seed"] = static_cast<int64_t>(base_seed);
      agg["greedy"] = greedy;
      agg["deterministic_eval"] = deterministic_eval;
      agg["execution_mode"] = deterministic_eval ? "deterministic" : "batched";
      agg["threads"] = num_threads;
      agg["first_place_count"] = first_place_count;

      const std::filesystem::path agg_path = out_root / "aggregate.json";
      std::ofstream ofs(agg_path, std::ios::out | std::ios::trunc);
      if (!ofs) {
        std::cerr << "Error: cannot open " << agg_path << " for writing.\n";
        return 1;
      }
      ofs << json::ToString(agg, /*wrap=*/true) << "\n";
      ofs.flush();
      if (!ofs) {
        std::cerr << "Error: failed writing " << agg_path << ".\n";
        return 1;
      }
    }

    {
      json::Object mdiag;
      mdiag["num_games"] = num_games;
      mdiag["overall_avg_round_finished"] = overall_avg_round_finished;

      const std::filesystem::path mdiag_path =
          out_root / "market_diagnostics.json";
      std::ofstream ofs(mdiag_path, std::ios::out | std::ios::trunc);
      if (!ofs) {
        std::cerr << "Error: cannot open " << mdiag_path << " for writing.\n";
        return 1;
      }
      ofs << json::ToString(mdiag, /*wrap=*/true) << "\n";
      ofs.flush();
      if (!ofs) {
        std::cerr << "Error: failed writing " << mdiag_path << ".\n";
        return 1;
      }
    }
  }

  return 0;
}

}  // namespace
}  // namespace open_spiel

int main(int argc, char* argv[]) {
  setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
  absl::ParseCommandLine(argc, argv);

  const std::string seed_stop = dune_seed::ReservedFinalGateSeedStop(
      "--base_seed", static_cast<long long>(absl::GetFlag(FLAGS_base_seed)));
  if (!seed_stop.empty()) {
    std::cerr << seed_stop << "\n";
    return 1;
  }

  return open_spiel::RunEval();
}
