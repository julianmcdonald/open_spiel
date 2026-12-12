// Native LibTorch Field-Time Transformer (DuneFTT) trainer for Dune: Imperium.
//
// Supports three training modes:
//   - vrpo:    Value-Regularized Policy Optimization with privileged critic + Q-head
//   - ppo:     Clipped PPO with two-timescale GAE
//   - distill: Policy/value distillation from a frozen MLP or FTT teacher checkpoint

#include <ATen/autocast_mode.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/flags/flag.h"
#include "open_spiel/abseil-cpp/absl/flags/parse.h"
#include "open_spiel/abseil-cpp/absl/strings/numbers.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_split.h"
#include "open_spiel/examples/dune_ftt_evaluator.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_ftt_optimizer.h"
#include "open_spiel/examples/dune_ftt_train_sim.h"
#include "open_spiel/examples/dune_ftt_train_update.h"
#include "open_spiel/examples/dune_network.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/examples/dune_sha256.h"
#include "open_spiel/games/dune_imperium/dune_imperium_common.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/json.h"

ABSL_FLAG(std::string, init_mode, "",
          "Initialization mode: train_from_scratch | random | checkpoint.");
ABSL_FLAG(std::string, model_checkpoint, "",
          "Path to FTT model checkpoint (.pt) for checkpoint resume.");
ABSL_FLAG(std::string, optim_checkpoint, "",
          "Path to FTT optimizer checkpoint (.pt) for checkpoint resume.");
ABSL_FLAG(std::string, mode, "vrpo",
          "Training mode: vrpo | ppo | distill.");
ABSL_FLAG(int, target_end_update, 200,
          "Absolute target update index to train until.");
ABSL_FLAG(int, checkpoint_interval, 50,
          "Save checkpoint bundle every N updates (<=0 disables periodic saves).");
ABSL_FLAG(bool, save_final_checkpoint, true,
          "Save final checkpoint bundle on completion.");
ABSL_FLAG(std::string, run_prefix, "ftt",
          "Prefix path for checkpoint bundles (<run_prefix>_model_update_<U>.pt).");
ABSL_FLAG(std::string, diagnostics_path, "",
          "Path to append CSV training diagnostics.");
ABSL_FLAG(std::string, market_appendix_mode, "full_public_information_v5",
          "Observation schema mode.");
ABSL_FLAG(std::string, deck_pool_semantics, "fixed",
          "Deck pool semantics: fixed | legacy.");
ABSL_FLAG(bool, enable_semantic_scorer, true,
          "Enable semantic action descriptor scoring.");
ABSL_FLAG(std::string, semantic_descriptor_schema, "semantic_action_v5",
          "Semantic descriptor schema version.");

ABSL_FLAG(int, d_model, 256, "Transformer hidden width.");
ABSL_FLAG(int, num_layers, 6, "Number of Field-Time Transformer blocks.");
ABSL_FLAG(int, num_heads, 4, "Number of attention heads.");
ABSL_FLAG(int, ffn_mult, 2, "SwiGLU FFN width multiplier.");
ABSL_FLAG(int, temporal_window, 32,
          "Temporal causal attention window (<=1 disables temporal attention).");
ABSL_FLAG(int, entity_embed_dim, 64, "Entity embedding dimension.");
ABSL_FLAG(int, max_rope_len, 512, "Maximum RoPE sequence position.");

ABSL_FLAG(std::string, optimizer, "muon_adamw",
          "Optimizer: muon_adamw | adamw.");
ABSL_FLAG(double, adam_lr, 2e-4, "AdamW learning rate.");
ABSL_FLAG(double, muon_lr, 2e-4, "Muon learning rate for 2D matrix weights.");
ABSL_FLAG(int, schedule_t, 1000, "Warmup/inverse-sqrt schedule timescale T.");
ABSL_FLAG(int64_t, wsd_cooldown_start_update, 0,
          "Update index where WSD cosine cooldown begins (0 = disabled).");
ABSL_FLAG(int64_t, wsd_cooldown_end_update, 0,
          "Update index where WSD cosine cooldown finishes.");
ABSL_FLAG(double, wsd_min_lr_scale, 0.1,
          "Minimum relative LR scale floor at end of WSD cosine cooldown.");
ABSL_FLAG(double, target_kl, 0.02,
          "KL early-stopping threshold per epoch (<=0 disables).");
ABSL_FLAG(double, reverse_kl_coef, 0.05,
          "Reverse KL regularization coefficient KL(pi || pi_ref).");
ABSL_FLAG(double, entropy_coef, 0.01, "Policy entropy bonus coefficient.");
ABSL_FLAG(double, entropy_coef_final, -1.0,
          "Final QRE linear-annealed entropy coefficient (<0 = disabled).");
ABSL_FLAG(int64_t, entropy_anneal_start_update, 0,
          "Update index where entropy linear annealing begins.");
ABSL_FLAG(int64_t, entropy_anneal_end_update, 0,
          "Update index where entropy linear annealing completes.");
ABSL_FLAG(double, gae_lambda, 1.0, "GAE lambda.");
ABSL_FLAG(bool, two_timescale_gae, true,
          "Use lambda=1.0 within a round and gae_lambda across round boundaries.");
ABSL_FLAG(bool, decoupled_critic_mc_target, false,
          "Train critic toward pure discounted MC return.");

ABSL_FLAG(std::string, teacher_mlp_ckpt, "",
          "Frozen MLP teacher checkpoint path for mode=distill.");
ABSL_FLAG(int, teacher_mlp_blocks, 32,
          "Fallback residual block count for teacher MLP if sidecar lacks it.");
ABSL_FLAG(int, teacher_mlp_hidden_dim, 2048,
          "Fallback hidden width for teacher MLP if sidecar lacks it.");
ABSL_FLAG(std::string, teacher_ftt_ckpt, "",
          "Frozen FTT teacher checkpoint path for mode=distill.");

ABSL_FLAG(std::string, training_opponent_pool, "",
          "Comma-separated frozen opponent checkpoint paths.");
ABSL_FLAG(std::string, pool_type, "ftt",
          "Opponent pool model type: ftt | mlp.");
ABSL_FLAG(double, pool_game_fraction, 0.0,
          "Fraction of rollout games with pool opponents.");
ABSL_FLAG(int, pool_opponents_per_game, 0,
          "Number of opponent seats replaced in pool games (1..3).");

ABSL_FLAG(int, rollout_games, 64, "Self-play games collected per update.");
ABSL_FLAG(int, seq_chunk_len, 32, "Sequence chunk length T for training.");
ABSL_FLAG(int, microbatch_seqs, 8, "Number of sequences per microbatch.");
ABSL_FLAG(int, epochs, 4, "Optimization epochs per update.");
ABSL_FLAG(int, grad_accum_steps, 8,
          "Microbatches accumulated per optimizer step.");
ABSL_FLAG(int, eval_batch_size, 64, "Batched rollout evaluator batch size.");
ABSL_FLAG(int, threads, 64, "Rollout worker thread count.");
ABSL_FLAG(double, grad_clip_norm, 0.5, "Gradient L2 clip norm.");
ABSL_FLAG(double, gamma, 1.0, "Discount factor.");
ABSL_FLAG(double, logit_cap, 10.0, "Tanh logit cap.");

ABSL_FLAG(bool, train_amp, true, "Use BF16 autocast during training updates.");
ABSL_FLAG(bool, rollout_amp, true, "Use BF16 autocast during rollouts.");
ABSL_FLAG(bool, allow_tf32, true, "Allow TF32 matrix math on CUDA.");
ABSL_FLAG(bool, trim_padded_chunks, true,
          "Trim padded sequence length per microbatch and EMA batch to nearest 16-step bucket.");
ABSL_FLAG(bool, ftt_fp8_rollout, false,
          "Enable FP8 linear inference cache on FTT rollout evaluators.");
ABSL_FLAG(bool, ftt_fp8_ema, false,
          "Enable FP8 linear inference cache during EMA reference prepass.");
ABSL_FLAG(bool, deterministic, false,
          "Enable deterministic PyTorch/LibTorch algorithms.");

ABSL_FLAG(std::string, terminal_reward_mode, "placement",
          "Terminal reward mode: placement | first_place.");
ABSL_FLAG(bool, random_leader_draft, true,
          "Uniformly sample leader draft during rollouts.");
ABSL_FLAG(double, specimen_exchange_penalty, 0.5,
          "Shaping penalty for ConvertSpecimenToTroop (IDs 741-752).");
ABSL_FLAG(double, family_atomics_penalty, 0.10,
          "Shaping penalty for premature Family Atomics.");
ABSL_FLAG(double, plot_intrigue_penalty, 0.03,
          "Shaping penalty for early Plot Intrigue plays.");
ABSL_FLAG(int, plot_intrigue_exemption_threshold, 3,
          "Intrigue hand size >= threshold exempts Plot Intrigue penalty.");
ABSL_FLAG(bool, allow_shaping, true, "Enable reward shaping penalties.");
ABSL_FLAG(int64_t, shaping_decay_env_steps, 0,
          "Linearly decay shaping over this many env steps (0 = constant).");
ABSL_FLAG(double, reward_scale, 4.0, "Reward normalization divisor.");

ABSL_FLAG(bool, enable_ema_tracking, true,
          "Maintain an EMA copy of the actor weights.");
ABSL_FLAG(double, ema_decay, 0.9930924954370359,
          "EMA decay ceiling per update (default pow(0.5, 1/100) = 100-update half-life).");
ABSL_FLAG(double, ema_magnet_kl_coef, 0.0,
          "Forward KL regularization coefficient KL(pi_ema || pi).");
ABSL_FLAG(bool, purchase_exploration, false,
          "Enable per-category purchase exploration (Imperium, Tleilaxu, Tech) in Rounds 1..6.");
ABSL_FLAG(double, purchase_exploration_prob, 0.25,
          "Per-game probability of single-seat purchase exploration when --purchase_exploration=true.");
ABSL_FLAG(double, restart_game_fraction, 0.0,
          "Fraction of rollout games restarted from uncertainty-weighted mid/late-game snapshots (0.0 = disabled).");
ABSL_FLAG(int, restart_min_round, 5,
          "Minimum round (inclusive) to harvest restart snapshots.");
ABSL_FLAG(int, restart_max_round, 8,
          "Maximum round (inclusive) to harvest restart snapshots.");
ABSL_FLAG(int, restart_pool_capacity, 512,
          "Maximum number of snapshots retained in the rolling restart pool.");

ABSL_FLAG(int64_t, seed, 11, "Base random seed.");
ABSL_FLAG(int, seed_scheme_version, 2, "Seed derivation scheme version.");
ABSL_FLAG(bool, use_privileged_critic, true,
          "Enable privileged central critic + Q-head.");
ABSL_FLAG(bool, phase_stratified_advantage_norm, false,
          "Standardize PPO advantages separately per decision role.");
ABSL_FLAG(double, acpo_surrogate_clip_neg, 0.0,
          "DAZ-PPO: when > 0, clip negative advantages at -acpo_surrogate_clip_neg in PPO surrogate.");
ABSL_FLAG(double, acpo_surrogate_clip_pos, 0.0,
          "DAZ-PPO: when > 0, clip positive advantages at +acpo_surrogate_clip_pos in PPO surrogate.");
ABSL_FLAG(double, value_coef, 0.5, "Value loss coefficient.");
ABSL_FLAG(int, categorical_value_bins, 0,
          "HL-Gauss categorical public value bins (0=legacy scalar, >=2=categorical).");
ABSL_FLAG(double, categorical_value_min, -1.0,
          "Minimum value support bound for HL-Gauss categorical value head.");
ABSL_FLAG(double, categorical_value_max, 1.0,
          "Maximum value support bound for HL-Gauss categorical value head.");
ABSL_FLAG(double, categorical_value_sigma_ratio, 0.75,
          "HL-Gauss target smoothing sigma / bin_width ratio.");
ABSL_FLAG(double, categorical_value_init_sigma, 0.25,
          "Initial Gaussian std for warm-start 0 -> >=2 categorical value head conversion.");
ABSL_FLAG(bool, allow_categorical_value_transition, false,
          "Allow warm-start conversion from scalar (0 bins) to categorical (>=2 bins) on checkpoint resume.");
ABSL_FLAG(int, future_readout_dim, 0,
          "Public future-readout auxiliary head dimension (0=disabled, 5=enabled).");
ABSL_FLAG(double, future_readout_coef, 0.0,
          "Loss weight for public future-readout auxiliary head (0=disabled).");
ABSL_FLAG(bool, allow_future_readout_transition, false,
          "Allow warm-start addition of public future-readout head (0 -> 5) on checkpoint resume.");
ABSL_FLAG(int, opponent_belief_dim, 0,
          "Temporal opponent-belief auxiliary head dimension (0=disabled, 188=enabled).");
ABSL_FLAG(double, opponent_belief_coef, 0.0,
          "Loss weight for temporal opponent-belief auxiliary head (0=disabled).");
ABSL_FLAG(bool, allow_opponent_belief_transition, false,
          "Allow warm-start addition of opponent-belief head (0 -> 188) on checkpoint resume.");
ABSL_FLAG(bool, allow_depth_growth, false,
          "When true in init_mode=checkpoint, surgically expand actor (and EMA) "
          "depth from checkpoint num_layers to --num_layers via zero-shock "
          "interleaved identity-initialized blocks and reset optimizer state.");
ABSL_FLAG(bool, allow_temporal_window_transition, false,
          "Allow warm-start change of temporal_window (e.g. 32 -> 64) on "
          "checkpoint resume.");
ABSL_FLAG(bool, allow_width_growth, false,
          "When true in init_mode=checkpoint, surgically expand actor (and EMA) "
          "width (d_model/num_heads/ffn_mult) via zero-shock function-preserving "
          "growth and reset optimizer state.");
ABSL_FLAG(double, new_block_lr, 0.0,
          "Optional learning rate for newly inserted depth-growth blocks (<=0 disables).");
ABSL_FLAG(std::string, new_block_indices, "",
          "Comma-separated 0-based block indices using --new_block_lr.");
ABSL_FLAG(bool, run_diagnostics_only, false,
          "Collect 1 rollout batch, print ComputeFttPreUpdateDiagnostics JSON, "
          "and exit without stepping the optimizer or writing checkpoints.");
ABSL_FLAG(int, diag_grad_microbatches, 16,
          "Maximum microbatches for Pass 2 gradient interference diagnostics.");
ABSL_FLAG(bool, use_cpu, false, "Force CPU execution even when CUDA exists.");

namespace {

std::atomic<bool> g_stop_requested{false};

void HandleSignal(int /*signum*/) {
  g_stop_requested.store(true, std::memory_order_relaxed);
}

bool CheckStopRequested(const std::string& run_prefix) {
  if (g_stop_requested.load(std::memory_order_relaxed)) {
    return true;
  }
  const std::filesystem::path pfx(run_prefix);
  std::filesystem::path ckpt_dir = pfx.parent_path();
  if (ckpt_dir.empty()) ckpt_dir = ".";
  std::error_code ec;
  if (std::filesystem::exists(ckpt_dir / "stop.flag", ec)) {
    return true;
  }
  const std::filesystem::path parent_dir = ckpt_dir.parent_path();
  if (!parent_dir.empty() &&
      std::filesystem::exists(parent_dir / "stop.flag", ec)) {
    return true;
  }
  return false;
}

float ComputeRewardLambdaLocal(uint64_t env_steps, int64_t decay_steps) {
  if (decay_steps <= 0) {
    return 1.0f;
  }
  const double frac = 1.0 - static_cast<double>(env_steps) /
                                static_cast<double>(decay_steps);
  return static_cast<float>(std::clamp(frac, 0.0, 1.0));
}

std::string ComputeConfigFingerprint(
    const open_spiel::dune_ftt::FttConfig& cfg,
    double new_block_lr,
    const std::vector<int64_t>& new_block_indices) {
  open_spiel::json::Object obj;
  obj["schema_version"] = cfg.schema_version;
  obj["mode"] = absl::GetFlag(FLAGS_mode);
  obj["d_model"] = cfg.d_model;
  obj["num_layers"] = cfg.num_layers;
  obj["num_heads"] = cfg.num_heads;
  obj["ffn_mult"] = cfg.ffn_mult;
  obj["temporal_window"] = cfg.temporal_window;
  obj["entity_embed_dim"] = cfg.entity_embed_dim;
  obj["max_rope_len"] = cfg.max_rope_len;
  obj["optimizer"] = absl::GetFlag(FLAGS_optimizer);
  obj["adam_lr"] = absl::GetFlag(FLAGS_adam_lr);
  obj["muon_lr"] = absl::GetFlag(FLAGS_muon_lr);
  obj["schedule_t"] = static_cast<int64_t>(absl::GetFlag(FLAGS_schedule_t));
  obj["gamma"] = absl::GetFlag(FLAGS_gamma);
  obj["gae_lambda"] = absl::GetFlag(FLAGS_gae_lambda);
  obj["two_timescale_gae"] = absl::GetFlag(FLAGS_two_timescale_gae);
  obj["decoupled_critic_mc_target"] =
      absl::GetFlag(FLAGS_decoupled_critic_mc_target);
  obj["logit_cap"] = static_cast<double>(cfg.logit_cap);
  obj["use_privileged_critic"] = cfg.use_privileged_critic;
  obj["phase_stratified_advantage_norm"] =
      absl::GetFlag(FLAGS_phase_stratified_advantage_norm);
  obj["acpo_surrogate_clip_neg"] =
      absl::GetFlag(FLAGS_acpo_surrogate_clip_neg);
  obj["acpo_surrogate_clip_pos"] =
      absl::GetFlag(FLAGS_acpo_surrogate_clip_pos);
  obj["reward_scale"] = absl::GetFlag(FLAGS_reward_scale);
  obj["terminal_reward_mode"] = absl::GetFlag(FLAGS_terminal_reward_mode);
  obj["seed"] = static_cast<int64_t>(absl::GetFlag(FLAGS_seed));
  obj["seed_scheme_version"] =
      static_cast<int64_t>(absl::GetFlag(FLAGS_seed_scheme_version));
  if (cfg.categorical_value_bins > 0) {
    obj["categorical_value_bins"] = cfg.categorical_value_bins;
    obj["categorical_value_min"] =
        static_cast<double>(cfg.categorical_value_min);
    obj["categorical_value_max"] =
        static_cast<double>(cfg.categorical_value_max);
    obj["categorical_value_sigma_ratio"] =
        absl::GetFlag(FLAGS_categorical_value_sigma_ratio);
  }
  if (std::abs(absl::GetFlag(FLAGS_value_coef) - 0.5) > 1e-9) {
    obj["value_coef"] = absl::GetFlag(FLAGS_value_coef);
  }
  if (cfg.future_readout_dim > 0 ||
      absl::GetFlag(FLAGS_future_readout_coef) > 0.0) {
    obj["future_readout_dim"] = cfg.future_readout_dim;
    obj["future_readout_coef"] = absl::GetFlag(FLAGS_future_readout_coef);
  }
  if (cfg.opponent_belief_dim > 0 ||
      absl::GetFlag(FLAGS_opponent_belief_coef) > 0.0) {
    obj["opponent_belief_dim"] = cfg.opponent_belief_dim;
    obj["opponent_belief_coef"] = absl::GetFlag(FLAGS_opponent_belief_coef);
  }
  if (absl::GetFlag(FLAGS_purchase_exploration)) {
    obj["purchase_exploration_prob"] =
        absl::GetFlag(FLAGS_purchase_exploration_prob);
  }
  if (absl::GetFlag(FLAGS_wsd_cooldown_start_update) > 0 &&
      absl::GetFlag(FLAGS_wsd_cooldown_end_update) >
          absl::GetFlag(FLAGS_wsd_cooldown_start_update)) {
    obj["wsd_cooldown_start_update"] =
        absl::GetFlag(FLAGS_wsd_cooldown_start_update);
    obj["wsd_cooldown_end_update"] =
        absl::GetFlag(FLAGS_wsd_cooldown_end_update);
    obj["wsd_min_lr_scale"] = absl::GetFlag(FLAGS_wsd_min_lr_scale);
  }
  if (absl::GetFlag(FLAGS_entropy_coef_final) >= 0.0 &&
      absl::GetFlag(FLAGS_entropy_anneal_end_update) >
          absl::GetFlag(FLAGS_entropy_anneal_start_update)) {
    obj["entropy_coef_final"] = absl::GetFlag(FLAGS_entropy_coef_final);
    obj["entropy_anneal_start_update"] =
        absl::GetFlag(FLAGS_entropy_anneal_start_update);
    obj["entropy_anneal_end_update"] =
        absl::GetFlag(FLAGS_entropy_anneal_end_update);
  }
  if (new_block_lr > 0.0 && !new_block_indices.empty()) {
    obj["new_block_lr"] = new_block_lr;
    open_spiel::json::Array idx_arr;
    idx_arr.reserve(new_block_indices.size());
    for (int64_t idx : new_block_indices) {
      idx_arr.push_back(idx);
    }
    obj["new_block_indices"] = std::move(idx_arr);
  }
  obj["ema_decay"] = absl::GetFlag(FLAGS_ema_decay);
  return open_spiel::ComputeStringSHA256(
      open_spiel::json::ToString(obj, /*wrap=*/false));
}

void AtomicWriteJsonObject(const std::string& path,
                           const open_spiel::json::Object& obj) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
    if (!ofs) {
      open_spiel::SpielFatalError("Failed to open JSON temp file: " + tmp);
    }
    ofs << open_spiel::json::ToString(obj, /*wrap=*/true) << "\n";
    ofs.flush();
    if (!ofs) {
      open_spiel::SpielFatalError("Failed to write JSON temp file: " + tmp);
    }
  }
  std::filesystem::rename(tmp, path);
}

open_spiel::json::Object ReadJsonObjectOrEmpty(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) return {};
  const std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
  auto val = open_spiel::json::FromString(content);
  if (val.has_value() && val->IsObject()) {
    return val->GetObject();
  }
  return {};
}

int64_t GetJsonInt64(const open_spiel::json::Object& obj,
                     const char* key,
                     int64_t fallback) {
  auto it = obj.find(key);
  if (it == obj.end()) return fallback;
  if (it->second.IsInt()) return it->second.GetInt();
  if (it->second.IsDouble()) return static_cast<int64_t>(it->second.GetDouble());
  return fallback;
}

void SaveFttTrainingBundle(
    const std::string& run_prefix,
    const std::string& suffix,
    int update,
    int target_end_update,
    uint64_t total_env_steps,
    uint64_t next_episode_id,
    int64_t ema_updates_absorbed,
    const std::string& config_fingerprint,
    const open_spiel::dune_ftt::FttConfig& cfg,
    double new_block_lr,
    const std::vector<int64_t>& new_block_indices,
    const std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl>& actor,
    const std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<open_spiel::dune_ftt::DuneFttPrivilegedCriticImpl>& critic,
    const open_spiel::dune_ftt::DuneMuonAdamW& optimizer) {
  const std::string optim_path = run_prefix + "_optimizer" + suffix + ".pt";
  const std::string model_base = run_prefix + "_model" + suffix;
  const std::string ema_base = run_prefix + "_model_ema" + suffix;

  const std::filesystem::path parent =
      std::filesystem::path(optim_path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  // 1. Atomic optimizer save.
  const std::string optim_tmp = optim_path + ".tmp";
  optimizer.Save(optim_tmp);
  std::filesystem::rename(optim_tmp, optim_path);
  size_t optim_size = 0;
  const std::string optim_sha =
      open_spiel::ComputeFileSHA256(optim_path, &optim_size);

  // 2. Save primary FTT model bundle (actor + ema_actor + critic).
  const auto [model_pt, model_json] =
      open_spiel::dune_ftt::ResolveFttCheckpointPaths(model_base);
  open_spiel::json::Object extra_meta;
  extra_meta["global_update"] = static_cast<int64_t>(update);
  extra_meta["target_end_update"] = static_cast<int64_t>(target_end_update);
  extra_meta["total_env_steps"] = static_cast<int64_t>(total_env_steps);
  extra_meta["next_episode_id"] = static_cast<int64_t>(next_episode_id);
  extra_meta["ema_updates_absorbed"] = ema_updates_absorbed;
  extra_meta["ema_decay"] = absl::GetFlag(FLAGS_ema_decay);
  extra_meta["config_fingerprint"] = config_fingerprint;
  extra_meta["mode"] = absl::GetFlag(FLAGS_mode);
  extra_meta["optimizer"] = absl::GetFlag(FLAGS_optimizer);
  extra_meta["seed"] = static_cast<int64_t>(absl::GetFlag(FLAGS_seed));
  extra_meta["seed_scheme_version"] =
      static_cast<int64_t>(absl::GetFlag(FLAGS_seed_scheme_version));
  extra_meta["market_appendix_mode"] = absl::GetFlag(FLAGS_market_appendix_mode);
  extra_meta["deck_pool_semantics"] = absl::GetFlag(FLAGS_deck_pool_semantics);
  extra_meta["enable_semantic_scorer"] =
      absl::GetFlag(FLAGS_enable_semantic_scorer);
  extra_meta["semantic_descriptor_schema"] =
      absl::GetFlag(FLAGS_semantic_descriptor_schema);
  if (cfg.categorical_value_bins >= 2) {
    extra_meta["value_coef"] = absl::GetFlag(FLAGS_value_coef);
    extra_meta["categorical_value_sigma_ratio"] =
        absl::GetFlag(FLAGS_categorical_value_sigma_ratio);
  }
  if (cfg.future_readout_dim > 0) {
    extra_meta["future_readout_coef"] = absl::GetFlag(FLAGS_future_readout_coef);
  }
  if (new_block_lr > 0.0 && !new_block_indices.empty()) {
    extra_meta["new_block_lr"] = new_block_lr;
    open_spiel::json::Array idx_arr;
    idx_arr.reserve(new_block_indices.size());
    for (int64_t idx : new_block_indices) {
      idx_arr.push_back(idx);
    }
    extra_meta["new_block_indices"] = std::move(idx_arr);
  }
  extra_meta["optimizer_filename"] =
      std::filesystem::path(optim_path).filename().string();
  extra_meta["optimizer_file_size"] = static_cast<int64_t>(optim_size);
  extra_meta["optimizer_sha256"] = optim_sha;
  extra_meta["model_filename"] =
      std::filesystem::path(model_pt).filename().string();

  open_spiel::dune_ftt::SaveFttCheckpoint(model_base, actor, ema_actor, critic,
                                          cfg, extra_meta);

  size_t model_size = 0;
  const std::string model_sha =
      open_spiel::ComputeFileSHA256(model_pt, &model_size);
  open_spiel::json::Object model_meta = ReadJsonObjectOrEmpty(model_json);
  model_meta["model_sha256"] = model_sha;
  model_meta["model_file_size"] = static_cast<int64_t>(model_size);
  AtomicWriteJsonObject(model_json, model_meta);

  // 3. Save standalone EMA checkpoint for run_ftt_pipeline.py / dune_ftt_eval.
  if (ema_actor != nullptr) {
    const auto [ema_pt, ema_json] =
        open_spiel::dune_ftt::ResolveFttCheckpointPaths(ema_base);
    open_spiel::json::Object ema_meta = extra_meta;
    ema_meta.erase("optimizer_filename");
    ema_meta.erase("optimizer_file_size");
    ema_meta.erase("optimizer_sha256");
    ema_meta["model_filename"] =
        std::filesystem::path(ema_pt).filename().string();
    ema_meta["source_model_filename"] =
        std::filesystem::path(model_pt).filename().string();

    open_spiel::dune_ftt::SaveFttCheckpoint(ema_base, ema_actor, nullptr,
                                            nullptr, cfg, ema_meta);
    size_t ema_size = 0;
    const std::string ema_sha =
        open_spiel::ComputeFileSHA256(ema_pt, &ema_size);
    open_spiel::json::Object ema_json_obj = ReadJsonObjectOrEmpty(ema_json);
    ema_json_obj["model_sha256"] = ema_sha;
    ema_json_obj["model_file_size"] = static_cast<int64_t>(ema_size);
    AtomicWriteJsonObject(ema_json, ema_json_obj);
  }
}

std::shared_ptr<open_spiel::IGameEvaluator> LoadFrozenMlpEvaluator(
    const std::string& ckpt_path,
    int fallback_hidden_dim,
    int fallback_blocks,
    int action_dim,
    int batch_size,
    bool rollout_amp,
    bool allow_tf32,
    torch::Device device,
    std::shared_mutex* sync_mutex) {
  SPIEL_CHECK_TRUE(sync_mutex != nullptr);
  if (!std::filesystem::exists(ckpt_path)) {
    open_spiel::SpielFatalError("MLP checkpoint does not exist: " + ckpt_path);
  }
  open_spiel::DetectedModelDimensions dims;
  if (!open_spiel::DetectModelDimensions(ckpt_path, &dims,
                                          /*require_sidecar_json=*/false)) {
    open_spiel::SpielFatalError("Failed to inspect MLP checkpoint: " +
                                ckpt_path);
  }
  const int hidden_dim =
      dims.hidden_dim > 0 ? dims.hidden_dim : fallback_hidden_dim;
  const int num_blocks =
      dims.num_blocks > 0 ? dims.num_blocks : fallback_blocks;
  const auto market_mode =
      dims.market_mode.empty()
          ? open_spiel::dune_imperium::MarketAppendixMode::kFullPublicInformationV5
          : open_spiel::dune_imperium::ParseMarketAppendixMode(dims.market_mode);
  const int64_t input_dim =
      (dims.has_input_dim && dims.input_dim > 0)
          ? dims.input_dim
          : open_spiel::dune_imperium::GetInformationStateSchema(
                market_mode, dims.deck_pool_semantics)
                .size;
  const bool has_scorer = open_spiel::CheckpointHasSemanticScorer(ckpt_path);
  const std::string schema =
      dims.semantic_descriptor_schema.empty()
          ? std::string(open_spiel::dune_semantic::kDescriptorSchemaVersionV5)
          : dims.semantic_descriptor_schema;

  auto net = std::make_shared<open_spiel::SharedDunePolicyValueNetImpl>(
      input_dim, hidden_dim, action_dim, num_blocks,
      dims.use_nonlinear_value_head, /*with_aux_heads=*/false,
      /*head_init_seed=*/0, /*with_semantic_scorer=*/has_scorer,
      /*enable_zone_encoder=*/dims.enable_zone_encoder, schema);
  net->SetSemanticDescriptorSchema(schema);
  if (dims.slot_indexed_out_layer_f && net->semantic_scorer_ != nullptr) {
    net->semantic_scorer_->EnableF(true);
  }
  net->eval();
  net->market_appendix_mode_ = market_mode;
  net->deck_pool_semantics_ = dims.deck_pool_semantics;
  net->to(device);
  open_spiel::LoadModelCheckpointRobust(net, ckpt_path, device);
  net->to(device);
  net->eval();
  for (auto& p : net->parameters()) {
    p.set_requires_grad(false);
  }

  return std::make_shared<open_spiel::BatchedEvaluator>(
      net, std::max(1, batch_size), /*timeout_ms=*/2, device,
      sync_mutex, /*logit_cap=*/0.0f,
      /*device_synchronize=*/false, /*high_priority_stream=*/false,
      /*emit_batch_membership=*/false, rollout_amp, allow_tf32,
      /*critic_model=*/nullptr, /*clear_autocast_cache_per_batch=*/false);
}

void AppendDiagnosticsCsv(
    const std::string& path,
    int update,
    const open_spiel::dune_ftt::FttRolloutSummary& rollout,
    const open_spiel::dune_ftt::FttUpdateStats& stats,
    double collect_s,
    double train_s) {
  if (path.empty()) return;
  const std::filesystem::path p(path);
  if (!p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path());
  }
  const bool need_header =
      !std::filesystem::exists(p) || std::filesystem::file_size(p) == 0;
  std::ofstream ofs(path, std::ios::out | std::ios::app);
  if (!ofs) {
    open_spiel::SpielFatalError("Failed to open diagnostics CSV: " + path);
  }
  if (need_header) {
    ofs << "update,games,learner_steps,env_steps,avg_ending_round,"
           "mean_episode_return,loss,policy_loss,value_loss,q_loss,"
           "expl_var,entropy,approx_kl,reverse_kl,magnet_kl,mean_v_minus_g,"
           "grad_norm,lr_scale,early_stopped,shaping_penalties,"
           "collect_seconds,train_seconds\n";
  }
  ofs << update << "," << rollout.games_completed << ","
      << rollout.total_learner_steps << "," << rollout.total_env_steps << ","
      << std::fixed << std::setprecision(4) << rollout.avg_ending_round << ","
      << std::setprecision(6) << rollout.mean_episode_return << ","
      << stats.loss << "," << stats.policy_loss << "," << stats.value_loss
      << "," << stats.q_loss << "," << stats.expl_var << "," << stats.entropy
      << "," << stats.approx_kl << "," << stats.reverse_kl << ","
      << stats.magnet_kl << "," << stats.mean_v_minus_g << ","
      << stats.grad_norm << "," << stats.lr_scale << ","
      << (stats.early_stopped ? 1 : 0) << ","
      << rollout.shaping_penalties_applied << ","
      << std::setprecision(3) << collect_s << "," << train_s << "\n";
  ofs.flush();
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);

  std::signal(SIGTERM, HandleSignal);
  std::signal(SIGINT, HandleSignal);

  const int64_t seed = absl::GetFlag(FLAGS_seed);
  const std::string seed_stop =
      dune_seed::ReservedFinalGateSeedStop("seed", seed);
  if (!seed_stop.empty()) {
    std::cerr << seed_stop << "\n";
    return 1;
  }

  const std::string mode = absl::GetFlag(FLAGS_mode);
  if (mode != "vrpo" && mode != "ppo" && mode != "distill") {
    std::cerr << "Fatal: unknown --mode=" << mode
              << " (expected vrpo, ppo, or distill).\n";
    return 1;
  }
  const std::string opt_name = absl::GetFlag(FLAGS_optimizer);
  if (opt_name != "muon_adamw" && opt_name != "adamw") {
    std::cerr << "Fatal: unknown --optimizer=" << opt_name
              << " (expected muon_adamw or adamw).\n";
    return 1;
  }

  const std::string init_mode = absl::GetFlag(FLAGS_init_mode);
  if (init_mode != "train_from_scratch" && init_mode != "random" &&
      init_mode != "checkpoint") {
    std::cerr << "Fatal: --init_mode must be train_from_scratch, random, or "
                 "checkpoint (got '"
              << init_mode << "').\n";
    return 1;
  }

  const int cat_bins = absl::GetFlag(FLAGS_categorical_value_bins);
  const double cat_vmin = absl::GetFlag(FLAGS_categorical_value_min);
  const double cat_vmax = absl::GetFlag(FLAGS_categorical_value_max);
  const double cat_sigma_ratio =
      absl::GetFlag(FLAGS_categorical_value_sigma_ratio);
  const double cat_init_sigma =
      absl::GetFlag(FLAGS_categorical_value_init_sigma);
  const double value_coef = absl::GetFlag(FLAGS_value_coef);
  if (cat_bins != 0 && cat_bins < 2) {
    std::cerr << "Fatal: --categorical_value_bins must be 0 or >= 2 (got "
              << cat_bins << ").\n";
    return 1;
  }
  if (cat_vmax <= cat_vmin) {
    std::cerr << "Fatal: --categorical_value_max must be > "
                 "--categorical_value_min (got ["
              << cat_vmin << ", " << cat_vmax << "]).\n";
    return 1;
  }
  if (cat_sigma_ratio <= 0.0) {
    std::cerr << "Fatal: --categorical_value_sigma_ratio must be > 0 (got "
              << cat_sigma_ratio << ").\n";
    return 1;
  }
  if (cat_init_sigma <= 0.0) {
    std::cerr << "Fatal: --categorical_value_init_sigma must be > 0 (got "
              << cat_init_sigma << ").\n";
    return 1;
  }
  if (value_coef < 0.0) {
    std::cerr << "Fatal: --value_coef must be >= 0 (got " << value_coef
              << ").\n";
    return 1;
  }
  const int aux_dim = absl::GetFlag(FLAGS_future_readout_dim);
  const double aux_coef = absl::GetFlag(FLAGS_future_readout_coef);
  if (aux_dim != 0 && aux_dim != open_spiel::dune_ftt::kFttFutureReadoutDim) {
    std::cerr << "Fatal: --future_readout_dim must be 0 or "
              << open_spiel::dune_ftt::kFttFutureReadoutDim << " (got "
              << aux_dim << ").\n";
    return 1;
  }
  if (aux_coef < 0.0) {
    std::cerr << "Fatal: --future_readout_coef must be >= 0 (got " << aux_coef
              << ").\n";
    return 1;
  }
  if (aux_coef > 0.0 && aux_dim != open_spiel::dune_ftt::kFttFutureReadoutDim) {
    std::cerr << "Fatal: --future_readout_coef > 0 requires "
              << "--future_readout_dim="
              << open_spiel::dune_ftt::kFttFutureReadoutDim << " (got "
              << aux_dim << ").\n";
    return 1;
  }
  const int opp_belief_dim = absl::GetFlag(FLAGS_opponent_belief_dim);
  const double opp_belief_coef = absl::GetFlag(FLAGS_opponent_belief_coef);
  if (opp_belief_dim != 0 &&
      opp_belief_dim != open_spiel::dune_ftt::kFttOpponentBeliefDim) {
    std::cerr << "Fatal: --opponent_belief_dim must be 0 or "
              << open_spiel::dune_ftt::kFttOpponentBeliefDim << " (got "
              << opp_belief_dim << ").\n";
    return 1;
  }
  if (opp_belief_coef < 0.0) {
    std::cerr << "Fatal: --opponent_belief_coef must be >= 0 (got "
              << opp_belief_coef << ").\n";
    return 1;
  }
  if (opp_belief_coef > 0.0 &&
      opp_belief_dim != open_spiel::dune_ftt::kFttOpponentBeliefDim) {
    std::cerr << "Fatal: --opponent_belief_coef > 0 requires "
              << "--opponent_belief_dim="
              << open_spiel::dune_ftt::kFttOpponentBeliefDim << " (got "
              << opp_belief_dim << ").\n";
    return 1;
  }
  const double purchase_exp_prob =
      absl::GetFlag(FLAGS_purchase_exploration_prob);
  if (purchase_exp_prob < 0.0 || purchase_exp_prob > 1.0) {
    std::cerr << "Fatal: --purchase_exploration_prob must be in [0, 1] (got "
              << purchase_exp_prob << ").\n";
    return 1;
  }
  const double wsd_min_lr = absl::GetFlag(FLAGS_wsd_min_lr_scale);
  if (wsd_min_lr < 0.0 || wsd_min_lr > 1.0) {
    std::cerr << "Fatal: --wsd_min_lr_scale must be in [0, 1] (got "
              << wsd_min_lr << ").\n";
    return 1;
  }
  const double new_block_lr = absl::GetFlag(FLAGS_new_block_lr);
  if (new_block_lr < 0.0) {
    std::cerr << "Fatal: --new_block_lr must be >= 0 (got " << new_block_lr
              << ").\n";
    return 1;
  }
  const int diag_grad_microbatches = absl::GetFlag(FLAGS_diag_grad_microbatches);
  if (diag_grad_microbatches < 1) {
    std::cerr << "Fatal: --diag_grad_microbatches must be >= 1 (got "
              << diag_grad_microbatches << ").\n";
    return 1;
  }
  const int64_t req_num_layers =
      static_cast<int64_t>(absl::GetFlag(FLAGS_num_layers));
  if (req_num_layers < 1) {
    std::cerr << "Fatal: --num_layers must be >= 1 (got " << req_num_layers
              << ").\n";
    return 1;
  }
  const int64_t req_temporal_window =
      static_cast<int64_t>(absl::GetFlag(FLAGS_temporal_window));
  if (req_temporal_window < 1) {
    std::cerr << "Fatal: --temporal_window must be >= 1 (got "
              << req_temporal_window << ").\n";
    return 1;
  }
  const int64_t req_d_model =
      static_cast<int64_t>(absl::GetFlag(FLAGS_d_model));
  const int64_t req_num_heads =
      static_cast<int64_t>(absl::GetFlag(FLAGS_num_heads));
  const int64_t req_ffn_mult =
      static_cast<int64_t>(absl::GetFlag(FLAGS_ffn_mult));
  if (req_d_model < 1 || req_num_heads < 1 || req_ffn_mult < 1 ||
      (req_d_model % req_num_heads != 0)) {
    std::cerr << "Fatal: invalid width flags --d_model=" << req_d_model
              << " --num_heads=" << req_num_heads
              << " --ffn_mult=" << req_ffn_mult << ".\n";
    return 1;
  }
  std::vector<int64_t> parsed_new_block_indices;
  const std::string raw_new_block_indices =
      absl::GetFlag(FLAGS_new_block_indices);
  if (!raw_new_block_indices.empty()) {
    for (absl::string_view sv : absl::StrSplit(raw_new_block_indices, ',')) {
      while (!sv.empty() &&
             std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
      }
      while (!sv.empty() &&
             std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
      }
      int64_t idx = -1;
      if (sv.empty() || !absl::SimpleAtoi(sv, &idx)) {
        std::cerr << "Fatal: invalid integer in --new_block_indices='"
                  << raw_new_block_indices << "'.\n";
        return 1;
      }
      if (idx < 0 || idx >= req_num_layers) {
        std::cerr << "Fatal: --new_block_indices entry " << idx
                  << " out of range [0, " << req_num_layers - 1 << "].\n";
        return 1;
      }
      parsed_new_block_indices.push_back(idx);
    }
    std::sort(parsed_new_block_indices.begin(), parsed_new_block_indices.end());
    parsed_new_block_indices.erase(
        std::unique(parsed_new_block_indices.begin(),
                    parsed_new_block_indices.end()),
        parsed_new_block_indices.end());
  }

  if (absl::GetFlag(FLAGS_deterministic)) {
    at::globalContext().setDeterministicAlgorithms(true, /*silent=*/true);
  }
  at::set_num_threads(1);
  at::set_num_interop_threads(1);

  const uint64_t master_seed = static_cast<uint64_t>(seed);
  torch::manual_seed(
      dune_seed::DeriveSeed(master_seed, dune_seed::kStreamModelInit));

  torch::Device device(torch::kCPU);
  if (!absl::GetFlag(FLAGS_use_cpu) && torch::cuda::is_available()) {
    device = torch::Device(torch::kCUDA);
    at::globalContext().setAllowTF32CuBLAS(absl::GetFlag(FLAGS_allow_tf32));
    at::globalContext().setAllowTF32CuDNN(absl::GetFlag(FLAGS_allow_tf32));
    at::autocast::set_autocast_dtype(at::kCUDA, at::ScalarType::BFloat16);
    std::cout << "[dune_ftt_train] Using CUDA device.\n";
  } else {
    std::cout << "[dune_ftt_train] Using CPU device.\n";
  }

  std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("dune_imperium");
  const int action_dim = game->NumDistinctActions();

  open_spiel::dune_ftt::FttConfig ftt_cfg;
  ftt_cfg.d_model = absl::GetFlag(FLAGS_d_model);
  ftt_cfg.num_layers = absl::GetFlag(FLAGS_num_layers);
  ftt_cfg.num_heads = absl::GetFlag(FLAGS_num_heads);
  ftt_cfg.ffn_mult = absl::GetFlag(FLAGS_ffn_mult);
  ftt_cfg.temporal_window = absl::GetFlag(FLAGS_temporal_window);
  ftt_cfg.entity_embed_dim = absl::GetFlag(FLAGS_entity_embed_dim);
  ftt_cfg.max_rope_len = absl::GetFlag(FLAGS_max_rope_len);
  ftt_cfg.logit_cap = static_cast<float>(absl::GetFlag(FLAGS_logit_cap));
  ftt_cfg.use_privileged_critic = absl::GetFlag(FLAGS_use_privileged_critic);
  ftt_cfg.enable_q_head = (mode == "vrpo") || ftt_cfg.use_privileged_critic;
  ftt_cfg.categorical_value_bins = cat_bins;
  ftt_cfg.categorical_value_min = static_cast<float>(cat_vmin);
  ftt_cfg.categorical_value_max = static_cast<float>(cat_vmax);
  ftt_cfg.future_readout_dim = aux_dim;
  ftt_cfg.opponent_belief_dim = opp_belief_dim;

  std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl> actor;
  std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl> ema_actor;
  std::shared_ptr<open_spiel::dune_ftt::DuneFttPrivilegedCriticImpl> critic;

  int start_update = 1;
  uint64_t total_env_steps = 0;
  uint64_t next_episode_id = 0;
  int64_t ema_updates_absorbed = 0;
  bool did_categorical_transition = false;
  bool did_future_readout_transition = false;
  bool did_opponent_belief_transition = false;
  bool did_depth_growth = false;
  bool did_width_growth = false;

  if (init_mode == "checkpoint") {
    const std::string model_ckpt = absl::GetFlag(FLAGS_model_checkpoint);
    if (model_ckpt.empty()) {
      std::cerr << "Fatal: --model_checkpoint is required for init_mode=checkpoint.\n";
      return 1;
    }
    open_spiel::dune_ftt::FttConfig loaded_cfg;
    open_spiel::dune_ftt::LoadFttCheckpoint(
        model_ckpt, &actor,
        absl::GetFlag(FLAGS_enable_ema_tracking) ? &ema_actor : nullptr,
        ftt_cfg.use_privileged_critic ? &critic : nullptr, &loaded_cfg, device);
    ftt_cfg = loaded_cfg;
    ftt_cfg.logit_cap = static_cast<float>(absl::GetFlag(FLAGS_logit_cap));
    ftt_cfg.use_privileged_critic = absl::GetFlag(FLAGS_use_privileged_critic);

    if (req_num_layers != loaded_cfg.num_layers) {
      if (req_num_layers > loaded_cfg.num_layers &&
          absl::GetFlag(FLAGS_allow_depth_growth)) {
        if (ftt_cfg.use_privileged_critic) {
          std::cerr << "Fatal: --allow_depth_growth=true requires "
                       "--use_privileged_critic=false.\n";
          return 1;
        }
        actor = open_spiel::dune_ftt::ExpandFttActorDepth(
            *actor, req_num_layers, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ExpandFttActorDepth(
              *ema_actor, req_num_layers, device);
        }
        ftt_cfg.num_layers = req_num_layers;
        did_depth_growth = true;
        std::cout << "[DepthGrowth] Surgically expanded actor"
                  << (ema_actor ? " and EMA" : "") << " from "
                  << loaded_cfg.num_layers << " to " << req_num_layers
                  << " layers (zero-shock interleaved identity init).\n";
        if (new_block_lr > 0.0 && parsed_new_block_indices.empty()) {
          parsed_new_block_indices =
              open_spiel::dune_ftt::ComputeExpandedNewBlockIndices(
                  loaded_cfg.num_layers, req_num_layers);
          std::cout << "[DepthGrowth] Auto-populated --new_block_indices=";
          for (size_t i = 0; i < parsed_new_block_indices.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << parsed_new_block_indices[i];
          }
          std::cout << " with new_block_lr=" << new_block_lr << ".\n";
        }
      } else {
        std::cerr << "Fatal: checkpoint num_layers=" << loaded_cfg.num_layers
                  << " does not match requested --num_layers=" << req_num_layers
                  << " (pass --allow_depth_growth=true only for strict depth "
                     "expansion).\n";
        return 1;
      }
    }

    if (req_temporal_window != loaded_cfg.temporal_window) {
      if (loaded_cfg.temporal_window > 1 && req_temporal_window > 1 &&
          absl::GetFlag(FLAGS_allow_temporal_window_transition)) {
        actor = open_spiel::dune_ftt::ConvertFttActorTemporalWindow(
            *actor, req_temporal_window, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ConvertFttActorTemporalWindow(
              *ema_actor, req_temporal_window, device);
        }
        ftt_cfg.temporal_window = req_temporal_window;
        std::cout << "[TemporalWindow] Transitioned actor"
                  << (ema_actor ? " and EMA" : "")
                  << " temporal_window from " << loaded_cfg.temporal_window
                  << " to " << req_temporal_window << ".\n";
      } else {
        std::cerr << "Fatal: checkpoint temporal_window="
                  << loaded_cfg.temporal_window
                  << " does not match requested --temporal_window="
                  << req_temporal_window
                  << " (pass --allow_temporal_window_transition=true only for "
                     "warm-start window transition with >1 source and "
                     "target).\n";
        return 1;
      }
    }

    if (req_d_model != loaded_cfg.d_model ||
        req_num_heads != loaded_cfg.num_heads ||
        req_ffn_mult != loaded_cfg.ffn_mult) {
      const bool valid_width_growth =
          req_d_model >= loaded_cfg.d_model &&
          req_num_heads >= loaded_cfg.num_heads &&
          req_ffn_mult >= loaded_cfg.ffn_mult &&
          (req_d_model > loaded_cfg.d_model ||
           req_ffn_mult > loaded_cfg.ffn_mult) &&
          ((req_d_model / req_num_heads) ==
           (loaded_cfg.d_model / loaded_cfg.num_heads));
      if (valid_width_growth && absl::GetFlag(FLAGS_allow_width_growth)) {
        if (ftt_cfg.use_privileged_critic) {
          std::cerr << "Fatal: --allow_width_growth=true requires "
                       "--use_privileged_critic=false.\n";
          return 1;
        }
        actor = open_spiel::dune_ftt::ExpandFttActorWidth(
            *actor, req_d_model, req_num_heads, req_ffn_mult, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ExpandFttActorWidth(
              *ema_actor, req_d_model, req_num_heads, req_ffn_mult, device);
        }
        ftt_cfg.d_model = req_d_model;
        ftt_cfg.num_heads = req_num_heads;
        ftt_cfg.ffn_mult = req_ffn_mult;
        did_width_growth = true;
        std::cout << "[WidthGrowth] Surgically expanded actor"
                  << (ema_actor ? " and EMA" : "") << " from (d="
                  << loaded_cfg.d_model << ", H=" << loaded_cfg.num_heads
                  << ", ffn=" << loaded_cfg.ffn_mult << ") to (d="
                  << req_d_model << ", H=" << req_num_heads
                  << ", ffn=" << req_ffn_mult
                  << ") (zero-shock function-preserving growth).\n";
      } else {
        std::cerr << "Fatal: checkpoint width (d_model=" << loaded_cfg.d_model
                  << ", num_heads=" << loaded_cfg.num_heads
                  << ", ffn_mult=" << loaded_cfg.ffn_mult
                  << ") does not match requested (d_model=" << req_d_model
                  << ", num_heads=" << req_num_heads
                  << ", ffn_mult=" << req_ffn_mult
                  << ") (pass --allow_width_growth=true only for strict "
                     "head_dim-preserving width growth).\n";
        return 1;
      }
    }

    const int64_t req_bins = static_cast<int64_t>(cat_bins);
    if (req_bins != loaded_cfg.categorical_value_bins) {
      if (loaded_cfg.categorical_value_bins == 0 && req_bins >= 2 &&
          absl::GetFlag(FLAGS_allow_categorical_value_transition)) {
        actor = open_spiel::dune_ftt::ConvertFttActorToCategoricalValue(
            *actor, req_bins, static_cast<float>(cat_vmin),
            static_cast<float>(cat_vmax), cat_init_sigma, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ConvertFttActorToCategoricalValue(
              *ema_actor, req_bins, static_cast<float>(cat_vmin),
              static_cast<float>(cat_vmax), cat_init_sigma, device);
        }
        ftt_cfg.categorical_value_bins = req_bins;
        ftt_cfg.categorical_value_min = static_cast<float>(cat_vmin);
        ftt_cfg.categorical_value_max = static_cast<float>(cat_vmax);
        did_categorical_transition = true;
        std::cout << "[HL-Gauss] Transitioned actor"
                  << (ema_actor ? " and EMA" : "")
                  << " from scalar (0 bins) to categorical (" << req_bins
                  << " bins, [" << cat_vmin << ", " << cat_vmax
                  << "], init_sigma=" << cat_init_sigma << ").\n";
      } else {
        std::cerr << "Fatal: checkpoint categorical_value_bins="
                  << loaded_cfg.categorical_value_bins
                  << " does not match requested --categorical_value_bins="
                  << req_bins
                  << " (pass --allow_categorical_value_transition=true only for "
                     "0 -> >=2 warm-start).\n";
        return 1;
      }
    } else if (req_bins >= 2) {
      if (std::abs(loaded_cfg.categorical_value_min -
                   static_cast<float>(cat_vmin)) > 1e-5f ||
          std::abs(loaded_cfg.categorical_value_max -
                   static_cast<float>(cat_vmax)) > 1e-5f) {
        std::cerr << "Fatal: checkpoint categorical bounds ["
                  << loaded_cfg.categorical_value_min << ", "
                  << loaded_cfg.categorical_value_max
                  << "] do not match requested [" << cat_vmin << ", "
                  << cat_vmax << "].\n";
        return 1;
      }
    }

    const int64_t req_aux_dim = static_cast<int64_t>(aux_dim);
    if (req_aux_dim != loaded_cfg.future_readout_dim) {
      if (loaded_cfg.future_readout_dim == 0 &&
          req_aux_dim == open_spiel::dune_ftt::kFttFutureReadoutDim &&
          absl::GetFlag(FLAGS_allow_future_readout_transition)) {
        actor = open_spiel::dune_ftt::ConvertFttActorToFutureReadout(
            *actor, req_aux_dim, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ConvertFttActorToFutureReadout(
              *ema_actor, req_aux_dim, device);
        }
        ftt_cfg.future_readout_dim = req_aux_dim;
        did_future_readout_transition = true;
        std::cout << "[FutureReadout] Added public future-readout aux head ("
                  << req_aux_dim << " dims) to actor"
                  << (ema_actor ? " and EMA" : "") << ".\n";
      } else {
        std::cerr << "Fatal: checkpoint future_readout_dim="
                  << loaded_cfg.future_readout_dim
                  << " does not match requested --future_readout_dim="
                  << req_aux_dim
                  << " (pass --allow_future_readout_transition=true only for "
                     "0 -> 5 warm-start).\n";
        return 1;
      }
    }

    const int64_t req_opp_belief_dim = static_cast<int64_t>(opp_belief_dim);
    if (req_opp_belief_dim != loaded_cfg.opponent_belief_dim) {
      if (loaded_cfg.opponent_belief_dim == 0 &&
          req_opp_belief_dim == open_spiel::dune_ftt::kFttOpponentBeliefDim &&
          absl::GetFlag(FLAGS_allow_opponent_belief_transition)) {
        actor = open_spiel::dune_ftt::ConvertFttActorToOpponentBelief(
            *actor, req_opp_belief_dim, device);
        if (ema_actor) {
          ema_actor = open_spiel::dune_ftt::ConvertFttActorToOpponentBelief(
              *ema_actor, req_opp_belief_dim, device);
        }
        ftt_cfg.opponent_belief_dim = req_opp_belief_dim;
        did_opponent_belief_transition = true;
        std::cout << "[OpponentBelief] Added temporal opponent-belief head ("
                  << req_opp_belief_dim << " dims) to actor"
                  << (ema_actor ? " and EMA" : "") << ".\n";
      } else {
        std::cerr << "Fatal: checkpoint opponent_belief_dim="
                  << loaded_cfg.opponent_belief_dim
                  << " does not match requested --opponent_belief_dim="
                  << req_opp_belief_dim
                  << " (pass --allow_opponent_belief_transition=true only for "
                     "0 -> 188 warm-start).\n";
        return 1;
      }
    }

    if (ftt_cfg.use_privileged_critic && !critic) {
      critic =
          std::make_shared<open_spiel::dune_ftt::DuneFttPrivilegedCriticImpl>(
              ftt_cfg);
      critic->to(device);
    }
    if (absl::GetFlag(FLAGS_enable_ema_tracking) && !ema_actor) {
      ema_actor =
          std::make_shared<open_spiel::dune_ftt::DuneFttActorImpl>(ftt_cfg);
      ema_actor->to(device);
      ema_actor->CopyParametersFrom(*actor);
    }

    const auto [_, json_path] =
        open_spiel::dune_ftt::ResolveFttCheckpointPaths(model_ckpt);
    const auto meta = ReadJsonObjectOrEmpty(json_path);
    const int64_t prev_update = GetJsonInt64(meta, "global_update", 0);
    start_update = static_cast<int>(prev_update + 1);
    total_env_steps =
        static_cast<uint64_t>(std::max<int64_t>(0, GetJsonInt64(meta, "total_env_steps", 0)));
    next_episode_id =
        static_cast<uint64_t>(std::max<int64_t>(0, GetJsonInt64(meta, "next_episode_id", 0)));
    ema_updates_absorbed =
        std::max<int64_t>(0, GetJsonInt64(meta, "ema_updates_absorbed", 0));
  } else {
    actor = std::make_shared<open_spiel::dune_ftt::DuneFttActorImpl>(ftt_cfg);
    actor->to(device);
    if (absl::GetFlag(FLAGS_enable_ema_tracking)) {
      ema_actor =
          std::make_shared<open_spiel::dune_ftt::DuneFttActorImpl>(ftt_cfg);
      ema_actor->to(device);
      ema_actor->CopyParametersFrom(*actor);
    }
    if (ftt_cfg.use_privileged_critic) {
      critic =
          std::make_shared<open_spiel::dune_ftt::DuneFttPrivilegedCriticImpl>(
              ftt_cfg);
      critic->to(device);
    }
  }

  open_spiel::dune_ftt::FttOptimConfig opt_cfg;
  opt_cfg.use_muon = (opt_name == "muon_adamw");
  opt_cfg.adam_lr = absl::GetFlag(FLAGS_adam_lr);
  opt_cfg.muon_lr = absl::GetFlag(FLAGS_muon_lr);
  opt_cfg.new_block_lr = new_block_lr;
  opt_cfg.new_block_indices = parsed_new_block_indices;

  std::vector<std::shared_ptr<torch::nn::Module>> opt_modules;
  opt_modules.push_back(actor);
  if (critic) {
    opt_modules.push_back(critic);
  }
  open_spiel::dune_ftt::DuneMuonAdamW optimizer(opt_modules, opt_cfg);

  if (init_mode == "checkpoint") {
    const std::string optim_ckpt = absl::GetFlag(FLAGS_optim_checkpoint);
    if (did_depth_growth || did_width_growth) {
      if (!optim_ckpt.empty()) {
        std::cout << (did_width_growth ? "[WidthGrowth]" : "[DepthGrowth]")
                  << " Skipping optimizer checkpoint load on capacity "
                     "expansion (parameter layout shifted); starting with "
                     "fresh optimizer moments.\n";
      }
    } else if (!optim_ckpt.empty() && std::filesystem::exists(optim_ckpt)) {
      optimizer.Load(optim_ckpt, did_categorical_transition ||
                                     did_future_readout_transition ||
                                     did_opponent_belief_transition);
    }
  }

  const int threads = std::max(1, absl::GetFlag(FLAGS_threads));
  const int eval_batch_size = std::max(1, absl::GetFlag(FLAGS_eval_batch_size));
  const bool rollout_amp = absl::GetFlag(FLAGS_rollout_amp);
  const bool allow_tf32 = absl::GetFlag(FLAGS_allow_tf32);
  const bool ftt_fp8_rollout = absl::GetFlag(FLAGS_ftt_fp8_rollout);

  auto rollout_actor =
      std::make_shared<open_spiel::dune_ftt::DuneFttActorImpl>(ftt_cfg);
  rollout_actor->to(device);
  rollout_actor->CopyParametersFrom(*actor);

  const int learner_max_slots = (mode == "distill") ? 1 : (threads * 4);
  auto learner_eval =
      std::make_shared<open_spiel::dune_ftt::DuneFttBatchedEvaluator>(
          rollout_actor, ftt_cfg, device, /*max_slots=*/learner_max_slots,
          eval_batch_size, /*timeout_ms=*/2, rollout_amp, allow_tf32,
          /*enable_cuda_graphs=*/true, ftt_fp8_rollout);

  // Shared mutex for frozen MLP BatchedEvaluator instances (must outlive them).
  std::shared_mutex mlp_sync_mutex;

  // Optional frozen MLP or FTT teacher for mode=distill.
  std::shared_ptr<open_spiel::IGameEvaluator> teacher_eval;
  std::shared_ptr<open_spiel::dune_ftt::DuneFttBatchedEvaluator>
      teacher_ftt_eval;
  if (mode == "distill") {
    const std::string teacher_mlp_ckpt = absl::GetFlag(FLAGS_teacher_mlp_ckpt);
    const std::string teacher_ftt_ckpt = absl::GetFlag(FLAGS_teacher_ftt_ckpt);
    if (!teacher_mlp_ckpt.empty() && !teacher_ftt_ckpt.empty()) {
      std::cerr << "Fatal: --teacher_mlp_ckpt and --teacher_ftt_ckpt are "
                   "mutually exclusive.\n";
      return 1;
    }
    if (teacher_mlp_ckpt.empty() && teacher_ftt_ckpt.empty()) {
      std::cerr << "Fatal: --teacher_mlp_ckpt or --teacher_ftt_ckpt is "
                   "required when --mode=distill.\n";
      return 1;
    }
    if (!teacher_ftt_ckpt.empty()) {
      std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl> teacher_actor;
      open_spiel::dune_ftt::FttConfig teacher_cfg;
      open_spiel::dune_ftt::LoadFttCheckpoint(
          teacher_ftt_ckpt, &teacher_actor, nullptr, nullptr, &teacher_cfg,
          device);
      teacher_actor->eval();
      for (auto& p : teacher_actor->parameters()) {
        p.set_requires_grad(false);
      }
      teacher_ftt_eval =
          std::make_shared<open_spiel::dune_ftt::DuneFttBatchedEvaluator>(
              teacher_actor, teacher_cfg, device, /*max_slots=*/threads * 4,
              eval_batch_size, /*timeout_ms=*/2, rollout_amp, allow_tf32,
              /*enable_cuda_graphs=*/true, ftt_fp8_rollout);
    } else {
      teacher_eval = LoadFrozenMlpEvaluator(
          teacher_mlp_ckpt, absl::GetFlag(FLAGS_teacher_mlp_hidden_dim),
          absl::GetFlag(FLAGS_teacher_mlp_blocks), action_dim, eval_batch_size,
          rollout_amp, allow_tf32, device, &mlp_sync_mutex);
    }
  }

  // Optional frozen opponent pool (FTT or MLP).
  std::vector<std::shared_ptr<open_spiel::dune_ftt::DuneFttBatchedEvaluator>>
      pool_ftt_evals;
  std::vector<std::shared_ptr<open_spiel::IGameEvaluator>> pool_mlp_evals;
  const std::string pool_csv = absl::GetFlag(FLAGS_training_opponent_pool);
  const std::string pool_type = absl::GetFlag(FLAGS_pool_type);
  if (!pool_csv.empty() && absl::GetFlag(FLAGS_pool_game_fraction) > 0.0 &&
      absl::GetFlag(FLAGS_pool_opponents_per_game) > 0) {
    for (absl::string_view sv : absl::StrSplit(pool_csv, ',', absl::SkipEmpty())) {
      const std::string opp_path(sv);
      if (pool_type == "ftt") {
        std::shared_ptr<open_spiel::dune_ftt::DuneFttBatchedEvaluator> opp_eval;
        std::shared_ptr<open_spiel::dune_ftt::DuneFttActorImpl> opp_actor;
        open_spiel::dune_ftt::FttConfig opp_cfg;
        open_spiel::dune_ftt::LoadFttCheckpoint(
            opp_path, &opp_actor, nullptr, nullptr, &opp_cfg, device);
        opp_actor->eval();
        for (auto& p : opp_actor->parameters()) {
          p.set_requires_grad(false);
        }
        const int pool_k =
            std::clamp(absl::GetFlag(FLAGS_pool_opponents_per_game), 1, 3);
        opp_eval =
            std::make_shared<open_spiel::dune_ftt::DuneFttBatchedEvaluator>(
                opp_actor, opp_cfg, device, /*max_slots=*/threads * pool_k,
                eval_batch_size, /*timeout_ms=*/2, rollout_amp, allow_tf32,
                /*enable_cuda_graphs=*/true, ftt_fp8_rollout);
        pool_ftt_evals.push_back(std::move(opp_eval));
      } else {
        pool_mlp_evals.push_back(LoadFrozenMlpEvaluator(
            opp_path, absl::GetFlag(FLAGS_teacher_mlp_hidden_dim),
            absl::GetFlag(FLAGS_teacher_mlp_blocks), action_dim, eval_batch_size,
            rollout_amp, allow_tf32, device, &mlp_sync_mutex));
      }
    }
  }

  const std::string config_fingerprint = ComputeConfigFingerprint(
      ftt_cfg, new_block_lr, parsed_new_block_indices);
  const std::string run_prefix = absl::GetFlag(FLAGS_run_prefix);
  const bool run_diagnostics_only = absl::GetFlag(FLAGS_run_diagnostics_only);
  const int target_end_update = absl::GetFlag(FLAGS_target_end_update);
  const int loop_end_update =
      run_diagnostics_only ? start_update : target_end_update;
  const int ckpt_interval = absl::GetFlag(FLAGS_checkpoint_interval);

  int last_completed_update = start_update - 1;
  bool saved_last_checkpoint = false;
  open_spiel::dune_ftt::FttRestartPool restart_pool(
      static_cast<size_t>(std::max(0, absl::GetFlag(FLAGS_restart_pool_capacity))));

  for (int update = start_update; update <= loop_end_update; ++update) {
    if (CheckStopRequested(run_prefix)) {
      std::cout << "[dune_ftt_train] Stop requested before update " << update
                << ".\n"
                << std::flush;
      break;
    }

    learner_eval->RefreshWeights(*actor);

    open_spiel::dune_ftt::FttRolloutConfig rcfg;
    rcfg.mode = mode;
    rcfg.rollout_games = absl::GetFlag(FLAGS_rollout_games);
    rcfg.threads = threads;
    rcfg.master_seed = master_seed;
    rcfg.start_episode_id = next_episode_id;
    rcfg.seed_scheme_version = absl::GetFlag(FLAGS_seed_scheme_version);
    rcfg.gamma = absl::GetFlag(FLAGS_gamma);
    rcfg.logit_cap = ftt_cfg.logit_cap;
    rcfg.random_leader_draft = absl::GetFlag(FLAGS_random_leader_draft);
    rcfg.purchase_exploration = absl::GetFlag(FLAGS_purchase_exploration);
    rcfg.purchase_exploration_prob = purchase_exp_prob;
    rcfg.deterministic_eval = false;
    rcfg.terminal_reward_mode = absl::GetFlag(FLAGS_terminal_reward_mode);
    rcfg.reward_scale = absl::GetFlag(FLAGS_reward_scale);
    rcfg.specimen_exchange_penalty =
        absl::GetFlag(FLAGS_specimen_exchange_penalty);
    rcfg.family_atomics_penalty = absl::GetFlag(FLAGS_family_atomics_penalty);
    rcfg.plot_intrigue_penalty = absl::GetFlag(FLAGS_plot_intrigue_penalty);
    rcfg.plot_intrigue_exemption_threshold =
        absl::GetFlag(FLAGS_plot_intrigue_exemption_threshold);
    rcfg.allow_shaping = absl::GetFlag(FLAGS_allow_shaping);
    rcfg.reward_lambda = ComputeRewardLambdaLocal(
        total_env_steps, absl::GetFlag(FLAGS_shaping_decay_env_steps));
    rcfg.pool_game_fraction = absl::GetFlag(FLAGS_pool_game_fraction);
    rcfg.pool_opponents_per_game = absl::GetFlag(FLAGS_pool_opponents_per_game);
    rcfg.pool_type = pool_type;
    rcfg.extract_privileged_overlay =
        (critic != nullptr) ||
        (opp_belief_coef > 0.0 && ftt_cfg.opponent_belief_dim > 0);
    rcfg.restart_game_fraction = absl::GetFlag(FLAGS_restart_game_fraction);
    rcfg.restart_min_round = absl::GetFlag(FLAGS_restart_min_round);
    rcfg.restart_max_round = absl::GetFlag(FLAGS_restart_max_round);
    rcfg.restart_pool_capacity = absl::GetFlag(FLAGS_restart_pool_capacity);

    const auto t_collect0 = std::chrono::steady_clock::now();
    open_spiel::dune_ftt::FttRolloutSummary rollout =
        open_spiel::dune_ftt::CollectFttRollouts(
            *game, rcfg, learner_eval, pool_ftt_evals, pool_mlp_evals,
            teacher_eval, teacher_ftt_eval,
            (rcfg.restart_game_fraction > 0.0) ? &restart_pool : nullptr);
    const auto t_collect1 = std::chrono::steady_clock::now();
    const double collect_s =
        std::chrono::duration<double>(t_collect1 - t_collect0).count();

    next_episode_id = rollout.next_episode_id;
    total_env_steps += rollout.total_env_steps;

    open_spiel::dune_ftt::FttUpdateConfig ucfg;
    ucfg.mode = mode;
    ucfg.seq_chunk_len = absl::GetFlag(FLAGS_seq_chunk_len);
    ucfg.microbatch_seqs = absl::GetFlag(FLAGS_microbatch_seqs);
    ucfg.epochs = absl::GetFlag(FLAGS_epochs);
    ucfg.grad_accum_steps = std::max(1, absl::GetFlag(FLAGS_grad_accum_steps));
    ucfg.gamma = absl::GetFlag(FLAGS_gamma);
    ucfg.gae_lambda = absl::GetFlag(FLAGS_gae_lambda);
    ucfg.two_timescale_gae = absl::GetFlag(FLAGS_two_timescale_gae);
    ucfg.decoupled_critic_mc_target =
        absl::GetFlag(FLAGS_decoupled_critic_mc_target);
    ucfg.entropy_coef = absl::GetFlag(FLAGS_entropy_coef);
    ucfg.reverse_kl_coef = absl::GetFlag(FLAGS_reverse_kl_coef);
    ucfg.ema_magnet_kl_coef = absl::GetFlag(FLAGS_ema_magnet_kl_coef);
    ucfg.target_kl = absl::GetFlag(FLAGS_target_kl);
    ucfg.grad_clip_norm = absl::GetFlag(FLAGS_grad_clip_norm);
    ucfg.schedule_t = absl::GetFlag(FLAGS_schedule_t);
    ucfg.enable_ema_tracking = absl::GetFlag(FLAGS_enable_ema_tracking);
    ucfg.ema_decay = absl::GetFlag(FLAGS_ema_decay);
    ucfg.train_amp = absl::GetFlag(FLAGS_train_amp);
    ucfg.trim_padded_chunks = absl::GetFlag(FLAGS_trim_padded_chunks);
    ucfg.ftt_fp8_ema = absl::GetFlag(FLAGS_ftt_fp8_ema);
    ucfg.use_privileged_critic = ftt_cfg.use_privileged_critic;
    ucfg.phase_stratified_advantage_norm =
        absl::GetFlag(FLAGS_phase_stratified_advantage_norm);
    ucfg.acpo_surrogate_clip_neg =
        absl::GetFlag(FLAGS_acpo_surrogate_clip_neg);
    ucfg.acpo_surrogate_clip_pos =
        absl::GetFlag(FLAGS_acpo_surrogate_clip_pos);
    ucfg.value_coef = value_coef;
    ucfg.categorical_value_bins =
        static_cast<int>(ftt_cfg.categorical_value_bins);
    ucfg.categorical_value_min =
        static_cast<double>(ftt_cfg.categorical_value_min);
    ucfg.categorical_value_max =
        static_cast<double>(ftt_cfg.categorical_value_max);
    ucfg.categorical_value_sigma_ratio = cat_sigma_ratio;
    ucfg.future_readout_coef = aux_coef;
    ucfg.opponent_belief_coef = opp_belief_coef;
    ucfg.wsd_cooldown_start_update =
        absl::GetFlag(FLAGS_wsd_cooldown_start_update);
    ucfg.wsd_cooldown_end_update =
        absl::GetFlag(FLAGS_wsd_cooldown_end_update);
    ucfg.wsd_min_lr_scale = wsd_min_lr;
    ucfg.entropy_coef_final = absl::GetFlag(FLAGS_entropy_coef_final);
    ucfg.entropy_anneal_start_update =
        absl::GetFlag(FLAGS_entropy_anneal_start_update);
    ucfg.entropy_anneal_end_update =
        absl::GetFlag(FLAGS_entropy_anneal_end_update);
    ucfg.global_update = update;
    ucfg.seed = master_seed;

    if (run_diagnostics_only) {
      const auto t_diag0 = std::chrono::steady_clock::now();
      const open_spiel::dune_ftt::FttPreUpdateDiagnostics diag =
          open_spiel::dune_ftt::ComputeFttPreUpdateDiagnostics(
              rollout.trajectories, ucfg, actor, device,
              diag_grad_microbatches);
      const auto t_diag1 = std::chrono::steady_clock::now();
      const double diag_s =
          std::chrono::duration<double>(t_diag1 - t_diag0).count();

      open_spiel::json::Object diag_obj;
      diag_obj["global_update"] = static_cast<int64_t>(update);
      diag_obj["games"] = static_cast<int64_t>(rollout.games_completed);
      diag_obj["learner_steps"] =
          static_cast<int64_t>(rollout.total_learner_steps);
      diag_obj["collect_seconds"] = collect_s;
      diag_obj["diag_seconds"] = diag_s;
      diag_obj["onpolicy_nontrivial_steps"] = diag.onpolicy_nontrivial_steps;
      diag_obj["epoch0_approx_kl"] = diag.epoch0_approx_kl;
      diag_obj["epoch0_max_abs_log_ratio"] = diag.epoch0_max_abs_log_ratio;
      diag_obj["entropy_q75_threshold"] = diag.entropy_q75_threshold;
      diag_obj["pos_adv_steps"] = diag.pos_adv_steps;
      diag_obj["pos_adv_clip_hi"] = diag.pos_adv_clip_hi;
      diag_obj["pos_adv_clip_lo"] = diag.pos_adv_clip_lo;
      diag_obj["neg_adv_steps"] = diag.neg_adv_steps;
      diag_obj["neg_adv_clip_hi"] = diag.neg_adv_clip_hi;
      diag_obj["neg_adv_clip_lo"] = diag.neg_adv_clip_lo;
      diag_obj["q4_pos_adv_steps"] = diag.q4_pos_adv_steps;
      diag_obj["q4_pos_adv_clip_hi"] = diag.q4_pos_adv_clip_hi;
      diag_obj["q4_pos_adv_clip_lo"] = diag.q4_pos_adv_clip_lo;
      diag_obj["q4_neg_adv_steps"] = diag.q4_neg_adv_steps;
      diag_obj["q4_neg_adv_clip_hi"] = diag.q4_neg_adv_clip_hi;
      diag_obj["q4_neg_adv_clip_lo"] = diag.q4_neg_adv_clip_lo;
      diag_obj["grad_microbatches_used"] = diag.grad_microbatches_used;
      diag_obj["trunk_grad_norm_policy"] = diag.trunk_grad_norm_policy;
      diag_obj["trunk_grad_norm_value"] = diag.trunk_grad_norm_value;
      diag_obj["trunk_grad_norm_future"] = diag.trunk_grad_norm_future;
      diag_obj["trunk_grad_norm_belief"] = diag.trunk_grad_norm_belief;
      diag_obj["ratio_value_to_policy"] = diag.ratio_value_to_policy;
      diag_obj["ratio_future_to_policy"] = diag.ratio_future_to_policy;
      diag_obj["ratio_belief_to_policy"] = diag.ratio_belief_to_policy;
      diag_obj["cos_value_policy"] = diag.cos_value_policy;
      diag_obj["cos_future_policy"] = diag.cos_future_policy;
      diag_obj["cos_belief_policy"] = diag.cos_belief_policy;
      diag_obj["policy_head_grad_norm"] = diag.policy_head_grad_norm;
      diag_obj["value_head_grad_norm"] = diag.value_head_grad_norm;
      diag_obj["policy_head_param_norm"] = diag.policy_head_param_norm;
      diag_obj["value_head_param_norm"] = diag.value_head_param_norm;

      std::cout << "[PreUpdateDiag] "
                << open_spiel::json::ToString(diag_obj, /*wrap=*/false)
                << "\n"
                << std::flush;
      break;
    }

    const auto t_train0 = std::chrono::steady_clock::now();
    open_spiel::dune_ftt::FttUpdateStats stats =
        open_spiel::dune_ftt::RunFttUpdate(rollout.trajectories, ucfg, actor,
                                           ema_actor, critic, optimizer, device);
    const auto t_train1 = std::chrono::steady_clock::now();
    const double train_s =
        std::chrono::duration<double>(t_train1 - t_train0).count();

    if (ema_actor != nullptr) {
      ++ema_updates_absorbed;
    }
    last_completed_update = update;

    std::cout << absl::StrFormat(
                     "Update %d/%d | Games: %d | Steps: %llu | "
                     "Collect: %.2fs | Train: %.2fs | AvgRound: %.2f | "
                     "MeanRet: %.4f | Loss: %.6f | PolicyLoss: %.6f | "
                     "ValueLoss: %.6f | QLoss: %.6f | ExplVar: %.4f | "
                     "Entropy: %.4f | ReverseKL: %.6f | MagnetKL: %.6f | "
                     "mean(V-G_MC)=%.5f | GradNorm: %.4f | LrScale: %.5f%s%s%s\n",
                     update, target_end_update, rollout.games_completed,
                     static_cast<unsigned long long>(rollout.total_learner_steps),
                     collect_s, train_s, rollout.avg_ending_round,
                     rollout.mean_episode_return, stats.loss, stats.policy_loss,
                     stats.value_loss, stats.q_loss, stats.expl_var,
                     stats.entropy, stats.reverse_kl, stats.magnet_kl,
                     stats.mean_v_minus_g, stats.grad_norm, stats.lr_scale,
                     ucfg.future_readout_coef > 0.0
                         ? absl::StrFormat(" | AuxLoss: %.6f", stats.aux_loss)
                         : std::string(),
                     (ucfg.opponent_belief_coef > 0.0
                          ? absl::StrFormat(" | BeliefLoss: %.6f",
                                            stats.opponent_belief_loss)
                          : std::string()) +
                         (rcfg.restart_game_fraction > 0.0
                              ? absl::StrFormat(" | restarts=%d pool=%zu",
                                                rollout.restart_games_completed,
                                                restart_pool.Size())
                              : std::string()),
                     stats.early_stopped ? " | early-stop" : "")
              << std::flush;

    AppendDiagnosticsCsv(absl::GetFlag(FLAGS_diagnostics_path), update, rollout,
                         stats, collect_s, train_s);

    const bool stop_now = CheckStopRequested(run_prefix);
    const bool is_interval =
        (ckpt_interval > 0 && (update % ckpt_interval == 0));
    const bool is_end = (update == target_end_update);

    saved_last_checkpoint = false;
    if (is_interval || is_end || stop_now) {
      SaveFttTrainingBundle(
          run_prefix, absl::StrFormat("_update_%d", update), update,
          target_end_update, total_env_steps, next_episode_id,
          ema_updates_absorbed, config_fingerprint, ftt_cfg, new_block_lr,
          parsed_new_block_indices, actor, ema_actor, critic, optimizer);
      saved_last_checkpoint = true;
    }

    if (stop_now) {
      std::cout << "[dune_ftt_train] Paused cleanly after update " << update
                << ".\n"
                << std::flush;
      break;
    }
  }

  if (absl::GetFlag(FLAGS_save_final_checkpoint) &&
      last_completed_update >= start_update) {
    if (!saved_last_checkpoint) {
      SaveFttTrainingBundle(
          run_prefix, absl::StrFormat("_update_%d", last_completed_update),
          last_completed_update, target_end_update, total_env_steps,
          next_episode_id, ema_updates_absorbed, config_fingerprint, ftt_cfg,
          new_block_lr, parsed_new_block_indices, actor, ema_actor, critic,
          optimizer);
    }
    SaveFttTrainingBundle(
        run_prefix, "_final", last_completed_update, target_end_update,
        total_env_steps, next_episode_id, ema_updates_absorbed,
        config_fingerprint, ftt_cfg, new_block_lr, parsed_new_block_indices,
        actor, ema_actor, critic, optimizer);
  }

  learner_eval->Shutdown();
  for (auto& pe : pool_ftt_evals) {
    if (pe) pe->Shutdown();
  }
  if (teacher_ftt_eval) {
    teacher_ftt_eval->Shutdown();
  }
  teacher_ftt_eval.reset();
  teacher_eval.reset();
  pool_mlp_evals.clear();

  return 0;
}
