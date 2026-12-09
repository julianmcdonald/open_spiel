#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_UPDATE_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_UPDATE_H_

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/examples/dune_ftt_optimizer.h"
#include "open_spiel/examples/dune_ftt_train_sim.h"

namespace open_spiel {
namespace dune_ftt {

struct FttAdvantageTargets {
  std::vector<float> adv_actor;
  std::vector<float> ret_critic;
  std::vector<float> mc_return;
};

FttAdvantageTargets ComputeTrajectoryGae(
    const std::vector<float>& rewards,
    const std::vector<float>& values,
    const std::vector<int>& round_numbers,
    float gamma,
    float gae_lambda,
    bool two_timescale_gae,
    bool decoupled_critic_mc_target);

struct VrpoExpectedSarsaResult {
  torch::Tensor q_targets;
  torch::Tensor adv_vrpo;
  torch::Tensor v_expected;
};

VrpoExpectedSarsaResult ComputeVrpoExpectedSarsa(
    const torch::Tensor& q_priv_packed,
    const torch::Tensor& actor_logits_packed,
    const torch::Tensor& row_idx,
    const std::vector<int64_t>& row_offsets,
    const torch::Tensor& chosen_cand_offset,
    const torch::Tensor& rewards,
    const torch::Tensor& dones,
    float gamma);

struct FttUpdateConfig {
  std::string mode = "vrpo";
  int seq_chunk_len = 32;
  int microbatch_seqs = 16;
  int epochs = 4;
  int grad_accum_steps = 1;
  double gamma = 1.0;
  double gae_lambda = 1.0;
  bool two_timescale_gae = true;
  bool decoupled_critic_mc_target = false;
  double ppo_clip_eps = 0.2;
  double value_coef = 0.5;
  double q_coef = 0.5;
  double entropy_coef = 0.01;
  double reverse_kl_coef = 0.05;
  double ema_magnet_kl_coef = 0.0;
  double target_kl = 0.02;
  double grad_clip_norm = 0.5;
  int64_t schedule_t = 1000;
  bool enable_ema_tracking = true;
  double ema_decay = 0.9930924954370359;  // 100-update half-life: pow(0.5, 1/100).
  bool train_amp = true;
  bool trim_padded_chunks = true;
  bool ftt_fp8_ema = false;
  bool use_privileged_critic = true;
  bool phase_stratified_advantage_norm = false;
  double acpo_surrogate_clip_neg = 0.0;
  double acpo_surrogate_clip_pos = 0.0;
  int categorical_value_bins = 0;
  double categorical_value_min = -1.0;
  double categorical_value_max = 1.0;
  double categorical_value_sigma_ratio = 0.75;
  double future_readout_coef = 0.0;
  double opponent_belief_coef = 0.0;
  int64_t wsd_cooldown_start_update = 0;
  int64_t wsd_cooldown_end_update = 0;
  double wsd_min_lr_scale = 0.1;
  double entropy_coef_final = -1.0;
  int64_t entropy_anneal_start_update = 0;
  int64_t entropy_anneal_end_update = 0;
  int64_t global_update = 1;
  uint64_t seed = 11;
};

struct FttUpdateStats {
  double loss = 0.0;
  double policy_loss = 0.0;
  double value_loss = 0.0;
  double q_loss = 0.0;
  double aux_loss = 0.0;
  double opponent_belief_loss = 0.0;
  double expl_var = 0.0;
  double entropy = 0.0;
  double approx_kl = 0.0;
  double reverse_kl = 0.0;
  double magnet_kl = 0.0;
  double mean_v_minus_g = 0.0;
  double grad_norm = 0.0;
  double lr_scale = 1.0;
  double effective_entropy_coef = 0.0;
  bool early_stopped = false;
  int64_t valid_steps = 0;
  int64_t num_sequences = 0;
  int64_t epochs_run = 0;
  int64_t minibatches_run = 0;
};

struct FttPreUpdateDiagnostics {
  // Epoch-0 collector-vs-learner parity (over !off_policy && nontrivial steps).
  int64_t onpolicy_nontrivial_steps = 0;
  double epoch0_approx_kl = 0.0;
  double epoch0_max_abs_log_ratio = 0.0;
  double entropy_q75_threshold = 0.0;
  int64_t pos_adv_steps = 0;
  int64_t pos_adv_clip_hi = 0;
  int64_t pos_adv_clip_lo = 0;
  int64_t neg_adv_steps = 0;
  int64_t neg_adv_clip_hi = 0;
  int64_t neg_adv_clip_lo = 0;
  int64_t q4_pos_adv_steps = 0;
  int64_t q4_pos_adv_clip_hi = 0;
  int64_t q4_pos_adv_clip_lo = 0;
  int64_t q4_neg_adv_steps = 0;
  int64_t q4_neg_adv_clip_hi = 0;
  int64_t q4_neg_adv_clip_lo = 0;

  // Shared-trunk gradient interference & head norms (mean-per-microbatch).
  int64_t grad_microbatches_used = 0;
  double trunk_grad_norm_policy = 0.0;
  double trunk_grad_norm_value = 0.0;
  double trunk_grad_norm_future = 0.0;
  double trunk_grad_norm_belief = 0.0;
  double ratio_value_to_policy = 0.0;
  double ratio_future_to_policy = 0.0;
  double ratio_belief_to_policy = 0.0;
  double cos_value_policy = 0.0;
  double cos_future_policy = 0.0;
  double cos_belief_policy = 0.0;
  double policy_head_grad_norm = 0.0;
  double value_head_grad_norm = 0.0;
  double policy_head_param_norm = 0.0;
  double value_head_param_norm = 0.0;
};

FttUpdateStats RunFttUpdate(
    const std::vector<FttEpisodeSeatTrajectory>& trajectories,
    const FttUpdateConfig& cfg,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    DuneMuonAdamW& optimizer,
    torch::Device device);

FttPreUpdateDiagnostics ComputeFttPreUpdateDiagnostics(
    const std::vector<FttEpisodeSeatTrajectory>& trajectories,
    const FttUpdateConfig& cfg,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    torch::Device device,
    int max_grad_microbatches = 8);

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_TRAIN_UPDATE_H_
