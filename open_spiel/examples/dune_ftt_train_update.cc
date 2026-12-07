#include "open_spiel/examples/dune_ftt_train_update.h"

#include <ATen/autocast_mode.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_hl_gauss.h"
#include "open_spiel/examples/dune_network_helpers.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

torch::Tensor EnsureCpuStaging(torch::Tensor* buf,
                               int64_t needed,
                               torch::ScalarType dtype,
                               bool want_pinned) {
  const int64_t alloc_needed = std::max<int64_t>(1, needed);
  auto opts = torch::TensorOptions()
                  .dtype(dtype)
                  .device(torch::kCPU)
                  .pinned_memory(want_pinned);
  if (buf == nullptr) {
    return torch::empty({alloc_needed}, opts).narrow(0, 0, needed);
  }
  if (!buf->defined() || buf->numel() < alloc_needed ||
      buf->scalar_type() != dtype ||
      (want_pinned && !buf->is_pinned())) {
    const int64_t cap = buf->defined()
                            ? std::max<int64_t>(alloc_needed, buf->numel() * 2)
                            : alloc_needed;
    *buf = torch::empty({cap}, opts);
  }
  return buf->narrow(0, 0, needed);
}

struct RaggedLayoutScratch {
  torch::Tensor valid_cpu;
  torch::Tensor softmax_cpu;
  torch::Tensor has_cands_cpu;
  torch::Tensor col_cpu;
  torch::Tensor flat_cpu;
  bool pinned = false;
};

struct ScalarBatchStaging {
  torch::Tensor f32_cpu;
  torch::Tensor i64_cpu;
  torch::Tensor active_rows_cpu;
  torch::Tensor active_cand_row_idx_cpu;
  torch::Tensor teacher_probs_cpu;
  bool pinned = false;
};

struct RaggedCandidateLayout {
  int64_t n = 0;
  int64_t m = 0;
  int64_t max_k = 1;
  torch::Tensor valid_mask;     // [N, max_k] bool
  torch::Tensor softmax_mask;   // [N, max_k] bool (col 0 true if row has 0 cands)
  torch::Tensor row_has_cands;  // [N] float32 (1.0 if row has >=1 cand, else 0.0)
  torch::Tensor flat_idx;       // [M] int64 (row * max_k + col)
  torch::Tensor col_idx;        // [M] int64
};

RaggedCandidateLayout BuildRaggedLayout(
    const torch::Tensor& row_idx,
    const std::vector<int64_t>& row_offsets,
    torch::Device device,
    RaggedLayoutScratch* scratch_opt = nullptr,
    bool non_blocking = false) {
  RaggedCandidateLayout layout;
  layout.n = row_offsets.empty()
                 ? 0
                 : static_cast<int64_t>(row_offsets.size()) - 1;
  if (layout.n <= 0) {
    return layout;
  }
  layout.m = row_offsets.back();
  int64_t max_k = 1;
  for (int64_t r = 0; r < layout.n; ++r) {
    max_k = std::max(max_k, row_offsets[r + 1] - row_offsets[r]);
  }
  layout.max_k = max_k;

  const bool use_pinned = (scratch_opt != nullptr) && device.is_cuda();
  if (scratch_opt != nullptr) {
    scratch_opt->pinned = use_pinned;
  }
  const bool async_h2d = non_blocking && device.is_cuda();

  torch::Tensor valid_cpu;
  torch::Tensor softmax_cpu;
  torch::Tensor has_cands_cpu;
  torch::Tensor col_cpu;
  torch::Tensor flat_cpu;

  if (scratch_opt != nullptr) {
    valid_cpu = EnsureCpuStaging(&scratch_opt->valid_cpu, layout.n * max_k,
                                 torch::kBool, use_pinned)
                    .view({layout.n, max_k});
    softmax_cpu = EnsureCpuStaging(&scratch_opt->softmax_cpu, layout.n * max_k,
                                   torch::kBool, use_pinned)
                      .view({layout.n, max_k});
    has_cands_cpu = EnsureCpuStaging(&scratch_opt->has_cands_cpu, layout.n,
                                     torch::kFloat32, use_pinned);
    if (layout.m > 0) {
      col_cpu = EnsureCpuStaging(&scratch_opt->col_cpu, layout.m,
                                 torch::kInt64, use_pinned);
      flat_cpu = EnsureCpuStaging(&scratch_opt->flat_cpu, layout.m,
                                  torch::kInt64, use_pinned);
    } else {
      col_cpu = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64));
      flat_cpu = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64));
    }
    std::memset(valid_cpu.data_ptr<bool>(), 0,
                static_cast<size_t>(layout.n * max_k) * sizeof(bool));
    std::memset(softmax_cpu.data_ptr<bool>(), 0,
                static_cast<size_t>(layout.n * max_k) * sizeof(bool));
  } else {
    auto bool_opts =
        torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU);
    auto f32_opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto i64_opts =
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    valid_cpu = torch::zeros({layout.n, max_k}, bool_opts);
    softmax_cpu = torch::zeros({layout.n, max_k}, bool_opts);
    has_cands_cpu = torch::zeros({layout.n}, f32_opts);
    col_cpu = torch::empty({layout.m}, i64_opts);
    flat_cpu = torch::empty({layout.m}, i64_opts);
  }

  bool* valid_ptr = valid_cpu.data_ptr<bool>();
  bool* sm_ptr = softmax_cpu.data_ptr<bool>();
  float* has_ptr = has_cands_cpu.data_ptr<float>();
  int64_t* col_ptr = layout.m > 0 ? col_cpu.data_ptr<int64_t>() : nullptr;
  int64_t* flat_ptr = layout.m > 0 ? flat_cpu.data_ptr<int64_t>() : nullptr;

  for (int64_t r = 0; r < layout.n; ++r) {
    const int64_t beg = row_offsets[r];
    const int64_t end = row_offsets[r + 1];
    const int64_t cnt = end - beg;
    if (cnt > 0) {
      has_ptr[r] = 1.0f;
      for (int64_t k = 0; k < cnt; ++k) {
        valid_ptr[r * max_k + k] = true;
        sm_ptr[r * max_k + k] = true;
        col_ptr[beg + k] = k;
        flat_ptr[beg + k] = r * max_k + k;
      }
    } else {
      has_ptr[r] = 0.0f;
      // Enable col 0 in softmax_mask for empty rows to prevent softmax(-inf) NaNs.
      sm_ptr[r * max_k] = true;
    }
  }

  (void)row_idx;
  layout.valid_mask = valid_cpu.to(device, /*non_blocking=*/async_h2d);
  layout.softmax_mask = softmax_cpu.to(device, /*non_blocking=*/async_h2d);
  layout.row_has_cands = has_cands_cpu.to(device, /*non_blocking=*/async_h2d);
  layout.col_idx = col_cpu.to(device, /*non_blocking=*/async_h2d);
  layout.flat_idx = flat_cpu.to(device, /*non_blocking=*/async_h2d);
  return layout;
}

torch::Tensor ScatterPackedToGrid(const torch::Tensor& packed,
                                  const RaggedCandidateLayout& layout,
                                  const torch::Tensor& mask_to_keep,
                                  float pad_value) {
  torch::Tensor vals = packed.to(torch::kFloat32);
  torch::Tensor flat =
      torch::zeros({layout.n * layout.max_k}, vals.options());
  if (layout.m > 0) {
    flat = flat.index_add(0, layout.flat_idx, vals);
  }
  torch::Tensor grid = flat.view({layout.n, layout.max_k});
  return grid.masked_fill(~mask_to_keep, pad_value);
}

struct SequenceChunk {
  int64_t traj_idx = 0;
  int64_t start_step = 0;
  int64_t valid_len = 0;
  int64_t total_in_chunk = 0;
  std::vector<const FttStepInput*> step_ptrs;
  std::vector<const FttPrivilegedOverlay*> priv_ptrs;
  std::vector<const dune_semantic::CandidateActionData*> cand_ptrs;
  std::vector<std::vector<int64_t>> field_indices;
  std::vector<int64_t> episode_ids;
  std::vector<int64_t> chosen_cand_idx;
  std::vector<float> behavior_log_prob;
  std::vector<float> reward;
  std::vector<float> done_for_sarsa;
  std::vector<float> valid_mask;
  std::vector<float> nontrivial_mask;
  std::vector<float> off_policy_mask;
  std::vector<float> adv_actor;
  std::vector<float> ret_critic;
  std::vector<float> mc_return;
  std::vector<float> v_priv_next_boundary;
  std::vector<bool> is_chunk_tail_nonterminal;
  std::vector<std::vector<float>> teacher_probs;
  std::vector<float> teacher_value;
  std::vector<std::array<float, 5>> future_targets;
};

int64_t BucketTrimmedChunkLen(int64_t max_total_in_mb, int64_t L_max) {
  if (max_total_in_mb <= 0) {
    return 1;
  }
  const int64_t rounded = ((max_total_in_mb + 15) / 16) * 16;
  return std::min<int64_t>(L_max, std::max<int64_t>(max_total_in_mb, rounded));
}

struct ChunkDummyData {
  FttStepInput step{};
  FttPrivilegedOverlay priv{};
  dune_semantic::CandidateActionData cands{};
  std::vector<int64_t> fidx{};
};

struct PreparedFttChunks {
  std::vector<SequenceChunk> chunks;
  int64_t valid_steps = 0;
  double mean_v_minus_g = 0.0;
  double expl_var = 0.0;
  int L = 0;
};

PreparedFttChunks PrepareFttRolloutChunks(
    const std::vector<FttEpisodeSeatTrajectory>& trajectories,
    const FttUpdateConfig& cfg,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    torch::Device device,
    torch::ScalarType mb_float_dtype,
    bool is_distill,
    bool use_critic,
    FttStagingBuffers* actor_staging,
    FttStagingBuffers* critic_staging,
    const ChunkDummyData& dummy) {
  PreparedFttChunks out;
  const int T = std::max(1, cfg.seq_chunk_len);

  std::vector<size_t> prefix_count(trajectories.size(), 0);
  bool any_context_prefix = false;
  for (size_t ti = 0; ti < trajectories.size(); ++ti) {
    const auto& steps = trajectories[ti].steps;
    size_t p_cnt = 0;
    while (p_cnt < steps.size() && steps[p_cnt].is_context_prefix) {
      ++p_cnt;
    }
    for (size_t k = p_cnt; k < steps.size(); ++k) {
      SPIEL_CHECK_FALSE(steps[k].is_context_prefix);
    }
    prefix_count[ti] = p_cnt;
    if (p_cnt > 0) {
      any_context_prefix = true;
    }
  }

  std::vector<std::vector<float>> traj_v_init(trajectories.size());
  std::vector<FttAdvantageTargets> traj_targets(trajectories.size());

  if (!is_distill && use_critic && critic != nullptr) {
    critic->eval();
    torch::NoGradGuard no_grad;
    size_t total_steps = 0;
    for (size_t ti = 0; ti < trajectories.size(); ++ti) {
      total_steps += trajectories[ti].steps.size() - prefix_count[ti];
    }
    std::vector<std::pair<size_t, size_t>> step_coords;
    std::vector<const FttStepInput*> all_s_ptrs;
    std::vector<const FttPrivilegedOverlay*> all_p_ptrs;
    step_coords.reserve(total_steps);
    all_s_ptrs.reserve(total_steps);
    all_p_ptrs.reserve(total_steps);
    for (size_t ti = 0; ti < trajectories.size(); ++ti) {
      const auto& steps = trajectories[ti].steps;
      traj_v_init[ti].resize(steps.size(), 0.0f);
      for (size_t k = prefix_count[ti]; k < steps.size(); ++k) {
        step_coords.emplace_back(ti, k);
        all_s_ptrs.push_back(&steps[k].step);
        all_p_ptrs.push_back(&steps[k].priv);
      }
    }

    constexpr size_t kPrePassBatch = 2048;
    std::vector<const FttStepInput*> batch_s_ptrs;
    std::vector<const FttPrivilegedOverlay*> batch_p_ptrs;
    batch_s_ptrs.reserve(kPrePassBatch);
    batch_p_ptrs.reserve(kPrePassBatch);

    for (size_t off = 0; off < all_s_ptrs.size(); off += kPrePassBatch) {
      const size_t cnt = std::min(kPrePassBatch, all_s_ptrs.size() - off);
      batch_s_ptrs.assign(all_s_ptrs.begin() + off,
                          all_s_ptrs.begin() + off + cnt);
      batch_p_ptrs.assign(all_p_ptrs.begin() + off,
                          all_p_ptrs.begin() + off + cnt);
      FttStepBatch sb = PackFttStepBatchToDevice(
          batch_s_ptrs, device, mb_float_dtype, actor_staging);
      FttPrivilegedBatch pb = PackFttPrivilegedBatchToDevice(
          batch_p_ptrs, device, mb_float_dtype, critic_staging);
      FttCriticOutput cout;
      {
        open_spiel::AutocastGuard autocast_guard(
            device.type(), cfg.train_amp && device.is_cuda(),
            /*clear_cache_on_exit=*/false);
        cout = critic->Forward(sb, pb, nullptr);
      }
      torch::Tensor v_cpu =
          cout.v_priv.to(torch::kCPU, torch::kFloat32).contiguous();
      const float* v_ptr = v_cpu.data_ptr<float>();
      for (size_t k = 0; k < cnt; ++k) {
        const auto [ti, step_k] = step_coords[off + k];
        traj_v_init[ti][step_k] = v_ptr[k];
      }
    }
  } else {
    for (size_t ti = 0; ti < trajectories.size(); ++ti) {
      const auto& steps = trajectories[ti].steps;
      traj_v_init[ti].resize(steps.size(), 0.0f);
      for (size_t k = prefix_count[ti]; k < steps.size(); ++k) {
        traj_v_init[ti][k] = steps[k].v_pub;
      }
    }
  }

  double sum_v_pub_minus_g = 0.0;
  std::vector<float> all_v_pub;
  std::vector<float> all_mc_ret;
  std::vector<std::vector<float>> traj_adv_norm(trajectories.size());
  std::vector<std::pair<size_t, size_t>> nontrivial_coords;

  for (size_t ti = 0; ti < trajectories.size(); ++ti) {
    const auto& steps = trajectories[ti].steps;
    const size_t p_cnt = prefix_count[ti];
    if (p_cnt >= steps.size()) continue;
    const size_t active_len = steps.size() - p_cnt;
    traj_adv_norm[ti].assign(steps.size(), 0.0f);
    std::vector<float> rewards(active_len);
    std::vector<float> v_init_active(active_len);
    std::vector<int> rounds(active_len);
    for (size_t a = 0; a < active_len; ++a) {
      const size_t k = p_cnt + a;
      rewards[a] = steps[k].reward;
      v_init_active[a] = traj_v_init[ti][k];
      rounds[a] = steps[k].round_number;
    }
    FttAdvantageTargets active_targets = ComputeTrajectoryGae(
        rewards, v_init_active, rounds, static_cast<float>(cfg.gamma),
        static_cast<float>(cfg.gae_lambda), cfg.two_timescale_gae,
        cfg.decoupled_critic_mc_target);

    traj_targets[ti].adv_actor.assign(steps.size(), 0.0f);
    traj_targets[ti].ret_critic.assign(steps.size(), 0.0f);
    traj_targets[ti].mc_return.assign(steps.size(), 0.0f);
    for (size_t a = 0; a < active_len; ++a) {
      const size_t k = p_cnt + a;
      traj_targets[ti].adv_actor[k] = active_targets.adv_actor[a];
      traj_targets[ti].ret_critic[k] = active_targets.ret_critic[a];
      traj_targets[ti].mc_return[k] = active_targets.mc_return[a];

      all_v_pub.push_back(steps[k].v_pub);
      all_mc_ret.push_back(traj_targets[ti].mc_return[k]);
      if (steps[k].cands.size() > 1) {
        nontrivial_coords.emplace_back(ti, k);
      }
      sum_v_pub_minus_g +=
          static_cast<double>(steps[k].v_pub - traj_targets[ti].mc_return[k]);
    }
  }

  out.valid_steps = static_cast<int64_t>(all_v_pub.size());
  if (out.valid_steps == 0) {
    return out;
  }

  out.mean_v_minus_g =
      sum_v_pub_minus_g / static_cast<double>(out.valid_steps);

  {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor ret_t = torch::tensor(all_mc_ret, opts);
    torch::Tensor v_t = torch::tensor(all_v_pub, opts);
    const double ret_var = ret_t.var(/*unbiased=*/false).item<double>();
    if (ret_var > 1e-12) {
      const double res_var =
          (ret_t - v_t).var(/*unbiased=*/false).item<double>();
      out.expl_var = 1.0 - res_var / ret_var;
    } else {
      out.expl_var = 0.0;
    }
  }

  if (!nontrivial_coords.empty()) {
    const double nt_count_d = static_cast<double>(nontrivial_coords.size());
    double global_sum = 0.0;
    for (const auto& [ti, k] : nontrivial_coords) {
      global_sum += static_cast<double>(traj_targets[ti].adv_actor[k]);
    }
    const double global_mean = global_sum / nt_count_d;
    double var_sum = 0.0;
    for (const auto& [ti, k] : nontrivial_coords) {
      const double d =
          static_cast<double>(traj_targets[ti].adv_actor[k]) - global_mean;
      var_sum += d * d;
    }
    const double global_std = std::sqrt(var_sum / nt_count_d);
    const double global_denom = global_std + 1e-8;

    if (cfg.phase_stratified_advantage_norm) {
      std::array<std::vector<std::pair<size_t, size_t>>, 7> strata;
      for (const auto& [ti, k] : nontrivial_coords) {
        int s = trajectories[ti].steps[k].decision_role;
        if (s < 0 || s >= 7) {
          s = 6;
        }
        strata[s].emplace_back(ti, k);
      }
      for (int s = 0; s < 7; ++s) {
        const auto& s_coords = strata[s];
        if (s_coords.empty()) continue;
        if (s_coords.size() >= 2) {
          const double s_cnt_d = static_cast<double>(s_coords.size());
          double s_sum = 0.0;
          for (const auto& [ti, k] : s_coords) {
            s_sum += static_cast<double>(traj_targets[ti].adv_actor[k]);
          }
          const double s_mean = s_sum / s_cnt_d;
          double s_sq_sum = 0.0;
          for (const auto& [ti, k] : s_coords) {
            const double d =
                static_cast<double>(traj_targets[ti].adv_actor[k]) - s_mean;
            s_sq_sum += d * d;
          }
          const double s_std = std::sqrt(s_sq_sum / s_cnt_d);
          if (s_std > 1e-8) {
            const double s_denom = s_std + 1e-8;
            for (const auto& [ti, k] : s_coords) {
              const double adv =
                  static_cast<double>(traj_targets[ti].adv_actor[k]);
              traj_adv_norm[ti][k] =
                  static_cast<float>((adv - s_mean) / s_denom);
            }
            continue;
          }
        }
        for (const auto& [ti, k] : s_coords) {
          const double adv =
              static_cast<double>(traj_targets[ti].adv_actor[k]);
          traj_adv_norm[ti][k] =
              static_cast<float>((adv - global_mean) / global_denom);
        }
      }
    } else {
      for (const auto& [ti, k] : nontrivial_coords) {
        const double adv = static_cast<double>(traj_targets[ti].adv_actor[k]);
        traj_adv_norm[ti][k] =
            static_cast<float>((adv - global_mean) / global_denom);
      }
    }
  }

  size_t max_traj_len = 0;
  for (const auto& traj : trajectories) {
    max_traj_len = std::max(max_traj_len, traj.steps.size());
  }
  const int W = static_cast<int>(actor->cfg_.temporal_window);
  const int overlap =
      (W > 1 && (max_traj_len > static_cast<size_t>(T) || any_context_prefix))
          ? (W - 1)
          : 0;
  const int L = T + overlap;
  out.L = L;

  for (size_t ti = 0; ti < trajectories.size(); ++ti) {
    const auto& traj = trajectories[ti];
    const auto& steps = traj.steps;
    const size_t n_steps = steps.size();
    if (prefix_count[ti] >= n_steps) {
      continue;
    }
    const int64_t pos_ep_id = traj.episode_id * 4 + traj.seat + 1;
    size_t prev_end = prefix_count[ti];
    while (prev_end < n_steps) {
      const size_t active_start = prev_end;
      const size_t ctx_start =
          (active_start == 0)
              ? 0
              : active_start -
                    std::min<size_t>(active_start, static_cast<size_t>(overlap));
      const size_t active_end =
          (active_start == 0)
              ? std::min<size_t>(static_cast<size_t>(L), n_steps)
              : std::min<size_t>(active_start + static_cast<size_t>(T), n_steps);
      prev_end = active_end;

      const size_t actual_prefix = active_start - ctx_start;
      const size_t total_in_chunk = active_end - ctx_start;
      const size_t seq_idx = out.chunks.size();

      SequenceChunk ch;
      ch.traj_idx = static_cast<int64_t>(ti);
      ch.start_step = static_cast<int64_t>(active_start);
      ch.valid_len = static_cast<int64_t>(active_end - active_start);
      ch.total_in_chunk = static_cast<int64_t>(total_in_chunk);
      ch.step_ptrs.resize(L, &dummy.step);
      ch.priv_ptrs.resize(L, &dummy.priv);
      ch.cand_ptrs.resize(L, &dummy.cands);
      ch.field_indices.resize(L, dummy.fidx);
      ch.episode_ids.resize(L, 0);
      ch.chosen_cand_idx.resize(L, 0);
      ch.behavior_log_prob.resize(L, 0.0f);
      ch.reward.resize(L, 0.0f);
      ch.done_for_sarsa.resize(L, 1.0f);
      ch.valid_mask.resize(L, 0.0f);
      ch.nontrivial_mask.resize(L, 0.0f);
      ch.off_policy_mask.resize(L, 0.0f);
      ch.adv_actor.resize(L, 0.0f);
      ch.ret_critic.resize(L, 0.0f);
      ch.mc_return.resize(L, 0.0f);
      ch.v_priv_next_boundary.resize(L, 0.0f);
      ch.is_chunk_tail_nonterminal.resize(L, false);
      ch.teacher_probs.resize(L);
      ch.teacher_value.resize(L, 0.0f);
      ch.future_targets.resize(L, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

      for (size_t t = 0; t < actual_prefix; ++t) {
        ch.step_ptrs[t] = &steps[ctx_start + t].step;
        ch.episode_ids[t] = pos_ep_id;
        ch.cand_ptrs[t] = &dummy.cands;
        ch.field_indices[t] = dummy.fidx;
        ch.valid_mask[t] = 0.0f;
        ch.done_for_sarsa[t] = 1.0f;
      }

      for (size_t t = actual_prefix; t < total_in_chunk; ++t) {
        const size_t k = ctx_start + t;
        if (steps[k].is_context_prefix) {
          ch.step_ptrs[t] = &steps[k].step;
          ch.episode_ids[t] = pos_ep_id;
          ch.cand_ptrs[t] = &dummy.cands;
          ch.field_indices[t] = dummy.fidx;
          ch.valid_mask[t] = 0.0f;
          ch.nontrivial_mask[t] = 0.0f;
          ch.done_for_sarsa[t] = 1.0f;
          continue;
        }
        ch.step_ptrs[t] = &steps[k].step;
        ch.priv_ptrs[t] = &steps[k].priv;
        ch.cand_ptrs[t] = &steps[k].cands;
        ch.field_indices[t] = steps[k].field_indices;
        ch.episode_ids[t] = pos_ep_id;
        ch.chosen_cand_idx[t] = steps[k].chosen_cand_idx;
        ch.behavior_log_prob[t] = steps[k].behavior_log_prob;
        ch.reward[t] = steps[k].reward;
        const bool is_last_active_in_chunk = (k + 1 == active_end);
        const bool is_last_in_traj = (k + 1 >= n_steps);
        ch.done_for_sarsa[t] =
            (steps[k].done || is_last_active_in_chunk || is_last_in_traj) ? 1.0f
                                                                          : 0.0f;
        if (is_last_active_in_chunk && !steps[k].done && !is_last_in_traj) {
          ch.is_chunk_tail_nonterminal[t] = true;
          ch.v_priv_next_boundary[t] = traj_v_init[ti][k + 1];
        }
        ch.valid_mask[t] = 1.0f;
        ch.nontrivial_mask[t] = (steps[k].cands.size() > 1) ? 1.0f : 0.0f;
        ch.off_policy_mask[t] = steps[k].is_off_policy ? 1.0f : 0.0f;
        ch.adv_actor[t] = traj_adv_norm[ti][k];
        ch.ret_critic[t] = traj_targets[ti].ret_critic[k];
        ch.mc_return[t] = traj_targets[ti].mc_return[k];
        ch.teacher_probs[t] = steps[k].teacher_probs;
        ch.teacher_value[t] = steps[k].teacher_value;
        ch.future_targets[t] = steps[k].future_targets;
      }

      for (size_t t = total_in_chunk; t < static_cast<size_t>(L); ++t) {
        ch.episode_ids[t] =
            -1 - static_cast<int64_t>(seq_idx * static_cast<size_t>(L) + t);
      }

      out.chunks.push_back(std::move(ch));
    }
  }
  return out;
}

struct PackedSequenceMicrobatch {
  bool non_empty = false;
  int64_t B_mb = 0;
  int64_t L_mb = 0;
  int64_t N = 0;
  int64_t N_act = 0;
  int64_t N_nontrivial = 0;
  int64_t N_onpolicy_nontrivial = 0;
  int64_t m_offset = 0;
  float valid_sum_f = 1.0f;
  double mb_valid_count = 0.0;
  double actor_w = 0.0;
  double kl_w = 0.0;

  FttStepBatch step_batch_dev;
  FttPackedCandidates cands_dev;
  RaggedCandidateLayout layout;

  torch::Tensor old_lp_dev;
  torch::Tensor adv_dev;
  torch::Tensor ret_dev;
  torch::Tensor mc_dev;
  torch::Tensor reward_dev;
  torch::Tensor done_sarsa_dev;
  torch::Tensor tail_v_next_dev;
  torch::Tensor tail_mask_dev;
  torch::Tensor valid_dev;
  torch::Tensor teacher_val_dev;
  torch::Tensor nontrivial_dev;
  torch::Tensor off_policy_dev;
  torch::Tensor onpolicy_nontrivial_dev;
  torch::Tensor future_targets_dev;

  torch::Tensor ep_ids_dev;
  torch::Tensor chosen_col_dev;
  torch::Tensor chosen_offset_dev;

  FttStepBatch active_step_batch;
  FttPrivilegedBatch active_priv_batch;
  FttPackedCandidates active_cands;
  torch::Tensor active_rows_dev;
  torch::Tensor t_probs_grid_dev;
};

PackedSequenceMicrobatch PackSequenceMicrobatch(
    const std::vector<SequenceChunk>& chunks,
    const std::vector<size_t>& seq_order,
    size_t mb_start,
    int B_mb_target,
    int L,
    const FttUpdateConfig& cfg,
    torch::Device device,
    torch::ScalarType mb_float_dtype,
    bool is_distill,
    bool use_critic,
    bool need_q_head,
    bool need_priv_batch,
    FttStagingBuffers* actor_staging,
    FttStagingBuffers* critic_staging,
    RaggedLayoutScratch* ragged_scratch,
    ScalarBatchStaging* scalar_staging,
    c10::cuda::CUDAEvent* h2d_done,
    int& staging_slot) {
  PackedSequenceMicrobatch mb;
  mb.B_mb = static_cast<int64_t>(
      std::min<size_t>(static_cast<size_t>(B_mb_target),
                       seq_order.size() - mb_start));
  int64_t max_total = 0;
  for (int64_t b = 0; b < mb.B_mb; ++b) {
    max_total = std::max(
        max_total, chunks[seq_order[mb_start + b]].total_in_chunk);
  }
  mb.L_mb = cfg.trim_padded_chunks ? BucketTrimmedChunkLen(max_total, L) : L;
  mb.N = mb.B_mb * mb.L_mb;

  if (device.is_cuda() && h2d_done[staging_slot].isCreated()) {
    h2d_done[staging_slot].synchronize();
  }

  std::vector<const FttStepInput*> mb_steps;
  std::vector<const FttPrivilegedOverlay*> mb_privs;
  std::vector<const dune_semantic::CandidateActionData*> mb_cands;
  std::vector<std::vector<int64_t>> mb_fidx;
  std::vector<std::vector<float>> mb_teacher_probs;

  mb_steps.reserve(mb.N);
  mb_privs.reserve(mb.N);
  mb_cands.reserve(mb.N);
  mb_fidx.reserve(mb.N);
  if (is_distill) {
    mb_teacher_probs.reserve(mb.N);
  }

  ScalarBatchStaging& sc = scalar_staging[staging_slot];
  torch::Tensor f32_cpu = EnsureCpuStaging(
      &sc.f32_cpu, 17 * mb.N, torch::kFloat32, sc.pinned);
  torch::Tensor i64_cpu = EnsureCpuStaging(
      &sc.i64_cpu, 3 * mb.N, torch::kInt64, sc.pinned);

  float* f32_base = f32_cpu.data_ptr<float>();
  float* old_lp_ptr = f32_base + 0 * mb.N;
  float* adv_ptr = f32_base + 1 * mb.N;
  float* ret_ptr = f32_base + 2 * mb.N;
  float* mc_ptr = f32_base + 3 * mb.N;
  float* reward_ptr = f32_base + 4 * mb.N;
  float* done_sarsa_ptr = f32_base + 5 * mb.N;
  float* tail_v_next_ptr = f32_base + 6 * mb.N;
  float* tail_mask_ptr = f32_base + 7 * mb.N;
  float* valid_ptr = f32_base + 8 * mb.N;
  float* teacher_val_ptr = f32_base + 9 * mb.N;
  float* nontrivial_ptr = f32_base + 10 * mb.N;
  float* off_policy_ptr = f32_base + 11 * mb.N;
  float* ft0_ptr = f32_base + 12 * mb.N;
  float* ft1_ptr = f32_base + 13 * mb.N;
  float* ft2_ptr = f32_base + 14 * mb.N;
  float* ft3_ptr = f32_base + 15 * mb.N;
  float* ft4_ptr = f32_base + 16 * mb.N;

  int64_t* i64_base = i64_cpu.data_ptr<int64_t>();
  int64_t* ep_ids_ptr = i64_base + 0 * mb.N;
  int64_t* chosen_col_ptr = i64_base + 1 * mb.N;
  int64_t* chosen_offset_ptr = i64_base + 2 * mb.N;

  for (int64_t b = 0; b < mb.B_mb; ++b) {
    const SequenceChunk& ch = chunks[seq_order[mb_start + b]];
    const int64_t row_base = b * mb.L_mb;
    for (int64_t t = 0; t < mb.L_mb; ++t) {
      const int64_t r = row_base + t;
      mb_steps.push_back(ch.step_ptrs[t]);
      mb_privs.push_back(ch.priv_ptrs[t]);
      mb_cands.push_back(ch.cand_ptrs[t]);
      mb_fidx.push_back(ch.field_indices[t]);
      ep_ids_ptr[r] = ch.episode_ids[t];
      chosen_col_ptr[r] = ch.chosen_cand_idx[t];
      old_lp_ptr[r] = ch.behavior_log_prob[t];
      reward_ptr[r] = ch.reward[t];
      done_sarsa_ptr[r] = ch.done_for_sarsa[t];
      valid_ptr[r] = ch.valid_mask[t];
      adv_ptr[r] = ch.adv_actor[t];
      ret_ptr[r] = ch.ret_critic[t];
      mc_ptr[r] = ch.mc_return[t];
      tail_v_next_ptr[r] = ch.v_priv_next_boundary[t];
      tail_mask_ptr[r] = ch.is_chunk_tail_nonterminal[t] ? 1.0f : 0.0f;
      teacher_val_ptr[r] = ch.teacher_value[t];
      nontrivial_ptr[r] = ch.nontrivial_mask[t];
      off_policy_ptr[r] = ch.off_policy_mask[t];
      ft0_ptr[r] = ch.future_targets[t][0];
      ft1_ptr[r] = ch.future_targets[t][1];
      ft2_ptr[r] = ch.future_targets[t][2];
      ft3_ptr[r] = ch.future_targets[t][3];
      ft4_ptr[r] = ch.future_targets[t][4];
      if (is_distill) {
        mb_teacher_probs.push_back(ch.teacher_probs[t]);
      }
    }
  }

  std::vector<int64_t> active_rows;
  active_rows.reserve(mb.N);
  std::vector<int64_t> orig_to_active(mb.N, -1);
  for (int64_t r = 0; r < mb.N; ++r) {
    const int64_t cnt =
        mb_cands[r] ? static_cast<int64_t>(mb_cands[r]->size()) : 0;
    const int64_t beg = mb.m_offset;
    mb.m_offset += cnt;
    if (cnt > 0) {
      chosen_offset_ptr[r] =
          beg + std::clamp<int64_t>(chosen_col_ptr[r], 0, cnt - 1);
      if (valid_ptr[r] > 0.5f) {
        orig_to_active[r] = static_cast<int64_t>(active_rows.size());
        active_rows.push_back(r);
        if (cnt > 1) {
          nontrivial_ptr[r] = 1.0f;
          ++mb.N_nontrivial;
          if (off_policy_ptr[r] <= 0.5f) {
            ++mb.N_onpolicy_nontrivial;
          }
        } else {
          nontrivial_ptr[r] = 0.0f;
        }
      } else {
        nontrivial_ptr[r] = 0.0f;
      }
    } else {
      chosen_offset_ptr[r] = 0;
      valid_ptr[r] = 0.0f;
      nontrivial_ptr[r] = 0.0f;
      off_policy_ptr[r] = 0.0f;
    }
  }

  if (active_rows.empty() || mb.m_offset <= 0) {
    return mb;
  }

  mb.non_empty = true;
  mb.N_act = static_cast<int64_t>(active_rows.size());
  mb.valid_sum_f = static_cast<float>(mb.N_act);
  mb.mb_valid_count = static_cast<double>(mb.N_act);
  mb.actor_w =
      is_distill ? mb.mb_valid_count : static_cast<double>(mb.N_nontrivial);
  mb.kl_w = is_distill ? mb.mb_valid_count
                       : static_cast<double>(mb.N_onpolicy_nontrivial);
  const bool async_h2d = device.is_cuda();

  mb.step_batch_dev = PackFttStepBatchToDevice(
      mb_steps, device, mb_float_dtype, &actor_staging[staging_slot]);
  mb.cands_dev = PackFttCandidatesToDevice(
      mb_cands, mb_fidx, device, mb_float_dtype, &actor_staging[staging_slot]);
  mb.layout = BuildRaggedLayout(
      mb.cands_dev.row_idx, mb.cands_dev.row_offsets, device,
      &ragged_scratch[staging_slot], async_h2d);

  torch::Tensor f32_dev = f32_cpu.view({17, mb.N}).to(
      device, /*non_blocking=*/async_h2d);
  torch::Tensor i64_dev = i64_cpu.view({3, mb.N}).to(
      device, /*non_blocking=*/async_h2d);

  mb.old_lp_dev = f32_dev[0];
  mb.adv_dev = f32_dev[1];
  mb.ret_dev = f32_dev[2];
  mb.mc_dev = f32_dev[3];
  mb.reward_dev = f32_dev[4];
  mb.done_sarsa_dev = f32_dev[5];
  mb.tail_v_next_dev = f32_dev[6];
  mb.tail_mask_dev = f32_dev[7];
  mb.valid_dev = f32_dev[8] * mb.layout.row_has_cands;
  mb.teacher_val_dev = f32_dev[9];
  mb.nontrivial_dev = f32_dev[10] * mb.layout.row_has_cands;
  mb.off_policy_dev = f32_dev[11] > 0.5f;
  mb.onpolicy_nontrivial_dev = mb.nontrivial_dev * (1.0f - f32_dev[11]);
  mb.future_targets_dev = f32_dev.narrow(0, 12, 5).transpose(0, 1);

  mb.ep_ids_dev = i64_dev[0].view({mb.B_mb, mb.L_mb});
  mb.chosen_col_dev = i64_dev[1];
  mb.chosen_offset_dev = i64_dev[2];

  if (need_priv_batch) {
    std::vector<const FttStepInput*> active_steps;
    std::vector<const FttPrivilegedOverlay*> active_privs(mb.N_act);
    if (use_critic) {
      active_steps.resize(mb.N_act);
    }
    for (int64_t a = 0; a < mb.N_act; ++a) {
      const int64_t r = active_rows[a];
      if (use_critic) {
        active_steps[a] = mb_steps[r];
      }
      active_privs[a] = mb_privs[r];
    }

    if (use_critic && need_q_head) {
      mb.active_cands = mb.cands_dev;
      torch::Tensor act_row_idx_cpu = EnsureCpuStaging(
          &sc.active_cand_row_idx_cpu, mb.layout.m, torch::kInt64, sc.pinned);
      int64_t* act_row_idx_ptr = act_row_idx_cpu.data_ptr<int64_t>();
      for (int64_t r = 0; r < mb.N; ++r) {
        const int64_t beg = mb.cands_dev.row_offsets[r];
        const int64_t end = mb.cands_dev.row_offsets[r + 1];
        if (end > beg) {
          const int64_t mapped = orig_to_active[r];
          SPIEL_CHECK_GE(mapped, 0);
          std::fill(act_row_idx_ptr + beg, act_row_idx_ptr + end, mapped);
        }
      }
      mb.active_cands.row_idx =
          act_row_idx_cpu.to(device, /*non_blocking=*/async_h2d);
    }

    if (use_critic) {
      mb.active_step_batch =
          (mb.N_act == mb.N)
              ? mb.step_batch_dev
              : PackFttStepBatchToDevice(active_steps, device,
                                         mb_float_dtype,
                                         &critic_staging[staging_slot]);
    }
    mb.active_priv_batch = PackFttPrivilegedBatchToDevice(
        active_privs, device, mb_float_dtype, &critic_staging[staging_slot]);

    if (mb.N_act < mb.N) {
      torch::Tensor active_rows_cpu = EnsureCpuStaging(
          &sc.active_rows_cpu, mb.N_act, torch::kInt64, sc.pinned);
      std::memcpy(active_rows_cpu.data_ptr<int64_t>(), active_rows.data(),
                  static_cast<size_t>(mb.N_act) * sizeof(int64_t));
      mb.active_rows_dev =
          active_rows_cpu.to(device, /*non_blocking=*/async_h2d);
    }
  }

  if (is_distill) {
    torch::Tensor t_probs_cpu =
        EnsureCpuStaging(&sc.teacher_probs_cpu, mb.N * mb.layout.max_k,
                         torch::kFloat32, sc.pinned)
            .view({mb.N, mb.layout.max_k});
    float* t_ptr = t_probs_cpu.data_ptr<float>();
    std::memset(t_ptr, 0,
                static_cast<size_t>(mb.N * mb.layout.max_k) * sizeof(float));
    for (int64_t r = 0; r < mb.N; ++r) {
      const auto& src = mb_teacher_probs[r];
      const int64_t cnt =
          std::min<int64_t>(static_cast<int64_t>(src.size()), mb.layout.max_k);
      if (cnt > 0) {
        std::memcpy(t_ptr + r * mb.layout.max_k, src.data(),
                    static_cast<size_t>(cnt) * sizeof(float));
      }
    }
    mb.t_probs_grid_dev = t_probs_cpu.to(device, /*non_blocking=*/async_h2d);
  }

  if (device.is_cuda()) {
    h2d_done[staging_slot].record(
        c10::cuda::getCurrentCUDAStream(device.index()));
  }
  staging_slot ^= 1;
  return mb;
}

torch::Tensor ComputeActorPublicValueLoss(
    const FttActorSequenceOutput& actor_out,
    const torch::Tensor& v_pub_f32,
    const torch::Tensor& target_dev,
    const torch::Tensor& valid_dev,
    float valid_sum_f,
    int64_t N,
    const FttUpdateConfig& cfg) {
  if (actor_out.v_pub_cat_logits.defined()) {
    TORCH_CHECK(cfg.categorical_value_bins >= 2,
                "v_pub_cat_logits defined but categorical_value_bins < 2");
    torch::Tensor cat_logits_flat =
        actor_out.v_pub_cat_logits
            .reshape({N, cfg.categorical_value_bins})
            .to(torch::kFloat32);
    torch::Tensor ce_per_row = hl_gauss::ComputeHlGaussCrossEntropyLoss(
        cat_logits_flat, target_dev, cfg.categorical_value_bins,
        cfg.categorical_value_min, cfg.categorical_value_max,
        cfg.categorical_value_sigma_ratio);
    return (ce_per_row * valid_dev).sum() / valid_sum_f;
  }
  return 0.5f * ((v_pub_f32 - target_dev).pow(2) * valid_dev).sum() /
         valid_sum_f;
}

torch::Tensor ComputeActorFutureReadoutLoss(
    const FttActorSequenceOutput& actor_out,
    const torch::Tensor& future_targets_dev,
    const torch::Tensor& valid_dev,
    float valid_sum_f,
    int64_t N,
    const FttUpdateConfig& cfg) {
  if (cfg.future_readout_coef <= 0.0 || !actor_out.future_readout.defined()) {
    return torch::zeros({}, valid_dev.options());
  }
  TORCH_CHECK(actor_out.future_readout.size(2) == kFttFutureReadoutDim,
              "Expected future_readout dim == 5");
  torch::Tensor pred_f32 =
      actor_out.future_readout.reshape({N, kFttFutureReadoutDim})
          .to(torch::kFloat32);
  torch::Tensor reg_err =
      (pred_f32.narrow(1, 0, 4) - future_targets_dev.narrow(1, 0, 4))
          .pow(2)
          .mean(/*dim=*/1);
  torch::Tensor reg_loss = 0.5f * (reg_err * valid_dev).sum() / valid_sum_f;
  torch::Tensor win_bce = torch::binary_cross_entropy_with_logits(
      pred_f32.select(1, 4), future_targets_dev.select(1, 4),
      /*weight=*/{}, /*pos_weight=*/{}, torch::Reduction::None);
  torch::Tensor bce_loss = (win_bce * valid_dev).sum() / valid_sum_f;
  return reg_loss + 0.25f * bce_loss;
}

torch::Tensor ComputeActorOpponentBeliefLoss(
    const FttActorSequenceOutput& actor_out,
    const FttPrivilegedBatch& active_priv_batch,
    const torch::Tensor& active_rows_dev,
    int64_t N,
    int64_t N_act,
    const torch::Tensor& valid_dev) {
  if (!actor_out.opponent_belief_logits.defined()) {
    return torch::zeros({}, valid_dev.options());
  }
  TORCH_CHECK(
      actor_out.opponent_belief_logits.size(3) == kFttOpponentBeliefDim,
      "Expected opponent_belief_dim == 188");
  torch::Tensor belief_all =
      actor_out.opponent_belief_logits.reshape({N, 3, kFttOpponentBeliefDim});
  torch::Tensor belief_act =
      ((N_act == N) ? belief_all
                    : belief_all.index_select(0, active_rows_dev))
          .to(torch::kFloat32);

  torch::Tensor opp_hand =
      active_priv_batch.opp_private_card_bags.select(2, 0).to(torch::kFloat32);
  torch::Tensor opp_draw =
      active_priv_batch.opp_private_card_bags.select(2, 1).to(torch::kFloat32);
  torch::Tensor opp_pool = opp_hand + opp_draw;
  torch::Tensor card_mask = (opp_pool > 1e-4f).to(torch::kFloat32);
  torch::Tensor card_target =
      (opp_hand / opp_pool.clamp_min(1e-6f)).clamp(0.0f, 1.0f);
  torch::Tensor card_bce = torch::binary_cross_entropy_with_logits(
      belief_act.narrow(2, 0, kFttNumCardIds), card_target,
      /*weight=*/{}, /*pos_weight=*/{}, torch::Reduction::None);
  torch::Tensor card_loss =
      (card_bce * card_mask).sum() / card_mask.sum().clamp_min(1.0f);

  torch::Tensor opp_intr =
      active_priv_batch.opp_intrigue_bags.to(torch::kFloat32);
  torch::Tensor intr_target = (opp_intr > 1e-4f).to(torch::kFloat32);
  torch::Tensor has_intr =
      (opp_intr.sum(/*dim=*/-1, /*keepdim=*/true) > 1e-4f)
          .to(torch::kFloat32);
  torch::Tensor intr_bce = torch::binary_cross_entropy_with_logits(
      belief_act.narrow(2, kFttNumCardIds, kFttNumIntrigueIds), intr_target,
      /*weight=*/{}, /*pos_weight=*/{}, torch::Reduction::None);
  torch::Tensor intr_mask_sum =
      (has_intr.sum() * static_cast<float>(kFttNumIntrigueIds))
          .clamp_min(1.0f);
  torch::Tensor intr_loss = (intr_bce * has_intr).sum() / intr_mask_sum;

  return 0.5f * (card_loss + intr_loss);
}

torch::Tensor ComputePpoPolicySurrogateLoss(
    const torch::Tensor& log_ratio,
    const torch::Tensor& actor_adv,
    const torch::Tensor& nontrivial_dev,
    const torch::Tensor& off_policy_dev,
    float nt_sum_f,
    const FttUpdateConfig& cfg) {
  torch::Tensor actor_adv_surr = actor_adv;
  if (cfg.acpo_surrogate_clip_neg > 0.0 && cfg.acpo_surrogate_clip_pos > 0.0) {
    actor_adv_surr = actor_adv.clamp(
        static_cast<float>(-cfg.acpo_surrogate_clip_neg),
        static_cast<float>(cfg.acpo_surrogate_clip_pos));
  } else if (cfg.acpo_surrogate_clip_neg > 0.0) {
    actor_adv_surr =
        actor_adv.clamp_min(static_cast<float>(-cfg.acpo_surrogate_clip_neg));
  } else if (cfg.acpo_surrogate_clip_pos > 0.0) {
    actor_adv_surr =
        actor_adv.clamp_max(static_cast<float>(cfg.acpo_surrogate_clip_pos));
  }

  const float clip_eps = static_cast<float>(cfg.ppo_clip_eps);
  torch::Tensor ratio = torch::exp(log_ratio.clamp(-20.0f, 20.0f));
  constexpr float kMaxOffPolicyRatio = 3.0f;
  torch::Tensor eff_ratio =
      torch::where(off_policy_dev & (actor_adv_surr < 0.0f),
                   ratio.clamp_max(kMaxOffPolicyRatio), ratio);
  torch::Tensor surr1 = eff_ratio * actor_adv_surr;
  torch::Tensor surr2 =
      ratio.clamp(1.0f - clip_eps, 1.0f + clip_eps) * actor_adv_surr;
  return -(torch::min(surr1, surr2) * nontrivial_dev).sum() / nt_sum_f;
}

void ZeroActorGrads(const std::shared_ptr<DuneFttActorImpl>& actor) {
  if (!actor) return;
  for (auto& p : actor->parameters(/*recurse=*/true)) {
    if (p.grad().defined()) {
      p.mutable_grad() = torch::Tensor();
    }
  }
}

bool HasActorSubmodulePrefix(const std::string& name, const char* prefix) {
  const size_t len = std::strlen(prefix);
  if (name.compare(0, len, prefix) == 0) {
    return true;
  }
  if (name.compare(0, 6, "actor.") == 0 &&
      name.compare(6, len, prefix) == 0) {
    return true;
  }
  return false;
}

}  // namespace

FttAdvantageTargets ComputeTrajectoryGae(
    const std::vector<float>& rewards,
    const std::vector<float>& values,
    const std::vector<int>& round_numbers,
    float gamma,
    float gae_lambda,
    bool two_timescale_gae,
    bool decoupled_critic_mc_target) {
  const size_t n = rewards.size();
  SPIEL_CHECK_EQ(values.size(), n);
  SPIEL_CHECK_EQ(round_numbers.size(), n);

  FttAdvantageTargets out;
  out.adv_actor.assign(n, 0.0f);
  out.ret_critic.assign(n, 0.0f);
  out.mc_return.assign(n, 0.0f);
  if (n == 0) {
    return out;
  }

  float g_next = 0.0f;
  float a_next = 0.0f;
  for (size_t idx = n; idx > 0; --idx) {
    const size_t t = idx - 1;
    const float g_t = rewards[t] + gamma * g_next;
    out.mc_return[t] = g_t;
    g_next = g_t;

    const float v_next = (t + 1 < n) ? values[t + 1] : 0.0f;
    const float delta = rewards[t] + gamma * v_next - values[t];
    float lam_t = gae_lambda;
    if (two_timescale_gae && (t + 1 < n) &&
        round_numbers[t + 1] == round_numbers[t]) {
      lam_t = 1.0f;
    }
    const float a_t = delta + gamma * lam_t * a_next;
    a_next = a_t;
    out.adv_actor[t] = a_t;
    out.ret_critic[t] = decoupled_critic_mc_target ? g_t : (values[t] + a_t);
  }
  return out;
}

VrpoExpectedSarsaResult ComputeVrpoExpectedSarsa(
    const torch::Tensor& q_priv_packed,
    const torch::Tensor& actor_logits_packed,
    const torch::Tensor& row_idx,
    const std::vector<int64_t>& row_offsets,
    const torch::Tensor& chosen_cand_offset,
    const torch::Tensor& rewards,
    const torch::Tensor& dones,
    float gamma) {
  torch::NoGradGuard no_grad;
  const torch::Device dev = q_priv_packed.device();
  const auto f32_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(dev);

  const int64_t n = row_offsets.empty()
                        ? 0
                        : static_cast<int64_t>(row_offsets.size()) - 1;
  if (n <= 0) {
    return {torch::empty({0}, f32_opts), torch::empty({0}, f32_opts),
            torch::empty({0}, f32_opts)};
  }

  const int64_t m = row_offsets.back();
  if (m <= 0) {
    return {torch::zeros({n}, f32_opts), torch::zeros({n}, f32_opts),
            torch::zeros({n}, f32_opts)};
  }

  const RaggedCandidateLayout layout = BuildRaggedLayout(row_idx, row_offsets, dev);
  const float neg_inf = -std::numeric_limits<float>::infinity();

  torch::Tensor padded_logits = ScatterPackedToGrid(
      actor_logits_packed.detach(), layout, layout.softmax_mask, neg_inf);
  torch::Tensor probs = torch::softmax(padded_logits, /*dim=*/1);
  probs = torch::where(layout.valid_mask, probs, torch::zeros_like(probs));

  torch::Tensor q_f32 = q_priv_packed.detach().to(dev, torch::kFloat32);
  torch::Tensor padded_q =
      ScatterPackedToGrid(q_f32, layout, layout.valid_mask, 0.0f);
  torch::Tensor v_expected =
      (probs * padded_q).sum(/*dim=*/1) * layout.row_has_cands;

  torch::Tensor safe_offsets =
      chosen_cand_offset.to(dev, torch::kInt64).clamp(0, m - 1);
  torch::Tensor chosen_q =
      q_f32.index_select(0, safe_offsets) * layout.row_has_cands;
  torch::Tensor adv_vrpo = (chosen_q - v_expected) * layout.row_has_cands;

  torch::Tensor v_next = torch::zeros({n}, f32_opts);
  if (n > 1) {
    v_next.narrow(0, 0, n - 1).copy_(v_expected.narrow(0, 1, n - 1));
  }
  torch::Tensor not_done =
      1.0f - dones.to(dev, torch::kFloat32).clamp(0.0f, 1.0f);
  torch::Tensor q_targets =
      (rewards.to(dev, torch::kFloat32) + gamma * not_done * v_next) *
      layout.row_has_cands;

  return {q_targets, adv_vrpo, v_expected};
}

FttUpdateStats RunFttUpdate(
    const std::vector<FttEpisodeSeatTrajectory>& trajectories,
    const FttUpdateConfig& cfg,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    DuneMuonAdamW& optimizer,
    torch::Device device) {
  SPIEL_CHECK_TRUE(actor != nullptr);
  static const bool kProfile = []() {
    const char* v = std::getenv("DUNE_FTT_PROFILE");
    return v != nullptr && std::string(v) == "1";
  }();
  auto sync_now = [&]() -> std::chrono::steady_clock::time_point {
    if (!kProfile) return {};
    if (device.is_cuda()) {
      c10::cuda::device_synchronize();
    }
    return std::chrono::steady_clock::now();
  };
  auto elapsed_sec = [](std::chrono::steady_clock::time_point t0,
                        std::chrono::steady_clock::time_point t1) -> double {
    return std::chrono::duration<double>(t1 - t0).count();
  };
  double t_gae_chunk = 0.0;
  double t_ema_pre = 0.0;
  double t_pack_h2d = 0.0;
  double t_ema_slice = 0.0;
  double t_actor_fwd = 0.0;
  double t_loss = 0.0;
  double t_actor_bwd = 0.0;
  double t_optim = 0.0;

  auto tp_update0 = sync_now();

  FttUpdateStats stats;
  const int T = std::max(1, cfg.seq_chunk_len);
  const int B_mb_target = std::max(1, cfg.microbatch_seqs);
  const int num_epochs = std::max(1, cfg.epochs);

  const double lr_scale =
      DuneMuonAdamW::ComputeWsdLrScale(
          std::max<int64_t>(1, cfg.global_update), cfg.schedule_t,
          cfg.wsd_cooldown_start_update, cfg.wsd_cooldown_end_update,
          cfg.wsd_min_lr_scale);
  optimizer.SetLrScale(lr_scale);
  stats.lr_scale = lr_scale;

  const double effective_entropy_coef =
      DuneMuonAdamW::ComputeLinearAnneal(
          std::max<int64_t>(1, cfg.global_update), cfg.entropy_coef,
          cfg.entropy_coef_final, cfg.entropy_anneal_start_update,
          cfg.entropy_anneal_end_update);
  stats.effective_entropy_coef = effective_entropy_coef;

  const bool is_vrpo = (cfg.mode == "vrpo");
  const bool is_distill = (cfg.mode == "distill");
  const bool need_q_head = is_vrpo || is_distill;
  const bool use_critic =
      (critic != nullptr) && (cfg.use_privileged_critic || is_vrpo);
  const bool need_opponent_belief =
      (cfg.opponent_belief_coef > 0.0) && actor->HasOpponentBeliefHead();
  const bool need_priv_batch = use_critic || need_opponent_belief;
  const torch::ScalarType mb_float_dtype =
      (cfg.train_amp && device.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;

  FttStagingBuffers actor_staging[2];
  FttStagingBuffers critic_staging[2];
  RaggedLayoutScratch ragged_scratch[2];
  ScalarBatchStaging scalar_staging[2];
  c10::cuda::CUDAEvent h2d_done[2];
  for (int s = 0; s < 2; ++s) {
    actor_staging[s].pinned = device.is_cuda();
    critic_staging[s].pinned = device.is_cuda();
    ragged_scratch[s].pinned = device.is_cuda();
    scalar_staging[s].pinned = device.is_cuda();
  }

  // 1. Evaluate initial critic values (for VRPO), compute GAE + MC returns,
  // and slice trajectories into padded [L] sequence chunks with warm-up overlap.
  const ChunkDummyData dummy{};
  const PreparedFttChunks prepared = PrepareFttRolloutChunks(
      trajectories, cfg, actor, critic, device, mb_float_dtype, is_distill,
      use_critic, &actor_staging[0], &critic_staging[0], dummy);
  stats.valid_steps = prepared.valid_steps;
  if (stats.valid_steps == 0) {
    return stats;
  }
  stats.mean_v_minus_g = prepared.mean_v_minus_g;
  stats.expl_var = prepared.expl_var;
  const int L = prepared.L;
  const std::vector<SequenceChunk>& chunks = prepared.chunks;

  stats.num_sequences = static_cast<int64_t>(chunks.size());
  if (chunks.empty()) {
    return stats;
  }

  // 3. Epoch / microbatch training loop.
  actor->train();
  if (use_critic) {
    critic->train();
  }
  if (ema_actor) {
    ema_actor->eval();
  }

  std::vector<size_t> seq_order(chunks.size());
  std::iota(seq_order.begin(), seq_order.end(), 0);

  double sum_weight = 0.0;
  double sum_actor_weight = 0.0;
  double sum_kl_weight = 0.0;
  double sum_gnorm = 0.0;
  const auto f64_dev =
      torch::TensorOptions().dtype(torch::kFloat64).device(device);
  torch::Tensor acc_loss = torch::zeros({}, f64_dev);
  torch::Tensor acc_ploss = torch::zeros({}, f64_dev);
  torch::Tensor acc_vloss = torch::zeros({}, f64_dev);
  torch::Tensor acc_qloss = torch::zeros({}, f64_dev);
  torch::Tensor acc_entropy = torch::zeros({}, f64_dev);
  torch::Tensor acc_approx_kl = torch::zeros({}, f64_dev);
  torch::Tensor acc_rev_kl = torch::zeros({}, f64_dev);
  torch::Tensor acc_mag_kl = torch::zeros({}, f64_dev);
  torch::Tensor acc_aux_loss = torch::zeros({}, f64_dev);
  torch::Tensor acc_belief_loss = torch::zeros({}, f64_dev);
  double last_em[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  const float neg_inf = -std::numeric_limits<float>::infinity();
  const int epochs_to_run = is_distill ? std::min(num_epochs, 2) : num_epochs;
  torch::Tensor distill_mc_sum = torch::zeros({}, f64_dev);
  torch::Tensor distill_mc_sq = torch::zeros({}, f64_dev);
  torch::Tensor distill_res_sum = torch::zeros({}, f64_dev);
  torch::Tensor distill_res_sq = torch::zeros({}, f64_dev);
  torch::Tensor distill_cnt = torch::zeros({}, f64_dev);

  const size_t num_mbs =
      (seq_order.size() + static_cast<size_t>(B_mb_target) - 1) /
      static_cast<size_t>(B_mb_target);
  const size_t accum = static_cast<size_t>(std::max(1, cfg.grad_accum_steps));
  int staging_slot = 0;

  const bool need_ema_ref =
      (ema_actor != nullptr) &&
      (cfg.ema_magnet_kl_coef > 0.0 ||
       (cfg.reverse_kl_coef > 0.0 && !is_distill));
  std::vector<int64_t> chunk_ema_beg(chunks.size(), 0);
  std::vector<int64_t> chunk_ema_len(chunks.size(), 0);
  if (kProfile) {
    t_gae_chunk += elapsed_sec(tp_update0, sync_now());
  }

  torch::Tensor all_ema_cand_logits;
  if (need_ema_ref) {
    auto tp_ema_pre0 = sync_now();
    torch::NoGradGuard no_grad;
    ema_actor->PrepareInferenceCache(
        mb_float_dtype, cfg.ftt_fp8_ema && cfg.train_amp && device.is_cuda());

    const int64_t B_ema = std::max<int64_t>(4, B_mb_target);
    std::vector<size_t> ema_order(chunks.size());
    std::iota(ema_order.begin(), ema_order.end(), 0);
    if (cfg.trim_padded_chunks) {
      std::stable_sort(ema_order.begin(), ema_order.end(),
                       [&](size_t a, size_t b) {
                         return chunks[a].total_in_chunk <
                                chunks[b].total_in_chunk;
                       });
    }

    std::vector<torch::Tensor> ema_logit_parts;
    int64_t ema_total_cands = 0;
    int ema_slot = 0;

    for (size_t ema_start = 0; ema_start < ema_order.size();
         ema_start += static_cast<size_t>(B_ema)) {
      const size_t ema_end =
          std::min(ema_order.size(), ema_start + static_cast<size_t>(B_ema));
      const int64_t B_cur = static_cast<int64_t>(ema_end - ema_start);

      int64_t max_total = 0;
      int64_t batch_cands = 0;
      for (size_t idx = ema_start; idx < ema_end; ++idx) {
        const size_t c = ema_order[idx];
        max_total = std::max(max_total, chunks[c].total_in_chunk);
        int64_t c_cnt = 0;
        for (int64_t t = 0; t < chunks[c].total_in_chunk; ++t) {
          c_cnt += chunks[c].cand_ptrs[t]
                       ? static_cast<int64_t>(chunks[c].cand_ptrs[t]->size())
                       : 0;
        }
        chunk_ema_len[c] = c_cnt;
        batch_cands += c_cnt;
      }
      if (batch_cands <= 0) {
        continue;
      }
      const int64_t L_ema =
          cfg.trim_padded_chunks ? BucketTrimmedChunkLen(max_total, L) : L;

      if (device.is_cuda() && h2d_done[ema_slot].isCreated()) {
        h2d_done[ema_slot].synchronize();
      }

      const int64_t N_ema = B_cur * L_ema;
      std::vector<const FttStepInput*> ema_steps;
      std::vector<const dune_semantic::CandidateActionData*> ema_cands;
      std::vector<std::vector<int64_t>> ema_fidx;
      ema_steps.reserve(static_cast<size_t>(N_ema));
      ema_cands.reserve(static_cast<size_t>(N_ema));
      ema_fidx.reserve(static_cast<size_t>(N_ema));

      ScalarBatchStaging& ema_sc = scalar_staging[ema_slot];
      torch::Tensor ema_ep_cpu = EnsureCpuStaging(
          &ema_sc.i64_cpu, N_ema, torch::kInt64, ema_sc.pinned);
      int64_t* ema_ep_ptr = ema_ep_cpu.data_ptr<int64_t>();

      int64_t row_off = 0;
      for (size_t idx = ema_start; idx < ema_end; ++idx) {
        const size_t c = ema_order[idx];
        const SequenceChunk& ch = chunks[c];
        for (int64_t t = 0; t < L_ema; ++t) {
          ema_steps.push_back(ch.step_ptrs[t]);
          ema_cands.push_back(ch.cand_ptrs[t]);
          ema_fidx.push_back(ch.field_indices[t]);
          ema_ep_ptr[row_off++] = ch.episode_ids[t];
        }
      }

      FttStepBatch ema_step_batch = PackFttStepBatchToDevice(
          ema_steps, device, mb_float_dtype, &actor_staging[ema_slot]);
      FttPackedCandidates ema_cands_dev = PackFttCandidatesToDevice(
          ema_cands, ema_fidx, device, mb_float_dtype, &actor_staging[ema_slot]);
      torch::Tensor ema_ep_ids_dev =
          ema_ep_cpu.view({B_cur, L_ema})
              .to(device, /*non_blocking=*/device.is_cuda());
      if (device.is_cuda()) {
        h2d_done[ema_slot].record(
            c10::cuda::getCurrentCUDAStream(device.index()));
      }
      ema_slot ^= 1;

      FttActorSequenceOutput ema_out;
      {
        open_spiel::AutocastGuard autocast_guard(
            device.type(), cfg.train_amp && device.is_cuda(),
            /*clear_cache_on_exit=*/false);
        ema_out = ema_actor->ForwardSequence(B_cur, L_ema, ema_step_batch,
                                             ema_cands_dev, ema_ep_ids_dev);
      }

      TORCH_CHECK(ema_out.cand_logits.size(0) == batch_cands,
                  "EMA precompute cand_logits size mismatch: got ",
                  ema_out.cand_logits.size(0), " expected ", batch_cands);
      for (size_t idx = ema_start; idx < ema_end; ++idx) {
        const size_t c = ema_order[idx];
        chunk_ema_beg[c] = ema_total_cands;
        ema_total_cands += chunk_ema_len[c];
      }
      ema_logit_parts.push_back(
          ema_out.cand_logits.detach().to(torch::kFloat32));
    }

    all_ema_cand_logits =
        ema_logit_parts.empty()
            ? torch::empty(
                  {0}, torch::TensorOptions().dtype(torch::kFloat32).device(device))
            : torch::cat(ema_logit_parts, /*dim=*/0);
    ema_actor->InvalidateInferenceCache();
    if (device.is_cuda()) {
      at::autocast::clear_cache();
    }
    if (kProfile) {
      t_ema_pre += elapsed_sec(tp_ema_pre0, sync_now());
    }
  }

  for (int epoch = 0; epoch < epochs_to_run; ++epoch) {
    std::mt19937_64 perm_rng = dune_seed::MakeRng64(dune_seed::DeriveSeed(
        cfg.seed, dune_seed::kDomainTrain, cfg.global_update,
        dune_seed::kStreamPPOPermutation + static_cast<uint64_t>(epoch)));
    std::shuffle(seq_order.begin(), seq_order.end(), perm_rng);

    torch::Tensor epoch_kl_t = torch::zeros({}, f64_dev);
    double epoch_weight_sum = 0.0;
    double epoch_kl_weight_sum = 0.0;

    for (size_t group_start = 0; group_start < num_mbs; group_start += accum) {
      const size_t group_end = std::min(num_mbs, group_start + accum);
      const size_t group_len = group_end - group_start;
      const float loss_scale = 1.0f / static_cast<float>(group_len);
      auto tp_zg0 = sync_now();
      optimizer.ZeroGrad(/*set_to_none=*/true);
      if (kProfile) {
        t_optim += elapsed_sec(tp_zg0, sync_now());
      }
      bool group_has_grad = false;
      double group_weight = 0.0;

      for (size_t mb_idx = group_start; mb_idx < group_end; ++mb_idx) {
        auto tp_pack0 = sync_now();
        const size_t mb_start = mb_idx * static_cast<size_t>(B_mb_target);
        PackedSequenceMicrobatch mb = PackSequenceMicrobatch(
            chunks, seq_order, mb_start, B_mb_target, L, cfg, device,
            mb_float_dtype, is_distill, use_critic, need_q_head,
            need_priv_batch, actor_staging, critic_staging, ragged_scratch,
            scalar_staging, h2d_done, staging_slot);
        if (!mb.non_empty) {
          if (kProfile) {
            t_pack_h2d += elapsed_sec(tp_pack0, sync_now());
          }
          continue;
        }
        if (kProfile) {
          t_pack_h2d += elapsed_sec(tp_pack0, sync_now());
        }

        const int64_t B_mb = mb.B_mb;
        const int64_t L_mb = mb.L_mb;
        const int64_t N = mb.N;
        const int64_t N_act = mb.N_act;
        const int64_t N_nontrivial = mb.N_nontrivial;
        const int64_t N_onpolicy_nontrivial = mb.N_onpolicy_nontrivial;
        const int64_t m_offset = mb.m_offset;
        const float valid_sum_f = mb.valid_sum_f;
        const double mb_valid_count = mb.mb_valid_count;
        const double actor_w = mb.actor_w;
        const double kl_w = mb.kl_w;
        const FttStepBatch& step_batch_dev = mb.step_batch_dev;
        const FttPackedCandidates& cands_dev = mb.cands_dev;
        const RaggedCandidateLayout& layout = mb.layout;
        const torch::Tensor& old_lp_dev = mb.old_lp_dev;
        const torch::Tensor& adv_dev = mb.adv_dev;
        const torch::Tensor& ret_dev = mb.ret_dev;
        const torch::Tensor& mc_dev = mb.mc_dev;
        const torch::Tensor& reward_dev = mb.reward_dev;
        const torch::Tensor& done_sarsa_dev = mb.done_sarsa_dev;
        const torch::Tensor& tail_v_next_dev = mb.tail_v_next_dev;
        const torch::Tensor& tail_mask_dev = mb.tail_mask_dev;
        const torch::Tensor& valid_dev = mb.valid_dev;
        const torch::Tensor& teacher_val_dev = mb.teacher_val_dev;
        const torch::Tensor& nontrivial_dev = mb.nontrivial_dev;
        const torch::Tensor& off_policy_dev = mb.off_policy_dev;
        const torch::Tensor& onpolicy_nontrivial_dev =
            mb.onpolicy_nontrivial_dev;
        const torch::Tensor& future_targets_dev = mb.future_targets_dev;
        const torch::Tensor& ep_ids_dev = mb.ep_ids_dev;
        const torch::Tensor& chosen_col_dev = mb.chosen_col_dev;
        const torch::Tensor& chosen_offset_dev = mb.chosen_offset_dev;
        const FttStepBatch& active_step_batch = mb.active_step_batch;
        const FttPrivilegedBatch& active_priv_batch = mb.active_priv_batch;
        const FttPackedCandidates& active_cands = mb.active_cands;
        const torch::Tensor& active_rows_dev = mb.active_rows_dev;
        const torch::Tensor& t_probs_grid_dev = mb.t_probs_grid_dev;

        torch::Tensor safe_ema_probs;
        torch::Tensor safe_ema_log_probs;
        if (need_ema_ref) {
          auto tp_ema_slice0 = sync_now();
          torch::NoGradGuard no_grad;
          std::vector<torch::Tensor> mb_ema_slices;
          mb_ema_slices.reserve(static_cast<size_t>(B_mb));
          for (int64_t b = 0; b < B_mb; ++b) {
            const size_t c_idx = seq_order[mb_start + b];
            if (chunk_ema_len[c_idx] > 0) {
              mb_ema_slices.push_back(all_ema_cand_logits.narrow(
                  0, chunk_ema_beg[c_idx], chunk_ema_len[c_idx]));
            }
          }
          torch::Tensor ema_cand_logits_mb =
              mb_ema_slices.empty()
                  ? torch::empty({0}, all_ema_cand_logits.options())
                  : torch::cat(mb_ema_slices, /*dim=*/0);
          TORCH_CHECK(ema_cand_logits_mb.size(0) == m_offset,
                      "EMA cand_logits microbatch slice mismatch: got ",
                      ema_cand_logits_mb.size(0), " expected ", m_offset);
          torch::Tensor ema_logits_grid = ScatterPackedToGrid(
              ema_cand_logits_mb, layout, layout.softmax_mask, neg_inf);
          torch::Tensor ema_log_probs_grid =
              torch::log_softmax(ema_logits_grid, /*dim=*/1);
          torch::Tensor ema_probs_grid =
              torch::softmax(ema_logits_grid, /*dim=*/1);
          safe_ema_probs = torch::where(
              layout.valid_mask, ema_probs_grid,
              torch::zeros_like(ema_probs_grid));
          safe_ema_log_probs = torch::where(
              layout.valid_mask, ema_log_probs_grid,
              torch::zeros_like(ema_log_probs_grid));
          if (kProfile) {
            t_ema_slice += elapsed_sec(tp_ema_slice0, sync_now());
          }
        }

        FttCriticOutput critic_out;
        torch::Tensor q_priv_ng;
        if (use_critic && is_vrpo) {
          {
            open_spiel::AutocastGuard autocast_guard(
                device.type(), cfg.train_amp && device.is_cuda(),
                /*clear_cache_on_exit=*/false);
            critic_out = critic->Forward(active_step_batch, active_priv_batch,
                                         &active_cands);
          }
          if (critic_out.q_priv.defined() && critic_out.q_priv.numel() > 0) {
            q_priv_ng = critic_out.q_priv.detach().to(torch::kFloat32);
          }
        }

        torch::Tensor vrpo_q_target_detached;

        // Phase A: Actor forward + backward (freed before Phase B critic graph).
        {
          FttActorSequenceOutput actor_out;
          auto tp_fwd0 = sync_now();
          {
            open_spiel::AutocastGuard autocast_guard(
                device.type(), cfg.train_amp && device.is_cuda(),
                /*clear_cache_on_exit=*/false);
            actor_out = actor->ForwardSequence(B_mb, L_mb, step_batch_dev,
                                               cands_dev, ep_ids_dev);
          }
          auto tp_loss0 = sync_now();
          if (kProfile) {
            t_actor_fwd += elapsed_sec(tp_fwd0, tp_loss0);
          }

          torch::Tensor cand_logits_f32 =
              actor_out.cand_logits.scalar_type() == torch::kFloat32
                  ? actor_out.cand_logits
                  : actor_out.cand_logits.to(torch::kFloat32);
          torch::Tensor logits_grid = ScatterPackedToGrid(
              cand_logits_f32, layout, layout.softmax_mask, neg_inf);
          torch::Tensor log_probs_grid =
              torch::log_softmax(logits_grid, /*dim=*/1);
          torch::Tensor probs_grid = torch::softmax(logits_grid, /*dim=*/1);
          torch::Tensor safe_probs = torch::where(
              layout.valid_mask, probs_grid, torch::zeros_like(probs_grid));
          torch::Tensor safe_log_probs = torch::where(
              layout.valid_mask, log_probs_grid,
              torch::zeros_like(log_probs_grid));
          torch::Tensor v_pub_f32 =
              actor_out.v_pub.view({N}).to(torch::kFloat32);

          torch::Tensor ent_per_row =
              -(safe_probs * safe_log_probs).sum(/*dim=*/1);
          torch::Tensor entropy_loss =
              torch::zeros({}, valid_dev.options());

          torch::Tensor safe_chosen_col = chosen_col_dev.clamp(
              0, std::max<int64_t>(0, layout.max_k - 1));
          torch::Tensor new_lp =
              safe_log_probs.gather(1, safe_chosen_col.unsqueeze(1)).squeeze(1);
          torch::Tensor log_ratio = new_lp - old_lp_dev;
          torch::Tensor approx_kl_t =
              torch::zeros({}, valid_dev.options());

          torch::Tensor policy_loss = torch::zeros({}, valid_dev.options());
          torch::Tensor v_pub_loss = torch::zeros({}, valid_dev.options());
          torch::Tensor reverse_kl_t = torch::zeros({}, valid_dev.options());
          torch::Tensor magnet_kl_t = torch::zeros({}, valid_dev.options());

          if (is_distill) {
            entropy_loss = (ent_per_row * valid_dev).sum() / valid_sum_f;
            approx_kl_t =
                ((0.5f * log_ratio.pow(2)) * valid_dev).sum() / valid_sum_f;

            torch::Tensor t_probs_grid = t_probs_grid_dev;
            torch::Tensor safe_t_probs = torch::where(
                layout.valid_mask, t_probs_grid,
                torch::zeros_like(t_probs_grid));
            torch::Tensor safe_t_log_probs = torch::where(
                layout.valid_mask,
                torch::log(t_probs_grid.clamp_min(1e-8f)),
                torch::zeros_like(t_probs_grid));
            torch::Tensor kl_per_row =
                (safe_t_probs * (safe_t_log_probs - safe_log_probs))
                    .sum(/*dim=*/1);
            policy_loss = (kl_per_row * valid_dev).sum() / valid_sum_f;
            torch::Tensor v_target_distill =
                0.5f * teacher_val_dev + 0.5f * mc_dev;
            v_pub_loss = ComputeActorPublicValueLoss(
                actor_out, v_pub_f32, v_target_distill, valid_dev, valid_sum_f,
                N, cfg);

            if (epoch == epochs_to_run - 1) {
              torch::NoGradGuard no_grad;
              torch::Tensor v64 = v_pub_f32.detach().to(torch::kFloat64);
              torch::Tensor mc64 = mc_dev.to(torch::kFloat64);
              torch::Tensor w64 = valid_dev.to(torch::kFloat64);
              torch::Tensor res64 = mc64 - v64;
              distill_mc_sum.add_((mc64 * w64).sum());
              distill_mc_sq.add_((mc64.pow(2) * w64).sum());
              distill_res_sum.add_((res64 * w64).sum());
              distill_res_sq.add_((res64.pow(2) * w64).sum());
              distill_cnt.add_(w64.sum());
            }
          } else {
            v_pub_loss = ComputeActorPublicValueLoss(
                actor_out, v_pub_f32, ret_dev, valid_dev, valid_sum_f, N, cfg);

            const float nt_sum_f =
                std::max(1.0f, static_cast<float>(N_nontrivial));
            const float onp_nt_sum_f =
                std::max(1.0f, static_cast<float>(N_onpolicy_nontrivial));

            torch::Tensor actor_adv = adv_dev;
            if (is_vrpo && use_critic && q_priv_ng.defined()) {
              VrpoExpectedSarsaResult sarsa = ComputeVrpoExpectedSarsa(
                  q_priv_ng, cand_logits_f32.detach(), cands_dev.row_idx,
                  cands_dev.row_offsets, chosen_offset_dev, reward_dev,
                  done_sarsa_dev, static_cast<float>(cfg.gamma));

              // Restore bootstrap at non-terminal chunk tail boundaries without cross-seq leakage.
              vrpo_q_target_detached =
                  (sarsa.q_targets +
                   static_cast<float>(cfg.gamma) * tail_mask_dev *
                       tail_v_next_dev)
                      .detach();

              if (N_nontrivial >= 2) {
                torch::Tensor a_mean =
                    (sarsa.adv_vrpo * nontrivial_dev).sum() / nt_sum_f;
                torch::Tensor a_var =
                    ((sarsa.adv_vrpo - a_mean).pow(2) * nontrivial_dev).sum() /
                    nt_sum_f;
                actor_adv =
                    (sarsa.adv_vrpo - a_mean) / torch::sqrt(a_var + 1e-8f);
              } else {
                actor_adv = sarsa.adv_vrpo;
              }
            }

            if (N_nontrivial > 0) {
              entropy_loss =
                  (ent_per_row * nontrivial_dev).sum() / nt_sum_f;

              policy_loss = ComputePpoPolicySurrogateLoss(
                  log_ratio, actor_adv, nontrivial_dev, off_policy_dev,
                  nt_sum_f, cfg);

              if (need_ema_ref) {
                if (cfg.reverse_kl_coef > 0.0) {
                  torch::Tensor rkl_per_row =
                      (safe_probs * (safe_log_probs - safe_ema_log_probs))
                          .sum(/*dim=*/1);
                  reverse_kl_t =
                      (rkl_per_row * nontrivial_dev).sum() / nt_sum_f;
                }
                if (cfg.ema_magnet_kl_coef > 0.0) {
                  torch::Tensor mkl_per_row =
                      (safe_ema_probs * (safe_ema_log_probs - safe_log_probs))
                          .sum(/*dim=*/1);
                  magnet_kl_t =
                      (mkl_per_row * nontrivial_dev).sum() / nt_sum_f;
                }
              }

              if (N_onpolicy_nontrivial > 0) {
                approx_kl_t =
                    ((0.5f * log_ratio.pow(2)) * onpolicy_nontrivial_dev)
                        .sum() /
                    onp_nt_sum_f;
              }
            }
          }

          torch::Tensor aux_loss = ComputeActorFutureReadoutLoss(
              actor_out, future_targets_dev, valid_dev, valid_sum_f, N, cfg);

          torch::Tensor belief_loss = torch::zeros({}, valid_dev.options());
          if (need_opponent_belief &&
              actor_out.opponent_belief_logits.defined()) {
            belief_loss = ComputeActorOpponentBeliefLoss(
                actor_out, active_priv_batch, active_rows_dev, N, N_act,
                valid_dev);
          }

          torch::Tensor actor_total_loss =
              policy_loss + static_cast<float>(cfg.value_coef) * v_pub_loss;
          if (!is_distill) {
            actor_total_loss =
                actor_total_loss -
                static_cast<float>(effective_entropy_coef) * entropy_loss +
                static_cast<float>(cfg.reverse_kl_coef) * reverse_kl_t +
                static_cast<float>(cfg.ema_magnet_kl_coef) * magnet_kl_t;
          }
          if (cfg.future_readout_coef > 0.0 &&
              actor_out.future_readout.defined()) {
            actor_total_loss =
                actor_total_loss +
                static_cast<float>(cfg.future_readout_coef) * aux_loss;
          }
          if (need_opponent_belief &&
              actor_out.opponent_belief_logits.defined()) {
            actor_total_loss =
                actor_total_loss +
                static_cast<float>(cfg.opponent_belief_coef) * belief_loss;
          }

          {
            torch::NoGradGuard no_grad;
            acc_ploss.add_(policy_loss.detach().to(torch::kFloat64), actor_w);
            acc_vloss.add_(v_pub_loss.detach().to(torch::kFloat64),
                           mb_valid_count);
            acc_aux_loss.add_(aux_loss.detach().to(torch::kFloat64),
                              mb_valid_count);
            acc_belief_loss.add_(belief_loss.detach().to(torch::kFloat64),
                                 mb_valid_count);
            acc_entropy.add_(entropy_loss.detach().to(torch::kFloat64),
                             actor_w);
            acc_approx_kl.add_(approx_kl_t.detach().to(torch::kFloat64), kl_w);
            epoch_kl_t.add_(approx_kl_t.detach().to(torch::kFloat64), kl_w);
            acc_rev_kl.add_(reverse_kl_t.detach().to(torch::kFloat64), actor_w);
            acc_mag_kl.add_(magnet_kl_t.detach().to(torch::kFloat64), actor_w);
            acc_loss.add_(actor_total_loss.detach().to(torch::kFloat64),
                          mb_valid_count);
          }

          auto tp_bwd0 = sync_now();
          if (kProfile) {
            t_loss += elapsed_sec(tp_loss0, tp_bwd0);
          }
          (actor_total_loss * loss_scale).backward();
          if (kProfile) {
            t_actor_bwd += elapsed_sec(tp_bwd0, sync_now());
          }
        }

        // Phase B: Critic backward directly on single-pass active-row critic_out.
        if (use_critic) {
          if (!is_vrpo) {
            open_spiel::AutocastGuard autocast_guard(
                device.type(), cfg.train_amp && device.is_cuda(),
                /*clear_cache_on_exit=*/false);
            critic_out = critic->Forward(
                active_step_batch, active_priv_batch,
                need_q_head ? &active_cands : nullptr);
          }
          torch::Tensor v_priv_f32 = critic_out.v_priv.to(torch::kFloat32);
          torch::Tensor ret_active =
              (N_act == N) ? ret_dev : ret_dev.index_select(0, active_rows_dev);
          torch::Tensor mc_active =
              (N_act == N) ? mc_dev : mc_dev.index_select(0, active_rows_dev);
          torch::Tensor v_target_active = is_distill ? mc_active : ret_active;
          torch::Tensor v_priv_loss =
              0.5f * (v_priv_f32 - v_target_active).pow(2).mean();

          torch::Tensor q_loss = torch::zeros({}, v_priv_loss.options());
          if (critic_out.q_priv.defined() && critic_out.q_priv.numel() > 0) {
            torch::Tensor q_f32 = critic_out.q_priv.to(torch::kFloat32);
            torch::Tensor chosen_offset_active =
                (N_act == N)
                    ? chosen_offset_dev
                    : chosen_offset_dev.index_select(0, active_rows_dev);
            torch::Tensor chosen_q_grad =
                q_f32.index_select(0, chosen_offset_active);
            if (is_distill) {
              q_loss = 0.5f * (chosen_q_grad - mc_active).pow(2).mean();
            } else if (is_vrpo && vrpo_q_target_detached.defined()) {
              torch::Tensor vrpo_q_target_active =
                  (N_act == N)
                      ? vrpo_q_target_detached
                      : vrpo_q_target_detached.index_select(0, active_rows_dev);
              torch::Tensor q_target_blended =
                  0.5f * vrpo_q_target_active + 0.5f * mc_active;
              q_loss = 0.5f * (chosen_q_grad - q_target_blended).pow(2).mean();
            }
          }

          torch::Tensor critic_total_loss =
              static_cast<float>(cfg.value_coef) * v_priv_loss +
              static_cast<float>(cfg.q_coef) * q_loss;

          {
            torch::NoGradGuard no_grad;
            acc_vloss.add_(v_priv_loss.detach().to(torch::kFloat64),
                           mb_valid_count);
            acc_qloss.add_(q_loss.detach().to(torch::kFloat64),
                           mb_valid_count);
            acc_loss.add_(critic_total_loss.detach().to(torch::kFloat64),
                          mb_valid_count);
          }

          (critic_total_loss * loss_scale).backward();
        }

        group_has_grad = true;
        group_weight += mb_valid_count;
        sum_weight += mb_valid_count;
        sum_actor_weight += actor_w;
        sum_kl_weight += kl_w;
        epoch_weight_sum += mb_valid_count;
        epoch_kl_weight_sum += kl_w;
        stats.minibatches_run += 1;
      }

      if (group_has_grad) {
        auto tp_opt0 = sync_now();
        const double gnorm = optimizer.ClipGradNorm(cfg.grad_clip_norm);
        SPIEL_CHECK_TRUE(std::isfinite(gnorm));
        optimizer.Step();
        if (device.is_cuda()) {
          at::autocast::clear_cache();
        }
        if (kProfile) {
          t_optim += elapsed_sec(tp_opt0, sync_now());
        }
        sum_gnorm += gnorm * group_weight;
      }
    }

    torch::Tensor epoch_metrics_cpu =
        torch::stack({acc_loss, acc_ploss, acc_vloss, acc_qloss, acc_entropy,
                      acc_approx_kl, acc_rev_kl, acc_mag_kl, acc_aux_loss,
                      acc_belief_loss, epoch_kl_t})
            .to(torch::kCPU);
    const double* em = epoch_metrics_cpu.data_ptr<double>();
    for (int i = 0; i < 11; ++i) {
      if (!std::isfinite(em[i])) {
        std::ostringstream err;
        err << "RunFttUpdate non-finite metric at update=" << cfg.global_update
            << " epoch=" << epoch << " metric_idx=" << i << " val=" << em[i];
        SpielFatalError(err.str());
      }
    }
    for (int i = 0; i < 10; ++i) {
      last_em[i] = em[i];
    }
    const double epoch_kl_sum = em[10];

    stats.epochs_run += 1;
    if (!is_distill && cfg.target_kl > 0.0 && epoch_kl_weight_sum > 0.0) {
      const double epoch_kl = epoch_kl_sum / epoch_kl_weight_sum;
      if (epoch_kl > 1.5 * cfg.target_kl) {
        stats.early_stopped = true;
        break;
      }
    }
  }

  if (sum_weight > 0.0) {
    stats.loss = last_em[0] / sum_weight;
    stats.value_loss = last_em[2] / sum_weight;
    stats.q_loss = last_em[3] / sum_weight;
    stats.aux_loss = last_em[8] / sum_weight;
    stats.opponent_belief_loss = last_em[9] / sum_weight;
    stats.grad_norm = sum_gnorm / sum_weight;
  }
  if (sum_actor_weight > 0.0) {
    stats.policy_loss = last_em[1] / sum_actor_weight;
    stats.entropy = last_em[4] / sum_actor_weight;
    stats.reverse_kl = last_em[6] / sum_actor_weight;
    stats.magnet_kl = last_em[7] / sum_actor_weight;
  }
  if (sum_kl_weight > 0.0) {
    stats.approx_kl = last_em[5] / sum_kl_weight;
  }

  if (is_distill) {
    torch::NoGradGuard no_grad;
    torch::Tensor d_cpu =
        torch::stack({distill_mc_sum, distill_mc_sq, distill_res_sum,
                      distill_res_sq, distill_cnt})
            .to(torch::kCPU);
    const double* dp = d_cpu.data_ptr<double>();
    const double mc_sum = dp[0];
    const double mc_sq = dp[1];
    const double res_sum = dp[2];
    const double res_sq = dp[3];
    const double cnt = dp[4];
    if (cnt > 0.5) {
      stats.mean_v_minus_g = -res_sum / cnt;
      const double mc_mean = mc_sum / cnt;
      const double res_mean = res_sum / cnt;
      const double ret_var =
          std::max(0.0, mc_sq / cnt - mc_mean * mc_mean);
      const double res_var =
          std::max(0.0, res_sq / cnt - res_mean * res_mean);
      stats.expl_var = (ret_var > 1e-12) ? (1.0 - res_var / ret_var) : 0.0;
    }
  }

  if (cfg.enable_ema_tracking && ema_actor != nullptr) {
    auto tp_ema_upd0 = sync_now();
    const double step_d =
        static_cast<double>(std::max<int64_t>(1, cfg.global_update));
    const double eff_decay =
        std::min(cfg.ema_decay, (1.0 + step_d) / (10.0 + step_d));
    ema_actor->UpdateEmaFrom(*actor, eff_decay);
    if (kProfile) {
      t_optim += elapsed_sec(tp_ema_upd0, sync_now());
    }
  }

  if (device.is_cuda()) {
    auto tp_cc0 = sync_now();
    at::autocast::clear_cache();
    if (kProfile) {
      t_optim += elapsed_sec(tp_cc0, sync_now());
    }
  }

  if (kProfile) {
    const double prof_sum = t_gae_chunk + t_ema_pre + t_pack_h2d + t_ema_slice +
                            t_actor_fwd + t_loss + t_actor_bwd + t_optim;
    char prof_buf[512];
    std::snprintf(
        prof_buf, sizeof(prof_buf),
        "[FTT_PROFILE] mb=%d accum=%zu chunks=%zu | gae_chunk=%.3fs "
        "ema_pre=%.3fs pack_h2d=%.3fs ema_slice=%.3fs actor_fwd=%.3fs "
        "loss=%.3fs actor_bwd=%.3fs optim=%.3fs | sum=%.3fs\n",
        B_mb_target, accum, chunks.size(), t_gae_chunk, t_ema_pre, t_pack_h2d,
        t_ema_slice, t_actor_fwd, t_loss, t_actor_bwd, t_optim, prof_sum);
    std::cout << prof_buf << std::flush;
  }

  return stats;
}

FttPreUpdateDiagnostics ComputeFttPreUpdateDiagnostics(
    const std::vector<FttEpisodeSeatTrajectory>& trajectories,
    const FttUpdateConfig& cfg,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    torch::Device device,
    int max_grad_microbatches) {
  SPIEL_CHECK_TRUE(actor != nullptr);
  ZeroActorGrads(actor);
  const bool was_training = actor->is_training();

  FttPreUpdateDiagnostics diag;
  const int B_mb_target = std::max(1, cfg.microbatch_seqs);
  const bool is_distill = (cfg.mode == "distill");
  const bool need_opponent_belief =
      (cfg.opponent_belief_coef > 0.0) && actor->HasOpponentBeliefHead();
  const torch::ScalarType mb_float_dtype =
      (cfg.train_amp && device.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;

  FttStagingBuffers actor_staging[2];
  FttStagingBuffers critic_staging[2];
  RaggedLayoutScratch ragged_scratch[2];
  ScalarBatchStaging scalar_staging[2];
  c10::cuda::CUDAEvent h2d_done[2];
  for (int s = 0; s < 2; ++s) {
    actor_staging[s].pinned = device.is_cuda();
    critic_staging[s].pinned = device.is_cuda();
    ragged_scratch[s].pinned = device.is_cuda();
    scalar_staging[s].pinned = device.is_cuda();
  }

  const ChunkDummyData dummy{};
  const PreparedFttChunks prepared = PrepareFttRolloutChunks(
      trajectories, cfg, actor, /*critic=*/nullptr, device, mb_float_dtype,
      is_distill, /*use_critic=*/false, &actor_staging[0], &critic_staging[0],
      dummy);
  const std::vector<SequenceChunk>& chunks = prepared.chunks;
  const int L = prepared.L;

  if (chunks.empty() || prepared.valid_steps == 0) {
    ZeroActorGrads(actor);
    if (was_training) {
      actor->train();
    } else {
      actor->eval();
    }
    return diag;
  }

  std::vector<size_t> seq_order(chunks.size());
  std::iota(seq_order.begin(), seq_order.end(), 0);
  const size_t num_mbs =
      (seq_order.size() + static_cast<size_t>(B_mb_target) - 1) /
      static_cast<size_t>(B_mb_target);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  int staging_slot = 0;

  // Pass 1: Epoch-0 collector-vs-learner parity over ALL rollout chunks.
  if (!is_distill) {
    actor->eval();
    torch::NoGradGuard no_grad;
    std::vector<float> all_log_ratio;
    std::vector<float> all_ent;
    std::vector<float> all_adv;

    for (size_t mb_idx = 0; mb_idx < num_mbs; ++mb_idx) {
      const size_t mb_start = mb_idx * static_cast<size_t>(B_mb_target);
      PackedSequenceMicrobatch mb = PackSequenceMicrobatch(
          chunks, seq_order, mb_start, B_mb_target, L, cfg, device,
          mb_float_dtype, /*is_distill=*/false, /*use_critic=*/false,
          /*need_q_head=*/false, /*need_priv_batch=*/false, actor_staging,
          critic_staging, ragged_scratch, scalar_staging, h2d_done,
          staging_slot);
      if (!mb.non_empty || mb.N_onpolicy_nontrivial <= 0) {
        continue;
      }

      FttActorSequenceOutput actor_out;
      {
        open_spiel::AutocastGuard autocast_guard(
            device.type(), cfg.train_amp && device.is_cuda(),
            /*clear_cache_on_exit=*/false);
        actor_out = actor->ForwardSequence(
            mb.B_mb, mb.L_mb, mb.step_batch_dev, mb.cands_dev, mb.ep_ids_dev);
      }
      torch::Tensor cand_logits_f32 =
          actor_out.cand_logits.scalar_type() == torch::kFloat32
              ? actor_out.cand_logits
              : actor_out.cand_logits.to(torch::kFloat32);
      torch::Tensor logits_grid = ScatterPackedToGrid(
          cand_logits_f32, mb.layout, mb.layout.softmax_mask, neg_inf);
      torch::Tensor log_probs_grid = torch::log_softmax(logits_grid, /*dim=*/1);
      torch::Tensor probs_grid = torch::softmax(logits_grid, /*dim=*/1);
      torch::Tensor safe_probs = torch::where(
          mb.layout.valid_mask, probs_grid, torch::zeros_like(probs_grid));
      torch::Tensor safe_log_probs = torch::where(
          mb.layout.valid_mask, log_probs_grid,
          torch::zeros_like(log_probs_grid));
      torch::Tensor ent_per_row = -(safe_probs * safe_log_probs).sum(/*dim=*/1);
      torch::Tensor safe_chosen_col = mb.chosen_col_dev.clamp(
          0, std::max<int64_t>(0, mb.layout.max_k - 1));
      torch::Tensor new_lp =
          safe_log_probs.gather(1, safe_chosen_col.unsqueeze(1)).squeeze(1);
      torch::Tensor log_ratio = new_lp - mb.old_lp_dev;

      torch::Tensor mask = mb.onpolicy_nontrivial_dev > 0.5f;
      torch::Tensor lr_cpu =
          log_ratio.masked_select(mask).to(torch::kCPU, torch::kFloat32).contiguous();
      torch::Tensor ent_cpu =
          ent_per_row.masked_select(mask).to(torch::kCPU, torch::kFloat32).contiguous();
      torch::Tensor adv_cpu =
          mb.adv_dev.masked_select(mask).to(torch::kCPU, torch::kFloat32).contiguous();

      const int64_t cnt = lr_cpu.numel();
      if (cnt > 0) {
        const float* lr_p = lr_cpu.data_ptr<float>();
        const float* ent_p = ent_cpu.data_ptr<float>();
        const float* adv_p = adv_cpu.data_ptr<float>();
        all_log_ratio.insert(all_log_ratio.end(), lr_p, lr_p + cnt);
        all_ent.insert(all_ent.end(), ent_p, ent_p + cnt);
        all_adv.insert(all_adv.end(), adv_p, adv_p + cnt);
      }
    }

    const int64_t total_steps = static_cast<int64_t>(all_log_ratio.size());
    diag.onpolicy_nontrivial_steps = total_steps;
    if (total_steps > 0) {
      torch::Tensor ent_t =
          torch::from_blob(all_ent.data(), {total_steps}, torch::kFloat32);
      diag.entropy_q75_threshold =
          torch::quantile(ent_t.to(torch::kFloat64), 0.75).item<double>();

      double sum_kl = 0.0;
      double max_abs_lr = 0.0;
      const double hi_thresh = 1.0 + cfg.ppo_clip_eps;
      const double lo_thresh = 1.0 - cfg.ppo_clip_eps;

      for (int64_t i = 0; i < total_steps; ++i) {
        const double lr_v = static_cast<double>(all_log_ratio[i]);
        const double ent_v = static_cast<double>(all_ent[i]);
        const double adv_v = static_cast<double>(all_adv[i]);
        sum_kl += 0.5 * lr_v * lr_v;
        max_abs_lr = std::max(max_abs_lr, std::abs(lr_v));

        const double clamped_lr = std::clamp(lr_v, -20.0, 20.0);
        const double ratio = std::exp(clamped_lr);
        const bool is_hi = (ratio > hi_thresh);
        const bool is_lo = (ratio < lo_thresh);
        const bool in_q4 = (ent_v >= diag.entropy_q75_threshold);

        if (adv_v > 0.0) {
          ++diag.pos_adv_steps;
          if (is_hi) ++diag.pos_adv_clip_hi;
          if (is_lo) ++diag.pos_adv_clip_lo;
          if (in_q4) {
            ++diag.q4_pos_adv_steps;
            if (is_hi) ++diag.q4_pos_adv_clip_hi;
            if (is_lo) ++diag.q4_pos_adv_clip_lo;
          }
        } else if (adv_v < 0.0) {
          ++diag.neg_adv_steps;
          if (is_hi) ++diag.neg_adv_clip_hi;
          if (is_lo) ++diag.neg_adv_clip_lo;
          if (in_q4) {
            ++diag.q4_neg_adv_steps;
            if (is_hi) ++diag.q4_neg_adv_clip_hi;
            if (is_lo) ++diag.q4_neg_adv_clip_lo;
          }
        }
      }
      diag.epoch0_approx_kl = sum_kl / static_cast<double>(total_steps);
      diag.epoch0_max_abs_log_ratio = max_abs_lr;
    }
  }

  // Pass 2: Shared-trunk gradient interference & head norms.
  std::vector<torch::Tensor> trunk_params;
  std::vector<torch::Tensor> policy_head_params;
  std::vector<torch::Tensor> value_head_params;
  for (const auto& item : actor->named_parameters(/*recurse=*/true)) {
    const std::string& name = item.key();
    const torch::Tensor& p = item.value();
    if (!p.defined() || !p.requires_grad()) {
      continue;
    }
    if (HasActorSubmodulePrefix(name, "encoder.") ||
        HasActorSubmodulePrefix(name, "blocks.") ||
        HasActorSubmodulePrefix(name, "final_norm.")) {
      trunk_params.push_back(p);
    } else if (HasActorSubmodulePrefix(name, "action_head.")) {
      policy_head_params.push_back(p);
    } else if (HasActorSubmodulePrefix(name, "value_fc1.") ||
               HasActorSubmodulePrefix(name, "value_out.") ||
               HasActorSubmodulePrefix(name, "cat_value_out.")) {
      value_head_params.push_back(p);
    }
  }

  auto compute_param_l2 = [](const std::vector<torch::Tensor>& params) -> double {
    torch::NoGradGuard no_grad;
    double sq = 0.0;
    for (const auto& p : params) {
      sq += p.detach().to(torch::kFloat64).pow(2).sum().item<double>();
    }
    return std::sqrt(sq);
  };
  diag.policy_head_param_norm = compute_param_l2(policy_head_params);
  diag.value_head_param_norm = compute_param_l2(value_head_params);

  auto make_zero_accs = [&](const std::vector<torch::Tensor>& params) {
    std::vector<torch::Tensor> accs;
    accs.reserve(params.size());
    const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
    for (const auto& p : params) {
      accs.push_back(torch::zeros_like(p, opts));
    }
    return accs;
  };
  std::vector<torch::Tensor> acc_trunk_pi = make_zero_accs(trunk_params);
  std::vector<torch::Tensor> acc_trunk_v = make_zero_accs(trunk_params);
  std::vector<torch::Tensor> acc_trunk_fut = make_zero_accs(trunk_params);
  std::vector<torch::Tensor> acc_trunk_bel = make_zero_accs(trunk_params);
  std::vector<torch::Tensor> acc_pi_head = make_zero_accs(policy_head_params);
  std::vector<torch::Tensor> acc_v_head = make_zero_accs(value_head_params);

  auto accum_grads = [](const std::vector<torch::Tensor>& params,
                        std::vector<torch::Tensor>& accs) {
    torch::NoGradGuard no_grad;
    for (size_t i = 0; i < params.size(); ++i) {
      if (params[i].grad().defined()) {
        accs[i].add_(params[i].grad().detach().to(torch::kFloat64));
      }
    }
  };

  actor->train();
  const int64_t grad_limit = std::max<int64_t>(1, max_grad_microbatches);
  enum class TermKind { kPolicy, kValue, kFuture, kBelief };

  for (size_t mb_idx = 0; mb_idx < num_mbs; ++mb_idx) {
    if (diag.grad_microbatches_used >= grad_limit) {
      break;
    }
    const size_t mb_start = mb_idx * static_cast<size_t>(B_mb_target);
    PackedSequenceMicrobatch mb = PackSequenceMicrobatch(
        chunks, seq_order, mb_start, B_mb_target, L, cfg, device,
        mb_float_dtype, is_distill, /*use_critic=*/false,
        /*need_q_head=*/false, need_opponent_belief, actor_staging,
        critic_staging, ragged_scratch, scalar_staging, h2d_done, staging_slot);
    if (!mb.non_empty) {
      continue;
    }

    FttActorSequenceOutput actor_out;
    {
      open_spiel::AutocastGuard autocast_guard(
          device.type(), cfg.train_amp && device.is_cuda(),
          /*clear_cache_on_exit=*/false);
      actor_out = actor->ForwardSequence(
          mb.B_mb, mb.L_mb, mb.step_batch_dev, mb.cands_dev, mb.ep_ids_dev);
    }

    torch::Tensor cand_logits_f32 =
        actor_out.cand_logits.scalar_type() == torch::kFloat32
            ? actor_out.cand_logits
            : actor_out.cand_logits.to(torch::kFloat32);
    torch::Tensor logits_grid = ScatterPackedToGrid(
        cand_logits_f32, mb.layout, mb.layout.softmax_mask, neg_inf);
    torch::Tensor log_probs_grid = torch::log_softmax(logits_grid, /*dim=*/1);
    torch::Tensor safe_log_probs = torch::where(
        mb.layout.valid_mask, log_probs_grid,
        torch::zeros_like(log_probs_grid));
    torch::Tensor v_pub_f32 =
        actor_out.v_pub.view({mb.N}).to(torch::kFloat32);

    torch::Tensor policy_loss = torch::zeros({}, mb.valid_dev.options());
    torch::Tensor v_pub_loss = torch::zeros({}, mb.valid_dev.options());
    if (is_distill) {
      torch::Tensor t_probs_grid = mb.t_probs_grid_dev;
      torch::Tensor safe_t_probs = torch::where(
          mb.layout.valid_mask, t_probs_grid, torch::zeros_like(t_probs_grid));
      torch::Tensor safe_t_log_probs = torch::where(
          mb.layout.valid_mask, torch::log(t_probs_grid.clamp_min(1e-8f)),
          torch::zeros_like(t_probs_grid));
      torch::Tensor kl_per_row =
          (safe_t_probs * (safe_t_log_probs - safe_log_probs)).sum(/*dim=*/1);
      policy_loss = (kl_per_row * mb.valid_dev).sum() / mb.valid_sum_f;
      torch::Tensor v_target_distill =
          0.5f * mb.teacher_val_dev + 0.5f * mb.mc_dev;
      v_pub_loss = ComputeActorPublicValueLoss(
          actor_out, v_pub_f32, v_target_distill, mb.valid_dev, mb.valid_sum_f,
          mb.N, cfg);
    } else {
      v_pub_loss = ComputeActorPublicValueLoss(
          actor_out, v_pub_f32, mb.ret_dev, mb.valid_dev, mb.valid_sum_f,
          mb.N, cfg);
      if (mb.N_nontrivial > 0) {
        const float nt_sum_f =
            std::max(1.0f, static_cast<float>(mb.N_nontrivial));
        torch::Tensor safe_chosen_col = mb.chosen_col_dev.clamp(
            0, std::max<int64_t>(0, mb.layout.max_k - 1));
        torch::Tensor new_lp =
            safe_log_probs.gather(1, safe_chosen_col.unsqueeze(1)).squeeze(1);
        torch::Tensor log_ratio = new_lp - mb.old_lp_dev;
        policy_loss = ComputePpoPolicySurrogateLoss(
            log_ratio, mb.adv_dev, mb.nontrivial_dev, mb.off_policy_dev,
            nt_sum_f, cfg);
      }
    }

    torch::Tensor scaled_value_loss =
        static_cast<float>(cfg.value_coef) * v_pub_loss;
    torch::Tensor scaled_future_loss =
        static_cast<float>(cfg.future_readout_coef) *
        ComputeActorFutureReadoutLoss(actor_out, mb.future_targets_dev,
                                      mb.valid_dev, mb.valid_sum_f, mb.N, cfg);
    torch::Tensor scaled_belief_loss = torch::zeros({}, mb.valid_dev.options());
    if (need_opponent_belief && actor_out.opponent_belief_logits.defined()) {
      scaled_belief_loss =
          static_cast<float>(cfg.opponent_belief_coef) *
          ComputeActorOpponentBeliefLoss(actor_out, mb.active_priv_batch,
                                         mb.active_rows_dev, mb.N, mb.N_act,
                                         mb.valid_dev);
    }

    std::vector<std::pair<TermKind, torch::Tensor>> active_terms;
    if (policy_loss.defined() && policy_loss.requires_grad()) {
      active_terms.emplace_back(TermKind::kPolicy, policy_loss);
    }
    if (cfg.value_coef > 0.0 && scaled_value_loss.defined() &&
        scaled_value_loss.requires_grad()) {
      active_terms.emplace_back(TermKind::kValue, scaled_value_loss);
    }
    if (cfg.future_readout_coef > 0.0 && scaled_future_loss.defined() &&
        scaled_future_loss.requires_grad()) {
      active_terms.emplace_back(TermKind::kFuture, scaled_future_loss);
    }
    if (need_opponent_belief && scaled_belief_loss.defined() &&
        scaled_belief_loss.requires_grad()) {
      active_terms.emplace_back(TermKind::kBelief, scaled_belief_loss);
    }

    for (size_t idx = 0; idx < active_terms.size(); ++idx) {
      ZeroActorGrads(actor);
      const bool retain = (idx + 1 < active_terms.size());
      active_terms[idx].second.backward(/*gradient=*/{}, /*keep_graph=*/retain);
      switch (active_terms[idx].first) {
        case TermKind::kPolicy:
          accum_grads(trunk_params, acc_trunk_pi);
          accum_grads(policy_head_params, acc_pi_head);
          break;
        case TermKind::kValue:
          accum_grads(trunk_params, acc_trunk_v);
          accum_grads(value_head_params, acc_v_head);
          break;
        case TermKind::kFuture:
          accum_grads(trunk_params, acc_trunk_fut);
          break;
        case TermKind::kBelief:
          accum_grads(trunk_params, acc_trunk_bel);
          break;
      }
    }
    ZeroActorGrads(actor);
    ++diag.grad_microbatches_used;
  }

  if (diag.grad_microbatches_used > 0) {
    torch::NoGradGuard no_grad;
    const double inv_m = 1.0 / static_cast<double>(diag.grad_microbatches_used);
    auto scale_and_norm = [inv_m](std::vector<torch::Tensor>& accs) -> double {
      double sq = 0.0;
      for (auto& t : accs) {
        t.mul_(inv_m);
        sq += t.pow(2).sum().item<double>();
      }
      return std::sqrt(sq);
    };
    auto cosine_sim = [](const std::vector<torch::Tensor>& a, double norm_a,
                         const std::vector<torch::Tensor>& b,
                         double norm_b) -> double {
      if (norm_a <= 1e-12 || norm_b <= 1e-12) {
        return 0.0;
      }
      double dot = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        dot += (a[i] * b[i]).sum().item<double>();
      }
      return std::clamp(dot / (norm_a * norm_b), -1.0, 1.0);
    };

    diag.trunk_grad_norm_policy = scale_and_norm(acc_trunk_pi);
    diag.trunk_grad_norm_value = scale_and_norm(acc_trunk_v);
    diag.trunk_grad_norm_future = scale_and_norm(acc_trunk_fut);
    diag.trunk_grad_norm_belief = scale_and_norm(acc_trunk_bel);
    diag.policy_head_grad_norm = scale_and_norm(acc_pi_head);
    diag.value_head_grad_norm = scale_and_norm(acc_v_head);

    const double pi_denom = std::max(diag.trunk_grad_norm_policy, 1e-12);
    diag.ratio_value_to_policy = diag.trunk_grad_norm_value / pi_denom;
    diag.ratio_future_to_policy = diag.trunk_grad_norm_future / pi_denom;
    diag.ratio_belief_to_policy = diag.trunk_grad_norm_belief / pi_denom;

    diag.cos_value_policy = cosine_sim(
        acc_trunk_v, diag.trunk_grad_norm_value, acc_trunk_pi,
        diag.trunk_grad_norm_policy);
    diag.cos_future_policy = cosine_sim(
        acc_trunk_fut, diag.trunk_grad_norm_future, acc_trunk_pi,
        diag.trunk_grad_norm_policy);
    diag.cos_belief_policy = cosine_sim(
        acc_trunk_bel, diag.trunk_grad_norm_belief, acc_trunk_pi,
        diag.trunk_grad_norm_policy);
  }

  ZeroActorGrads(actor);
  if (was_training) {
    actor->train();
  } else {
    actor->eval();
  }
  if (device.is_cuda()) {
    at::autocast::clear_cache();
  }
  return diag;
}

}  // namespace dune_ftt
}  // namespace open_spiel
