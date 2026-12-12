#include "open_spiel/examples/dune_ftt_network_internal.h"

#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"
#include "open_spiel/examples/dune_hl_gauss.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

void CopyNamedModuleParams(const torch::nn::Module& src,
                           torch::nn::Module& dst) {
  torch::NoGradGuard no_grad;
  auto src_params = src.named_parameters(/*recurse=*/true);
  for (auto& item : dst.named_parameters(/*recurse=*/true)) {
    const auto* src_t = src_params.find(item.key());
    TORCH_CHECK(src_t != nullptr,
                "CopyNamedModuleParams: missing source parameter ", item.key());
    item.value().copy_(
        src_t->to(item.value().device(), item.value().scalar_type()));
  }
  auto src_buffers = src.named_buffers(/*recurse=*/true);
  for (auto& item : dst.named_buffers(/*recurse=*/true)) {
    const auto* src_b = src_buffers.find(item.key());
    TORCH_CHECK(src_b != nullptr,
                "CopyNamedModuleParams: missing source buffer ", item.key());
    item.value().copy_(
        src_b->to(item.value().device(), item.value().scalar_type()));
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// DuneFttActorImpl
// ---------------------------------------------------------------------------
DuneFttActorImpl::DuneFttActorImpl(const FttConfig& cfg) : cfg_(cfg) {
  TORCH_CHECK(cfg_.categorical_value_bins == 0 ||
                  cfg_.categorical_value_bins >= 2,
              "DuneFttActorImpl requires categorical_value_bins == 0 or >= 2, got ",
              cfg_.categorical_value_bins);
  TORCH_CHECK(cfg_.categorical_value_max > cfg_.categorical_value_min,
              "DuneFttActorImpl requires categorical_value_max > categorical_value_min");
  TORCH_CHECK(cfg_.future_readout_dim >= 0,
              "DuneFttActorImpl requires future_readout_dim >= 0, got ",
              cfg_.future_readout_dim);
  encoder = register_module("encoder",
                            DuneFttFieldEncoder(cfg_, /*is_critic=*/false));
  blocks = register_module("blocks", torch::nn::ModuleList());
  for (int64_t l = 0; l < cfg_.num_layers; ++l) {
    blocks->push_back(FttBlock(cfg_));
  }
  final_norm = register_module("final_norm", RmsNorm(cfg_.d_model));
  value_fc1 = register_module(
      "value_fc1", torch::nn::Linear(cfg_.d_model, cfg_.d_model));
  if (HasCategoricalValueHead()) {
    cat_value_out = register_module(
        "cat_value_out",
        torch::nn::Linear(cfg_.d_model, cfg_.categorical_value_bins));
    InitHeadOutLinear(cat_value_out);
    cat_value_centers = register_buffer(
        "cat_value_centers",
        hl_gauss::MakeBinCenters(
            static_cast<int>(cfg_.categorical_value_bins),
            cfg_.categorical_value_min, cfg_.categorical_value_max,
            torch::kCPU));
  } else {
    value_out = register_module("value_out", torch::nn::Linear(cfg_.d_model, 1));
    InitHeadOutLinear(value_out);
  }
  action_head = register_module("action_head", DuneFttActionHead(cfg_));
  if (HasFutureReadoutHead()) {
    future_readout_out = register_module(
        "future_readout_out",
        torch::nn::Linear(cfg_.d_model, cfg_.future_readout_dim));
    InitHeadOutLinear(future_readout_out);
  }
  if (HasOpponentBeliefHead()) {
    opponent_belief_out = register_module(
        "opponent_belief_out",
        torch::nn::Linear(cfg_.d_model, cfg_.opponent_belief_dim));
    InitHeadOutLinear(opponent_belief_out);
  }
}

void DuneFttActorImpl::PrepareInferenceCache(torch::ScalarType dtype,
                                             bool use_fp8) {
  if (encoder) {
    encoder->PrepareInferenceCache(dtype);
  }
  if (blocks) {
    for (size_t l = 0; l < blocks->size(); ++l) {
      blocks->ptr<FttBlockImpl>(l)->PrepareInferenceCache(dtype, use_fp8);
    }
  }
}

bool DuneFttActorImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                                    bool use_fp8) {
  bool all_in_place = true;
  if (encoder) {
    if (!encoder->RefreshInferenceCacheInPlace(dtype)) {
      all_in_place = false;
    }
  }
  if (blocks) {
    for (size_t l = 0; l < blocks->size(); ++l) {
      if (!blocks->ptr<FttBlockImpl>(l)->RefreshInferenceCacheInPlace(
              dtype, use_fp8)) {
        all_in_place = false;
      }
    }
  }
  return all_in_place;
}

void DuneFttActorImpl::InvalidateInferenceCache() {
  if (encoder) {
    encoder->InvalidateInferenceCache();
  }
  if (blocks) {
    for (size_t l = 0; l < blocks->size(); ++l) {
      blocks->ptr<FttBlockImpl>(l)->InvalidateInferenceCache();
    }
  }
}

void DuneFttActorImpl::ConvertWeightsForInference(torch::ScalarType dtype,
                                                  bool use_fp8) {
  torch::NoGradGuard no_grad;
  auto ends_with = [](const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  for (auto& item : this->named_parameters(/*recurse=*/true)) {
    torch::Tensor& p = item.value();
    if (p.defined() && p.is_floating_point() && p.scalar_type() != dtype) {
      p.set_data(p.to(dtype));
    }
  }
  for (auto& item : this->named_buffers(/*recurse=*/true)) {
    torch::Tensor& b = item.value();
    if (!b.defined() || !b.is_floating_point()) {
      continue;
    }
    if (ends_with(item.key(), "cos_cached") ||
        ends_with(item.key(), "sin_cached") ||
        ends_with(item.key(), "cat_value_centers")) {
      if (b.scalar_type() != torch::kFloat32) {
        b.set_data(b.to(torch::kFloat32));
      }
      continue;
    }
    if (b.scalar_type() != dtype) {
      b.set_data(b.to(dtype));
    }
  }
  PrepareInferenceCache(dtype, use_fp8);
}

FttActorSequenceOutput DuneFttActorImpl::ForwardSequence(
    int64_t B, int64_t T, const FttStepBatch& batch,
    const FttPackedCandidates& cands, const torch::Tensor& episode_ids) {
  TORCH_CHECK(batch.player_scalars.size(0) == B * T,
              "DuneFttActor::ForwardSequence batch size != B * T");
  static const bool kProfileFwd = []() {
    const char* v = std::getenv("DUNE_FTT_PROFILE");
    return v != nullptr && std::string(v) == "1";
  }();
  static thread_local int64_t fwd_prof_calls = 0;
  const bool do_prof = kProfileFwd && is_training();
  int64_t prof_idx = 0;
  if (do_prof) {
    prof_idx = ++fwd_prof_calls;
  }
  const bool print_prof = do_prof && (prof_idx == 10 || prof_idx == 25);
  auto fsync_now = [&]() -> std::chrono::steady_clock::time_point {
    if (!print_prof) return {};
    if (batch.player_scalars.is_cuda()) {
      c10::cuda::device_synchronize();
    }
    return std::chrono::steady_clock::now();
  };
  auto elapsed_ms = [](std::chrono::steady_clock::time_point t0,
                       std::chrono::steady_clock::time_point t1) -> double {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  auto tp0 = fsync_now();
  torch::Tensor h = encoder->forward(batch, nullptr);  // [B*T, F, D]
  h = h.view({B, T, cfg_.num_fields, cfg_.d_model});
  auto tp1 = fsync_now();

  FttSeqAttnMeta seq_meta;
  const FttSeqAttnMeta* seq_meta_ptr = nullptr;
  torch::Tensor ep_ids = episode_ids;
  if (cfg_.temporal_window > 1 && B > 0 && T > 0 && blocks &&
      blocks->size() > 0) {
    TemporalCausalAttentionImpl* first_temporal = nullptr;
    for (size_t l = 0; l < blocks->size(); ++l) {
      auto blk = blocks->ptr<FttBlockImpl>(l);
      if (blk->has_temporal_ && blk->temporal_attn) {
        first_temporal = blk->temporal_attn.get();
        break;
      }
    }
    if (first_temporal != nullptr) {
      TORCH_CHECK(episode_ids.dim() == 2 && episode_ids.size(0) == B &&
                      episode_ids.size(1) == T,
                  "DuneFttActor::ForwardSequence episode_ids shape mismatch");
      const int64_t F = cfg_.num_fields;
      const auto dev = h.device();
      const auto h_dtype = h.scalar_type();
      ep_ids = ToIfNeeded(episode_ids, dev, torch::kInt64);
      torch::Tensor positions =
          TemporalCausalAttentionImpl::ComputeEpisodePositions(ep_ids);
      torch::Tensor pos_bf =
          positions.unsqueeze(1).expand({B, F, T}).reshape({B * F, T});

      auto rope = first_temporal->rope;
      torch::Tensor pos_flat =
          ToIfNeeded(pos_bf, rope->cos_cached.device(), torch::kInt64)
              .clamp(0, rope->max_rope_len_ - 1)
              .reshape({-1});
      const int64_t hd = rope->head_dim_;
      seq_meta.cos_bf =
          ToIfNeeded(rope->cos_cached.index_select(0, pos_flat)
                         .view({B * F, 1, T, hd}),
                     dev, h_dtype);
      seq_meta.sin_bf =
          ToIfNeeded(rope->sin_cached.index_select(0, pos_flat)
                         .view({B * F, 1, T, hd}),
                     dev, h_dtype);

      auto idx_opts = ep_ids.options();
      torch::Tensor q_t = torch::arange(T, idx_opts).view({1, 1, T, 1});
      torch::Tensor k_tau = torch::arange(T, idx_opts).view({1, 1, 1, T});
      torch::Tensor causal = (k_tau <= q_t);
      torch::Tensor window = ((q_t - k_tau) < cfg_.temporal_window);
      torch::Tensor same_ep =
          (ep_ids.view({B, 1, T, 1}) == ep_ids.view({B, 1, 1, T}));
      torch::Tensor mask = (causal & window & same_ep);  // [B, 1, T, T]
      seq_meta.mask_bf = mask.unsqueeze(1)
                             .expand({B, F, 1, T, T})
                             .reshape({B * F, 1, T, T})
                             .contiguous();
      seq_meta_ptr = &seq_meta;
    }
  }
  auto tp2 = fsync_now();

  for (size_t l = 0; l < blocks->size(); ++l) {
    h = blocks->ptr<FttBlockImpl>(l)->ForwardSequence(h, ep_ids, seq_meta_ptr);
  }
  auto tp3 = fsync_now();
  h = final_norm->forward(h);
  torch::Tensor hidden_h =
      h.reshape({B * T, cfg_.num_fields, cfg_.d_model});

  torch::Tensor h_global = hidden_h.select(1, cfg_.num_fields - 1);
  torch::Tensor v_hidden = torch::silu(value_fc1->forward(h_global));
  torch::Tensor v_pub;
  torch::Tensor v_pub_cat_logits;
  if (HasCategoricalValueHead()) {
    torch::Tensor cat_logits = cat_value_out->forward(v_hidden);
    v_pub = hl_gauss::CategoricalLogitsToExpectedValue(cat_logits,
                                                       cat_value_centers)
                .view({B, T})
                .to(h_global.scalar_type());
    v_pub_cat_logits =
        cat_logits.view({B, T, cfg_.categorical_value_bins});
  } else {
    v_pub = torch::tanh(value_out->forward(v_hidden)).view({B, T});
  }
  torch::Tensor future_readout;
  if (HasFutureReadoutHead() && future_readout_out) {
    future_readout =
        future_readout_out->forward(v_hidden).view({B, T, cfg_.future_readout_dim});
  }
  torch::Tensor opponent_belief_logits;
  if (HasOpponentBeliefHead() && opponent_belief_out) {
    opponent_belief_logits = ForwardOpponentBeliefFromHidden(hidden_h).view(
        {B, T, 3, cfg_.opponent_belief_dim});
  }

  torch::Tensor cand_logits = CenterAndCapPackedLogits(
      action_head->forward(hidden_h, cands), cands.row_idx, B * T,
      cfg_.logit_cap);
  if (print_prof) {
    auto tp4 = fsync_now();
    const double enc_ms = elapsed_ms(tp0, tp1);
    const double meta_ms = elapsed_ms(tp1, tp2);
    const double blocks_ms = elapsed_ms(tp2, tp3);
    const double heads_ms = elapsed_ms(tp3, tp4);
    char prof_buf[256];
    std::snprintf(
        prof_buf, sizeof(prof_buf),
        "[FTT_FWD_PROFILE] call=%lld B=%lld T=%lld M=%lld | encoder=%.3fms "
        "meta=%.3fms blocks=%.3fms heads=%.3fms\n",
        static_cast<long long>(prof_idx), static_cast<long long>(B),
        static_cast<long long>(T),
        static_cast<long long>(cands.action_id.size(0)), enc_ms, meta_ms,
        blocks_ms, heads_ms);
    std::cout << prof_buf << std::flush;
  }
  return {cand_logits, v_pub, hidden_h, v_pub_cat_logits, future_readout,
          opponent_belief_logits};
}

torch::Tensor DuneFttActorImpl::ForwardOpponentBeliefFromHidden(
    const torch::Tensor& hidden_h) {
  if (!HasOpponentBeliefHead() || !opponent_belief_out) {
    return torch::Tensor();
  }
  TORCH_CHECK(hidden_h.dim() == 3 &&
                  hidden_h.size(1) >= kFttFieldPlayerBase + 4,
              "ForwardOpponentBeliefFromHidden expects [N, F>=4, D]");
  torch::Tensor h_opp =
      hidden_h.narrow(1, kFttFieldPlayerBase + 1, 3);  // [N, 3, D]
  return opponent_belief_out->forward(h_opp);
}

FttTrunkStepOutput DuneFttActorImpl::ForwardStepTrunk(
    const FttStepBatch& batch, FttKvCache& cache,
    const torch::Tensor& slot_indices, bool advance_pos) {
  const int64_t B_sub = batch.player_scalars.size(0);
  torch::Tensor h = encoder->forward(batch, nullptr);  // [B_sub, F, D]
  const int64_t head_dim = cfg_.d_model / cfg_.num_heads;
  const bool will_use_fused_cuda =
      !is_training() && cfg_.temporal_window > 1 && B_sub > 0 &&
      h.is_cuda() && head_dim == 64 && FttCudaKernelsAvailable() &&
      !cache.k_cache.empty() &&
      (cache.is_int8_kv_
           ? (h.scalar_type() == torch::kBFloat16 &&
              cache.k_cache[0].scalar_type() == torch::kInt8 &&
              !cache.k_scale.empty())
           : ((h.scalar_type() == torch::kBFloat16 ||
               h.scalar_type() == torch::kFloat32) &&
              cache.k_cache[0].scalar_type() == h.scalar_type()));
  FttStepCacheMeta step_meta;
  const FttStepCacheMeta* meta_ptr = nullptr;
  if (cfg_.temporal_window > 1 && B_sub > 0 && !will_use_fused_cuda) {
    step_meta = BuildStepCacheMeta(cache, slot_indices, B_sub, cfg_.num_fields,
                                   cfg_.temporal_window, cached_slot_arange_);
    meta_ptr = &step_meta;
  }
  const int64_t n_layers = static_cast<int64_t>(blocks->size());
  auto is_bf16_cuda_contig = [&](const RmsNorm& n) {
    return n && n->weight.defined() && n->weight.is_cuda() &&
           n->weight.device() == h.device() &&
           n->weight.scalar_type() == torch::kBFloat16 &&
           n->weight.is_contiguous();
  };
  bool use_fused_add_norm =
      !is_training() && !torch::GradMode::is_enabled() && B_sub > 0 &&
      h.is_cuda() && h.scalar_type() == torch::kBFloat16 &&
      FttCudaKernelsAvailable() && blocks && n_layers > 0 &&
      (cfg_.d_model % 8 == 0) && is_bf16_cuda_contig(final_norm);
  if (use_fused_add_norm) {
    for (int64_t l = 0; l < n_layers; ++l) {
      auto blk = blocks->ptr<FttBlockImpl>(l);
      if (!is_bf16_cuda_contig(blk->norm2) ||
          !is_bf16_cuda_contig(blk->norm3) ||
          (blk->has_temporal_ && !is_bf16_cuda_contig(blk->norm1))) {
        use_fused_add_norm = false;
        break;
      }
    }
  }
  if (use_fused_add_norm) {
    h = h.contiguous();
    auto first_blk = blocks->ptr<FttBlockImpl>(0);
    torch::Tensor h_norm =
        (first_blk->has_temporal_ ? first_blk->norm1->forward(h)
                                  : first_blk->norm2->forward(h))
            .contiguous();
    for (int64_t l = 0; l < n_layers; ++l) {
      auto blk = blocks->ptr<FttBlockImpl>(l);
      const bool layer_advance = advance_pos && (l == n_layers - 1);
      if (blk->has_temporal_) {
        torch::Tensor d1 =
            blk->temporal_attn
                ->ForwardStep(h_norm, l, cache, slot_indices, layer_advance,
                              meta_ptr)
                .contiguous();
        LaunchFttAddRmsNormKernel(h, d1, blk->norm2->weight, blk->norm2->eps_,
                                  h, h_norm, /*write_residual=*/true);
      }
      torch::Tensor d2 = blk->field_attn->forward(h_norm).contiguous();
      LaunchFttAddRmsNormKernel(h, d2, blk->norm3->weight, blk->norm3->eps_, h,
                                h_norm, /*write_residual=*/true);
      torch::Tensor d3 = blk->ffn->forward(h_norm).contiguous();
      if (l + 1 < n_layers) {
        auto next_blk = blocks->ptr<FttBlockImpl>(l + 1);
        const auto& next_norm =
            next_blk->has_temporal_ ? next_blk->norm1 : next_blk->norm2;
        LaunchFttAddRmsNormKernel(h, d3, next_norm->weight, next_norm->eps_, h,
                                  h_norm, /*write_residual=*/true);
      } else {
        LaunchFttAddRmsNormKernel(h, d3, final_norm->weight, final_norm->eps_,
                                  h, h_norm, /*write_residual=*/false);
        h = h_norm;
      }
    }
  } else {
    for (int64_t l = 0; l < n_layers; ++l) {
      const bool layer_advance = advance_pos && (l == n_layers - 1);
      h = blocks->ptr<FttBlockImpl>(l)->ForwardStep(
          h, l, cache, slot_indices, layer_advance, meta_ptr);
    }
    h = final_norm->forward(h);
  }

  torch::Tensor h_global = h.select(1, cfg_.num_fields - 1);
  torch::Tensor v_hidden = torch::silu(value_fc1->forward(h_global));
  torch::Tensor v_pub;
  if (HasCategoricalValueHead()) {
    torch::Tensor cat_logits = cat_value_out->forward(v_hidden);
    v_pub = hl_gauss::CategoricalLogitsToExpectedValue(cat_logits,
                                                       cat_value_centers)
                .view({B_sub})
                .to(h_global.scalar_type());
  } else {
    v_pub = torch::tanh(value_out->forward(v_hidden)).view({B_sub});
  }
  return {h, v_pub};
}

torch::Tensor DuneFttActorImpl::ForwardActionHeadStep(
    const torch::Tensor& hidden_h, const FttPackedCandidates& cands) {
  torch::Tensor raw_logits = action_head->forward(hidden_h, cands);
  if (!is_training() && !torch::GradMode::is_enabled() &&
      raw_logits.is_cuda() && raw_logits.numel() > 0 &&
      hidden_h.size(0) > 0 && FttCudaKernelsAvailable() &&
      cands.row_offsets_dev.defined() && cands.row_offsets_dev.is_cuda() &&
      cands.row_offsets_dev.scalar_type() == torch::kInt64 &&
      cands.row_offsets_dev.size(0) == hidden_h.size(0) + 1 &&
      (raw_logits.scalar_type() == torch::kBFloat16 ||
       raw_logits.scalar_type() == torch::kFloat32)) {
    torch::Tensor out_f32 = torch::empty(
        {raw_logits.numel()}, raw_logits.options().dtype(torch::kFloat32));
    LaunchFttCenterAndCapPackedLogitsKernel(
        raw_logits.contiguous(), cands.row_offsets_dev.contiguous(),
        hidden_h.size(0), cfg_.logit_cap, out_f32);
    return out_f32;
  }
  return CenterAndCapPackedLogits(raw_logits, cands.row_idx, hidden_h.size(0),
                                  cfg_.logit_cap);
}

FttActorStepOutput DuneFttActorImpl::ForwardStep(
    const FttStepBatch& batch, const FttPackedCandidates& cands,
    FttKvCache& cache, const torch::Tensor& slot_indices, bool advance_pos) {
  FttTrunkStepOutput trunk =
      ForwardStepTrunk(batch, cache, slot_indices, advance_pos);
  torch::Tensor cand_logits = ForwardActionHeadStep(trunk.hidden_h, cands);
  return {cand_logits, trunk.v_pub, trunk.hidden_h};
}

void DuneFttActorImpl::CopyParametersFrom(const DuneFttActorImpl& src,
                                            bool keep_cache_storage) {
  CopyNamedModuleParams(src, *this);
  if (!keep_cache_storage) {
    InvalidateInferenceCache();
  }
}

void DuneFttActorImpl::UpdateEmaFrom(const DuneFttActorImpl& src,
                                     double decay) {
  torch::NoGradGuard no_grad;
  auto src_params = src.named_parameters(/*recurse=*/true);
  for (auto& item : this->named_parameters(/*recurse=*/true)) {
    const auto* src_t = src_params.find(item.key());
    TORCH_CHECK(src_t != nullptr,
                "UpdateEmaFrom: missing source parameter ", item.key());
    item.value().mul_(decay).add_(
        src_t->to(item.value().device(), item.value().scalar_type()),
        1.0 - decay);
  }
  auto src_buffers = src.named_buffers(/*recurse=*/true);
  for (auto& item : this->named_buffers(/*recurse=*/true)) {
    const auto* src_b = src_buffers.find(item.key());
    TORCH_CHECK(src_b != nullptr,
                "UpdateEmaFrom: missing source buffer ", item.key());
    item.value().copy_(
        src_b->to(item.value().device(), item.value().scalar_type()));
  }
  InvalidateInferenceCache();
}

// ---------------------------------------------------------------------------
// DuneFttPrivilegedCriticImpl
// ---------------------------------------------------------------------------
DuneFttPrivilegedCriticImpl::DuneFttPrivilegedCriticImpl(const FttConfig& cfg)
    : cfg_(cfg) {
  encoder = register_module("encoder",
                            DuneFttFieldEncoder(cfg_, /*is_critic=*/true));
  FttConfig spatial_cfg = cfg_;
  spatial_cfg.temporal_window = 1;  // Field-attention-only blocks for critic
  blocks = register_module("blocks", torch::nn::ModuleList());
  for (int64_t l = 0; l < cfg_.num_layers; ++l) {
    blocks->push_back(FttBlock(spatial_cfg));
  }
  final_norm = register_module("final_norm", RmsNorm(cfg_.d_model));
  value_fc1 = register_module(
      "value_fc1", torch::nn::Linear(cfg_.d_model, cfg_.d_model));
  value_out = register_module("value_out", torch::nn::Linear(cfg_.d_model, 1));
  InitHeadOutLinear(value_out);
  if (cfg_.enable_q_head) {
    q_head = register_module("q_head", DuneFttActionHead(cfg_));
  }
}

FttCriticOutput DuneFttPrivilegedCriticImpl::Forward(
    const FttStepBatch& pub_batch, const FttPrivilegedBatch& priv_batch,
    const FttPackedCandidates* cands_opt) {
  const int64_t N = pub_batch.player_scalars.size(0);
  torch::Tensor h = encoder->forward(pub_batch, &priv_batch);
  for (size_t l = 0; l < blocks->size(); ++l) {
    h = blocks->ptr<FttBlockImpl>(l)->ForwardSpatialOnly(h);
  }
  h = final_norm->forward(h);

  torch::Tensor h_global = h.select(1, cfg_.num_fields - 1);
  torch::Tensor v_priv =
      torch::tanh(value_out->forward(torch::silu(value_fc1->forward(h_global))))
          .view({N});

  torch::Tensor q_priv;
  if (cfg_.enable_q_head && q_head && cands_opt != nullptr) {
    q_priv = q_head->forward(h, *cands_opt);
  }
  return {v_priv, q_priv};
}

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToCategoricalValue(
    const DuneFttActorImpl& src, int64_t num_bins, float vmin, float vmax,
    double init_sigma, torch::Device device) {
  TORCH_CHECK(!src.HasCategoricalValueHead() && src.value_out,
              "ConvertFttActorToCategoricalValue requires a scalar-head source actor");
  TORCH_CHECK(num_bins >= 2,
              "ConvertFttActorToCategoricalValue requires num_bins >= 2, got ",
              num_bins);
  TORCH_CHECK(vmax > vmin,
              "ConvertFttActorToCategoricalValue requires vmax > vmin");
  TORCH_CHECK(init_sigma > 0.0,
              "ConvertFttActorToCategoricalValue requires init_sigma > 0");

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.categorical_value_bins = num_bins;
  dst_cfg.categorical_value_min = vmin;
  dst_cfg.categorical_value_max = vmax;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);

  {
    torch::NoGradGuard no_grad;
    auto dst_params = dst->named_parameters(/*recurse=*/true);
    std::unordered_set<std::string> copied_dst_params;
    for (const auto& item : src.named_parameters(/*recurse=*/true)) {
      if (item.key().rfind("value_out.", 0) == 0) {
        continue;
      }
      auto* dst_t = dst_params.find(item.key());
      TORCH_CHECK(dst_t != nullptr,
                  "ConvertFttActorToCategoricalValue: missing destination parameter ",
                  item.key());
      dst_t->copy_(item.value().to(dst_t->device(), dst_t->scalar_type()));
      copied_dst_params.insert(item.key());
    }
    for (const auto& item : dst_params) {
      if (item.key().rfind("cat_value_out.", 0) == 0) {
        continue;
      }
      TORCH_CHECK(copied_dst_params.count(item.key()) == 1,
                  "ConvertFttActorToCategoricalValue: uncopied destination parameter ",
                  item.key());
    }

    auto src_buffers = src.named_buffers(/*recurse=*/true);
    for (auto& item : dst->named_buffers(/*recurse=*/true)) {
      if (item.key() == "cat_value_centers") {
        continue;
      }
      const auto* src_b = src_buffers.find(item.key());
      TORCH_CHECK(src_b != nullptr,
                  "ConvertFttActorToCategoricalValue: missing source buffer ",
                  item.key());
      item.value().copy_(
          src_b->to(item.value().device(), item.value().scalar_type()));
    }

    hl_gauss::InitCategoricalValueHeadFromScalar(
        dst->cat_value_out, src.value_out, dst->cat_value_centers, init_sigma);
  }

  dst->InvalidateInferenceCache();
  return dst;
}

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToFutureReadout(
    const DuneFttActorImpl& src, int64_t future_readout_dim,
    torch::Device device) {
  TORCH_CHECK(
      !src.HasFutureReadoutHead() && !src.future_readout_out,
      "ConvertFttActorToFutureReadout requires a source actor without future_readout_out");
  TORCH_CHECK(future_readout_dim > 0,
              "ConvertFttActorToFutureReadout requires future_readout_dim > 0, got ",
              future_readout_dim);

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.future_readout_dim = future_readout_dim;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);

  {
    torch::NoGradGuard no_grad;
    auto dst_params = dst->named_parameters(/*recurse=*/true);
    std::unordered_set<std::string> copied_dst_params;
    for (const auto& item : src.named_parameters(/*recurse=*/true)) {
      auto* dst_t = dst_params.find(item.key());
      TORCH_CHECK(dst_t != nullptr,
                  "ConvertFttActorToFutureReadout: missing destination parameter ",
                  item.key());
      dst_t->copy_(item.value().to(dst_t->device(), dst_t->scalar_type()));
      copied_dst_params.insert(item.key());
    }
    for (const auto& item : dst_params) {
      if (item.key().rfind("future_readout_out.", 0) == 0) {
        continue;
      }
      TORCH_CHECK(
          copied_dst_params.count(item.key()) == 1,
          "ConvertFttActorToFutureReadout: uncopied destination parameter ",
          item.key());
    }

    auto src_buffers = src.named_buffers(/*recurse=*/true);
    for (auto& item : dst->named_buffers(/*recurse=*/true)) {
      const auto* src_b = src_buffers.find(item.key());
      TORCH_CHECK(src_b != nullptr,
                  "ConvertFttActorToFutureReadout: missing source buffer ",
                  item.key());
      item.value().copy_(
          src_b->to(item.value().device(), item.value().scalar_type()));
    }
  }

  dst->InvalidateInferenceCache();
  return dst;
}

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToOpponentBelief(
    const DuneFttActorImpl& src, int64_t opponent_belief_dim,
    torch::Device device) {
  TORCH_CHECK(
      !src.HasOpponentBeliefHead() && !src.opponent_belief_out,
      "ConvertFttActorToOpponentBelief requires a source actor without opponent_belief_out");
  TORCH_CHECK(opponent_belief_dim > 0,
              "ConvertFttActorToOpponentBelief requires opponent_belief_dim > 0, got ",
              opponent_belief_dim);

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.opponent_belief_dim = opponent_belief_dim;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);

  {
    torch::NoGradGuard no_grad;
    auto dst_params = dst->named_parameters(/*recurse=*/true);
    std::unordered_set<std::string> copied_dst_params;
    for (const auto& item : src.named_parameters(/*recurse=*/true)) {
      auto* dst_t = dst_params.find(item.key());
      TORCH_CHECK(dst_t != nullptr,
                  "ConvertFttActorToOpponentBelief: missing destination parameter ",
                  item.key());
      dst_t->copy_(item.value().to(dst_t->device(), dst_t->scalar_type()));
      copied_dst_params.insert(item.key());
    }
    for (const auto& item : dst_params) {
      if (item.key().rfind("opponent_belief_out.", 0) == 0) {
        continue;
      }
      TORCH_CHECK(
          copied_dst_params.count(item.key()) == 1,
          "ConvertFttActorToOpponentBelief: uncopied destination parameter ",
          item.key());
    }

    auto src_buffers = src.named_buffers(/*recurse=*/true);
    for (auto& item : dst->named_buffers(/*recurse=*/true)) {
      const auto* src_b = src_buffers.find(item.key());
      TORCH_CHECK(src_b != nullptr,
                  "ConvertFttActorToOpponentBelief: missing source buffer ",
                  item.key());
      item.value().copy_(
          src_b->to(item.value().device(), item.value().scalar_type()));
    }
  }

  dst->InvalidateInferenceCache();
  return dst;
}

std::shared_ptr<DuneFttActorImpl> ConvertFttActorTemporalWindow(
    const DuneFttActorImpl& src, int64_t target_temporal_window,
    torch::Device device) {
  TORCH_CHECK(
      src.cfg_.temporal_window > 1,
      "ConvertFttActorTemporalWindow requires src temporal_window > 1, got ",
      src.cfg_.temporal_window);
  TORCH_CHECK(
      target_temporal_window > 1,
      "ConvertFttActorTemporalWindow requires target_temporal_window > 1, got ",
      target_temporal_window);
  TORCH_CHECK(
      target_temporal_window != src.cfg_.temporal_window,
      "ConvertFttActorTemporalWindow requires target_temporal_window (",
      target_temporal_window, ") != src temporal_window (",
      src.cfg_.temporal_window, ")");

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.temporal_window = target_temporal_window;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);
  {
    torch::NoGradGuard no_grad;
    CopyNamedModuleParams(src, *dst);
  }
  dst->InvalidateInferenceCache();
  return dst;
}

std::shared_ptr<DuneFttActorImpl> ExpandFttActorWidth(
    const DuneFttActorImpl& src, int64_t target_d_model,
    int64_t target_num_heads, int64_t target_ffn_mult, torch::Device device) {
  TORCH_CHECK(src.cfg_.num_layers >= 1 && src.blocks &&
                  static_cast<int64_t>(src.blocks->size()) ==
                      src.cfg_.num_layers,
              "ExpandFttActorWidth requires a valid source actor with >= 1 layer");
  TORCH_CHECK(target_d_model >= src.cfg_.d_model &&
                  target_num_heads >= src.cfg_.num_heads &&
                  target_ffn_mult >= src.cfg_.ffn_mult,
              "ExpandFttActorWidth requires non-decreasing target dimensions "
              "(d_model ",
              src.cfg_.d_model, " -> ", target_d_model, ", num_heads ",
              src.cfg_.num_heads, " -> ", target_num_heads, ", ffn_mult ",
              src.cfg_.ffn_mult, " -> ", target_ffn_mult, ")");
  TORCH_CHECK(target_d_model > src.cfg_.d_model ||
                  target_ffn_mult > src.cfg_.ffn_mult,
              "ExpandFttActorWidth requires strictly larger target d_model or "
              "ffn_mult");
  TORCH_CHECK(target_d_model > 0 && target_num_heads > 0 &&
                  target_d_model % target_num_heads == 0,
              "ExpandFttActorWidth requires positive target_d_model (",
              target_d_model, ") divisible by target_num_heads (",
              target_num_heads, ")");
  const int64_t src_head_dim = src.cfg_.d_model / src.cfg_.num_heads;
  const int64_t dst_head_dim = target_d_model / target_num_heads;
  TORCH_CHECK(dst_head_dim == src_head_dim,
              "ExpandFttActorWidth must preserve head_dim (", src_head_dim,
              " vs ", dst_head_dim, ")");

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.d_model = target_d_model;
  dst_cfg.num_heads = target_num_heads;
  dst_cfg.ffn_mult = target_ffn_mult;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);

  const int64_t src_d = src.cfg_.d_model;
  const int64_t dst_d = target_d_model;
  const int64_t src_ffn = src_d * src.cfg_.ffn_mult;
  const float norm_scale = static_cast<float>(
      std::sqrt(static_cast<double>(src_d) / static_cast<double>(dst_d)));

  auto copy_tensor = [](torch::Tensor dst_t, const torch::Tensor& src_t) {
    dst_t.copy_(src_t.to(dst_t.device(), dst_t.scalar_type()));
  };
  auto copy_wide_out_linear = [&](const torch::nn::Linear& s_lin,
                                  torch::nn::Linear& d_lin) {
    d_lin->weight.zero_();
    copy_tensor(d_lin->weight.narrow(0, 0, src_d), s_lin->weight);
    if (d_lin->bias.defined()) {
      d_lin->bias.zero_();
      if (s_lin->bias.defined()) {
        copy_tensor(d_lin->bias.narrow(0, 0, src_d), s_lin->bias);
      }
    }
  };
  auto copy_rmsnorm = [&](const RmsNorm& s_norm, RmsNorm& d_norm) {
    d_norm->weight.fill_(1.0f);
    torch::Tensor scaled =
        (s_norm->weight.to(d_norm->weight.device(), torch::kFloat32) *
         norm_scale)
            .to(d_norm->weight.scalar_type());
    d_norm->weight.narrow(0, 0, src_d).copy_(scaled);
  };
  auto copy_attn = [&](const torch::nn::Linear& s_q, const torch::nn::Linear& s_k,
                       const torch::nn::Linear& s_v, const torch::nn::Linear& s_o,
                       torch::nn::Linear& d_q, torch::nn::Linear& d_k,
                       torch::nn::Linear& d_v, torch::nn::Linear& d_o) {
    auto copy_qkv_proj = [&](const torch::nn::Linear& sl, torch::nn::Linear& dl) {
      copy_tensor(dl->weight.narrow(0, 0, src_d).narrow(1, 0, src_d),
                  sl->weight);
      if (dl->bias.defined() && sl->bias.defined()) {
        copy_tensor(dl->bias.narrow(0, 0, src_d), sl->bias);
      }
    };
    copy_qkv_proj(s_q, d_q);
    copy_qkv_proj(s_k, d_k);
    copy_qkv_proj(s_v, d_v);

    d_o->weight.zero_();
    copy_tensor(d_o->weight.narrow(0, 0, src_d).narrow(1, 0, src_d),
                s_o->weight);
    if (d_o->bias.defined()) {
      d_o->bias.zero_();
      if (s_o->bias.defined()) {
        copy_tensor(d_o->bias.narrow(0, 0, src_d), s_o->bias);
      }
    }
  };

  {
    torch::NoGradGuard no_grad;
    // 1. Encoder: exact copy for unchanged entity_embed_dim tables/projs,
    // zero-padded output slice for per-field projections and field_pos_emb.
    CopyNamedModuleParams(*src.encoder->card_emb, *dst->encoder->card_emb);
    CopyNamedModuleParams(*src.encoder->intrigue_emb,
                          *dst->encoder->intrigue_emb);
    CopyNamedModuleParams(*src.encoder->tech_emb, *dst->encoder->tech_emb);
    CopyNamedModuleParams(*src.encoder->space_emb, *dst->encoder->space_emb);
    CopyNamedModuleParams(*src.encoder->conflict_emb,
                          *dst->encoder->conflict_emb);
    CopyNamedModuleParams(*src.encoder->leader_emb, *dst->encoder->leader_emb);

    CopyNamedModuleParams(*src.encoder->card_content_proj,
                          *dst->encoder->card_content_proj);
    CopyNamedModuleParams(*src.encoder->intrigue_content_proj,
                          *dst->encoder->intrigue_content_proj);
    CopyNamedModuleParams(*src.encoder->tech_content_proj,
                          *dst->encoder->tech_content_proj);
    CopyNamedModuleParams(*src.encoder->space_content_proj,
                          *dst->encoder->space_content_proj);
    CopyNamedModuleParams(*src.encoder->conflict_content_proj,
                          *dst->encoder->conflict_content_proj);

    copy_tensor(dst->encoder->card_content_table,
                src.encoder->card_content_table);
    copy_tensor(dst->encoder->intrigue_content_table,
                src.encoder->intrigue_content_table);
    copy_tensor(dst->encoder->tech_content_table,
                src.encoder->tech_content_table);
    copy_tensor(dst->encoder->space_content_table,
                src.encoder->space_content_table);
    copy_tensor(dst->encoder->conflict_content_table,
                src.encoder->conflict_content_table);

    copy_wide_out_linear(src.encoder->self_player_proj,
                         dst->encoder->self_player_proj);
    copy_wide_out_linear(src.encoder->opp_player_proj,
                         dst->encoder->opp_player_proj);
    copy_wide_out_linear(src.encoder->space_proj, dst->encoder->space_proj);
    copy_wide_out_linear(src.encoder->market_proj, dst->encoder->market_proj);
    copy_wide_out_linear(src.encoder->reserve_proj, dst->encoder->reserve_proj);
    copy_wide_out_linear(src.encoder->tleilaxu_proj,
                         dst->encoder->tleilaxu_proj);
    copy_wide_out_linear(src.encoder->tech_proj, dst->encoder->tech_proj);
    copy_wide_out_linear(src.encoder->faction_proj, dst->encoder->faction_proj);
    copy_wide_out_linear(src.encoder->conflict_proj,
                         dst->encoder->conflict_proj);
    copy_wide_out_linear(src.encoder->hand_proj, dst->encoder->hand_proj);
    copy_wide_out_linear(src.encoder->intrigue_proj,
                         dst->encoder->intrigue_proj);
    copy_wide_out_linear(src.encoder->global_proj, dst->encoder->global_proj);

    dst->encoder->field_pos_emb.zero_();
    copy_tensor(dst->encoder->field_pos_emb.narrow(1, 0, src_d),
                src.encoder->field_pos_emb);

    // 2. Transformer blocks.
    for (int64_t l = 0; l < src.cfg_.num_layers; ++l) {
      auto sb = src.blocks->ptr<FttBlockImpl>(l);
      auto db = dst->blocks->ptr<FttBlockImpl>(l);
      if (sb->has_temporal_ && db->has_temporal_) {
        copy_rmsnorm(sb->norm1, db->norm1);
        copy_attn(sb->temporal_attn->q_proj, sb->temporal_attn->k_proj,
                  sb->temporal_attn->v_proj, sb->temporal_attn->o_proj,
                  db->temporal_attn->q_proj, db->temporal_attn->k_proj,
                  db->temporal_attn->v_proj, db->temporal_attn->o_proj);
        CopyNamedModuleParams(*sb->temporal_attn->rope,
                              *db->temporal_attn->rope);
      }
      copy_rmsnorm(sb->norm2, db->norm2);
      copy_attn(sb->field_attn->q_proj, sb->field_attn->k_proj,
                sb->field_attn->v_proj, sb->field_attn->o_proj,
                db->field_attn->q_proj, db->field_attn->k_proj,
                db->field_attn->v_proj, db->field_attn->o_proj);
      copy_rmsnorm(sb->norm3, db->norm3);
      copy_tensor(
          db->ffn->w_gate->weight.narrow(0, 0, src_ffn).narrow(1, 0, src_d),
          sb->ffn->w_gate->weight);
      copy_tensor(
          db->ffn->w_up->weight.narrow(0, 0, src_ffn).narrow(1, 0, src_d),
          sb->ffn->w_up->weight);
      db->ffn->w_down->weight.zero_();
      copy_tensor(
          db->ffn->w_down->weight.narrow(0, 0, src_d).narrow(1, 0, src_ffn),
          sb->ffn->w_down->weight);
    }

    // 3. Final norm and heads.
    copy_rmsnorm(src.final_norm, dst->final_norm);

    copy_tensor(
        dst->value_fc1->weight.narrow(0, 0, src_d).narrow(1, 0, src_d),
        src.value_fc1->weight);
    if (dst->value_fc1->bias.defined() && src.value_fc1->bias.defined()) {
      copy_tensor(dst->value_fc1->bias.narrow(0, 0, src_d),
                  src.value_fc1->bias);
    }

    auto copy_wide_in_head = [&](const torch::nn::Linear& s_head,
                                 torch::nn::Linear& d_head) {
      d_head->weight.zero_();
      copy_tensor(d_head->weight.narrow(1, 0, src_d), s_head->weight);
      if (d_head->bias.defined() && s_head->bias.defined()) {
        copy_tensor(d_head->bias, s_head->bias);
      }
    };
    if (src.HasCategoricalValueHead()) {
      copy_wide_in_head(src.cat_value_out, dst->cat_value_out);
      copy_tensor(dst->cat_value_centers, src.cat_value_centers);
    } else {
      copy_wide_in_head(src.value_out, dst->value_out);
    }
    if (src.HasFutureReadoutHead()) {
      copy_wide_in_head(src.future_readout_out, dst->future_readout_out);
    }
    if (src.HasOpponentBeliefHead()) {
      // Preserve fresh 0.01x init on [src_d..dst_d-1] columns for Step-1
      // gradient signal into h_opp_new (h_opp_new == 0 at Step 0).
      copy_tensor(dst->opponent_belief_out->weight.narrow(1, 0, src_d),
                  src.opponent_belief_out->weight);
      if (dst->opponent_belief_out->bias.defined() &&
          src.opponent_belief_out->bias.defined()) {
        copy_tensor(dst->opponent_belief_out->bias,
                    src.opponent_belief_out->bias);
      }
    }

    // Action head.
    auto copy_padded_emb = [&](const torch::nn::Embedding& s_emb,
                               torch::nn::Embedding& d_emb) {
      d_emb->weight.zero_();
      copy_tensor(d_emb->weight.narrow(1, 0, src_d), s_emb->weight);
    };
    copy_padded_emb(src.action_head->action_emb, dst->action_head->action_emb);
    copy_padded_emb(src.action_head->card_emb_cand,
                    dst->action_head->card_emb_cand);
    copy_padded_emb(src.action_head->space_emb_cand,
                    dst->action_head->space_emb_cand);
    copy_wide_out_linear(src.action_head->sem_proj,
                         dst->action_head->sem_proj);

    dst->action_head->norm->weight.fill_(1.0f);
    for (int64_t k = 0; k < 3; ++k) {
      torch::Tensor scaled =
          (src.action_head->norm->weight.narrow(0, k * src_d, src_d)
               .to(dst->action_head->norm->weight.device(), torch::kFloat32) *
           norm_scale)
              .to(dst->action_head->norm->weight.scalar_type());
      dst->action_head->norm->weight.narrow(0, k * dst_d, src_d).copy_(scaled);
    }

    for (int64_t k = 0; k < 3; ++k) {
      copy_tensor(dst->action_head->fc1->weight.narrow(0, 0, src_d)
                      .narrow(1, k * dst_d, src_d),
                  src.action_head->fc1->weight.narrow(1, k * src_d, src_d));
    }
    if (dst->action_head->fc1->bias.defined() &&
        src.action_head->fc1->bias.defined()) {
      copy_tensor(dst->action_head->fc1->bias.narrow(0, 0, src_d),
                  src.action_head->fc1->bias);
    }
    copy_wide_in_head(src.action_head->out_proj, dst->action_head->out_proj);
  }

  dst->InvalidateInferenceCache();
  return dst;
}

std::vector<int64_t> ComputeExpandedNewBlockIndices(int64_t src_num_layers,
                                                    int64_t target_num_layers) {
  std::vector<int64_t> indices;
  if (src_num_layers < 1 || target_num_layers <= src_num_layers) {
    return indices;
  }
  const int64_t src_l = src_num_layers;
  const int64_t total_new = target_num_layers - src_l;
  indices.reserve(static_cast<size_t>(total_new));
  int64_t dst_idx = 0;
  for (int64_t s = 0; s < src_l; ++s) {
    ++dst_idx;
    const int64_t num_insert =
        ((s + 1) * total_new) / src_l - (s * total_new) / src_l;
    for (int64_t k = 0; k < num_insert; ++k) {
      indices.push_back(dst_idx++);
    }
  }
  return indices;
}

std::shared_ptr<DuneFttActorImpl> ExpandFttActorDepth(
    const DuneFttActorImpl& src, int64_t target_num_layers,
    torch::Device device) {
  TORCH_CHECK(src.cfg_.num_layers >= 1 && src.blocks &&
                  static_cast<int64_t>(src.blocks->size()) ==
                      src.cfg_.num_layers,
              "ExpandFttActorDepth requires a valid source actor with >= 1 layer");
  TORCH_CHECK(target_num_layers > src.cfg_.num_layers,
              "ExpandFttActorDepth requires target_num_layers (",
              target_num_layers, ") > src.cfg_.num_layers (",
              src.cfg_.num_layers, ")");

  FttConfig dst_cfg = src.cfg_;
  dst_cfg.num_layers = target_num_layers;

  auto dst = std::make_shared<DuneFttActorImpl>(dst_cfg);
  dst->to(device);

  {
    torch::NoGradGuard no_grad;
    CopyNamedModuleParams(*src.encoder, *dst->encoder);
    CopyNamedModuleParams(*src.final_norm, *dst->final_norm);
    CopyNamedModuleParams(*src.value_fc1, *dst->value_fc1);
    if (src.HasCategoricalValueHead()) {
      CopyNamedModuleParams(*src.cat_value_out, *dst->cat_value_out);
      dst->cat_value_centers.copy_(src.cat_value_centers.to(
          dst->cat_value_centers.device(),
          dst->cat_value_centers.scalar_type()));
    } else {
      CopyNamedModuleParams(*src.value_out, *dst->value_out);
    }
    CopyNamedModuleParams(*src.action_head, *dst->action_head);
    if (src.HasFutureReadoutHead()) {
      CopyNamedModuleParams(*src.future_readout_out, *dst->future_readout_out);
    }
    if (src.HasOpponentBeliefHead()) {
      CopyNamedModuleParams(*src.opponent_belief_out, *dst->opponent_belief_out);
    }

    // Interleaved LLaMA-Pro-style block placement using Bresenham spacing.
    const int64_t src_l = src.cfg_.num_layers;
    const int64_t total_new = target_num_layers - src_l;
    int64_t dst_idx = 0;
    for (int64_t s = 0; s < src_l; ++s) {
      auto src_blk = src.blocks->ptr<FttBlockImpl>(s);
      CopyNamedModuleParams(*src_blk, *dst->blocks->ptr<FttBlockImpl>(dst_idx));
      ++dst_idx;

      const int64_t num_insert =
          ((s + 1) * total_new) / src_l - (s * total_new) / src_l;
      for (int64_t k = 0; k < num_insert; ++k) {
        auto dst_blk = dst->blocks->ptr<FttBlockImpl>(dst_idx);
        if (k == 0) {
          // Copy trained Dune norm/q/k/v/gate/up features from preceding block
          // so step-1 gradients into o_proj and w_down have high SNR.
          CopyNamedModuleParams(*src_blk, *dst_blk);
        }
        // For k >= 1 (>2x depth growth), keep fresh random init on
        // q/k/v/gate/up to break symmetry between consecutive inserted blocks.
        // Zero all residual output projections for bit-exact identity at step 0.
        if (dst_blk->has_temporal_ && dst_blk->temporal_attn) {
          dst_blk->temporal_attn->o_proj->weight.zero_();
          if (dst_blk->temporal_attn->o_proj->bias.defined()) {
            dst_blk->temporal_attn->o_proj->bias.zero_();
          }
        }
        dst_blk->field_attn->o_proj->weight.zero_();
        if (dst_blk->field_attn->o_proj->bias.defined()) {
          dst_blk->field_attn->o_proj->bias.zero_();
        }
        dst_blk->ffn->w_down->weight.zero_();
        if (dst_blk->ffn->w_down->bias.defined()) {
          dst_blk->ffn->w_down->bias.zero_();
        }
        ++dst_idx;
      }
    }
    TORCH_CHECK(dst_idx == target_num_layers,
                "ExpandFttActorDepth block count mismatch: ", dst_idx, " vs ",
                target_num_layers);
  }

  dst->InvalidateInferenceCache();
  return dst;
}

}  // namespace dune_ftt
}  // namespace open_spiel
