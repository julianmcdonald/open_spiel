#include "open_spiel/examples/dune_ftt_network_internal.h"

#include <ATen/ops/scaled_dot_product_attention.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"

namespace open_spiel {
namespace dune_ftt {

// ---------------------------------------------------------------------------
// FttKvCache
// ---------------------------------------------------------------------------
void FttKvCache::Allocate(int64_t batch_slots, const FttConfig& cfg,
                          torch::Device device, torch::ScalarType dtype,
                          bool use_int8_kv) {
  batch_slots_ = batch_slots;
  num_layers_ = cfg.num_layers;
  temporal_window_ = cfg.temporal_window;

  auto idx_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
  step_pos = torch::zeros({batch_slots}, idx_opts);
  valid_len = torch::zeros({batch_slots}, idx_opts);

  k_cache.clear();
  v_cache.clear();
  k_scale.clear();
  v_scale.clear();
  if (cfg.temporal_window > 1) {
    TORCH_CHECK(cfg.d_model % cfg.num_heads == 0,
                "FttConfig d_model must be divisible by num_heads");
    const int64_t head_dim = cfg.d_model / cfg.num_heads;
    if (use_int8_kv && device.is_cuda() && dtype == torch::kBFloat16) {
      is_int8_kv_ = true;
      auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(device);
      auto sc_opts =
          torch::TensorOptions().dtype(torch::kBFloat16).device(device);
      k_cache.reserve(cfg.num_layers);
      v_cache.reserve(cfg.num_layers);
      k_scale.reserve(cfg.num_layers);
      v_scale.reserve(cfg.num_layers);
      for (int64_t l = 0; l < cfg.num_layers; ++l) {
        k_cache.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window,
             head_dim},
            i8_opts));
        v_cache.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window,
             head_dim},
            i8_opts));
        k_scale.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window},
            sc_opts));
        v_scale.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window},
            sc_opts));
      }
    } else {
      is_int8_kv_ = false;
      auto val_opts = torch::TensorOptions().dtype(dtype).device(device);
      k_cache.reserve(cfg.num_layers);
      v_cache.reserve(cfg.num_layers);
      for (int64_t l = 0; l < cfg.num_layers; ++l) {
        k_cache.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window,
             head_dim},
            val_opts));
        v_cache.push_back(torch::zeros(
            {batch_slots, cfg.num_fields, cfg.num_heads, cfg.temporal_window,
             head_dim},
            val_opts));
      }
    }
  } else {
    is_int8_kv_ = false;
  }
}

void FttKvCache::ResetSlots(const std::vector<int64_t>& slots) {
  if (slots.empty() || !step_pos.defined()) return;
  torch::Tensor idx =
      torch::tensor(slots, torch::TensorOptions().dtype(torch::kInt64))
          .to(step_pos.device());
  step_pos.index_fill_(0, idx, 0);
  valid_len.index_fill_(0, idx, 0);
}

void FttKvCache::CopySlots(const std::vector<int64_t>& src_slots,
                           const std::vector<int64_t>& dst_slots) {
  if (src_slots.empty() || !step_pos.defined()) return;
  TORCH_CHECK(src_slots.size() == dst_slots.size(),
              "FttKvCache::CopySlots src/dst size mismatch");
  for (int64_t s : src_slots) {
    TORCH_CHECK(s >= 0 && s < batch_slots_,
                "FttKvCache::CopySlots src_slot out of range: ", s);
  }
  for (int64_t s : dst_slots) {
    TORCH_CHECK(s >= 0 && s < batch_slots_,
                "FttKvCache::CopySlots dst_slot out of range: ", s);
  }
  torch::NoGradGuard no_grad;
  torch::Tensor src_idx =
      torch::tensor(src_slots, torch::TensorOptions().dtype(torch::kInt64))
          .to(step_pos.device());
  torch::Tensor dst_idx =
      torch::tensor(dst_slots, torch::TensorOptions().dtype(torch::kInt64))
          .to(step_pos.device());
  step_pos.index_copy_(0, dst_idx, step_pos.index_select(0, src_idx));
  valid_len.index_copy_(0, dst_idx, valid_len.index_select(0, src_idx));
  if (step_pos.is_cuda() && FttCudaKernelsAvailable() && !k_cache.empty()) {
    const bool kv_u32_aligned =
        ((k_cache[0].numel() / k_cache[0].size(0)) *
         static_cast<int64_t>(k_cache[0].element_size())) %
            4 ==
        0;
    const bool scale_u32_aligned =
        is_int8_kv_ && !k_scale.empty() &&
        ((k_scale[0].numel() / k_scale[0].size(0)) *
         static_cast<int64_t>(k_scale[0].element_size())) %
                4 ==
            0;
    if (kv_u32_aligned && (!is_int8_kv_ || scale_u32_aligned)) {
      for (size_t l = 0; l < k_cache.size(); ++l) {
        LaunchFttCopySlotsBytesKernel(k_cache[l], src_idx, dst_idx);
        LaunchFttCopySlotsBytesKernel(v_cache[l], src_idx, dst_idx);
        if (is_int8_kv_) {
          LaunchFttCopySlotsBytesKernel(k_scale[l], src_idx, dst_idx);
          LaunchFttCopySlotsBytesKernel(v_scale[l], src_idx, dst_idx);
        }
      }
      return;
    }
  }
  for (size_t l = 0; l < k_cache.size(); ++l) {
    for (size_t i = 0; i < src_slots.size(); ++i) {
      if (src_slots[i] == dst_slots[i]) continue;
      k_cache[l].select(0, dst_slots[i]).copy_(k_cache[l].select(0, src_slots[i]));
      v_cache[l].select(0, dst_slots[i]).copy_(v_cache[l].select(0, src_slots[i]));
      if (is_int8_kv_) {
        k_scale[l]
            .select(0, dst_slots[i])
            .copy_(k_scale[l].select(0, src_slots[i]));
        v_scale[l]
            .select(0, dst_slots[i])
            .copy_(v_scale[l].select(0, src_slots[i]));
      }
    }
  }
}

void FttKvCache::ResetAll() {
  if (step_pos.defined()) step_pos.zero_();
  if (valid_len.defined()) valid_len.zero_();
}

// ---------------------------------------------------------------------------
// TemporalCausalAttentionImpl
// ---------------------------------------------------------------------------
TemporalCausalAttentionImpl::TemporalCausalAttentionImpl(
    int64_t d_model, int64_t num_heads, int64_t temporal_window,
    int64_t max_rope_len)
    : d_model_(d_model),
      num_heads_(num_heads),
      head_dim_(d_model / num_heads),
      temporal_window_(temporal_window) {
  TORCH_CHECK(d_model_ % num_heads_ == 0,
              "TemporalCausalAttention d_model must be divisible by num_heads");
  q_proj = register_module(
      "q_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  k_proj = register_module(
      "k_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  v_proj = register_module(
      "v_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  o_proj = register_module(
      "o_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  rope = register_module("rope", RotaryEmbedding(head_dim_, max_rope_len));
}

void TemporalCausalAttentionImpl::PrepareInferenceCache(
    torch::ScalarType dtype, bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  cached_qkv_w_ =
      torch::cat({q_proj->weight, k_proj->weight, v_proj->weight}, /*dim=*/0)
          .to(dev, dtype)
          .contiguous();
  cached_o_w_ = o_proj->weight.to(dev, dtype).contiguous();
  cached_cos_f32_ =
      rope->cos_cached.to(dev, torch::kFloat32).contiguous();
  cached_sin_f32_ =
      rope->sin_cached.to(dev, torch::kFloat32).contiguous();
  infer_cache_use_fp8_ = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  if (infer_cache_use_fp8_) {
    cached_qkv_fp8_.Prepare(cached_qkv_w_);
    cached_o_fp8_.Prepare(cached_o_w_);
  } else {
    cached_qkv_fp8_.Invalidate();
    cached_o_fp8_.Invalidate();
  }
  infer_cache_valid_ = true;
}

bool TemporalCausalAttentionImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype, bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  const int64_t D = d_model_;
  const bool want_fp8 = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  const bool valid =
      infer_cache_valid_ && (infer_cache_use_fp8_ == want_fp8) &&
      HasExactCacheTensor(cached_qkv_w_, dev, dtype, {3 * D, D}) &&
      HasExactCacheTensor(cached_o_w_, dev, dtype, {D, D}) &&
      HasExactCacheTensor(cached_cos_f32_, dev, torch::kFloat32,
                          rope->cos_cached.sizes()) &&
      HasExactCacheTensor(cached_sin_f32_, dev, torch::kFloat32,
                          rope->sin_cached.sizes());
  if (!valid) {
    PrepareInferenceCache(dtype, use_fp8);
    return false;
  }
  cached_qkv_w_.narrow(0, 0, D).copy_(q_proj->weight);
  cached_qkv_w_.narrow(0, D, D).copy_(k_proj->weight);
  cached_qkv_w_.narrow(0, 2 * D, D).copy_(v_proj->weight);
  cached_o_w_.copy_(o_proj->weight);
  cached_cos_f32_.copy_(rope->cos_cached);
  cached_sin_f32_.copy_(rope->sin_cached);
  if (want_fp8) {
    bool fp8_ok = cached_qkv_fp8_.RefreshInPlace(cached_qkv_w_);
    fp8_ok = cached_o_fp8_.RefreshInPlace(cached_o_w_) && fp8_ok;
    return fp8_ok;
  }
  return true;
}

void TemporalCausalAttentionImpl::InvalidateInferenceCache() {
  cached_qkv_w_ = torch::Tensor();
  cached_o_w_ = torch::Tensor();
  cached_qkv_fp8_.Invalidate();
  cached_o_fp8_.Invalidate();
  cached_cos_f32_ = torch::Tensor();
  cached_sin_f32_ = torch::Tensor();
  infer_cache_use_fp8_ = false;
  infer_cache_valid_ = false;
}

torch::Tensor TemporalCausalAttentionImpl::ComputeEpisodePositions(
    const torch::Tensor& episode_ids) {
  TORCH_CHECK(episode_ids.dim() == 2,
              "ComputeEpisodePositions expects [B, T] tensor");
  const int64_t B = episode_ids.size(0);
  const int64_t T = episode_ids.size(1);
  auto idx_opts = episode_ids.options().dtype(torch::kInt64);
  if (T == 0) {
    return torch::empty({B, 0}, idx_opts);
  }
  if (T == 1) {
    return torch::zeros({B, 1}, idx_opts);
  }
  torch::Tensor t_idx =
      torch::arange(T, idx_opts).unsqueeze(0).expand({B, T});
  torch::Tensor is_reset =
      torch::zeros({B, T}, episode_ids.options().dtype(torch::kBool));
  is_reset.narrow(1, 0, 1).fill_(true);
  is_reset.narrow(1, 1, T - 1)
      .copy_(episode_ids.narrow(1, 1, T - 1) !=
             episode_ids.narrow(1, 0, T - 1));
  torch::Tensor reset_indices =
      torch::where(is_reset, t_idx, torch::zeros_like(t_idx));
  torch::Tensor last_reset = std::get<0>(reset_indices.cummax(/*dim=*/1));
  return t_idx - last_reset;
}

torch::Tensor TemporalCausalAttentionImpl::ForwardSequence(
    const torch::Tensor& x, const torch::Tensor& episode_ids,
    const FttSeqAttnMeta* seq_meta_opt) {
  TORCH_CHECK(x.dim() == 4, "ForwardSequence expects x [B, T, F, D]");
  const int64_t B = x.size(0);
  const int64_t T = x.size(1);
  const int64_t F = x.size(2);
  const int64_t D = x.size(3);
  TORCH_CHECK(D == d_model_, "ForwardSequence d_model mismatch");
  TORCH_CHECK(episode_ids.dim() == 2 && episode_ids.size(0) == B &&
                  episode_ids.size(1) == T,
              "ForwardSequence episode_ids shape mismatch");
  if (B == 0 || T == 0) {
    return torch::empty({B, T, F, D}, x.options());
  }

  const bool use_infer_cache =
      !is_training() && infer_cache_valid_ && cached_qkv_w_.defined() &&
      cached_o_w_.defined() && cached_qkv_w_.device() == x.device() &&
      cached_qkv_w_.scalar_type() == x.scalar_type();
  torch::Tensor qkv_raw;
  if (use_infer_cache) {
    qkv_raw = infer_cache_use_fp8_
                  ? cached_qkv_fp8_.Forward(x, cached_qkv_w_)
                  : at::linear(x, cached_qkv_w_);
  } else {
    torch::Tensor qkv_w =
        torch::cat({q_proj->weight, k_proj->weight, v_proj->weight}, /*dim=*/0);
    qkv_raw = at::linear(x, qkv_w);
  }

  torch::Tensor q, k, v, mask_bf;
  if (seq_meta_opt != nullptr) {
    TORCH_CHECK(seq_meta_opt->cos_bf.defined() &&
                    seq_meta_opt->sin_bf.defined() &&
                    seq_meta_opt->mask_bf.defined(),
                "ForwardSequence seq_meta_opt tensors must be defined");
    torch::Tensor cos_bf =
        ToIfNeeded(seq_meta_opt->cos_bf, qkv_raw.device(),
                   qkv_raw.scalar_type());
    torch::Tensor sin_bf =
        ToIfNeeded(seq_meta_opt->sin_bf, qkv_raw.device(),
                   qkv_raw.scalar_type());
    const bool rope_shape_ok =
        ((cos_bf.dim() == 4 && cos_bf.size(0) == B * F &&
          cos_bf.size(1) == 1 && cos_bf.size(2) == T &&
          cos_bf.size(3) == head_dim_) ||
         (cos_bf.dim() == 3 && cos_bf.size(0) == B * F &&
          cos_bf.size(1) == T && cos_bf.size(2) == head_dim_)) &&
        (sin_bf.sizes() == cos_bf.sizes());
    if (rope_shape_ok && qkv_raw.is_cuda() &&
        (qkv_raw.scalar_type() == torch::kBFloat16 ||
         qkv_raw.scalar_type() == torch::kFloat32) &&
        FttCudaKernelsAvailable() && qkv_raw.numel() > 0 &&
        qkv_raw.is_contiguous()) {
      auto qkv_outs = FttFusedTempQkvPermuteRopeFn::apply(
          qkv_raw, cos_bf, sin_bf, B, T, F, num_heads_, head_dim_);
      q = qkv_outs[0];
      k = qkv_outs[1];
      v = qkv_outs[2];
    } else {
      torch::Tensor qkv = qkv_raw
                              .view({B, T, F, 3, num_heads_, head_dim_})
                              .permute({3, 0, 2, 4, 1, 5})
                              .contiguous()
                              .view({3, B * F, num_heads_, T, head_dim_});
      q = qkv[0];
      k = qkv[1];
      v = qkv[2];
      const int64_t half = head_dim_ / 2;
      torch::Tensor q1 = q.narrow(-1, 0, half);
      torch::Tensor q2 = q.narrow(-1, half, half);
      torch::Tensor q_rot = torch::cat({-q2, q1}, /*dim=*/-1);
      q = (q * cos_bf + q_rot * sin_bf).contiguous();

      torch::Tensor k1 = k.narrow(-1, 0, half);
      torch::Tensor k2 = k.narrow(-1, half, half);
      torch::Tensor k_rot = torch::cat({-k2, k1}, /*dim=*/-1);
      k = (k * cos_bf + k_rot * sin_bf).contiguous();
    }

    mask_bf = seq_meta_opt->mask_bf;
  } else {
    torch::Tensor qkv = qkv_raw
                            .view({B, T, F, 3, num_heads_, head_dim_})
                            .permute({3, 0, 2, 4, 1, 5})
                            .contiguous()
                            .view({3, B * F, num_heads_, T, head_dim_});
    q = qkv[0];
    k = qkv[1];
    v = qkv[2];
    torch::Tensor ep_ids = ToIfNeeded(episode_ids, x.device(), torch::kInt64);
    torch::Tensor positions = ComputeEpisodePositions(ep_ids);
    torch::Tensor pos_bf =
        positions.unsqueeze(1).expand({B, F, T}).reshape({B * F, T});
    q = rope->Apply(q, pos_bf).contiguous();
    k = rope->Apply(k, pos_bf).contiguous();

    auto idx_opts = ep_ids.options();
    torch::Tensor q_t = torch::arange(T, idx_opts).view({1, 1, T, 1});
    torch::Tensor k_tau = torch::arange(T, idx_opts).view({1, 1, 1, T});
    torch::Tensor causal = (k_tau <= q_t);
    torch::Tensor window = ((q_t - k_tau) < temporal_window_);
    torch::Tensor same_ep =
        (ep_ids.view({B, 1, T, 1}) == ep_ids.view({B, 1, 1, T}));
    torch::Tensor mask = (causal & window & same_ep);  // [B, 1, T, T]
    mask_bf = mask.unsqueeze(1)
                  .expand({B, F, 1, T, T})
                  .reshape({B * F, 1, T, T})
                  .contiguous();
  }

  torch::Tensor attn_out = at::scaled_dot_product_attention(
      q, k, v, mask_bf, /*dropout_p=*/0.0, /*is_causal=*/false);
  torch::Tensor out = attn_out.view({B, F, num_heads_, T, head_dim_})
                          .permute({0, 3, 1, 2, 4})
                          .contiguous()
                          .reshape({B, T, F, D});
  if (use_infer_cache && cached_o_w_.scalar_type() == out.scalar_type()) {
    return infer_cache_use_fp8_
               ? cached_o_fp8_.Forward(out, cached_o_w_)
               : at::linear(out, cached_o_w_);
  }
  return o_proj->forward(out);
}

torch::Tensor TemporalCausalAttentionImpl::ForwardStep(
    const torch::Tensor& x, int64_t layer_idx, FttKvCache& cache,
    const torch::Tensor& slot_indices, bool advance_pos,
    const FttStepCacheMeta* meta_opt) {
  TORCH_CHECK(x.dim() == 3, "ForwardStep expects x [B_sub, F, D]");
  const int64_t B_sub = x.size(0);
  const int64_t F = x.size(1);
  const int64_t D = x.size(2);
  TORCH_CHECK(D == d_model_, "ForwardStep d_model mismatch");
  if (B_sub == 0) {
    return torch::empty({0, F, D}, x.options());
  }
  TORCH_CHECK(layer_idx >= 0 &&
                  layer_idx < static_cast<int64_t>(cache.k_cache.size()),
              "ForwardStep invalid layer_idx or unallocated KV cache");

  const bool use_fused_cuda =
      !is_training() && x.is_cuda() && head_dim_ == 64 &&
      FttCudaKernelsAvailable() &&
      layer_idx >= 0 &&
      layer_idx < static_cast<int64_t>(cache.k_cache.size()) &&
      ((x.scalar_type() == torch::kBFloat16 && cache.is_int8_kv_ &&
        cache.k_cache[layer_idx].scalar_type() == torch::kInt8 &&
        layer_idx < static_cast<int64_t>(cache.k_scale.size())) ||
       ((x.scalar_type() == torch::kBFloat16 ||
         x.scalar_type() == torch::kFloat32) &&
        !cache.is_int8_kv_ &&
        cache.k_cache[layer_idx].scalar_type() == x.scalar_type()));

  if (use_fused_cuda) {
    torch::Tensor slots =
        ToIfNeeded(slot_indices, cache.step_pos.device(), torch::kInt64)
            .contiguous();
    TORCH_CHECK(slots.dim() == 1 && slots.size(0) == B_sub,
                "ForwardStep slot_indices shape mismatch");

    torch::Tensor qkv;
    if (infer_cache_valid_ && cached_qkv_w_.defined() &&
        cached_qkv_w_.device() == x.device() &&
        cached_qkv_w_.scalar_type() == x.scalar_type()) {
      torch::Tensor qkv_proj =
          infer_cache_use_fp8_
              ? cached_qkv_fp8_.Forward(x, cached_qkv_w_)
              : at::linear(x, cached_qkv_w_);
      qkv = qkv_proj.view({B_sub, F, 3, num_heads_, 64}).contiguous();
    } else {
      torch::Tensor q = q_proj->forward(x);
      torch::Tensor k = k_proj->forward(x);
      torch::Tensor v = v_proj->forward(x);
      qkv = torch::stack({q, k, v}, /*dim=*/2)
                .view({B_sub, F, 3, num_heads_, 64})
                .contiguous();
    }

    torch::Tensor attn_out =
        torch::empty({B_sub, F, num_heads_, 64}, x.options());

    torch::Tensor cos_f32 =
        (infer_cache_valid_ && cached_cos_f32_.defined() &&
         cached_cos_f32_.device() == x.device())
            ? cached_cos_f32_
            : ToIfNeeded(rope->cos_cached, x.device(), torch::kFloat32)
                  .contiguous();
    torch::Tensor sin_f32 =
        (infer_cache_valid_ && cached_sin_f32_.defined() &&
         cached_sin_f32_.device() == x.device())
            ? cached_sin_f32_
            : ToIfNeeded(rope->sin_cached, x.device(), torch::kFloat32)
                  .contiguous();

    if (cache.is_int8_kv_) {
      LaunchFttKvRopeAttnInt8KvKernel(
          qkv, cache.k_cache[layer_idx], cache.v_cache[layer_idx],
          cache.k_scale[layer_idx], cache.v_scale[layer_idx], slots,
          cache.step_pos, cache.valid_len, cos_f32, sin_f32, attn_out);
    } else {
      LaunchFttKvRopeAttnKernel(qkv, cache.k_cache[layer_idx],
                                cache.v_cache[layer_idx], slots, cache.step_pos,
                                cache.valid_len, cos_f32, sin_f32, attn_out);
    }
    if (advance_pos) {
      LaunchFttAdvanceKvPosKernel(slots, cache.step_pos, cache.valid_len,
                                  temporal_window_);
    }

    torch::Tensor out = attn_out.view({B_sub, F, D});
    if (infer_cache_valid_ && cached_o_w_.defined() &&
        cached_o_w_.device() == out.device() &&
        cached_o_w_.scalar_type() == out.scalar_type()) {
      return infer_cache_use_fp8_
                 ? cached_o_fp8_.Forward(out, cached_o_w_)
                 : at::linear(out, cached_o_w_);
    }
    return o_proj->forward(out);
  }

  FttStepCacheMeta local_meta;
  const FttStepCacheMeta* meta_ptr = meta_opt;
  if (meta_ptr == nullptr) {
    local_meta = BuildStepCacheMeta(cache, slot_indices, B_sub, F,
                                    temporal_window_, cached_slot_arange_);
    meta_ptr = &local_meta;
  }
  const FttStepCacheMeta& meta = *meta_ptr;

  torch::Tensor q =
      q_proj->forward(x).view({B_sub, F, num_heads_, head_dim_});
  torch::Tensor k =
      k_proj->forward(x).view({B_sub, F, num_heads_, head_dim_});
  torch::Tensor v =
      v_proj->forward(x).view({B_sub, F, num_heads_, head_dim_});

  // [B_sub * F, H, 1, hd]
  torch::Tensor q_4d =
      q.reshape({B_sub * F, 1, num_heads_, head_dim_}).transpose(1, 2);
  torch::Tensor k_4d =
      k.reshape({B_sub * F, 1, num_heads_, head_dim_}).transpose(1, 2);
  q_4d = rope->Apply(q_4d, meta.pos_bf).contiguous();
  k_4d = rope->Apply(k_4d, meta.pos_bf);

  torch::Tensor k_to_store = ToDtypeIfNeeded(
      k_4d.transpose(1, 2).reshape({B_sub, F, num_heads_, head_dim_}),
      cache.k_cache[layer_idx].scalar_type());
  torch::Tensor v_to_store =
      ToDtypeIfNeeded(v, cache.v_cache[layer_idx].scalar_type());

  using torch::indexing::Slice;
  cache.k_cache[layer_idx].index_put_(
      {meta.slots, Slice(), Slice(), meta.write_idx, Slice()}, k_to_store);
  cache.v_cache[layer_idx].index_put_(
      {meta.slots, Slice(), Slice(), meta.write_idx, Slice()}, v_to_store);

  const auto q_dtype = q_4d.scalar_type();
  torch::Tensor k_win =
      cache.k_cache[layer_idx]
          .index_select(0, meta.slots)
          .reshape({B_sub * F, num_heads_, temporal_window_, head_dim_});
  if (k_win.scalar_type() != q_dtype) {
    k_win = k_win.to(q_dtype);
  }
  if (!k_win.is_contiguous()) {
    k_win = k_win.contiguous();
  }

  torch::Tensor v_win =
      cache.v_cache[layer_idx]
          .index_select(0, meta.slots)
          .reshape({B_sub * F, num_heads_, temporal_window_, head_dim_});
  if (v_win.scalar_type() != q_dtype) {
    v_win = v_win.to(q_dtype);
  }
  if (!v_win.is_contiguous()) {
    v_win = v_win.contiguous();
  }

  torch::Tensor attn_out = at::scaled_dot_product_attention(
      q_4d, k_win, v_win, meta.mask_bf, /*dropout_p=*/0.0, /*is_causal=*/false);
  torch::Tensor out = attn_out.squeeze(2)
                          .contiguous()
                          .view({B_sub, F, num_heads_, head_dim_})
                          .reshape({B_sub, F, D});

  if (advance_pos) {
    cache.step_pos.index_copy_(0, meta.slots, meta.pos + 1);
    cache.valid_len.index_copy_(0, meta.slots, meta.new_valid);
  }
  return o_proj->forward(out);
}

// ---------------------------------------------------------------------------
// CrossFieldAttentionImpl
// ---------------------------------------------------------------------------
CrossFieldAttentionImpl::CrossFieldAttentionImpl(int64_t d_model,
                                                 int64_t num_heads)
    : d_model_(d_model),
      num_heads_(num_heads),
      head_dim_(d_model / num_heads) {
  TORCH_CHECK(d_model_ % num_heads_ == 0,
              "CrossFieldAttention d_model must be divisible by num_heads");
  q_proj = register_module(
      "q_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  k_proj = register_module(
      "k_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  v_proj = register_module(
      "v_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
  o_proj = register_module(
      "o_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(d_model_, d_model_).bias(false)));
}

void CrossFieldAttentionImpl::PrepareInferenceCache(torch::ScalarType dtype,
                                                    bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  cached_qkv_w_ =
      torch::cat({q_proj->weight, k_proj->weight, v_proj->weight}, /*dim=*/0)
          .to(dev, dtype)
          .contiguous();
  cached_o_w_ = o_proj->weight.to(dev, dtype).contiguous();
  infer_cache_use_fp8_ = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  if (infer_cache_use_fp8_) {
    cached_qkv_fp8_.Prepare(cached_qkv_w_);
    cached_o_fp8_.Prepare(cached_o_w_);
  } else {
    cached_qkv_fp8_.Invalidate();
    cached_o_fp8_.Invalidate();
  }
  infer_cache_valid_ = true;
}

bool CrossFieldAttentionImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype, bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  const int64_t D = d_model_;
  const bool want_fp8 = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  const bool valid =
      infer_cache_valid_ && (infer_cache_use_fp8_ == want_fp8) &&
      HasExactCacheTensor(cached_qkv_w_, dev, dtype, {3 * D, D}) &&
      HasExactCacheTensor(cached_o_w_, dev, dtype, {D, D});
  if (!valid) {
    PrepareInferenceCache(dtype, use_fp8);
    return false;
  }
  cached_qkv_w_.narrow(0, 0, D).copy_(q_proj->weight);
  cached_qkv_w_.narrow(0, D, D).copy_(k_proj->weight);
  cached_qkv_w_.narrow(0, 2 * D, D).copy_(v_proj->weight);
  cached_o_w_.copy_(o_proj->weight);
  if (want_fp8) {
    bool fp8_ok = cached_qkv_fp8_.RefreshInPlace(cached_qkv_w_);
    fp8_ok = cached_o_fp8_.RefreshInPlace(cached_o_w_) && fp8_ok;
    return fp8_ok;
  }
  return true;
}

void CrossFieldAttentionImpl::InvalidateInferenceCache() {
  cached_qkv_w_ = torch::Tensor();
  cached_o_w_ = torch::Tensor();
  cached_qkv_fp8_.Invalidate();
  cached_o_fp8_.Invalidate();
  infer_cache_use_fp8_ = false;
  infer_cache_valid_ = false;
}

torch::Tensor CrossFieldAttentionImpl::forward(const torch::Tensor& x) {
  TORCH_CHECK(x.dim() == 3, "CrossFieldAttention expects x [N, F, D]");
  const int64_t N = x.size(0);
  const int64_t F = x.size(1);
  const int64_t D = x.size(2);
  if (N == 0) {
    return torch::empty({0, F, D}, x.options());
  }
  const bool use_infer_cache =
      !is_training() && infer_cache_valid_ && cached_qkv_w_.defined() &&
      cached_o_w_.defined() && cached_qkv_w_.device() == x.device() &&
      cached_qkv_w_.scalar_type() == x.scalar_type();
  torch::Tensor q, k, v;
  if (use_infer_cache) {
    torch::Tensor qkv_proj =
        infer_cache_use_fp8_
            ? cached_qkv_fp8_.Forward(x, cached_qkv_w_)
            : at::linear(x, cached_qkv_w_);
    torch::Tensor qkv = qkv_proj
                            .view({N, F, 3, num_heads_, head_dim_})
                            .permute({2, 0, 3, 1, 4});
    if (!x.is_cuda()) {
      qkv = qkv.contiguous();
    }
    q = qkv[0];
    k = qkv[1];
    v = qkv[2];
  } else {
    torch::Tensor qkv_w =
        torch::cat({q_proj->weight, k_proj->weight, v_proj->weight}, /*dim=*/0);
    torch::Tensor qkv = at::linear(x, qkv_w)
                            .view({N, F, 3, num_heads_, head_dim_})
                            .permute({2, 0, 3, 1, 4});
    if (!x.is_cuda()) {
      qkv = qkv.contiguous();
    }
    q = qkv[0];
    k = qkv[1];
    v = qkv[2];
  }
  torch::Tensor attn_out = at::scaled_dot_product_attention(
      q, k, v, /*attn_mask=*/std::nullopt, /*dropout_p=*/0.0,
      /*is_causal=*/false);
  torch::Tensor out = attn_out.transpose(1, 2).contiguous().view({N, F, D});
  if (use_infer_cache && cached_o_w_.scalar_type() == out.scalar_type()) {
    return infer_cache_use_fp8_
               ? cached_o_fp8_.Forward(out, cached_o_w_)
               : at::linear(out, cached_o_w_);
  }
  return o_proj->forward(out);
}

// ---------------------------------------------------------------------------
// FttBlockImpl
// ---------------------------------------------------------------------------
FttBlockImpl::FttBlockImpl(const FttConfig& cfg)
    : has_temporal_(cfg.temporal_window > 1) {
  if (has_temporal_) {
    norm1 = register_module("norm1", RmsNorm(cfg.d_model));
    temporal_attn = register_module(
        "temporal_attn",
        TemporalCausalAttention(cfg.d_model, cfg.num_heads, cfg.temporal_window,
                                cfg.max_rope_len));
  }
  norm2 = register_module("norm2", RmsNorm(cfg.d_model));
  field_attn = register_module(
      "field_attn", CrossFieldAttention(cfg.d_model, cfg.num_heads));
  norm3 = register_module("norm3", RmsNorm(cfg.d_model));
  ffn = register_module("ffn",
                        SwiGluFfn(cfg.d_model, cfg.d_model * cfg.ffn_mult));
}

void FttBlockImpl::PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8) {
  if (has_temporal_ && temporal_attn) {
    temporal_attn->PrepareInferenceCache(dtype, use_fp8);
  }
  if (field_attn) {
    field_attn->PrepareInferenceCache(dtype, use_fp8);
  }
  if (ffn) {
    ffn->PrepareInferenceCache(dtype, use_fp8);
  }
}

bool FttBlockImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                                bool use_fp8) {
  bool all_in_place = true;
  if (has_temporal_ && temporal_attn) {
    if (!temporal_attn->RefreshInferenceCacheInPlace(dtype, use_fp8)) {
      all_in_place = false;
    }
  }
  if (field_attn) {
    if (!field_attn->RefreshInferenceCacheInPlace(dtype, use_fp8)) {
      all_in_place = false;
    }
  }
  if (ffn) {
    if (!ffn->RefreshInferenceCacheInPlace(dtype, use_fp8)) {
      all_in_place = false;
    }
  }
  return all_in_place;
}

void FttBlockImpl::InvalidateInferenceCache() {
  if (has_temporal_ && temporal_attn) {
    temporal_attn->InvalidateInferenceCache();
  }
  if (field_attn) {
    field_attn->InvalidateInferenceCache();
  }
  if (ffn) {
    ffn->InvalidateInferenceCache();
  }
}

torch::Tensor FttBlockImpl::ForwardSequence(
    const torch::Tensor& x, const torch::Tensor& episode_ids,
    const FttSeqAttnMeta* seq_meta_opt) {
  torch::Tensor h = x;
  if (has_temporal_) {
    h = h + temporal_attn->ForwardSequence(norm1->forward(h), episode_ids,
                                           seq_meta_opt);
  }
  const int64_t B = h.size(0);
  const int64_t T = h.size(1);
  const int64_t F = h.size(2);
  const int64_t D = h.size(3);
  torch::Tensor h_flat = h.reshape({B * T, F, D});
  h_flat = h_flat + field_attn->forward(norm2->forward(h_flat));
  h_flat = h_flat + ffn->forward(norm3->forward(h_flat));
  return h_flat.view({B, T, F, D});
}

torch::Tensor FttBlockImpl::ForwardStep(const torch::Tensor& x,
                                        int64_t layer_idx, FttKvCache& cache,
                                        const torch::Tensor& slot_indices,
                                        bool advance_pos,
                                        const FttStepCacheMeta* meta_opt) {
  torch::Tensor h = x;
  if (has_temporal_) {
    h = h + temporal_attn->ForwardStep(norm1->forward(h), layer_idx, cache,
                                       slot_indices, advance_pos, meta_opt);
  }
  h = h + field_attn->forward(norm2->forward(h));
  h = h + ffn->forward(norm3->forward(h));
  return h;
}

torch::Tensor FttBlockImpl::ForwardSpatialOnly(const torch::Tensor& x) {
  torch::Tensor h = x;
  h = h + field_attn->forward(norm2->forward(h));
  h = h + ffn->forward(norm3->forward(h));
  return h;
}

}  // namespace dune_ftt
}  // namespace open_spiel
