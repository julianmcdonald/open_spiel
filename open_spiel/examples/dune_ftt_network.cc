#include "open_spiel/examples/dune_ftt_network.h"

#include <ATen/autocast_mode.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"
#include "open_spiel/examples/dune_hl_gauss.h"
#include "open_spiel/examples/dune_sha256.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

constexpr double kHeadOutInitScale = 0.01;

void InitHeadOutLinear(torch::nn::Linear& lin) {
  torch::NoGradGuard no_grad;
  lin->weight.mul_(kHeadOutInitScale);
  if (lin->bias.defined()) {
    lin->bias.zero_();
  }
}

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

int64_t ReadJsonInt(const json::Object& obj, const char* key,
                    int64_t default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsInt()) return it->second.GetInt();
  if (it->second.IsDouble()) return static_cast<int64_t>(it->second.GetDouble());
  return default_val;
}

double ReadJsonDouble(const json::Object& obj, const char* key,
                      double default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsDouble()) return it->second.GetDouble();
  if (it->second.IsInt()) return static_cast<double>(it->second.GetInt());
  return default_val;
}

bool ReadJsonBool(const json::Object& obj, const char* key, bool default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsBool()) return it->second.GetBool();
  if (it->second.IsString()) return it->second.GetString() == "true";
  return default_val;
}

std::string ReadJsonString(const json::Object& obj, const char* key,
                           const std::string& default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsString()) return it->second.GetString();
  return default_val;
}

inline torch::Tensor ToDtypeIfNeeded(const torch::Tensor& t,
                                     torch::ScalarType dtype) {
  return (t.scalar_type() == dtype) ? t : t.to(dtype);
}

inline torch::Tensor ToIfNeeded(const torch::Tensor& t, torch::Device dev,
                                torch::ScalarType dtype) {
  const bool same_dev = (t.device() == dev);
  const bool same_dtype = (t.scalar_type() == dtype);
  if (same_dev && same_dtype) {
    return t;
  }
  if (same_dev) {
    return t.to(dtype);
  }
  if (same_dtype) {
    return t.to(dev);
  }
  return t.to(dev, dtype);
}

bool HasExactCacheTensor(const torch::Tensor& t, torch::Device dev,
                         torch::ScalarType dtype,
                         torch::IntArrayRef expected_sizes) {
  return t.defined() && t.device() == dev && t.scalar_type() == dtype &&
         t.is_contiguous() && t.sizes() == expected_sizes;
}

bool HasExactAliasTensor(const torch::Tensor& alias,
                         const torch::Tensor& parent, torch::Device dev,
                         torch::ScalarType dtype,
                         torch::IntArrayRef expected_sizes) {
  return HasExactCacheTensor(alias, dev, dtype, expected_sizes) &&
         alias.is_alias_of(parent) && alias.data_ptr() == parent.data_ptr();
}

FttStepCacheMeta BuildStepCacheMeta(const FttKvCache& cache,
                                    const torch::Tensor& slot_indices,
                                    int64_t B_sub, int64_t num_fields,
                                    int64_t temporal_window,
                                    torch::Tensor& cached_slot_arange) {
  FttStepCacheMeta meta;
  const torch::Device cache_dev = cache.step_pos.device();
  meta.slots = ToIfNeeded(slot_indices, cache_dev, torch::kInt64);
  TORCH_CHECK(meta.slots.dim() == 1 && meta.slots.size(0) == B_sub,
              "ForwardStep slot_indices shape mismatch");
  meta.pos = cache.step_pos.index_select(0, meta.slots);
  torch::Tensor prev_valid = cache.valid_len.index_select(0, meta.slots);
  meta.write_idx = torch::remainder(meta.pos, temporal_window);
  meta.new_valid = torch::clamp_max(prev_valid + 1, temporal_window);
  meta.pos_bf = meta.pos.unsqueeze(1)
                    .expand({B_sub, num_fields})
                    .reshape({B_sub * num_fields, 1});
  if (!cached_slot_arange.defined() ||
      cached_slot_arange.device() != cache_dev ||
      cached_slot_arange.size(1) != temporal_window) {
    cached_slot_arange = torch::arange(temporal_window, meta.slots.options())
                             .view({1, temporal_window});
  }
  torch::Tensor valid_mask =
      cached_slot_arange < meta.new_valid.unsqueeze(1);  // [B_sub, W]
  meta.mask_bf = valid_mask.unsqueeze(1)
                     .expand({B_sub, num_fields, temporal_window})
                     .reshape({B_sub * num_fields, 1, 1, temporal_window})
                     .contiguous();
  return meta;
}

}  // namespace

// ---------------------------------------------------------------------------
// RmsNormImpl
// ---------------------------------------------------------------------------
RmsNormImpl::RmsNormImpl(int64_t dim, double eps) : eps_(eps) {
  weight = register_parameter("weight", torch::ones({dim}));
}

torch::Tensor RmsNormImpl::forward(const torch::Tensor& x) {
  const auto orig_dtype = x.scalar_type();
  return at::rms_norm(x, {weight.size(0)}, ToDtypeIfNeeded(weight, orig_dtype),
                      eps_);
}

// ---------------------------------------------------------------------------
// RotaryEmbeddingImpl
// ---------------------------------------------------------------------------
RotaryEmbeddingImpl::RotaryEmbeddingImpl(int64_t head_dim, int64_t max_rope_len,
                                         double base)
    : head_dim_(head_dim), max_rope_len_(max_rope_len) {
  TORCH_CHECK(head_dim_ > 0 && head_dim_ % 2 == 0,
              "RotaryEmbedding requires positive even head_dim, got ",
              head_dim_);
  torch::Tensor inv_freq =
      1.0 / torch::pow(base, torch::arange(0, head_dim_, 2, torch::kFloat32) /
                                 static_cast<double>(head_dim_));
  torch::Tensor t = torch::arange(0, max_rope_len_, torch::kFloat32);
  torch::Tensor freqs = torch::outer(t, inv_freq);
  torch::Tensor emb = torch::cat({freqs, freqs}, /*dim=*/-1);
  cos_cached = register_buffer("cos_cached", torch::cos(emb));
  sin_cached = register_buffer("sin_cached", torch::sin(emb));
}

torch::Tensor RotaryEmbeddingImpl::Apply(const torch::Tensor& x,
                                         const torch::Tensor& positions) const {
  TORCH_CHECK(x.dim() == 4 && x.size(3) == head_dim_,
              "RotaryEmbedding::Apply expects [N, H, L, head_dim]");
  torch::Tensor pos;
  if (positions.dim() == 1) {
    if (x.size(2) == 1 && positions.size(0) == x.size(0)) {
      pos = positions.unsqueeze(1);
    } else {
      pos = positions.unsqueeze(0);
    }
  } else {
    pos = positions;
  }
  TORCH_CHECK(pos.dim() == 2 && pos.size(1) == x.size(2),
              "RotaryEmbedding::Apply position shape mismatch");
  pos = ToIfNeeded(pos, cos_cached.device(), torch::kInt64)
            .clamp(0, max_rope_len_ - 1);
  const int64_t P = pos.size(0);
  const int64_t L = pos.size(1);
  const auto x_dtype = x.scalar_type();
  torch::Tensor cos =
      ToDtypeIfNeeded(cos_cached.index_select(0, pos.reshape({-1}))
                          .view({P, 1, L, head_dim_}),
                      x_dtype);
  torch::Tensor sin =
      ToDtypeIfNeeded(sin_cached.index_select(0, pos.reshape({-1}))
                          .view({P, 1, L, head_dim_}),
                      x_dtype);

  const int64_t half = head_dim_ / 2;
  torch::Tensor x1 = x.narrow(-1, 0, half);
  torch::Tensor x2 = x.narrow(-1, half, half);
  torch::Tensor x_rot = torch::cat({-x2, x1}, /*dim=*/-1);
  return x * cos + x_rot * sin;
}

// ---------------------------------------------------------------------------
// Fused Autograd Functions (SwiGLU + Temporal QKV Permute/RoPE)
// ---------------------------------------------------------------------------
torch::Tensor FttFusedSwiGluFn::forward(torch::autograd::AutogradContext* ctx,
                                        const torch::Tensor& gu) {
  torch::Tensor gu_c = gu.is_contiguous() ? gu : gu.contiguous();
  ctx->save_for_backward({gu_c});
  std::vector<int64_t> out_sizes(gu_c.sizes().begin(), gu_c.sizes().end());
  out_sizes.back() = gu_c.size(-1) / 2;
  torch::Tensor out = torch::empty(out_sizes, gu_c.options());
  LaunchFttSwiGluFwdKernel(gu_c, out);
  return out;
}

torch::autograd::variable_list FttFusedSwiGluFn::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  if (!ctx->needs_input_grad(0)) {
    return {torch::Tensor()};
  }
  const auto saved = ctx->get_saved_variables();
  const torch::Tensor& gu = saved[0];
  if (grad_outputs.empty() || !grad_outputs[0].defined()) {
    return {torch::zeros_like(gu)};
  }
  const torch::Tensor& grad_out_raw = grad_outputs[0];
  torch::Tensor grad_out = grad_out_raw.is_contiguous()
                               ? grad_out_raw
                               : grad_out_raw.contiguous();
  torch::Tensor grad_gu = torch::empty_like(gu);
  LaunchFttSwiGluBwdKernel(grad_out, gu, grad_gu);
  return {grad_gu};
}

torch::autograd::variable_list FttFusedTempQkvPermuteRopeFn::forward(
    torch::autograd::AutogradContext* ctx, const torch::Tensor& qkv,
    const torch::Tensor& cos_bf, const torch::Tensor& sin_bf, int64_t B,
    int64_t T, int64_t F, int64_t H, int64_t head_dim) {
  torch::Tensor qkv_c = qkv.is_contiguous() ? qkv : qkv.contiguous();
  torch::Tensor cos_c = cos_bf.is_contiguous() ? cos_bf : cos_bf.contiguous();
  torch::Tensor sin_c = sin_bf.is_contiguous() ? sin_bf : sin_bf.contiguous();

  ctx->save_for_backward({cos_c, sin_c});
  ctx->saved_data["B"] = B;
  ctx->saved_data["T"] = T;
  ctx->saved_data["F"] = F;
  ctx->saved_data["H"] = H;
  ctx->saved_data["head_dim"] = head_dim;

  const auto opts = qkv_c.options();
  torch::Tensor q_out = torch::empty({B * F, H, T, head_dim}, opts);
  torch::Tensor k_out = torch::empty({B * F, H, T, head_dim}, opts);
  torch::Tensor v_out = torch::empty({B * F, H, T, head_dim}, opts);
  LaunchFttTempQkvPermuteRopeFwdKernel(
      qkv_c, cos_c, sin_c, B, T, F, H, head_dim, q_out, k_out, v_out);
  return {q_out, k_out, v_out};
}

torch::autograd::variable_list FttFusedTempQkvPermuteRopeFn::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  if (!ctx->needs_input_grad(0)) {
    return {torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor()};
  }
  const auto saved = ctx->get_saved_variables();
  const torch::Tensor& cos_c = saved[0];
  const torch::Tensor& sin_c = saved[1];
  const int64_t B = ctx->saved_data["B"].toInt();
  const int64_t T = ctx->saved_data["T"].toInt();
  const int64_t F = ctx->saved_data["F"].toInt();
  const int64_t H = ctx->saved_data["H"].toInt();
  const int64_t head_dim = ctx->saved_data["head_dim"].toInt();

  auto prep_grad = [&](size_t idx) -> torch::Tensor {
    if (idx >= grad_outputs.size() || !grad_outputs[idx].defined()) {
      return torch::zeros({B * F, H, T, head_dim}, cos_c.options());
    }
    const torch::Tensor& g = grad_outputs[idx];
    return g.is_contiguous() ? g : g.contiguous();
  };

  torch::Tensor dq = prep_grad(0);
  torch::Tensor dk = prep_grad(1);
  torch::Tensor dv = prep_grad(2);
  torch::Tensor dqkv =
      torch::empty({B, T, F, 3 * H * head_dim}, cos_c.options());
  LaunchFttTempQkvPermuteRopeBwdKernel(
      dq, dk, dv, cos_c, sin_c, B, T, F, H, head_dim, dqkv);
  return {dqkv,
          torch::Tensor(),
          torch::Tensor(),
          torch::Tensor(),
          torch::Tensor(),
          torch::Tensor(),
          torch::Tensor(),
          torch::Tensor()};
}

// ---------------------------------------------------------------------------
// SwiGluFfnImpl
// ---------------------------------------------------------------------------
SwiGluFfnImpl::SwiGluFfnImpl(int64_t d_model, int64_t ffn_dim) {
  w_gate = register_module(
      "w_gate",
      torch::nn::Linear(torch::nn::LinearOptions(d_model, ffn_dim).bias(false)));
  w_up = register_module(
      "w_up",
      torch::nn::Linear(torch::nn::LinearOptions(d_model, ffn_dim).bias(false)));
  w_down = register_module(
      "w_down",
      torch::nn::Linear(torch::nn::LinearOptions(ffn_dim, d_model).bias(false)));
}

void SwiGluFfnImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = w_gate->weight.device();
  cached_gate_up_w_ =
      torch::cat({w_gate->weight, w_up->weight}, /*dim=*/0)
          .to(dev, dtype)
          .contiguous();
  cached_down_w_ = w_down->weight.to(dev, dtype).contiguous();
  infer_cache_valid_ = true;
}

bool SwiGluFfnImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = w_gate->weight.device();
  const int64_t ffn_dim = w_gate->weight.size(0);
  const int64_t d_model = w_gate->weight.size(1);
  const bool valid =
      infer_cache_valid_ &&
      HasExactCacheTensor(cached_gate_up_w_, dev, dtype,
                          {2 * ffn_dim, d_model}) &&
      HasExactCacheTensor(cached_down_w_, dev, dtype, {d_model, ffn_dim});
  if (!valid) {
    PrepareInferenceCache(dtype);
    return false;
  }
  cached_gate_up_w_.narrow(0, 0, ffn_dim).copy_(w_gate->weight);
  cached_gate_up_w_.narrow(0, ffn_dim, ffn_dim).copy_(w_up->weight);
  cached_down_w_.copy_(w_down->weight);
  return true;
}

void SwiGluFfnImpl::InvalidateInferenceCache() {
  cached_gate_up_w_ = torch::Tensor();
  cached_down_w_ = torch::Tensor();
  infer_cache_valid_ = false;
}

torch::Tensor SwiGluFfnImpl::forward(const torch::Tensor& x) {
  auto apply_swiglu = [](const torch::Tensor& gu) {
    if (gu.is_cuda() &&
        (gu.scalar_type() == torch::kBFloat16 ||
         gu.scalar_type() == torch::kFloat32) &&
        FttCudaKernelsAvailable() && gu.numel() > 0) {
      torch::Tensor gu_c = gu.is_contiguous() ? gu : gu.contiguous();
      return FttFusedSwiGluFn::apply(gu_c);
    }
    auto chunks = gu.chunk(2, /*dim=*/-1);
    return torch::silu(chunks[0]) * chunks[1];
  };

  if (!is_training() && infer_cache_valid_ && cached_gate_up_w_.defined() &&
      cached_down_w_.defined() && cached_gate_up_w_.device() == x.device() &&
      cached_gate_up_w_.scalar_type() == x.scalar_type()) {
    torch::Tensor gu = at::linear(x, cached_gate_up_w_);
    return at::linear(apply_swiglu(gu), cached_down_w_);
  }
  torch::Tensor gu_w = torch::cat({w_gate->weight, w_up->weight}, /*dim=*/0);
  torch::Tensor gu = at::linear(x, gu_w);
  return w_down->forward(apply_swiglu(gu));
}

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
    torch::ScalarType dtype) {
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
  infer_cache_valid_ = true;
}

bool TemporalCausalAttentionImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  const int64_t D = d_model_;
  const bool valid =
      infer_cache_valid_ &&
      HasExactCacheTensor(cached_qkv_w_, dev, dtype, {3 * D, D}) &&
      HasExactCacheTensor(cached_o_w_, dev, dtype, {D, D}) &&
      HasExactCacheTensor(cached_cos_f32_, dev, torch::kFloat32,
                          rope->cos_cached.sizes()) &&
      HasExactCacheTensor(cached_sin_f32_, dev, torch::kFloat32,
                          rope->sin_cached.sizes());
  if (!valid) {
    PrepareInferenceCache(dtype);
    return false;
  }
  cached_qkv_w_.narrow(0, 0, D).copy_(q_proj->weight);
  cached_qkv_w_.narrow(0, D, D).copy_(k_proj->weight);
  cached_qkv_w_.narrow(0, 2 * D, D).copy_(v_proj->weight);
  cached_o_w_.copy_(o_proj->weight);
  cached_cos_f32_.copy_(rope->cos_cached);
  cached_sin_f32_.copy_(rope->sin_cached);
  return true;
}

void TemporalCausalAttentionImpl::InvalidateInferenceCache() {
  cached_qkv_w_ = torch::Tensor();
  cached_o_w_ = torch::Tensor();
  cached_cos_f32_ = torch::Tensor();
  cached_sin_f32_ = torch::Tensor();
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
    qkv_raw = at::linear(x, cached_qkv_w_);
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
    return at::linear(out, cached_o_w_);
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
      qkv = at::linear(x, cached_qkv_w_)
                .view({B_sub, F, 3, num_heads_, 64})
                .contiguous();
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
      return at::linear(out, cached_o_w_);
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

void CrossFieldAttentionImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  cached_qkv_w_ =
      torch::cat({q_proj->weight, k_proj->weight, v_proj->weight}, /*dim=*/0)
          .to(dev, dtype)
          .contiguous();
  cached_o_w_ = o_proj->weight.to(dev, dtype).contiguous();
  infer_cache_valid_ = true;
}

bool CrossFieldAttentionImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = q_proj->weight.device();
  const int64_t D = d_model_;
  const bool valid =
      infer_cache_valid_ &&
      HasExactCacheTensor(cached_qkv_w_, dev, dtype, {3 * D, D}) &&
      HasExactCacheTensor(cached_o_w_, dev, dtype, {D, D});
  if (!valid) {
    PrepareInferenceCache(dtype);
    return false;
  }
  cached_qkv_w_.narrow(0, 0, D).copy_(q_proj->weight);
  cached_qkv_w_.narrow(0, D, D).copy_(k_proj->weight);
  cached_qkv_w_.narrow(0, 2 * D, D).copy_(v_proj->weight);
  cached_o_w_.copy_(o_proj->weight);
  return true;
}

void CrossFieldAttentionImpl::InvalidateInferenceCache() {
  cached_qkv_w_ = torch::Tensor();
  cached_o_w_ = torch::Tensor();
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
    torch::Tensor qkv = at::linear(x, cached_qkv_w_)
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
    return at::linear(out, cached_o_w_);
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

void FttBlockImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  if (has_temporal_ && temporal_attn) {
    temporal_attn->PrepareInferenceCache(dtype);
  }
  if (field_attn) {
    field_attn->PrepareInferenceCache(dtype);
  }
  if (ffn) {
    ffn->PrepareInferenceCache(dtype);
  }
}

bool FttBlockImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype) {
  bool all_in_place = true;
  if (has_temporal_ && temporal_attn) {
    if (!temporal_attn->RefreshInferenceCacheInPlace(dtype)) {
      all_in_place = false;
    }
  }
  if (field_attn) {
    if (!field_attn->RefreshInferenceCacheInPlace(dtype)) {
      all_in_place = false;
    }
  }
  if (ffn) {
    if (!ffn->RefreshInferenceCacheInPlace(dtype)) {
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

// ---------------------------------------------------------------------------
// DuneFttFieldEncoderImpl
// ---------------------------------------------------------------------------
DuneFttFieldEncoderImpl::DuneFttFieldEncoderImpl(const FttConfig& cfg,
                                                 bool is_critic)
    : cfg_(cfg), is_critic_(is_critic) {
  const int64_t d_e = cfg_.entity_embed_dim;
  const int64_t d_m = cfg_.d_model;

  card_emb = register_module(
      "card_emb", torch::nn::Embedding(kFttNumCardIds + 1, d_e));
  intrigue_emb = register_module(
      "intrigue_emb", torch::nn::Embedding(kFttNumIntrigueIds + 1, d_e));
  tech_emb = register_module(
      "tech_emb", torch::nn::Embedding(kFttNumTechIds + 1, d_e));
  space_emb = register_module(
      "space_emb", torch::nn::Embedding(kFttNumSpaceIds, d_e));
  conflict_emb = register_module(
      "conflict_emb", torch::nn::Embedding(kFttNumConflictIds + 1, d_e));
  leader_emb = register_module(
      "leader_emb", torch::nn::Embedding(kFttNumLeaderIds + 1, d_e));

  card_content_table =
      register_buffer("card_content_table", BuildCardContentTable());
  intrigue_content_table =
      register_buffer("intrigue_content_table", BuildIntrigueContentTable());
  tech_content_table =
      register_buffer("tech_content_table", BuildTechContentTable());
  space_content_table =
      register_buffer("space_content_table", BuildSpaceContentTable());
  conflict_content_table =
      register_buffer("conflict_content_table", BuildConflictContentTable());

  card_content_proj = register_module(
      "card_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kCardContentDim, d_e).bias(false)));
  intrigue_content_proj = register_module(
      "intrigue_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kIntrigueContentDim, d_e).bias(false)));
  tech_content_proj = register_module(
      "tech_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kTechContentDim, d_e).bias(false)));
  space_content_proj = register_module(
      "space_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kSpaceContentDim, d_e).bias(false)));
  conflict_content_proj = register_module(
      "conflict_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kConflictContentDim, d_e).bias(false)));

  // Self player: leader(d_e) + helena(d_e) + 4*topdeck(4*d_e) + tech_owned(d_e)
  //   + tech_flipped(d_e) + 5*self_card_bags(5*d_e) + self_intrigue(d_e)
  //   + player_scalars(36) = 14*d_e + 36
  // Opp players: leader(d_e) + helena(d_e) + 4*topdeck(4*d_e) + tech_owned(d_e)
  //   + tech_flipped(d_e) + 4*opp_card_bags(4*d_e) + opp_known_hand(d_e)
  //   + opp_ilesa(d_e) + player_scalars(36) = 14*d_e + 36
  const int64_t player_in_dim = 14 * d_e + kFttPlayerScalarDim;
  self_player_proj = register_module(
      "self_player_proj", torch::nn::Linear(player_in_dim, d_m));
  opp_player_proj = register_module(
      "opp_player_proj", torch::nn::Linear(player_in_dim, d_m));

  space_proj = register_module(
      "space_proj", torch::nn::Linear(d_e + kFttSpaceScalarDim, d_m));
  market_proj = register_module(
      "market_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  reserve_proj = register_module(
      "reserve_proj", torch::nn::Linear(kFttMarketScalarDim, d_m));
  tleilaxu_proj = register_module(
      "tleilaxu_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  tech_proj = register_module(
      "tech_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  faction_proj = register_module(
      "faction_proj", torch::nn::Linear(kFttFactionScalarDim, d_m));
  conflict_proj = register_module(
      "conflict_proj", torch::nn::Linear(d_e + kFttConflictScalarDim, d_m));
  hand_proj = register_module(
      "hand_proj", torch::nn::Linear(d_e + kFttHandIntrigueScalarDim, d_m));
  intrigue_proj = register_module(
      "intrigue_proj", torch::nn::Linear(d_e + kFttHandIntrigueScalarDim, d_m));
  global_proj = register_module(
      "global_proj", torch::nn::Linear(5 * d_e + kFttGlobalScalarDim, d_m));

  if (is_critic_) {
    // 2*priv_card_bags(2*d_e) + opp_intrigue(d_e) + ilesa_set_aside(d_e) + vladimir(4)
    priv_player_proj = register_module(
        "priv_player_proj", torch::nn::Linear(4 * d_e + 4, d_m));
    // 3 opponents per faction
    priv_faction_proj =
        register_module("priv_faction_proj", torch::nn::Linear(3, d_m));
  }

  field_pos_emb = register_parameter(
      "field_pos_emb", torch::randn({cfg_.num_fields, d_m}) * 0.02);
}

void DuneFttFieldEncoderImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = field_pos_emb.device();
  cached_card_repr_ =
      (ToIfNeeded(card_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(card_content_table, dev, dtype),
                  ToIfNeeded(card_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_card_repr_126_ = cached_card_repr_.narrow(0, 0, kFttNumCardIds);

  cached_intr_repr_ =
      (ToIfNeeded(intrigue_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(intrigue_content_table, dev, dtype),
                  ToIfNeeded(intrigue_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_intr_repr_62_ = cached_intr_repr_.narrow(0, 0, kFttNumIntrigueIds);

  cached_tech_repr_ =
      (ToIfNeeded(tech_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(tech_content_table, dev, dtype),
                  ToIfNeeded(tech_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_tech_repr_18_ = cached_tech_repr_.narrow(0, 0, kFttNumTechIds);

  cached_space_repr_ =
      (ToIfNeeded(space_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(space_content_table, dev, dtype),
                  ToIfNeeded(space_content_proj->weight, dev, dtype)))
          .contiguous();

  cached_conflict_repr_ =
      (ToIfNeeded(conflict_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(conflict_content_table, dev, dtype),
                  ToIfNeeded(conflict_content_proj->weight, dev, dtype)))
          .contiguous();

  cached_field_pos_emb_ =
      ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0).contiguous();
  infer_cache_valid_ = true;
}

bool DuneFttFieldEncoderImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = field_pos_emb.device();
  const int64_t d_e = cfg_.entity_embed_dim;
  const int64_t d_m = cfg_.d_model;
  const bool valid =
      infer_cache_valid_ &&
      HasExactCacheTensor(cached_card_repr_, dev, dtype,
                          {kFttNumCardIds + 1, d_e}) &&
      HasExactAliasTensor(cached_card_repr_126_, cached_card_repr_, dev, dtype,
                          {kFttNumCardIds, d_e}) &&
      HasExactCacheTensor(cached_intr_repr_, dev, dtype,
                          {kFttNumIntrigueIds + 1, d_e}) &&
      HasExactAliasTensor(cached_intr_repr_62_, cached_intr_repr_, dev, dtype,
                          {kFttNumIntrigueIds, d_e}) &&
      HasExactCacheTensor(cached_tech_repr_, dev, dtype,
                          {kFttNumTechIds + 1, d_e}) &&
      HasExactAliasTensor(cached_tech_repr_18_, cached_tech_repr_, dev, dtype,
                          {kFttNumTechIds, d_e}) &&
      HasExactCacheTensor(cached_space_repr_, dev, dtype,
                          {kFttNumSpaceIds, d_e}) &&
      HasExactCacheTensor(cached_conflict_repr_, dev, dtype,
                          {kFttNumConflictIds + 1, d_e}) &&
      HasExactCacheTensor(cached_field_pos_emb_, dev, dtype,
                          {1, cfg_.num_fields, d_m});
  if (!valid) {
    PrepareInferenceCache(dtype);
    return false;
  }
  auto copy_entity = [&](torch::Tensor& dst, const torch::nn::Embedding& emb,
                         const torch::Tensor& table,
                         const torch::nn::Linear& proj) {
    dst.copy_(ToIfNeeded(emb->weight, dev, dtype) +
              at::linear(ToIfNeeded(table, dev, dtype),
                         ToIfNeeded(proj->weight, dev, dtype)));
  };
  copy_entity(cached_card_repr_, card_emb, card_content_table,
              card_content_proj);
  copy_entity(cached_intr_repr_, intrigue_emb, intrigue_content_table,
              intrigue_content_proj);
  copy_entity(cached_tech_repr_, tech_emb, tech_content_table,
              tech_content_proj);
  copy_entity(cached_space_repr_, space_emb, space_content_table,
              space_content_proj);
  copy_entity(cached_conflict_repr_, conflict_emb, conflict_content_table,
              conflict_content_proj);
  cached_field_pos_emb_.copy_(
      ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0));
  return true;
}

void DuneFttFieldEncoderImpl::InvalidateInferenceCache() {
  cached_card_repr_ = torch::Tensor();
  cached_card_repr_126_ = torch::Tensor();
  cached_intr_repr_ = torch::Tensor();
  cached_intr_repr_62_ = torch::Tensor();
  cached_tech_repr_ = torch::Tensor();
  cached_tech_repr_18_ = torch::Tensor();
  cached_space_repr_ = torch::Tensor();
  cached_conflict_repr_ = torch::Tensor();
  cached_field_pos_emb_ = torch::Tensor();
  infer_cache_valid_ = false;
}

torch::Tensor DuneFttFieldEncoderImpl::forward(
    const FttStepBatch& batch, const FttPrivilegedBatch* priv_opt) {
  const int64_t N = batch.player_scalars.size(0);
  const auto dev = field_pos_emb.device();
  const auto dtype =
      (field_pos_emb.is_cuda() && at::autocast::is_autocast_enabled(at::kCUDA))
          ? at::autocast::get_autocast_dtype(at::kCUDA)
          : field_pos_emb.scalar_type();
  const int64_t d_e = cfg_.entity_embed_dim;

  if (N == 0) {
    return torch::empty({0, cfg_.num_fields, cfg_.d_model},
                        field_pos_emb.options().dtype(dtype));
  }

  const bool use_infer_cache =
      !is_training() && infer_cache_valid_ && cached_field_pos_emb_.defined() &&
      cached_field_pos_emb_.device() == dev &&
      cached_field_pos_emb_.scalar_type() == dtype;

  // Combined entity tables [vocab, d_e]
  torch::Tensor card_repr;
  torch::Tensor card_repr_126;
  torch::Tensor intr_repr;
  torch::Tensor intr_repr_62;
  torch::Tensor tech_repr;
  torch::Tensor tech_repr_18;
  torch::Tensor space_repr;
  torch::Tensor conflict_repr;

  if (use_infer_cache) {
    card_repr = cached_card_repr_;
    card_repr_126 = cached_card_repr_126_;
    intr_repr = cached_intr_repr_;
    intr_repr_62 = cached_intr_repr_62_;
    tech_repr = cached_tech_repr_;
    tech_repr_18 = cached_tech_repr_18_;
    space_repr = cached_space_repr_;
    conflict_repr = cached_conflict_repr_;
  } else {
    card_repr =
        ToDtypeIfNeeded(card_emb->weight, dtype) +
        card_content_proj->forward(ToDtypeIfNeeded(card_content_table, dtype));
    card_repr_126 = card_repr.narrow(0, 0, kFttNumCardIds);

    intr_repr =
        ToDtypeIfNeeded(intrigue_emb->weight, dtype) +
        intrigue_content_proj->forward(
            ToDtypeIfNeeded(intrigue_content_table, dtype));
    intr_repr_62 = intr_repr.narrow(0, 0, kFttNumIntrigueIds);

    tech_repr =
        ToDtypeIfNeeded(tech_emb->weight, dtype) +
        tech_content_proj->forward(ToDtypeIfNeeded(tech_content_table, dtype));
    tech_repr_18 = tech_repr.narrow(0, 0, kFttNumTechIds);

    space_repr =
        ToDtypeIfNeeded(space_emb->weight, dtype) +
        space_content_proj->forward(ToDtypeIfNeeded(space_content_table, dtype));

    conflict_repr =
        ToDtypeIfNeeded(conflict_emb->weight, dtype) +
        conflict_content_proj->forward(
            ToDtypeIfNeeded(conflict_content_table, dtype));
  }

  // 1. Players (0..3)
  torch::Tensor p_leader = ToDtypeIfNeeded(
      leader_emb->forward(ToIfNeeded(batch.player_leader_ids, dev, torch::kInt64)
                              .clamp(0, kFttNumLeaderIds)),
      dtype);  // [N, 4, d_e]
  torch::Tensor p_helena = torch::embedding(
      card_repr,
      ToIfNeeded(batch.player_helena_reserve_ids, dev, torch::kInt64)
          .clamp(0, kFttNumCardIds));  // [N, 4, d_e]
  torch::Tensor p_topdeck =
      torch::embedding(
          card_repr,
          ToIfNeeded(batch.player_known_topdeck_ids, dev, torch::kInt64)
              .clamp(0, kFttNumCardIds))
          .reshape({N, 4, 4 * d_e});
  torch::Tensor p_tech_owned = torch::matmul(
      ToIfNeeded(batch.player_tech_owned, dev, dtype), tech_repr_18);
  torch::Tensor p_tech_flipped = torch::matmul(
      ToIfNeeded(batch.player_tech_flipped, dev, dtype), tech_repr_18);
  torch::Tensor p_scalars =
      ToIfNeeded(batch.player_scalars, dev, dtype);  // [N, 4, 36]

  torch::Tensor p_common = torch::cat(
      {p_leader, p_helena, p_topdeck, p_tech_owned, p_tech_flipped, p_scalars},
      /*dim=*/-1);  // [N, 4, 8*d_e + 36]

  torch::Tensor self_bags =
      torch::matmul(ToIfNeeded(batch.player_self_card_bags, dev, dtype),
                    card_repr_126)
          .reshape({N, 1, 5 * d_e});
  torch::Tensor self_intr =
      torch::matmul(ToIfNeeded(batch.self_intrigue_bag, dev, dtype),
                    intr_repr_62)
          .unsqueeze(1);  // [N, 1, d_e]
  torch::Tensor self_in =
      torch::cat({p_common.narrow(1, 0, 1), self_bags, self_intr}, /*dim=*/-1);
  torch::Tensor self_f = self_player_proj->forward(self_in);  // [N, 1, d_m]

  torch::Tensor opp_bags =
      torch::matmul(ToIfNeeded(batch.player_opp_card_bags, dev, dtype),
                    card_repr_126)
          .reshape({N, 3, 4 * d_e});
  torch::Tensor opp_known_hand = torch::matmul(
      ToIfNeeded(batch.opp_known_hand_bags, dev, dtype), card_repr_126);
  torch::Tensor opp_ilesa = torch::matmul(
      ToIfNeeded(batch.opp_ilesa_candidates, dev, dtype), card_repr_126);
  torch::Tensor opp_in =
      torch::cat({p_common.narrow(1, 1, 3), opp_bags, opp_known_hand, opp_ilesa},
                 /*dim=*/-1);
  torch::Tensor opp_f = opp_player_proj->forward(opp_in);  // [N, 3, d_m]

  if (is_critic_ && priv_opt != nullptr) {
    torch::Tensor priv_bags =
        torch::matmul(ToIfNeeded(priv_opt->opp_private_card_bags, dev, dtype),
                      card_repr_126)
            .reshape({N, 3, 2 * d_e});
    torch::Tensor priv_intr = torch::matmul(
        ToIfNeeded(priv_opt->opp_intrigue_bags, dev, dtype), intr_repr_62);
    torch::Tensor priv_ilesa = torch::embedding(
        card_repr,
        ToIfNeeded(priv_opt->opp_ilesa_set_aside_ids, dev, torch::kInt64)
            .clamp(0, kFttNumCardIds));
    torch::Tensor priv_vlad =
        ToIfNeeded(priv_opt->opp_vladimir_secrets, dev, dtype);
    torch::Tensor priv_in =
        torch::cat({priv_bags, priv_intr, priv_ilesa, priv_vlad}, /*dim=*/-1);
    opp_f = opp_f + priv_player_proj->forward(priv_in);
  }
  torch::Tensor player_f = torch::cat({self_f, opp_f}, /*dim=*/1);  // [N, 4, d_m]

  // 2. Spaces (4..25)
  torch::Tensor space_in = torch::cat(
      {space_repr.unsqueeze(0).expand({N, kFttNumSpaceIds, d_e}),
       ToIfNeeded(batch.space_scalars, dev, dtype)},
      /*dim=*/-1);
  torch::Tensor space_f = space_proj->forward(space_in);  // [N, 22, d_m]

  // 3. Market (26..30)
  torch::Tensor market_card = torch::embedding(
      card_repr, ToIfNeeded(batch.market_card_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor market_f = market_proj->forward(torch::cat(
      {market_card, ToIfNeeded(batch.market_scalars, dev, dtype)}, /*dim=*/-1));

  // 4. Reserve (31..32)
  torch::Tensor reserve_f =
      reserve_proj->forward(ToIfNeeded(batch.reserve_scalars, dev, dtype));

  // 5. Tleilaxu (33..35)
  torch::Tensor tlx_card = torch::embedding(
      card_repr, ToIfNeeded(batch.tleilaxu_imp_card_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor tleilaxu_f = tleilaxu_proj->forward(torch::cat(
      {tlx_card, ToIfNeeded(batch.tleilaxu_scalars, dev, dtype)}, /*dim=*/-1));

  // 6. Tech market (36..38)
  torch::Tensor tech_card = torch::embedding(
      tech_repr,
      ToIfNeeded(batch.tech_ids, dev, torch::kInt64).clamp(0, kFttNumTechIds));
  torch::Tensor tech_f = tech_proj->forward(torch::cat(
      {tech_card, ToIfNeeded(batch.tech_scalars, dev, dtype)}, /*dim=*/-1));

  // 7. Factions (39..42)
  torch::Tensor faction_f =
      faction_proj->forward(ToIfNeeded(batch.faction_scalars, dev, dtype));
  if (is_critic_ && priv_opt != nullptr) {
    faction_f =
        faction_f +
        priv_faction_proj->forward(
            ToIfNeeded(priv_opt->opp_vladimir_secrets, dev, dtype)
                .transpose(1, 2));
  }

  // 8. Conflict (43)
  torch::Tensor conf_emb = torch::embedding(
      conflict_repr, ToIfNeeded(batch.active_conflict_id, dev, torch::kInt64)
                         .clamp(0, kFttNumConflictIds));
  torch::Tensor conflict_f =
      conflict_proj
          ->forward(torch::cat(
              {conf_emb, ToIfNeeded(batch.conflict_scalars, dev, dtype)},
              /*dim=*/-1))
          .unsqueeze(1);

  // 9. Hand slots (44..51)
  torch::Tensor hand_card = torch::embedding(
      card_repr, ToIfNeeded(batch.hand_slot_card_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor hand_f = hand_proj->forward(torch::cat(
      {hand_card, ToIfNeeded(batch.hand_slot_scalars, dev, dtype)},
      /*dim=*/-1));

  // 10. Intrigue slots (52..55)
  torch::Tensor intr_slot = torch::embedding(
      intr_repr, ToIfNeeded(batch.intrigue_slot_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumIntrigueIds));
  torch::Tensor intrigue_f = intrigue_proj->forward(torch::cat(
      {intr_slot, ToIfNeeded(batch.intrigue_slot_scalars, dev, dtype)},
      /*dim=*/-1));

  // 11. Global (56)
  torch::Tensor pend_card = torch::embedding(
      card_repr, ToIfNeeded(batch.global_pending_card_id, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor pend_intr =
      torch::embedding(
          intr_repr,
          ToIfNeeded(batch.global_pending_intrigue_ids, dev, torch::kInt64)
              .clamp(0, kFttNumIntrigueIds))
          .reshape({N, 4 * d_e});
  torch::Tensor global_f =
      global_proj
          ->forward(torch::cat(
              {pend_card, pend_intr,
               ToIfNeeded(batch.global_scalars, dev, dtype)},
              /*dim=*/-1))
          .unsqueeze(1);

  torch::Tensor fields = torch::cat(
      {player_f, space_f, market_f, reserve_f, tleilaxu_f, tech_f, faction_f,
       conflict_f, hand_f, intrigue_f, global_f},
      /*dim=*/1);
  TORCH_CHECK(fields.size(1) == cfg_.num_fields,
              "DuneFttFieldEncoder produced ", fields.size(1),
              " fields, expected ", cfg_.num_fields);
  return fields + (use_infer_cache
                       ? cached_field_pos_emb_
                       : ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0));
}

// ---------------------------------------------------------------------------
// DuneFttActionHeadImpl
// ---------------------------------------------------------------------------
DuneFttActionHeadImpl::DuneFttActionHeadImpl(const FttConfig& cfg)
    : d_model_(cfg.d_model),
      num_fields_(cfg.num_fields),
      action_space_(cfg.action_space) {
  action_emb = register_module(
      "action_emb", torch::nn::Embedding(action_space_, d_model_));
  card_emb_cand = register_module(
      "card_emb_cand",
      torch::nn::Embedding(dune_semantic::kCardVocabSize, d_model_));
  space_emb_cand = register_module(
      "space_emb_cand",
      torch::nn::Embedding(dune_semantic::kSpaceVocabSize, d_model_));
  sem_proj = register_module(
      "sem_proj",
      torch::nn::Linear(
          dune_semantic::kSemanticFeatDim + dune_semantic::kV5CtxDim,
          d_model_));

  norm = register_module("norm", RmsNorm(3 * d_model_));
  fc1 = register_module("fc1", torch::nn::Linear(3 * d_model_, d_model_));
  out_proj = register_module("out_proj", torch::nn::Linear(d_model_, 1));
  InitHeadOutLinear(out_proj);
}

torch::Tensor DuneFttActionHeadImpl::forward(const torch::Tensor& h,
                                             const FttPackedCandidates& cands) {
  TORCH_CHECK(h.dim() == 3 && h.size(1) == num_fields_ && h.size(2) == d_model_,
              "DuneFttActionHead expects h [N, F, D]");
  const int64_t N = h.size(0);
  const int64_t M =
      cands.action_id.defined() ? cands.action_id.size(0) : int64_t{0};
  if (M == 0) {
    return torch::empty({0}, h.options());
  }

  const auto dev = h.device();
  const auto dtype = h.scalar_type();
  torch::Tensor row_idx =
      ToIfNeeded(cands.row_idx, dev, torch::kInt64)
          .clamp(0, std::max<int64_t>(0, N - 1));
  torch::Tensor field_idx =
      ToIfNeeded(cands.field_idx, dev, torch::kInt64)
          .clamp(0, num_fields_ - 1);

  torch::Tensor h_field =
      h.reshape({N * num_fields_, d_model_})
          .index_select(0, row_idx * num_fields_ + field_idx);
  torch::Tensor h_global =
      h.select(1, num_fields_ - 1).index_select(0, row_idx);

  torch::Tensor act_ids =
      ToIfNeeded(cands.action_id, dev, torch::kInt64)
          .clamp(0, action_space_ - 1);
  torch::Tensor crd_ids =
      ToIfNeeded(cands.card_id, dev, torch::kInt64)
          .clamp(0, dune_semantic::kCardVocabSize - 1);
  torch::Tensor spc_ids =
      ToIfNeeded(cands.space_id, dev, torch::kInt64)
          .clamp(0, dune_semantic::kSpaceVocabSize - 1);
  torch::Tensor sem_in = torch::cat(
      {ToIfNeeded(cands.sem_feats, dev, dtype),
       ToIfNeeded(cands.v5_ctx, dev, dtype)},
      /*dim=*/-1);

  torch::Tensor cand_repr = ToDtypeIfNeeded(action_emb->forward(act_ids), dtype) +
                            ToDtypeIfNeeded(card_emb_cand->forward(crd_ids), dtype) +
                            ToDtypeIfNeeded(space_emb_cand->forward(spc_ids), dtype) +
                            sem_proj->forward(sem_in);

  torch::Tensor combined =
      torch::cat({h_field, h_global, cand_repr}, /*dim=*/-1);
  torch::Tensor x = norm->forward(combined);
  x = torch::silu(fc1->forward(x));
  return out_proj->forward(x).squeeze(-1);
}

// ---------------------------------------------------------------------------
// CenterAndCapPackedLogits
// ---------------------------------------------------------------------------
torch::Tensor CenterAndCapPackedLogits(const torch::Tensor& raw_logits,
                                       const torch::Tensor& row_idx,
                                       int64_t num_rows,
                                       float logit_cap) {
  if (raw_logits.numel() == 0 || num_rows <= 0) {
    return ToDtypeIfNeeded(raw_logits, torch::kFloat32);
  }
  torch::Tensor row_idx_i64 =
      ToIfNeeded(row_idx, raw_logits.device(), torch::kInt64);
  torch::Tensor logits_f32 = ToDtypeIfNeeded(raw_logits, torch::kFloat32);
  torch::Tensor sums =
      torch::zeros({num_rows}, logits_f32.options())
          .index_add_(0, row_idx_i64, logits_f32);
  torch::Tensor counts =
      torch::zeros({num_rows}, logits_f32.options())
          .index_add_(0, row_idx_i64, torch::ones_like(logits_f32))
          .clamp_min(1.0f);
  torch::Tensor row_means = sums / counts;
  torch::Tensor centered =
      logits_f32 - row_means.index_select(0, row_idx_i64);
  if (logit_cap > 0.0f) {
    centered = logit_cap * torch::tanh(centered / logit_cap);
  }
  return centered;
}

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
}

void DuneFttActorImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  if (encoder) {
    encoder->PrepareInferenceCache(dtype);
  }
  if (blocks) {
    for (size_t l = 0; l < blocks->size(); ++l) {
      blocks->ptr<FttBlockImpl>(l)->PrepareInferenceCache(dtype);
    }
  }
}

bool DuneFttActorImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype) {
  bool all_in_place = true;
  if (encoder) {
    if (!encoder->RefreshInferenceCacheInPlace(dtype)) {
      all_in_place = false;
    }
  }
  if (blocks) {
    for (size_t l = 0; l < blocks->size(); ++l) {
      if (!blocks->ptr<FttBlockImpl>(l)->RefreshInferenceCacheInPlace(dtype)) {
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

void DuneFttActorImpl::ConvertWeightsForInference(torch::ScalarType dtype) {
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
  PrepareInferenceCache(dtype);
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
  return {cand_logits, v_pub, hidden_h, v_pub_cat_logits};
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
  for (int64_t l = 0; l < n_layers; ++l) {
    const bool layer_advance = advance_pos && (l == n_layers - 1);
    h = blocks->ptr<FttBlockImpl>(l)->ForwardStep(
        h, l, cache, slot_indices, layer_advance, meta_ptr);
  }
  h = final_norm->forward(h);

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
  return CenterAndCapPackedLogits(action_head->forward(hidden_h, cands),
                                  cands.row_idx, hidden_h.size(0),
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

// ---------------------------------------------------------------------------
// Checkpoint IO
// ---------------------------------------------------------------------------
std::pair<std::string, std::string> ResolveFttCheckpointPaths(
    const std::string& path) {
  std::filesystem::path p(path);
  std::string ext = p.filename().extension().string();
  std::string base;
  if (ext == ".pt" || ext == ".json") {
    base = (p.parent_path() / p.stem()).string();
  } else {
    base = p.string();
  }
  return {base + ".pt", base + ".json"};
}

void SaveFttCheckpoint(
    const std::string& path,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    const FttConfig& cfg,
    const json::Object& extra_metadata) {
  TORCH_CHECK(actor != nullptr, "SaveFttCheckpoint requires non-null actor");
  const auto [pt_path, json_path] = ResolveFttCheckpointPaths(path);
  std::filesystem::path parent = std::filesystem::path(pt_path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  const std::string pt_tmp = pt_path + ".tmp";
  {
    torch::serialize::OutputArchive archive;
    {
      torch::serialize::OutputArchive actor_arch;
      actor->save(actor_arch);
      archive.write("actor", actor_arch);
    }
    if (ema_actor) {
      torch::serialize::OutputArchive ema_arch;
      ema_actor->save(ema_arch);
      archive.write("ema_actor", ema_arch);
    }
    if (critic) {
      torch::serialize::OutputArchive critic_arch;
      critic->save(critic_arch);
      archive.write("critic", critic_arch);
    }
    archive.save_to(pt_tmp);
  }
  std::filesystem::rename(pt_tmp, pt_path);

  size_t pt_size = 0;
  const std::string sha256 = ComputeFileSHA256(pt_path, &pt_size);

  json::Object meta;
  meta["schema_version"] = cfg.schema_version;
  meta["d_model"] = cfg.d_model;
  meta["num_layers"] = cfg.num_layers;
  meta["num_heads"] = cfg.num_heads;
  meta["ffn_mult"] = cfg.ffn_mult;
  meta["entity_embed_dim"] = cfg.entity_embed_dim;
  meta["temporal_window"] = cfg.temporal_window;
  meta["num_fields"] = cfg.num_fields;
  meta["action_space"] = cfg.action_space;
  meta["logit_cap"] = static_cast<double>(cfg.logit_cap);
  meta["use_privileged_critic"] = cfg.use_privileged_critic;
  meta["enable_q_head"] = cfg.enable_q_head;
  meta["max_rope_len"] = cfg.max_rope_len;
  meta["categorical_value_bins"] = cfg.categorical_value_bins;
  if (cfg.categorical_value_bins >= 2) {
    meta["categorical_value_min"] =
        static_cast<double>(cfg.categorical_value_min);
    meta["categorical_value_max"] =
        static_cast<double>(cfg.categorical_value_max);
  }
  meta["has_ema_actor"] = static_cast<bool>(ema_actor != nullptr);
  meta["has_critic"] = static_cast<bool>(critic != nullptr);
  meta["model_sha256"] = sha256;
  meta["model_file_size"] = static_cast<int64_t>(pt_size);
  meta["pt_sha256"] = sha256;
  meta["pt_size_bytes"] = static_cast<int64_t>(pt_size);
  for (const auto& kv : extra_metadata) {
    meta[kv.first] = kv.second;
  }

  const std::string json_tmp = json_path + ".tmp";
  {
    std::ofstream ofs(json_tmp, std::ios::out | std::ios::trunc);
    if (!ofs) {
      SpielFatalError("SaveFttCheckpoint: failed to open " + json_tmp);
    }
    ofs << json::ToString(meta, /*wrap=*/true) << "\n";
    ofs.flush();
    if (!ofs) {
      SpielFatalError("SaveFttCheckpoint: failed to write " + json_tmp);
    }
  }
  std::filesystem::rename(json_tmp, json_path);
}

void LoadFttCheckpoint(
    const std::string& path,
    std::shared_ptr<DuneFttActorImpl>* actor,
    std::shared_ptr<DuneFttActorImpl>* ema_actor,
    std::shared_ptr<DuneFttPrivilegedCriticImpl>* critic,
    FttConfig* cfg,
    torch::Device device) {
  const auto [pt_path, json_path] = ResolveFttCheckpointPaths(path);
  if (!std::filesystem::exists(pt_path)) {
    SpielFatalError("LoadFttCheckpoint: missing weight archive " + pt_path);
  }
  if (!std::filesystem::exists(json_path)) {
    SpielFatalError("LoadFttCheckpoint: missing sidecar JSON " + json_path);
  }

  std::ifstream ifs(json_path);
  if (!ifs) {
    SpielFatalError("LoadFttCheckpoint: cannot open sidecar JSON " + json_path);
  }
  const std::string jstr((std::istreambuf_iterator<char>(ifs)),
                           std::istreambuf_iterator<char>());
  auto jval = json::FromString(jstr);
  if (!jval.has_value() || !jval->IsObject()) {
    SpielFatalError("LoadFttCheckpoint: malformed sidecar JSON " + json_path);
  }
  const auto& obj = jval->GetObject();

  std::string expected_sha = ReadJsonString(obj, "model_sha256", "");
  if (expected_sha.empty()) {
    expected_sha = ReadJsonString(obj, "pt_sha256", "");
  }
  if (!expected_sha.empty()) {
    const std::string actual_sha = ComputeFileSHA256(pt_path);
    if (actual_sha != expected_sha) {
      SpielFatalError("LoadFttCheckpoint: SHA-256 mismatch for " + pt_path +
                      " (expected " + expected_sha + ", got " + actual_sha +
                      ")");
    }
  }

  FttConfig loaded_cfg;
  loaded_cfg.schema_version =
      ReadJsonString(obj, "schema_version", loaded_cfg.schema_version);
  loaded_cfg.d_model = ReadJsonInt(obj, "d_model", loaded_cfg.d_model);
  loaded_cfg.num_layers = ReadJsonInt(obj, "num_layers", loaded_cfg.num_layers);
  loaded_cfg.num_heads = ReadJsonInt(obj, "num_heads", loaded_cfg.num_heads);
  loaded_cfg.ffn_mult = ReadJsonInt(obj, "ffn_mult", loaded_cfg.ffn_mult);
  loaded_cfg.entity_embed_dim =
      ReadJsonInt(obj, "entity_embed_dim", loaded_cfg.entity_embed_dim);
  loaded_cfg.temporal_window =
      ReadJsonInt(obj, "temporal_window", loaded_cfg.temporal_window);
  loaded_cfg.num_fields = ReadJsonInt(obj, "num_fields", loaded_cfg.num_fields);
  loaded_cfg.action_space =
      ReadJsonInt(obj, "action_space", loaded_cfg.action_space);
  loaded_cfg.logit_cap = static_cast<float>(
      ReadJsonDouble(obj, "logit_cap", loaded_cfg.logit_cap));
  loaded_cfg.use_privileged_critic = ReadJsonBool(
      obj, "use_privileged_critic", loaded_cfg.use_privileged_critic);
  loaded_cfg.enable_q_head =
      ReadJsonBool(obj, "enable_q_head", loaded_cfg.enable_q_head);
  loaded_cfg.max_rope_len =
      ReadJsonInt(obj, "max_rope_len", loaded_cfg.max_rope_len);
  loaded_cfg.categorical_value_bins = ReadJsonInt(
      obj, "categorical_value_bins", loaded_cfg.categorical_value_bins);
  loaded_cfg.categorical_value_min = static_cast<float>(ReadJsonDouble(
      obj, "categorical_value_min", loaded_cfg.categorical_value_min));
  loaded_cfg.categorical_value_max = static_cast<float>(ReadJsonDouble(
      obj, "categorical_value_max", loaded_cfg.categorical_value_max));
  if (cfg != nullptr) {
    *cfg = loaded_cfg;
  }

  torch::serialize::InputArchive archive;
  archive.load_from(pt_path, device);

  torch::NoGradGuard no_grad;
  if (actor != nullptr) {
    if (!*actor) {
      *actor = std::make_shared<DuneFttActorImpl>(loaded_cfg);
    }
    torch::serialize::InputArchive actor_arch;
    if (!archive.try_read("actor", actor_arch)) {
      SpielFatalError("LoadFttCheckpoint: missing 'actor' in " + pt_path);
    }
    (*actor)->load(actor_arch);
    (*actor)->to(device);
  }
  if (ema_actor != nullptr) {
    torch::serialize::InputArchive ema_arch;
    if (archive.try_read("ema_actor", ema_arch)) {
      if (!*ema_actor) {
        *ema_actor = std::make_shared<DuneFttActorImpl>(loaded_cfg);
      }
      (*ema_actor)->load(ema_arch);
      (*ema_actor)->to(device);
    }
  }
  if (critic != nullptr) {
    torch::serialize::InputArchive critic_arch;
    if (archive.try_read("critic", critic_arch)) {
      if (!*critic) {
        *critic = std::make_shared<DuneFttPrivilegedCriticImpl>(loaded_cfg);
      }
      (*critic)->load(critic_arch);
      (*critic)->to(device);
    }
  }
}

}  // namespace dune_ftt
}  // namespace open_spiel
