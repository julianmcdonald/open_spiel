#include "open_spiel/examples/dune_ftt_network_internal.h"

#include <ATen/ops/_scaled_mm.h>
#include <ATen/ops/rms_norm.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"

namespace open_spiel {
namespace dune_ftt {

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
// FttFp8WeightCache
// ---------------------------------------------------------------------------
void FttFp8WeightCache::Prepare(const torch::Tensor& w_2d) {
  torch::NoGradGuard no_grad;
  if (!w_2d.defined() || !w_2d.is_cuda() || w_2d.dim() != 2) {
    Invalidate();
    return;
  }
  torch::Tensor w_f32 = w_2d.to(torch::kFloat32);
  torch::Tensor w_amax = w_f32.abs().amax();
  w_scale_ = (w_amax / 448.0f).clamp_min(1e-12f).reshape({});
  torch::Tensor w_quant =
      (w_f32 / w_scale_).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn);
  w_fp8_nk_ = w_quant.contiguous();
  w_fp8_t_ = w_fp8_nk_.t();
  ready_ = true;
}

bool FttFp8WeightCache::RefreshInPlace(const torch::Tensor& w_2d) {
  torch::NoGradGuard no_grad;
  if (!w_2d.defined() || !w_2d.is_cuda() || w_2d.dim() != 2) {
    Invalidate();
    return false;
  }
  const auto dev = w_2d.device();
  const int64_t N = w_2d.size(0);
  const int64_t K = w_2d.size(1);
  const bool valid =
      ready_ &&
      HasExactCacheTensor(w_fp8_nk_, dev, torch::kFloat8_e4m3fn, {N, K}) &&
      w_fp8_t_.defined() && w_fp8_t_.device() == dev &&
      w_fp8_t_.scalar_type() == torch::kFloat8_e4m3fn &&
      w_fp8_t_.sizes() == (torch::IntArrayRef{K, N}) &&
      w_fp8_t_.stride(0) == 1 && w_fp8_t_.is_alias_of(w_fp8_nk_) &&
      w_fp8_t_.data_ptr() == w_fp8_nk_.data_ptr() &&
      w_scale_.defined() && w_scale_.device() == dev &&
      w_scale_.scalar_type() == torch::kFloat32 && w_scale_.numel() == 1;
  if (!valid) {
    Prepare(w_2d);
    return false;
  }
  torch::Tensor w_f32 = w_2d.to(torch::kFloat32);
  torch::Tensor w_amax = w_f32.abs().amax();
  w_scale_.copy_((w_amax / 448.0f).clamp_min(1e-12f));
  w_fp8_nk_.copy_(
      (w_f32 / w_scale_).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn));
  return true;
}

void FttFp8WeightCache::Invalidate() {
  w_fp8_nk_ = torch::Tensor();
  w_fp8_t_ = torch::Tensor();
  w_scale_ = torch::Tensor();
  ready_ = false;
}

torch::Tensor FttFp8WeightCache::Forward(const torch::Tensor& x,
                                         const torch::Tensor& bf16_w) const {
  if (!ready_ || torch::GradMode::is_enabled() || !x.is_cuda() ||
      x.scalar_type() != torch::kBFloat16 || !w_fp8_nk_.defined() ||
      !w_fp8_t_.defined() || !w_scale_.defined() ||
      w_fp8_t_.device() != x.device()) {
    return at::linear(x, bf16_w);
  }
  torch::Tensor x_2d = (x.dim() > 2) ? x.reshape({-1, x.size(-1)}) : x;
  const int64_t M = x_2d.size(0);
  const int64_t K = x_2d.size(1);
  const int64_t N = w_fp8_t_.size(1);
  if (M < 32 || K < 16 || (K % 16 != 0) || N < 16 || (N % 16 != 0) ||
      K != w_fp8_nk_.size(1)) {
    return at::linear(x, bf16_w);
  }

  const bool needs_pad = (M % 16 != 0);
  const int64_t M_pad = needs_pad ? ((M + 15) / 16) * 16 : M;
  torch::Tensor x_in;
  if (needs_pad) {
    x_in = torch::zeros({M_pad, K}, x_2d.options());
    x_in.narrow(0, 0, M).copy_(x_2d);
  } else {
    x_in = x_2d.is_contiguous() ? x_2d : x_2d.contiguous();
  }

  torch::Tensor x_fp8 = torch::empty(
      {M_pad, K}, x_in.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor x_scale =
      torch::empty({}, x_in.options().dtype(torch::kFloat32));
  if (FttCudaKernelsAvailable() && x_in.numel() % 8 == 0 &&
      reinterpret_cast<uintptr_t>(x_in.data_ptr()) % 16 == 0) {
    LaunchFttQuantizeBf16ToFp8Kernel(x_in, x_fp8, x_scale);
  } else {
    torch::Tensor x_amax =
        x_in.abs().amax().to(torch::kFloat32).clamp_min(1e-12f);
    x_scale.copy_(x_amax * (1.0f / 440.0f));
    torch::Tensor inv_scale = (440.0f / x_amax).to(x_in.scalar_type());
    x_fp8.copy_(
        (x_in * inv_scale).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn));
  }

  torch::Tensor out = at::_scaled_mm(
      x_fp8, w_fp8_t_, x_scale, w_scale_, std::nullopt, std::nullopt,
      torch::kBFloat16, true);
  if (needs_pad) {
    out = out.narrow(0, 0, M);
  }
  if (x.dim() > 2) {
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end());
    out_sizes.back() = N;
    out = out.reshape(out_sizes);
  }
  return out;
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

void SwiGluFfnImpl::PrepareInferenceCache(torch::ScalarType dtype,
                                          bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = w_gate->weight.device();
  cached_gate_up_w_ =
      torch::cat({w_gate->weight, w_up->weight}, /*dim=*/0)
          .to(dev, dtype)
          .contiguous();
  cached_down_w_ = w_down->weight.to(dev, dtype).contiguous();
  infer_cache_use_fp8_ = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  if (infer_cache_use_fp8_) {
    cached_gate_up_fp8_.Prepare(cached_gate_up_w_);
    cached_down_fp8_.Prepare(cached_down_w_);
  } else {
    cached_gate_up_fp8_.Invalidate();
    cached_down_fp8_.Invalidate();
  }
  infer_cache_valid_ = true;
}

bool SwiGluFfnImpl::RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                                 bool use_fp8) {
  torch::NoGradGuard no_grad;
  const auto dev = w_gate->weight.device();
  const int64_t ffn_dim = w_gate->weight.size(0);
  const int64_t d_model = w_gate->weight.size(1);
  const bool want_fp8 = use_fp8 && dev.is_cuda() && dtype == torch::kBFloat16;
  const bool valid =
      infer_cache_valid_ && (infer_cache_use_fp8_ == want_fp8) &&
      HasExactCacheTensor(cached_gate_up_w_, dev, dtype,
                          {2 * ffn_dim, d_model}) &&
      HasExactCacheTensor(cached_down_w_, dev, dtype, {d_model, ffn_dim});
  if (!valid) {
    PrepareInferenceCache(dtype, use_fp8);
    return false;
  }
  cached_gate_up_w_.narrow(0, 0, ffn_dim).copy_(w_gate->weight);
  cached_gate_up_w_.narrow(0, ffn_dim, ffn_dim).copy_(w_up->weight);
  cached_down_w_.copy_(w_down->weight);
  if (want_fp8) {
    bool fp8_ok = cached_gate_up_fp8_.RefreshInPlace(cached_gate_up_w_);
    fp8_ok = cached_down_fp8_.RefreshInPlace(cached_down_w_) && fp8_ok;
    return fp8_ok;
  }
  return true;
}

void SwiGluFfnImpl::InvalidateInferenceCache() {
  cached_gate_up_w_ = torch::Tensor();
  cached_down_w_ = torch::Tensor();
  cached_gate_up_fp8_.Invalidate();
  cached_down_fp8_.Invalidate();
  infer_cache_use_fp8_ = false;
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
    torch::Tensor gu = infer_cache_use_fp8_
                           ? cached_gate_up_fp8_.Forward(x, cached_gate_up_w_)
                           : at::linear(x, cached_gate_up_w_);
    torch::Tensor act = apply_swiglu(gu);
    return infer_cache_use_fp8_
               ? cached_down_fp8_.Forward(act, cached_down_w_)
               : at::linear(act, cached_down_w_);
  }
  torch::Tensor gu_w = torch::cat({w_gate->weight, w_up->weight}, /*dim=*/0);
  torch::Tensor gu = at::linear(x, gu_w);
  return w_down->forward(apply_swiglu(gu));
}

}  // namespace dune_ftt
}  // namespace open_spiel
