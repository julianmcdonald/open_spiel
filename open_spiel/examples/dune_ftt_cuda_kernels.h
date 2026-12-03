#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_CUDA_KERNELS_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_CUDA_KERNELS_H_

#include <torch/torch.h>

#include <cstdint>

namespace open_spiel {
namespace dune_ftt {

bool FttCudaKernelsAvailable();

void LaunchFttKvRopeAttnKernel(
    const torch::Tensor& qkv, torch::Tensor& k_cache, torch::Tensor& v_cache,
    const torch::Tensor& slots, const torch::Tensor& step_pos,
    const torch::Tensor& valid_len, const torch::Tensor& cos_cached,
    const torch::Tensor& sin_cached, torch::Tensor& out);

void LaunchFttKvRopeAttnInt8KvKernel(
    const torch::Tensor& qkv,
    torch::Tensor& k_cache_i8, torch::Tensor& v_cache_i8,
    torch::Tensor& k_scale_bf16, torch::Tensor& v_scale_bf16,
    const torch::Tensor& slots, const torch::Tensor& step_pos,
    const torch::Tensor& valid_len, const torch::Tensor& cos_cached,
    const torch::Tensor& sin_cached, torch::Tensor& out);

void LaunchFttCopySlotsBytesKernel(
    torch::Tensor& buf,
    const torch::Tensor& src_slots,
    const torch::Tensor& dst_slots);

void LaunchFttAdvanceKvPosKernel(const torch::Tensor& slots,
                                 torch::Tensor& step_pos,
                                 torch::Tensor& valid_len,
                                 int64_t temporal_window);

void LaunchFttSwiGluFwdKernel(const torch::Tensor& gu, torch::Tensor& out);

void LaunchFttSwiGluBwdKernel(const torch::Tensor& grad_out,
                              const torch::Tensor& gu,
                              torch::Tensor& grad_gu);

void LaunchFttTempQkvPermuteRopeFwdKernel(
    const torch::Tensor& qkv, const torch::Tensor& cos_bf,
    const torch::Tensor& sin_bf, int64_t B, int64_t T, int64_t F, int64_t H,
    int64_t head_dim, torch::Tensor& q_out, torch::Tensor& k_out,
    torch::Tensor& v_out);

void LaunchFttTempQkvPermuteRopeBwdKernel(
    const torch::Tensor& dq_rot, const torch::Tensor& dk_rot,
    const torch::Tensor& dv, const torch::Tensor& cos_bf,
    const torch::Tensor& sin_bf, int64_t B, int64_t T, int64_t F, int64_t H,
    int64_t head_dim, torch::Tensor& dqkv_out);

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_CUDA_KERNELS_H_
