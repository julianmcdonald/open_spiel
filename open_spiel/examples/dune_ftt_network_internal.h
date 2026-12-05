#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_INTERNAL_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_INTERNAL_H_

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>

#include "open_spiel/examples/dune_ftt_network.h"

namespace open_spiel {
namespace dune_ftt {

inline constexpr double kHeadOutInitScale = 0.01;

inline void InitHeadOutLinear(torch::nn::Linear& lin) {
  torch::NoGradGuard no_grad;
  lin->weight.mul_(kHeadOutInitScale);
  if (lin->bias.defined()) {
    lin->bias.zero_();
  }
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

inline bool HasExactCacheTensor(const torch::Tensor& t, torch::Device dev,
                         torch::ScalarType dtype,
                         torch::IntArrayRef expected_sizes) {
  return t.defined() && t.device() == dev && t.scalar_type() == dtype &&
         t.is_contiguous() && t.sizes() == expected_sizes;
}

inline bool HasExactAliasTensor(const torch::Tensor& alias,
                         const torch::Tensor& parent, torch::Device dev,
                         torch::ScalarType dtype,
                         torch::IntArrayRef expected_sizes) {
  return HasExactCacheTensor(alias, dev, dtype, expected_sizes) &&
         alias.is_alias_of(parent) && alias.data_ptr() == parent.data_ptr();
}

inline FttStepCacheMeta BuildStepCacheMeta(const FttKvCache& cache,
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

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_INTERNAL_H_
