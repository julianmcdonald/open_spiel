#ifndef OPEN_SPIEL_EXAMPLES_DUNE_HL_GAUSS_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_HL_GAUSS_H_

#include <torch/torch.h>

#include <cmath>

namespace open_spiel::hl_gauss {

inline torch::Tensor MakeBinEdges(int num_bins, double vmin, double vmax,
                                  torch::Device device) {
  TORCH_CHECK(num_bins >= 2, "HL-Gauss num_bins must be >= 2");
  TORCH_CHECK(vmax > vmin, "HL-Gauss vmax must be > vmin");
  return torch::linspace(
      vmin, vmax, num_bins + 1,
      torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

inline torch::Tensor MakeBinCenters(int num_bins, double vmin, double vmax,
                                    torch::Device device) {
  torch::Tensor edges = MakeBinEdges(num_bins, vmin, vmax, device);
  return 0.5f * (edges.narrow(0, 0, num_bins) + edges.narrow(0, 1, num_bins));
}

inline torch::Tensor ComputeHlGaussTargets(const torch::Tensor& targets,
                                           int num_bins, double vmin,
                                           double vmax, double sigma_ratio) {
  TORCH_CHECK(num_bins >= 2, "HL-Gauss num_bins must be >= 2");
  TORCH_CHECK(vmax > vmin, "HL-Gauss vmax must be > vmin");
  TORCH_CHECK(sigma_ratio > 0.0, "HL-Gauss sigma_ratio must be > 0");
  torch::Tensor y =
      targets.to(torch::kFloat32)
          .reshape({-1, 1})
          .clamp(static_cast<float>(vmin), static_cast<float>(vmax));
  const double bin_width = (vmax - vmin) / static_cast<double>(num_bins);
  const double sigma = sigma_ratio * bin_width;
  const float inv_sqrt2_sigma =
      static_cast<float>(1.0 / (std::sqrt(2.0) * sigma));
  torch::Tensor edges =
      MakeBinEdges(num_bins, vmin, vmax, y.device()).unsqueeze(0);
  torch::Tensor erf_vals = torch::erf((edges - y) * inv_sqrt2_sigma);
  torch::Tensor probs =
      0.5f * (erf_vals.narrow(1, 1, num_bins) - erf_vals.narrow(1, 0, num_bins));
  probs = probs.clamp_min(0.0f);
  torch::Tensor row_sum = probs.sum(-1, /*keepdim=*/true).clamp_min(1e-12f);
  return probs / row_sum;
}

inline torch::Tensor CategoricalLogitsToExpectedValue(
    const torch::Tensor& logits, const torch::Tensor& bin_centers) {
  torch::Tensor logits_f32 = logits.to(torch::kFloat32);
  torch::Tensor probs = torch::softmax(logits_f32, -1);
  torch::Tensor centers =
      (bin_centers.device() == logits.device() &&
       bin_centers.scalar_type() == torch::kFloat32)
          ? bin_centers
          : bin_centers.to(logits.device(), torch::kFloat32);
  return (probs * centers).sum(-1, /*keepdim=*/true);
}

inline torch::Tensor ComputeHlGaussCrossEntropyLoss(
    const torch::Tensor& logits, const torch::Tensor& targets, int num_bins,
    double vmin, double vmax, double sigma_ratio) {
  torch::Tensor logits_f32 = logits.to(torch::kFloat32);
  torch::Tensor log_probs = torch::log_softmax(logits_f32, -1);
  torch::Tensor p_target = ComputeHlGaussTargets(targets, num_bins, vmin, vmax,
                                                 sigma_ratio)
                               .to(logits.device());
  return -(p_target * log_probs).sum(-1);
}

inline void InitCategoricalValueHeadFromScalar(
    torch::nn::Linear& cat_head, const torch::nn::Linear& scalar_head,
    const torch::Tensor& bin_centers, double init_sigma = 0.25) {
  TORCH_CHECK(scalar_head && scalar_head->weight.defined() &&
                  scalar_head->weight.size(0) == 1,
              "InitCategoricalValueHeadFromScalar requires a 1-output scalar value_head");
  TORCH_CHECK(cat_head && cat_head->weight.defined(),
              "InitCategoricalValueHeadFromScalar requires defined cat_head");
  TORCH_CHECK(init_sigma > 0.0, "init_sigma must be > 0");
  TORCH_CHECK(bin_centers.numel() == cat_head->weight.size(0),
              "bin_centers size must match cat_head output dim");

  // 0.92*z matches tanh(z) within 0.016 across the game value range [-0.55, +0.55].
  constexpr double kLinearTanhMatchScale = 0.92;

  torch::NoGradGuard no_grad;
  const torch::Device dev = cat_head->weight.device();
  torch::Tensor centers = bin_centers.to(dev, torch::kFloat32).reshape({-1, 1});
  torch::Tensor w_v = scalar_head->weight.to(dev, torch::kFloat32) *
                      static_cast<float>(kLinearTanhMatchScale);
  const float alpha = static_cast<float>(1.0 / (init_sigma * init_sigma));
  torch::Tensor new_w = alpha * centers * w_v;
  cat_head->weight.copy_(new_w.to(cat_head->weight.dtype()));

  if (cat_head->bias.defined()) {
    torch::Tensor b_v =
        (scalar_head->bias.defined()
             ? scalar_head->bias.to(dev, torch::kFloat32).reshape({1})
             : torch::zeros({1}, torch::TensorOptions()
                                     .dtype(torch::kFloat32)
                                     .device(dev))) *
        static_cast<float>(kLinearTanhMatchScale);
    torch::Tensor c_flat = centers.squeeze(1);
    torch::Tensor new_b =
        alpha * c_flat * b_v - 0.5f * alpha * c_flat * c_flat;
    cat_head->bias.copy_(new_b.to(cat_head->bias.dtype()));
  }
}

}  // namespace open_spiel::hl_gauss

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_HL_GAUSS_H_
