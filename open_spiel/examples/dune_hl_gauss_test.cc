// CPU unit tests for Farebrother et al. (2024) HL-Gauss distributional
// categorical value head (--categorical_value_bins).

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/torch.h>

#include "dune_hl_gauss.h"
#include "dune_network.h"
#include "dune_ppo_training_flags.h"
#include "dune_ppo_training_utils.h"
#include "open_spiel/abseil-cpp/absl/flags/flag.h"
#include "open_spiel/utils/json.h"

ABSL_FLAG(int, seed_scheme_version, 2, "");
ABSL_FLAG(std::string, model_checkpoint, "", "");
ABSL_FLAG(std::string, optim_checkpoint, "", "");
ABSL_DECLARE_FLAG(bool, use_legacy_unoptimized_reads);
ABSL_DECLARE_FLAG(bool, use_wave1_ppo_update);

#define HL_CHECK(cond)                                                     \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__   \
                << " - " #cond << std::endl;                               \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#define HL_CHECK_NEAR(a, b, eps)                                           \
  do {                                                                     \
    double a_val_ = static_cast<double>(a);                                \
    double b_val_ = static_cast<double>(b);                                \
    if (std::abs(a_val_ - b_val_) > (eps)) {                               \
      std::cerr << "Near check failed at " << __FILE__ << ":" << __LINE__  \
                << " - |" << a_val_ << " - " << b_val_                     \
                << "| = " << std::abs(a_val_ - b_val_) << " > " << (eps)   \
                << std::endl;                                              \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

namespace open_spiel {
namespace {

constexpr int64_t kObsDim = 64;
constexpr int64_t kHiddenDim = 32;
constexpr int64_t kActionDim = 10;

// Test 1: HL-Gauss target properties (row sum = 1, expectation accuracy, clamping).
void Test1_HlGaussTargetProperties() {
  std::cout << "[Test 1] HL-Gauss target properties... " << std::flush;
  const int bins = 51;
  const double vmin = -1.0;
  const double vmax = 1.0;
  const double sigma_ratio = 0.75;

  torch::Tensor targets = torch::tensor(
      {-2.0f, -1.0f, -0.5f, 0.0f, 0.37f, 0.5625f, 1.0f, 2.5f},
      torch::TensorOptions().dtype(torch::kFloat32));
  torch::Tensor probs =
      hl_gauss::ComputeHlGaussTargets(targets, bins, vmin, vmax, sigma_ratio);
  HL_CHECK(probs.dim() == 2);
  HL_CHECK(probs.size(0) == 8);
  HL_CHECK(probs.size(1) == bins);
  HL_CHECK(probs.scalar_type() == torch::kFloat32);
  HL_CHECK((probs >= 0.0f).all().item<bool>());

  torch::Tensor row_sums = probs.sum(-1);
  for (int i = 0; i < 8; ++i) {
    HL_CHECK_NEAR(row_sums[i].item<float>(), 1.0f, 1e-5);
  }

  // Clamping at -1.0 and +1.0
  HL_CHECK((probs[0] - probs[1]).abs().max().item<float>() < 1e-7f);
  HL_CHECK((probs[6] - probs[7]).abs().max().item<float>() < 1e-7f);

  // Expectation accuracy on interior points
  torch::Tensor centers = hl_gauss::MakeBinCenters(bins, vmin, vmax, torch::kCPU);
  torch::Tensor exp_vals = (probs * centers.unsqueeze(0)).sum(-1);
  HL_CHECK_NEAR(exp_vals[2].item<float>(), -0.5f, 0.01);
  HL_CHECK_NEAR(exp_vals[3].item<float>(), 0.0f, 1e-5);
  HL_CHECK_NEAR(exp_vals[4].item<float>(), 0.37f, 0.01);
  HL_CHECK_NEAR(exp_vals[5].item<float>(), 0.5625f, 0.01);

  std::cout << "PASSED\n";
}

// Test 2: Analytical warm-start from scalar value_head.
void Test2_WarmStartFromScalarValueHead() {
  std::cout << "[Test 2] Analytical warm-start from scalar value_head... " << std::flush;
  torch::manual_seed(1234);
  auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  {
    torch::NoGradGuard no_grad;
    model->value_head->weight.zero_();
    model->value_head->weight[0][0] = 1.0f;
    model->value_head->bias.fill_(0.05f);
  }
  model->EnableCategoricalValueHead(51, -1.0, 1.0);
  hl_gauss::InitCategoricalValueHeadFromScalar(
      model->cat_value_head, model->value_head, model->cat_value_centers_, 0.25);

  const int num_pts = 23;
  torch::Tensor trunk = torch::zeros({num_pts, kHiddenDim}, torch::kFloat32);
  for (int i = 0; i < num_pts; ++i) {
    float z_target = -0.55f + (1.10f * i) / (num_pts - 1);
    trunk[i][0] = z_target - 0.05f;
  }
  torch::Tensor scalar_v = torch::tanh(model->value_head->forward(trunk));
  torch::Tensor cat_logits = model->cat_value_head->forward(trunk);
  torch::Tensor cat_v =
      hl_gauss::CategoricalLogitsToExpectedValue(cat_logits, model->cat_value_centers_);

  float max_err = (cat_v - scalar_v).abs().max().item<float>();
  HL_CHECK(max_err < 0.03f);
  std::cout << "PASSED (max |E_cat - tanh(z)| = " << max_err << ")\n";
}

// Test 3: Finite forward/backward gradients on SharedDunePolicyValueNetImpl with 51 bins.
void Test3_FiniteForwardBackwardGrads() {
  std::cout << "[Test 3] Finite forward/backward grads (51 bins)... " << std::flush;
  torch::manual_seed(42);
  auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 2, /*use_nonlinear=*/false);
  model->EnableCategoricalValueHead(51, -1.0, 1.0);
  model->train();

  torch::Tensor obs = torch::randn({8, kObsDim}, torch::kFloat32);
  torch::Tensor targets = torch::linspace(-0.5f, 0.5f, 8, torch::kFloat32);

  auto outputs = model->forward(obs);
  HL_CHECK(outputs.cat_value_logits.defined());
  HL_CHECK(outputs.cat_value_logits.dim() == 2 &&
           outputs.cat_value_logits.size(0) == 8 &&
           outputs.cat_value_logits.size(1) == 51);
  HL_CHECK(outputs.values.dim() == 2 &&
           outputs.values.size(0) == 8 &&
           outputs.values.size(1) == 1);

  torch::Tensor expected = hl_gauss::CategoricalLogitsToExpectedValue(
      outputs.cat_value_logits, model->cat_value_centers_);
  HL_CHECK((outputs.values - expected).abs().max().item<float>() < 1e-6f);

  torch::Tensor val_ce = hl_gauss::ComputeHlGaussCrossEntropyLoss(
                             outputs.cat_value_logits, targets, 51, -1.0, 1.0, 0.75)
                             .mean();
  torch::Tensor pol_loss = outputs.logits.pow(2).mean();
  torch::Tensor total_loss = pol_loss + 0.5f * val_ce;
  total_loss.backward();

  HL_CHECK(model->cat_value_head->weight.grad().defined());
  HL_CHECK(model->cat_value_head->bias.grad().defined());
  HL_CHECK(torch::isfinite(model->cat_value_head->weight.grad()).all().item<bool>());
  HL_CHECK(torch::isfinite(model->cat_value_head->bias.grad()).all().item<bool>());
  HL_CHECK(model->cat_value_head->weight.grad().abs().sum().item<float>() > 0.0f);
  HL_CHECK(torch::isfinite(model->input_layer->weight.grad()).all().item<bool>());
  HL_CHECK(!model->value_head->weight.grad().defined());

  std::cout << "PASSED\n";
}

// Test 4: Microbatch (mb=8) vs non-microbatch (mb=16) TrainPpoUpdate parity.
void Test4_MicrobatchVsNonMicrobatchParity() {
  std::cout << "[Test 4] Microbatch vs non-microbatch TrainPpoUpdate parity... " << std::flush;
  struct FlagGuard {
    int mb_sz = absl::GetFlag(FLAGS_ppo_minibatch_size);
    int micro_mb = absl::GetFlag(FLAGS_ppo_microbatch_size);
    int epochs = absl::GetFlag(FLAGS_ppo_update_epochs);
    int cat_bins = absl::GetFlag(FLAGS_categorical_value_bins);
    double cat_min = absl::GetFlag(FLAGS_categorical_value_min);
    double cat_max = absl::GetFlag(FLAGS_categorical_value_max);
    double cat_sigma = absl::GetFlag(FLAGS_categorical_value_sigma_ratio);
    bool legacy_reads = absl::GetFlag(FLAGS_use_legacy_unoptimized_reads);
    bool wave1 = absl::GetFlag(FLAGS_use_wave1_ppo_update);
    bool amp = absl::GetFlag(FLAGS_train_amp);
    bool norm_adv = absl::GetFlag(FLAGS_normalize_advantages);
    bool clip_v = absl::GetFlag(FLAGS_ppo_clip_value_loss);
    ~FlagGuard() {
      absl::SetFlag(&FLAGS_ppo_minibatch_size, mb_sz);
      absl::SetFlag(&FLAGS_ppo_microbatch_size, micro_mb);
      absl::SetFlag(&FLAGS_ppo_update_epochs, epochs);
      absl::SetFlag(&FLAGS_categorical_value_bins, cat_bins);
      absl::SetFlag(&FLAGS_categorical_value_min, cat_min);
      absl::SetFlag(&FLAGS_categorical_value_max, cat_max);
      absl::SetFlag(&FLAGS_categorical_value_sigma_ratio, cat_sigma);
      absl::SetFlag(&FLAGS_use_legacy_unoptimized_reads, legacy_reads);
      absl::SetFlag(&FLAGS_use_wave1_ppo_update, wave1);
      absl::SetFlag(&FLAGS_train_amp, amp);
      absl::SetFlag(&FLAGS_normalize_advantages, norm_adv);
      absl::SetFlag(&FLAGS_ppo_clip_value_loss, clip_v);
    }
  } guard;

  absl::SetFlag(&FLAGS_ppo_minibatch_size, 16);
  absl::SetFlag(&FLAGS_ppo_update_epochs, 1);
  absl::SetFlag(&FLAGS_categorical_value_bins, 51);
  absl::SetFlag(&FLAGS_categorical_value_min, -1.0);
  absl::SetFlag(&FLAGS_categorical_value_max, 1.0);
  absl::SetFlag(&FLAGS_categorical_value_sigma_ratio, 0.75);
  absl::SetFlag(&FLAGS_use_legacy_unoptimized_reads, false);
  absl::SetFlag(&FLAGS_use_wave1_ppo_update, false);
  absl::SetFlag(&FLAGS_train_amp, false);
  absl::SetFlag(&FLAGS_normalize_advantages, true);
  absl::SetFlag(&FLAGS_ppo_clip_value_loss, true);

  torch::manual_seed(99);
  auto model_a = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  model_a->EnableCategoricalValueHead(51, -1.0, 1.0);

  auto model_b = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  CopyModelWeights(model_a, model_b);

  auto opt_a = MakeDuneOptimizer(model_a, 1e-3, 0.0, 0.0, 0.0, 8);
  auto opt_b = MakeDuneOptimizer(model_b, 1e-3, 0.0, 0.0, 0.0, 8);

  std::vector<PpoTransition> batch;
  batch.reserve(16);
  for (int i = 0; i < 16; ++i) {
    PpoTransition tr;
    tr.episode_id = static_cast<uint64_t>(i);
    tr.state.resize(kObsDim);
    for (int d = 0; d < kObsDim; ++d) {
      tr.state[d] = 0.05f * ((i * 7 + d) % 13 - 6);
    }
    tr.legal_actions = {0, 1, 2, 3, 4};
    tr.action = i % 5;
    tr.old_log_prob = -1.6f;
    tr.advantage = -0.3f + 0.04f * i;
    tr.return_value = -0.5f + 0.065f * i;
    tr.value = -0.2f + 0.025f * i;
    batch.push_back(std::move(tr));
  }

  std::vector<PpoTransition> batch_a = batch;
  std::vector<PpoTransition> batch_b = batch;

  absl::SetFlag(&FLAGS_ppo_microbatch_size, 0);
  PpoUpdateStats stats_a = TrainPpoUpdate(
      model_a, *opt_a, batch_a, kObsDim, kActionDim, torch::kCPU, 777, 1);

  absl::SetFlag(&FLAGS_ppo_microbatch_size, 8);
  PpoUpdateStats stats_b = TrainPpoUpdate(
      model_b, *opt_b, batch_b, kObsDim, kActionDim, torch::kCPU, 777, 1);

  HL_CHECK_NEAR(stats_a.value_loss, stats_b.value_loss, 1e-5);
  HL_CHECK_NEAR(stats_a.policy_loss, stats_b.policy_loss, 1e-5);
  HL_CHECK_NEAR(stats_a.entropy, stats_b.entropy, 1e-5);
  HL_CHECK_NEAR(stats_a.value_clip_fraction, 0.0, 1e-6);
  HL_CHECK_NEAR(stats_b.value_clip_fraction, 0.0, 1e-6);

  auto params_a = model_a->named_parameters();
  auto params_b = model_b->named_parameters();
  for (const auto& kv : params_a) {
    auto* pb = params_b.find(kv.key());
    HL_CHECK(pb != nullptr);
    float diff = (kv.value() - *pb).abs().max().item<float>();
    HL_CHECK_NEAR(diff, 0.0f, 1e-5);
  }

  std::cout << "PASSED\n";
}

// Test 5: Checkpoint save/load round-trip with LoadModelCheckpointRobust auto-detection.
void Test5_CheckpointRoundTripAutoDetect() {
  std::cout << "[Test 5] Checkpoint save/load round-trip & auto-detection... " << std::flush;
  torch::manual_seed(321);
  auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  model->EnableCategoricalValueHead(51, -1.0, 1.0);

  std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
  std::string pt_path = (tmp_dir / "hl_gauss_test_ckpt.pt").string();
  std::string json_path = (tmp_dir / "hl_gauss_test_ckpt.json").string();

  torch::save(model, pt_path);
  {
    json::Object meta;
    meta["hidden_dim"] = static_cast<int64_t>(kHiddenDim);
    meta["num_blocks"] = static_cast<int64_t>(1);
    meta["observation_dim"] = static_cast<int64_t>(kObsDim);
    meta["categorical_value_bins"] = static_cast<int64_t>(51);
    meta["categorical_value_min"] = -1.0;
    meta["categorical_value_max"] = 1.0;
    std::ofstream ofs(json_path);
    ofs << json::ToString(meta, true);
  }

  auto loaded = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  HL_CHECK(!loaded->use_categorical_value_head_);
  LoadModelCheckpointRobust(loaded, pt_path, torch::kCPU);

  HL_CHECK(loaded->use_categorical_value_head_);
  HL_CHECK(loaded->cat_value_bins_ == 51);
  HL_CHECK(static_cast<bool>(loaded->cat_value_head));
  HL_CHECK((loaded->cat_value_head->weight - model->cat_value_head->weight)
               .abs()
               .max()
               .item<float>() == 0.0f);
  HL_CHECK((loaded->cat_value_head->bias - model->cat_value_head->bias)
               .abs()
               .max()
               .item<float>() == 0.0f);

  torch::Tensor obs = torch::randn({4, kObsDim}, torch::kFloat32);
  auto out_orig = model->forward(obs);
  auto out_load = loaded->forward(obs);
  HL_CHECK((out_orig.values - out_load.values).abs().max().item<float>() < 1e-6f);
  HL_CHECK((out_orig.cat_value_logits - out_load.cat_value_logits)
               .abs()
               .max()
               .item<float>() < 1e-6f);

  std::filesystem::remove(pt_path);
  std::filesystem::remove(json_path);
  std::cout << "PASSED\n";
}

// Test 6: LoadOptimizerCheckpointMigrating migrating a scalar optimizer archive into 51-bin model.
void Test6_OptimizerMigrationScalarToCategorical() {
  std::cout << "[Test 6] Optimizer migration scalar -> categorical... " << std::flush;
  torch::manual_seed(555);
  auto scalar_model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  auto scalar_opt = MakeDuneOptimizer(scalar_model, 1e-3, 0.0, 0.0, 0.0, 8);

  for (int step = 0; step < 2; ++step) {
    scalar_opt->zero_grad();
    torch::Tensor loss = torch::tensor(0.0f);
    for (auto& p : scalar_model->parameters()) {
      loss = loss + (p * (0.01f * (step + 1))).sum();
    }
    loss.backward();
    scalar_opt->step();
  }

  struct SavedState {
    int64_t step;
    torch::Tensor exp_avg;
    torch::Tensor exp_avg_sq;
  };
  std::unordered_map<std::string, SavedState> orig_by_name;
  std::unordered_map<const void*, std::string> scalar_impl_to_name;
  for (const auto& kv : scalar_model->named_parameters()) {
    scalar_impl_to_name[kv.value().unsafeGetTensorImpl()] = kv.key();
  }
  for (const auto& kv : scalar_opt->state()) {
    auto* st = dynamic_cast<torch::optim::AdamWParamState*>(kv.second.get());
    HL_CHECK(st != nullptr);
    const std::string& pname = scalar_impl_to_name.at(kv.first);
    orig_by_name[pname] = {st->step(), st->exp_avg().clone(), st->exp_avg_sq().clone()};
  }

  std::string opt_path =
      (std::filesystem::temp_directory_path() / "hl_gauss_test_scalar_opt.pt").string();
  torch::save(*scalar_opt, opt_path);

  auto cat_model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  cat_model->EnableCategoricalValueHead(51, -1.0, 1.0);
  auto cat_opt = MakeDuneOptimizer(cat_model, 1e-3, 0.0, 0.0, 0.0, 8);

  HL_CHECK(LoadOptimizerCheckpointMigrating(cat_model, *cat_opt, opt_path, torch::kCPU));

  for (const auto& kv : cat_model->named_parameters()) {
    void* key = kv.value().unsafeGetTensorImpl();
    if (kv.key().rfind("cat_value_head", 0) == 0) {
      HL_CHECK(cat_opt->state().find(key) == cat_opt->state().end());
    } else {
      auto it = cat_opt->state().find(key);
      HL_CHECK(it != cat_opt->state().end());
      auto* st = dynamic_cast<torch::optim::AdamWParamState*>(it->second.get());
      HL_CHECK(st != nullptr);
      const auto& orig = orig_by_name.at(kv.key());
      HL_CHECK(st->step() == orig.step);
      HL_CHECK((st->exp_avg() - orig.exp_avg).abs().max().item<float>() == 0.0f);
      HL_CHECK((st->exp_avg_sq() - orig.exp_avg_sq).abs().max().item<float>() == 0.0f);
    }
  }

  std::filesystem::remove(opt_path);
  std::cout << "PASSED\n";
}

// Test 7: Legacy bins=0 untouched (no cat_value_head registered).
void Test7_LegacyBinsZeroUntouched() {
  std::cout << "[Test 7] Legacy bins=0 untouched... " << std::flush;
  torch::manual_seed(777);
  auto model = std::make_shared<SharedDunePolicyValueNetImpl>(
      kObsDim, kHiddenDim, kActionDim, 1, /*use_nonlinear=*/false);
  HL_CHECK(!model->use_categorical_value_head_);
  HL_CHECK(model->cat_value_bins_ == 0);
  HL_CHECK(!model->cat_value_head);

  for (const auto& kv : model->named_parameters()) {
    HL_CHECK(kv.key().find("cat_value_head") == std::string::npos);
  }

  torch::Tensor obs = torch::randn({4, kObsDim}, torch::kFloat32);
  auto outputs = model->forward(obs);
  HL_CHECK(!outputs.cat_value_logits.defined());
  torch::Tensor legacy_v = torch::tanh(model->value_head->forward(outputs.trunk));
  HL_CHECK((outputs.values - legacy_v).abs().max().item<float>() == 0.0f);

  std::cout << "PASSED\n";
}

}  // namespace
}  // namespace open_spiel

int main() {
  open_spiel::Test1_HlGaussTargetProperties();
  open_spiel::Test2_WarmStartFromScalarValueHead();
  open_spiel::Test3_FiniteForwardBackwardGrads();
  open_spiel::Test4_MicrobatchVsNonMicrobatchParity();
  open_spiel::Test5_CheckpointRoundTripAutoDetect();
  open_spiel::Test6_OptimizerMigrationScalarToCategorical();
  open_spiel::Test7_LegacyBinsZeroUntouched();
  std::cout << "ALL 7 HL-GAUSS TESTS PASSED!\n";
  return 0;
}
