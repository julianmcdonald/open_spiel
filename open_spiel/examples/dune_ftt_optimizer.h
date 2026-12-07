#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_OPTIMIZER_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_OPTIMIZER_H_

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace open_spiel {
namespace dune_ftt {

struct FttOptimConfig {
  double muon_lr = 2e-4;
  double adam_lr = 2e-4;
  double new_block_lr = 0.0;
  std::vector<int64_t> new_block_indices;
  double momentum = 0.95;
  double weight_decay = 0.01;
  double adam_wd = 0.0;
  double adam_beta1 = 0.9;
  double adam_beta2 = 0.999;
  double adam_eps = 1e-8;
  bool use_muon = true;
};

class DuneMuonAdamW {
 public:
  static torch::Tensor NewtonSchulz5(torch::Tensor G, int steps = 5) {
    TORCH_CHECK(G.dim() == 2,
                "DuneMuonAdamW::NewtonSchulz5 expects a 2D tensor, got dim=",
                G.dim());
    constexpr double kA = 3.4445;
    constexpr double kB = -4.7750;
    constexpr double kC = 2.0315;

    const auto orig_dtype = G.scalar_type();
    torch::Tensor x = G.to(torch::kFloat32);
    const bool transposed = x.size(0) > x.size(1);
    if (transposed) {
      x = x.t();
    }
    x = x / (x.norm() + 1e-7);
    if (G.is_cuda()) {
      x = x.to(torch::kBFloat16);
    }
    for (int i = 0; i < steps; ++i) {
      torch::Tensor a = torch::matmul(x, x.t());
      torch::Tensor b = kB * a + kC * torch::matmul(a, a);
      x = kA * x + torch::matmul(b, x);
    }
    if (transposed) {
      x = x.t();
    }
    return x.to(orig_dtype);
  }

  static torch::Tensor NewtonSchulz5Batched(torch::Tensor G, int steps = 5) {
    TORCH_CHECK(
        G.dim() == 3,
        "DuneMuonAdamW::NewtonSchulz5Batched expects a 3D tensor, got dim=",
        G.dim());
    const auto orig_dtype = G.scalar_type();
    const int64_t K = G.size(0);
    const int64_t R = G.size(1);
    const int64_t C = G.size(2);

    torch::Tensor x_f32 = G.to(torch::kFloat32);
    torch::Tensor norms =
        x_f32.flatten(1).norm(2, /*dim=*/1).view({K, 1, 1}) + 1e-7f;
    torch::Tensor x = x_f32 / norms;
    if (G.is_cuda()) {
      x = x.to(torch::kBFloat16);
    }
    const bool transposed = R > C;
    if (transposed) {
      x = x.transpose(1, 2).contiguous();
    }
    const float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
    for (int i = 0; i < steps; ++i) {
      torch::Tensor a = torch::bmm(x, x.transpose(1, 2));
      torch::Tensor b = kB * a + kC * torch::bmm(a, a);
      x = kA * x + torch::bmm(b, x);
    }
    if (transposed) {
      x = x.transpose(1, 2);
    }
    return x.to(orig_dtype);
  }

  static double ComputeInvSqrtSchedule(int64_t step, int64_t schedule_T) {
    const int64_t s = std::max<int64_t>(1, step);
    if (schedule_T <= 0) {
      return 1.0 / std::sqrt(static_cast<double>(s));
    }
    if (s <= schedule_T) {
      return 1.0;
    }
    return std::sqrt(static_cast<double>(schedule_T) / static_cast<double>(s));
  }

  static double ComputeWsdLrScale(int64_t step,
                                  int64_t schedule_T,
                                  int64_t cooldown_start_update,
                                  int64_t cooldown_end_update,
                                  double min_lr_scale) {
    if (cooldown_start_update <= 0 ||
        cooldown_end_update <= cooldown_start_update ||
        step <= cooldown_start_update) {
      return ComputeInvSqrtSchedule(step, schedule_T);
    }
    const double base_scale =
        ComputeInvSqrtSchedule(cooldown_start_update, schedule_T);
    const double floor_scale = std::clamp(min_lr_scale, 0.0, base_scale);
    const double progress = std::clamp(
        static_cast<double>(step - cooldown_start_update) /
            static_cast<double>(cooldown_end_update - cooldown_start_update),
        0.0, 1.0);
    constexpr double kPi = 3.14159265358979323846;
    return floor_scale +
           0.5 * (base_scale - floor_scale) * (1.0 + std::cos(kPi * progress));
  }

  static double ComputeLinearAnneal(int64_t step,
                                    double start_val,
                                    double end_val,
                                    int64_t start_update,
                                    int64_t end_update) {
    if (end_val < 0.0 || end_update <= start_update) {
      return start_val;
    }
    if (step <= start_update) {
      return start_val;
    }
    if (step >= end_update) {
      return end_val;
    }
    const double frac =
        static_cast<double>(step - start_update) /
        static_cast<double>(end_update - start_update);
    return start_val + frac * (end_val - start_val);
  }

  static bool IsNewBlockParameter(const std::string& name,
                                  const std::unordered_set<int64_t>& new_idx) {
    if (new_idx.empty()) {
      return false;
    }
    size_t pos = name.find("blocks.");
    while (pos != std::string::npos) {
      if (pos == 0 || name[pos - 1] == '.') {
        const size_t idx_start = pos + 7;  // strlen("blocks.")
        size_t idx_end = idx_start;
        while (idx_end < name.size() && name[idx_end] >= '0' &&
               name[idx_end] <= '9') {
          ++idx_end;
        }
        if (idx_end > idx_start && idx_end < name.size() &&
            name[idx_end] == '.') {
          int64_t block_idx = 0;
          for (size_t i = idx_start; i < idx_end; ++i) {
            block_idx = block_idx * 10 + (name[i] - '0');
          }
          return new_idx.count(block_idx) > 0;
        }
      }
      pos = name.find("blocks.", pos + 7);
    }
    return false;
  }

  explicit DuneMuonAdamW(std::shared_ptr<torch::nn::Module> actor,
                         FttOptimConfig cfg = {})
      : DuneMuonAdamW(std::vector<std::shared_ptr<torch::nn::Module>>{
                          std::move(actor)},
                      std::move(cfg)) {}

  DuneMuonAdamW(std::shared_ptr<torch::nn::Module> actor,
                std::shared_ptr<torch::nn::Module> critic,
                FttOptimConfig cfg = {})
      : DuneMuonAdamW(std::vector<std::shared_ptr<torch::nn::Module>>{
                          std::move(actor), std::move(critic)},
                      std::move(cfg)) {}

  explicit DuneMuonAdamW(
      const std::vector<std::shared_ptr<torch::nn::Module>>& modules,
      FttOptimConfig cfg = {})
      : cfg_(std::move(cfg)) {
    Init(modules);
  }

  void ZeroGrad(bool set_to_none = true) {
    for (auto& p : muon_params_) {
      if (p.grad().defined()) {
        if (set_to_none) {
          p.mutable_grad() = torch::Tensor();
        } else {
          p.grad().zero_();
        }
      }
    }
    if (adamw_) {
      adamw_->zero_grad(set_to_none);
    }
  }

  double ClipGradNorm(double max_norm) {
    if (all_params_.empty()) {
      return 0.0;
    }
    return torch::nn::utils::clip_grad_norm_(all_params_, max_norm);
  }

  void Step() {
    torch::NoGradGuard no_grad;
    for (const auto& group : muon_shape_groups_) {
      std::vector<size_t> active_indices;
      std::vector<torch::Tensor> u_list;
      active_indices.reserve(group.size());
      u_list.reserve(group.size());

      for (const size_t idx : group) {
        torch::Tensor& p = muon_params_[idx];
        if (!p.grad().defined()) {
          continue;
        }
        const torch::Tensor grad = p.grad();
        torch::Tensor& buf = muon_momentum_buffers_[idx];
        if (!buf.defined() || buf.sizes() != p.sizes() ||
            buf.device() != p.device() ||
            buf.scalar_type() != p.scalar_type()) {
          buf = torch::zeros_like(p);
        }
        buf.mul_(cfg_.momentum).add_(grad);
        // Nesterov momentum lookahead fed into quintic Newton-Schulz.
        u_list.push_back(grad.add(buf, cfg_.momentum));
        active_indices.push_back(idx);
      }

      if (active_indices.empty()) {
        continue;
      }

      std::vector<torch::Tensor> orth_list;
      if (active_indices.size() == 1) {
        orth_list.push_back(NewtonSchulz5(u_list[0]));
      } else {
        torch::Tensor stacked = torch::stack(u_list, /*dim=*/0);
        orth_list = NewtonSchulz5Batched(stacked).unbind(/*dim=*/0);
      }

      for (size_t k = 0; k < active_indices.size(); ++k) {
        const size_t idx = active_indices[k];
        torch::Tensor& p = muon_params_[idx];
        const torch::Tensor& orth = orth_list[k];
        const double eff_muon_lr = muon_param_base_lrs_[idx] * lr_scale_;
        const double aspect_scale = std::sqrt(std::max(
            1.0,
            static_cast<double>(p.size(0)) / static_cast<double>(p.size(1))));
        if (cfg_.weight_decay > 0.0) {
          p.mul_(1.0 - eff_muon_lr * cfg_.weight_decay);
        }
        p.add_(orth.to(p.scalar_type()), -eff_muon_lr * aspect_scale);
      }
    }
    if (adamw_) {
      adamw_->step();
    }
    ++step_count_;
  }

  void SetLrScale(double scale) {
    lr_scale_ = scale;
    if (adamw_) {
      auto& groups = adamw_->param_groups();
      for (size_t g = 0; g < groups.size(); ++g) {
        const double base_lr = (g < adam_group_base_lrs_.size())
                                   ? adam_group_base_lrs_[g]
                                   : cfg_.adam_lr;
        groups[g].options().set_lr(base_lr * lr_scale_);
      }
    }
  }

  double LrScale() const { return lr_scale_; }
  int64_t StepCount() const { return step_count_; }
  const FttOptimConfig& Config() const { return cfg_; }

  int64_t NewBlockParamCount() const { return new_block_param_count_; }

  std::vector<double> AdamGroupLrs() const {
    std::vector<double> lrs;
    if (!adamw_) {
      return lrs;
    }
    lrs.reserve(adamw_->param_groups().size());
    for (const auto& pg : adamw_->param_groups()) {
      lrs.push_back(pg.options().get_lr());
    }
    return lrs;
  }

  int64_t MuonParamCount() const {
    return static_cast<int64_t>(muon_params_.size());
  }
  int64_t AdamParamCount() const {
    return static_cast<int64_t>(adam_params_.size());
  }

  int64_t MuonElementCount() const {
    int64_t total = 0;
    for (const auto& p : muon_params_) {
      total += p.numel();
    }
    return total;
  }

  int64_t AdamElementCount() const {
    int64_t total = 0;
    for (const auto& p : adam_params_) {
      total += p.numel();
    }
    return total;
  }

  const std::vector<std::string>& MuonParamNames() const {
    return muon_param_names_;
  }
  const std::vector<std::string>& AdamParamNames() const {
    return adam_param_names_;
  }
  const std::vector<torch::Tensor>& MuonMomentumBuffers() const {
    return muon_momentum_buffers_;
  }
  int64_t AdamParamStateStep(const torch::Tensor& p) const {
    if (!adamw_ || !p.defined()) {
      return -1;
    }
    const auto it =
        adamw_->state().find(static_cast<void*>(p.unsafeGetTensorImpl()));
    if (it == adamw_->state().end() || !it->second) {
      return -1;
    }
    const auto* st =
        dynamic_cast<const torch::optim::AdamWParamState*>(it->second.get());
    return st != nullptr ? st->step() : -1;
  }

  void Save(const std::string& path) const {
    const std::filesystem::path p(path);
    const std::filesystem::path parent = p.parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent);
    }

    torch::serialize::OutputArchive archive;
    archive.write("lr_scale", torch::tensor(lr_scale_, torch::kFloat64));
    archive.write("step_count", torch::tensor(step_count_, torch::kInt64));
    archive.write("muon_count",
                  torch::tensor(static_cast<int64_t>(muon_params_.size()),
                                torch::kInt64));
    for (size_t i = 0; i < muon_params_.size(); ++i) {
      const torch::Tensor buf = muon_momentum_buffers_[i].defined()
                                    ? muon_momentum_buffers_[i].detach().cpu()
                                    : torch::zeros_like(muon_params_[i]).cpu();
      archive.write("muon_buf_" + std::to_string(i), buf);
    }
    if (adamw_) {
      torch::serialize::OutputArchive adam_arch;
      adamw_->save(adam_arch);
      archive.write("adamw", adam_arch);
    }
    const std::string tmp_path = path + ".tmp";
    archive.save_to(tmp_path);
    std::filesystem::rename(tmp_path, path);
  }

  void Load(const std::string& path, bool allow_partial_mismatch = false) {
    torch::NoGradGuard no_grad;
    const torch::Device load_dev =
        all_params_.empty() ? torch::kCPU : all_params_[0].device();
    torch::serialize::InputArchive archive;
    archive.load_from(path, load_dev);

    torch::Tensor lr_t;
    if (archive.try_read("lr_scale", lr_t)) {
      lr_scale_ = lr_t.item<double>();
    }
    torch::Tensor step_t;
    if (archive.try_read("step_count", step_t)) {
      step_count_ = step_t.item<int64_t>();
    }
    size_t muon_limit = muon_params_.size();
    torch::Tensor count_t;
    if (archive.try_read("muon_count", count_t)) {
      const int64_t saved_count = count_t.item<int64_t>();
      if (saved_count != static_cast<int64_t>(muon_params_.size())) {
        TORCH_CHECK(allow_partial_mismatch,
                    "DuneMuonAdamW::Load muon_count mismatch: saved=",
                    saved_count, " expected=", muon_params_.size());
        std::cerr << "[DuneMuonAdamW::Load] Warning: muon_count mismatch (saved="
                  << saved_count << ", expected=" << muon_params_.size()
                  << "); copying matching-index/shape Muon buffers.\n";
      }
      muon_limit = std::min<size_t>(
          muon_params_.size(),
          static_cast<size_t>(std::max<int64_t>(0, saved_count)));
    }
    for (size_t i = 0; i < muon_limit; ++i) {
      torch::Tensor buf;
      if (archive.try_read("muon_buf_" + std::to_string(i), buf)) {
        if (buf.sizes() != muon_params_[i].sizes()) {
          TORCH_CHECK(allow_partial_mismatch,
                      "DuneMuonAdamW::Load muon_buf_", i, " (",
                      muon_param_names_[i], ") shape mismatch: saved=",
                      buf.sizes(), " expected=", muon_params_[i].sizes());
          std::cerr << "[DuneMuonAdamW::Load] Warning: resetting Muon buffer "
                    << muon_param_names_[i] << " due to shape mismatch.\n";
          continue;
        }
        if (!muon_momentum_buffers_[i].defined() ||
            muon_momentum_buffers_[i].sizes() != muon_params_[i].sizes() ||
            muon_momentum_buffers_[i].device() != muon_params_[i].device()) {
          muon_momentum_buffers_[i] = torch::zeros_like(muon_params_[i]);
        }
        muon_momentum_buffers_[i].copy_(buf.to(muon_params_[i].device()));
      }
    }
    if (adamw_) {
      torch::serialize::InputArchive adam_arch;
      if (archive.try_read("adamw", adam_arch)) {
        bool adam_loaded = false;
        try {
          adamw_->load(adam_arch);
          adam_loaded = true;
        } catch (const c10::Error& e) {
          if (!allow_partial_mismatch) {
            throw;
          }
          adamw_->state().clear();
          std::cerr << "[DuneMuonAdamW::Load] Warning: AdamW archive load failed ("
                    << e.what() << "); cleared AdamW state.\n";
        }
        if (adam_loaded) {
          size_t reset_count = 0;
          for (size_t i = 0; i < adam_params_.size(); ++i) {
            auto it = adamw_->state().find(
                static_cast<void*>(adam_params_[i].unsafeGetTensorImpl()));
            if (it == adamw_->state().end() || !it->second) {
              continue;
            }
            auto* st = dynamic_cast<torch::optim::AdamWParamState*>(
                it->second.get());
            if (st == nullptr) {
              continue;
            }
            const bool exp_avg_mismatch =
                st->exp_avg().defined() &&
                st->exp_avg().sizes() != adam_params_[i].sizes();
            const bool exp_avg_sq_mismatch =
                st->exp_avg_sq().defined() &&
                st->exp_avg_sq().sizes() != adam_params_[i].sizes();
            const bool max_exp_avg_sq_mismatch =
                st->max_exp_avg_sq().defined() &&
                st->max_exp_avg_sq().sizes() != adam_params_[i].sizes();
            if (exp_avg_mismatch || exp_avg_sq_mismatch ||
                max_exp_avg_sq_mismatch) {
              if (allow_partial_mismatch) {
                adamw_->state().erase(it);
                ++reset_count;
              } else {
                TORCH_CHECK(
                    false,
                    "DuneMuonAdamW::Load AdamW state shape mismatch for param ",
                    adam_param_names_[i], ": expected=",
                    adam_params_[i].sizes(), " exp_avg=", st->exp_avg().sizes(),
                    " exp_avg_sq=", st->exp_avg_sq().sizes());
              }
            } else {
              const torch::Device target_dev = adam_params_[i].device();
              if (st->exp_avg().defined() &&
                  st->exp_avg().device() != target_dev) {
                st->exp_avg(st->exp_avg().to(target_dev));
              }
              if (st->exp_avg_sq().defined() &&
                  st->exp_avg_sq().device() != target_dev) {
                st->exp_avg_sq(st->exp_avg_sq().to(target_dev));
              }
              if (st->max_exp_avg_sq().defined() &&
                  st->max_exp_avg_sq().device() != target_dev) {
                st->max_exp_avg_sq(st->max_exp_avg_sq().to(target_dev));
              }
            }
          }
          if (reset_count > 0) {
            std::cerr << "[DuneMuonAdamW::Load] Reset AdamW moment state for "
                      << reset_count
                      << " shape-mismatched parameter(s); retained all other "
                         "layers.\n";
          }
        }
      }
    }
    SetLrScale(lr_scale_);
  }

 private:
  static bool IsMuonParameter(const std::string& name, const torch::Tensor& p) {
    if (p.dim() != 2) {
      return false;
    }
    if (name.find("emb") != std::string::npos) {
      return false;
    }
    if (name.find("norm") != std::string::npos) {
      return false;
    }
    if (name.find("head") != std::string::npos &&
        name.find("out") != std::string::npos) {
      return false;
    }
    const bool in_target_group =
        (name.find("attn") != std::string::npos) ||
        (name.find("attention") != std::string::npos) ||
        (name.find("ffn") != std::string::npos) ||
        (name.find("action_head") != std::string::npos) ||
        (name.find("q_head") != std::string::npos);
    return in_target_group;
  }

  void Init(const std::vector<std::shared_ptr<torch::nn::Module>>& modules) {
    const bool new_block_active =
        (cfg_.new_block_lr > 0.0 && !cfg_.new_block_indices.empty());
    const std::unordered_set<int64_t> new_idx_set(
        cfg_.new_block_indices.begin(), cfg_.new_block_indices.end());
    new_block_param_count_ = 0;
    muon_param_base_lrs_.clear();
    adam_group_base_lrs_.clear();
    std::vector<torch::Tensor> base_adam_params;
    std::vector<torch::Tensor> new_block_adam_params;

    std::unordered_set<void*> seen;
    for (const auto& mod : modules) {
      if (!mod) {
        continue;
      }
      for (const auto& item : mod->named_parameters(/*recurse=*/true)) {
        const std::string& name = item.key();
        const torch::Tensor& p = item.value();
        if (!p.defined() || !p.requires_grad()) {
          continue;
        }
        void* key = static_cast<void*>(p.unsafeGetTensorImpl());
        if (!seen.insert(key).second) {
          continue;
        }
        all_params_.push_back(p);
        const bool is_new =
            new_block_active && IsNewBlockParameter(name, new_idx_set);
        if (is_new) {
          ++new_block_param_count_;
        }
        if (cfg_.use_muon && IsMuonParameter(name, p)) {
          muon_params_.push_back(p);
          muon_param_names_.push_back(name);
          muon_momentum_buffers_.push_back(torch::zeros_like(p));
          muon_param_base_lrs_.push_back(
              is_new ? cfg_.new_block_lr : cfg_.muon_lr);
        } else {
          adam_params_.push_back(p);
          adam_param_names_.push_back(name);
          if (is_new) {
            new_block_adam_params.push_back(p);
          } else {
            base_adam_params.push_back(p);
          }
        }
      }
    }

    muon_shape_groups_.clear();
    using ShapeKey = std::tuple<int64_t, int64_t, int, int, int>;
    std::map<ShapeKey, size_t> group_index_by_key;
    for (size_t i = 0; i < muon_params_.size(); ++i) {
      const torch::Tensor& p = muon_params_[i];
      const ShapeKey key(p.size(0), p.size(1),
                         static_cast<int>(p.device().type()),
                         static_cast<int>(p.device().index()),
                         static_cast<int>(p.scalar_type()));
      auto [it, inserted] =
          group_index_by_key.emplace(key, muon_shape_groups_.size());
      if (inserted) {
        muon_shape_groups_.emplace_back();
      }
      muon_shape_groups_[it->second].push_back(i);
    }

    if (!adam_params_.empty()) {
      auto make_opts = [&](double lr) {
        return torch::optim::AdamWOptions(lr)
            .betas(std::make_tuple(cfg_.adam_beta1, cfg_.adam_beta2))
            .eps(cfg_.adam_eps)
            .weight_decay(cfg_.adam_wd);
      };
      std::vector<torch::optim::OptimizerParamGroup> groups;
      if (!base_adam_params.empty()) {
        groups.emplace_back(
            std::move(base_adam_params),
            std::make_unique<torch::optim::AdamWOptions>(
                make_opts(cfg_.adam_lr * lr_scale_)));
        adam_group_base_lrs_.push_back(cfg_.adam_lr);
      }
      if (!new_block_adam_params.empty()) {
        groups.emplace_back(
            std::move(new_block_adam_params),
            std::make_unique<torch::optim::AdamWOptions>(
                make_opts(cfg_.new_block_lr * lr_scale_)));
        adam_group_base_lrs_.push_back(cfg_.new_block_lr);
      }
      adamw_ = std::make_unique<torch::optim::AdamW>(
          std::move(groups), make_opts(cfg_.adam_lr * lr_scale_));
    }
  }

  FttOptimConfig cfg_;
  double lr_scale_ = 1.0;
  int64_t step_count_ = 0;
  int64_t new_block_param_count_ = 0;

  std::vector<torch::Tensor> all_params_;
  std::vector<torch::Tensor> muon_params_;
  std::vector<std::string> muon_param_names_;
  std::vector<torch::Tensor> muon_momentum_buffers_;
  std::vector<double> muon_param_base_lrs_;
  std::vector<std::vector<size_t>> muon_shape_groups_;

  std::vector<torch::Tensor> adam_params_;
  std::vector<std::string> adam_param_names_;
  std::vector<double> adam_group_base_lrs_;
  std::unique_ptr<torch::optim::AdamW> adamw_;
};

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_OPTIMIZER_H_
