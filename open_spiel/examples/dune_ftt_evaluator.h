#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_EVALUATOR_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_EVALUATOR_H_

#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"
#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/examples/dune_ftt_network.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

struct FttEvalResult {
  std::vector<float> logits;
  float value = 0.0f;
  bool ok = true;
};

struct FttEvaluatorStats {
  uint64_t requests = 0;
  uint64_t batches = 0;
  uint64_t max_batch_size = 0;
  double avg_batch_size = 0.0;
};

class DuneFttBatchedEvaluator {
 public:
  DuneFttBatchedEvaluator(std::shared_ptr<DuneFttActorImpl> actor,
                          const FttConfig& cfg,
                          torch::Device device,
                          int max_slots,
                          int max_batch_size,
                          int timeout_ms,
                          bool rollout_amp,
                          bool allow_tf32,
                          bool enable_cuda_graphs = true)
      : actor_(std::move(actor)),
        cfg_(cfg),
        device_(device),
        max_slots_(std::max(1, max_slots)),
        max_batch_size_(std::max(1, max_batch_size)),
        timeout_ms_(std::max(0, timeout_ms)),
        rollout_amp_(rollout_amp),
        allow_tf32_(allow_tf32),
        enable_cuda_graphs_(enable_cuda_graphs) {
    SPIEL_CHECK_TRUE(actor_ != nullptr);
    actor_->to(device_);
    actor_->eval();

    if (device_.is_cuda()) {
      at::globalContext().setAllowTF32CuBLAS(allow_tf32_);
      at::globalContext().setAllowTF32CuDNN(allow_tf32_);
      eval_stream_ = c10::cuda::getStreamFromPool(
          /*isHighPriority=*/false, device_.index());
      graph_pool_ = at::cuda::graph_pool_handle();
    }

    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (eval_stream_.has_value()) {
      stream_guard.reset_stream(*eval_stream_);
    }

    if (rollout_amp_ && device_.is_cuda()) {
      actor_->ConvertWeightsForInference(torch::kBFloat16);
    } else {
      actor_->PrepareInferenceCache(torch::kFloat32);
    }

    const torch::ScalarType cache_dtype =
        (rollout_amp_ && device_.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;
    const bool use_int8_kv =
        rollout_amp_ && device_.is_cuda() && FttCudaKernelsAvailable() &&
        (cfg_.d_model / cfg_.num_heads) == 64 &&
        (std::getenv("DUNE_FTT_DISABLE_INT8_KV") == nullptr);
    kv_cache_.Allocate(max_slots_, cfg_, device_, cache_dtype, use_int8_kv);
    if (eval_stream_.has_value()) {
      eval_stream_->synchronize();
    }

    coalesce_us_ = (timeout_ms_ > 0 ? std::min(timeout_ms_ * 1000, 250) : 0);
    if (const char* env_coalesce = std::getenv("DUNE_FTT_COALESCE_US")) {
      if (env_coalesce[0] != '\0') {
        coalesce_us_ = std::clamp(std::atoi(env_coalesce), 0, 5000);
      }
    }

    worker_thread_ = std::thread(&DuneFttBatchedEvaluator::WorkerLoop, this);
  }

  ~DuneFttBatchedEvaluator() {
    Shutdown();
    graph_buckets_.clear();
    if (device_.is_cuda()) {
      at::autocast::clear_cache();
    }
  }

  DuneFttBatchedEvaluator(const DuneFttBatchedEvaluator&) = delete;
  DuneFttBatchedEvaluator& operator=(const DuneFttBatchedEvaluator&) = delete;

  FttEvalResult EvaluateStep(int64_t slot_id,
                             const FttStepInput& step,
                             const dune_semantic::CandidateActionData& cands,
                             const std::vector<int64_t>& field_indices,
                             bool reset_slot_before_step,
                             bool advance_pos = true,
                             int64_t copy_from_slot = -1) {
    SPIEL_CHECK_GE(slot_id, 0);
    SPIEL_CHECK_LT(slot_id, static_cast<int64_t>(max_slots_));
    SPIEL_CHECK_EQ(cands.size(), field_indices.size());
    if (copy_from_slot >= 0) {
      SPIEL_CHECK_LT(copy_from_slot, static_cast<int64_t>(max_slots_));
    }

    FttEvalResult result;
    PendingRequest req;
    req.slot_id = slot_id;
    req.step = &step;
    req.cands = &cands;
    req.field_indices = &field_indices;
    req.reset_slot_before_step = reset_slot_before_step;
    req.advance_pos = advance_pos;
    req.copy_from_slot = copy_from_slot;
    req.result = &result;

    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stopped_) {
        result.ok = false;
        return result;
      }
      queue_.push_back(&req);
      cv_.notify_one();
    }

    std::unique_lock<std::mutex> req_lock(req.mu);
    req.cv.wait(req_lock, [&req]() { return req.completed; });
    return result;
  }

  FttEvalResult EvaluateStepSync(int64_t slot_id,
                                 const FttStepInput& step,
                                 const dune_semantic::CandidateActionData& cands,
                                 const std::vector<int64_t>& field_indices,
                                 bool reset_slot_before_step,
                                 bool advance_pos = true,
                                 int64_t copy_from_slot = -1) {
    SPIEL_CHECK_GE(slot_id, 0);
    SPIEL_CHECK_LT(slot_id, static_cast<int64_t>(max_slots_));
    SPIEL_CHECK_EQ(cands.size(), field_indices.size());
    if (copy_from_slot >= 0) {
      SPIEL_CHECK_LT(copy_from_slot, static_cast<int64_t>(max_slots_));
    }

    FttEvalResult result;
    PendingRequest req;
    req.slot_id = slot_id;
    req.step = &step;
    req.cands = &cands;
    req.field_indices = &field_indices;
    req.reset_slot_before_step = reset_slot_before_step;
    req.advance_pos = advance_pos;
    req.copy_from_slot = copy_from_slot;
    req.result = &result;

    std::lock_guard<std::mutex> ctrl_lock(control_mu_);
    std::lock_guard<std::mutex> exec_lock(exec_mu_);
    std::vector<PendingRequest*> single = {&req};
    ExecuteSubBatch(single, advance_pos, /*allow_graph=*/false);
    total_requests_.fetch_add(1, std::memory_order_relaxed);
    total_batches_.fetch_add(1, std::memory_order_relaxed);
    UpdateMaxBatchSize(1);
    return result;
  }

  void ResetSlotSync(int64_t slot_id) {
    SPIEL_CHECK_GE(slot_id, 0);
    SPIEL_CHECK_LT(slot_id, static_cast<int64_t>(max_slots_));
    std::lock_guard<std::mutex> ctrl_lock(control_mu_);
    std::lock_guard<std::mutex> exec_lock(exec_mu_);
    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (eval_stream_.has_value()) {
      stream_guard.reset_stream(*eval_stream_);
    }
    torch::NoGradGuard no_grad;
    kv_cache_.ResetSlots({slot_id});
    if (eval_stream_.has_value()) {
      eval_stream_->synchronize();
    }
  }

  void ResetAllSlots() {
    std::lock_guard<std::mutex> ctrl_lock(control_mu_);
    PauseAndWaitIdle();
    {
      std::lock_guard<std::mutex> exec_lock(exec_mu_);
      c10::cuda::OptionalCUDAStreamGuard stream_guard;
      if (eval_stream_.has_value()) {
        stream_guard.reset_stream(*eval_stream_);
      }
      torch::NoGradGuard no_grad;
      kv_cache_.ResetAll();
      if (eval_stream_.has_value()) {
        eval_stream_->synchronize();
      }
    }
    ResumeWorker();
  }

  void RefreshWeights(const DuneFttActorImpl& src) {
    std::lock_guard<std::mutex> ctrl_lock(control_mu_);
    PauseAndWaitIdle();
    {
      std::lock_guard<std::mutex> exec_lock(exec_mu_);
      c10::cuda::OptionalCUDAStreamGuard stream_guard;
      if (eval_stream_.has_value()) {
        stream_guard.reset_stream(*eval_stream_);
        eval_stream_->synchronize();
      }
      torch::NoGradGuard no_grad;
      actor_->CopyParametersFrom(src, /*keep_cache_storage=*/true);
      actor_->eval();
      const torch::ScalarType float_dtype =
          (rollout_amp_ && device_.is_cuda()) ? torch::kBFloat16
                                             : torch::kFloat32;
      const bool kept_in_place =
          actor_->RefreshInferenceCacheInPlace(float_dtype);
      if (!kept_in_place) {
        graph_buckets_.clear();
        if (device_.is_cuda()) {
          graph_pool_ = at::cuda::graph_pool_handle();
        }
      }
      if (device_.is_cuda()) {
        at::autocast::clear_cache();
      }
      if (eval_stream_.has_value()) {
        eval_stream_->synchronize();
      }
    }
    ResumeWorker();
  }

  void Shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stopped_ && !worker_thread_.joinable()) {
        return;
      }
      stopped_ = true;
      cv_.notify_all();
      idle_cv_.notify_all();
    }
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
  }

  FttEvaluatorStats GetStats() const {
    FttEvaluatorStats stats;
    stats.requests = total_requests_.load(std::memory_order_relaxed);
    stats.batches = total_batches_.load(std::memory_order_relaxed);
    stats.max_batch_size = max_batch_size_seen_.load(std::memory_order_relaxed);
    stats.avg_batch_size =
        stats.batches > 0
            ? static_cast<double>(stats.requests) / static_cast<double>(stats.batches)
            : 0.0;
    return stats;
  }

  const FttConfig& Config() const { return cfg_; }
  torch::Device Device() const { return device_; }

  void SetActiveGroupsPtr(const std::atomic<int>* ptr) {
    active_groups_ptr_ = ptr;
  }

  void AdjustActiveRollouts(int delta) {
    int cur = active_rollouts_.load(std::memory_order_relaxed);
    while (true) {
      const int next = std::max(0, cur + delta);
      if (active_rollouts_.compare_exchange_weak(
              cur, next, std::memory_order_relaxed)) {
        break;
      }
    }
    if (delta < 0) {
      std::lock_guard<std::mutex> lock(mu_);
      cv_.notify_one();
    }
  }

  void NotifyActiveGroupsChanged() {
    std::lock_guard<std::mutex> lock(mu_);
    cv_.notify_one();
  }

 private:
  struct PendingRequest {
    int64_t slot_id = 0;
    const FttStepInput* step = nullptr;
    const dune_semantic::CandidateActionData* cands = nullptr;
    const std::vector<int64_t>* field_indices = nullptr;
    bool reset_slot_before_step = false;
    bool advance_pos = true;
    int64_t copy_from_slot = -1;
    FttEvalResult* result = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    bool completed = false;
  };

  void UpdateMaxBatchSize(uint64_t batch_size) {
    uint64_t prev = max_batch_size_seen_.load(std::memory_order_relaxed);
    while (batch_size > prev &&
           !max_batch_size_seen_.compare_exchange_weak(
               prev, batch_size, std::memory_order_relaxed)) {
    }
  }

  void PauseAndWaitIdle() {
    std::unique_lock<std::mutex> lock(mu_);
    pause_requested_ = true;
    cv_.notify_all();
    idle_cv_.wait(lock, [this]() {
      return stopped_ || (queue_.empty() && !worker_busy_);
    });
  }

  void ResumeWorker() {
    std::lock_guard<std::mutex> lock(mu_);
    pause_requested_ = false;
    cv_.notify_all();
  }

  struct GraphBucket {
    int64_t cap = 0;
    torch::Tensor step_f_dev;
    torch::Tensor step_i_dev;
    torch::Tensor slots_dev;
    torch::Tensor h_out;
    torch::Tensor v_pub_out;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    bool captured = false;
  };

  void ExecuteSubBatch(const std::vector<PendingRequest*>& batch,
                       bool advance_pos,
                       bool allow_graph) {
    if (batch.empty()) {
      return;
    }

    c10::cuda::OptionalCUDAStreamGuard stream_guard;
    if (eval_stream_.has_value()) {
      stream_guard.reset_stream(*eval_stream_);
    }

    reset_slots_buf_.clear();
    copy_src_slots_buf_.clear();
    copy_dst_slots_buf_.clear();
    step_ptrs_.clear();
    cand_ptrs_.clear();
    field_idx_buf_.clear();
    slot_ids_buf_.clear();

    const size_t n = batch.size();
    copy_src_slots_buf_.reserve(n);
    copy_dst_slots_buf_.reserve(n);
    step_ptrs_.reserve(n);
    cand_ptrs_.reserve(n);
    field_idx_buf_.reserve(n);
    slot_ids_buf_.reserve(n);

    for (const PendingRequest* req : batch) {
      if (req->copy_from_slot >= 0) {
        copy_src_slots_buf_.push_back(req->copy_from_slot);
        copy_dst_slots_buf_.push_back(req->slot_id);
      } else if (req->reset_slot_before_step) {
        reset_slots_buf_.push_back(req->slot_id);
      }
      step_ptrs_.push_back(req->step);
      cand_ptrs_.push_back(req->cands);
      field_idx_buf_.push_back(*req->field_indices);
      slot_ids_buf_.push_back(req->slot_id);
    }

    torch::NoGradGuard no_grad;
    if (!reset_slots_buf_.empty()) {
      kv_cache_.ResetSlots(reset_slots_buf_);
    }
    if (!copy_src_slots_buf_.empty()) {
      kv_cache_.CopySlots(copy_src_slots_buf_, copy_dst_slots_buf_);
    }

    const int buf_idx = staging_idx_;
    staging_idx_ ^= 1;

    const int64_t n_i64 = static_cast<int64_t>(n);
    const torch::ScalarType float_dtype =
        (rollout_amp_ && device_.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;
    const bool use_graph =
        allow_graph && advance_pos && enable_cuda_graphs_ && rollout_amp_ &&
        device_.is_cuda() && FttCudaKernelsAvailable() &&
        (cfg_.d_model / cfg_.num_heads) == 64 &&
        static_cast<int64_t>(n) <= 192;

    FttPackedCandidates cands_dev;
    torch::Tensor cand_logits;
    torch::Tensor v_pub;

    if (use_graph) {
      static constexpr int64_t kBuckets[] = {16, 32, 48, 64, 96, 128, 192};
      int64_t cap = 192;
      for (int64_t b : kBuckets) {
        if (b >= static_cast<int64_t>(n)) {
          cap = b;
          break;
        }
      }

      GraphBucket& entry = graph_buckets_[cap];
      if (!entry.captured) {
        entry.cap = cap;
        auto f32_dev =
            torch::TensorOptions().dtype(torch::kFloat32).device(device_);
        auto bf16_dev =
            torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
        auto i64_dev =
            torch::TensorOptions().dtype(torch::kInt64).device(device_);
        entry.step_f_dev =
            torch::zeros({cap, kFttPackedStepFloatStride}, f32_dev);
        entry.step_i_dev =
            torch::zeros({cap, kFttPackedStepIntStride}, i64_dev);
        entry.slots_dev = torch::full({cap}, -1, i64_dev);
        entry.h_out =
            torch::empty({cap, cfg_.num_fields, cfg_.d_model}, bf16_dev);
        entry.v_pub_out = torch::empty({cap}, bf16_dev);

        auto run_trunk = [&]() {
          torch::Tensor step_f_bf16 = entry.step_f_dev.to(torch::kBFloat16);
          FttStepBatch views =
              BuildStepBatchViewsFromRowMajor(step_f_bf16, entry.step_i_dev);
          FttTrunkStepOutput trunk_out = actor_->ForwardStepTrunk(
              views, kv_cache_, entry.slots_dev, /*advance_pos=*/true);
          entry.h_out.copy_(trunk_out.hidden_h);
          entry.v_pub_out.copy_(trunk_out.v_pub);
        };

        for (int w = 0; w < 3; ++w) {
          run_trunk();
        }
        eval_stream_->synchronize();

        entry.graph = std::make_unique<at::cuda::CUDAGraph>();
        entry.graph->capture_begin(graph_pool_,
                                   cudaStreamCaptureModeThreadLocal);
        run_trunk();
        entry.graph->capture_end();
        entry.captured = true;
      }

      auto pin_opts = [&](torch::ScalarType dt) {
        return torch::TensorOptions()
            .dtype(dt)
            .device(torch::kCPU)
            .pinned_memory(true);
      };
      if (!row_f_cpu_[buf_idx].defined() ||
          row_f_cpu_[buf_idx].size(0) < cap) {
        row_f_cpu_[buf_idx] = torch::empty(
            {cap, kFttPackedStepFloatStride}, pin_opts(torch::kFloat32));
      }
      if (!row_i_cpu_[buf_idx].defined() ||
          row_i_cpu_[buf_idx].size(0) < cap) {
        row_i_cpu_[buf_idx] = torch::empty(
            {cap, kFttPackedStepIntStride}, pin_opts(torch::kInt64));
      }
      if (!row_slots_cpu_[buf_idx].defined() ||
          row_slots_cpu_[buf_idx].size(0) < cap) {
        row_slots_cpu_[buf_idx] = torch::empty({cap}, pin_opts(torch::kInt64));
      }

      PackFttStepBatchRowMajorCpu(
          step_ptrs_, row_f_cpu_[buf_idx].data_ptr<float>(),
          row_i_cpu_[buf_idx].data_ptr<int64_t>());
      int64_t* slot_cpu_ptr = row_slots_cpu_[buf_idx].data_ptr<int64_t>();
      std::memcpy(slot_cpu_ptr, slot_ids_buf_.data(), n * sizeof(int64_t));
      for (int64_t i = static_cast<int64_t>(n); i < cap; ++i) {
        slot_cpu_ptr[i] = -1;
      }

      entry.step_f_dev.narrow(0, 0, n_i64).copy_(
          row_f_cpu_[buf_idx].narrow(0, 0, n_i64), /*non_blocking=*/true);
      entry.step_i_dev.narrow(0, 0, n_i64).copy_(
          row_i_cpu_[buf_idx].narrow(0, 0, n_i64), /*non_blocking=*/true);
      entry.slots_dev.copy_(
          row_slots_cpu_[buf_idx].narrow(0, 0, cap), /*non_blocking=*/true);

      cands_dev = PackFttCandidatesToDevice(
          cand_ptrs_, field_idx_buf_, device_, torch::kBFloat16,
          &staging_[buf_idx]);

      entry.graph->replay();

      cand_logits = actor_->ForwardActionHeadStep(
          entry.h_out.narrow(0, 0, n_i64), cands_dev);
      v_pub = entry.v_pub_out.narrow(0, 0, n_i64);
    } else {
      FttStepBatch step_batch_dev = PackFttStepBatchToDevice(
          step_ptrs_, device_, float_dtype, &staging_[buf_idx]);
      cands_dev = PackFttCandidatesToDevice(
          cand_ptrs_, field_idx_buf_, device_, float_dtype,
          &staging_[buf_idx]);

      if (!staging_[buf_idx].slots_i64_cpu.defined() ||
          staging_[buf_idx].slots_i64_cpu.size(0) < n_i64) {
        const int64_t cap_slots = std::max<int64_t>(
            n_i64,
            staging_[buf_idx].slots_i64_cpu.defined()
                ? staging_[buf_idx].slots_i64_cpu.size(0) * 2
                : 64);
        staging_[buf_idx].slots_i64_cpu = torch::empty(
            {cap_slots},
            torch::TensorOptions()
                .dtype(torch::kInt64)
                .device(torch::kCPU)
                .pinned_memory(device_.is_cuda()));
      }
      std::memcpy(staging_[buf_idx].slots_i64_cpu.data_ptr<int64_t>(),
                  slot_ids_buf_.data(), n * sizeof(int64_t));
      torch::Tensor slot_dev =
          staging_[buf_idx].slots_i64_cpu.narrow(0, 0, n_i64).to(
              device_, /*non_blocking=*/device_.is_cuda());

      FttActorStepOutput out = actor_->ForwardStep(
          step_batch_dev, cands_dev, kv_cache_, slot_dev, advance_pos);
      cand_logits = out.cand_logits;
      v_pub = out.v_pub;
    }

    const int64_t num_logits =
        (cand_logits.defined() && cand_logits.numel() > 0)
            ? cand_logits.numel()
            : 0;
    const auto d2h_opts = torch::TensorOptions()
                              .dtype(torch::kFloat32)
                              .device(torch::kCPU)
                              .pinned_memory(device_.is_cuda());
    if (num_logits > 0 && (!d2h_logits_cpu_.defined() ||
                           d2h_logits_cpu_.size(0) < num_logits)) {
      const int64_t cap_logits = std::max<int64_t>(
          num_logits,
          d2h_logits_cpu_.defined() ? d2h_logits_cpu_.size(0) * 2 : 1024);
      d2h_logits_cpu_ = torch::empty({cap_logits}, d2h_opts);
    }
    if (!d2h_values_cpu_.defined() || d2h_values_cpu_.size(0) < n_i64) {
      const int64_t cap_values = std::max<int64_t>(
          n_i64,
          d2h_values_cpu_.defined() ? d2h_values_cpu_.size(0) * 2 : 256);
      d2h_values_cpu_ = torch::empty({cap_values}, d2h_opts);
    }

    if (num_logits > 0) {
      d2h_logits_cpu_.narrow(0, 0, num_logits)
          .copy_(cand_logits.to(torch::kFloat32),
                 /*non_blocking=*/device_.is_cuda());
    }
    d2h_values_cpu_.narrow(0, 0, n_i64)
        .copy_(v_pub.to(torch::kFloat32), /*non_blocking=*/device_.is_cuda());
    if (eval_stream_.has_value()) {
      eval_stream_->synchronize();
    }

    const float* logits_ptr =
        num_logits > 0 ? d2h_logits_cpu_.data_ptr<float>() : nullptr;
    const float* values_ptr = d2h_values_cpu_.data_ptr<float>();

    for (size_t i = 0; i < n; ++i) {
      const int64_t beg = cands_dev.row_offsets[i];
      const int64_t end = cands_dev.row_offsets[i + 1];
      if (end > beg && logits_ptr != nullptr) {
        batch[i]->result->logits.assign(logits_ptr + beg, logits_ptr + end);
      } else {
        batch[i]->result->logits.clear();
      }
      batch[i]->result->value = values_ptr[i];
      batch[i]->result->ok = true;
    }
  }

  void NotifyCompleted(const std::vector<PendingRequest*>& batch, bool ok) {
    for (PendingRequest* req : batch) {
      if (!ok) {
        req->result->ok = false;
      }
      {
        std::lock_guard<std::mutex> req_lock(req->mu);
        req->completed = true;
      }
      req->cv.notify_one();
    }
  }

  void WorkerLoop() {
    c10::cuda::OptionalCUDAStreamGuard worker_stream_guard;
    if (eval_stream_.has_value()) {
      worker_stream_guard.reset_stream(*eval_stream_);
    }

    std::vector<PendingRequest*> batch;
    std::vector<PendingRequest*> adv_true;
    std::vector<PendingRequest*> adv_false;

    while (true) {
      batch.clear();
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() {
          return stopped_ || (!pause_requested_ && !queue_.empty());
        });

        if (stopped_ && queue_.empty()) {
          idle_cv_.notify_all();
          break;
        }

        if (stopped_) {
          while (!queue_.empty()) {
            batch.push_back(queue_.front());
            queue_.pop_front();
          }
          lock.unlock();
          NotifyCompleted(batch, /*ok=*/false);
          std::lock_guard<std::mutex> idle_lock(mu_);
          idle_cv_.notify_all();
          break;
        }

        auto effective_target = [&]() -> size_t {
          int act = active_rollouts_.load(std::memory_order_relaxed);
          if (active_groups_ptr_ != nullptr) {
            const int g = active_groups_ptr_->load(std::memory_order_relaxed);
            if (g > 0) {
              act = (act > 0) ? std::min(act, g) : g;
            }
          }
          return act > 0
                     ? static_cast<size_t>(std::clamp(act, 1, max_batch_size_))
                     : static_cast<size_t>(max_batch_size_);
        };

        if (coalesce_us_ > 0 && queue_.size() < effective_target()) {
          const auto deadline =
              std::chrono::steady_clock::now() +
              std::chrono::microseconds(coalesce_us_);
          cv_.wait_until(lock, deadline, [&]() {
            return stopped_ || pause_requested_ ||
                   queue_.size() >= effective_target();
          });
        }

        if (pause_requested_ && queue_.empty()) {
          idle_cv_.notify_all();
          continue;
        }

        const size_t take =
            std::min<size_t>(queue_.size(), static_cast<size_t>(max_batch_size_));
        batch.reserve(take);
        for (size_t i = 0; i < take; ++i) {
          batch.push_back(queue_.front());
          queue_.pop_front();
        }
        worker_busy_ = true;
      }

      adv_true.clear();
      adv_false.clear();
      for (PendingRequest* req : batch) {
        if (req->advance_pos) {
          adv_true.push_back(req);
        } else {
          adv_false.push_back(req);
        }
      }

      {
        std::lock_guard<std::mutex> exec_lock(exec_mu_);
        if (!adv_true.empty()) {
          ExecuteSubBatch(adv_true, /*advance_pos=*/true, /*allow_graph=*/true);
          total_batches_.fetch_add(1, std::memory_order_relaxed);
          UpdateMaxBatchSize(adv_true.size());
        }
        if (!adv_false.empty()) {
          ExecuteSubBatch(adv_false, /*advance_pos=*/false, /*allow_graph=*/true);
          total_batches_.fetch_add(1, std::memory_order_relaxed);
          UpdateMaxBatchSize(adv_false.size());
        }
      }
      total_requests_.fetch_add(batch.size(), std::memory_order_relaxed);

      NotifyCompleted(batch, /*ok=*/true);

      {
        std::lock_guard<std::mutex> lock(mu_);
        worker_busy_ = false;
        if (queue_.empty()) {
          idle_cv_.notify_all();
        }
      }
    }
    if (device_.is_cuda()) {
      at::autocast::clear_cache();
    }
  }

  std::shared_ptr<DuneFttActorImpl> actor_;
  FttConfig cfg_;
  torch::Device device_;
  int max_slots_ = 1;
  int max_batch_size_ = 32;
  int timeout_ms_ = 2;
  int coalesce_us_ = 250;
  bool rollout_amp_ = true;
  bool allow_tf32_ = true;
  bool enable_cuda_graphs_ = true;

  c10::optional<c10::cuda::CUDAStream> eval_stream_;
  at::cuda::MempoolId_t graph_pool_{0, 0};
  std::unordered_map<int64_t, GraphBucket> graph_buckets_;

  FttKvCache kv_cache_;

  // Worker-owned double-buffered per-evaluator staging buffers (guarded by exec_mu_).
  FttStagingBuffers staging_[2];
  int staging_idx_ = 0;
  torch::Tensor row_f_cpu_[2];
  torch::Tensor row_i_cpu_[2];
  torch::Tensor row_slots_cpu_[2];
  torch::Tensor d2h_logits_cpu_;
  torch::Tensor d2h_values_cpu_;
  std::vector<const FttStepInput*> step_ptrs_;
  std::vector<const dune_semantic::CandidateActionData*> cand_ptrs_;
  std::vector<std::vector<int64_t>> field_idx_buf_;
  std::vector<int64_t> slot_ids_buf_;
  std::vector<int64_t> reset_slots_buf_;
  std::vector<int64_t> copy_src_slots_buf_;
  std::vector<int64_t> copy_dst_slots_buf_;

  std::mutex control_mu_;
  std::mutex exec_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::deque<PendingRequest*> queue_;
  bool stopped_ = false;
  bool pause_requested_ = false;
  bool worker_busy_ = false;
  std::thread worker_thread_;

  std::atomic<int> active_rollouts_{0};
  const std::atomic<int>* active_groups_ptr_ = nullptr;
  std::atomic<uint64_t> total_requests_{0};
  std::atomic<uint64_t> total_batches_{0};
  std::atomic<uint64_t> max_batch_size_seen_{0};
};

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_EVALUATOR_H_
