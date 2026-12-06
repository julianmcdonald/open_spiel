#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_EVALUATOR_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_EVALUATOR_H_

#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAGraph.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winterference-size"
#endif
#include <c10/cuda/CUDAEvent.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#pragma GCC diagnostic pop
#endif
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
                          bool enable_cuda_graphs = true,
                          bool use_fp8_infer = false)
      : actor_(std::move(actor)),
        cfg_(cfg),
        device_(device),
        max_slots_(std::max(1, max_slots)),
        max_batch_size_(std::max(1, max_batch_size)),
        timeout_ms_(std::max(0, timeout_ms)),
        rollout_amp_(rollout_amp),
        allow_tf32_(allow_tf32),
        enable_cuda_graphs_(enable_cuda_graphs),
        use_fp8_infer_(use_fp8_infer) {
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
      actor_->ConvertWeightsForInference(torch::kBFloat16, use_fp8_infer_);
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
    InFlightBatch flight;
    LaunchSubBatch(single, advance_pos, /*allow_graph=*/false, /*buf_idx=*/0,
                   sync_staging_, sync_row_f_cpu_, sync_row_i_cpu_,
                   sync_row_slots_cpu_, sync_d2h_logits_cpu_,
                   sync_d2h_values_cpu_, /*event_opt=*/nullptr, &flight);
    FinishSubBatch(flight, /*event_opt=*/nullptr, sync_d2h_logits_cpu_,
                   sync_d2h_values_cpu_, /*notify=*/false);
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
      const bool kept_in_place = actor_->RefreshInferenceCacheInPlace(
          float_dtype, use_fp8_infer_ && rollout_amp_ && device_.is_cuda());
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
  torch::ScalarType FloatDtype() const {
    return (rollout_amp_ && device_.is_cuda()) ? torch::kBFloat16
                                               : torch::kFloat32;
  }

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
      return stopped_ || !worker_busy_;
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

  struct InFlightBatch {
    std::vector<PendingRequest*> requests;
    std::vector<int64_t> row_offsets;
    int64_t num_logits = 0;
    int64_t num_rows = 0;
    int buf_idx = 0;
    bool active = false;
  };

  void LaunchSubBatch(const std::vector<PendingRequest*>& batch,
                      bool advance_pos,
                      bool allow_graph,
                      int buf_idx,
                      FttStagingBuffers& staging_buf,
                      torch::Tensor& row_f_cpu,
                      torch::Tensor& row_i_cpu,
                      torch::Tensor& row_slots_cpu,
                      torch::Tensor& d2h_logits_cpu,
                      torch::Tensor& d2h_values_cpu,
                      c10::cuda::CUDAEvent* event_opt,
                      InFlightBatch* out_flight) {
    if (batch.empty()) {
      out_flight->active = false;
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
      if (!row_f_cpu.defined() || row_f_cpu.size(0) < cap) {
        row_f_cpu = torch::empty(
            {cap, kFttPackedStepFloatStride}, pin_opts(torch::kFloat32));
      }
      if (!row_i_cpu.defined() || row_i_cpu.size(0) < cap) {
        row_i_cpu = torch::empty(
            {cap, kFttPackedStepIntStride}, pin_opts(torch::kInt64));
      }
      if (!row_slots_cpu.defined() || row_slots_cpu.size(0) < cap) {
        row_slots_cpu = torch::empty({cap}, pin_opts(torch::kInt64));
      }

      PackFttStepBatchRowMajorCpu(
          step_ptrs_, row_f_cpu.data_ptr<float>(),
          row_i_cpu.data_ptr<int64_t>());
      int64_t* slot_cpu_ptr = row_slots_cpu.data_ptr<int64_t>();
      std::memcpy(slot_cpu_ptr, slot_ids_buf_.data(), n * sizeof(int64_t));
      for (int64_t i = static_cast<int64_t>(n); i < cap; ++i) {
        slot_cpu_ptr[i] = -1;
      }

      entry.step_f_dev.narrow(0, 0, n_i64).copy_(
          row_f_cpu.narrow(0, 0, n_i64), /*non_blocking=*/true);
      entry.step_i_dev.narrow(0, 0, n_i64).copy_(
          row_i_cpu.narrow(0, 0, n_i64), /*non_blocking=*/true);
      entry.slots_dev.copy_(
          row_slots_cpu.narrow(0, 0, cap), /*non_blocking=*/true);

      cands_dev = PackFttCandidatesToDevice(
          cand_ptrs_, field_idx_buf_, device_, torch::kBFloat16,
          &staging_buf);

      entry.graph->replay();

      cand_logits = actor_->ForwardActionHeadStep(
          entry.h_out.narrow(0, 0, n_i64), cands_dev);
      v_pub = entry.v_pub_out.narrow(0, 0, n_i64);
    } else {
      FttStepBatch step_batch_dev = PackFttStepBatchToDevice(
          step_ptrs_, device_, float_dtype, &staging_buf);
      cands_dev = PackFttCandidatesToDevice(
          cand_ptrs_, field_idx_buf_, device_, float_dtype,
          &staging_buf);

      if (!staging_buf.slots_i64_cpu.defined() ||
          staging_buf.slots_i64_cpu.size(0) < n_i64) {
        const int64_t cap_slots = std::max<int64_t>(
            n_i64,
            staging_buf.slots_i64_cpu.defined()
                ? staging_buf.slots_i64_cpu.size(0) * 2
                : 64);
        staging_buf.slots_i64_cpu = torch::empty(
            {cap_slots},
            torch::TensorOptions()
                .dtype(torch::kInt64)
                .device(torch::kCPU)
                .pinned_memory(device_.is_cuda()));
      }
      std::memcpy(staging_buf.slots_i64_cpu.data_ptr<int64_t>(),
                  slot_ids_buf_.data(), n * sizeof(int64_t));
      torch::Tensor slot_dev =
          staging_buf.slots_i64_cpu.narrow(0, 0, n_i64).to(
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
    if (num_logits > 0 && (!d2h_logits_cpu.defined() ||
                           d2h_logits_cpu.size(0) < num_logits)) {
      const int64_t cap_logits = std::max<int64_t>(
          num_logits,
          d2h_logits_cpu.defined() ? d2h_logits_cpu.size(0) * 2 : 1024);
      d2h_logits_cpu = torch::empty({cap_logits}, d2h_opts);
    }
    if (!d2h_values_cpu.defined() || d2h_values_cpu.size(0) < n_i64) {
      const int64_t cap_values = std::max<int64_t>(
          n_i64,
          d2h_values_cpu.defined() ? d2h_values_cpu.size(0) * 2 : 256);
      d2h_values_cpu = torch::empty({cap_values}, d2h_opts);
    }

    if (num_logits > 0) {
      torch::Tensor logits_f32 =
          (cand_logits.scalar_type() == torch::kFloat32)
              ? cand_logits
              : cand_logits.to(torch::kFloat32);
      d2h_logits_cpu.narrow(0, 0, num_logits)
          .copy_(logits_f32, /*non_blocking=*/device_.is_cuda());
    }
    torch::Tensor values_f32 =
        (v_pub.scalar_type() == torch::kFloat32)
            ? v_pub
            : v_pub.to(torch::kFloat32);
    d2h_values_cpu.narrow(0, 0, n_i64)
        .copy_(values_f32, /*non_blocking=*/device_.is_cuda());
    if (device_.is_cuda() && eval_stream_.has_value()) {
      if (event_opt != nullptr) {
        event_opt->record(*eval_stream_);
      } else {
        eval_stream_->synchronize();
      }
    }

    out_flight->requests = batch;
    out_flight->row_offsets = std::move(cands_dev.row_offsets);
    out_flight->num_logits = num_logits;
    out_flight->num_rows = n_i64;
    out_flight->buf_idx = buf_idx;
    out_flight->active = true;
  }

  void FinishSubBatch(InFlightBatch& flight,
                      c10::cuda::CUDAEvent* event_opt,
                      const torch::Tensor& d2h_logits_cpu,
                      const torch::Tensor& d2h_values_cpu,
                      bool notify = true) {
    if (!flight.active) {
      return;
    }
    if (device_.is_cuda() && event_opt != nullptr) {
      event_opt->synchronize();
    } else if (eval_stream_.has_value()) {
      eval_stream_->synchronize();
    }

    const float* logits_ptr =
        flight.num_logits > 0 ? d2h_logits_cpu.data_ptr<float>() : nullptr;
    const float* values_ptr = d2h_values_cpu.data_ptr<float>();

    const size_t n = flight.requests.size();
    for (size_t i = 0; i < n; ++i) {
      const int64_t beg = flight.row_offsets[i];
      const int64_t end = flight.row_offsets[i + 1];
      if (end > beg && logits_ptr != nullptr) {
        flight.requests[i]->result->logits.assign(logits_ptr + beg,
                                                  logits_ptr + end);
      } else {
        flight.requests[i]->result->logits.clear();
      }
      flight.requests[i]->result->value = values_ptr[i];
      flight.requests[i]->result->ok = true;
    }
    total_requests_.fetch_add(n, std::memory_order_relaxed);
    if (notify) {
      NotifyCompleted(flight.requests, /*ok=*/true);
    }
    flight.requests.clear();
    flight.row_offsets.clear();
    flight.active = false;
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
    InFlightBatch flights[2];
    int cur_buf = 0;
    std::unique_lock<std::mutex> exec_lock(exec_mu_, std::defer_lock);

    auto launch_flight = [&](const std::vector<PendingRequest*>& sub,
                             bool advance_pos, int idx) {
      c10::cuda::CUDAEvent* ev =
          device_.is_cuda() ? &batch_events_[idx] : nullptr;
      LaunchSubBatch(sub, advance_pos, /*allow_graph=*/true, idx, staging_[idx],
                     row_f_cpu_[idx], row_i_cpu_[idx], row_slots_cpu_[idx],
                     d2h_logits_cpu_[idx], d2h_values_cpu_[idx], ev,
                     &flights[idx]);
      total_batches_.fetch_add(1, std::memory_order_relaxed);
      UpdateMaxBatchSize(sub.size());
    };
    auto finish_flight = [&](int idx) {
      c10::cuda::CUDAEvent* ev =
          device_.is_cuda() ? &batch_events_[idx] : nullptr;
      FinishSubBatch(flights[idx], ev, d2h_logits_cpu_[idx],
                     d2h_values_cpu_[idx], /*notify=*/true);
    };
    auto split_batch = [&]() {
      adv_true.clear();
      adv_false.clear();
      for (PendingRequest* req : batch) {
        if (req->advance_pos) {
          adv_true.push_back(req);
        } else {
          adv_false.push_back(req);
        }
      }
    };
    auto effective_target = [&]() -> size_t {
      int act = active_rollouts_.load(std::memory_order_relaxed);
      if (active_groups_ptr_ != nullptr) {
        const int g = active_groups_ptr_->load(std::memory_order_relaxed);
        if (g > 0) {
          act = (act > 0) ? std::min(act, g) : g;
        }
      }
      return act > 0 ? static_cast<size_t>(
                           std::clamp(act, 1, max_batch_size_))
                     : static_cast<size_t>(max_batch_size_);
    };

    while (true) {
      const int prev_buf = cur_buf ^ 1;
      batch.clear();

      if (!flights[prev_buf].active) {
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

          if (coalesce_us_ > 0 && queue_.size() < effective_target()) {
            const auto deadline =
                std::chrono::steady_clock::now() +
                std::chrono::microseconds(coalesce_us_);
            cv_.wait_until(lock, deadline, [&]() {
              return stopped_ || pause_requested_ ||
                     queue_.size() >= effective_target();
            });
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

          if (pause_requested_) {
            idle_cv_.notify_all();
            continue;
          }

          const size_t take = std::min<size_t>(
              queue_.size(), static_cast<size_t>(max_batch_size_));
          batch.reserve(take);
          for (size_t i = 0; i < take; ++i) {
            batch.push_back(queue_.front());
            queue_.pop_front();
          }
          worker_busy_ = true;
        }

        split_batch();
        exec_lock.lock();
        if (!adv_true.empty() && adv_false.empty()) {
          launch_flight(adv_true, /*advance_pos=*/true, cur_buf);
          cur_buf ^= 1;
        } else {
          if (!adv_true.empty()) {
            launch_flight(adv_true, /*advance_pos=*/true, cur_buf);
            finish_flight(cur_buf);
          }
          if (!adv_false.empty()) {
            launch_flight(adv_false, /*advance_pos=*/false, cur_buf);
            finish_flight(cur_buf);
          }
          exec_lock.unlock();
          std::lock_guard<std::mutex> lock(mu_);
          worker_busy_ = false;
          if (pause_requested_ || queue_.empty()) {
            idle_cv_.notify_all();
          }
        }
      } else {
        bool have_next = false;
        {
          std::lock_guard<std::mutex> lock(mu_);
          if (!stopped_ && !pause_requested_ &&
              queue_.size() >= effective_target()) {
            const size_t take = std::min<size_t>(
                queue_.size(), static_cast<size_t>(max_batch_size_));
            batch.reserve(take);
            for (size_t i = 0; i < take; ++i) {
              batch.push_back(queue_.front());
              queue_.pop_front();
            }
            have_next = true;
          }
        }

        if (!have_next) {
          finish_flight(prev_buf);
          exec_lock.unlock();
          std::lock_guard<std::mutex> lock(mu_);
          worker_busy_ = false;
          if (pause_requested_ || queue_.empty()) {
            idle_cv_.notify_all();
          }
        } else {
          split_batch();
          if (!adv_true.empty()) {
            launch_flight(adv_true, /*advance_pos=*/true, cur_buf);
          }
          finish_flight(prev_buf);
          if (adv_false.empty()) {
            cur_buf ^= 1;
          } else {
            launch_flight(adv_false, /*advance_pos=*/false, prev_buf);
            finish_flight(prev_buf);
            if (flights[cur_buf].active) {
              finish_flight(cur_buf);
            }
            exec_lock.unlock();
            std::lock_guard<std::mutex> lock(mu_);
            worker_busy_ = false;
            if (pause_requested_ || queue_.empty()) {
              idle_cv_.notify_all();
            }
          }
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
  bool use_fp8_infer_ = false;

  c10::optional<c10::cuda::CUDAStream> eval_stream_;
  at::cuda::MempoolId_t graph_pool_{0, 0};
  std::unordered_map<int64_t, GraphBucket> graph_buckets_;

  FttKvCache kv_cache_;

  // Worker-owned double-buffered per-evaluator staging buffers (guarded by exec_mu_).
  FttStagingBuffers staging_[2];
  torch::Tensor row_f_cpu_[2];
  torch::Tensor row_i_cpu_[2];
  torch::Tensor row_slots_cpu_[2];
  torch::Tensor d2h_logits_cpu_[2];
  torch::Tensor d2h_values_cpu_[2];
  c10::cuda::CUDAEvent batch_events_[2];

  // Separate buffers for EvaluateStepSync (guarded by control_mu_ + exec_mu_).
  FttStagingBuffers sync_staging_;
  torch::Tensor sync_row_f_cpu_;
  torch::Tensor sync_row_i_cpu_;
  torch::Tensor sync_row_slots_cpu_;
  torch::Tensor sync_d2h_logits_cpu_;
  torch::Tensor sync_d2h_values_cpu_;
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
