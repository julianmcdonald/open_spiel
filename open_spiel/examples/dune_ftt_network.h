#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_H_

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_fields.h"
#include "open_spiel/utils/json.h"

namespace open_spiel {
namespace dune_ftt {

inline constexpr int64_t kFttFutureReadoutDim = 5;
inline constexpr int64_t kFttOpponentBeliefDim =
    kFttNumCardIds + kFttNumIntrigueIds;  // 126 hand-vs-deck + 62 intrigue = 188

struct FttConfig {
  int64_t d_model = 256;
  int64_t num_layers = 6;
  int64_t num_heads = 4;
  int64_t ffn_mult = 2;
  int64_t entity_embed_dim = 64;
  int64_t temporal_window = 32;  // <= 1 disables temporal attention
  int64_t num_fields = kFttNumFields;
  int64_t action_space = kFttActionSpace;
  float logit_cap = 10.0f;
  bool use_privileged_critic = true;
  bool enable_q_head = true;
  int64_t max_rope_len = 512;
  int64_t categorical_value_bins = 0;  // 0 = legacy scalar tanh(value_out), >=2 = HL-Gauss
  float categorical_value_min = -1.0f;
  float categorical_value_max = 1.0f;
  int64_t future_readout_dim = 0;  // 0 = disabled, 5 = public future-readout aux head
  int64_t opponent_belief_dim = 0;  // 0 = disabled, 188 = per-opponent private hand+intrigue head
  std::string schema_version = "dune_ftt_v1";
};

struct RmsNormImpl : torch::nn::Module {
  torch::Tensor weight;
  double eps_ = 1e-6;

  explicit RmsNormImpl(int64_t dim, double eps = 1e-6);
  torch::Tensor forward(const torch::Tensor& x);
};
TORCH_MODULE(RmsNorm);

struct RotaryEmbeddingImpl : torch::nn::Module {
  int64_t head_dim_ = 0;
  int64_t max_rope_len_ = 512;
  torch::Tensor cos_cached;
  torch::Tensor sin_cached;

  RotaryEmbeddingImpl(int64_t head_dim, int64_t max_rope_len = 512,
                      double base = 10000.0);

  // x: [N, H, L, head_dim], positions: [N, L] or [1, L] (or [N]/[L] for L=1/1D)
  torch::Tensor Apply(const torch::Tensor& x,
                      const torch::Tensor& positions) const;
};
TORCH_MODULE(RotaryEmbedding);

struct FttFp8WeightCache {
  torch::Tensor w_fp8_nk_;
  torch::Tensor w_fp8_t_;
  torch::Tensor w_scale_;
  bool ready_ = false;

  void Prepare(const torch::Tensor& w_2d);
  bool RefreshInPlace(const torch::Tensor& w_2d);
  void Invalidate();
  torch::Tensor Forward(const torch::Tensor& x,
                        const torch::Tensor& bf16_w) const;
};

struct SwiGluFfnImpl : torch::nn::Module {
  torch::nn::Linear w_gate{nullptr};
  torch::nn::Linear w_up{nullptr};
  torch::nn::Linear w_down{nullptr};

  // Non-registered inference cache (does not affect checkpoint state).
  torch::Tensor cached_gate_up_w_;
  torch::Tensor cached_down_w_;
  FttFp8WeightCache cached_gate_up_fp8_;
  FttFp8WeightCache cached_down_fp8_;
  bool infer_cache_use_fp8_ = false;
  bool infer_cache_valid_ = false;

  SwiGluFfnImpl(int64_t d_model, int64_t ffn_dim);
  void PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8 = false);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                    bool use_fp8 = false);
  void InvalidateInferenceCache();
  torch::Tensor forward(const torch::Tensor& x);
};
TORCH_MODULE(SwiGluFfn);

struct FttFusedSwiGluFn : public torch::autograd::Function<FttFusedSwiGluFn> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                               const torch::Tensor& gu);
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs);
};

struct FttFusedTempQkvPermuteRopeFn
    : public torch::autograd::Function<FttFusedTempQkvPermuteRopeFn> {
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, const torch::Tensor& qkv,
      const torch::Tensor& cos_bf, const torch::Tensor& sin_bf, int64_t B,
      int64_t T, int64_t F, int64_t H, int64_t head_dim);
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs);
};

struct FttKvCache {
  std::vector<torch::Tensor> k_cache;  // each [batch_slots, F, H, W, head_dim]
  std::vector<torch::Tensor> v_cache;  // each [batch_slots, F, H, W, head_dim]
  std::vector<torch::Tensor> k_scale;  // each [batch_slots, F, H, W] BF16 (int8 KV mode)
  std::vector<torch::Tensor> v_scale;  // each [batch_slots, F, H, W] BF16 (int8 KV mode)
  torch::Tensor step_pos;              // [batch_slots] int64
  torch::Tensor valid_len;             // [batch_slots] int64
  int64_t batch_slots_ = 0;
  int64_t num_layers_ = 0;
  int64_t temporal_window_ = 0;
  bool is_int8_kv_ = false;

  void Allocate(int64_t batch_slots, const FttConfig& cfg, torch::Device device,
                torch::ScalarType dtype = torch::kFloat32,
                bool use_int8_kv = false);
  void ResetSlots(const std::vector<int64_t>& slots);
  void CopySlots(const std::vector<int64_t>& src_slots,
                 const std::vector<int64_t>& dst_slots);
  void ResetAll();
};

struct FttStepCacheMeta {
  torch::Tensor slots;
  torch::Tensor pos;
  torch::Tensor write_idx;
  torch::Tensor new_valid;
  torch::Tensor pos_bf;
  torch::Tensor mask_bf;
};

struct FttSeqAttnMeta {
  torch::Tensor cos_bf;   // [B*F, 1, T, head_dim] in h.scalar_type()
  torch::Tensor sin_bf;   // [B*F, 1, T, head_dim] in h.scalar_type()
  torch::Tensor mask_bf;  // [B*F, 1, T, T] bool
};

struct TemporalCausalAttentionImpl : torch::nn::Module {
  int64_t d_model_ = 0;
  int64_t num_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t temporal_window_ = 32;

  torch::nn::Linear q_proj{nullptr};
  torch::nn::Linear k_proj{nullptr};
  torch::nn::Linear v_proj{nullptr};
  torch::nn::Linear o_proj{nullptr};
  RotaryEmbedding rope{nullptr};
  torch::Tensor cached_slot_arange_;

  // Non-registered inference cache (does not affect checkpoint state).
  torch::Tensor cached_qkv_w_;
  torch::Tensor cached_o_w_;
  FttFp8WeightCache cached_qkv_fp8_;
  FttFp8WeightCache cached_o_fp8_;
  torch::Tensor cached_cos_f32_;
  torch::Tensor cached_sin_f32_;
  bool infer_cache_use_fp8_ = false;
  bool infer_cache_valid_ = false;

  TemporalCausalAttentionImpl(int64_t d_model, int64_t num_heads,
                              int64_t temporal_window,
                              int64_t max_rope_len = 512);

  void PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8 = false);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                    bool use_fp8 = false);
  void InvalidateInferenceCache();

  // x: [B, T, F, D], episode_ids: [B, T] int64 -> [B, T, F, D]
  torch::Tensor ForwardSequence(const torch::Tensor& x,
                                const torch::Tensor& episode_ids,
                                const FttSeqAttnMeta* seq_meta_opt = nullptr);

  // x: [B_sub, F, D], slot_indices: [B_sub] int64 -> [B_sub, F, D]
  torch::Tensor ForwardStep(const torch::Tensor& x, int64_t layer_idx,
                            FttKvCache& cache,
                            const torch::Tensor& slot_indices,
                            bool advance_pos = true,
                            const FttStepCacheMeta* meta_opt = nullptr);

  static torch::Tensor ComputeEpisodePositions(const torch::Tensor& episode_ids);
};
TORCH_MODULE(TemporalCausalAttention);

struct CrossFieldAttentionImpl : torch::nn::Module {
  int64_t d_model_ = 0;
  int64_t num_heads_ = 0;
  int64_t head_dim_ = 0;

  torch::nn::Linear q_proj{nullptr};
  torch::nn::Linear k_proj{nullptr};
  torch::nn::Linear v_proj{nullptr};
  torch::nn::Linear o_proj{nullptr};

  // Non-registered inference cache (does not affect checkpoint state).
  torch::Tensor cached_qkv_w_;
  torch::Tensor cached_o_w_;
  FttFp8WeightCache cached_qkv_fp8_;
  FttFp8WeightCache cached_o_fp8_;
  bool infer_cache_use_fp8_ = false;
  bool infer_cache_valid_ = false;

  CrossFieldAttentionImpl(int64_t d_model, int64_t num_heads);
  void PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8 = false);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                    bool use_fp8 = false);
  void InvalidateInferenceCache();

  // x: [N, F, D] -> [N, F, D]
  torch::Tensor forward(const torch::Tensor& x);
};
TORCH_MODULE(CrossFieldAttention);

struct FttBlockImpl : torch::nn::Module {
  bool has_temporal_ = true;

  RmsNorm norm1{nullptr};
  TemporalCausalAttention temporal_attn{nullptr};
  RmsNorm norm2{nullptr};
  CrossFieldAttention field_attn{nullptr};
  RmsNorm norm3{nullptr};
  SwiGluFfn ffn{nullptr};

  explicit FttBlockImpl(const FttConfig& cfg);

  void PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8 = false);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                    bool use_fp8 = false);
  void InvalidateInferenceCache();

  torch::Tensor ForwardSequence(const torch::Tensor& x,
                                const torch::Tensor& episode_ids,
                                const FttSeqAttnMeta* seq_meta_opt = nullptr);
  torch::Tensor ForwardStep(const torch::Tensor& x, int64_t layer_idx,
                            FttKvCache& cache,
                            const torch::Tensor& slot_indices,
                            bool advance_pos = true,
                            const FttStepCacheMeta* meta_opt = nullptr);
  torch::Tensor ForwardSpatialOnly(const torch::Tensor& x);
};
TORCH_MODULE(FttBlock);

struct DuneFttFieldEncoderImpl : torch::nn::Module {
  FttConfig cfg_;
  bool is_critic_ = false;

  // Entity embeddings
  torch::nn::Embedding card_emb{nullptr};
  torch::nn::Embedding intrigue_emb{nullptr};
  torch::nn::Embedding tech_emb{nullptr};
  torch::nn::Embedding space_emb{nullptr};
  torch::nn::Embedding conflict_emb{nullptr};
  torch::nn::Embedding leader_emb{nullptr};

  // Static content-table buffers
  torch::Tensor card_content_table;
  torch::Tensor intrigue_content_table;
  torch::Tensor tech_content_table;
  torch::Tensor space_content_table;
  torch::Tensor conflict_content_table;

  // Content projections
  torch::nn::Linear card_content_proj{nullptr};
  torch::nn::Linear intrigue_content_proj{nullptr};
  torch::nn::Linear tech_content_proj{nullptr};
  torch::nn::Linear space_content_proj{nullptr};
  torch::nn::Linear conflict_content_proj{nullptr};

  // Per-field-group encoders -> d_model
  torch::nn::Linear self_player_proj{nullptr};
  torch::nn::Linear opp_player_proj{nullptr};
  torch::nn::Linear space_proj{nullptr};
  torch::nn::Linear market_proj{nullptr};
  torch::nn::Linear reserve_proj{nullptr};
  torch::nn::Linear tleilaxu_proj{nullptr};
  torch::nn::Linear tech_proj{nullptr};
  torch::nn::Linear faction_proj{nullptr};
  torch::nn::Linear conflict_proj{nullptr};
  torch::nn::Linear hand_proj{nullptr};
  torch::nn::Linear intrigue_proj{nullptr};
  torch::nn::Linear global_proj{nullptr};

  // Privileged critic overlays (only registered when is_critic_ == true)
  torch::nn::Linear priv_player_proj{nullptr};
  torch::nn::Linear priv_faction_proj{nullptr};

  // Learnable field positional embedding [57, d_model]
  torch::Tensor field_pos_emb;

  // Non-registered inference cache (does not affect checkpoint state).
  torch::Tensor cached_card_repr_;
  torch::Tensor cached_card_repr_126_;
  torch::Tensor cached_intr_repr_;
  torch::Tensor cached_intr_repr_62_;
  torch::Tensor cached_tech_repr_;
  torch::Tensor cached_tech_repr_18_;
  torch::Tensor cached_space_repr_;
  torch::Tensor cached_space_scalar_w_;
  torch::Tensor cached_space_const_bias_;
  torch::Tensor cached_conflict_repr_;
  torch::Tensor cached_field_pos_emb_;
  bool infer_cache_valid_ = false;

  DuneFttFieldEncoderImpl(const FttConfig& cfg, bool is_critic = false);

  void PrepareInferenceCache(torch::ScalarType dtype);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype);
  void InvalidateInferenceCache();

  // Returns [N, 57, d_model]
  torch::Tensor forward(const FttStepBatch& batch,
                        const FttPrivilegedBatch* priv_opt = nullptr);
};
TORCH_MODULE(DuneFttFieldEncoder);

struct DuneFttActionHeadImpl : torch::nn::Module {
  int64_t d_model_ = 256;
  int64_t num_fields_ = kFttNumFields;
  int64_t action_space_ = kFttActionSpace;

  torch::nn::Embedding action_emb{nullptr};
  torch::nn::Embedding card_emb_cand{nullptr};
  torch::nn::Embedding space_emb_cand{nullptr};
  torch::nn::Linear sem_proj{nullptr};

  RmsNorm norm{nullptr};
  torch::nn::Linear fc1{nullptr};
  torch::nn::Linear out_proj{nullptr};

  explicit DuneFttActionHeadImpl(const FttConfig& cfg);

  // h: [N, F, D] -> raw logits [M]
  torch::Tensor forward(const torch::Tensor& h,
                        const FttPackedCandidates& cands);
};
TORCH_MODULE(DuneFttActionHead);

// Legal-centers candidate logits per row_idx and optionally applies tanh soft-cap.
torch::Tensor CenterAndCapPackedLogits(const torch::Tensor& raw_logits,
                                       const torch::Tensor& row_idx,
                                       int64_t num_rows,
                                       float logit_cap);

struct FttActorSequenceOutput {
  torch::Tensor cand_logits;       // [M]
  torch::Tensor v_pub;             // [B, T]
  torch::Tensor hidden_h;          // [B*T, F, D]
  torch::Tensor v_pub_cat_logits;  // [B, T, num_bins] when categorical; undefined when 0
  torch::Tensor future_readout;    // [B, T, future_readout_dim] when enabled; undefined when 0
  torch::Tensor opponent_belief_logits;  // [B, T, 3, opponent_belief_dim] when enabled; undefined when 0
};

struct FttTrunkStepOutput {
  torch::Tensor hidden_h;  // [B_sub, F, D]
  torch::Tensor v_pub;     // [B_sub]
};

struct FttActorStepOutput {
  torch::Tensor cand_logits;  // [M]
  torch::Tensor v_pub;        // [B_sub]
  torch::Tensor hidden_h;     // [B_sub, F, D]
};

struct DuneFttActorImpl : torch::nn::Module {
  FttConfig cfg_;
  DuneFttFieldEncoder encoder{nullptr};
  torch::nn::ModuleList blocks{nullptr};
  RmsNorm final_norm{nullptr};
  torch::nn::Linear value_fc1{nullptr};
  torch::nn::Linear value_out{nullptr};
  torch::nn::Linear cat_value_out{nullptr};
  torch::Tensor cat_value_centers;
  torch::nn::Linear future_readout_out{nullptr};
  DuneFttActionHead action_head{nullptr};
  torch::nn::Linear opponent_belief_out{nullptr};
  torch::Tensor cached_slot_arange_;

  explicit DuneFttActorImpl(const FttConfig& cfg = {});

  bool HasCategoricalValueHead() const {
    return cfg_.categorical_value_bins >= 2;
  }

  bool HasFutureReadoutHead() const { return cfg_.future_readout_dim > 0; }

  bool HasOpponentBeliefHead() const { return cfg_.opponent_belief_dim > 0; }

  torch::Tensor ForwardOpponentBeliefFromHidden(const torch::Tensor& hidden_h);

  void PrepareInferenceCache(torch::ScalarType dtype, bool use_fp8 = false);
  bool RefreshInferenceCacheInPlace(torch::ScalarType dtype,
                                    bool use_fp8 = false);
  void InvalidateInferenceCache();
  void ConvertWeightsForInference(torch::ScalarType dtype,
                                  bool use_fp8 = false);

  FttActorSequenceOutput ForwardSequence(int64_t B, int64_t T,
                                         const FttStepBatch& batch,
                                         const FttPackedCandidates& cands,
                                         const torch::Tensor& episode_ids);

  FttTrunkStepOutput ForwardStepTrunk(const FttStepBatch& batch,
                                      FttKvCache& cache,
                                      const torch::Tensor& slot_indices,
                                      bool advance_pos = true);

  torch::Tensor ForwardActionHeadStep(const torch::Tensor& hidden_h,
                                      const FttPackedCandidates& cands);

  FttActorStepOutput ForwardStep(const FttStepBatch& batch,
                                 const FttPackedCandidates& cands,
                                 FttKvCache& cache,
                                 const torch::Tensor& slot_indices,
                                 bool advance_pos = true);

  void CopyParametersFrom(const DuneFttActorImpl& src,
                          bool keep_cache_storage = false);
  void UpdateEmaFrom(const DuneFttActorImpl& src, double decay);
};
TORCH_MODULE(DuneFttActor);

struct FttCriticOutput {
  torch::Tensor v_priv;  // [N]
  torch::Tensor q_priv;  // [M] (undefined when !enable_q_head or cands_opt == nullptr)
};

struct DuneFttPrivilegedCriticImpl : torch::nn::Module {
  FttConfig cfg_;
  DuneFttFieldEncoder encoder{nullptr};
  torch::nn::ModuleList blocks{nullptr};
  RmsNorm final_norm{nullptr};
  torch::nn::Linear value_fc1{nullptr};
  torch::nn::Linear value_out{nullptr};
  DuneFttActionHead q_head{nullptr};

  explicit DuneFttPrivilegedCriticImpl(const FttConfig& cfg = {});

  FttCriticOutput Forward(const FttStepBatch& pub_batch,
                          const FttPrivilegedBatch& priv_batch,
                          const FttPackedCandidates* cands_opt = nullptr);
};
TORCH_MODULE(DuneFttPrivilegedCritic);

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToCategoricalValue(
    const DuneFttActorImpl& src,
    int64_t num_bins,
    float vmin,
    float vmax,
    double init_sigma = 0.25,
    torch::Device device = torch::kCPU);

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToFutureReadout(
    const DuneFttActorImpl& src,
    int64_t future_readout_dim,
    torch::Device device = torch::kCPU);

std::shared_ptr<DuneFttActorImpl> ConvertFttActorToOpponentBelief(
    const DuneFttActorImpl& src,
    int64_t opponent_belief_dim,
    torch::Device device = torch::kCPU);

std::vector<int64_t> ComputeExpandedNewBlockIndices(int64_t src_num_layers,
                                                    int64_t target_num_layers);

std::shared_ptr<DuneFttActorImpl> ExpandFttActorDepth(
    const DuneFttActorImpl& src,
    int64_t target_num_layers,
    torch::Device device = torch::kCPU);

std::shared_ptr<DuneFttActorImpl> ConvertFttActorTemporalWindow(
    const DuneFttActorImpl& src,
    int64_t target_temporal_window,
    torch::Device device = torch::kCPU);

std::shared_ptr<DuneFttActorImpl> ExpandFttActorWidth(
    const DuneFttActorImpl& src,
    int64_t target_d_model,
    int64_t target_num_heads,
    int64_t target_ffn_mult,
    torch::Device device = torch::kCPU);

// Resolves <path> to {<stem>.pt, <stem>.json}.
std::pair<std::string, std::string> ResolveFttCheckpointPaths(
    const std::string& path);

void SaveFttCheckpoint(
    const std::string& path,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    const FttConfig& cfg,
    const json::Object& extra_metadata = {});

void LoadFttCheckpoint(
    const std::string& path,
    std::shared_ptr<DuneFttActorImpl>* actor,
    std::shared_ptr<DuneFttActorImpl>* ema_actor,
    std::shared_ptr<DuneFttPrivilegedCriticImpl>* critic,
    FttConfig* cfg,
    torch::Device device = torch::kCPU);

}  // namespace dune_ftt
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_FTT_NETWORK_H_
