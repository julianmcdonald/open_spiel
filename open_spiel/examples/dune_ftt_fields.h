#ifndef OPEN_SPIEL_EXAMPLES_DUNE_FTT_FIELDS_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_FTT_FIELDS_H_

#include <torch/torch.h>

#include <cstdint>
#include <vector>

#include "open_spiel/examples/dune_semantic_action_descriptors.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/games/dune_imperium/dune_imperium_common.h"
#include "open_spiel/games/dune_imperium/dune_imperium_content.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace dune_ftt {

// Field token layout (57 entity fields).
inline constexpr int kFttFieldPlayerBase = 0;    // 0..3: 4 players (rel 0..3)
inline constexpr int kFttFieldSpaceBase = 4;     // 4..25: 22 board spaces (600..621)
inline constexpr int kFttFieldMarketBase = 26;   // 26..30: 5 Imperium Row slots
inline constexpr int kFttFieldReserveBase = 31;  // 31=Liaison, 32=TSMF
inline constexpr int kFttFieldTleilaxuBase = 33; // 33=Reclaimed Forces, 34..35=Row 0..1
inline constexpr int kFttFieldTechBase = 36;     // 36..38: 3 Tech Market slots
inline constexpr int kFttFieldFactionBase = 39;  // 39..42: 4 Faction tracks
inline constexpr int kFttFieldConflict = 43;     // 43: Conflict & Combat Arena
inline constexpr int kFttFieldHandBase = 44;     // 44..51: 8 Self-Hand card slots
inline constexpr int kFttFieldIntrigueBase = 52; // 52..55: 4 Self-Intrigue card slots
inline constexpr int kFttFieldGlobal = 56;       // 56: Global & Pending Context
inline constexpr int kFttNumFields = 57;

// Entity vocabularies (last index = empty/none).
inline constexpr int kFttNumCardIds = 126;     // 126 = empty/none -> table size 127
inline constexpr int kFttNumIntrigueIds = 62;  // 62 = empty/none -> table size 63
inline constexpr int kFttNumTechIds = 18;      // 18 = empty/none -> table size 19
inline constexpr int kFttNumSpaceIds = 22;
inline constexpr int kFttNumConflictIds = 22;  // 22 = empty/none -> table size 23
inline constexpr int kFttNumLeaderIds = 14;    // 14 = empty/none -> table size 15
inline constexpr int kFttActionSpace = 2391;

static_assert(kFttNumCardIds == dune_imperium::kNumImperiumCardIds);
static_assert(kFttNumIntrigueIds == dune_imperium::kNumIntrigueCardIds);
static_assert(kFttNumTechIds == dune_imperium::kNumTechTileIds);
static_assert(kFttNumSpaceIds == dune_imperium::kNumAgentSpaces);
static_assert(kFttNumConflictIds == dune_imperium::kNumConflictCardIds);
static_assert(kFttNumLeaderIds == dune_imperium::kNumLeaders);
static_assert(kFttActionSpace == dune_imperium::kNumDistinctPlayerActions);

// Per-field scalar feature widths.
inline constexpr int kFttPlayerScalarDim = 36;
inline constexpr int kFttSpaceScalarDim = 14;
inline constexpr int kFttMarketScalarDim = 6;
inline constexpr int kFttFactionScalarDim = 18;
inline constexpr int kFttConflictScalarDim = 36;
inline constexpr int kFttHandIntrigueScalarDim = 6;
inline constexpr int kFttGlobalScalarDim = 160;

// Static entity content table feature widths.
inline constexpr int kCardContentDim = 24;
inline constexpr int kIntrigueContentDim = 8;
inline constexpr int kTechContentDim = 6;
inline constexpr int kSpaceContentDim = 32;
inline constexpr int kConflictContentDim = 20;

// Flat field-major packing strides (per step / per candidate / per privileged).
inline constexpr int64_t kFttPackedStepFloatStride = 3974;
inline constexpr int64_t kFttPackedStepIntStride = 53;
inline constexpr int64_t kFttPackedCandFloatStride =
    dune_semantic::kSemanticFeatDim + dune_semantic::kV5CtxDim;
inline constexpr int64_t kFttPackedCandIntStride = 6;
inline constexpr int64_t kFttPackedPrivFloatStride =
    3 * 2 * kFttNumCardIds + 3 * kFttNumIntrigueIds +
    3 * dune_imperium::kNumFactions;
inline constexpr int64_t kFttPackedPrivIntStride = 3;

// Reusable CPU staging buffers (optionally pinned for non-blocking CUDA H2D).
struct FttStagingBuffers {
  torch::Tensor step_f32_cpu;
  torch::Tensor step_i64_cpu;
  torch::Tensor cand_f32_cpu;
  torch::Tensor cand_i64_cpu;
  torch::Tensor priv_f32_cpu;
  torch::Tensor priv_i64_cpu;
  torch::Tensor slots_i64_cpu;
  bool pinned = false;
};

// Strictly actor-visible, ResampleFromInfostate-invariant step input.
struct FttStepInput {
  int64_t player_leader_ids[4] = {kFttNumLeaderIds, kFttNumLeaderIds,
                                  kFttNumLeaderIds, kFttNumLeaderIds};
  int64_t player_helena_reserve_ids[4] = {kFttNumCardIds, kFttNumCardIds,
                                          kFttNumCardIds, kFttNumCardIds};
  int64_t player_known_topdeck_ids[4][4] = {
      {kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds},
      {kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds},
      {kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds},
      {kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds}};
  float player_scalars[4][kFttPlayerScalarDim] = {};
  float player_self_card_bags[5][kFttNumCardIds] = {};
  float player_opp_card_bags[3][4][kFttNumCardIds] = {};
  float opp_known_hand_bags[3][kFttNumCardIds] = {};
  float opp_ilesa_candidates[3][kFttNumCardIds] = {};
  float player_tech_owned[4][kFttNumTechIds] = {};
  float player_tech_flipped[4][kFttNumTechIds] = {};
  float self_intrigue_bag[kFttNumIntrigueIds] = {};
  float space_scalars[22][kFttSpaceScalarDim] = {};
  int64_t market_card_ids[5] = {kFttNumCardIds, kFttNumCardIds, kFttNumCardIds,
                                kFttNumCardIds, kFttNumCardIds};
  float market_scalars[5][kFttMarketScalarDim] = {};
  float reserve_scalars[2][kFttMarketScalarDim] = {};
  int64_t tleilaxu_imp_card_ids[3] = {kFttNumCardIds, kFttNumCardIds,
                                      kFttNumCardIds};
  float tleilaxu_scalars[3][kFttMarketScalarDim] = {};
  int64_t tech_ids[3] = {kFttNumTechIds, kFttNumTechIds, kFttNumTechIds};
  float tech_scalars[3][kFttMarketScalarDim] = {};
  float faction_scalars[4][kFttFactionScalarDim] = {};
  int64_t active_conflict_id = kFttNumConflictIds;
  float conflict_scalars[kFttConflictScalarDim] = {};
  int64_t hand_slot_card_ids[8] = {
      kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds,
      kFttNumCardIds, kFttNumCardIds, kFttNumCardIds, kFttNumCardIds};
  float hand_slot_scalars[8][kFttHandIntrigueScalarDim] = {};
  int64_t intrigue_slot_ids[4] = {kFttNumIntrigueIds, kFttNumIntrigueIds,
                                  kFttNumIntrigueIds, kFttNumIntrigueIds};
  float intrigue_slot_scalars[4][kFttHandIntrigueScalarDim] = {};
  int64_t global_pending_card_id = kFttNumCardIds;
  int64_t global_pending_intrigue_ids[4] = {
      kFttNumIntrigueIds, kFttNumIntrigueIds, kFttNumIntrigueIds,
      kFttNumIntrigueIds};
  float global_scalars[kFttGlobalScalarDim] = {};
};

// Training-only privileged opponent overlay for central-critic conditioning.
struct FttPrivilegedOverlay {
  float opp_private_card_bags[3][2][kFttNumCardIds] = {};
  float opp_intrigue_bags[3][kFttNumIntrigueIds] = {};
  int64_t opp_ilesa_set_aside_ids[3] = {kFttNumCardIds, kFttNumCardIds,
                                        kFttNumCardIds};
  float opp_vladimir_secrets[3][dune_imperium::kNumFactions] = {};
};

// Static content-table builders.
torch::Tensor BuildCardContentTable();     // [127, 24] float32
torch::Tensor BuildIntrigueContentTable(); // [63, 8] float32
torch::Tensor BuildTechContentTable();     // [19, 6] float32
torch::Tensor BuildSpaceContentTable();    // [22, 32] float32
torch::Tensor BuildConflictContentTable(); // [23, 20] float32

// Extracts strictly actor-visible step features (and optional V5 candidate descriptors).
void ExtractFttStepInput(
    const dune_imperium::DuneImperiumState& state,
    Player player,
    const std::vector<Action>& legal_actions,
    FttStepInput* out_step,
    dune_semantic::CandidateActionData* out_cand_data = nullptr,
    std::vector<float>* v5_obs_scratch = nullptr);

// Extracts training-only privileged opponent state from VrpoCentralCriticTensor.
void ExtractFttPrivilegedOverlay(
    const dune_imperium::DuneImperiumState& state,
    Player player,
    FttPrivilegedOverlay* out_priv);

// Maps a legal action to one of the 57 field token indices [0, 56].
int MapActionToFieldIndex(
    const dune_imperium::DuneImperiumState& state,
    Player player,
    Action action,
    const FttStepInput& step_input);

// Batched tensor view of N FttStepInput items.
struct FttStepBatch {
  torch::Tensor player_leader_ids;           // [N, 4] int64
  torch::Tensor player_helena_reserve_ids;   // [N, 4] int64
  torch::Tensor player_known_topdeck_ids;    // [N, 4, 4] int64
  torch::Tensor player_scalars;              // [N, 4, 36] float32
  torch::Tensor player_self_card_bags;       // [N, 5, 126] float32
  torch::Tensor player_opp_card_bags;        // [N, 3, 4, 126] float32
  torch::Tensor opp_known_hand_bags;         // [N, 3, 126] float32
  torch::Tensor opp_ilesa_candidates;        // [N, 3, 126] float32
  torch::Tensor player_tech_owned;           // [N, 4, 18] float32
  torch::Tensor player_tech_flipped;         // [N, 4, 18] float32
  torch::Tensor self_intrigue_bag;           // [N, 62] float32
  torch::Tensor space_scalars;               // [N, 22, 14] float32
  torch::Tensor market_card_ids;             // [N, 5] int64
  torch::Tensor market_scalars;              // [N, 5, 6] float32
  torch::Tensor reserve_scalars;             // [N, 2, 6] float32
  torch::Tensor tleilaxu_imp_card_ids;       // [N, 3] int64
  torch::Tensor tleilaxu_scalars;            // [N, 3, 6] float32
  torch::Tensor tech_ids;                    // [N, 3] int64
  torch::Tensor tech_scalars;                // [N, 3, 6] float32
  torch::Tensor faction_scalars;             // [N, 4, 18] float32
  torch::Tensor active_conflict_id;          // [N] int64
  torch::Tensor conflict_scalars;            // [N, 36] float32
  torch::Tensor hand_slot_card_ids;          // [N, 8] int64
  torch::Tensor hand_slot_scalars;           // [N, 8, 6] float32
  torch::Tensor intrigue_slot_ids;           // [N, 4] int64
  torch::Tensor intrigue_slot_scalars;       // [N, 4, 6] float32
  torch::Tensor global_pending_card_id;      // [N] int64
  torch::Tensor global_pending_intrigue_ids; // [N, 4] int64
  torch::Tensor global_scalars;              // [N, 160] float32

  // Optional contiguous views populated by BuildStepBatchViewsFromRowMajor.
  torch::Tensor all_card_bags_23;            // [N, 23, 126]
  torch::Tensor all_tech_bags_8;             // [N, 8, 18]
  torch::Tensor card_ids_28;                 // [N, 28]

  FttStepBatch To(torch::Device device, bool non_blocking = false) const;
};

// Batched tensor view of N FttPrivilegedOverlay items.
struct FttPrivilegedBatch {
  torch::Tensor opp_private_card_bags;   // [N, 3, 2, 126] float32
  torch::Tensor opp_intrigue_bags;       // [N, 3, 62] float32
  torch::Tensor opp_ilesa_set_aside_ids; // [N, 3] int64
  torch::Tensor opp_vladimir_secrets;    // [N, 3, 4] float32

  FttPrivilegedBatch To(torch::Device device, bool non_blocking = false) const;
};

// Ragged packed candidate actions across N rows (M total candidates).
struct FttPackedCandidates {
  torch::Tensor row_idx;    // [M] int64
  torch::Tensor action_id;  // [M] int64
  torch::Tensor field_idx;  // [M] int64
  torch::Tensor sem_feats;  // [M, dune_semantic::kSemanticFeatDim] float32
  torch::Tensor card_id;    // [M] int64
  torch::Tensor space_id;   // [M] int64
  torch::Tensor v5_ctx;     // [M, dune_semantic::kV5CtxDim] float32
  torch::Tensor v5_item_id; // [M] int64
  std::vector<int64_t> row_offsets; // size N + 1
  torch::Tensor row_offsets_dev;    // [N + 1] int64 on device

  FttPackedCandidates To(torch::Device device, bool non_blocking = false) const;
};

FttStepBatch PackFttStepBatch(const std::vector<const FttStepInput*>& steps);
FttPrivilegedBatch PackFttPrivilegedBatch(
    const std::vector<const FttPrivilegedOverlay*>& privs);

FttPackedCandidates PackFttCandidates(
    const dune_imperium::DuneImperiumState* const* states_opt,
    const std::vector<Player>& players_opt,
    const std::vector<const FttStepInput*>& steps,
    const std::vector<const dune_semantic::CandidateActionData*>& cands);

FttPackedCandidates PackFttCandidates(
    const std::vector<const dune_semantic::CandidateActionData*>& cands,
    const std::vector<std::vector<int64_t>>& field_indices_per_row);

FttStepBatch PackFttStepBatchToDevice(
    const std::vector<const FttStepInput*>& steps,
    torch::Device device,
    torch::ScalarType float_dtype = torch::kFloat32,
    FttStagingBuffers* staging_opt = nullptr);

FttPrivilegedBatch PackFttPrivilegedBatchToDevice(
    const std::vector<const FttPrivilegedOverlay*>& privs,
    torch::Device device,
    torch::ScalarType float_dtype = torch::kFloat32,
    FttStagingBuffers* staging_opt = nullptr);

FttPackedCandidates PackFttCandidatesToDevice(
    const std::vector<const dune_semantic::CandidateActionData*>& cands,
    const std::vector<std::vector<int64_t>>& field_indices_per_row,
    torch::Device device,
    torch::ScalarType float_dtype = torch::kFloat32,
    FttStagingBuffers* staging_opt = nullptr);

void PackFttStepBatchRowMajorCpu(
    const std::vector<const FttStepInput*>& steps,
    float* f_dst,
    int64_t* i_dst);

FttStepBatch BuildStepBatchViewsFromRowMajor(
    const torch::Tensor& f_dev_2d,
    const torch::Tensor& i_dev_2d);

} // namespace dune_ftt
} // namespace open_spiel

#endif // OPEN_SPIEL_EXAMPLES_DUNE_FTT_FIELDS_H_
