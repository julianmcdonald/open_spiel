#include "open_spiel/examples/dune_ftt_fields.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/games/dune_imperium/dune_imperium_board.h"
#include "open_spiel/games/dune_imperium/dune_imperium_cards.h"
#include "open_spiel/games/dune_imperium/dune_imperium_types.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

namespace di = ::open_spiel::dune_imperium;

// Exact compile-time verified offsets into kFullPublicInformationV5 (10,445 floats, kFixed).
constexpr int kV5StubPrivateOffset = 0;
constexpr int kV5PhaseOffset = kV5StubPrivateOffset + di::kStubNumPrivateCards;
constexpr int kV5RoundOffset = kV5PhaseOffset + 10;
constexpr int kV5CurrentPlayerOffset = kV5RoundOffset + (di::kMaxRounds + 1);
constexpr int kV5FirstPlayerOffset = kV5CurrentPlayerOffset + di::kNumPlayers;
constexpr int kV5ObsPerPlayerScalars = 75;
constexpr int kV5PerPlayerScalarsOffset = kV5FirstPlayerOffset + di::kNumPlayers;
constexpr int kV5InfluenceOffset =
    kV5PerPlayerScalarsOffset + di::kNumPlayers * kV5ObsPerPlayerScalars;
constexpr int kV5AllianceOffset =
    kV5InfluenceOffset + di::kNumPlayers * di::kNumFactions;
constexpr int kV5BoardOccupancyOffset =
    kV5AllianceOffset + di::kNumFactions * di::kNumPlayers;
constexpr int kV5SelfPilesOffset =
    kV5BoardOccupancyOffset + di::kNumAgentSpaces * (1 + di::kNumPlayers);
constexpr int kV5SelfIntrigueOffset =
    kV5SelfPilesOffset + 5 * di::kNumImperiumCardIds;
constexpr int kV5OppDeckPoolOffset =
    kV5SelfIntrigueOffset + di::kNumIntrigueCardIds;
constexpr int kV5OppDeckPoolStride = 3 * di::kNumImperiumCardIds + 1;
constexpr int kV5OppIntrigueCountOffset =
    kV5OppDeckPoolOffset + (di::kNumPlayers - 1) * kV5OppDeckPoolStride;
constexpr int kV5TechOwnedOffset =
    kV5OppIntrigueCountOffset + (di::kNumPlayers - 1);
constexpr int kV5TechFlippedOffset =
    kV5TechOwnedOffset + di::kNumPlayers * di::kNumTechTileIds;
constexpr int kV5TechMarketOffset =
    kV5TechFlippedOffset + di::kNumPlayers * di::kNumTechTileIds;
constexpr int kV5TechStackSizesOffset =
    kV5TechMarketOffset + di::kNumTechStacks * di::kNumTechTileIds;
constexpr int kV5ImperiumRowBagOffset =
    kV5TechStackSizesOffset + di::kNumTechStacks;
constexpr int kV5TleilaxuRowBagOffset =
    kV5ImperiumRowBagOffset + di::kNumImperiumCardIds;
constexpr int kV5ImperiumDiscardOffset =
    kV5TleilaxuRowBagOffset + di::kNumTleilaxuCardIds;
constexpr int kV5IntrigueDiscardOffset =
    kV5ImperiumDiscardOffset + di::kNumImperiumCardIds;
constexpr int kV5CurrentConflictOffset =
    kV5IntrigueDiscardOffset + di::kNumIntrigueCardIds;
constexpr int kV5CombatStrengthOffset =
    kV5CurrentConflictOffset + di::kNumConflictCardIds;
constexpr int kV5CombatPassedOffset =
    kV5CombatStrengthOffset + di::kNumPlayers;
constexpr int kV5PlayedAgentsOffset =
    kV5CombatPassedOffset + di::kNumPlayers;
constexpr int kV5GeneticMarkersOffset =
    kV5PlayedAgentsOffset + di::kNumPlayers * di::kNumImperiumCardIds;
constexpr int kV5VladimirSecretOffset =
    kV5GeneticMarkersOffset + di::kNumPlayers * 2;
constexpr int kV5IlesaHiddenOffset =
    kV5VladimirSecretOffset + di::kNumPlayers * 2 * di::kNumFactions;
constexpr int kV5LeaderOneHotOffset =
    kV5IlesaHiddenOffset + di::kNumPlayers * di::kNumImperiumCardIds;
constexpr int kV5HundroTopOffset =
    kV5LeaderOneHotOffset + di::kNumPlayers * di::kNumLeaders;
constexpr int kV5HundroDrawnOffset =
    kV5HundroTopOffset + di::kNumIntrigueCardIds;
constexpr int kV5BottomdeckIntrigueOffset =
    kV5HundroDrawnOffset + di::kNumPlayers * di::kNumIntrigueCardIds;
constexpr int kV5PrivateKnownImperiumOffset =
    kV5BottomdeckIntrigueOffset + di::kNumIntrigueCardIds;
constexpr int kV5TessiaTokensOffset =
    kV5PrivateKnownImperiumOffset + di::kNumImperiumCardIds;
constexpr int kV5TessiaClaimedOffset =
    kV5TessiaTokensOffset + di::kNumPlayers * di::kNumFactions;
constexpr int kV5FirstTleilaxu4Offset =
    kV5TessiaClaimedOffset + di::kNumPlayers;
constexpr int kV5TrashedCardsOffset = kV5FirstTleilaxu4Offset + 1;
constexpr int kV5BonusSpiceOffset =
    kV5TrashedCardsOffset + di::kNumPlayers * di::kNumImperiumCardIds;
constexpr int kV5DeferredPersuasionOffset = kV5BonusSpiceOffset + 3;
constexpr int kV5TopdeckAcquireOffset =
    kV5DeferredPersuasionOffset + di::kNumPlayers;
constexpr int kV5PublicTopdeckPoolOffset =
    kV5TopdeckAcquireOffset + di::kNumPlayers;
constexpr int kV5VoiceBlockedOffset =
    kV5PublicTopdeckPoolOffset + di::kNumPlayers * di::kNumImperiumCardIds;
constexpr int kV5ConflictZoneControlOffset =
    kV5VoiceBlockedOffset + di::kNumAgentSpaces;
constexpr int kV5DreadnoughtZoneControlOffset =
    kV5ConflictZoneControlOffset + 3 * (1 + di::kNumPlayers);
constexpr int kV5PrevDreadnoughtZoneControlOffset =
    kV5DreadnoughtZoneControlOffset + 3 * (1 + di::kNumPlayers);
constexpr int kV5LegacyEnd =
    kV5PrevDreadnoughtZoneControlOffset + 3 * (1 + di::kNumPlayers);

static_assert(kV5LegacyEnd == di::kLegacyInformationStateSize);

constexpr int kV5ImperiumMarketSlotsOffset = kV5LegacyEnd;
constexpr int kV5ExpandedEnd =
    kV5ImperiumMarketSlotsOffset + di::kImperiumMarketAppendixSize;
static_assert(kV5ExpandedEnd == di::kExpandedInformationStateSize);

constexpr int kV5TleilaxuMarketSlotsOffset = kV5ExpandedEnd;
constexpr int kV5OrderedSlotsEnd =
    kV5TleilaxuMarketSlotsOffset + di::kTleilaxuMarketAppendixSize;
static_assert(kV5OrderedSlotsEnd == di::kOrderedCardSlotsInformationStateSize);

constexpr int kV5OppRevealedOffset = kV5OrderedSlotsEnd;
constexpr int kV5ConsumedConflictsOffset =
    kV5OppRevealedOffset + di::kOpponentRevealedAppendixSize;
constexpr int kV5OrderedTopdeckOffset =
    kV5ConsumedConflictsOffset + di::kConsumedConflictsAppendixSize;
constexpr int kV5WaterOverflowOffset =
    kV5OrderedTopdeckOffset + di::kOrderedTopdeckAppendixSize;
constexpr int kV5PendingGraftPrimaryOffset =
    kV5WaterOverflowOffset + di::kWaterOverflowAppendixSize;
constexpr int kV5PendingHundroOffersOffset =
    kV5PendingGraftPrimaryOffset + di::kPendingGraftPrimaryAppendixSize;
constexpr int kV5PendingTechCostOffset =
    kV5PendingHundroOffersOffset + di::kPendingHundroOffersAppendixSize;
constexpr int kV5PendingCeremonyOffersOffset =
    kV5PendingTechCostOffset + di::kPendingTechCostAppendixSize;
constexpr int kV5PendingIntrigueRoleOffset =
    kV5PendingCeremonyOffersOffset + di::kPendingCeremonyOffersAppendixSize;
constexpr int kV5QueuedDrawsOffset = kV5PendingIntrigueRoleOffset + 104;
constexpr int kV5FullV3End = kV5QueuedDrawsOffset + di::kNumPlayers;
static_assert(kV5FullV3End == di::kFullPublicInformationStateSize);

constexpr int kV5OppKnownHandOffset = kV5FullV3End;
constexpr int kV5OppIlesaOccupiedOffset =
    kV5OppKnownHandOffset + di::kOpponentKnownHandAppendixSize;
constexpr int kV5OppIlesaCandidatesOffset =
    kV5OppIlesaOccupiedOffset + di::kOpponentIlesaOccupiedAppendixSize;
constexpr int kV5FullV4End =
    kV5OppIlesaCandidatesOffset + di::kOpponentIlesaCandidatesAppendixSize;
static_assert(kV5FullV4End == di::kFullPublicInformationV4StateSize);

constexpr int kV5HelenaReservedOffset = kV5FullV4End;
constexpr int kV5End =
    kV5HelenaReservedOffset + di::kHelenaReservedAppendixSize;
static_assert(kV5End == di::kFullPublicInformationV5StateSize);

// Returns the active index in [0, width) with value > 0.5f, or fallback if none.
int ArgmaxOneHotOrFallback(const float* data, int width, int fallback) {
  int best_idx = fallback;
  float best_val = 0.5f;
  for (int i = 0; i < width; ++i) {
    if (data[i] > best_val) {
      best_val = data[i];
      best_idx = i;
    }
  }
  return best_idx;
}

int LookupHandSlot(const FttStepInput& step, int card_id) {
  for (int s = 0; s < 8; ++s) {
    if (step.hand_slot_card_ids[s] == card_id) return s;
  }
  return -1;
}

int LookupIntrigueSlot(const FttStepInput& step, int intrigue_id) {
  for (int s = 0; s < 4; ++s) {
    if (step.intrigue_slot_ids[s] == intrigue_id) return s;
  }
  return -1;
}

int MapActionToFieldIndexImpl(
    const di::DuneImperiumState* state_opt,
    Player player,
    Action action,
    const FttStepInput& step_input,
    int64_t cand_card_id_opt,
    int64_t cand_v5_item_id_opt,
    const float* cand_v5_ctx_opt) {
  // 1. Board spaces (600..621) -> fields 4..25.
  if (action >= di::kActionAgentSpaceConspire &&
      action <= di::kActionAgentSpaceSietchTabr) {
    return kFttFieldSpaceBase + static_cast<int>(action - di::kActionAgentSpaceConspire);
  }
  if (action == di::kActionDreadnoughtControlArrakeen) return kFttFieldSpaceBase + 18;
  if (action == di::kActionDreadnoughtControlCarthag) return kFttFieldSpaceBase + 19;
  if (action == di::kActionDreadnoughtControlImperialBasin) return kFttFieldSpaceBase + 15;

  // 2. Imperium Row slots (0..4) -> fields 26..30.
  if (action >= di::kActionBuyImperiumRow0 &&
      action < di::kActionBuyImperiumRow0 + 5) {
    return kFttFieldMarketBase + static_cast<int>(action - di::kActionBuyImperiumRow0);
  }
  if (action >= di::kActionIntrigueChoiceImperiumRow0 &&
      action < di::kActionIntrigueChoiceImperiumRow0 + 5) {
    return kFttFieldMarketBase +
           static_cast<int>(action - di::kActionIntrigueChoiceImperiumRow0);
  }
  if (action >= di::kActionIntrigueChoiceImperiumRowTop0 &&
      action < di::kActionIntrigueChoiceImperiumRowTop0 + 5) {
    return kFttFieldMarketBase +
           static_cast<int>(action - di::kActionIntrigueChoiceImperiumRowTop0);
  }

  // 3. Reserve supplies -> fields 31 (Liaison) / 32 (TSMF), Helena reserve -> 0 (Self).
  if (action == di::kActionBuyReserveArrakisLiaison ||
      action == di::kActionIntrigueChoiceImperiumRow0 + 5 ||
      action == di::kActionIntrigueChoiceImperiumRowTop0 + 5) {
    return kFttFieldReserveBase + 0;
  }
  if (action == di::kActionBuyReserveTheSpiceMustFlow) {
    return kFttFieldReserveBase + 1;
  }
  if (action >= di::kActionBuyHelenaReserve0 &&
      action < di::kActionBuyHelenaReserve0 + 8) {
    return kFttFieldPlayerBase + 0;
  }

  // 4. Tleilaxu Row + Reclaimed Forces -> fields 33..35.
  if (action >= di::kActionTleilaxuAcquire0 &&
      action <= di::kActionTleilaxuAcquire0 + 2) {
    return kFttFieldTleilaxuBase + static_cast<int>(action - di::kActionTleilaxuAcquire0);
  }

  // 5. Tech Market -> fields 36..38 (active owned tech actions -> 0 Self).
  if ((action >= di::kActionTechAcquire0 && action < di::kActionTechAcquire0 + 3) ||
      (action >= di::kActionTechAcquireWithSolari0 &&
       action < di::kActionTechAcquireWithSolari0 + 3) ||
      (action >= di::kActionIntrigueChoiceTech0 &&
       action < di::kActionIntrigueChoiceTech0 + 3)) {
    const bool is_solari =
        (action >= di::kActionTechAcquireWithSolari0 &&
         action < di::kActionTechAcquireWithSolari0 + 3);
    const bool is_intrigue =
        (action >= di::kActionIntrigueChoiceTech0 &&
         action < di::kActionIntrigueChoiceTech0 + 3);
    int raw_slot = is_solari
                       ? static_cast<int>(action - di::kActionTechAcquireWithSolari0)
                       : (is_intrigue
                              ? static_cast<int>(action - di::kActionIntrigueChoiceTech0)
                              : static_cast<int>(action - di::kActionTechAcquire0));
    int slot = raw_slot;
    if (!is_intrigue) {
      if (state_opt != nullptr) {
        const int app_slot = state_opt->GetPendingAppropriateSelectedTechSlot();
        if (app_slot >= 0 && app_slot < 3) slot = app_slot;
      } else if (cand_v5_ctx_opt != nullptr && cand_v5_ctx_opt[7] > 0.5f &&
                 cand_v5_item_id_opt >= 256 &&
                 cand_v5_item_id_opt < 256 + kFttNumTechIds) {
        const int64_t target_tid = cand_v5_item_id_opt - 256;
        for (int s = 0; s < 3; ++s) {
          if (step_input.tech_ids[s] == target_tid) {
            slot = s;
            break;
          }
        }
      }
    }
    return kFttFieldTechBase + std::clamp(slot, 0, 2);
  }
  if (action >= di::kActionTechFlagship && action <= di::kActionTechSonicSnoopers) {
    return kFttFieldPlayerBase + 0;
  }

  // 6. Faction tracks -> fields 39..42.
  if (action >= di::kActionShippingInfluenceEmperor &&
      action <= di::kActionShippingInfluenceFremen) {
    return kFttFieldFactionBase +
           static_cast<int>(action - di::kActionShippingInfluenceEmperor);
  }
  if (action >= di::kActionIntrigueChoiceFactionEmperor &&
      action <= di::kActionIntrigueChoiceFactionFremen) {
    return kFttFieldFactionBase +
           static_cast<int>(action - di::kActionIntrigueChoiceFactionEmperor);
  }
  if (action >= di::kActionMemocordersInfluenceEmperor &&
      action <= di::kActionMemocordersInfluenceFremen) {
    return kFttFieldFactionBase +
           static_cast<int>(action - di::kActionMemocordersInfluenceEmperor);
  }
  if (action >= di::kActionAgentRewardInfluenceEmperor &&
      action <= di::kActionAgentRewardInfluenceFremen) {
    return kFttFieldFactionBase +
           static_cast<int>(action - di::kActionAgentRewardInfluenceEmperor);
  }
  if (action == di::kActionWebOfPowerEmperor) return kFttFieldFactionBase + 0;
  if (action == di::kActionWebOfPowerSG) return kFttFieldFactionBase + 1;
  if (action == di::kActionWebOfPowerFremen) return kFttFieldFactionBase + 3;

  // 7. Conflict & Combat Arena -> field 43.
  if (action == di::kActionCombatPass ||
      (action >= di::kActionCombatCommit0 && action < di::kActionCombatCommit0 + 48) ||
      (action >= di::kActionShippingTroopDeploy0 &&
       action <= di::kActionShippingTroopDeploy3)) {
    return kFttFieldConflict;
  }

  // 8. Self-Hand Card Slots -> fields 44..51 (fallback 0 Self).
  if (action >= di::kActionSelectAgentCard0 &&
      action < di::kActionSelectAgentCard0 + 256) {
    const int slot = LookupHandSlot(
        step_input, static_cast<int>(action - di::kActionSelectAgentCard0));
    return (slot >= 0) ? (kFttFieldHandBase + slot) : (kFttFieldPlayerBase + 0);
  }
  if (action >= di::kActionSelectGraftPartner0 &&
      action < di::kActionSelectGraftPartner0 + 256) {
    const int slot = LookupHandSlot(
        step_input, static_cast<int>(action - di::kActionSelectGraftPartner0));
    return (slot >= 0) ? (kFttFieldHandBase + slot) : (kFttFieldPlayerBase + 0);
  }
  if (action == di::kActionPlayKwisatzHaderach) {
    const int slot = LookupHandSlot(step_input, di::kCardKwisatzHaderach);
    return (slot >= 0) ? (kFttFieldHandBase + slot) : (kFttFieldPlayerBase + 0);
  }
  if (action >= di::kActionTrashHandCard0 &&
      action < di::kActionTrashHandCard0 + di::kTrashActionCardSpan) {
    const int slot = LookupHandSlot(
        step_input, static_cast<int>(action - di::kActionTrashHandCard0));
    return (slot >= 0) ? (kFttFieldHandBase + slot) : (kFttFieldPlayerBase + 0);
  }
  if (action >= di::kActionTrashDiscardCard0 &&
      action < di::kActionTrashInPlayCard0 + di::kTrashActionCardSpan) {
    return kFttFieldPlayerBase + 0;
  }

  // 9. Self-Intrigue Card Slots -> fields 52..55 (fallback 0 Self / 43 Combat).
  if (action >= di::kActionPlayIntriguePlotCard0 &&
      action < di::kActionPlayIntriguePlotCard0 + di::kMaxIntrigueCards) {
    const int slot = LookupIntrigueSlot(
        step_input, static_cast<int>(action - di::kActionPlayIntriguePlotCard0));
    return (slot >= 0) ? (kFttFieldIntrigueBase + slot) : (kFttFieldPlayerBase + 0);
  }
  if (action >= di::kActionPlayIntrigueCombatCard0 &&
      action < di::kActionPlayIntrigueCombatCard0 + di::kMaxIntrigueCards) {
    const int slot = LookupIntrigueSlot(
        step_input, static_cast<int>(action - di::kActionPlayIntrigueCombatCard0));
    return (slot >= 0) ? (kFttFieldIntrigueBase + slot) : kFttFieldConflict;
  }
  if (action >= di::kActionIntrigueChoiceTrashIntrigue0 &&
      action < di::kActionIntrigueChoiceTrashIntrigue0 + 20) {
    const int idx = static_cast<int>(action - di::kActionIntrigueChoiceTrashIntrigue0);
    int iid = -1;
    if (state_opt != nullptr && player >= 0 && player < di::kNumPlayers) {
      const auto& hand = state_opt->GetIntrigueHandForTesting(player);
      if (idx >= 0 && idx < static_cast<int>(hand.size())) iid = hand[idx];
    } else if (cand_card_id_opt >= dune_semantic::kIntrigueCardVocabOffset &&
               cand_card_id_opt <
                   dune_semantic::kIntrigueCardVocabOffset + kFttNumIntrigueIds) {
      iid = static_cast<int>(cand_card_id_opt -
                             dune_semantic::kIntrigueCardVocabOffset);
    }
    if (iid >= 0) {
      const int slot = LookupIntrigueSlot(step_input, iid);
      if (slot >= 0) return kFttFieldIntrigueBase + slot;
    }
    return kFttFieldPlayerBase + 0;
  }

  // 10. Global & Pending Context -> field 56.
  return kFttFieldGlobal;
}

template <typename T, typename Getter>
torch::Tensor PackFixedArrayField(const std::vector<const T*>& items,
                                  c10::IntArrayRef dims,
                                  torch::Dtype dtype,
                                  Getter getter) {
  std::vector<int64_t> shape;
  shape.reserve(1 + dims.size());
  shape.push_back(static_cast<int64_t>(items.size()));
  int64_t elems_per_row = 1;
  for (int64_t d : dims) {
    shape.push_back(d);
    elems_per_row *= d;
  }
  torch::Tensor out =
      torch::empty(shape, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
  if (items.empty()) return out;
  auto* dst = static_cast<char*>(out.data_ptr());
  const size_t row_bytes = static_cast<size_t>(elems_per_row) *
                           (dtype == torch::kInt64 ? sizeof(int64_t) : sizeof(float));
  for (size_t i = 0; i < items.size(); ++i) {
    SPIEL_CHECK_TRUE(items[i] != nullptr);
    std::memcpy(dst + i * row_bytes, getter(items[i]), row_bytes);
  }
  return out;
}

FttPackedCandidates PackFttCandidatesCommon(
    const std::vector<const dune_semantic::CandidateActionData*>& cands,
    const std::vector<std::vector<int64_t>>& field_indices_per_row) {
  const size_t n = cands.size();
  SPIEL_CHECK_EQ(field_indices_per_row.size(), n);

  FttPackedCandidates out;
  out.row_offsets.assign(n + 1, 0);
  int64_t total_m = 0;
  for (size_t r = 0; r < n; ++r) {
    const int64_t cnt = cands[r] ? static_cast<int64_t>(cands[r]->size()) : 0;
    SPIEL_CHECK_EQ(static_cast<int64_t>(field_indices_per_row[r].size()), cnt);
    total_m += cnt;
    out.row_offsets[r + 1] = total_m;
  }

  auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
  auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

  out.row_idx = torch::empty({total_m}, i64_opts);
  out.action_id = torch::empty({total_m}, i64_opts);
  out.field_idx = torch::empty({total_m}, i64_opts);
  out.sem_feats = torch::empty({total_m, dune_semantic::kSemanticFeatDim}, f32_opts);
  out.card_id = torch::empty({total_m}, i64_opts);
  out.space_id = torch::empty({total_m}, i64_opts);
  out.v5_ctx = torch::empty({total_m, dune_semantic::kV5CtxDim}, f32_opts);
  out.v5_item_id = torch::empty({total_m}, i64_opts);

  if (total_m == 0) return out;

  int64_t* row_ptr = out.row_idx.data_ptr<int64_t>();
  int64_t* act_ptr = out.action_id.data_ptr<int64_t>();
  int64_t* fld_ptr = out.field_idx.data_ptr<int64_t>();
  float* sem_ptr = out.sem_feats.data_ptr<float>();
  int64_t* card_ptr = out.card_id.data_ptr<int64_t>();
  int64_t* space_ptr = out.space_id.data_ptr<int64_t>();
  float* ctx_ptr = out.v5_ctx.data_ptr<float>();
  int64_t* item_ptr = out.v5_item_id.data_ptr<int64_t>();

  int64_t pos = 0;
  for (size_t r = 0; r < n; ++r) {
    const auto* cand = cands[r];
    if (cand == nullptr || cand->empty()) continue;
    const int64_t cnt = static_cast<int64_t>(cand->size());
    const auto& fidxs = field_indices_per_row[r];
    for (int64_t k = 0; k < cnt; ++k) {
      row_ptr[pos + k] = static_cast<int64_t>(r);
      act_ptr[pos + k] = static_cast<int64_t>(cand->actions[k]);
      fld_ptr[pos + k] = fidxs[k];
    }
    std::memcpy(sem_ptr + pos * dune_semantic::kSemanticFeatDim,
                cand->features.data(),
                static_cast<size_t>(cnt) * dune_semantic::kSemanticFeatDim * sizeof(float));
    std::memcpy(card_ptr + pos, cand->card_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    std::memcpy(space_ptr + pos, cand->space_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    std::memcpy(ctx_ptr + pos * dune_semantic::kV5CtxDim,
                cand->v5_ctx_features.data(),
                static_cast<size_t>(cnt) * dune_semantic::kV5CtxDim * sizeof(float));
    std::memcpy(item_ptr + pos, cand->v5_item_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    pos += cnt;
  }
  return out;
}

torch::Tensor ObtainStagingTensor(torch::Tensor* staging_buf,
                                  int64_t needed,
                                  torch::ScalarType dtype,
                                  bool want_pinned) {
  auto opts = torch::TensorOptions()
                  .dtype(dtype)
                  .device(torch::kCPU)
                  .pinned_memory(want_pinned);
  if (staging_buf == nullptr) {
    return torch::empty({needed}, opts);
  }
  if (!staging_buf->defined() || staging_buf->numel() < needed ||
      staging_buf->scalar_type() != dtype ||
      (want_pinned && !staging_buf->is_pinned())) {
    *staging_buf = torch::empty({needed}, opts);
  }
  return *staging_buf;
}

torch::Tensor MoveFlatToDevice(const torch::Tensor& cpu_slice,
                               torch::Device device,
                               bool non_blocking,
                               bool staging_reused,
                               torch::ScalarType target_dtype) {
  torch::Tensor out;
  if (!device.is_cpu()) {
    out = cpu_slice.to(device, /*non_blocking=*/non_blocking);
    if (out.scalar_type() != target_dtype) {
      out = out.to(target_dtype);
    }
  } else if (cpu_slice.scalar_type() != target_dtype) {
    out = cpu_slice.to(target_dtype);
  } else if (staging_reused) {
    out = cpu_slice.clone();
  } else {
    out = cpu_slice;
  }
  return out;
}

template <typename T, typename Getter>
void PackFlatField(const std::vector<const T*>& items,
                   int64_t field_elems,
                   size_t elem_bytes,
                   char* dst_base,
                   int64_t* offset,
                   Getter getter) {
  const size_t row_bytes = static_cast<size_t>(field_elems) * elem_bytes;
  char* dst = dst_base + (*offset) * static_cast<int64_t>(elem_bytes);
  for (size_t i = 0; i < items.size(); ++i) {
    std::memcpy(dst + i * row_bytes, getter(items[i]), row_bytes);
  }
  *offset += static_cast<int64_t>(items.size()) * field_elems;
}

template <typename Getter>
void PackFlatStepField(const std::vector<const FttStepInput*>& steps,
                       int64_t field_elems,
                       size_t elem_bytes,
                       char* dst_base,
                       int64_t* offset,
                       Getter getter) {
  PackFlatField(steps, field_elems, elem_bytes, dst_base, offset, getter);
}

torch::Tensor SliceFlatField(const torch::Tensor& flat,
                             int64_t n,
                             int64_t field_elems,
                             c10::IntArrayRef shape,
                             int64_t* offset) {
  const int64_t len = n * field_elems;
  torch::Tensor out = flat.narrow(0, *offset, len).view(shape);
  *offset += len;
  return out;
}

} // namespace

torch::Tensor BuildCardContentTable() {
  torch::Tensor table = torch::zeros(
      {kFttNumCardIds + 1, kCardContentDim},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  float* data = table.data_ptr<float>();
  for (int id = 0; id < kFttNumCardIds; ++id) {
    const di::ImperiumCard& c = di::kImperiumCards[id];
    float* row = data + id * kCardContentDim;
    row[0] = 1.0f;
    row[1] = static_cast<float>(c.persuasion_cost) / 10.0f;
    row[2] = (c.access_mask & di::kAccessEmperor) ? 1.0f : 0.0f;
    row[3] = (c.access_mask & di::kAccessSpacingGuild) ? 1.0f : 0.0f;
    row[4] = (c.access_mask & di::kAccessBeneGesserit) ? 1.0f : 0.0f;
    row[5] = (c.access_mask & di::kAccessFremen) ? 1.0f : 0.0f;
    row[6] = (c.access_mask & di::kAccessSpiceTrade) ? 1.0f : 0.0f;
    row[7] = (c.access_mask & di::kAccessLandsraad) ? 1.0f : 0.0f;
    row[8] = (c.access_mask & di::kAccessCity) ? 1.0f : 0.0f;
    row[9] = (c.faction_mask & (1u << 0)) ? 1.0f : 0.0f;
    row[10] = (c.faction_mask & (1u << 1)) ? 1.0f : 0.0f;
    row[11] = (c.faction_mask & (1u << 2)) ? 1.0f : 0.0f;
    row[12] = (c.faction_mask & (1u << 3)) ? 1.0f : 0.0f;
    row[13] = static_cast<float>(c.reveal_persuasion) / 10.0f;
    row[14] = static_cast<float>(c.reveal_swords) / 5.0f;
    row[15] = static_cast<float>(c.reveal_spice) / 3.0f;
    row[16] = static_cast<float>(c.agent_persuasion) / 3.0f;
    row[17] = static_cast<float>(c.agent_card_draw) / 3.0f;
    row[18] = static_cast<float>(c.reveal_card_draw) / 3.0f;
    row[19] = static_cast<float>(c.agent_troops) / 5.0f;
    row[20] = static_cast<float>(c.reveal_troops) / 5.0f;
    row[21] = (c.expansion_mask & di::kExpansionBase) ? 1.0f : 0.0f;
    row[22] = (c.expansion_mask & di::kExpansionIx) ? 1.0f : 0.0f;
    row[23] = (c.expansion_mask & di::kExpansionImmortality) ? 1.0f : 0.0f;
  }
  return table;
}

torch::Tensor BuildIntrigueContentTable() {
  torch::Tensor table = torch::zeros(
      {kFttNumIntrigueIds + 1, kIntrigueContentDim},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  float* data = table.data_ptr<float>();
  for (int id = 0; id < kFttNumIntrigueIds; ++id) {
    const di::IntrigueCard& c = di::kIntrigueCards[id];
    float* row = data + id * kIntrigueContentDim;
    row[0] = 1.0f;
    row[1] = (c.type == di::IntrigueType::kPlot) ? 1.0f : 0.0f;
    row[2] = (c.type == di::IntrigueType::kCombat) ? 1.0f : 0.0f;
    row[3] = (c.type == di::IntrigueType::kEndgame) ? 1.0f : 0.0f;
    row[4] = (c.phase_mask & di::kIntriguePhasePlotMask) ? 1.0f : 0.0f;
    row[5] = (c.phase_mask & di::kIntriguePhaseCombatMask) ? 1.0f : 0.0f;
    row[6] = (c.phase_mask & di::kIntriguePhaseEndgameMask) ? 1.0f : 0.0f;
    row[7] = static_cast<float>(c.combat_strength_bonus) / 10.0f;
  }
  return table;
}

torch::Tensor BuildTechContentTable() {
  torch::Tensor table = torch::zeros(
      {kFttNumTechIds + 1, kTechContentDim},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  float* data = table.data_ptr<float>();
  for (int id = 0; id < kFttNumTechIds; ++id) {
    const di::TechTile& t = di::kTechTiles[id];
    float* row = data + id * kTechContentDim;
    row[0] = 1.0f;
    row[1] = static_cast<float>(t.spice_cost) / 10.0f;
    row[2] = t.once_per_round ? 1.0f : 0.0f;
    row[3] = (id == di::kTechDetonationDevices || id == di::kTechSpySatellites ||
              id == di::kTechFlagship)
                 ? 1.0f
                 : 0.0f;
    row[4] = (id == di::kTechFlagship || id == di::kTechHoloprojectors ||
              id == di::kTechInvasionShips || id == di::kTechTrainingDrones ||
              id == di::kTechSonicSnoopers || id == di::kTechSpySatellites)
                 ? 1.0f
                 : 0.0f;
    row[5] = static_cast<float>(id) / 18.0f;
  }
  return table;
}

torch::Tensor BuildSpaceContentTable() {
  torch::Tensor table = torch::zeros(
      {kFttNumSpaceIds, kSpaceContentDim},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  float* data = table.data_ptr<float>();
  for (int id = 0; id < kFttNumSpaceIds; ++id) {
    const di::AgentSpace& s = di::kBoardSpaces[id];
    float* row = data + id * kSpaceContentDim;
    row[0] = (s.required_access_mask & di::kAccessEmperor) ? 1.0f : 0.0f;
    row[1] = (s.required_access_mask & di::kAccessSpacingGuild) ? 1.0f : 0.0f;
    row[2] = (s.required_access_mask & di::kAccessBeneGesserit) ? 1.0f : 0.0f;
    row[3] = (s.required_access_mask & di::kAccessFremen) ? 1.0f : 0.0f;
    row[4] = (s.required_access_mask & di::kAccessSpiceTrade) ? 1.0f : 0.0f;
    row[5] = (s.required_access_mask & di::kAccessLandsraad) ? 1.0f : 0.0f;
    row[6] = (s.required_access_mask & di::kAccessCity) ? 1.0f : 0.0f;
    row[7] = s.is_combat ? 1.0f : 0.0f;
    row[8] = s.single_occupancy ? 1.0f : 0.0f;
    row[9] = static_cast<float>(s.cost_spice) / 10.0f;
    row[10] = static_cast<float>(s.cost_solari) / 10.0f;
    row[11] = static_cast<float>(s.cost_water) / 5.0f;
    row[12] = static_cast<float>(s.requirement_influence_min) / 3.0f;
    if (s.requirement_influence_faction >= 0 &&
        s.requirement_influence_faction < di::kNumFactions) {
      row[13 + s.requirement_influence_faction] = 1.0f;
    }
    row[17] = static_cast<float>(s.gain_solari) / 10.0f;
    row[18] = static_cast<float>(s.gain_spice) / 10.0f;
    row[19] = static_cast<float>(s.gain_water) / 5.0f;
    row[20] = static_cast<float>(s.gain_troops) / 5.0f;
    row[21] = static_cast<float>(s.gain_shipping) / 3.0f;
    row[22] = static_cast<float>(s.gain_research) / 3.0f;
    row[23] = static_cast<float>(s.draw_cards) / 3.0f;
    row[24] = static_cast<float>(s.draw_intrigue) / 2.0f;
    row[25] = static_cast<float>(s.trash_cards) / 2.0f;
    if (s.gain_influence_faction >= 0 &&
        s.gain_influence_faction < di::kNumFactions) {
      row[26 + s.gain_influence_faction] = 1.0f;
    }
    row[30] = (s.hc_purchase || s.swordmaster || s.mentat || s.foldspace ||
               s.dreadnought || s.tech_negotiation)
                  ? 1.0f
                  : 0.0f;
    row[31] = (s.spice_trade || s.research_spice || s.secrets) ? 1.0f : 0.0f;
  }
  return table;
}

torch::Tensor BuildConflictContentTable() {
  torch::Tensor table = torch::zeros(
      {kFttNumConflictIds + 1, kConflictContentDim},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  float* data = table.data_ptr<float>();
  for (int id = 0; id < kFttNumConflictIds; ++id) {
    const di::ConflictCard& c = di::kConflictCards[id];
    float* row = data + id * kConflictContentDim;
    row[0] = 1.0f;
    row[1] = static_cast<float>(c.tier) / 3.0f;

    auto max_inf = [](const di::ConflictRewardChoice& ch) -> int {
      int total = 0;
      for (const auto& inf : ch.influence) {
        if (inf.amount > 0) total += inf.amount;
      }
      return total;
    };

    const auto& r0 = c.rewards[0];
    for (int k = 0; k < r0.num_choices; ++k) {
      const auto& ch = r0.choices[k];
      row[2] = std::max(row[2], static_cast<float>(ch.vp) / 3.0f);
      row[3] = std::max(row[3], static_cast<float>(ch.spice) / 5.0f);
      row[4] = std::max(row[4], static_cast<float>(ch.solari) / 6.0f);
      row[5] = std::max(row[5], static_cast<float>(ch.intrigue_draws) / 2.0f);
      row[6] = std::max(row[6], static_cast<float>(ch.water) / 2.0f);
      row[7] = std::max(row[7], static_cast<float>(ch.troops) / 2.0f);
      row[8] = std::max(row[8], static_cast<float>(ch.freighter_advances) / 2.0f);
      row[9] = std::max(row[9], static_cast<float>(max_inf(ch)) / 2.0f);
      if (ch.control_arrakeen) row[10] = 1.0f;
      if (ch.control_carthag) row[11] = 1.0f;
      if (ch.control_imperial_basin) row[12] = 1.0f;
    }
    row[13] = (r0.num_choices > 1) ? 1.0f : 0.0f;

    const auto& r1 = c.rewards[1];
    for (int k = 0; k < r1.num_choices; ++k) {
      const auto& ch = r1.choices[k];
      row[14] = std::max(row[14], static_cast<float>(ch.vp) / 3.0f);
      row[15] = std::max(row[15], static_cast<float>(ch.spice) / 5.0f);
      row[16] = std::max(row[16], static_cast<float>(ch.solari) / 6.0f);
      row[17] = std::max(row[17], static_cast<float>(ch.intrigue_draws) / 2.0f);
      row[18] = std::max(row[18], static_cast<float>(ch.water) / 2.0f);
      row[19] = std::max(row[19], static_cast<float>(max_inf(ch)) / 2.0f);
    }
  }
  return table;
}

void ExtractFttStepInput(
    const di::DuneImperiumState& state,
    Player player,
    const std::vector<Action>& legal_actions,
    FttStepInput* out_step,
    dune_semantic::CandidateActionData* out_cand_data,
    std::vector<float>* v5_obs_scratch) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, di::kNumPlayers);
  SPIEL_CHECK_TRUE(out_step != nullptr);

  std::memset(out_step, 0, sizeof(FttStepInput));
  *out_step = FttStepInput{};

  // Compute V5 fixed-semantics public+self tensor (10,445 floats).
  std::vector<float> local_v5_obs;
  std::vector<float>& v5_obs =
      (v5_obs_scratch != nullptr) ? *v5_obs_scratch : local_v5_obs;
  v5_obs.assign(di::kFullPublicInformationV5StateSize, 0.0f);
  state.InformationStateTensorWithAppendix(
      player, di::MarketAppendixMode::kFullPublicInformationV5,
      absl::MakeSpan(v5_obs), di::DeckPoolSemantics::kFixed);

  std::array<uint8_t, kFttActionSpace> is_legal{};
  bool any_intrigue_trash_legal = false;
  bool any_hand_trash_legal = false;
  for (Action a : legal_actions) {
    if (a >= 0 && a < kFttActionSpace) {
      is_legal[a] = 1;
      if (a >= di::kActionIntrigueChoiceTrashIntrigue0 &&
          a < di::kActionIntrigueChoiceTrashIntrigue0 + 20) {
        any_intrigue_trash_legal = true;
      }
      if (a >= di::kActionTrashHandCard0 &&
          a < di::kActionTrashInPlayCard0 + di::kTrashActionCardSpan) {
        any_hand_trash_legal = true;
      }
    }
  }

  // Public supply counts (never touched by ResampleFromInfostate).
  const int liaison_rem = state.GetReserveSupplyArrakisLiaisonForTesting();
  const int tsmf_rem = state.GetReserveSupplyTsmfForTesting();

  // Check whether each player has Guild Bankers revealed from v5_obs.
  auto player_has_guild_bankers_revealed = [&](int slot) -> bool {
    if (slot == 0) {
      return v5_obs[kV5SelfPilesOffset + 4 * kFttNumCardIds + di::kCardGuildBankers] > 0.0f;
    }
    return v5_obs[kV5OppRevealedOffset + (slot - 1) * kFttNumCardIds + di::kCardGuildBankers] > 0.0f;
  };

  // 1. Player fields (rel 0..3).
  for (int slot = 0; slot < di::kNumPlayers; ++slot) {
    out_step->player_leader_ids[slot] = ArgmaxOneHotOrFallback(
        &v5_obs[kV5LeaderOneHotOffset + slot * kFttNumLeaderIds],
        kFttNumLeaderIds, kFttNumLeaderIds);
    out_step->player_helena_reserve_ids[slot] = ArgmaxOneHotOrFallback(
        &v5_obs[kV5HelenaReservedOffset + slot * kFttNumCardIds],
        kFttNumCardIds, kFttNumCardIds);
    for (int t = 0; t < 4; ++t) {
      out_step->player_known_topdeck_ids[slot][t] = ArgmaxOneHotOrFallback(
          &v5_obs[kV5OrderedTopdeckOffset + (slot * 4 + t) * (kFttNumCardIds + 1)],
          kFttNumCardIds + 1, kFttNumCardIds);
    }

    const int pbase = kV5PerPlayerScalarsOffset + slot * kV5ObsPerPlayerScalars;
    float* ps = out_step->player_scalars[slot];
    ps[0] = v5_obs[pbase + 0];  // vp / 20
    ps[1] = v5_obs[pbase + 1];  // spice / 30
    ps[2] = v5_obs[pbase + 3];  // solari / 30
    ps[3] = v5_obs[pbase + 2] + v5_obs[kV5WaterOverflowOffset + slot];  // water / 10 (unclamped)
    ps[4] = v5_obs[pbase + 16]; // troops_garrison / 12
    ps[5] = v5_obs[pbase + 17]; // troops_in_combat / 12
    ps[6] = v5_obs[pbase + 18]; // dreadnoughts_in_garrison / 2
    ps[7] = v5_obs[pbase + 19]; // dreadnoughts_in_combat / 2
    ps[8] = v5_obs[pbase + 5];  // agents_remaining / 4
    ps[9] = v5_obs[pbase + 6];  // swordmaster_owned
    ps[10] = v5_obs[pbase + 7]; // high_council_owned
    ps[11] = v5_obs[pbase + 8]; // mentat_available_this_round
    ps[12] = v5_obs[pbase + 4]; // persuasion / 20
    ps[13] = v5_obs[pbase + 24] + v5_obs[pbase + 25]; // combat_intrigue + combat_card bonus / 20
    ps[14] = v5_obs[pbase + 10]; // shipping_level / 3
    ps[15] = v5_obs[pbase + 11]; // tleilaxu_track / 7
    ps[16] = v5_obs[pbase + 12]; // research_col / 8
    ps[17] = v5_obs[pbase + 13]; // research_row / 2
    ps[18] = v5_obs[pbase + 14]; // specimens / 12
    ps[19] = v5_obs[pbase + 15]; // tech_negotiators / 12
    ps[20] = v5_obs[kV5GeneticMarkersOffset + slot * 2 + 0];
    ps[21] = v5_obs[kV5GeneticMarkersOffset + slot * 2 + 1];
    for (int f = 0; f < di::kNumFactions; ++f) {
      ps[22 + f] = v5_obs[kV5InfluenceOffset + slot * di::kNumFactions + f];
    }
    ps[26] = v5_obs[pbase + 20]; // hand_count / 15
    ps[27] = v5_obs[pbase + 22]; // draw_count / 25
    ps[28] = v5_obs[pbase + 23]; // discard_count / 25
    ps[29] = (slot == 0) ? v5_obs[pbase + 21]
                         : v5_obs[kV5OppIntrigueCountOffset + (slot - 1)]; // intrigue_count / 10
    ps[30] = v5_obs[pbase + 9];  // revealed
    ps[31] = v5_obs[pbase + 26]; // combat_done (passed)
    ps[32] = v5_obs[kV5CombatStrengthOffset + slot]; // total combat strength / 40

    const int persuasion = static_cast<int>(std::lround(v5_obs[pbase + 4] * 20.0f));
    const int solari = static_cast<int>(std::lround(v5_obs[pbase + 3] * 30.0f));
    const int tsmf_cost = player_has_guild_bankers_revealed(slot) ? 6 : 9;
    ps[33] = (tsmf_rem > 0 && persuasion >= tsmf_cost) ? 1.0f : 0.0f;
    ps[34] = (v5_obs[pbase + 6] < 0.5f && solari >= 8) ? 1.0f : 0.0f;
    ps[35] = (v5_obs[pbase + 7] < 0.5f && solari >= 5) ? 1.0f : 0.0f;

    std::memcpy(out_step->player_tech_owned[slot],
                &v5_obs[kV5TechOwnedOffset + slot * kFttNumTechIds],
                kFttNumTechIds * sizeof(float));
    std::memcpy(out_step->player_tech_flipped[slot],
                &v5_obs[kV5TechFlippedOffset + slot * kFttNumTechIds],
                kFttNumTechIds * sizeof(float));
  }

  // Self 5 card bags & self intrigue bag.
  std::memcpy(out_step->player_self_card_bags,
              &v5_obs[kV5SelfPilesOffset],
              5 * kFttNumCardIds * sizeof(float));
  std::memcpy(out_step->self_intrigue_bag,
              &v5_obs[kV5SelfIntrigueOffset],
              kFttNumIntrigueIds * sizeof(float));

  // Opponent 4 card bags (owned_pool, public_discard, public_draw_pool, revealed)
  // plus V4 guaranteed known hand & Ilesa public candidates.
  for (int opp = 0; opp < 3; ++opp) {
    const int dp_base = kV5OppDeckPoolOffset + opp * kV5OppDeckPoolStride;
    std::memcpy(out_step->player_opp_card_bags[opp][0], &v5_obs[dp_base + 0 * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_step->player_opp_card_bags[opp][1], &v5_obs[dp_base + 1 * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_step->player_opp_card_bags[opp][2], &v5_obs[dp_base + 2 * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_step->player_opp_card_bags[opp][3],
                &v5_obs[kV5OppRevealedOffset + opp * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_step->opp_known_hand_bags[opp],
                &v5_obs[kV5OppKnownHandOffset + opp * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_step->opp_ilesa_candidates[opp],
                &v5_obs[kV5OppIlesaCandidatesOffset + opp * kFttNumCardIds],
                kFttNumCardIds * sizeof(float));
  }

  // Self-hand combined access mask from v5_obs for space reachability indicator.
  uint32_t self_hand_access_mask = 0u;
  for (int c = 0; c < kFttNumCardIds; ++c) {
    if (out_step->player_self_card_bags[0][c] > 0.0f) {
      self_hand_access_mask |= di::kImperiumCards[c].access_mask;
    }
  }
  int self_influence[di::kNumFactions] = {0, 0, 0, 0};
  for (int f = 0; f < di::kNumFactions; ++f) {
    self_influence[f] = static_cast<int>(std::lround(out_step->player_scalars[0][22 + f] * 6.0f));
  }

  // 2. Board spaces (22 x 14).
  for (int s = 0; s < kFttNumSpaceIds; ++s) {
    float* sp = out_step->space_scalars[s];
    std::memcpy(&sp[0], &v5_obs[kV5BoardOccupancyOffset + s * 5], 5 * sizeof(float));
    sp[5] = v5_obs[kV5VoiceBlockedOffset + s];
    if (s >= 15 && s <= 17) {
      sp[6] = v5_obs[kV5BonusSpiceOffset + (s - 15)] * 9.0f / 10.0f;
    }
    int zone = -1;
    if (s == 18) zone = 0;
    else if (s == 19) zone = 1;
    else if (s == 15) zone = 2;
    if (zone >= 0) {
      std::memcpy(&sp[7], &v5_obs[kV5ConflictZoneControlOffset + zone * 5],
                  5 * sizeof(float));
    }
    sp[12] = is_legal[di::kActionAgentSpaceConspire + s] ? 1.0f : 0.0f;

    const di::AgentSpace& space_def = di::kBoardSpaces[s];
    const bool has_access =
        (space_def.required_access_mask == di::kAccessNone) ||
        ((self_hand_access_mask & space_def.required_access_mask) != 0u);
    const bool has_inf =
        (space_def.requirement_influence_min <= 0) ||
        (space_def.requirement_influence_faction >= 0 &&
         space_def.requirement_influence_faction < di::kNumFactions &&
         self_influence[space_def.requirement_influence_faction] >=
             space_def.requirement_influence_min);
    sp[13] = (has_access && has_inf) ? 1.0f : 0.0f;
  }

  // Self resources from v5_obs.
  const int self_persuasion =
      static_cast<int>(std::lround(out_step->player_scalars[0][12] * 20.0f));
  const int self_spice =
      static_cast<int>(std::lround(out_step->player_scalars[0][1] * 30.0f));
  const int self_specimens =
      static_cast<int>(std::lround(out_step->player_scalars[0][18] * 12.0f));
  const int self_tech_neg =
      static_cast<int>(std::lround(out_step->player_scalars[0][19] * 12.0f));
  const float self_topdeck_acquire = v5_obs[kV5TopdeckAcquireOffset + 0];
  const bool self_guild_bankers = player_has_guild_bankers_revealed(0);

  // 3. Imperium Row (5 slots).
  for (int slot = 0; slot < 5; ++slot) {
    const int cid = ArgmaxOneHotOrFallback(
        &v5_obs[kV5ImperiumMarketSlotsOffset + slot * (kFttNumCardIds + 1)],
        kFttNumCardIds + 1, kFttNumCardIds);
    out_step->market_card_ids[slot] = cid;
    float* ms = out_step->market_scalars[slot];
    if (cid >= kFttNumCardIds) {
      ms[0] = 1.0f;
    } else {
      int eff_cost = di::kImperiumCards[cid].persuasion_cost;
      if (self_guild_bankers && cid == di::kCardTheSpiceMustFlow) {
        eff_cost = std::max(0, eff_cost - 3);
      }
      ms[0] = 0.0f;
      ms[1] = (self_persuasion >= eff_cost) ? 1.0f : 0.0f;
      ms[2] = (is_legal[di::kActionBuyImperiumRow0 + slot] ||
               is_legal[di::kActionIntrigueChoiceImperiumRow0 + slot] ||
               is_legal[di::kActionIntrigueChoiceImperiumRowTop0 + slot])
                  ? 1.0f
                  : 0.0f;
      ms[3] = static_cast<float>(eff_cost) / 10.0f;
      ms[4] = self_topdeck_acquire;
      ms[5] = static_cast<float>(slot) / 5.0f;
    }
  }

  // 4. Reserve supplies (0=Liaison, 1=TSMF).
  {
    float* rl = out_step->reserve_scalars[0];
    rl[0] = (liaison_rem <= 0) ? 1.0f : 0.0f;
    rl[1] = (liaison_rem > 0 && self_persuasion >= 2) ? 1.0f : 0.0f;
    rl[2] = (is_legal[di::kActionBuyReserveArrakisLiaison] ||
             is_legal[di::kActionIntrigueChoiceImperiumRow0 + 5] ||
             is_legal[di::kActionIntrigueChoiceImperiumRowTop0 + 5])
                ? 1.0f
                : 0.0f;
    rl[3] = 0.2f;
    rl[4] = self_topdeck_acquire;
    rl[5] = std::min(1.0f, static_cast<float>(liaison_rem) / 8.0f);

    const int tsmf_cost = self_guild_bankers ? 6 : 9;
    float* rt = out_step->reserve_scalars[1];
    rt[0] = (tsmf_rem <= 0) ? 1.0f : 0.0f;
    rt[1] = (tsmf_rem > 0 && self_persuasion >= tsmf_cost) ? 1.0f : 0.0f;
    rt[2] = is_legal[di::kActionBuyReserveTheSpiceMustFlow] ? 1.0f : 0.0f;
    rt[3] = static_cast<float>(tsmf_cost) / 10.0f;
    rt[4] = self_topdeck_acquire;
    rt[5] = std::min(1.0f, static_cast<float>(tsmf_rem) / 10.0f);
  }

  // 5. Tleilaxu Row + Reclaimed Forces (0=Reclaimed Forces, 1..2=Row 0..1).
  {
    out_step->tleilaxu_imp_card_ids[0] = kFttNumCardIds;
    float* rf = out_step->tleilaxu_scalars[0];
    rf[0] = 0.0f;
    rf[1] = (self_specimens >= di::kTleilaxuCards[0].specimen_cost) ? 1.0f : 0.0f;
    rf[2] = is_legal[di::kActionTleilaxuAcquire0] ? 1.0f : 0.0f;
    rf[3] = static_cast<float>(di::kTleilaxuCards[0].specimen_cost) / 10.0f;
    rf[4] = 1.0f;
    rf[5] = 0.0f;

    for (int slot = 0; slot < di::kTleilaxuMarketNumSlots; ++slot) {
      const int local_id = ArgmaxOneHotOrFallback(
          &v5_obs[kV5TleilaxuMarketSlotsOffset + slot * di::kTleilaxuMarketSlotTotalDim],
          di::kTleilaxuMarketSlotTotalDim, di::kNumTleilaxuCardIds);
      float* ts = out_step->tleilaxu_scalars[slot + 1];
      if (local_id >= 1 && local_id < di::kNumTleilaxuCardIds) {
        const int imp_id = di::kTleilaxuCards[local_id].imperium_card_id;
        out_step->tleilaxu_imp_card_ids[slot + 1] =
            (imp_id >= 0 && imp_id < kFttNumCardIds) ? imp_id : kFttNumCardIds;
        const int cost = di::kTleilaxuCards[local_id].specimen_cost;
        ts[0] = 0.0f;
        ts[1] = (self_specimens >= cost) ? 1.0f : 0.0f;
        ts[2] = is_legal[di::kActionTleilaxuAcquire0 + 1 + slot] ? 1.0f : 0.0f;
        ts[3] = static_cast<float>(cost) / 10.0f;
        ts[4] = 0.0f;
        ts[5] = 0.0f;
      } else {
        out_step->tleilaxu_imp_card_ids[slot + 1] = kFttNumCardIds;
        ts[0] = 1.0f;
      }
    }
  }

  // 6. Tech Market (3 slots).
  const int pending_tech_disc =
      static_cast<int>(std::lround(v5_obs[kV5PendingTechCostOffset + 0] * 10.0f));
  for (int slot = 0; slot < di::kNumTechStacks; ++slot) {
    const int tid = ArgmaxOneHotOrFallback(
        &v5_obs[kV5TechMarketOffset + slot * kFttNumTechIds],
        kFttNumTechIds, kFttNumTechIds);
    out_step->tech_ids[slot] = tid;
    float* ts = out_step->tech_scalars[slot];
    ts[1] = v5_obs[kV5TechStackSizesOffset + slot];
    if (tid >= kFttNumTechIds) {
      ts[0] = 1.0f;
    } else {
      const int base_cost = di::kTechTiles[tid].spice_cost;
      const int eff_cost =
          std::max(0, std::max(0, base_cost - pending_tech_disc) - self_tech_neg);
      const bool legal_buy =
          is_legal[di::kActionTechAcquire0 + slot] ||
          is_legal[di::kActionTechAcquireWithSolari0 + slot] ||
          is_legal[di::kActionIntrigueChoiceTech0 + slot];
      ts[0] = 0.0f;
      ts[2] = static_cast<float>(eff_cost) / 10.0f;
      ts[3] = legal_buy ? 1.0f : 0.0f;
      ts[4] = (self_spice >= eff_cost || legal_buy) ? 1.0f : 0.0f;
      ts[5] = v5_obs[kV5PendingTechCostOffset + 0];
    }
  }

  // 7. Faction tracks (4 x 18).
  for (int f = 0; f < di::kNumFactions; ++f) {
    float* fs = out_step->faction_scalars[f];
    for (int slot = 0; slot < di::kNumPlayers; ++slot) {
      fs[slot] = v5_obs[kV5InfluenceOffset + slot * di::kNumFactions + f];
    }
    bool any_alliance = false;
    for (int slot = 0; slot < di::kNumPlayers; ++slot) {
      const float owned = v5_obs[kV5AllianceOffset + f * di::kNumPlayers + slot];
      fs[5 + slot] = owned;
      if (owned > 0.5f) any_alliance = true;
    }
    fs[4] = any_alliance ? 0.0f : 1.0f;
    for (int slot = 0; slot < di::kNumPlayers; ++slot) {
      fs[9 + slot] = v5_obs[kV5TessiaTokensOffset + slot * di::kNumFactions + f];
      const int vbase = kV5VladimirSecretOffset + slot * 2 * di::kNumFactions;
      fs[13 + slot] = std::min(1.0f, v5_obs[vbase + f] + v5_obs[vbase + di::kNumFactions + f]);
    }
    fs[17] = (fs[0] * 6.0f >= 1.99f) ? 1.0f : 0.0f;
  }

  // 8. Conflict & Combat Arena (36 floats).
  out_step->active_conflict_id = ArgmaxOneHotOrFallback(
      &v5_obs[kV5CurrentConflictOffset], kFttNumConflictIds, kFttNumConflictIds);
  std::memcpy(&out_step->conflict_scalars[0],
              &v5_obs[kV5ConsumedConflictsOffset],
              kFttNumConflictIds * sizeof(float));
  const int round_idx = ArgmaxOneHotOrFallback(
      &v5_obs[kV5RoundOffset], di::kMaxRounds + 1, 0);
  int tier = (out_step->active_conflict_id < kFttNumConflictIds)
                 ? di::kConflictCards[out_step->active_conflict_id].tier
                 : (round_idx >= 8 ? 3 : (round_idx >= 4 ? 2 : 1));
  out_step->conflict_scalars[22] = static_cast<float>(tier) / 3.0f;
  float max_str = 0.0f;
  int max_count = 0;
  for (int slot = 0; slot < di::kNumPlayers; ++slot) {
    const float str_norm20 = std::min(1.0f, v5_obs[kV5CombatStrengthOffset + slot] * 2.0f);
    out_step->conflict_scalars[23 + slot] = str_norm20;
    out_step->conflict_scalars[27 + slot] = v5_obs[kV5CombatPassedOffset + slot];
    if (str_norm20 > max_str + 1e-6f) {
      max_str = str_norm20;
      max_count = 1;
    } else if (str_norm20 > 1e-6f && std::abs(str_norm20 - max_str) <= 1e-6f) {
      ++max_count;
    }
  }
  for (int slot = 0; slot < di::kNumPlayers; ++slot) {
    const float s = out_step->conflict_scalars[23 + slot];
    if (s <= 1e-6f) {
      out_step->conflict_scalars[31 + slot] = 0.0f;
    } else if (std::abs(s - max_str) <= 1e-6f) {
      out_step->conflict_scalars[31 + slot] = (max_count == 1) ? 1.0f : 0.5f;
    } else {
      out_step->conflict_scalars[31 + slot] = 0.25f;
    }
  }
  out_step->conflict_scalars[35] =
      (out_step->active_conflict_id < kFttNumConflictIds) ? 1.0f : 0.0f;

  // 9. Self-Hand Card Slots (8 canonical sorted distinct card IDs).
  int hand_slot = 0;
  for (int cid = 0; cid < kFttNumCardIds && hand_slot < 8; ++cid) {
    const float bag_val = out_step->player_self_card_bags[0][cid];
    if (bag_val > 0.0f) {
      const int cnt = std::max(1, static_cast<int>(std::lround(bag_val * 8.0f)));
      out_step->hand_slot_card_ids[hand_slot] = cid;
      float* hs = out_step->hand_slot_scalars[hand_slot];
      hs[0] = 1.0f;
      hs[1] = std::min(1.0f, static_cast<float>(cnt) / 4.0f);
      hs[2] = (is_legal[di::kActionSelectAgentCard0 + cid] ||
               is_legal[di::kActionSelectGraftPartner0 + cid] ||
               (cid == di::kCardKwisatzHaderach && is_legal[di::kActionPlayKwisatzHaderach]))
                  ? 1.0f
                  : 0.0f;
      hs[3] = is_legal[di::kActionTrashHandCard0 + cid] ? 1.0f : 0.0f;
      hs[4] = static_cast<float>(hand_slot) / 8.0f;
      hs[5] = 0.0f;
      ++hand_slot;
    }
  }

  // 10. Self-Intrigue Card Slots (4 canonical sorted distinct intrigue IDs).
  std::array<uint8_t, kFttNumIntrigueIds> intrigue_trash_legal_by_id{};
  if (any_intrigue_trash_legal) {
    // Only reads self's own intrigue hand (never resampled by ResampleFromInfostate).
    const auto& self_intrigues = state.GetIntrigueHandForTesting(player);
    for (int idx = 0; idx < static_cast<int>(self_intrigues.size()) && idx < 20; ++idx) {
      if (is_legal[di::kActionIntrigueChoiceTrashIntrigue0 + idx]) {
        const int iid = self_intrigues[idx];
        if (iid >= 0 && iid < kFttNumIntrigueIds) {
          intrigue_trash_legal_by_id[iid] = 1;
        }
      }
    }
  }
  int intr_slot = 0;
  for (int iid = 0; iid < kFttNumIntrigueIds && intr_slot < 4; ++iid) {
    const float bag_val = out_step->self_intrigue_bag[iid];
    if (bag_val > 0.0f) {
      const int cnt = std::max(1, static_cast<int>(std::lround(bag_val * 10.0f)));
      out_step->intrigue_slot_ids[intr_slot] = iid;
      float* is = out_step->intrigue_slot_scalars[intr_slot];
      is[0] = 1.0f;
      is[1] = std::min(1.0f, static_cast<float>(cnt) / 4.0f);
      is[2] = (is_legal[di::kActionPlayIntriguePlotCard0 + iid] ||
               is_legal[di::kActionPlayIntrigueCombatCard0 + iid])
                  ? 1.0f
                  : 0.0f;
      is[3] = intrigue_trash_legal_by_id[iid] ? 1.0f : 0.0f;
      is[4] = static_cast<float>(di::kIntrigueCards[iid].type) / 2.0f;
      is[5] = 0.0f;
      ++intr_slot;
    }
  }

  // 11. Global & Pending Context (field 56).
  const int graft_card = ArgmaxOneHotOrFallback(
      &v5_obs[kV5PendingGraftPrimaryOffset], kFttNumCardIds + 1, kFttNumCardIds);
  const int private_top_card = ArgmaxOneHotOrFallback(
      &v5_obs[kV5PrivateKnownImperiumOffset], kFttNumCardIds, kFttNumCardIds);
  const int self_ilesa_card = ArgmaxOneHotOrFallback(
      &v5_obs[kV5IlesaHiddenOffset], kFttNumCardIds, kFttNumCardIds);
  if (graft_card < kFttNumCardIds) {
    out_step->global_pending_card_id = graft_card;
  } else if (private_top_card < kFttNumCardIds) {
    out_step->global_pending_card_id = private_top_card;
  } else {
    out_step->global_pending_card_id = self_ilesa_card;
  }

  for (int s = 0; s < 2; ++s) {
    out_step->global_pending_intrigue_ids[s] = ArgmaxOneHotOrFallback(
        &v5_obs[kV5PendingHundroOffersOffset + s * (kFttNumIntrigueIds + 1)],
        kFttNumIntrigueIds + 1, kFttNumIntrigueIds);
    out_step->global_pending_intrigue_ids[2 + s] = ArgmaxOneHotOrFallback(
        &v5_obs[kV5PendingCeremonyOffersOffset + s * (kFttNumIntrigueIds + 1)],
        kFttNumIntrigueIds + 1, kFttNumIntrigueIds);
  }

  float* gs = out_step->global_scalars;
  gs[0] = static_cast<float>(round_idx) / 10.0f;
  std::memcpy(&gs[1], &v5_obs[kV5PhaseOffset], 10 * sizeof(float));
  std::memcpy(&gs[11], &v5_obs[kV5CurrentPlayerOffset], 4 * sizeof(float));
  std::memcpy(&gs[15], &v5_obs[kV5FirstPlayerOffset], 4 * sizeof(float));
  gs[19] = v5_obs[kV5PerPlayerScalarsOffset + 8]; // mentat_available
  gs[20] = std::min(1.0f, static_cast<float>(legal_actions.size()) / 50.0f);
  std::memcpy(&gs[21], &v5_obs[kV5PendingIntrigueRoleOffset], 104 * sizeof(float));
  std::memcpy(&gs[125], &v5_obs[kV5QueuedDrawsOffset], 4 * sizeof(float));
  gs[129] = v5_obs[kV5PerPlayerScalarsOffset + 30]; // pending SM
  gs[130] = v5_obs[kV5PerPlayerScalarsOffset + 31]; // pending HC
  gs[131] = v5_obs[kV5PerPlayerScalarsOffset + 32]; // pending Dreadnought
  gs[132] = v5_obs[kV5PerPlayerScalarsOffset + 33]; // pending Tech Negotiation
  gs[133] = v5_obs[kV5PerPlayerScalarsOffset + 34]; // pending control bonus
  gs[134] = v5_obs[kV5PerPlayerScalarsOffset + 35]; // pending research spice
  gs[135] = v5_obs[kV5PerPlayerScalarsOffset + 36]; // pending secrets
  gs[136] = v5_obs[kV5PerPlayerScalarsOffset + 37]; // pending scarab
  std::memcpy(&gs[137], &v5_obs[kV5PendingTechCostOffset], 4 * sizeof(float));
  gs[141] = (is_legal[di::kActionShippingAdvance] || is_legal[di::kActionShippingRecall])
                ? 1.0f
                : 0.0f;
  gs[142] = (is_legal[di::kActionShippingLevel1Spice] ||
             is_legal[di::kActionShippingLevel1Dividends])
                ? 1.0f
                : 0.0f;
  gs[143] = (is_legal[di::kActionShippingInfluenceEmperor] ||
             is_legal[di::kActionShippingInfluenceSpacingGuild] ||
             is_legal[di::kActionShippingInfluenceBeneGesserit] ||
             is_legal[di::kActionShippingInfluenceFremen])
                ? 1.0f
                : 0.0f;
  gs[144] = (state.pending_shipping_player() == player &&
             state.pending_shipping_needs_tech_choice())
                ? 1.0f
                : 0.0f;
  gs[145] = (is_legal[di::kActionShippingTroopDeploy0] ||
             is_legal[di::kActionShippingTroopDeploy1] ||
             is_legal[di::kActionShippingTroopDeploy2] ||
             is_legal[di::kActionShippingTroopDeploy3])
                ? 1.0f
                : 0.0f;
  gs[146] = v5_obs[kV5FirstTleilaxu4Offset];
  gs[147] = (ArgmaxOneHotOrFallback(&v5_obs[kV5HundroTopOffset],
                                    kFttNumIntrigueIds, kFttNumIntrigueIds) <
             kFttNumIntrigueIds)
                ? 1.0f
                : 0.0f;
  gs[148] = (private_top_card < kFttNumCardIds) ? 1.0f : 0.0f;
  gs[149] = (self_ilesa_card < kFttNumCardIds) ? 1.0f : 0.0f;
  gs[150] = v5_obs[kV5DeferredPersuasionOffset + 0];
  gs[151] = v5_obs[kV5TopdeckAcquireOffset + 0];
  gs[152] = v5_obs[kV5PerPlayerScalarsOffset + 27]; // atomics_used
  gs[153] = v5_obs[kV5PerPlayerScalarsOffset + 28]; // vladimir_revealed
  gs[154] = v5_obs[kV5OppIlesaOccupiedOffset + 0];
  gs[155] = v5_obs[kV5OppIlesaOccupiedOffset + 1];
  gs[156] = v5_obs[kV5OppIlesaOccupiedOffset + 2];
  gs[157] = is_legal[di::kActionEndTurn] ? 1.0f : 0.0f;
  gs[158] = (is_legal[di::kActionAgentPass] || is_legal[di::kActionReveal] ||
             is_legal[di::kActionCombatPass])
                ? 1.0f
                : 0.0f;
  gs[159] = (is_legal[di::kActionTrashSkip] || any_hand_trash_legal) ? 1.0f : 0.0f;

  if (out_cand_data != nullptr) {
    dune_semantic::ExtractCandidateDescriptors(
        state, legal_actions, out_cand_data,
        dune_semantic::kDescriptorSchemaVersionV5);
  }
}

void ExtractFttPrivilegedOverlay(
    const di::DuneImperiumState& state,
    Player player,
    FttPrivilegedOverlay* out_priv) {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, di::kNumPlayers);
  SPIEL_CHECK_TRUE(out_priv != nullptr);

  std::memset(out_priv, 0, sizeof(FttPrivilegedOverlay));
  *out_priv = FttPrivilegedOverlay{};

  const std::vector<float> vrpo = state.VrpoCentralCriticTensor(player);
  SPIEL_CHECK_EQ(static_cast<int>(vrpo.size()), di::kVrpoCentralCriticTensorSize);

  for (int opp = 0; opp < di::kNumPlayers - 1; ++opp) {
    const int base =
        di::kVrpoCentralActorPrefixSize + opp * di::kVrpoCentralPrivateAppendixSize;
    std::memcpy(out_priv->opp_private_card_bags[opp][0],
                &vrpo[base + di::kVrpoAppendixHandOffset],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_priv->opp_private_card_bags[opp][1],
                &vrpo[base + di::kVrpoAppendixDrawOffset],
                kFttNumCardIds * sizeof(float));
    std::memcpy(out_priv->opp_intrigue_bags[opp],
                &vrpo[base + di::kVrpoAppendixIntrigueHandOffset],
                kFttNumIntrigueIds * sizeof(float));
    out_priv->opp_ilesa_set_aside_ids[opp] = ArgmaxOneHotOrFallback(
        &vrpo[base + di::kVrpoAppendixIlesaSetAsideOffset],
        kFttNumCardIds, kFttNumCardIds);
    for (int f = 0; f < di::kNumFactions; ++f) {
      const float first = vrpo[base + di::kVrpoAppendixVladimirFirstOffset + f];
      const float second = vrpo[base + di::kVrpoAppendixVladimirSecondOffset + f];
      out_priv->opp_vladimir_secrets[opp][f] = std::min(1.0f, first + second);
    }
  }
}

int MapActionToFieldIndex(
    const di::DuneImperiumState& state,
    Player player,
    Action action,
    const FttStepInput& step_input) {
  return MapActionToFieldIndexImpl(
      &state, player, action, step_input, -1, -1, nullptr);
}

FttStepBatch FttStepBatch::To(torch::Device device, bool non_blocking) const {
  FttStepBatch out;
  auto mv = [&](const torch::Tensor& t) -> torch::Tensor {
    return t.defined() ? t.to(device, non_blocking) : t;
  };
  out.player_leader_ids = mv(player_leader_ids);
  out.player_helena_reserve_ids = mv(player_helena_reserve_ids);
  out.player_known_topdeck_ids = mv(player_known_topdeck_ids);
  out.player_scalars = mv(player_scalars);
  out.player_self_card_bags = mv(player_self_card_bags);
  out.player_opp_card_bags = mv(player_opp_card_bags);
  out.opp_known_hand_bags = mv(opp_known_hand_bags);
  out.opp_ilesa_candidates = mv(opp_ilesa_candidates);
  out.player_tech_owned = mv(player_tech_owned);
  out.player_tech_flipped = mv(player_tech_flipped);
  out.self_intrigue_bag = mv(self_intrigue_bag);
  out.space_scalars = mv(space_scalars);
  out.market_card_ids = mv(market_card_ids);
  out.market_scalars = mv(market_scalars);
  out.reserve_scalars = mv(reserve_scalars);
  out.tleilaxu_imp_card_ids = mv(tleilaxu_imp_card_ids);
  out.tleilaxu_scalars = mv(tleilaxu_scalars);
  out.tech_ids = mv(tech_ids);
  out.tech_scalars = mv(tech_scalars);
  out.faction_scalars = mv(faction_scalars);
  out.active_conflict_id = mv(active_conflict_id);
  out.conflict_scalars = mv(conflict_scalars);
  out.hand_slot_card_ids = mv(hand_slot_card_ids);
  out.hand_slot_scalars = mv(hand_slot_scalars);
  out.intrigue_slot_ids = mv(intrigue_slot_ids);
  out.intrigue_slot_scalars = mv(intrigue_slot_scalars);
  out.global_pending_card_id = mv(global_pending_card_id);
  out.global_pending_intrigue_ids = mv(global_pending_intrigue_ids);
  out.global_scalars = mv(global_scalars);
  return out;
}

FttPrivilegedBatch FttPrivilegedBatch::To(
    torch::Device device, bool non_blocking) const {
  FttPrivilegedBatch out;
  auto mv = [&](const torch::Tensor& t) -> torch::Tensor {
    return t.defined() ? t.to(device, non_blocking) : t;
  };
  out.opp_private_card_bags = mv(opp_private_card_bags);
  out.opp_intrigue_bags = mv(opp_intrigue_bags);
  out.opp_ilesa_set_aside_ids = mv(opp_ilesa_set_aside_ids);
  out.opp_vladimir_secrets = mv(opp_vladimir_secrets);
  return out;
}

FttPackedCandidates FttPackedCandidates::To(
    torch::Device device, bool non_blocking) const {
  FttPackedCandidates out;
  auto mv = [&](const torch::Tensor& t) -> torch::Tensor {
    return t.defined() ? t.to(device, non_blocking) : t;
  };
  out.row_idx = mv(row_idx);
  out.action_id = mv(action_id);
  out.field_idx = mv(field_idx);
  out.sem_feats = mv(sem_feats);
  out.card_id = mv(card_id);
  out.space_id = mv(space_id);
  out.v5_ctx = mv(v5_ctx);
  out.v5_item_id = mv(v5_item_id);
  out.row_offsets = row_offsets;
  out.row_offsets_dev = mv(row_offsets_dev);
  return out;
}

FttStepBatch PackFttStepBatch(const std::vector<const FttStepInput*>& steps) {
  FttStepBatch out;
  out.player_leader_ids = PackFixedArrayField(
      steps, {4}, torch::kInt64,
      [](const FttStepInput* s) { return s->player_leader_ids; });
  out.player_helena_reserve_ids = PackFixedArrayField(
      steps, {4}, torch::kInt64,
      [](const FttStepInput* s) { return s->player_helena_reserve_ids; });
  out.player_known_topdeck_ids = PackFixedArrayField(
      steps, {4, 4}, torch::kInt64,
      [](const FttStepInput* s) { return s->player_known_topdeck_ids; });
  out.player_scalars = PackFixedArrayField(
      steps, {4, kFttPlayerScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->player_scalars; });
  out.player_self_card_bags = PackFixedArrayField(
      steps, {5, kFttNumCardIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->player_self_card_bags; });
  out.player_opp_card_bags = PackFixedArrayField(
      steps, {3, 4, kFttNumCardIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->player_opp_card_bags; });
  out.opp_known_hand_bags = PackFixedArrayField(
      steps, {3, kFttNumCardIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->opp_known_hand_bags; });
  out.opp_ilesa_candidates = PackFixedArrayField(
      steps, {3, kFttNumCardIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->opp_ilesa_candidates; });
  out.player_tech_owned = PackFixedArrayField(
      steps, {4, kFttNumTechIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->player_tech_owned; });
  out.player_tech_flipped = PackFixedArrayField(
      steps, {4, kFttNumTechIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->player_tech_flipped; });
  out.self_intrigue_bag = PackFixedArrayField(
      steps, {kFttNumIntrigueIds}, torch::kFloat32,
      [](const FttStepInput* s) { return s->self_intrigue_bag; });
  out.space_scalars = PackFixedArrayField(
      steps, {22, kFttSpaceScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->space_scalars; });
  out.market_card_ids = PackFixedArrayField(
      steps, {5}, torch::kInt64,
      [](const FttStepInput* s) { return s->market_card_ids; });
  out.market_scalars = PackFixedArrayField(
      steps, {5, kFttMarketScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->market_scalars; });
  out.reserve_scalars = PackFixedArrayField(
      steps, {2, kFttMarketScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->reserve_scalars; });
  out.tleilaxu_imp_card_ids = PackFixedArrayField(
      steps, {3}, torch::kInt64,
      [](const FttStepInput* s) { return s->tleilaxu_imp_card_ids; });
  out.tleilaxu_scalars = PackFixedArrayField(
      steps, {3, kFttMarketScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->tleilaxu_scalars; });
  out.tech_ids = PackFixedArrayField(
      steps, {3}, torch::kInt64,
      [](const FttStepInput* s) { return s->tech_ids; });
  out.tech_scalars = PackFixedArrayField(
      steps, {3, kFttMarketScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->tech_scalars; });
  out.faction_scalars = PackFixedArrayField(
      steps, {4, kFttFactionScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->faction_scalars; });
  out.active_conflict_id = PackFixedArrayField(
      steps, {}, torch::kInt64,
      [](const FttStepInput* s) { return &s->active_conflict_id; });
  out.conflict_scalars = PackFixedArrayField(
      steps, {kFttConflictScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->conflict_scalars; });
  out.hand_slot_card_ids = PackFixedArrayField(
      steps, {8}, torch::kInt64,
      [](const FttStepInput* s) { return s->hand_slot_card_ids; });
  out.hand_slot_scalars = PackFixedArrayField(
      steps, {8, kFttHandIntrigueScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->hand_slot_scalars; });
  out.intrigue_slot_ids = PackFixedArrayField(
      steps, {4}, torch::kInt64,
      [](const FttStepInput* s) { return s->intrigue_slot_ids; });
  out.intrigue_slot_scalars = PackFixedArrayField(
      steps, {4, kFttHandIntrigueScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->intrigue_slot_scalars; });
  out.global_pending_card_id = PackFixedArrayField(
      steps, {}, torch::kInt64,
      [](const FttStepInput* s) { return &s->global_pending_card_id; });
  out.global_pending_intrigue_ids = PackFixedArrayField(
      steps, {4}, torch::kInt64,
      [](const FttStepInput* s) { return s->global_pending_intrigue_ids; });
  out.global_scalars = PackFixedArrayField(
      steps, {kFttGlobalScalarDim}, torch::kFloat32,
      [](const FttStepInput* s) { return s->global_scalars; });
  return out;
}

FttPrivilegedBatch PackFttPrivilegedBatch(
    const std::vector<const FttPrivilegedOverlay*>& privs) {
  FttPrivilegedBatch out;
  out.opp_private_card_bags = PackFixedArrayField(
      privs, {3, 2, kFttNumCardIds}, torch::kFloat32,
      [](const FttPrivilegedOverlay* p) { return p->opp_private_card_bags; });
  out.opp_intrigue_bags = PackFixedArrayField(
      privs, {3, kFttNumIntrigueIds}, torch::kFloat32,
      [](const FttPrivilegedOverlay* p) { return p->opp_intrigue_bags; });
  out.opp_ilesa_set_aside_ids = PackFixedArrayField(
      privs, {3}, torch::kInt64,
      [](const FttPrivilegedOverlay* p) { return p->opp_ilesa_set_aside_ids; });
  out.opp_vladimir_secrets = PackFixedArrayField(
      privs, {3, di::kNumFactions}, torch::kFloat32,
      [](const FttPrivilegedOverlay* p) { return p->opp_vladimir_secrets; });
  return out;
}

FttPackedCandidates PackFttCandidates(
    const di::DuneImperiumState* const* states_opt,
    const std::vector<Player>& players_opt,
    const std::vector<const FttStepInput*>& steps,
    const std::vector<const dune_semantic::CandidateActionData*>& cands) {
  const size_t n = cands.size();
  SPIEL_CHECK_EQ(steps.size(), n);
  if (states_opt != nullptr) {
    SPIEL_CHECK_EQ(players_opt.size(), n);
  }

  std::vector<std::vector<int64_t>> field_indices_per_row(n);
  for (size_t r = 0; r < n; ++r) {
    const auto* cand = cands[r];
    if (cand == nullptr || cand->empty()) continue;
    SPIEL_CHECK_TRUE(steps[r] != nullptr);
    const di::DuneImperiumState* st = (states_opt != nullptr) ? states_opt[r] : nullptr;
    const Player p = (r < players_opt.size()) ? players_opt[r] : -1;
    auto& fidxs = field_indices_per_row[r];
    fidxs.resize(cand->size());
    for (size_t k = 0; k < cand->size(); ++k) {
      const float* ctx_ptr =
          (cand->v5_ctx_features.size() >= (k + 1) * dune_semantic::kV5CtxDim)
              ? &cand->v5_ctx_features[k * dune_semantic::kV5CtxDim]
              : nullptr;
      const int64_t cid_opt =
          (k < cand->card_ids.size()) ? cand->card_ids[k] : -1;
      const int64_t item_opt =
          (k < cand->v5_item_ids.size()) ? cand->v5_item_ids[k] : -1;
      fidxs[k] = MapActionToFieldIndexImpl(
          st, p, cand->actions[k], *steps[r], cid_opt, item_opt, ctx_ptr);
    }
  }
  return PackFttCandidatesCommon(cands, field_indices_per_row);
}

FttPackedCandidates PackFttCandidates(
    const std::vector<const dune_semantic::CandidateActionData*>& cands,
    const std::vector<std::vector<int64_t>>& field_indices_per_row) {
  return PackFttCandidatesCommon(cands, field_indices_per_row);
}

FttStepBatch PackFttStepBatchToDevice(
    const std::vector<const FttStepInput*>& steps,
    torch::Device device,
    torch::ScalarType float_dtype,
    FttStagingBuffers* staging_opt) {
  const int64_t n = static_cast<int64_t>(steps.size());
  if (n == 0) {
    FttStepBatch out = PackFttStepBatch(steps).To(device);
    if (float_dtype != torch::kFloat32) {
      auto cast_f = [&](torch::Tensor& t) { t = t.to(float_dtype); };
      cast_f(out.player_scalars);
      cast_f(out.player_self_card_bags);
      cast_f(out.player_opp_card_bags);
      cast_f(out.opp_known_hand_bags);
      cast_f(out.opp_ilesa_candidates);
      cast_f(out.player_tech_owned);
      cast_f(out.player_tech_flipped);
      cast_f(out.self_intrigue_bag);
      cast_f(out.space_scalars);
      cast_f(out.market_scalars);
      cast_f(out.reserve_scalars);
      cast_f(out.tleilaxu_scalars);
      cast_f(out.tech_scalars);
      cast_f(out.faction_scalars);
      cast_f(out.conflict_scalars);
      cast_f(out.hand_slot_scalars);
      cast_f(out.intrigue_slot_scalars);
      cast_f(out.global_scalars);
    }
    return out;
  }

  for (const FttStepInput* s : steps) {
    SPIEL_CHECK_TRUE(s != nullptr);
  }

  const bool use_pinned = (staging_opt != nullptr) && device.is_cuda();
  if (staging_opt != nullptr) {
    staging_opt->pinned = use_pinned;
  }

  const int64_t total_f = n * kFttPackedStepFloatStride;
  const int64_t total_i = n * kFttPackedStepIntStride;

  torch::Tensor f_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->step_f32_cpu : nullptr,
      total_f, torch::kFloat32, use_pinned);
  torch::Tensor i_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->step_i64_cpu : nullptr,
      total_i, torch::kInt64, use_pinned);

  char* f_dst = reinterpret_cast<char*>(f_cpu_buf.data_ptr<float>());
  char* i_dst = reinterpret_cast<char*>(i_cpu_buf.data_ptr<int64_t>());

  int64_t f_off = 0;
  PackFlatStepField(steps, 4 * kFttPlayerScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->player_scalars; });
  PackFlatStepField(steps, 5 * kFttNumCardIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->player_self_card_bags; });
  PackFlatStepField(steps, 3 * 4 * kFttNumCardIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->player_opp_card_bags; });
  PackFlatStepField(steps, 3 * kFttNumCardIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->opp_known_hand_bags; });
  PackFlatStepField(steps, 3 * kFttNumCardIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->opp_ilesa_candidates; });
  PackFlatStepField(steps, 4 * kFttNumTechIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->player_tech_owned; });
  PackFlatStepField(steps, 4 * kFttNumTechIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->player_tech_flipped; });
  PackFlatStepField(steps, kFttNumIntrigueIds, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->self_intrigue_bag; });
  PackFlatStepField(steps, 22 * kFttSpaceScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->space_scalars; });
  PackFlatStepField(steps, 5 * kFttMarketScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->market_scalars; });
  PackFlatStepField(steps, 2 * kFttMarketScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->reserve_scalars; });
  PackFlatStepField(steps, 3 * kFttMarketScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->tleilaxu_scalars; });
  PackFlatStepField(steps, 3 * kFttMarketScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->tech_scalars; });
  PackFlatStepField(steps, 4 * kFttFactionScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->faction_scalars; });
  PackFlatStepField(steps, kFttConflictScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->conflict_scalars; });
  PackFlatStepField(steps, 8 * kFttHandIntrigueScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->hand_slot_scalars; });
  PackFlatStepField(steps, 4 * kFttHandIntrigueScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->intrigue_slot_scalars; });
  PackFlatStepField(steps, kFttGlobalScalarDim, sizeof(float), f_dst, &f_off,
                    [](const FttStepInput* s) { return s->global_scalars; });
  SPIEL_CHECK_EQ(f_off, total_f);

  int64_t i_off = 0;
  PackFlatStepField(steps, 4, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->player_leader_ids; });
  PackFlatStepField(steps, 4, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->player_helena_reserve_ids; });
  PackFlatStepField(steps, 4 * 4, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->player_known_topdeck_ids; });
  PackFlatStepField(steps, 5, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->market_card_ids; });
  PackFlatStepField(steps, 3, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->tleilaxu_imp_card_ids; });
  PackFlatStepField(steps, 3, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->tech_ids; });
  PackFlatStepField(steps, 1, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return &s->active_conflict_id; });
  PackFlatStepField(steps, 8, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->hand_slot_card_ids; });
  PackFlatStepField(steps, 4, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->intrigue_slot_ids; });
  PackFlatStepField(steps, 1, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return &s->global_pending_card_id; });
  PackFlatStepField(steps, 4, sizeof(int64_t), i_dst, &i_off,
                    [](const FttStepInput* s) { return s->global_pending_intrigue_ids; });
  SPIEL_CHECK_EQ(i_off, total_i);

  torch::Tensor f_dev = MoveFlatToDevice(
      f_cpu_buf.narrow(0, 0, total_f), device, use_pinned,
      staging_opt != nullptr, float_dtype);
  torch::Tensor i_dev = MoveFlatToDevice(
      i_cpu_buf.narrow(0, 0, total_i), device, use_pinned,
      staging_opt != nullptr, torch::kInt64);

  FttStepBatch out;
  f_off = 0;
  out.player_scalars = SliceFlatField(f_dev, n, 4 * kFttPlayerScalarDim,
                                      {n, 4, kFttPlayerScalarDim}, &f_off);
  out.player_self_card_bags = SliceFlatField(f_dev, n, 5 * kFttNumCardIds,
                                             {n, 5, kFttNumCardIds}, &f_off);
  out.player_opp_card_bags = SliceFlatField(f_dev, n, 3 * 4 * kFttNumCardIds,
                                            {n, 3, 4, kFttNumCardIds}, &f_off);
  out.opp_known_hand_bags = SliceFlatField(f_dev, n, 3 * kFttNumCardIds,
                                           {n, 3, kFttNumCardIds}, &f_off);
  out.opp_ilesa_candidates = SliceFlatField(f_dev, n, 3 * kFttNumCardIds,
                                            {n, 3, kFttNumCardIds}, &f_off);
  out.player_tech_owned = SliceFlatField(f_dev, n, 4 * kFttNumTechIds,
                                         {n, 4, kFttNumTechIds}, &f_off);
  out.player_tech_flipped = SliceFlatField(f_dev, n, 4 * kFttNumTechIds,
                                           {n, 4, kFttNumTechIds}, &f_off);
  out.self_intrigue_bag = SliceFlatField(f_dev, n, kFttNumIntrigueIds,
                                         {n, kFttNumIntrigueIds}, &f_off);
  out.space_scalars = SliceFlatField(f_dev, n, 22 * kFttSpaceScalarDim,
                                     {n, 22, kFttSpaceScalarDim}, &f_off);
  out.market_scalars = SliceFlatField(f_dev, n, 5 * kFttMarketScalarDim,
                                      {n, 5, kFttMarketScalarDim}, &f_off);
  out.reserve_scalars = SliceFlatField(f_dev, n, 2 * kFttMarketScalarDim,
                                       {n, 2, kFttMarketScalarDim}, &f_off);
  out.tleilaxu_scalars = SliceFlatField(f_dev, n, 3 * kFttMarketScalarDim,
                                        {n, 3, kFttMarketScalarDim}, &f_off);
  out.tech_scalars = SliceFlatField(f_dev, n, 3 * kFttMarketScalarDim,
                                    {n, 3, kFttMarketScalarDim}, &f_off);
  out.faction_scalars = SliceFlatField(f_dev, n, 4 * kFttFactionScalarDim,
                                       {n, 4, kFttFactionScalarDim}, &f_off);
  out.conflict_scalars = SliceFlatField(f_dev, n, kFttConflictScalarDim,
                                        {n, kFttConflictScalarDim}, &f_off);
  out.hand_slot_scalars = SliceFlatField(f_dev, n, 8 * kFttHandIntrigueScalarDim,
                                         {n, 8, kFttHandIntrigueScalarDim}, &f_off);
  out.intrigue_slot_scalars = SliceFlatField(f_dev, n, 4 * kFttHandIntrigueScalarDim,
                                             {n, 4, kFttHandIntrigueScalarDim}, &f_off);
  out.global_scalars = SliceFlatField(f_dev, n, kFttGlobalScalarDim,
                                      {n, kFttGlobalScalarDim}, &f_off);
  SPIEL_CHECK_EQ(f_off, total_f);

  i_off = 0;
  out.player_leader_ids = SliceFlatField(i_dev, n, 4, {n, 4}, &i_off);
  out.player_helena_reserve_ids = SliceFlatField(i_dev, n, 4, {n, 4}, &i_off);
  out.player_known_topdeck_ids = SliceFlatField(i_dev, n, 16, {n, 4, 4}, &i_off);
  out.market_card_ids = SliceFlatField(i_dev, n, 5, {n, 5}, &i_off);
  out.tleilaxu_imp_card_ids = SliceFlatField(i_dev, n, 3, {n, 3}, &i_off);
  out.tech_ids = SliceFlatField(i_dev, n, 3, {n, 3}, &i_off);
  out.active_conflict_id = SliceFlatField(i_dev, n, 1, {n}, &i_off);
  out.hand_slot_card_ids = SliceFlatField(i_dev, n, 8, {n, 8}, &i_off);
  out.intrigue_slot_ids = SliceFlatField(i_dev, n, 4, {n, 4}, &i_off);
  out.global_pending_card_id = SliceFlatField(i_dev, n, 1, {n}, &i_off);
  out.global_pending_intrigue_ids = SliceFlatField(i_dev, n, 4, {n, 4}, &i_off);
  SPIEL_CHECK_EQ(i_off, total_i);

  return out;
}

FttPrivilegedBatch PackFttPrivilegedBatchToDevice(
    const std::vector<const FttPrivilegedOverlay*>& privs,
    torch::Device device,
    torch::ScalarType float_dtype,
    FttStagingBuffers* staging_opt) {
  const int64_t n = static_cast<int64_t>(privs.size());
  if (n == 0) {
    FttPrivilegedBatch out;
    auto f_opts = torch::TensorOptions().dtype(float_dtype).device(device);
    auto i_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
    out.opp_private_card_bags = torch::empty({0, 3, 2, kFttNumCardIds}, f_opts);
    out.opp_intrigue_bags = torch::empty({0, 3, kFttNumIntrigueIds}, f_opts);
    out.opp_ilesa_set_aside_ids = torch::empty({0, 3}, i_opts);
    out.opp_vladimir_secrets = torch::empty({0, 3, di::kNumFactions}, f_opts);
    return out;
  }

  for (const FttPrivilegedOverlay* p : privs) {
    SPIEL_CHECK_TRUE(p != nullptr);
  }

  const bool use_pinned = (staging_opt != nullptr) && device.is_cuda();
  if (staging_opt != nullptr) {
    staging_opt->pinned = use_pinned;
  }

  const int64_t total_f = n * kFttPackedPrivFloatStride;
  const int64_t total_i = n * kFttPackedPrivIntStride;

  torch::Tensor f_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->priv_f32_cpu : nullptr,
      total_f, torch::kFloat32, use_pinned);
  torch::Tensor i_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->priv_i64_cpu : nullptr,
      total_i, torch::kInt64, use_pinned);

  char* f_dst = reinterpret_cast<char*>(f_cpu_buf.data_ptr<float>());
  char* i_dst = reinterpret_cast<char*>(i_cpu_buf.data_ptr<int64_t>());

  int64_t f_off = 0;
  PackFlatField(privs, 3 * 2 * kFttNumCardIds, sizeof(float), f_dst, &f_off,
                [](const FttPrivilegedOverlay* p) {
                  return p->opp_private_card_bags;
                });
  PackFlatField(privs, 3 * kFttNumIntrigueIds, sizeof(float), f_dst, &f_off,
                [](const FttPrivilegedOverlay* p) {
                  return p->opp_intrigue_bags;
                });
  PackFlatField(privs, 3 * di::kNumFactions, sizeof(float), f_dst, &f_off,
                [](const FttPrivilegedOverlay* p) {
                  return p->opp_vladimir_secrets;
                });
  SPIEL_CHECK_EQ(f_off, total_f);

  int64_t i_off = 0;
  PackFlatField(privs, 3, sizeof(int64_t), i_dst, &i_off,
                [](const FttPrivilegedOverlay* p) {
                  return p->opp_ilesa_set_aside_ids;
                });
  SPIEL_CHECK_EQ(i_off, total_i);

  torch::Tensor f_dev = MoveFlatToDevice(
      f_cpu_buf.narrow(0, 0, total_f), device, use_pinned,
      staging_opt != nullptr, float_dtype);
  torch::Tensor i_dev = MoveFlatToDevice(
      i_cpu_buf.narrow(0, 0, total_i), device, use_pinned,
      staging_opt != nullptr, torch::kInt64);

  FttPrivilegedBatch out;
  f_off = 0;
  out.opp_private_card_bags = SliceFlatField(
      f_dev, n, 3 * 2 * kFttNumCardIds, {n, 3, 2, kFttNumCardIds}, &f_off);
  out.opp_intrigue_bags = SliceFlatField(
      f_dev, n, 3 * kFttNumIntrigueIds, {n, 3, kFttNumIntrigueIds}, &f_off);
  out.opp_vladimir_secrets = SliceFlatField(
      f_dev, n, 3 * di::kNumFactions, {n, 3, di::kNumFactions}, &f_off);
  SPIEL_CHECK_EQ(f_off, total_f);

  i_off = 0;
  out.opp_ilesa_set_aside_ids = SliceFlatField(
      i_dev, n, 3, {n, 3}, &i_off);
  SPIEL_CHECK_EQ(i_off, total_i);

  return out;
}

FttPackedCandidates PackFttCandidatesToDevice(
    const std::vector<const dune_semantic::CandidateActionData*>& cands,
    const std::vector<std::vector<int64_t>>& field_indices_per_row,
    torch::Device device,
    torch::ScalarType float_dtype,
    FttStagingBuffers* staging_opt) {
  const size_t n = cands.size();
  SPIEL_CHECK_EQ(field_indices_per_row.size(), n);

  std::vector<int64_t> row_offsets(n + 1, 0);
  int64_t total_m = 0;
  for (size_t r = 0; r < n; ++r) {
    const int64_t cnt = cands[r] ? static_cast<int64_t>(cands[r]->size()) : 0;
    SPIEL_CHECK_EQ(static_cast<int64_t>(field_indices_per_row[r].size()), cnt);
    total_m += cnt;
    row_offsets[r + 1] = total_m;
  }

  if (total_m == 0) {
    FttPackedCandidates out;
    out.row_offsets = std::move(row_offsets);
    auto i64_dev = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto f_dev_opts = torch::TensorOptions().dtype(float_dtype).device(device);
    out.row_idx = torch::empty({0}, i64_dev);
    out.action_id = torch::empty({0}, i64_dev);
    out.field_idx = torch::empty({0}, i64_dev);
    out.sem_feats = torch::empty({0, dune_semantic::kSemanticFeatDim}, f_dev_opts);
    out.card_id = torch::empty({0}, i64_dev);
    out.space_id = torch::empty({0}, i64_dev);
    out.v5_ctx = torch::empty({0, dune_semantic::kV5CtxDim}, f_dev_opts);
    out.v5_item_id = torch::empty({0}, i64_dev);
    out.row_offsets_dev =
        torch::zeros({static_cast<int64_t>(n + 1)}, i64_dev);
    return out;
  }

  const bool use_pinned = (staging_opt != nullptr) && device.is_cuda();
  if (staging_opt != nullptr) {
    staging_opt->pinned = use_pinned;
  }

  const int64_t num_row_offsets = static_cast<int64_t>(n + 1);
  const int64_t total_f = total_m * kFttPackedCandFloatStride;
  const int64_t total_i = total_m * kFttPackedCandIntStride + num_row_offsets;

  torch::Tensor f_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->cand_f32_cpu : nullptr,
      total_f, torch::kFloat32, use_pinned);
  torch::Tensor i_cpu_buf = ObtainStagingTensor(
      staging_opt ? &staging_opt->cand_i64_cpu : nullptr,
      total_i, torch::kInt64, use_pinned);

  float* f_dst = f_cpu_buf.data_ptr<float>();
  int64_t* i_dst = i_cpu_buf.data_ptr<int64_t>();

  float* sem_dst = f_dst;
  float* ctx_dst = f_dst + total_m * dune_semantic::kSemanticFeatDim;

  int64_t* row_dst = i_dst;
  int64_t* act_dst = i_dst + total_m;
  int64_t* fld_dst = i_dst + 2 * total_m;
  int64_t* card_dst = i_dst + 3 * total_m;
  int64_t* space_dst = i_dst + 4 * total_m;
  int64_t* item_dst = i_dst + 5 * total_m;

  int64_t pos = 0;
  for (size_t r = 0; r < n; ++r) {
    const auto* cand = cands[r];
    if (cand == nullptr || cand->empty()) continue;
    const int64_t cnt = static_cast<int64_t>(cand->size());
    const auto& fidxs = field_indices_per_row[r];
    for (int64_t k = 0; k < cnt; ++k) {
      row_dst[pos + k] = static_cast<int64_t>(r);
      act_dst[pos + k] = static_cast<int64_t>(cand->actions[k]);
      fld_dst[pos + k] = fidxs[k];
    }
    std::memcpy(sem_dst + pos * dune_semantic::kSemanticFeatDim,
                cand->features.data(),
                static_cast<size_t>(cnt) * dune_semantic::kSemanticFeatDim * sizeof(float));
    std::memcpy(ctx_dst + pos * dune_semantic::kV5CtxDim,
                cand->v5_ctx_features.data(),
                static_cast<size_t>(cnt) * dune_semantic::kV5CtxDim * sizeof(float));
    std::memcpy(card_dst + pos, cand->card_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    std::memcpy(space_dst + pos, cand->space_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    std::memcpy(item_dst + pos, cand->v5_item_ids.data(),
                static_cast<size_t>(cnt) * sizeof(int64_t));
    pos += cnt;
  }
  SPIEL_CHECK_EQ(pos, total_m);
  std::memcpy(i_dst + 6 * total_m, row_offsets.data(),
              static_cast<size_t>(num_row_offsets) * sizeof(int64_t));
  const int64_t f_off = total_m * dune_semantic::kSemanticFeatDim +
                        total_m * dune_semantic::kV5CtxDim;
  const int64_t i_off = 6 * total_m + num_row_offsets;
  SPIEL_CHECK_EQ(f_off, total_f);
  SPIEL_CHECK_EQ(i_off, total_i);

  torch::Tensor f_dev = MoveFlatToDevice(
      f_cpu_buf.narrow(0, 0, total_f), device, use_pinned,
      staging_opt != nullptr, float_dtype);
  torch::Tensor i_dev = MoveFlatToDevice(
      i_cpu_buf.narrow(0, 0, total_i), device, use_pinned,
      staging_opt != nullptr, torch::kInt64);

  FttPackedCandidates out;
  out.row_offsets = std::move(row_offsets);
  int64_t f_slice_off = 0;
  out.sem_feats = SliceFlatField(f_dev, total_m, dune_semantic::kSemanticFeatDim,
                                 {total_m, dune_semantic::kSemanticFeatDim}, &f_slice_off);
  out.v5_ctx = SliceFlatField(f_dev, total_m, dune_semantic::kV5CtxDim,
                              {total_m, dune_semantic::kV5CtxDim}, &f_slice_off);
  SPIEL_CHECK_EQ(f_slice_off, total_f);

  int64_t i_slice_off = 0;
  out.row_idx = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.action_id = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.field_idx = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.card_id = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.space_id = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.v5_item_id = SliceFlatField(i_dev, total_m, 1, {total_m}, &i_slice_off);
  out.row_offsets_dev = i_dev.narrow(0, i_slice_off, num_row_offsets);
  i_slice_off += num_row_offsets;
  SPIEL_CHECK_EQ(i_slice_off, total_i);

  return out;
}

void PackFttStepBatchRowMajorCpu(
    const std::vector<const FttStepInput*>& steps,
    float* f_dst,
    int64_t* i_dst) {
  if (steps.empty()) return;
  SPIEL_CHECK_TRUE(f_dst != nullptr);
  SPIEL_CHECK_TRUE(i_dst != nullptr);

  for (size_t r = 0; r < steps.size(); ++r) {
    const FttStepInput* s = steps[r];
    SPIEL_CHECK_TRUE(s != nullptr);

    float* fr = f_dst + static_cast<int64_t>(r) * kFttPackedStepFloatStride;
    int64_t f_off = 0;
    auto copy_f = [&](const void* src, int64_t count) {
      std::memcpy(fr + f_off, src, static_cast<size_t>(count) * sizeof(float));
      f_off += count;
    };
    copy_f(s->player_scalars, 4 * kFttPlayerScalarDim);
    copy_f(s->player_self_card_bags, 5 * kFttNumCardIds);
    copy_f(s->player_opp_card_bags, 3 * 4 * kFttNumCardIds);
    copy_f(s->opp_known_hand_bags, 3 * kFttNumCardIds);
    copy_f(s->opp_ilesa_candidates, 3 * kFttNumCardIds);
    copy_f(s->player_tech_owned, 4 * kFttNumTechIds);
    copy_f(s->player_tech_flipped, 4 * kFttNumTechIds);
    copy_f(s->self_intrigue_bag, kFttNumIntrigueIds);
    copy_f(s->space_scalars, 22 * kFttSpaceScalarDim);
    copy_f(s->market_scalars, 5 * kFttMarketScalarDim);
    copy_f(s->reserve_scalars, 2 * kFttMarketScalarDim);
    copy_f(s->tleilaxu_scalars, 3 * kFttMarketScalarDim);
    copy_f(s->tech_scalars, 3 * kFttMarketScalarDim);
    copy_f(s->faction_scalars, 4 * kFttFactionScalarDim);
    copy_f(s->conflict_scalars, kFttConflictScalarDim);
    copy_f(s->hand_slot_scalars, 8 * kFttHandIntrigueScalarDim);
    copy_f(s->intrigue_slot_scalars, 4 * kFttHandIntrigueScalarDim);
    copy_f(s->global_scalars, kFttGlobalScalarDim);
    SPIEL_CHECK_EQ(f_off, kFttPackedStepFloatStride);

    int64_t* ir = i_dst + static_cast<int64_t>(r) * kFttPackedStepIntStride;
    int64_t i_off = 0;
    auto copy_i = [&](const void* src, int64_t count) {
      std::memcpy(ir + i_off, src, static_cast<size_t>(count) * sizeof(int64_t));
      i_off += count;
    };
    copy_i(s->player_leader_ids, 4);
    copy_i(s->player_helena_reserve_ids, 4);
    copy_i(s->player_known_topdeck_ids, 4 * 4);
    copy_i(s->market_card_ids, 5);
    copy_i(s->tleilaxu_imp_card_ids, 3);
    copy_i(s->tech_ids, 3);
    copy_i(&s->active_conflict_id, 1);
    copy_i(s->hand_slot_card_ids, 8);
    copy_i(s->intrigue_slot_ids, 4);
    copy_i(&s->global_pending_card_id, 1);
    copy_i(s->global_pending_intrigue_ids, 4);
    SPIEL_CHECK_EQ(i_off, kFttPackedStepIntStride);
  }
}

FttStepBatch BuildStepBatchViewsFromRowMajor(
    const torch::Tensor& f_dev_2d,
    const torch::Tensor& i_dev_2d) {
  SPIEL_CHECK_EQ(f_dev_2d.dim(), 2);
  SPIEL_CHECK_EQ(i_dev_2d.dim(), 2);
  SPIEL_CHECK_EQ(f_dev_2d.size(1), kFttPackedStepFloatStride);
  SPIEL_CHECK_EQ(i_dev_2d.size(1), kFttPackedStepIntStride);
  SPIEL_CHECK_EQ(f_dev_2d.size(0), i_dev_2d.size(0));

  const int64_t b = f_dev_2d.size(0);
  FttStepBatch out;

  int64_t f_off = 0;
  auto slice_f = [&](int64_t elems, c10::IntArrayRef shape) {
    torch::Tensor t = f_dev_2d.narrow(1, f_off, elems).view(shape);
    f_off += elems;
    return t;
  };
  out.player_scalars = slice_f(4 * kFttPlayerScalarDim, {b, 4, kFttPlayerScalarDim});
  out.player_self_card_bags = slice_f(5 * kFttNumCardIds, {b, 5, kFttNumCardIds});
  out.player_opp_card_bags = slice_f(3 * 4 * kFttNumCardIds, {b, 3, 4, kFttNumCardIds});
  out.opp_known_hand_bags = slice_f(3 * kFttNumCardIds, {b, 3, kFttNumCardIds});
  out.opp_ilesa_candidates = slice_f(3 * kFttNumCardIds, {b, 3, kFttNumCardIds});
  out.player_tech_owned = slice_f(4 * kFttNumTechIds, {b, 4, kFttNumTechIds});
  out.player_tech_flipped = slice_f(4 * kFttNumTechIds, {b, 4, kFttNumTechIds});
  out.self_intrigue_bag = slice_f(kFttNumIntrigueIds, {b, kFttNumIntrigueIds});
  out.space_scalars = slice_f(22 * kFttSpaceScalarDim, {b, 22, kFttSpaceScalarDim});
  out.market_scalars = slice_f(5 * kFttMarketScalarDim, {b, 5, kFttMarketScalarDim});
  out.reserve_scalars = slice_f(2 * kFttMarketScalarDim, {b, 2, kFttMarketScalarDim});
  out.tleilaxu_scalars = slice_f(3 * kFttMarketScalarDim, {b, 3, kFttMarketScalarDim});
  out.tech_scalars = slice_f(3 * kFttMarketScalarDim, {b, 3, kFttMarketScalarDim});
  out.faction_scalars = slice_f(4 * kFttFactionScalarDim, {b, 4, kFttFactionScalarDim});
  out.conflict_scalars = slice_f(kFttConflictScalarDim, {b, kFttConflictScalarDim});
  out.hand_slot_scalars = slice_f(8 * kFttHandIntrigueScalarDim, {b, 8, kFttHandIntrigueScalarDim});
  out.intrigue_slot_scalars = slice_f(4 * kFttHandIntrigueScalarDim, {b, 4, kFttHandIntrigueScalarDim});
  out.global_scalars = slice_f(kFttGlobalScalarDim, {b, kFttGlobalScalarDim});
  SPIEL_CHECK_EQ(f_off, kFttPackedStepFloatStride);

  int64_t i_off = 0;
  auto slice_i = [&](int64_t elems, c10::IntArrayRef shape) {
    torch::Tensor t = i_dev_2d.narrow(1, i_off, elems).view(shape);
    i_off += elems;
    return t;
  };
  auto slice_i1d = [&]() {
    torch::Tensor t = i_dev_2d.narrow(1, i_off, 1).squeeze(1);
    i_off += 1;
    return t;
  };
  out.player_leader_ids = slice_i(4, {b, 4});
  out.player_helena_reserve_ids = slice_i(4, {b, 4});
  out.player_known_topdeck_ids = slice_i(16, {b, 4, 4});
  out.market_card_ids = slice_i(5, {b, 5});
  out.tleilaxu_imp_card_ids = slice_i(3, {b, 3});
  out.tech_ids = slice_i(3, {b, 3});
  out.active_conflict_id = slice_i1d();
  out.hand_slot_card_ids = slice_i(8, {b, 8});
  out.intrigue_slot_ids = slice_i(4, {b, 4});
  out.global_pending_card_id = slice_i1d();
  out.global_pending_intrigue_ids = slice_i(4, {b, 4});
  SPIEL_CHECK_EQ(i_off, kFttPackedStepIntStride);

  out.all_card_bags_23 =
      f_dev_2d.narrow(1, 4 * kFttPlayerScalarDim, 23 * kFttNumCardIds)
          .view({b, 23, kFttNumCardIds});
  out.all_tech_bags_8 =
      f_dev_2d
          .narrow(1, 4 * kFttPlayerScalarDim + 23 * kFttNumCardIds,
                  8 * kFttNumTechIds)
          .view({b, 8, kFttNumTechIds});
  out.card_ids_28 = i_dev_2d.narrow(1, 4, 28);

  return out;
}

} // namespace dune_ftt
} // namespace open_spiel
