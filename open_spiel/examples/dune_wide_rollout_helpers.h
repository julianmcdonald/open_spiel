#ifndef OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_HELPERS_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_HELPERS_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_compound_turn_search.h"
#include "open_spiel/examples/dune_seed_utils.h"
#include "open_spiel/examples/dune_wide_rollout_types.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {

inline void ApplyCandidateFollowUpActions(
    State* sim_state, Action graft_a, Action second_a) {
  if (graft_a != kInvalidAction) {
    const auto leg_g = sim_state->LegalActions();
    if (std::find(leg_g.begin(), leg_g.end(), graft_a) != leg_g.end()) {
      sim_state->ApplyAction(graft_a);
    }
  }
  if (second_a != kInvalidAction) {
    const auto leg2 = sim_state->LegalActions();
    if (std::find(leg2.begin(), leg2.end(), second_a) != leg2.end()) {
      sim_state->ApplyAction(second_a);
    }
  }
}

// Normalizes unordered append-order lists in ObservationString so equivalent
// post-turn outcomes hash to identical transposition keys.
inline void CanonicalizeUnorderedObsLists(std::string* obs) {
  if (obs == nullptr) return;
  static constexpr const char* kPrefixes[] = {
      "|intr_disc=[", "|imp_disc=[", ",tech=["};
  for (const char* prefix : kPrefixes) {
    const std::string_view p(prefix);
    size_t pos = 0;
    while ((pos = obs->find(p, pos)) != std::string::npos) {
      const size_t start = pos + p.size();
      const size_t end = obs->find(']', start);
      if (end == std::string::npos) break;
      if (end > start) {
        std::vector<std::string> items;
        size_t item_start = start;
        while (item_start <= end) {
          const size_t comma = obs->find(',', item_start);
          const size_t item_end =
              (comma == std::string::npos || comma >= end) ? end : comma;
          items.emplace_back(obs->substr(item_start, item_end - item_start));
          if (comma == std::string::npos || comma >= end) break;
          item_start = comma + 1;
        }
        if (items.size() > 1) {
          std::sort(items.begin(), items.end());
          std::string sorted_joined;
          sorted_joined.reserve(end - start);
          for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) sorted_joined.push_back(',');
            sorted_joined.append(items[i]);
          }
          obs->replace(start, end - start, sorted_joined);
        }
      }
      pos = end + 1;
    }
  }
}

inline bool IsMutuallyExclusiveSingleTurnAction(Action action) {
  return IsBoardSpaceAction(action) || IsSelectAgentCardAction(action) ||
         IsGraftSelectionAction(action);
}

// Probes a root candidate through deterministic own-turn choices up to turn
// handoff, terminal state, or chance node to identify intra-turn transpositions.
inline std::string ComputeDeterministicIntraTurnTranspositionKey(
    const State& root_state,
    Player search_player,
    Action root_action,
    BatchedNNEvaluator* rollout_eval,
    Action graft_action = kInvalidAction,
    Action second_action = kInvalidAction) {
  if (dynamic_cast<const DuneImperiumState*>(&root_state) == nullptr) {
    return "excl:" + std::to_string(root_action) + ":" +
           std::to_string(graft_action) + ":" + std::to_string(second_action);
  }

  std::unique_ptr<State> sim = root_state.Clone();
  if (sim->IsTerminal() || sim->IsChanceNode() ||
      sim->CurrentPlayer() != search_player) {
    return "excl:" + std::to_string(root_action) + ":" +
           std::to_string(graft_action) + ":" + std::to_string(second_action);
  }

  sim->ApplyAction(root_action);
  if (!sim->IsTerminal() && !sim->IsChanceNode() &&
      sim->CurrentPlayer() == search_player) {
    ApplyCandidateFollowUpActions(sim.get(), graft_action, second_action);
  }

  // Declare active_guard before ftt_scope so ftt_scope releases its slot group
  // before active_guard decrements active_rollouts_.
  std::unique_ptr<ActiveRolloutReleaseGuard> active_guard;
  std::unique_ptr<dune_ftt::ScopedFttRolloutContext> ftt_scope;

  static constexpr int kMaxIntraTurnSteps = 16;
  int steps = 0;
  bool unresolved_without_eval = false;
  while (!sim->IsTerminal() && !sim->IsChanceNode() &&
         sim->CurrentPlayer() == search_player && steps < kMaxIntraTurnSteps) {
    const auto legals = sim->LegalActions();
    if (legals.empty()) break;
    Action next_a = legals.front();
    if (legals.size() > 1) {
      if (rollout_eval == nullptr) {
        unresolved_without_eval = true;
        break;
      }
      if (!active_guard) {
        rollout_eval->AdjustActiveRollouts(1);
        active_guard =
            std::make_unique<ActiveRolloutReleaseGuard>(rollout_eval, 1);
        if (rollout_eval->IsFtt()) {
          ftt_scope = std::make_unique<dune_ftt::ScopedFttRolloutContext>(
              rollout_eval->FttSlotPool(), rollout_eval, nullptr);
        }
      }
      next_a = rollout_eval->GreedyActionWithLegals(*sim, legals);
    }
    sim->ApplyAction(next_a);
    ++steps;
  }

  if (unresolved_without_eval ||
      (!sim->IsTerminal() && !sim->IsChanceNode() &&
       sim->CurrentPlayer() == search_player)) {
    return "excl:" + std::to_string(root_action) + ":" +
           std::to_string(graft_action) + ":" + std::to_string(second_action);
  }

  std::string obs = sim->ObservationString(search_player);
  CanonicalizeUnorderedObsLists(&obs);

  if (sim->IsTerminal()) {
    return "term|" + obs;
  }
  if (sim->IsChanceNode()) {
    std::string key = "chance|" + obs + "|ch=[";
    const auto chance_legals = sim->LegalActions();
    for (size_t i = 0; i < chance_legals.size(); ++i) {
      if (i > 0) key.push_back(',');
      key.append(std::to_string(chance_legals[i]));
    }
    key.push_back(']');
    return key;
  }
  return "turn|p" + std::to_string(sim->CurrentPlayer()) + "|" + obs;
}

inline bool IsCombatCommitAction(Action action) {
  return action >= kActionCombatCommit0 && action < kActionCombatCommit0 + 39;
}

inline bool IsCombatCommitState(const std::vector<Action>& legal) {
  return std::any_of(legal.begin(), legal.end(), IsCombatCommitAction);
}

inline bool IsCombatOrCommitState(const DuneImperiumState* dune,
                                  const std::vector<Action>& legal) {
  return (dune != nullptr && dune->phase() == GamePhase::kCombat) ||
         IsCombatCommitState(legal);
}

inline bool IsHighCertCombatOverrideAction(const DuneImperiumState* dune,
                                           Action action) {
  if (IsCombatCommitAction(action)) {
    return true;
  }
  if (dune != nullptr && dune->phase() == GamePhase::kCombat) {
    return action != kActionFamilyAtomics &&
           action != kActionLeaderPeekPaul &&
           !IsConvertSpecimenAction(action);
  }
  return false;
}

inline bool IsHighCertCombatOverridePair(const DuneImperiumState* dune,
                                         Action raw_action,
                                         Action cand_action) {
  return IsHighCertCombatOverrideAction(dune, raw_action) &&
         IsHighCertCombatOverrideAction(dune, cand_action);
}

inline double ResolveHybridTerminalAlpha(
    const State& state,
    const DuneImperiumState* dune,
    const std::vector<Action>& legal,
    const SHStage2Config& sh_s2_cfg) {
  if (IsBuyDecisionState(state)) {
    return 1.0;
  }
  const int cur_round = (dune != nullptr) ? dune->GetCurrentRound() : 1;
  if (IsCombatOrCommitState(dune, legal)) {
    if (cur_round <= 5 && sh_s2_cfg.hybrid_v_next_alpha_combat_early >= 0.0) {
      return std::clamp(sh_s2_cfg.hybrid_v_next_alpha_combat_early, 0.0, 1.0);
    }
    return std::clamp(sh_s2_cfg.hybrid_v_next_alpha_combat, 0.0, 1.0);
  }
  if (cur_round >= 6) {
    return std::clamp(sh_s2_cfg.hybrid_v_next_alpha_agent_late, 0.0, 1.0);
  }
  return std::clamp(sh_s2_cfg.hybrid_v_next_alpha_agent_early, 0.0, 1.0);
}

inline std::unordered_map<Action, Action> ComputeDominatedCombatCommitRemap(
    const DuneImperiumState& dune,
    Player p,
    const std::vector<Action>& legal) {
  std::unordered_map<Action, Action> remap;
  if (p < 0 || p >= kNumPlayers ||
      dune.phase() != GamePhase::kAgentTurns ||
      dune.PendingCombatCommitPlayer() != p) {
    return remap;
  }

  std::array<std::vector<int>, 3> commits_by_d;
  for (Action a : legal) {
    if (!IsCombatCommitAction(a)) continue;
    const int id = static_cast<int>(a - kActionCombatCommit0);
    const int d = id / 13;
    const int t = id % 13;
    if (d >= 0 && d < 3) {
      commits_by_d[d].push_back(t);
    }
  }
  bool has_multiple_for_any_d = false;
  for (int d = 0; d < 3; ++d) {
    auto& ts = commits_by_d[d];
    std::sort(ts.begin(), ts.end());
    ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
    if (ts.size() >= 2) {
      has_multiple_for_any_d = true;
    }
  }
  if (!has_multiple_for_any_d) {
    return remap;
  }

  // Every opponent must have completely finished their round turns.
  // Note: reveal_done_ is only flipped inside FinishRevealTurns() once all 4
  // players have revealed. During kAgentTurns, an opponent with revealed_[opp]
  // who is no longer the active reveal-turn owner (!IsPlayerInRevealTurn(opp))
  // cannot act again this round unless they have a pending extra agent turn.
  for (int opp = 0; opp < kNumPlayers; ++opp) {
    if (opp == p) continue;
    if (!dune.IsPlayerRevealed(opp) || dune.IsPlayerInRevealTurn(opp) ||
        dune.PendingExtraAgentTurnPlayer() == opp) {
      return remap;
    }
  }

  // Global non-strength troop-count triggers for hero player p.
  if (dune.IsDesertAmbushActiveFor(p)) {
    return remap;
  }
  const bool immortality_enabled =
      (dune.enabled_expansions_mask() & kExpansionImmortality) != 0;
  if (dune.PlayerTotalTroopsOnBoard(p) >= 10) {
    return remap;
  }

  const auto& p_intrigues = dune.GetPlayerIntrigues(p);
  for (int cid : p_intrigues) {
    if (cid == kIntrigueDiversion ||
        cid == kIntrigueGruesomeSacrifice ||
        cid == kIntrigueEconomicPositioning ||
        cid == kIntrigueStagedIncident ||
        cid == kIntrigueHarvestCells) {
      return remap;
    }
  }
  if (dune.PendingNegotiatedWithdrawal(p) > 0) {
    return remap;
  }
  const auto& p_hand = dune.PlayerHand(p);
  if (!dune.IsPlayerRevealed(p)) {
    if (std::find(p_hand.begin(), p_hand.end(), kCardNegotiatedWithdrawal) !=
        p_hand.end()) {
      return remap;
    }
  }

  const bool unflipped_baron =
      (dune.PlayerLeader(p) == static_cast<int>(LeaderId::kVladimirHarkonnen) &&
       !dune.IsVladimirRevealed(p));

  bool conflict_awards_intrigue = false;
  if (immortality_enabled) {
    const ConflictCard* conflict = FindConflictById(dune.CurrentConflictId());
    if (conflict != nullptr) {
      for (int rank = 0; rank < 3; ++rank) {
        const auto& reward = conflict->rewards[rank];
        const int n_choices = std::min(reward.num_choices, 4);
        for (int c = 0; c < n_choices; ++c) {
          if (reward.choices[c].intrigue_draws > 0) {
            conflict_awards_intrigue = true;
            break;
          }
        }
        if (conflict_awards_intrigue) break;
      }
    }
  }

  bool can_draw_precombat_intrigue = dune.HasPendingPreCombatIntrigueDraw(p);
  if (!can_draw_precombat_intrigue && !dune.IsPlayerRevealed(p)) {
    for (int cid : p_hand) {
      if (cid == kCardEmbeddedAgent || cid == kCardLongReach ||
          cid == kCardThufirHawat) {
        can_draw_precombat_intrigue = true;
        break;
      }
    }
  }
  if (!can_draw_precombat_intrigue) {
    for (int tid : dune.PlayerTechTilesOwned(p)) {
      if (tid == 12) {  // Sonic Snoopers
        can_draw_precombat_intrigue = true;
        break;
      }
    }
  }

  // Conservative opponent combat strength intervals [opp_min, opp_max].
  std::array<int, kNumPlayers> opp_min{};
  std::array<int, kNumPlayers> opp_max{};
  int active_opps_with_intrigues_count = 0;
  for (int opp = 0; opp < kNumPlayers; ++opp) {
    if (opp == p) continue;
    const int opp_units =
        dune.TroopsInCombat(opp) + dune.DreadnoughtsInCombat(opp);
    if (opp_units > 0 && !dune.GetPlayerIntrigues(opp).empty()) {
      ++active_opps_with_intrigues_count;
    }
  }
  const bool any_active_opp_has_intrigues =
      (active_opps_with_intrigues_count > 0);
  for (int opp = 0; opp < kNumPlayers; ++opp) {
    if (opp == p) continue;
    const int opp_troops = dune.TroopsInCombat(opp);
    const int opp_dreads = dune.DreadnoughtsInCombat(opp);
    const int opp_units = opp_troops + opp_dreads;
    const int opp_intrigues = static_cast<int>(dune.GetPlayerIntrigues(opp).size());
    const int opp_cur_str = CombatStrength(dune, opp);
    if (opp_units == 0) {
      opp_min[opp] = 0;
      opp_max[opp] = 0;
    } else {
      const int opp_dread_str =
          (dune.PlayerLeader(opp) == static_cast<int>(LeaderId::kRhomburVernius))
              ? 4
              : 3;
      opp_max[opp] =
          (opp_intrigues == 0) ? opp_cur_str : (opp_cur_str + 10 * opp_intrigues);
      const bool other_opp_can_cannon_turrets =
          (active_opps_with_intrigues_count - (opp_intrigues > 0 ? 1 : 0)) > 0;
      const int rem_d =
          opp_dreads - ((other_opp_can_cannon_turrets && opp_dreads > 0) ? 1 : 0);
      const int rem_t = opp_troops;
      const int max_self_rem = 3 * opp_intrigues;
      if (rem_d + rem_t <= max_self_rem) {
        opp_min[opp] = 0;
      } else {
        const int d_after = std::max(0, rem_d - max_self_rem);
        const int t_after = rem_t - std::max(0, max_self_rem - rem_d);
        opp_min[opp] = (d_after + t_after <= 0)
            ? 0
            : (t_after * 2 + d_after * opp_dread_str +
               dune.CombatCardBonus(opp) + dune.CombatIntrigueBonus(opp));
      }
    }
  }

  // Hero upper bound on extra strength (only needed when an opponent can beat us).
  bool our_max_bounded = true;
  int hand_max_swords_base = 0;
  int full_scale_assault_count = 0;
  int intrigue_max_swords = 0;

  if (dune.AgentsAvailable(p) > 0 ||
      dune.HasPendingCombatStrengthChangingEffect(p) ||
      dune.SetAsideCardForIlesa(p) != kInvalidCard) {
    our_max_bounded = false;
  }
  if (our_max_bounded) {
    for (int tid : dune.PlayerTechTilesOwned(p)) {
      if (tid == 0 || tid == 4 || tid == 5 || tid == 7 || tid == 10 ||
          tid == 12 || tid == 13 || tid == 15 || tid == 16) {
        our_max_bounded = false;
        break;
      }
    }
  }
  if (our_max_bounded && !dune.IsPlayerRevealed(p)) {
    for (int card_id : p_hand) {
      const ImperiumCard* c = FindImperiumCardById(card_id);
      if (c == nullptr || c->reveal_card_draw > 0 || c->reveal_troops > 0) {
        our_max_bounded = false;
        break;
      }
      if (card_id == kCardEmbeddedAgent || card_id == kCardLongReach ||
          card_id == kCardThufirHawat || card_id == kCardFreighterFleet ||
          card_id == kCardGuildChiefAdministrator ||
          card_id == kCardTleilaxuMaster || card_id == kCardSardaukarLegion ||
          card_id == kCardShadoutMapes || card_id == kCardTreachery ||
          card_id == kCardGurneyHalleck || card_id == kCardGunThopter ||
          card_id == kCardBeneGesseritSister || card_id == kCardIxianEngineer ||
          card_id == kCardCrysknife || card_id == kCardInTheShadows ||
          card_id == kCardThroneRoomPolitics || card_id == kCardWebOfPower ||
          card_id == kCardForHumanity || card_id == kCardChairdog) {
        our_max_bounded = false;
        break;
      }
      hand_max_swords_base += std::max(0, c->reveal_swords);
      if (card_id == kCardFedaykinDeathCommando) {
        hand_max_swords_base += 3;
      } else if (card_id == kCardFullScaleAssault) {
        ++full_scale_assault_count;
      } else if (card_id == kCardImperialBashar) {
        hand_max_swords_base += static_cast<int>(p_hand.size());
      } else if (card_id == kCardImperialShockTrooper) {
        hand_max_swords_base += 3;
      } else if (card_id == kCardLisanAlGaib) {
        hand_max_swords_base += 2;
      } else if (card_id == kCardShaiHulud) {
        hand_max_swords_base += 5;
      } else if (card_id == kCardWormRiders) {
        hand_max_swords_base += 6;
      }
    }
  }
  if (our_max_bounded) {
    for (int cid : p_intrigues) {
      const IntrigueCard* ic = FindIntrigueCardById(cid);
      if (ic == nullptr || (ic->phase_mask & kIntriguePhasePlotMask) != 0) {
        our_max_bounded = false;
        break;
      }
      if ((ic->phase_mask & kIntriguePhaseCombatMask) != 0) {
        if (cid == kIntrigueSecondWave) {
          our_max_bounded = false;
          break;
        }
        if (cid == kIntrigueCannonTurrets) {
          bool opp_has_dread = false;
          for (int opp = 0; opp < kNumPlayers; ++opp) {
            if (opp != p && dune.DreadnoughtsInCombat(opp) > 0) {
              opp_has_dread = true;
              break;
            }
          }
          if (opp_has_dread) {
            our_max_bounded = false;
            break;
          }
          intrigue_max_swords += 2;
        } else if (cid == kIntrigueAlliedArmada) {
          intrigue_max_swords += 7;
        } else if (cid == kIntrigueViciousTalents) {
          intrigue_max_swords += 6;
        } else if (cid == kIntrigueBlackmail || cid == kIntriguePrivateArmy) {
          intrigue_max_swords += 5;
        } else if (cid == kIntrigueAmbush || cid == kIntrigueAdvancedWeaponry ||
                   cid == kIntrigueCounterattack || cid == kIntrigueWarChest) {
          intrigue_max_swords += 4;
        } else if (cid == kIntrigueSecretForces || cid == kIntrigueMasterTactician) {
          intrigue_max_swords += 3;
        } else if (cid == kIntrigueFinesse || cid == kIntrigueStrategicPush ||
                   cid == kIntrigueTiebreaker) {
          intrigue_max_swords += 2;
        } else if (cid == kIntrigueToTheVictor || cid == kIntrigueDemandRespect) {
          // Post-combat rewards add 0 swords.
        } else {
          intrigue_max_swords += std::max(7, ic->combat_strength_bonus);
        }
      }
    }
  }

  const int dread_str =
      (dune.PlayerLeader(p) == static_cast<int>(LeaderId::kRhomburVernius)) ? 4
                                                                            : 3;
  const int cur_t = dune.TroopsInCombat(p);
  const int cur_d = dune.DreadnoughtsInCombat(p);
  const int cur_bonus = dune.CombatCardBonus(p) + dune.CombatIntrigueBonus(p);

  auto min_strength = [&](int d, int t) -> int {
    const int tot_t = cur_t + t;
    const int tot_d = cur_d + d;
    if (tot_t + tot_d == 0) return 0;
    if (any_active_opp_has_intrigues && tot_d > 0) {
      if (tot_t == 0 && tot_d == 1) return 0;
      return tot_t * 2 + (tot_d - 1) * dread_str + cur_bonus;
    }
    return tot_t * 2 + tot_d * dread_str + cur_bonus;
  };

  static constexpr int kInfStrength = 1000000;
  auto max_strength = [&](int d, int t) -> int {
    if (!our_max_bounded) return kInfStrength;
    const int tot_t = cur_t + t;
    const int tot_d = cur_d + d;
    if (tot_t + tot_d == 0) return 0;
    return tot_t * 2 + tot_d * dread_str + cur_bonus + hand_max_swords_base +
           full_scale_assault_count * dread_str * tot_d + intrigue_max_swords;
  };

  for (int d = 0; d < 3; ++d) {
    const auto& ts = commits_by_d[d];
    for (size_t hi_idx = 1; hi_idx < ts.size(); ++hi_idx) {
      const int t_hi = ts[hi_idx];
      if (unflipped_baron && t_hi >= 4) {
        continue;
      }
      const int s_max_hi = max_strength(d, t_hi);
      for (size_t lo_idx = 0; lo_idx < hi_idx; ++lo_idx) {
        const int t_lo = ts[lo_idx];
        if (conflict_awards_intrigue &&
            (cur_t + t_hi >= 3) && (cur_t + t_lo < 3)) {
          continue;
        }
        if (can_draw_precombat_intrigue &&
            (cur_t + t_hi >= 2) && (cur_t + t_lo < std::min(4, cur_t + t_hi))) {
          continue;
        }
        if ((cur_t + t_lo + cur_d + d == 0) &&
            (!p_intrigues.empty() || !our_max_bounded)) {
          continue;
        }
        if (any_active_opp_has_intrigues && (cur_d + d > 0) &&
            (cur_t + t_lo == 0)) {
          continue;
        }
        const int s_min_lo = min_strength(d, t_lo);
        bool rank_invariant = true;
        for (int opp = 0; opp < kNumPlayers; ++opp) {
          if (opp == p) continue;
          if (!((s_min_lo > opp_max[opp]) || (s_max_hi < opp_min[opp]))) {
            rank_invariant = false;
            break;
          }
        }
        if (rank_invariant) {
          const Action a_hi = kActionCombatCommit0 + d * 13 + t_hi;
          const Action a_lo = kActionCombatCommit0 + d * 13 + t_lo;
          remap.emplace(a_hi, a_lo);
          break;
        }
      }
    }
  }
  return remap;
}

inline ActionsAndProbs FoldDominatedCombatCommitPrior(
    const ActionsAndProbs& raw_prior,
    const std::unordered_map<Action, Action>& remap) {
  if (remap.empty()) return raw_prior;
  std::unordered_map<Action, double> folded_bonus;
  for (const auto& ap : raw_prior) {
    auto it = remap.find(ap.first);
    if (it != remap.end()) {
      folded_bonus[it->second] += ap.second;
    }
  }
  ActionsAndProbs out;
  out.reserve(raw_prior.size());
  for (const auto& ap : raw_prior) {
    if (remap.count(ap.first) > 0) {
      out.emplace_back(ap.first, 0.0);
    } else {
      double p = ap.second;
      auto b_it = folded_bonus.find(ap.first);
      if (b_it != folded_bonus.end()) {
        p += b_it->second;
      }
      out.emplace_back(ap.first, p);
    }
  }
  return out;
}

inline std::vector<std::pair<Action, double>> PruneDominatedCombatCommitCandidates(
    const DuneImperiumState* dune,
    Player p,
    const std::vector<Action>& legal,
    const std::vector<std::pair<Action, double>>& sorted_by_prior,
    std::unordered_map<Action, Action>* out_remap = nullptr) {
  if (dune == nullptr) return sorted_by_prior;
  std::unordered_map<Action, Action> remap =
      ComputeDominatedCombatCommitRemap(*dune, p, legal);
  if (out_remap != nullptr) {
    *out_remap = remap;
  }
  if (remap.empty()) return sorted_by_prior;

  std::unordered_map<Action, double> folded_bonus;
  for (const auto& [act, prob] : sorted_by_prior) {
    auto it = remap.find(act);
    if (it != remap.end()) {
      folded_bonus[it->second] += prob;
    }
  }

  std::vector<std::pair<Action, double>> pruned;
  pruned.reserve(sorted_by_prior.size());
  for (const auto& [act, prob] : sorted_by_prior) {
    if (remap.count(act) > 0) continue;
    double p_eff = prob;
    auto b_it = folded_bonus.find(act);
    if (b_it != folded_bonus.end()) {
      p_eff += b_it->second;
    }
    pruned.emplace_back(act, p_eff);
  }
  std::sort(pruned.begin(), pruned.end(),
            [](const auto& a, const auto& b) {
              if (a.second != b.second) return a.second > b.second;
              return a.first < b.first;
            });
  return pruned;
}

inline std::pair<std::vector<Action>, std::vector<double>>
SelectDeduplicatedSHCandidatesAndPriors(
    const State& root_state,
    Player search_player,
    BatchedNNEvaluator* rollout_eval,
    const std::vector<std::pair<Action, double>>& sorted_by_prior,
    int fixed_top_k = 0,
    bool all_buy_candidates = false,
    bool rescue_optional_abilities = false,
    Action forced_include_action = kInvalidAction,
    size_t* forced_candidate_idx = nullptr) {
  std::vector<Action> ordered_candidates;
  std::vector<double> candidate_priors;
  if (sorted_by_prior.empty()) return {ordered_candidates, candidate_priors};
  if (sorted_by_prior.size() == 1) {
    ordered_candidates.push_back(sorted_by_prior.front().first);
    candidate_priors.push_back(sorted_by_prior.front().second);
    if (forced_candidate_idx != nullptr &&
        forced_include_action == sorted_by_prior.front().first) {
      *forced_candidate_idx = 0;
    }
    return {ordered_candidates, candidate_priors};
  }

  const bool is_dune_state =
      dynamic_cast<const DuneImperiumState*>(&root_state) != nullptr;
  const bool is_buy = IsBuyDecisionState(root_state);

  bool has_non_exclusive = false;
  if (is_dune_state) {
    const size_t min_base =
        static_cast<size_t>(fixed_top_k > 0 ? fixed_top_k : 2);
    for (size_t idx = 0; idx < sorted_by_prior.size(); ++idx) {
      const Action act = sorted_by_prior[idx].first;
      const double prob = sorted_by_prior[idx].second;
      const bool in_window =
          (idx < min_base || prob >= 0.025) ||
          (all_buy_candidates && IsCardOrTechAcquisitionAction(act)) ||
          (rescue_optional_abilities && fixed_top_k > 0 &&
           IsRescuableOptionalAbilityAction(act, is_buy)) ||
          (forced_include_action != kInvalidAction &&
           act == forced_include_action);
      if (in_window && !IsMutuallyExclusiveSingleTurnAction(act)) {
        has_non_exclusive = true;
        break;
      }
    }
  }

  std::unordered_map<std::string, size_t> key_to_idx;
  key_to_idx.reserve(sorted_by_prior.size());
  std::unordered_map<Action, size_t> action_to_idx;
  action_to_idx.reserve(sorted_by_prior.size());
  std::unordered_map<Action, std::string> cached_keys;
  cached_keys.reserve(sorted_by_prior.size());

  auto can_add_new_slot = [&](size_t current_size, double prob) -> bool {
    if (fixed_top_k > 0) {
      return static_cast<int>(current_size) < fixed_top_k;
    }
    if (current_size < 2) return true;
    if (current_size == 2) return prob >= 0.025;
    if (current_size == 3) return prob >= 0.08;
    return false;
  };

  auto probe_and_fold = [&](Action act, double prob, bool allow_add) -> bool {
    std::string key;
    auto ck_it = cached_keys.find(act);
    if (ck_it != cached_keys.end()) {
      key = ck_it->second;
    } else {
      key = has_non_exclusive
                ? ComputeDeterministicIntraTurnTranspositionKey(
                      root_state, search_player, act, rollout_eval)
                : ("excl:" + std::to_string(act));
      cached_keys.emplace(act, key);
    }
    auto it = key_to_idx.find(key);
    if (it != key_to_idx.end()) {
      const size_t rep_idx = it->second;
      candidate_priors[rep_idx] += prob;
      action_to_idx.emplace(act, rep_idx);
      return false;
    }
    if (!allow_add) return false;
    const size_t new_idx = ordered_candidates.size();
    key_to_idx.emplace(std::move(key), new_idx);
    ordered_candidates.push_back(act);
    candidate_priors.push_back(prob);
    action_to_idx.emplace(act, new_idx);
    return true;
  };

  for (const auto& [act, prob] : sorted_by_prior) {
    const bool can_add = can_add_new_slot(ordered_candidates.size(), prob);
    if (!can_add && prob < 0.025) {
      break;
    }
    probe_and_fold(act, prob, can_add);
  }

  if (all_buy_candidates) {
    for (const auto& [act, prob] : sorted_by_prior) {
      if (!IsCardOrTechAcquisitionAction(act)) continue;
      if (action_to_idx.count(act) > 0) continue;
      probe_and_fold(act, prob, /*allow_add=*/true);
    }
  }

  if (rescue_optional_abilities && fixed_top_k > 0) {
    int rescued_count = 0;
    for (const auto& [act, prob] : sorted_by_prior) {
      if (rescued_count >= 3) break;
      if (!IsRescuableOptionalAbilityAction(act, is_buy)) continue;
      if (action_to_idx.count(act) > 0) continue;
      if (probe_and_fold(act, prob, /*allow_add=*/true)) {
        ++rescued_count;
      }
    }
  }

  if (forced_include_action != kInvalidAction) {
    auto f_it = action_to_idx.find(forced_include_action);
    if (f_it != action_to_idx.end()) {
      if (forced_candidate_idx != nullptr) {
        *forced_candidate_idx = f_it->second;
      }
    } else {
      for (const auto& [act, prob] : sorted_by_prior) {
        if (act == forced_include_action) {
          probe_and_fold(act, prob, /*allow_add=*/true);
          auto after_it = action_to_idx.find(act);
          if (forced_candidate_idx != nullptr && after_it != action_to_idx.end()) {
            *forced_candidate_idx = after_it->second;
          }
          break;
        }
      }
    }
  }

  return {ordered_candidates, candidate_priors};
}

inline void DeduplicateExpandedMacroCandidates(
    const State& root_state,
    Player search_player,
    BatchedNNEvaluator* rollout_eval,
    std::vector<Action>& ordered_candidates,
    std::vector<double>& candidate_priors,
    std::vector<Action>& graft_actions,
    std::vector<Action>& second_actions) {
  const size_t n = ordered_candidates.size();
  if (n <= 1 || dynamic_cast<const DuneImperiumState*>(&root_state) == nullptr) {
    return;
  }
  bool has_macro_followups = false;
  for (size_t i = 0; i < n; ++i) {
    if ((i < graft_actions.size() && graft_actions[i] != kInvalidAction) ||
        (i < second_actions.size() && second_actions[i] != kInvalidAction)) {
      has_macro_followups = true;
      break;
    }
  }
  if (!has_macro_followups) return;

  std::unordered_map<std::string, size_t> key_to_idx;
  key_to_idx.reserve(n);
  std::vector<Action> out_cands;
  std::vector<double> out_priors;
  std::vector<Action> out_grafts;
  std::vector<Action> out_seconds;
  std::vector<std::unordered_set<Action>> out_root_actions;
  out_cands.reserve(n);
  out_priors.reserve(n);
  out_grafts.reserve(n);
  out_seconds.reserve(n);
  out_root_actions.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const Action root_a = ordered_candidates[i];
    const Action graft_a =
        (i < graft_actions.size()) ? graft_actions[i] : kInvalidAction;
    const Action second_a =
        (i < second_actions.size()) ? second_actions[i] : kInvalidAction;
    const std::string key = ComputeDeterministicIntraTurnTranspositionKey(
        root_state, search_player, root_a, rollout_eval,
        graft_a, second_a);
    auto it = key_to_idx.find(key);
    if (it != key_to_idx.end()) {
      const size_t rep_idx = it->second;
      // Avoid double-counting parent mass when an expanded child collides
      // with another branch from the same root action.
      if (out_root_actions[rep_idx].insert(root_a).second) {
        out_priors[rep_idx] =
            std::min(1.0, out_priors[rep_idx] + candidate_priors[i]);
      }
    } else {
      key_to_idx.emplace(key, out_cands.size());
      out_cands.push_back(root_a);
      out_priors.push_back(std::min(1.0, candidate_priors[i]));
      out_grafts.push_back(graft_a);
      out_seconds.push_back(second_a);
      out_root_actions.push_back({root_a});
    }
  }

  ordered_candidates = std::move(out_cands);
  candidate_priors = std::move(out_priors);
  graft_actions = std::move(out_grafts);
  second_actions = std::move(out_seconds);
}

inline CompoundSearchDecisionResult MakeSingleCandidateDecisionResult(
    Action raw_action,
    double raw_prior_prob = 1.0) {
  CompoundSearchDecisionResult res;
  res.action = raw_action;
  res.raw_action = raw_action;
  res.best_action = raw_action;
  res.chosen_action = raw_action;
  res.overridden = false;
  res.stopped_stage1 = true;
  res.termination_reason = "single_candidate";
  res.candidate_priors = {{raw_action, raw_prior_prob}};
  return res;
}

inline void ExpandMacroSpaceCandidates(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    BatchedNNEvaluator* prior_eval,
    const MacroSpaceConfig& macro_cfg,
    std::vector<Action>& ordered_candidates,
    std::vector<double>& candidate_priors,
    std::vector<Action>& graft_actions,
    std::vector<Action>& second_actions) {
  if (!(macro_cfg.enabled && dune != nullptr &&
        dune->phase() == GamePhase::kAgentTurns &&
        !dune->IsPlayerInRevealTurn(search_player) &&
        dune->GetCurrentRound() >= macro_cfg.min_round &&
        prior_eval != nullptr)) {
    return;
  }
  const size_t K_base = ordered_candidates.size();
  const int agents_available = dune->AgentsAvailable(search_player);
  std::unordered_set<Action> claimed_spaces;
  int num_extra_macros = 0;
  int agent_cards_checked = 0;

  size_t first_card_idx = static_cast<size_t>(-1);
  Action first_card_action = kInvalidAction;
  Action first_card_graft = kInvalidAction;
  Action first_card_greedy_space = kInvalidAction;
  double first_card_orig_prior = 0.0;
  std::vector<std::pair<Action, double>> first_card_sorted_spaces;
  bool first_card_expanded = false;
  bool first_card_space_has_backup = false;

  struct AltSpaceMatch {
    bool found = false;
    Action space = kInvalidAction;
    double p_alt = 0.0;
    double p_cond = 0.0;
  };
  auto find_first_unclaimed_alt =
      [&](const std::vector<std::pair<Action, double>>& sorted_spaces) {
        AltSpaceMatch match;
        double unclaimed_mass = 0.0;
        for (size_t s = 1; s < sorted_spaces.size(); ++s) {
          const Action cand_space = sorted_spaces[s].first;
          const double p_cand = sorted_spaces[s].second;
          if (claimed_spaces.count(cand_space) == 0) {
            unclaimed_mass += p_cand;
            if (!match.found) {
              match.found = true;
              match.space = cand_space;
              match.p_alt = p_cand;
            }
          }
        }
        if (unclaimed_mass > 1e-9) {
          match.p_cond = match.p_alt / unclaimed_mass;
        }
        return match;
      };

  for (size_t c = 0; c < K_base && agent_cards_checked < 3; ++c) {
    Action a_c = ordered_candidates[c];
    auto s1 = state.Clone();
    s1->ApplyAction(a_c);
    if (s1->IsTerminal() || s1->IsChanceNode() || s1->CurrentPlayer() != search_player) {
      continue;
    }
    auto l1 = s1->LegalActions();
    if (l1.empty()) continue;

    std::unique_ptr<State> s_space = nullptr;
    Action g_0 = kInvalidAction;
    std::vector<Action> l_space;

    if (std::all_of(l1.begin(), l1.end(), IsBoardSpaceAction)) {
      s_space = std::move(s1);
      l_space = std::move(l1);
    } else if (std::all_of(l1.begin(), l1.end(), IsGraftSelectionAction)) {
      ActionsAndProbs prior_graft = prior_eval->Prior(*s1);
      g_0 = PickGreedyAction(prior_graft, l1);
      s1->ApplyAction(g_0);
      if (!s1->IsTerminal() && !s1->IsChanceNode() && s1->CurrentPlayer() == search_player) {
        auto l2 = s1->LegalActions();
        if (!l2.empty() && std::all_of(l2.begin(), l2.end(), IsBoardSpaceAction)) {
          s_space = std::move(s1);
          l_space = std::move(l2);
        }
      }
    }

    if (s_space != nullptr && !l_space.empty()) {
      ++agent_cards_checked;
      const double orig_card_prior = candidate_priors[c];
      if (l_space.size() == 1) {
        const Action only_space = l_space[0];
        graft_actions[c] = g_0;
        second_actions[c] = only_space;
        if (first_card_idx == static_cast<size_t>(-1)) {
          first_card_idx = c;
          first_card_action = a_c;
          first_card_graft = g_0;
          first_card_greedy_space = only_space;
          first_card_orig_prior = orig_card_prior;
        } else if (only_space == first_card_greedy_space) {
          first_card_space_has_backup = true;
        }
        claimed_spaces.insert(only_space);
        continue;
      }

      ActionsAndProbs prior_space = prior_eval->Prior(*s_space);
      auto sorted_spaces = GetSortedCandidatesByPrior(prior_space, l_space);
      if (!sorted_spaces.empty()) {
        Action space_greedy = sorted_spaces[0].first;
        graft_actions[c] = g_0;
        second_actions[c] = space_greedy;
        const bool collides_with_higher = (claimed_spaces.count(space_greedy) > 0);
        if (first_card_idx == static_cast<size_t>(-1)) {
          first_card_idx = c;
          first_card_action = a_c;
          first_card_graft = g_0;
          first_card_greedy_space = space_greedy;
          first_card_orig_prior = orig_card_prior;
          first_card_sorted_spaces = sorted_spaces;
        } else if (space_greedy == first_card_greedy_space) {
          first_card_space_has_backup = true;
        }
        claimed_spaces.insert(space_greedy);

        const AltSpaceMatch alt = find_first_unclaimed_alt(sorted_spaces);
        if (!macro_cfg.collision_only) {
          if (c == 0 && sorted_spaces.size() >= 2 && sorted_spaces[1].second >= 0.08) {
            candidate_priors[0] = std::min(candidate_priors[0], 0.90);
          }
          if (alt.found && num_extra_macros < 2 && ordered_candidates.size() < 7 &&
              alt.p_alt >= 0.06 && (orig_card_prior * alt.p_alt) >= 0.015) {
            ordered_candidates.push_back(a_c);
            graft_actions.push_back(g_0);
            second_actions.push_back(alt.space);
            candidate_priors.push_back(orig_card_prior * alt.p_alt);
            claimed_spaces.insert(alt.space);
            ++num_extra_macros;
            if (c == first_card_idx) {
              first_card_expanded = true;
            }
          }
        } else {
          const bool collision_trigger =
              collides_with_higher &&
              ((alt.p_alt >= 0.05 && (orig_card_prior * alt.p_alt) >= 0.010) ||
               (agents_available >= 2 && alt.p_alt >= 1e-5 &&
                alt.p_cond >= 0.35 && orig_card_prior >= 0.03));
          const bool strong_alt_trigger =
              (alt.p_alt >= 0.20 && (orig_card_prior * alt.p_alt) >= 0.030);
          if (alt.found && num_extra_macros < 2 && ordered_candidates.size() < 7 &&
              (collision_trigger || strong_alt_trigger)) {
            ordered_candidates.push_back(a_c);
            graft_actions.push_back(g_0);
            second_actions.push_back(alt.space);
            candidate_priors.push_back(orig_card_prior * alt.p_alt);
            claimed_spaces.insert(alt.space);
            ++num_extra_macros;
            if (c == first_card_idx) {
              first_card_expanded = true;
            }
            if (c == 0) {
              candidate_priors[0] = std::min(candidate_priors[0], 0.90);
            }
          }
          if (c == 0 && sorted_spaces.size() >= 2 && sorted_spaces[1].second >= 0.20) {
            candidate_priors[0] = std::min(candidate_priors[0], 0.90);
          }
        }
      }
    }
  }

  // Backup-delay pass: when a player still has >= 2 agents and Card 1+ has a
  // backup route onto Card 0's greedy space, search Card 0 with an unclaimed alt
  // space on Turn 1 so the engine can delay the uncontested space to Turn 2.
  if (macro_cfg.collision_only && agents_available >= 2 &&
      first_card_idx == 0 && first_card_space_has_backup &&
      !first_card_expanded && num_extra_macros < 2 &&
      ordered_candidates.size() < 7 && first_card_sorted_spaces.size() >= 2) {
    const AltSpaceMatch alt = find_first_unclaimed_alt(first_card_sorted_spaces);
    if (alt.found &&
        ((alt.p_alt >= 0.05 && (first_card_orig_prior * alt.p_alt) >= 0.010) ||
         (alt.p_alt >= 1e-5 && alt.p_cond >= 0.35))) {
      ordered_candidates.push_back(first_card_action);
      graft_actions.push_back(first_card_graft);
      second_actions.push_back(alt.space);
      candidate_priors.push_back(first_card_orig_prior * alt.p_alt);
      claimed_spaces.insert(alt.space);
      ++num_extra_macros;
      candidate_priors[0] = std::min(candidate_priors[0], 0.90);
    }
  }
}

inline int RunClockedPairedRolloutStage(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    const std::vector<size_t>& candidate_indices,
    int planned_worlds,
    int world_seed_offset,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode,
    bool sample_opponent_leader_draft,
    std::chrono::steady_clock::time_point stage_deadline_tp,
    TurnSearchTree* active_tree,
    std::vector<std::vector<double>>& per_candidate_rollouts,
    int& new_rollouts_executed,
    int max_inflight_worlds = 32,
    bool resample_from_infostate = true,
    const std::vector<Action>* second_actions = nullptr,
    const std::vector<Action>* graft_actions = nullptr,
    double win_speed_tiebreak_eps = 0.0,
    const EndgamePly2Config* ply2_cfg = nullptr,
    const IntrigueBeliefConfig* belief_cfg = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr,
    std::vector<std::vector<NextRoundProbeCapture>>* out_next_round_probes = nullptr,
    bool capture_boundary_obs = false,
    double hybrid_terminal_alpha = 1.0) {
  const size_t num_cands = candidate_indices.size();
  if (planned_worlds <= 0 || num_cands == 0 ||
      (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
    return 0;
  }
  const int W = std::max(1, max_inflight_worlds);

  auto shared = std::make_shared<ClockedStageSharedState>(planned_worlds, num_cands);
  const int root_start_round = (dune != nullptr) ? dune->GetCurrentRound() : 1;
  if (out_next_round_probes != nullptr) {
    shared->probes.assign(
        planned_worlds, std::vector<NextRoundProbeCapture>(num_cands));
    for (int w = 0; w < planned_worlds; ++w) {
      for (size_t slot = 0; slot < num_cands; ++slot) {
        shared->probes[w][slot].capture_boundary_obs = capture_boundary_obs;
        shared->probes[w][slot].root_start_round = root_start_round;
      }
    }
  }
  std::vector<std::future<void>> futures;
  futures.reserve(planned_worlds * num_cands);

  std::exception_ptr first_exception = nullptr;
  int launched_worlds = 0;
  const int initial_burst_worlds = std::min(planned_worlds, W);
  for (int w = 0; w < initial_burst_worlds; ++w) {
    for (size_t slot = 0; slot < num_cands; ++slot) {
      size_t eval_idx = (w * num_cands + slot) % (evaluators.empty() ? 1 : evaluators.size());
      auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[eval_idx].get();
      if (active_evaluator) {
        active_evaluator->AdjustActiveRollouts(1);
      }
    }
  }

  for (int w = 0; w < planned_worlds; ++w) {
    const bool in_initial_burst = (w < initial_burst_worlds);
    {
      std::unique_lock<std::mutex> lock(shared->cv_m);
      shared->cv.wait(lock, [&]() {
        return shared->active_worlds < W || shared->any_aborted.load(std::memory_order_relaxed);
      });
      if (shared->any_aborted.load(std::memory_order_relaxed) ||
          std::chrono::steady_clock::now() >= stage_deadline_tp ||
          (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
        if (in_initial_burst) {
          for (int rem_w = w; rem_w < initial_burst_worlds; ++rem_w) {
            for (size_t slot = 0; slot < num_cands; ++slot) {
              size_t eval_idx = (rem_w * num_cands + slot) % (evaluators.empty() ? 1 : evaluators.size());
              auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[eval_idx].get();
              if (active_evaluator) {
                active_evaluator->AdjustActiveRollouts(-1);
              }
            }
          }
        }
        break;
      }
      ++shared->active_worlds;
    }
    launched_worlds = w + 1;

    const uint64_t wseed = dune_seed::DeriveSeed(
        decision_seed, static_cast<uint64_t>(world_seed_offset + w));
    const uint64_t s_seed = wseed + 999;

    std::unique_ptr<State> base_world_state = nullptr;
    if (dune && resample_from_infostate) {
      base_world_state = SampleBeliefGuidedWorld(
          *dune, search_player, belief_cfg, wseed);
    }
    if (!base_world_state) {
      base_world_state = state.Clone();
    }

    bool slot_launch_failed = false;
    for (size_t slot = 0; slot < num_cands; ++slot) {
      BatchedNNEvaluator* adjusted_evaluator = nullptr;
      size_t eval_idx = (w * num_cands + slot) % (evaluators.empty() ? 1 : evaluators.size());
      auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[eval_idx].get();
      if (in_initial_burst) {
        adjusted_evaluator = active_evaluator;
      }
      try {
        const size_t c_idx = candidate_indices[slot];
        const Action cand_a = ordered_candidates[c_idx];
        std::unique_ptr<State> sim_state =
            (slot + 1 == num_cands) ? std::move(base_world_state) : base_world_state->Clone();
        sim_state->ApplyAction(cand_a);
        const Action graft_a = (graft_actions != nullptr && c_idx < graft_actions->size())
            ? (*graft_actions)[c_idx] : kInvalidAction;
        const Action second_a = (second_actions != nullptr && c_idx < second_actions->size())
            ? (*second_actions)[c_idx] : kInvalidAction;
        ApplyCandidateFollowUpActions(sim_state.get(), graft_a, second_a);
        auto* s_ptr = sim_state.get();
        if (!in_initial_burst && active_evaluator) {
          active_evaluator->AdjustActiveRollouts(1);
          adjusted_evaluator = active_evaluator;
        }

        NextRoundProbeCapture* probe_ptr =
            shared->probes.empty() ? nullptr : &shared->probes[w][slot];
        futures.push_back(SearchRolloutThreadPool::Instance().Submit(
            [shared, s_ptr, sim_state = std::move(sim_state), search_player, active_evaluator,
             s_seed, crn_mode, sample_opponent_leader_draft, stage_deadline_tp,
             win_speed_tiebreak_eps, ply2_cfg, cancel_flag, w, slot, probe_ptr,
             hybrid_terminal_alpha, root_start_round]() mutable {
              SlotReleaseGuard guard{shared, w, active_evaluator, false};
              if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
                shared->trajs[w][slot].aborted_by_deadline = true;
                shared->any_aborted.store(true, std::memory_order_relaxed);
                guard.normal_finish = true;
                return;
              }
              shared->trajs[w][slot] = SimulateRolloutWithTurnTrajectory(
                  s_ptr, search_player, active_evaluator, s_seed,
                  SearchTruncationMode::kTerminal, crn_mode,
                  sample_opponent_leader_draft, &stage_deadline_tp,
                  /*out_steps=*/nullptr, /*out_nn_evals=*/nullptr,
                  /*center_4seat_leaf_values=*/false, win_speed_tiebreak_eps,
                  ply2_cfg, probe_ptr, hybrid_terminal_alpha, root_start_round);
              if (shared->trajs[w][slot].aborted_by_deadline) {
                shared->any_aborted.store(true, std::memory_order_relaxed);
              }
              guard.normal_finish = true;
            }));
      } catch (...) {
        if (adjusted_evaluator) {
          adjusted_evaluator->AdjustActiveRollouts(-1);
        }
        if (in_initial_burst) {
          for (size_t rem_slot = slot + 1; rem_slot < num_cands; ++rem_slot) {
            size_t r_idx = (w * num_cands + rem_slot) % (evaluators.empty() ? 1 : evaluators.size());
            auto* r_eval = evaluators.empty() ? nullptr : evaluators[r_idx].get();
            if (r_eval) r_eval->AdjustActiveRollouts(-1);
          }
          for (int rem_w = w + 1; rem_w < initial_burst_worlds; ++rem_w) {
            for (size_t rem_slot = 0; rem_slot < num_cands; ++rem_slot) {
              size_t r_idx = (rem_w * num_cands + rem_slot) % (evaluators.empty() ? 1 : evaluators.size());
              auto* r_eval = evaluators.empty() ? nullptr : evaluators[r_idx].get();
              if (r_eval) r_eval->AdjustActiveRollouts(-1);
            }
          }
        }
        if (!first_exception) {
          first_exception = std::current_exception();
        }
        shared->any_aborted.store(true, std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lock(shared->cv_m);
          shared->world_remaining[w] -= static_cast<int>(num_cands - slot);
          if (shared->world_remaining[w] == 0) {
            --shared->active_worlds;
          }
          shared->cv.notify_all();
        }
        slot_launch_failed = true;
        break;
      }
    }
    if (slot_launch_failed) {
      break;
    }
  }

  for (auto& f : futures) {
    try {
      f.get();
    } catch (...) {
      if (!first_exception) {
        first_exception = std::current_exception();
      }
    }
  }

  if (first_exception) {
    std::rethrow_exception(first_exception);
  }

  if (out_next_round_probes != nullptr) {
    out_next_round_probes->assign(ordered_candidates.size(), {});
  }
  int kept_worlds = 0;
  for (int w = 0; w < launched_worlds; ++w) {
    bool world_ok = true;
    for (size_t slot = 0; slot < num_cands; ++slot) {
      if (shared->trajs[w][slot].aborted_by_deadline) {
        world_ok = false;
        break;
      }
    }
    if (!world_ok) {
      break;
    }
    for (size_t slot = 0; slot < num_cands; ++slot) {
      const size_t c_idx = candidate_indices[slot];
      if (active_tree) {
        std::vector<Action> intra = shared->trajs[w][slot].intra_turn_actions;
        if (second_actions != nullptr && c_idx < second_actions->size()) {
          const Action second_a = (*second_actions)[c_idx];
          if (second_a != kInvalidAction) {
            intra.insert(intra.begin(), second_a);
          }
        }
        if (graft_actions != nullptr && c_idx < graft_actions->size()) {
          const Action graft_a = (*graft_actions)[c_idx];
          if (graft_a != kInvalidAction) {
            intra.insert(intra.begin(), graft_a);
          }
        }
        active_tree->RecordRollout(ordered_candidates[c_idx],
                                   intra,
                                   shared->trajs[w][slot].terminal_utility);
      }
      per_candidate_rollouts[c_idx].push_back(shared->trajs[w][slot].terminal_utility);
      if (out_next_round_probes != nullptr && !shared->probes.empty()) {
        (*out_next_round_probes)[c_idx].push_back(
            std::move(shared->probes[w][slot]));
      }
    }
    ++kept_worlds;
  }

  new_rollouts_executed += kept_worlds * static_cast<int>(num_cands);
  return kept_worlds;
}

inline void RunUnboundedPairedRolloutTasks(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    const std::vector<size_t>& candidate_indices,
    int num_worlds,
    int world_seed_offset,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode,
    TurnSearchTree* active_tree,
    std::vector<std::vector<double>>& per_candidate_rollouts,
    int& new_rollouts_executed,
    const std::vector<Action>& second_actions,
    const std::vector<Action>& graft_actions,
    double win_speed_tiebreak_eps,
    const EndgamePly2Config* eff_ply2,
    const IntrigueBeliefConfig* belief_cfg,
    double hybrid_terminal_alpha = 1.0) {
  std::vector<RolloutTask> tasks;
  tasks.reserve(candidate_indices.size() * num_worlds);
  const int root_start_round = (dune != nullptr) ? dune->GetCurrentRound() : 1;

  for (size_t c_idx : candidate_indices) {
    const Action cand_a = ordered_candidates[c_idx];
    const Action graft_a = (c_idx < graft_actions.size()) ? graft_actions[c_idx] : kInvalidAction;
    const Action second_a = (c_idx < second_actions.size()) ? second_actions[c_idx] : kInvalidAction;
    for (int r = 0; r < num_worlds; ++r) {
      uint64_t wseed = dune_seed::DeriveSeed(decision_seed, static_cast<uint64_t>(world_seed_offset + r));
      std::unique_ptr<State> prebuilt;
      if (dune == nullptr) {
        prebuilt = state.Clone();
        prebuilt->ApplyAction(cand_a);
        ApplyCandidateFollowUpActions(prebuilt.get(), graft_a, second_a);
      }
      tasks.push_back({c_idx, world_seed_offset + r, cand_a, std::move(prebuilt), wseed});
    }
  }

  new_rollouts_executed += static_cast<int>(tasks.size());
  for (size_t c_idx : candidate_indices) {
    per_candidate_rollouts[c_idx].resize(world_seed_offset + num_worlds, 0.0);
  }
  if (tasks.empty()) return;

  std::vector<std::future<RolloutTrajectory>> futures;
  futures.reserve(tasks.size());

  for (size_t i = 0; i < tasks.size(); ++i) {
    auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[i % evaluators.size()].get();
    if (active_evaluator != nullptr) {
      active_evaluator->AdjustActiveRollouts(1);
    }
  }

  const State* root_state_ptr = &state;
  for (size_t i = 0; i < tasks.size(); ++i) {
    auto* prebuilt_ptr = tasks[i].sim_state.get();
    uint64_t wseed = tasks[i].wseed;
    Action cand_a = tasks[i].action;
    size_t c_idx = tasks[i].c_idx;
    Action graft_a = (c_idx < graft_actions.size()) ? graft_actions[c_idx] : kInvalidAction;
    Action second_a = (c_idx < second_actions.size()) ? second_actions[c_idx] : kInvalidAction;
    auto* active_evaluator = evaluators.empty() ? nullptr : evaluators[i % evaluators.size()].get();
    futures.push_back(SearchRolloutThreadPool::Instance().Submit(
        [prebuilt_ptr, root_state_ptr, dune, cand_a, graft_a, second_a, wseed, search_player,
         active_evaluator, crn_mode, win_speed_tiebreak_eps, eff_ply2, belief_cfg,
         hybrid_terminal_alpha, root_start_round]() {
          ActiveRolloutReleaseGuard guard{active_evaluator};
          std::unique_ptr<State> sim_state;
          State* s_ptr = prebuilt_ptr;
          if (s_ptr == nullptr) {
            if (dune != nullptr) {
              sim_state = SampleBeliefGuidedWorld(
                  *dune, search_player, belief_cfg, wseed);
            }
            if (!sim_state) {
              sim_state = root_state_ptr->Clone();
            }
            sim_state->ApplyAction(cand_a);
            ApplyCandidateFollowUpActions(sim_state.get(), graft_a, second_a);
            s_ptr = sim_state.get();
          }
          return SimulateRolloutWithTurnTrajectory(
              s_ptr, search_player, active_evaluator, wseed + 999,
              SearchTruncationMode::kTerminal, crn_mode,
              /*sample_opponent_leader_draft=*/false, /*deadline=*/nullptr,
              /*out_steps=*/nullptr, /*out_nn_evals=*/nullptr,
              /*center_4seat_leaf_values=*/false, win_speed_tiebreak_eps,
              eff_ply2, /*next_round_probe=*/nullptr,
              hybrid_terminal_alpha, root_start_round);
        }));
  }

  for (size_t i = 0; i < futures.size(); ++i) {
    RolloutTrajectory traj = futures[i].get();
    size_t c_idx = tasks[i].c_idx;
    std::vector<Action> intra = traj.intra_turn_actions;
    if (c_idx < second_actions.size() && second_actions[c_idx] != kInvalidAction) {
      intra.insert(intra.begin(), second_actions[c_idx]);
    }
    if (c_idx < graft_actions.size() && graft_actions[c_idx] != kInvalidAction) {
      intra.insert(intra.begin(), graft_actions[c_idx]);
    }
    active_tree->RecordRollout(tasks[i].action, intra, traj.terminal_utility);
    per_candidate_rollouts[tasks[i].c_idx][tasks[i].rollout_idx] = traj.terminal_utility;
  }
}

inline void TryPruneThreeArmStage2(
    std::vector<size_t>& stage2_cands,
    const std::vector<std::vector<double>>& per_candidate_rollouts,
    int r_stage1_done,
    int s2_done,
    double prior_penalty_best,
    double prior_penalty_second,
    const SHStage2Config& sh_s2_cfg) {
  if (stage2_cands.size() != 3) return;
  if (s2_done < std::max(2, sh_s2_cfg.three_arm_min_prune_worlds)) return;
  const size_t c1 = stage2_cands[1];
  const size_t c2 = stage2_cands[2];
  const PairedEbDiffStats diff_stats = ComputePairedEbDiffStats(
      per_candidate_rollouts[c1].data() + r_stage1_done,
      per_candidate_rollouts[c2].data() + r_stage1_done,
      s2_done);
  const double pen_diff =
      diff_stats.mean_d - (prior_penalty_best - prior_penalty_second);
  if (diff_stats.se_eb > 0.0 &&
      std::abs(pen_diff) >= sh_s2_cfg.three_arm_prune_se * diff_stats.se_eb) {
    stage2_cands = {0, (pen_diff >= 0.0) ? c1 : c2};
  }
}

inline bool ShouldEarlyStopTwoArmStage2(
    const std::vector<size_t>& stage2_cands,
    const std::vector<std::vector<double>>& per_candidate_rollouts,
    int r_stage1_done,
    int s2_done,
    double base_s2_margin_est,
    double prior_penalty_best,
    size_t second_best_c_idx,
    double prior_penalty_second,
    const SHStage2Config& sh_s2_cfg,
    bool is_combat_or_commit = false,
    const std::vector<Action>* ordered_candidates = nullptr,
    const DuneImperiumState* dune = nullptr) {
  const int early_stop_min_worlds =
      std::max(2, sh_s2_cfg.stage2_early_stop_min_worlds);
  if (stage2_cands.size() != 2 || s2_done < early_stop_min_worlds) {
    return false;
  }
  const size_t active_cand = stage2_cands[1];
  const double eff_prior_pen =
      (active_cand == second_best_c_idx) ? prior_penalty_second : prior_penalty_best;
  const double s2_margin_est = base_s2_margin_est + eff_prior_pen;
  const bool active_is_combat_pair =
      (ordered_candidates != nullptr &&
       ordered_candidates->size() > active_cand)
          ? IsHighCertCombatOverridePair(
                dune, (*ordered_candidates)[0],
                (*ordered_candidates)[active_cand])
          : is_combat_or_commit;
  const bool high_cert_allowed =
      (sh_s2_cfg.high_cert_override_margin > 0.0) &&
      (!sh_s2_cfg.high_cert_combat_only || active_is_combat_pair);
  const double futility_margin_est = high_cert_allowed
      ? std::min(s2_margin_est,
                 sh_s2_cfg.high_cert_override_margin + eff_prior_pen)
      : s2_margin_est;
  const PairedEbDiffStats cur_s2_stats = ComputePairedEbDiffStats(
      per_candidate_rollouts[active_cand].data() + r_stage1_done,
      per_candidate_rollouts[0].data() + r_stage1_done,
      s2_done);
  return cur_s2_stats.se_eb > 0.0 &&
         (cur_s2_stats.mean_d + 3.5 * cur_s2_stats.se_eb < futility_margin_est ||
          cur_s2_stats.mean_d - 4.0 * cur_s2_stats.se_eb > s2_margin_est);
}

inline bool ShouldExtendCloseRootStage2(
    double best_challenger_adv_1,
    double eff_margin,
    double close_gap) {
  if (best_challenger_adv_1 < -0.05) return false;
  if (best_challenger_adv_1 > 0.0) return true;
  return std::abs(best_challenger_adv_1 - eff_margin) <= std::max(0.0, close_gap);
}

inline int RunSHStage1ClockedWaves(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    int r_stage1,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode,
    bool has_deadline,
    bool full_clock_stage2,
    double max_time_ms,
    double s1_deadline_frac,
    std::chrono::steady_clock::time_point start_time,
    std::chrono::steady_clock::time_point stage1_deadline,
    std::chrono::steady_clock::time_point final_deadline,
    std::chrono::steady_clock::time_point s1_t0,
    int max_inflight_worlds,
    TurnSearchTree* active_tree,
    std::vector<std::vector<double>>& per_candidate_rollouts,
    int& new_rollouts_executed,
    const std::vector<Action>& second_actions,
    const std::vector<Action>& graft_actions,
    double win_speed_tiebreak_eps,
    const EndgamePly2Config* eff_ply2_s1,
    const IntrigueBeliefConfig* belief_cfg,
    int initial_seed_offset = 0,
    const std::atomic<bool>* cancel_flag = nullptr,
    double hybrid_terminal_alpha = 1.0) {
  const int pre_s1 = per_candidate_rollouts.empty()
      ? 0
      : static_cast<int>(per_candidate_rollouts[0].size());
  const int rem_stage1 = std::max(0, r_stage1 - pre_s1);
  if (rem_stage1 <= 0 ||
      (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
    return 0;
  }

  const size_t K = ordered_candidates.size();
  std::vector<size_t> candidate_indices(K);
  std::iota(candidate_indices.begin(), candidate_indices.end(), 0);
  const bool caller_small_cap =
      (max_inflight_worlds > 0 && max_inflight_worlds < 64);
  const int s1_eval_scale =
      std::max<int>(1, static_cast<int>(evaluators.size()));
  const int s1_inflight = caller_small_cap
      ? max_inflight_worlds
      : (full_clock_stage2
             ? std::min(128 * s1_eval_scale,
                        std::max(max_inflight_worlds,
                                 (256 * s1_eval_scale) / static_cast<int>(K)))
             : max_inflight_worlds);

  int s1_waves_completed = 0;
  if (!full_clock_stage2 || !has_deadline) {
    RunClockedPairedRolloutStage(
        state, dune, search_player, evaluators, ordered_candidates,
        candidate_indices, rem_stage1, /*world_seed_offset=*/initial_seed_offset,
        decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
        stage1_deadline, active_tree, per_candidate_rollouts,
        new_rollouts_executed, s1_inflight, /*resample_from_infostate=*/true,
        &second_actions, &graft_actions,
        win_speed_tiebreak_eps, eff_ply2_s1, belief_cfg, cancel_flag,
        /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
        hybrid_terminal_alpha);
    return s1_waves_completed;
  }

  const int w0 = std::min(
      rem_stage1,
      (max_time_ms <= 1600.0)
          ? 2
          : ((max_time_ms <= 3500.0) ? 4 : std::clamp(r_stage1 / 2, 4, 32)));
  RunClockedPairedRolloutStage(
      state, dune, search_player, evaluators, ordered_candidates,
      candidate_indices, w0, /*world_seed_offset=*/initial_seed_offset,
      decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
      final_deadline, active_tree, per_candidate_rollouts,
      new_rollouts_executed, std::min(s1_inflight, w0),
      /*resample_from_infostate=*/true,
      &second_actions, &graft_actions,
      win_speed_tiebreak_eps, eff_ply2_s1, belief_cfg, cancel_flag,
      /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
      hybrid_terminal_alpha);

  int s1_done = per_candidate_rollouts.empty()
      ? 0
      : static_cast<int>(per_candidate_rollouts[0].size());
  const int kept_w0 = s1_done - pre_s1;
  if (kept_w0 >= w0) {
    s1_waves_completed = 1;
  }
  int s1_seed_offset = initial_seed_offset + w0;
  if (kept_w0 >= w0 && s1_done < r_stage1) {
    const double w0_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - s1_t0).count();
    double s1_cur_ms = std::max(
        0.05, w0_ms / static_cast<double>(K * std::max(1, kept_w0)));
    const double s1_stop_frac = (max_time_ms <= 2500.0) ? 0.45 : 0.38;
    while (s1_done < r_stage1) {
      if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        break;
      }
      const double s1_el = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start_time).count();
      if (s1_el >= s1_stop_frac * max_time_ms ||
          (s1_waves_completed > 0 &&
           (s1_deadline_frac * max_time_ms - s1_el) <
               0.85 * (s1_el / s1_waves_completed))) {
        break;
      }
      const double s1_rem_ms =
          0.76 * std::max(0.0, s1_deadline_frac * max_time_ms - s1_el);
      const int next_w = std::min(
          r_stage1 - s1_done,
          static_cast<int>(s1_rem_ms / (static_cast<double>(K) * s1_cur_ms)));
      if (next_w < 2) break;
      const int before_s1 = s1_done;
      const auto s1_wt0 = std::chrono::steady_clock::now();
      RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, ordered_candidates,
          candidate_indices, next_w, /*world_seed_offset=*/s1_seed_offset,
          decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
          stage1_deadline, active_tree, per_candidate_rollouts,
          new_rollouts_executed, std::min(s1_inflight, next_w),
          /*resample_from_infostate=*/true,
          &second_actions, &graft_actions,
          win_speed_tiebreak_eps, eff_ply2_s1, belief_cfg, cancel_flag,
          /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
          hybrid_terminal_alpha);
      s1_done = static_cast<int>(per_candidate_rollouts[0].size());
      const int kept_s1 = s1_done - before_s1;
      const double s1_wt_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - s1_wt0).count();
      s1_seed_offset += next_w;
      if (kept_s1 < next_w || kept_s1 <= 0) break;
      s1_waves_completed++;
      if (s1_wt_ms > 0.0) {
        s1_cur_ms = 0.3 * s1_cur_ms +
                    0.7 * (s1_wt_ms / static_cast<double>(K * kept_s1));
      }
    }
  }
  return s1_waves_completed;
}

inline void RunSHStage2ClockedWaves(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    size_t best_c_idx,
    int r_stage1,
    int r_stage1_done,
    int r_stage2,
    double stage1_elapsed_ms,
    double raw_mean_1,
    double min_override_margin,
    double prior_penalty_best,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode,
    bool has_deadline,
    bool full_clock_stage2,
    double max_time_ms,
    std::chrono::steady_clock::time_point start_time,
    std::chrono::steady_clock::time_point final_deadline,
    int max_inflight_worlds,
    TurnSearchTree* active_tree,
    std::vector<std::vector<double>>& per_candidate_rollouts,
    int& new_rollouts_executed,
    int& stage2_planned_worlds,
    const std::vector<Action>& second_actions,
    const std::vector<Action>& graft_actions,
    double win_speed_tiebreak_eps,
    bool ceiling_aware_margin,
    const EndgamePly2Config* eff_ply2_s2,
    const IntrigueBeliefConfig* belief_cfg,
    size_t second_best_c_idx = 0,
    const SHStage2Config& sh_s2_cfg = {},
    double prior_penalty_second = 0.0,
    int initial_seed_offset = -1,
    const std::vector<size_t>* initial_stage2_cands = nullptr,
    double s1_ms_per_sim_override = -1.0,
    const std::atomic<bool>* cancel_flag = nullptr,
    double hybrid_terminal_alpha = 1.0,
    bool is_combat_or_commit = false) {
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return;
  }
  const size_t K = ordered_candidates.size();
  const double rem_ms_init = has_deadline
      ? std::max(0.0, 0.955 * max_time_ms - stage1_elapsed_ms)
      : 0.0;
  const bool use_3arm =
      sh_s2_cfg.enable_three_arm_stage2 &&
      second_best_c_idx > 0 &&
      second_best_c_idx != best_c_idx &&
      (!has_deadline || rem_ms_init >= sh_s2_cfg.three_arm_min_rem_ms);
  std::vector<size_t> stage2_cands = use_3arm
      ? std::vector<size_t>{0, best_c_idx, second_best_c_idx}
      : std::vector<size_t>{0, best_c_idx};
  if (initial_stage2_cands != nullptr && !initial_stage2_cands->empty()) {
    stage2_cands = *initial_stage2_cands;
  }
  const int already_s2 = per_candidate_rollouts.empty()
      ? 0
      : std::max(0, static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done);
  int seed_offset = (initial_seed_offset >= 0) ? initial_seed_offset : r_stage1;
  const int worker_s2_cap =
      128 * std::max<int>(1, static_cast<int>(evaluators.size()));
  const bool caller_small_cap =
      (max_inflight_worlds > 0 && max_inflight_worlds < 64);
  const int s2_inflight = std::min(
      worker_s2_cap,
      caller_small_cap ? max_inflight_worlds : std::max(max_inflight_worlds, 128));
  if (!full_clock_stage2 || !has_deadline) {
    const int rem_s2 = std::max(0, r_stage2 - already_s2);
    if (rem_s2 <= 0) {
      return;
    }
    if (stage2_cands.size() <= 2) {
      RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, ordered_candidates,
          stage2_cands, rem_s2, /*world_seed_offset=*/seed_offset,
          decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
          final_deadline, active_tree, per_candidate_rollouts,
          new_rollouts_executed, s2_inflight, /*resample_from_infostate=*/true,
          &second_actions, &graft_actions,
          win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg, cancel_flag,
          /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
          hybrid_terminal_alpha);
      return;
    }
    const int prune_thresh = std::max(2, sh_s2_cfg.three_arm_min_prune_worlds);
    if (already_s2 < prune_thresh) {
      const int r_prune_rem = std::min(rem_s2, prune_thresh - already_s2);
      const int kept_prune = RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, ordered_candidates,
          stage2_cands, r_prune_rem, /*world_seed_offset=*/seed_offset,
          decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
          final_deadline, active_tree, per_candidate_rollouts,
          new_rollouts_executed, s2_inflight, /*resample_from_infostate=*/true,
          &second_actions, &graft_actions,
          win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg, cancel_flag,
          /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
          hybrid_terminal_alpha);
      seed_offset += r_prune_rem;
      if (kept_prune < r_prune_rem ||
          (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed))) {
        return;
      }
    }
    const int total_s2_now =
        static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done;
    const int rem_after_prune = r_stage2 - total_s2_now;
    if (rem_after_prune > 0) {
      TryPruneThreeArmStage2(
          stage2_cands, per_candidate_rollouts, r_stage1_done, total_s2_now,
          prior_penalty_best, prior_penalty_second, sh_s2_cfg);
      RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, ordered_candidates,
          stage2_cands, rem_after_prune, /*world_seed_offset=*/seed_offset,
          decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
          final_deadline, active_tree, per_candidate_rollouts,
          new_rollouts_executed, s2_inflight, /*resample_from_infostate=*/true,
          &second_actions, &graft_actions,
          win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg, cancel_flag,
          /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
          hybrid_terminal_alpha);
    }
    return;
  }

  stage2_planned_worlds = already_s2;
  double cur_ms_per_sim = (s1_ms_per_sim_override > 0.0)
      ? s1_ms_per_sim_override
      : (stage1_elapsed_ms /
         std::max(1.0, static_cast<double>(K * r_stage1_done)));
  const double base_s2_margin_est = ComputeEffectiveOverrideMargin(
      min_override_margin, raw_mean_1, win_speed_tiebreak_eps,
      ceiling_aware_margin);
  if (stage2_cands.size() == 3) {
    TryPruneThreeArmStage2(
        stage2_cands, per_candidate_rollouts, r_stage1_done, already_s2,
        prior_penalty_best, prior_penalty_second, sh_s2_cfg);
  }
  while (true) {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
      break;
    }
    const double total_elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_time).count();
    const int s2_done_now =
        static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done;
    if (s2_done_now >= 2 && total_elapsed_ms >= 0.90 * max_time_ms) {
      break;
    }
    if (ShouldEarlyStopTwoArmStage2(
            stage2_cands, per_candidate_rollouts, r_stage1_done, s2_done_now,
            base_s2_margin_est, prior_penalty_best, second_best_c_idx,
            prior_penalty_second, sh_s2_cfg, is_combat_or_commit,
            &ordered_candidates, dune)) {
      break;
    }
    const double rem_ms = std::max(0.0, 0.955 * max_time_ms - total_elapsed_ms);
    if (s2_done_now >= 2 && rem_ms < std::max(60.0, 4.5 * cur_ms_per_sim)) {
      break;
    }
    const double wave_target_ms = (s2_done_now == 0)
        ? (0.55 * rem_ms)
        : (0.76 * rem_ms);
    const int max_wave_w = (s2_done_now == 0) ? 128 : 256;
    const double est_sims = wave_target_ms / std::max(0.05, cur_ms_per_sim);
    const int wave_worlds = std::clamp(
        static_cast<int>(est_sims / static_cast<double>(stage2_cands.size())),
        2, max_wave_w);
    stage2_planned_worlds += wave_worlds;
    const int before_size = static_cast<int>(per_candidate_rollouts[0].size());
    const auto wt0 = std::chrono::steady_clock::now();
    RunClockedPairedRolloutStage(
        state, dune, search_player, evaluators, ordered_candidates,
        stage2_cands, wave_worlds, /*world_seed_offset=*/seed_offset,
        decision_seed, crn_mode, /*sample_opponent_leader_draft=*/false,
        final_deadline, active_tree, per_candidate_rollouts,
        new_rollouts_executed, std::min(s2_inflight, wave_worlds),
        /*resample_from_infostate=*/true,
        &second_actions, &graft_actions,
        win_speed_tiebreak_eps, eff_ply2_s2, belief_cfg, cancel_flag,
        /*out_next_round_probes=*/nullptr, /*capture_boundary_obs=*/false,
        hybrid_terminal_alpha);
    const int wave_kept =
        static_cast<int>(per_candidate_rollouts[0].size()) - before_size;
    const double wt_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wt0).count();
    seed_offset += wave_worlds;
    if (wave_kept < wave_worlds || wave_kept <= 0) {
      break;
    }
    if (wt_ms > 0.0) {
      cur_ms_per_sim = 0.25 * cur_ms_per_sim +
                       0.75 * (wt_ms / static_cast<double>(stage2_cands.size() * wave_kept));
    }
    if (stage2_cands.size() == 3) {
      const int s2_done_after =
          static_cast<int>(per_candidate_rollouts[0].size()) - r_stage1_done;
      TryPruneThreeArmStage2(
          stage2_cands, per_candidate_rollouts, r_stage1_done, s2_done_after,
          prior_penalty_best, prior_penalty_second, sh_s2_cfg);
    }
  }
}

inline void RunPairedDecisionClockedWaves(
    const State& state,
    const DuneImperiumState* dune,
    Player search_player,
    const std::vector<std::shared_ptr<BatchedNNEvaluator>>& evaluators,
    const std::vector<Action>& ordered_candidates,
    int rollouts_per_action,
    uint64_t decision_seed,
    SearchRolloutCrnMode crn_mode,
    bool sample_opponent_leader_draft,
    double max_time_ms,
    int max_inflight_worlds,
    bool resample_from_infostate,
    double win_speed_tiebreak_eps,
    std::chrono::steady_clock::time_point s1_t0,
    TurnSearchTree* active_tree,
    std::vector<std::vector<double>>& per_candidate_rollouts,
    int& new_rollouts_executed,
    const std::atomic<bool>* cancel_flag = nullptr) {
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return;
  }
  const size_t K = ordered_candidates.size();
  const auto deadline_tp = (max_time_ms > 0.0)
      ? (s1_t0 +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
             std::chrono::duration<double, std::milli>(max_time_ms)))
      : std::chrono::steady_clock::time_point::max();

  std::vector<size_t> candidate_indices(K);
  std::iota(candidate_indices.begin(), candidate_indices.end(), 0);

  int seed_offset = 0;
  int first_wave = (max_time_ms > 0.0) ? std::min(rollouts_per_action, 512) : rollouts_per_action;
  const auto w0_t0 = std::chrono::steady_clock::now();
  RunClockedPairedRolloutStage(
      state, dune, search_player, evaluators, ordered_candidates,
      candidate_indices, first_wave, /*world_seed_offset=*/seed_offset,
      decision_seed, crn_mode, sample_opponent_leader_draft,
      deadline_tp, active_tree, per_candidate_rollouts,
      new_rollouts_executed, max_inflight_worlds,
      resample_from_infostate, /*second_actions=*/nullptr,
      /*graft_actions=*/nullptr, win_speed_tiebreak_eps,
      /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr, cancel_flag);
  seed_offset += first_wave;

  if (max_time_ms > 0.0 && !per_candidate_rollouts.empty()) {
    int done_w = static_cast<int>(per_candidate_rollouts[0].size());
    double w_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - w0_t0).count();
    double cur_ms_per_sim = (done_w > 0 && w_ms > 0.0)
        ? (w_ms / static_cast<double>(K * done_w))
        : 10.0;
    while (done_w >= first_wave) {
      if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        break;
      }
      const double total_elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - s1_t0).count();
      if (total_elapsed_ms >= 0.88 * max_time_ms) break;
      const double rem_ms =
          0.72 * std::max(0.0, 0.955 * max_time_ms - total_elapsed_ms);
      if (rem_ms < 2.0 * static_cast<double>(K) * std::max(0.2, cur_ms_per_sim)) {
        break;
      }
      const double est_sims = rem_ms / std::max(0.05, cur_ms_per_sim);
      int wave_worlds = std::clamp(
          static_cast<int>(est_sims / static_cast<double>(K)), 2, 256);
      const int before_w = static_cast<int>(per_candidate_rollouts[0].size());
      const auto wt0 = std::chrono::steady_clock::now();
      RunClockedPairedRolloutStage(
          state, dune, search_player, evaluators, ordered_candidates,
          candidate_indices, wave_worlds, /*world_seed_offset=*/seed_offset,
          decision_seed, crn_mode, sample_opponent_leader_draft,
          deadline_tp, active_tree, per_candidate_rollouts,
          new_rollouts_executed, max_inflight_worlds,
          resample_from_infostate, /*second_actions=*/nullptr,
          /*graft_actions=*/nullptr, win_speed_tiebreak_eps,
          /*ply2_cfg=*/nullptr, /*belief_cfg=*/nullptr, cancel_flag);
      const int kept_w = static_cast<int>(per_candidate_rollouts[0].size()) - before_w;
      const double wt_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - wt0).count();
      seed_offset += wave_worlds;
      if (kept_w < wave_worlds || kept_w <= 0) break;
      if (wt_ms > 0.0) {
        cur_ms_per_sim = 0.3 * cur_ms_per_sim +
                         0.7 * (wt_ms / static_cast<double>(K * kept_w));
      }
    }
  }
}

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_WIDE_ROLLOUT_HELPERS_H_
