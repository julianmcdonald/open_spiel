#include "open_spiel/examples/dune_ftt_network_internal.h"

#include <ATen/autocast_mode.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "open_spiel/examples/dune_ftt_cuda_kernels.h"

namespace open_spiel {
namespace dune_ftt {

// ---------------------------------------------------------------------------
// DuneFttFieldEncoderImpl
// ---------------------------------------------------------------------------
DuneFttFieldEncoderImpl::DuneFttFieldEncoderImpl(const FttConfig& cfg,
                                                 bool is_critic)
    : cfg_(cfg), is_critic_(is_critic) {
  const int64_t d_e = cfg_.entity_embed_dim;
  const int64_t d_m = cfg_.d_model;

  card_emb = register_module(
      "card_emb", torch::nn::Embedding(kFttNumCardIds + 1, d_e));
  intrigue_emb = register_module(
      "intrigue_emb", torch::nn::Embedding(kFttNumIntrigueIds + 1, d_e));
  tech_emb = register_module(
      "tech_emb", torch::nn::Embedding(kFttNumTechIds + 1, d_e));
  space_emb = register_module(
      "space_emb", torch::nn::Embedding(kFttNumSpaceIds, d_e));
  conflict_emb = register_module(
      "conflict_emb", torch::nn::Embedding(kFttNumConflictIds + 1, d_e));
  leader_emb = register_module(
      "leader_emb", torch::nn::Embedding(kFttNumLeaderIds + 1, d_e));

  card_content_table =
      register_buffer("card_content_table", BuildCardContentTable());
  intrigue_content_table =
      register_buffer("intrigue_content_table", BuildIntrigueContentTable());
  tech_content_table =
      register_buffer("tech_content_table", BuildTechContentTable());
  space_content_table =
      register_buffer("space_content_table", BuildSpaceContentTable());
  conflict_content_table =
      register_buffer("conflict_content_table", BuildConflictContentTable());

  card_content_proj = register_module(
      "card_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kCardContentDim, d_e).bias(false)));
  intrigue_content_proj = register_module(
      "intrigue_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kIntrigueContentDim, d_e).bias(false)));
  tech_content_proj = register_module(
      "tech_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kTechContentDim, d_e).bias(false)));
  space_content_proj = register_module(
      "space_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kSpaceContentDim, d_e).bias(false)));
  conflict_content_proj = register_module(
      "conflict_content_proj",
      torch::nn::Linear(
          torch::nn::LinearOptions(kConflictContentDim, d_e).bias(false)));

  // Self player: leader(d_e) + helena(d_e) + 4*topdeck(4*d_e) + tech_owned(d_e)
  //   + tech_flipped(d_e) + 5*self_card_bags(5*d_e) + self_intrigue(d_e)
  //   + player_scalars(36) = 14*d_e + 36
  // Opp players: leader(d_e) + helena(d_e) + 4*topdeck(4*d_e) + tech_owned(d_e)
  //   + tech_flipped(d_e) + 4*opp_card_bags(4*d_e) + opp_known_hand(d_e)
  //   + opp_ilesa(d_e) + player_scalars(36) = 14*d_e + 36
  const int64_t player_in_dim = 14 * d_e + kFttPlayerScalarDim;
  self_player_proj = register_module(
      "self_player_proj", torch::nn::Linear(player_in_dim, d_m));
  opp_player_proj = register_module(
      "opp_player_proj", torch::nn::Linear(player_in_dim, d_m));

  space_proj = register_module(
      "space_proj", torch::nn::Linear(d_e + kFttSpaceScalarDim, d_m));
  market_proj = register_module(
      "market_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  reserve_proj = register_module(
      "reserve_proj", torch::nn::Linear(kFttMarketScalarDim, d_m));
  tleilaxu_proj = register_module(
      "tleilaxu_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  tech_proj = register_module(
      "tech_proj", torch::nn::Linear(d_e + kFttMarketScalarDim, d_m));
  faction_proj = register_module(
      "faction_proj", torch::nn::Linear(kFttFactionScalarDim, d_m));
  conflict_proj = register_module(
      "conflict_proj", torch::nn::Linear(d_e + kFttConflictScalarDim, d_m));
  hand_proj = register_module(
      "hand_proj", torch::nn::Linear(d_e + kFttHandIntrigueScalarDim, d_m));
  intrigue_proj = register_module(
      "intrigue_proj", torch::nn::Linear(d_e + kFttHandIntrigueScalarDim, d_m));
  global_proj = register_module(
      "global_proj", torch::nn::Linear(5 * d_e + kFttGlobalScalarDim, d_m));

  if (is_critic_) {
    // 2*priv_card_bags(2*d_e) + opp_intrigue(d_e) + ilesa_set_aside(d_e) + vladimir(4)
    priv_player_proj = register_module(
        "priv_player_proj", torch::nn::Linear(4 * d_e + 4, d_m));
    // 3 opponents per faction
    priv_faction_proj =
        register_module("priv_faction_proj", torch::nn::Linear(3, d_m));
  }

  field_pos_emb = register_parameter(
      "field_pos_emb", torch::randn({cfg_.num_fields, d_m}) * 0.02);
}

void DuneFttFieldEncoderImpl::PrepareInferenceCache(torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = field_pos_emb.device();
  cached_card_repr_ =
      (ToIfNeeded(card_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(card_content_table, dev, dtype),
                  ToIfNeeded(card_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_card_repr_126_ = cached_card_repr_.narrow(0, 0, kFttNumCardIds);

  cached_intr_repr_ =
      (ToIfNeeded(intrigue_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(intrigue_content_table, dev, dtype),
                  ToIfNeeded(intrigue_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_intr_repr_62_ = cached_intr_repr_.narrow(0, 0, kFttNumIntrigueIds);

  cached_tech_repr_ =
      (ToIfNeeded(tech_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(tech_content_table, dev, dtype),
                  ToIfNeeded(tech_content_proj->weight, dev, dtype)))
          .contiguous();
  cached_tech_repr_18_ = cached_tech_repr_.narrow(0, 0, kFttNumTechIds);

  cached_space_repr_ =
      (ToIfNeeded(space_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(space_content_table, dev, dtype),
                  ToIfNeeded(space_content_proj->weight, dev, dtype)))
          .contiguous();

  {
    const int64_t d_e = cfg_.entity_embed_dim;
    torch::Tensor space_w_emb =
        ToIfNeeded(space_proj->weight.narrow(1, 0, d_e), dev, dtype);
    cached_space_scalar_w_ =
        ToIfNeeded(space_proj->weight.narrow(1, d_e, kFttSpaceScalarDim),
                   dev, dtype)
            .contiguous();
    c10::optional<torch::Tensor> space_b_opt =
        space_proj->bias.defined()
            ? c10::optional<torch::Tensor>(
                  ToIfNeeded(space_proj->bias, dev, dtype))
            : c10::nullopt;
    cached_space_const_bias_ =
        at::linear(cached_space_repr_, space_w_emb, space_b_opt)
            .unsqueeze(0)
            .contiguous();
  }

  cached_conflict_repr_ =
      (ToIfNeeded(conflict_emb->weight, dev, dtype) +
       at::linear(ToIfNeeded(conflict_content_table, dev, dtype),
                  ToIfNeeded(conflict_content_proj->weight, dev, dtype)))
          .contiguous();

  cached_field_pos_emb_ =
      ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0).contiguous();
  infer_cache_valid_ = true;
}

bool DuneFttFieldEncoderImpl::RefreshInferenceCacheInPlace(
    torch::ScalarType dtype) {
  torch::NoGradGuard no_grad;
  const auto dev = field_pos_emb.device();
  const int64_t d_e = cfg_.entity_embed_dim;
  const int64_t d_m = cfg_.d_model;
  const bool valid =
      infer_cache_valid_ &&
      HasExactCacheTensor(cached_card_repr_, dev, dtype,
                          {kFttNumCardIds + 1, d_e}) &&
      HasExactAliasTensor(cached_card_repr_126_, cached_card_repr_, dev, dtype,
                          {kFttNumCardIds, d_e}) &&
      HasExactCacheTensor(cached_intr_repr_, dev, dtype,
                          {kFttNumIntrigueIds + 1, d_e}) &&
      HasExactAliasTensor(cached_intr_repr_62_, cached_intr_repr_, dev, dtype,
                          {kFttNumIntrigueIds, d_e}) &&
      HasExactCacheTensor(cached_tech_repr_, dev, dtype,
                          {kFttNumTechIds + 1, d_e}) &&
      HasExactAliasTensor(cached_tech_repr_18_, cached_tech_repr_, dev, dtype,
                          {kFttNumTechIds, d_e}) &&
      HasExactCacheTensor(cached_space_repr_, dev, dtype,
                          {kFttNumSpaceIds, d_e}) &&
      HasExactCacheTensor(cached_space_scalar_w_, dev, dtype,
                          {d_m, kFttSpaceScalarDim}) &&
      HasExactCacheTensor(cached_space_const_bias_, dev, dtype,
                          {1, kFttNumSpaceIds, d_m}) &&
      HasExactCacheTensor(cached_conflict_repr_, dev, dtype,
                          {kFttNumConflictIds + 1, d_e}) &&
      HasExactCacheTensor(cached_field_pos_emb_, dev, dtype,
                          {1, cfg_.num_fields, d_m});
  if (!valid) {
    PrepareInferenceCache(dtype);
    return false;
  }
  auto copy_entity = [&](torch::Tensor& dst, const torch::nn::Embedding& emb,
                         const torch::Tensor& table,
                         const torch::nn::Linear& proj) {
    dst.copy_(ToIfNeeded(emb->weight, dev, dtype) +
              at::linear(ToIfNeeded(table, dev, dtype),
                         ToIfNeeded(proj->weight, dev, dtype)));
  };
  copy_entity(cached_card_repr_, card_emb, card_content_table,
              card_content_proj);
  copy_entity(cached_intr_repr_, intrigue_emb, intrigue_content_table,
              intrigue_content_proj);
  copy_entity(cached_tech_repr_, tech_emb, tech_content_table,
              tech_content_proj);
  copy_entity(cached_space_repr_, space_emb, space_content_table,
              space_content_proj);
  {
    cached_space_scalar_w_.copy_(
        ToIfNeeded(space_proj->weight.narrow(1, d_e, kFttSpaceScalarDim),
                   dev, dtype));
    torch::Tensor space_w_emb =
        ToIfNeeded(space_proj->weight.narrow(1, 0, d_e), dev, dtype);
    c10::optional<torch::Tensor> space_b_opt =
        space_proj->bias.defined()
            ? c10::optional<torch::Tensor>(
                  ToIfNeeded(space_proj->bias, dev, dtype))
            : c10::nullopt;
    cached_space_const_bias_.copy_(
        at::linear(cached_space_repr_, space_w_emb, space_b_opt).unsqueeze(0));
  }
  copy_entity(cached_conflict_repr_, conflict_emb, conflict_content_table,
              conflict_content_proj);
  cached_field_pos_emb_.copy_(
      ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0));
  return true;
}

void DuneFttFieldEncoderImpl::InvalidateInferenceCache() {
  cached_card_repr_ = torch::Tensor();
  cached_card_repr_126_ = torch::Tensor();
  cached_intr_repr_ = torch::Tensor();
  cached_intr_repr_62_ = torch::Tensor();
  cached_tech_repr_ = torch::Tensor();
  cached_tech_repr_18_ = torch::Tensor();
  cached_space_repr_ = torch::Tensor();
  cached_space_scalar_w_ = torch::Tensor();
  cached_space_const_bias_ = torch::Tensor();
  cached_conflict_repr_ = torch::Tensor();
  cached_field_pos_emb_ = torch::Tensor();
  infer_cache_valid_ = false;
}

torch::Tensor DuneFttFieldEncoderImpl::forward(
    const FttStepBatch& batch, const FttPrivilegedBatch* priv_opt) {
  const int64_t N = batch.player_scalars.size(0);
  const auto dev = field_pos_emb.device();
  const auto dtype =
      (field_pos_emb.is_cuda() && at::autocast::is_autocast_enabled(at::kCUDA))
          ? at::autocast::get_autocast_dtype(at::kCUDA)
          : field_pos_emb.scalar_type();
  const int64_t d_e = cfg_.entity_embed_dim;

  if (N == 0) {
    return torch::empty({0, cfg_.num_fields, cfg_.d_model},
                        field_pos_emb.options().dtype(dtype));
  }

  const bool use_infer_cache =
      !is_training() && infer_cache_valid_ && cached_field_pos_emb_.defined() &&
      cached_field_pos_emb_.device() == dev &&
      cached_field_pos_emb_.scalar_type() == dtype;

  // Combined entity tables [vocab, d_e]
  torch::Tensor card_repr;
  torch::Tensor card_repr_126;
  torch::Tensor intr_repr;
  torch::Tensor intr_repr_62;
  torch::Tensor tech_repr;
  torch::Tensor tech_repr_18;
  torch::Tensor space_repr;
  torch::Tensor conflict_repr;

  if (use_infer_cache) {
    card_repr = cached_card_repr_;
    card_repr_126 = cached_card_repr_126_;
    intr_repr = cached_intr_repr_;
    intr_repr_62 = cached_intr_repr_62_;
    tech_repr = cached_tech_repr_;
    tech_repr_18 = cached_tech_repr_18_;
    space_repr = cached_space_repr_;
    conflict_repr = cached_conflict_repr_;
  } else {
    card_repr =
        ToDtypeIfNeeded(card_emb->weight, dtype) +
        card_content_proj->forward(ToDtypeIfNeeded(card_content_table, dtype));
    card_repr_126 = card_repr.narrow(0, 0, kFttNumCardIds);

    intr_repr =
        ToDtypeIfNeeded(intrigue_emb->weight, dtype) +
        intrigue_content_proj->forward(
            ToDtypeIfNeeded(intrigue_content_table, dtype));
    intr_repr_62 = intr_repr.narrow(0, 0, kFttNumIntrigueIds);

    tech_repr =
        ToDtypeIfNeeded(tech_emb->weight, dtype) +
        tech_content_proj->forward(ToDtypeIfNeeded(tech_content_table, dtype));
    tech_repr_18 = tech_repr.narrow(0, 0, kFttNumTechIds);

    space_repr =
        ToDtypeIfNeeded(space_emb->weight, dtype) +
        space_content_proj->forward(ToDtypeIfNeeded(space_content_table, dtype));

    conflict_repr =
        ToDtypeIfNeeded(conflict_emb->weight, dtype) +
        conflict_content_proj->forward(
            ToDtypeIfNeeded(conflict_content_table, dtype));
  }

  // 1. Players (0..3)
  torch::Tensor p_leader = ToDtypeIfNeeded(
      leader_emb->forward(ToIfNeeded(batch.player_leader_ids, dev, torch::kInt64)
                              .clamp(0, kFttNumLeaderIds)),
      dtype);  // [N, 4, d_e]
  torch::Tensor p_helena;
  torch::Tensor p_topdeck;
  torch::Tensor market_card;
  torch::Tensor tlx_card;
  if (batch.card_ids_28.defined()) {
    torch::Tensor all_cid_emb = torch::embedding(
        card_repr, ToIfNeeded(batch.card_ids_28, dev, torch::kInt64)
                       .clamp(0, kFttNumCardIds));  // [N, 28, d_e]
    p_helena = all_cid_emb.narrow(1, 0, 4);
    p_topdeck = all_cid_emb.narrow(1, 4, 16).reshape({N, 4, 4 * d_e});
    market_card = all_cid_emb.narrow(1, 20, 5);
    tlx_card = all_cid_emb.narrow(1, 25, 3);
  } else {
    p_helena = torch::embedding(
        card_repr,
        ToIfNeeded(batch.player_helena_reserve_ids, dev, torch::kInt64)
            .clamp(0, kFttNumCardIds));  // [N, 4, d_e]
    p_topdeck =
        torch::embedding(
            card_repr,
            ToIfNeeded(batch.player_known_topdeck_ids, dev, torch::kInt64)
                .clamp(0, kFttNumCardIds))
            .reshape({N, 4, 4 * d_e});
  }
  torch::Tensor p_tech_owned;
  torch::Tensor p_tech_flipped;
  if (batch.all_tech_bags_8.defined()) {
    torch::Tensor all_tech = torch::matmul(
        ToIfNeeded(batch.all_tech_bags_8, dev, dtype).contiguous(),
        tech_repr_18);  // [N, 8, d_e]
    p_tech_owned = all_tech.narrow(1, 0, 4);
    p_tech_flipped = all_tech.narrow(1, 4, 4);
  } else {
    p_tech_owned = torch::matmul(
        ToIfNeeded(batch.player_tech_owned, dev, dtype), tech_repr_18);
    p_tech_flipped = torch::matmul(
        ToIfNeeded(batch.player_tech_flipped, dev, dtype), tech_repr_18);
  }
  torch::Tensor p_scalars =
      ToIfNeeded(batch.player_scalars, dev, dtype);  // [N, 4, 36]

  torch::Tensor p_common = torch::cat(
      {p_leader, p_helena, p_topdeck, p_tech_owned, p_tech_flipped, p_scalars},
      /*dim=*/-1);  // [N, 4, 8*d_e + 36]

  torch::Tensor self_bags;
  torch::Tensor opp_bags;
  torch::Tensor opp_known_hand;
  torch::Tensor opp_ilesa;
  if (batch.all_card_bags_23.defined()) {
    torch::Tensor all_cards = torch::matmul(
        ToIfNeeded(batch.all_card_bags_23, dev, dtype).contiguous(),
        card_repr_126);  // [N, 23, d_e]
    self_bags = all_cards.narrow(1, 0, 5).reshape({N, 1, 5 * d_e});
    opp_bags = all_cards.narrow(1, 5, 12).reshape({N, 3, 4 * d_e});
    opp_known_hand = all_cards.narrow(1, 17, 3);
    opp_ilesa = all_cards.narrow(1, 20, 3);
  } else {
    self_bags =
        torch::matmul(ToIfNeeded(batch.player_self_card_bags, dev, dtype),
                      card_repr_126)
            .reshape({N, 1, 5 * d_e});
    opp_bags =
        torch::matmul(ToIfNeeded(batch.player_opp_card_bags, dev, dtype),
                      card_repr_126)
            .reshape({N, 3, 4 * d_e});
    opp_known_hand = torch::matmul(
        ToIfNeeded(batch.opp_known_hand_bags, dev, dtype), card_repr_126);
    opp_ilesa = torch::matmul(
        ToIfNeeded(batch.opp_ilesa_candidates, dev, dtype), card_repr_126);
  }
  torch::Tensor self_intr =
      torch::matmul(ToIfNeeded(batch.self_intrigue_bag, dev, dtype),
                    intr_repr_62)
          .unsqueeze(1);  // [N, 1, d_e]
  torch::Tensor self_in =
      torch::cat({p_common.narrow(1, 0, 1), self_bags, self_intr}, /*dim=*/-1);
  torch::Tensor self_f = self_player_proj->forward(self_in);  // [N, 1, d_m]

  torch::Tensor opp_in =
      torch::cat({p_common.narrow(1, 1, 3), opp_bags, opp_known_hand, opp_ilesa},
                 /*dim=*/-1);
  torch::Tensor opp_f = opp_player_proj->forward(opp_in);  // [N, 3, d_m]

  if (is_critic_ && priv_opt != nullptr) {
    torch::Tensor priv_bags =
        torch::matmul(ToIfNeeded(priv_opt->opp_private_card_bags, dev, dtype),
                      card_repr_126)
            .reshape({N, 3, 2 * d_e});
    torch::Tensor priv_intr = torch::matmul(
        ToIfNeeded(priv_opt->opp_intrigue_bags, dev, dtype), intr_repr_62);
    torch::Tensor priv_ilesa = torch::embedding(
        card_repr,
        ToIfNeeded(priv_opt->opp_ilesa_set_aside_ids, dev, torch::kInt64)
            .clamp(0, kFttNumCardIds));
    torch::Tensor priv_vlad =
        ToIfNeeded(priv_opt->opp_vladimir_secrets, dev, dtype);
    torch::Tensor priv_in =
        torch::cat({priv_bags, priv_intr, priv_ilesa, priv_vlad}, /*dim=*/-1);
    opp_f = opp_f + priv_player_proj->forward(priv_in);
  }
  torch::Tensor player_f = torch::cat({self_f, opp_f}, /*dim=*/1);  // [N, 4, d_m]

  // 2. Spaces (4..25)
  torch::Tensor space_f;
  if (use_infer_cache && cached_space_scalar_w_.defined() &&
      cached_space_const_bias_.defined()) {
    space_f = at::linear(ToIfNeeded(batch.space_scalars, dev, dtype),
                         cached_space_scalar_w_) +
              cached_space_const_bias_;
  } else {
    torch::Tensor space_in = torch::cat(
        {space_repr.unsqueeze(0).expand({N, kFttNumSpaceIds, d_e}),
         ToIfNeeded(batch.space_scalars, dev, dtype)},
        /*dim=*/-1);
    space_f = space_proj->forward(space_in);  // [N, 22, d_m]
  }

  // 3. Market (26..30)
  if (!market_card.defined()) {
    market_card = torch::embedding(
        card_repr, ToIfNeeded(batch.market_card_ids, dev, torch::kInt64)
                       .clamp(0, kFttNumCardIds));
  }
  torch::Tensor market_f = market_proj->forward(torch::cat(
      {market_card, ToIfNeeded(batch.market_scalars, dev, dtype)}, /*dim=*/-1));

  // 4. Reserve (31..32)
  torch::Tensor reserve_f =
      reserve_proj->forward(ToIfNeeded(batch.reserve_scalars, dev, dtype));

  // 5. Tleilaxu (33..35)
  if (!tlx_card.defined()) {
    tlx_card = torch::embedding(
        card_repr, ToIfNeeded(batch.tleilaxu_imp_card_ids, dev, torch::kInt64)
                       .clamp(0, kFttNumCardIds));
  }
  torch::Tensor tleilaxu_f = tleilaxu_proj->forward(torch::cat(
      {tlx_card, ToIfNeeded(batch.tleilaxu_scalars, dev, dtype)}, /*dim=*/-1));

  // 6. Tech market (36..38)
  torch::Tensor tech_card = torch::embedding(
      tech_repr,
      ToIfNeeded(batch.tech_ids, dev, torch::kInt64).clamp(0, kFttNumTechIds));
  torch::Tensor tech_f = tech_proj->forward(torch::cat(
      {tech_card, ToIfNeeded(batch.tech_scalars, dev, dtype)}, /*dim=*/-1));

  // 7. Factions (39..42)
  torch::Tensor faction_f =
      faction_proj->forward(ToIfNeeded(batch.faction_scalars, dev, dtype));
  if (is_critic_ && priv_opt != nullptr) {
    faction_f =
        faction_f +
        priv_faction_proj->forward(
            ToIfNeeded(priv_opt->opp_vladimir_secrets, dev, dtype)
                .transpose(1, 2));
  }

  // 8. Conflict (43)
  torch::Tensor conf_emb = torch::embedding(
      conflict_repr, ToIfNeeded(batch.active_conflict_id, dev, torch::kInt64)
                         .clamp(0, kFttNumConflictIds));
  torch::Tensor conflict_f =
      conflict_proj
          ->forward(torch::cat(
              {conf_emb, ToIfNeeded(batch.conflict_scalars, dev, dtype)},
              /*dim=*/-1))
          .unsqueeze(1);

  // 9. Hand slots (44..51)
  torch::Tensor hand_card = torch::embedding(
      card_repr, ToIfNeeded(batch.hand_slot_card_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor hand_f = hand_proj->forward(torch::cat(
      {hand_card, ToIfNeeded(batch.hand_slot_scalars, dev, dtype)},
      /*dim=*/-1));

  // 10. Intrigue slots (52..55)
  torch::Tensor intr_slot = torch::embedding(
      intr_repr, ToIfNeeded(batch.intrigue_slot_ids, dev, torch::kInt64)
                     .clamp(0, kFttNumIntrigueIds));
  torch::Tensor intrigue_f = intrigue_proj->forward(torch::cat(
      {intr_slot, ToIfNeeded(batch.intrigue_slot_scalars, dev, dtype)},
      /*dim=*/-1));

  // 11. Global (56)
  torch::Tensor pend_card = torch::embedding(
      card_repr, ToIfNeeded(batch.global_pending_card_id, dev, torch::kInt64)
                     .clamp(0, kFttNumCardIds));
  torch::Tensor pend_intr =
      torch::embedding(
          intr_repr,
          ToIfNeeded(batch.global_pending_intrigue_ids, dev, torch::kInt64)
              .clamp(0, kFttNumIntrigueIds))
          .reshape({N, 4 * d_e});
  torch::Tensor global_f =
      global_proj
          ->forward(torch::cat(
              {pend_card, pend_intr,
               ToIfNeeded(batch.global_scalars, dev, dtype)},
              /*dim=*/-1))
          .unsqueeze(1);

  torch::Tensor fields = torch::cat(
      {player_f, space_f, market_f, reserve_f, tleilaxu_f, tech_f, faction_f,
       conflict_f, hand_f, intrigue_f, global_f},
      /*dim=*/1);
  TORCH_CHECK(fields.size(1) == cfg_.num_fields,
              "DuneFttFieldEncoder produced ", fields.size(1),
              " fields, expected ", cfg_.num_fields);
  return fields + (use_infer_cache
                       ? cached_field_pos_emb_
                       : ToDtypeIfNeeded(field_pos_emb, dtype).unsqueeze(0));
}

// ---------------------------------------------------------------------------
// DuneFttActionHeadImpl
// ---------------------------------------------------------------------------
DuneFttActionHeadImpl::DuneFttActionHeadImpl(const FttConfig& cfg)
    : d_model_(cfg.d_model),
      num_fields_(cfg.num_fields),
      action_space_(cfg.action_space) {
  action_emb = register_module(
      "action_emb", torch::nn::Embedding(action_space_, d_model_));
  card_emb_cand = register_module(
      "card_emb_cand",
      torch::nn::Embedding(dune_semantic::kCardVocabSize, d_model_));
  space_emb_cand = register_module(
      "space_emb_cand",
      torch::nn::Embedding(dune_semantic::kSpaceVocabSize, d_model_));
  sem_proj = register_module(
      "sem_proj",
      torch::nn::Linear(
          dune_semantic::kSemanticFeatDim + dune_semantic::kV5CtxDim,
          d_model_));

  norm = register_module("norm", RmsNorm(3 * d_model_));
  fc1 = register_module("fc1", torch::nn::Linear(3 * d_model_, d_model_));
  out_proj = register_module("out_proj", torch::nn::Linear(d_model_, 1));
  InitHeadOutLinear(out_proj);
}

torch::Tensor DuneFttActionHeadImpl::forward(const torch::Tensor& h,
                                             const FttPackedCandidates& cands) {
  TORCH_CHECK(h.dim() == 3 && h.size(1) == num_fields_ && h.size(2) == d_model_,
              "DuneFttActionHead expects h [N, F, D]");
  const int64_t N = h.size(0);
  const int64_t M =
      cands.action_id.defined() ? cands.action_id.size(0) : int64_t{0};
  if (M == 0) {
    return torch::empty({0}, h.options());
  }

  const auto dev = h.device();
  const auto dtype = h.scalar_type();
  auto is_dev_bf16_contig = [&](const torch::Tensor& t) {
    return t.defined() && t.device() == dev &&
           t.scalar_type() == torch::kBFloat16 && t.is_contiguous();
  };
  if (M > 0 && !is_training() && !torch::GradMode::is_enabled() &&
      h.is_cuda() && dtype == torch::kBFloat16 && FttCudaKernelsAvailable() &&
      is_dev_bf16_contig(action_emb->weight) &&
      is_dev_bf16_contig(card_emb_cand->weight) &&
      is_dev_bf16_contig(space_emb_cand->weight) &&
      is_dev_bf16_contig(sem_proj->weight) &&
      is_dev_bf16_contig(norm->weight) &&
      (!sem_proj->bias.defined() ||
       (sem_proj->bias.device() == dev &&
        sem_proj->bias.scalar_type() == torch::kBFloat16))) {
    torch::Tensor h_c = h.is_contiguous() ? h : h.contiguous();
    torch::Tensor sem_in = torch::cat(
        {ToIfNeeded(cands.sem_feats, dev, dtype),
         ToIfNeeded(cands.v5_ctx, dev, dtype)},
        /*dim=*/-1);
    torch::Tensor sem_out = sem_proj->forward(sem_in).contiguous();
    torch::Tensor normed = torch::empty({M, 3 * d_model_}, h_c.options());
    LaunchFttActionHeadGatherRmsNormKernel(
        h_c,
        ToIfNeeded(cands.row_idx, dev, torch::kInt64).contiguous(),
        ToIfNeeded(cands.field_idx, dev, torch::kInt64).contiguous(),
        ToIfNeeded(cands.action_id, dev, torch::kInt64).contiguous(),
        ToIfNeeded(cands.card_id, dev, torch::kInt64).contiguous(),
        ToIfNeeded(cands.space_id, dev, torch::kInt64).contiguous(),
        sem_out, action_emb->weight, card_emb_cand->weight,
        space_emb_cand->weight, norm->weight, norm->eps_, normed);
    torch::Tensor x = torch::silu(fc1->forward(normed));
    return out_proj->forward(x).squeeze(-1);
  }
  torch::Tensor row_idx =
      ToIfNeeded(cands.row_idx, dev, torch::kInt64)
          .clamp(0, std::max<int64_t>(0, N - 1));
  torch::Tensor field_idx =
      ToIfNeeded(cands.field_idx, dev, torch::kInt64)
          .clamp(0, num_fields_ - 1);

  torch::Tensor h_field =
      h.reshape({N * num_fields_, d_model_})
          .index_select(0, row_idx * num_fields_ + field_idx);
  torch::Tensor h_global =
      h.select(1, num_fields_ - 1).index_select(0, row_idx);

  torch::Tensor act_ids =
      ToIfNeeded(cands.action_id, dev, torch::kInt64)
          .clamp(0, action_space_ - 1);
  torch::Tensor crd_ids =
      ToIfNeeded(cands.card_id, dev, torch::kInt64)
          .clamp(0, dune_semantic::kCardVocabSize - 1);
  torch::Tensor spc_ids =
      ToIfNeeded(cands.space_id, dev, torch::kInt64)
          .clamp(0, dune_semantic::kSpaceVocabSize - 1);
  torch::Tensor sem_in = torch::cat(
      {ToIfNeeded(cands.sem_feats, dev, dtype),
       ToIfNeeded(cands.v5_ctx, dev, dtype)},
      /*dim=*/-1);

  torch::Tensor cand_repr = ToDtypeIfNeeded(action_emb->forward(act_ids), dtype) +
                            ToDtypeIfNeeded(card_emb_cand->forward(crd_ids), dtype) +
                            ToDtypeIfNeeded(space_emb_cand->forward(spc_ids), dtype) +
                            sem_proj->forward(sem_in);

  torch::Tensor combined =
      torch::cat({h_field, h_global, cand_repr}, /*dim=*/-1);
  torch::Tensor x = norm->forward(combined);
  x = torch::silu(fc1->forward(x));
  return out_proj->forward(x).squeeze(-1);
}

// ---------------------------------------------------------------------------
// CenterAndCapPackedLogits
// ---------------------------------------------------------------------------
torch::Tensor CenterAndCapPackedLogits(const torch::Tensor& raw_logits,
                                       const torch::Tensor& row_idx,
                                       int64_t num_rows,
                                       float logit_cap) {
  if (raw_logits.numel() == 0 || num_rows <= 0) {
    return ToDtypeIfNeeded(raw_logits, torch::kFloat32);
  }
  torch::Tensor row_idx_i64 =
      ToIfNeeded(row_idx, raw_logits.device(), torch::kInt64);
  torch::Tensor logits_f32 = ToDtypeIfNeeded(raw_logits, torch::kFloat32);
  torch::Tensor sums =
      torch::zeros({num_rows}, logits_f32.options())
          .index_add_(0, row_idx_i64, logits_f32);
  torch::Tensor counts =
      torch::zeros({num_rows}, logits_f32.options())
          .index_add_(0, row_idx_i64, torch::ones_like(logits_f32))
          .clamp_min(1.0f);
  torch::Tensor row_means = sums / counts;
  torch::Tensor centered =
      logits_f32 - row_means.index_select(0, row_idx_i64);
  if (logit_cap > 0.0f) {
    centered = logit_cap * torch::tanh(centered / logit_cap);
  }
  return centered;
}

}  // namespace dune_ftt
}  // namespace open_spiel
