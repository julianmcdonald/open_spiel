#ifndef OPEN_SPIEL_EXAMPLES_DUNE_PPO_TRAINING_FLAGS_H_
#define OPEN_SPIEL_EXAMPLES_DUNE_PPO_TRAINING_FLAGS_H_

// Trainer flags read by dune_ppo_training_utils.cc. Defined in
// dune_ppo_training_flags.cc.

#include <cstdint>
#include <string>

#include "open_spiel/abseil-cpp/absl/flags/declare.h"

ABSL_DECLARE_FLAG(int, rollout_games);
ABSL_DECLARE_FLAG(int, hidden_dim);
ABSL_DECLARE_FLAG(int, num_blocks);
ABSL_DECLARE_FLAG(bool, nonlinear_value_head);
ABSL_DECLARE_FLAG(std::string, market_appendix_mode);
ABSL_DECLARE_FLAG(std::string, deck_pool_semantics);
ABSL_DECLARE_FLAG(bool, allow_deck_pool_semantics_transition);
ABSL_DECLARE_FLAG(std::string, deck_pool_semantics_transition_source_fingerprint);
ABSL_DECLARE_FLAG(int64_t, deck_pool_semantics_transition_source_update);
ABSL_DECLARE_FLAG(int, start_update);
ABSL_DECLARE_FLAG(bool, allow_market_appendix_transition);
ABSL_DECLARE_FLAG(std::string, market_appendix_transition_source_mode);
ABSL_DECLARE_FLAG(std::string, market_appendix_transition_source_fingerprint);
ABSL_DECLARE_FLAG(bool, allow_tf32);
ABSL_DECLARE_FLAG(bool, allow_tf32_transition);
ABSL_DECLARE_FLAG(std::string, tf32_transition_source_fingerprint);
ABSL_DECLARE_FLAG(bool, enable_semantic_scorer);
ABSL_DECLARE_FLAG(bool, enable_zone_encoder);
ABSL_DECLARE_FLAG(std::string, semantic_descriptor_schema);
ABSL_DECLARE_FLAG(bool, allow_semantic_schema_transition);
ABSL_DECLARE_FLAG(std::string, semantic_schema_transition_source_fingerprint);
ABSL_DECLARE_FLAG(bool, allow_legacy_v3_on_v4_obs);
ABSL_DECLARE_FLAG(bool, slot_indexed_out_layer_f);
ABSL_DECLARE_FLAG(double, specimen_exchange_penalty);
ABSL_DECLARE_FLAG(double, family_atomics_penalty);
ABSL_DECLARE_FLAG(double, plot_intrigue_penalty);
ABSL_DECLARE_FLAG(int, plot_intrigue_exemption_threshold);
ABSL_DECLARE_FLAG(uint64_t, head_init_constant);

// PPO optimization and loss hyperparameters.
ABSL_DECLARE_FLAG(int, ppo_minibatch_size);
ABSL_DECLARE_FLAG(int, ppo_update_epochs);
ABSL_DECLARE_FLAG(bool, normalize_advantages);
ABSL_DECLARE_FLAG(double, ppo_clip_epsilon);
ABSL_DECLARE_FLAG(bool, ppo_clip_value_loss);
ABSL_DECLARE_FLAG(double, entropy_coef);
ABSL_DECLARE_FLAG(double, value_coef);
ABSL_DECLARE_FLAG(double, grad_clip_norm);
ABSL_DECLARE_FLAG(double, target_kl);
ABSL_DECLARE_FLAG(double, logit_cap);
ABSL_DECLARE_FLAG(bool, train_amp);
ABSL_DECLARE_FLAG(bool, diagnostics_only);
ABSL_DECLARE_FLAG(uint64_t, shaping_start_env_steps);
ABSL_DECLARE_FLAG(uint64_t, shaping_decay_env_steps);

// 12-block H/J study flags.
ABSL_DECLARE_FLAG(bool, enable_ema_tracking);
ABSL_DECLARE_FLAG(double, ema_half_life);
ABSL_DECLARE_FLAG(double, ema_decay);
ABSL_DECLARE_FLAG(std::string, ema_model_checkpoint);
ABSL_DECLARE_FLAG(bool, advantage_filtering);
ABSL_DECLARE_FLAG(double, advantage_filtering_quantile);
ABSL_DECLARE_FLAG(bool, enable_study_readouts);
ABSL_DECLARE_FLAG(double, v4_appendix_lr_mult);
ABSL_DECLARE_FLAG(int, v5_anneal_legacy_slot_residual_updates);
ABSL_DECLARE_FLAG(bool, actor_only_advantage_filtering);
ABSL_DECLARE_FLAG(double, acpo_surrogate_clip);
ABSL_DECLARE_FLAG(double, acpo_surrogate_clip_neg);
ABSL_DECLARE_FLAG(double, acpo_surrogate_clip_pos);
ABSL_DECLARE_FLAG(bool, phase_stratified_advantage_norm);

// EMAgnet forward KL regularization flags.
ABSL_DECLARE_FLAG(double, ema_magnet_kl_coef);
ABSL_DECLARE_FLAG(bool, allow_ema_magnet_transition);
ABSL_DECLARE_FLAG(double, ema_magnet_transition_source_coef);
ABSL_DECLARE_FLAG(std::string, ema_magnet_transition_source_fingerprint);

// Mixed-episode multi-learner opponent pool flags.
ABSL_DECLARE_FLAG(double, pool_game_fraction);
ABSL_DECLARE_FLAG(int, pool_opponents_per_game);
ABSL_DECLARE_FLAG(bool, allow_pool_transition);
ABSL_DECLARE_FLAG(std::string, pool_transition_source_fingerprint);

// R7-55 / R7-57 hybrid search-in-training flags.
ABSL_DECLARE_FLAG(bool, r755_hybrid_mode);
ABSL_DECLARE_FLAG(double, r755_search_prob);
ABSL_DECLARE_FLAG(int, r755_category_mask);
ABSL_DECLARE_FLAG(double, r755_min_t_stat);
ABSL_DECLARE_FLAG(bool, r755_execute_overrides);
ABSL_DECLARE_FLAG(std::string, r755_gate1_output);
ABSL_DECLARE_FLAG(std::string, r755_gate2_output);
ABSL_DECLARE_FLAG(double, r755_search_loss_coef);
ABSL_DECLARE_FLAG(std::string, r755_crn_mode);
ABSL_DECLARE_FLAG(bool, r755_reuse_root_prior);
ABSL_DECLARE_FLAG(bool, r755_dedup_paired_worlds);
ABSL_DECLARE_FLAG(double, r755_max_raw_prior);
ABSL_DECLARE_FLAG(int, r755_stage1_rollouts);
ABSL_DECLARE_FLAG(double, r755_stage1_min_mean_diff);
ABSL_DECLARE_FLAG(std::string, r755_root_dump_jsonl);

// R7-55 Phase 3 / Cat 3 & Stage 1 rollout flags.
ABSL_DECLARE_FLAG(bool, r755_cat3_strict_card_tech_only);
ABSL_DECLARE_FLAG(double, r755_cat3_search_prob);
ABSL_DECLARE_FLAG(double, r755_cat3_low_prior_boost_prob);
ABSL_DECLARE_FLAG(double, r755_cat3_low_prior_threshold);
ABSL_DECLARE_FLAG(std::string, r755_cat3_truncation_mode);
ABSL_DECLARE_FLAG(int, r755_cat3_stage1_rollouts);
ABSL_DECLARE_FLAG(int, r755_cat3_stage2_indep_rollouts);
ABSL_DECLARE_FLAG(double, r755_cat3_mpo_temperature);
ABSL_DECLARE_FLAG(double, r755_cat3_mpo_max_kl);
ABSL_DECLARE_FLAG(std::string, r755_cat3_crn_mode);
ABSL_DECLARE_FLAG(bool, r755_cat3_symmetric_confirmation);
ABSL_DECLARE_FLAG(int, r755_stage1_subwave_rollouts);
ABSL_DECLARE_FLAG(double, r755_stage1_subwave_min_diff);
ABSL_DECLARE_FLAG(bool, r755_leaf_value_centering);
ABSL_DECLARE_FLAG(bool, r755_finish_unvisited_aux_on_kl_stop);

// R7-65 joint agent search & absorption flags.
ABSL_DECLARE_FLAG(std::string, r765_aux_norm_mode);
ABSL_DECLARE_FLAG(double, r765_aux_max_slice_coef);
ABSL_DECLARE_FLAG(bool, r765_joint_agent_search);
ABSL_DECLARE_FLAG(double, r765_agent_search_prob);
ABSL_DECLARE_FLAG(double, r765_agent_max_raw_prior);
ABSL_DECLARE_FLAG(bool, r765_seq_v1_agent_search);
ABSL_DECLARE_FLAG(int, r765_agent_ref_rollouts);
ABSL_DECLARE_FLAG(double, r765_mpo_temperature);
ABSL_DECLARE_FLAG(double, r765_mpo_max_kl);
ABSL_DECLARE_FLAG(std::string, r765_absorption_diag_jsonl);
ABSL_DECLARE_FLAG(int, r765_replay_window_updates);
ABSL_DECLARE_FLAG(double, r765_replay_row_coef);
ABSL_DECLARE_FLAG(double, r765_preserve_5u_min_rate);
ABSL_DECLARE_FLAG(std::string, r765_collateral_panel_json);
ABSL_DECLARE_FLAG(int, r765_collateral_check_interval);
ABSL_DECLARE_FLAG(double, r765_collateral_min_all_agree);
ABSL_DECLARE_FLAG(double, r765_collateral_min_hp65_agree);

// V5 appendix LR scaling & terminal win-speed flags.
ABSL_DECLARE_FLAG(double, v5_appendix_lr_mult);
ABSL_DECLARE_FLAG(double, win_speed_bonus_per_round);
ABSL_DECLARE_FLAG(double, r765_teacher_win_speed_tiebreak_eps);
ABSL_DECLARE_FLAG(bool, r765_teacher_unbiased_stage2_gate);
ABSL_DECLARE_FLAG(bool, r765_teacher_ceiling_aware_margin);

// HL-Gauss distributional categorical value head flags.
ABSL_DECLARE_FLAG(int, categorical_value_bins);
ABSL_DECLARE_FLAG(double, categorical_value_min);
ABSL_DECLARE_FLAG(double, categorical_value_max);
ABSL_DECLARE_FLAG(double, categorical_value_sigma_ratio);
ABSL_DECLARE_FLAG(double, categorical_value_init_sigma);
ABSL_DECLARE_FLAG(bool, allow_categorical_value_transition);

// Entropy coefficient transition flags.
ABSL_DECLARE_FLAG(bool, allow_entropy_transition);
ABSL_DECLARE_FLAG(double, entropy_transition_source_coef);
ABSL_DECLARE_FLAG(std::string, entropy_transition_source_fingerprint);

// Two-timescale GAE and decoupled critic MC target flags.
ABSL_DECLARE_FLAG(bool, two_timescale_gae);
ABSL_DECLARE_FLAG(bool, decoupled_critic_mc_target);

#endif  // OPEN_SPIEL_EXAMPLES_DUNE_PPO_TRAINING_FLAGS_H_

