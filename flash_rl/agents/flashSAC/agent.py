import math
import os
import time
from dataclasses import dataclass, replace
from typing import Any, MutableMapping, Optional, cast

import gymnasium as gym
import torch
import torch.optim as optim
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.base_agent import BaseAgent
from flash_rl.agents.flashSAC.ag_ldc import (
    AGLDCModules,
    QuantileEMA,
    ag_ldc_enabled,
    build_ag_ldc_modules,
    calibrate_support_threshold,
    compute_actor_aux_loss,
    dynamics_consistency_weights,
    encode_pair,
    frozen_predict,
    residual_energy,
    update_predictor_with_calib,
)
from flash_rl.agents.flashSAC.ag_ldc_v2 import (
    AGLDCv2Modules,
    AGLDCv2State,
    MedianEMA,
    RobustScaleEMA,
    ag_ldc_v2_enabled,
    ag_ldc_v2_needs_predictor,
    build_ag_ldc_v2_modules,
    calibrate_support_threshold_v2,
    compute_actor_aux_loss_v2,
    update_predictor_v2,
)
from flash_rl.agents.flashSAC.actor_opt import build_actor_opt_controller
from flash_rl.agents.flashSAC.critic_budget import build_critic_budget_controller
from flash_rl.agents.flashSAC.rollout_eval import build_rollout_eval_controller
from flash_rl.agents.flashSAC.rollout_explore import build_rollout_explore_controller
from flash_rl.agents.flashSAC.latent_constraint import (
    FlashSACActorTrunk,
    LatentDynamicsPredictor,
    _param_delta,
    _set_params_from_old_plus_scaled_delta,
    backtrack_actor_params,
    copy_actor_trunk_to_target,
    ema_update_actor_trunk,
    isolated_torch_rng,
    prediction_error,
    representation_variance,
    snapshot_actor_params,
    update_latent_predictor,
)
from flash_rl.agents.flashSAC.network import (
    FlashSACActor,
    FlashSACDoubleCritic,
    FlashSACTemperature,
)
from flash_rl.agents.flashSAC.update import (
    update_actor,
    update_critic,
    update_target_network,
    update_temperature,
)
from flash_rl.agents.utils.network import Network
from flash_rl.agents.utils.reward_normalization import RewardNormalizer
from . import early
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler
from flash_rl.buffers.sample_schedule import ScheduleConfig, ScheduledSampler
from flash_rl.buffers.torch_buffer import TorchUniformBuffer
from flash_rl.types import NDArray, Tensor


@dataclass
class FlashSACConfig:
    seed: int
    normalize_reward: bool
    normalized_G_max: float

    asymmetric_observation: bool
    device_type: str

    buffer_max_length: int
    buffer_min_length: int
    buffer_device_type: str
    sample_batch_size: int

    learning_rate_init: float
    learning_rate_peak: float
    learning_rate_end: float
    learning_rate_warmup_rate: float
    learning_rate_warmup_step: int
    learning_rate_decay_rate: float
    learning_rate_decay_step: int

    actor_num_blocks: int
    actor_hidden_dim: int
    actor_bc_alpha: float
    actor_noise_zeta_mu: float
    actor_noise_zeta_max: int
    actor_update_period: int

    critic_num_blocks: int
    critic_hidden_dim: int
    critic_num_bins: int
    critic_min_v: float
    critic_max_v: float
    critic_target_update_tau: float

    temp_initial_value: float
    temp_target_sigma: float
    temp_target_entropy: float

    gamma: float
    n_step: int

    use_compile: bool
    compile_mode: str
    use_amp: bool

    load_optimizer: bool
    load_reward_normalizer: bool

    # ----- Fresh–Stale Mixing + optional Age-Weighted Sampling -----
    # HalfCheetah seed0: fresh-stale + age_decay_beta=0.2 (~15258); fresh-stale only ~15111.
    enable_fresh_stale_mixing: bool = True
    fresh_data_ratio: Optional[float] = 0.3
    stale_data_ratio: Optional[float] = None
    fresh_data_window: int = 10_000
    stale_data_max_age: Optional[int] = None
    partition_fallback: str = "fill_from_other"

    enable_age_weighted_sampling: bool = True
    age_decay_mode: str = "exponential"
    age_scale: float = 100_000.0
    age_decay_beta: float = 0.2
    age_decay_alpha: float = 1.0
    age_linear_q_min: float = 0.05
    uniform_mix: float = 0.1
    min_sampling_weight: Optional[float] = None
    max_sampling_weight: Optional[float] = None
    # Delayed C (A+C-v2). Defaults 0/0 ⇒ immediate target β (legacy). warmup>0 rejected.
    age_decay_enable_after_env_steps: int = 0
    age_decay_warmup_env_steps: int = 0

    # ----- JEPA-inspired latent dynamics / constraint (off by default) -----
    # enable_latent_predictor: train g_φ + EMA trunk, log e/Δe (no Actor backtrack).
    # enable_latent_constraint: also apply Δe≤ρ_out backtrack (implies predictor).
    # enable_latent_param_constraint: also α·||Δψ||/(||ψ||+ε)≤ρ_param (Combined).
    # ρ_out scale: 100k HalfCheetah window-avg Δe_full ≈ 1e-5 (max≈7e-5); old 0.01–0.2 never fired.
    # ρ_param scale: relative; calibrated ~1e-3 (~1.5× p90 of ||Δψ||/||ψ|| under formal A+C).
    enable_latent_predictor: bool = False
    enable_latent_constraint: bool = False
    enable_latent_param_constraint: bool = False
    latent_rho_out: float = 2.0e-5
    latent_rho_param: float = 1.0e-3
    latent_param_eps: float = 1.0e-12
    latent_ema_tau: float = 0.01
    latent_pred_lr: float = 3e-4
    latent_pred_hidden_dim: Optional[int] = None  # default: actor_hidden_dim
    latent_monitor_size: int = 256
    # Descending backtrack schedule; 0.0 = skip update if none satisfy Δe ≤ ρ_out.
    latent_backtrack_alphas: tuple[float, ...] = (0.5, 0.25, 0.125, 0.0)

    # ----- AG-LDC v1.2 (defaults off; independent of old LC backtrack) -----
    enable_ag_ldc_predictor: bool = False
    enable_ag_ldc_large: bool = False  # Dynamics-Consistency Reweighting
    enable_ag_ldc_small: bool = False  # Local Advantage Guidance
    enable_ag_ldc_support: bool = False  # Empirical Support Constraint on z_hat_pi
    ag_ldc_warmup_env_steps: int = 20_000
    ag_ldc_lambda_a: float = 0.1
    ag_ldc_lambda_s: float = 0.1
    ag_ldc_beta: float = 0.5
    ag_ldc_knn_k: int = 32
    ag_ldc_v_samples: int = 4
    ag_ldc_adv_tau: float = 1.0
    ag_ldc_action_kernel_sigma: float = 1.0
    ag_ldc_reweight_gamma: float = 0.5
    ag_ldc_reweight_kappa: float = 10.0
    ag_ldc_w_min: float = 0.2
    ag_ldc_w_max: float = 1.5
    ag_ldc_quantile_q: float = 0.9
    ag_ldc_r_ema: float = 0.01
    ag_ldc_ema_tau: float = 0.01
    ag_ldc_pred_lr: float = 3.0e-4
    ag_ldc_pred_hidden_dim: Optional[int] = None
    ag_ldc_monitor_size: int = 256
    ag_ldc_r_supp_floor: float = 1.0e-6

    # ----- AG-LDC v2 (defaults off; independent of v1 and old LC) -----
    # Small: confidence-gated AWR (log-π). Large L1: empirical support. Combined: gated both.
    enable_ag_ldc_v2_small: bool = False
    enable_ag_ldc_v2_large_l1: bool = False
    enable_ag_ldc_v2_combined: bool = False
    enable_ag_ldc_v2_latent_ablation: bool = False
    # If True with Combined, Large may fire even when Small gate fails (default False).
    ag_ldc_v2_large_independent_of_gate: bool = False
    ag_ldc_v2_warmup_env_steps: int = 20_000
    ag_ldc_v2_lambda_a: float = 0.1
    ag_ldc_v2_lambda_s: float = 0.1
    ag_ldc_v2_lambda_lat: float = 0.1
    ag_ldc_v2_beta_max: float = 0.5
    ag_ldc_v2_knn_k: int = 32
    ag_ldc_v2_v_samples: int = 4
    # Confidence gate
    ag_ldc_v2_confidence_gate_enabled: bool = True
    ag_ldc_v2_adv_confidence_threshold: float = 1.0
    ag_ldc_v2_q_disagreement_threshold: float = 2.0
    ag_ldc_v2_min_valid_fraction: float = 0.05
    ag_ldc_v2_adv_scale_ema_decay: float = 0.01
    # AWR weights (conservative: clip 3 → max exp≈20 before optional hard max)
    ag_ldc_v2_awr_temperature: float = 1.0
    ag_ldc_v2_awr_weight_clip: float = 3.0
    ag_ldc_v2_awr_min_weight: float = 0.0
    ag_ldc_v2_awr_max_weight: float = 20.0
    ag_ldc_v2_awr_normalize_weights: bool = True
    # Large L1 support radius
    ag_ldc_v2_support_quantile: float = 0.6
    ag_ldc_v2_support_radius_ema_decay: float = 0.01
    ag_ldc_v2_support_radius_min: float = 1.0e-6
    ag_ldc_v2_support_radius_max: float = 10.0
    ag_ldc_v2_support_distance_mode: str = "mean"  # mean | min
    ag_ldc_v2_r_supp_floor: float = 1.0e-6
    # Shared predictor / logging
    ag_ldc_v2_ema_tau: float = 0.01
    ag_ldc_v2_pred_lr: float = 3.0e-4
    ag_ldc_v2_pred_hidden_dim: Optional[int] = None
    ag_ldc_v2_monitor_size: int = 256
    ag_ldc_v2_grad_diag_period: int = 50  # actor updates; 0 = disable

    # ----- AIOGD Scheme A (global return-priority projection; default off) -----
    # Requires: actor_opt_method=kl, use_amp=false, actor_bc_alpha=0, use_compile=false,
    # and aux_loss_fn is None at runtime. No silent fallback.
    aiogd_enabled: bool = False
    # full | fixed | adaptive | severe. Ignored when aiogd_enabled is false.
    aiogd_mode: str = "full"
    # DGAS-SchemeB-Reconstruction. off = original min-Q actor.
    # rel | abs | ema | calibrated select only the disagreement signal.
    dgas_signal: str = "off"
    dgas_lambda_max: float = 0.5
    dgas_ema_rho: float = 0.99
    dgas_eps: float = 1.0e-6

    # ----- Actor optimization controllers (default off; does not change SAC loss) -----
    # method: none | agc | ass | kl | natr  (exactly one; no fusion by default)
    actor_opt_method: str = "none"
    ordered_budget: float = 0.0
    pool_parity: bool = False
    dual_mode: bool = False
    precision_control: bool = False
    early_start: int = 30000
    early_lr_end: int = 0
    early_kl_end: int = 0
    early_kl_floor: float = 0.05
    early_entropy_end: int = 0
    early_fixed: bool = False
    study_warmup: int = 10000
    actor_opt_agc_ema_decay: float = 0.05
    actor_opt_agc_kappa: float = 1.5
    actor_opt_agc_tau_min: float = 1.0e-3
    actor_opt_agc_tau_max: float = 50.0
    actor_opt_agc_warmup_updates: int = 100
    actor_opt_agc_norm_floor: float = 1.0e-8
    # ASS
    actor_opt_ass_ema_decay: float = 0.05
    actor_opt_ass_kappa: float = 2.0
    actor_opt_ass_cos_min: float = 0.0
    actor_opt_ass_alpha_min: float = 0.1
    actor_opt_ass_shrink: float = 0.5
    actor_opt_ass_recover: float = 1.05
    actor_opt_ass_warmup_updates: int = 100
    actor_opt_ass_norm_floor: float = 1.0e-8
    # KL trust region (original)
    actor_opt_kl_threshold: float = 0.05
    actor_opt_kl_max_tries: int = 4
    actor_opt_kl_shrink: float = 0.5
    actor_opt_kl_alpha_min: float = 0.125
    # Direction gate after the original KL step. Off leaves A+C+KL unchanged.
    enable_direction_alignment: bool = False
    dir_beta: float = 0.7
    dir_min_scale: float = 0.5
    dir_sharpness: float = 3.0
    # Lower-tail CVaR mix used only as the actor's scalar Q. Off keeps Q_min.
    enable_cvar_actor_q: bool = False
    cvar_beta: float = 0.7
    cvar_lambda: float = 0.4
    # KL-Adapt
    actor_opt_kl_adapt_delta_init: float = 0.05
    actor_opt_kl_adapt_delta_min: float = 0.005
    actor_opt_kl_adapt_delta_max: float = 0.2
    actor_opt_kl_adapt_ema_decay: float = 0.05
    actor_opt_kl_adapt_low_ratio: float = 0.3
    actor_opt_kl_adapt_high_ratio: float = 0.9
    actor_opt_kl_adapt_expand: float = 1.05
    actor_opt_kl_adapt_contract: float = 0.95
    actor_opt_kl_adapt_max_rel_change: float = 0.1
    actor_opt_kl_adapt_hysteresis: int = 3
    actor_opt_kl_adapt_max_tries: int = 4
    actor_opt_kl_adapt_shrink: float = 0.5
    actor_opt_kl_adapt_alpha_min: float = 0.125
    # KL-Backtrack
    actor_opt_kl_backtrack_threshold: float = 0.05
    actor_opt_kl_backtrack_max_tries: int = 4
    actor_opt_kl_backtrack_shrink: float = 0.5
    actor_opt_kl_backtrack_alpha_min: float = 0.125
    # KL-Robust
    actor_opt_kl_robust_threshold: float = 0.05
    actor_opt_kl_robust_c: float = 1.0
    actor_opt_kl_robust_p95_gate: bool = True
    actor_opt_kl_robust_p95_mult: float = 3.0
    actor_opt_kl_robust_max_tries: int = 4
    actor_opt_kl_robust_shrink: float = 0.5
    actor_opt_kl_robust_alpha_min: float = 0.125
    actor_opt_kl_robust_on_fail: str = "keep_min_alpha"
    # KL-Hybrid (Adapt + Backtrack skip)
    actor_opt_kl_hybrid_delta_init: float = 0.05
    actor_opt_kl_hybrid_delta_min: float = 0.005
    actor_opt_kl_hybrid_delta_max: float = 0.2
    actor_opt_kl_hybrid_ema_decay: float = 0.05
    actor_opt_kl_hybrid_low_ratio: float = 0.3
    actor_opt_kl_hybrid_high_ratio: float = 0.9
    actor_opt_kl_hybrid_expand: float = 1.05
    actor_opt_kl_hybrid_contract: float = 0.95
    actor_opt_kl_hybrid_max_rel_change: float = 0.1
    actor_opt_kl_hybrid_hysteresis: int = 3
    actor_opt_kl_hybrid_max_tries: int = 4
    actor_opt_kl_hybrid_shrink: float = 0.5
    actor_opt_kl_hybrid_alpha_min: float = 0.125
    # KL-Calibrated (scale-free quadratic projection; original kl unchanged)
    actor_opt_kl_calib_lam: float = 5.0
    actor_opt_kl_calib_delta_min: float = 0.025
    actor_opt_kl_calib_delta_max: float = 0.08
    actor_opt_kl_calib_ema_decay: float = 0.02
    actor_opt_kl_calib_ema_init: float = 0.01
    actor_opt_kl_calib_local_kl_max: float = 1.0
    actor_opt_kl_calib_alpha_min: float = 1.0 / 256.0
    actor_opt_kl_calib_violate_skip: float = 4.0
    # KL-Optimal and schemes A/B/C. Present so the YAML keys load.
    actor_opt_kl_opt_threshold: float = 0.05
    actor_opt_kl_opt_alpha_floor: float = 1.0e-6
    actor_opt_kl_opt_max_evals: int = 8
    actor_opt_kl_a_delta: float = 0.05
    actor_opt_kl_a_alpha_min: float = 0.05
    actor_opt_kl_a_alpha_min_early: float = 0.1
    actor_opt_kl_a_early_fraction: float = 0.05
    actor_opt_kl_a_keep_fraction: float = 0.90
    actor_opt_kl_a_over_ratio: float = 1.5
    actor_opt_kl_a_max_halves: int = 2
    actor_opt_kl_a_eps: float = 1.0e-8
    actor_opt_kl_a_horizon: int = 1_000_000
    actor_opt_kl_b_delta_start: float = 0.12
    actor_opt_kl_b_delta_end: float = 0.02
    actor_opt_kl_b_ema_keep: float = 0.98
    actor_opt_kl_b_ema_scale: float = 2.5
    actor_opt_kl_b_corridor_low: float = 0.5
    actor_opt_kl_b_corridor_high: float = 2.0
    actor_opt_kl_b_horizon: int = 1_000_000
    actor_opt_kl_b_max_tries: int = 4
    actor_opt_kl_b_shrink: float = 0.5
    actor_opt_kl_b_alpha_min: float = 0.125
    actor_opt_kl_c_eta: float = 0.05
    actor_opt_kl_c_threshold: float = 0.05
    actor_opt_kl_c_max_tries: int = 4
    actor_opt_kl_c_shrink: float = 0.5
    actor_opt_kl_c_alpha_min: float = 0.125
    # NATR (light)
    actor_opt_natr_ema_decay: float = 0.05
    actor_opt_natr_cos_min: float = 0.1
    actor_opt_natr_z_max: float = 2.0
    actor_opt_natr_alpha_min: float = 0.1
    actor_opt_natr_shrink: float = 0.5
    actor_opt_natr_recover: float = 1.1
    actor_opt_natr_warmup_updates: int = 100
    actor_opt_natr_norm_floor: float = 1.0e-8

    # ----- Rollout / experience-quality evaluation (innovation 3; default off) -----
    # none | rollout_similarity | rollout_q_consistency | rollout_reducible_loss | rollout_compound_nstep
    rollout_eval_method: str = "none"
    rollout_eval_w_min: float = 0.2
    rollout_eval_w_max: float = 2.0
    rollout_sim_hidden: int = 256
    rollout_sim_emb: int = 64
    rollout_sim_lr: float = 3.0e-4
    rollout_sim_temperature: float = 0.1
    rollout_sim_temporal_window: int = 5
    rollout_qc_disagree_scale: float = 1.0
    rollout_qc_td_scale: float = 1.0
    rollout_qc_ema_decay: float = 0.05
    rollout_rl_ema_decay: float = 0.1
    rollout_nstep_max_n: int = 3
    rollout_nstep_mix_lambda: float = 0.5

    # ----- Rollout exploration (innovation 3 rewrite; default off) -----
    # none | rollout_tce | rollout_parameter_noise | rollout_q_uncertainty | rollout_return_feedback
    # Mutates executed actions only; never Actor/Critic losses or Bellman targets.
    rollout_explore_method: str = "none"
    rollout_tce_num_basis: int = 4
    rollout_tce_noise_scale: float = 0.15
    rollout_tce_max_pre_tanh: float = 0.5
    rollout_pn_initial_stddev: float = 0.05
    rollout_pn_desired_distance: float = 0.1
    rollout_pn_stddev_min: float = 1.0e-4
    rollout_pn_stddev_max: float = 0.5
    rollout_pn_adapt_factor: float = 1.05
    rollout_qu_base_scale: float = 0.1
    rollout_qu_scale_min: float = 0.02
    rollout_qu_scale_max: float = 0.4
    rollout_qu_max_pre_tanh: float = 0.5
    rollout_qu_ema_decay: float = 0.05
    rollout_rf_scale_init: float = 0.12
    rollout_rf_scale_min: float = 0.02
    rollout_rf_scale_max: float = 0.35
    rollout_rf_scale_conservative: float = 0.08
    rollout_rf_short_ema: float = 0.2
    rollout_rf_long_ema: float = 0.02
    rollout_rf_improve_eps: float = 50.0
    rollout_rf_stall_eps: float = 20.0
    rollout_rf_degrade_eps: float = 100.0
    rollout_rf_max_rel_change: float = 0.05
    rollout_rf_hysteresis: int = 3
    rollout_rf_max_pre_tanh: float = 0.5
    # SDER / LCER (ζ-replacement; v3)
    rollout_sder_refresh_period: int = 4
    rollout_sder_scale_min: float = 0.25
    rollout_sder_scale_max: float = 4.0
    rollout_lcer_alpha: float = 0.25
    rollout_lcer_refresh_period: int = 4
    rollout_lcer_scale_min: float = 0.25
    rollout_lcer_scale_max: float = 4.0

    # ----- Critic update budget scheduling (innovation 3; default off) -----
    # none | critic_budget_e0_fixed075 | critic_budget_e1_dbr_etcu |
    # critic_budget_e2_dccg | critic_budget_e3_abac
    # Only changes Critic optimizer.step count (0/1/2). EMA once per agent.update.
    critic_budget_method: str = "none"
    critic_budget_warmup_updates: int = 10000
    critic_budget_ema_decay: float = 0.1
    critic_budget_history_window: int = 8
    critic_budget_low_quantile: float = 0.30
    critic_budget_high_quantile: float = 0.70
    critic_budget_plateau_relative_tolerance: float = 0.01
    critic_budget_plateau_patience: int = 3
    critic_budget_target_update_ratio: float = 0.75
    critic_budget_max_consecutive_skips: int = 1
    critic_budget_force_update_on_actor_step: bool = True
    critic_budget_token_income: float = 0.75
    critic_budget_token_max: float = 2.0


def _resolve_ag_ldc_v2_arms(cfg: FlashSACConfig) -> tuple[bool, bool, bool, bool]:
    """Return (enable_small, enable_support, enable_latent, gate_support_with_small)."""
    combined = bool(cfg.enable_ag_ldc_v2_combined)
    small = bool(cfg.enable_ag_ldc_v2_small) or combined
    support = bool(cfg.enable_ag_ldc_v2_large_l1) or combined
    latent = bool(cfg.enable_ag_ldc_v2_latent_ablation)
    if combined:
        gate = not bool(cfg.ag_ldc_v2_large_independent_of_gate)
    else:
        gate = False  # Large-only is independent of Small gate
    return small, support, latent, gate


def _make_v2_r_supp(cfg: FlashSACConfig) -> QuantileEMA:
    return QuantileEMA(
        q=cfg.ag_ldc_v2_support_quantile,
        ema=cfg.ag_ldc_v2_support_radius_ema_decay,
        init=1e-3,
    )


def _init_flashsac_networks(
    actor_observation_dim: int,
    critic_observation_dim: int,
    action_dim: int,
    cfg: FlashSACConfig,
    device: torch.device,
) -> tuple[Network, Network, Network, Network]:
    # Create learning rate schedule
    warmup_cosine_decay_lr = warmup_cosine_decay_scheduler(
        init_value=cfg.learning_rate_init,
        peak_value=cfg.learning_rate_peak,
        end_value=cfg.learning_rate_end,
        warmup_steps=cfg.learning_rate_warmup_step,
        decay_steps=cfg.learning_rate_decay_step,
    )

    # Initialize actor
    actor_net = FlashSACActor(
        num_blocks=cfg.actor_num_blocks,
        input_dim=actor_observation_dim,
        hidden_dim=cfg.actor_hidden_dim,
        action_dim=action_dim,
    ).to(device)

    use_fused = device.type == "cuda" and torch.cuda.is_available()
    actor_optimizer = optim.Adam(actor_net.parameters(), lr=cfg.learning_rate_peak, fused=use_fused)
    early.check(cfg)
    actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        actor_optimizer,
        lr_lambda=lambda step: early.policy_lr(step,cfg,warmup_cosine_decay_lr) / cfg.learning_rate_peak,
    )
    actor = Network(
        network=actor_net,
        optimizer=actor_optimizer,
        scheduler=actor_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
    )
    # Manually compile `get_mean_and_std` function
    if cfg.use_compile:
        actor.network.get_mean_and_std = torch.compile(actor.network.get_mean_and_std, mode=cfg.compile_mode)  # type: ignore

    # Initialize critic
    critic_net = FlashSACDoubleCritic(
        num_blocks=cfg.critic_num_blocks,
        input_dim=critic_observation_dim + action_dim,
        hidden_dim=cfg.critic_hidden_dim,
        num_bins=cfg.critic_num_bins,
        min_v=cfg.critic_min_v,
        max_v=cfg.critic_max_v,
    ).to(device)

    critic_optimizer = optim.Adam(
        critic_net.parameters(),
        lr=cfg.learning_rate_peak,
        fused=use_fused,
    )
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
        critic_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    critic = Network(
        network=critic_net,
        optimizer=critic_optimizer,
        scheduler=critic_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
    )

    # Initialize target critic (same as critic but no optimizer)
    target_critic_net = FlashSACDoubleCritic(
        num_blocks=cfg.critic_num_blocks,
        input_dim=critic_observation_dim + action_dim,
        hidden_dim=cfg.critic_hidden_dim,
        num_bins=cfg.critic_num_bins,
        min_v=cfg.critic_min_v,
        max_v=cfg.critic_max_v,
    ).to(device)
    target_critic_net.load_state_dict(critic_net.state_dict())
    target_critic = Network(
        network=target_critic_net,
        optimizer=None,
        scheduler=None,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
        ema_source=critic,  # wire EMA update source
        ema_tau=cfg.critic_target_update_tau,
    )

    # Initialize temperature
    temp_net = FlashSACTemperature(cfg.temp_initial_value).to(device)
    temp_optimizer = optim.Adam(
        temp_net.parameters(),
        lr=cfg.learning_rate_peak,
        fused=use_fused,
    )
    temp_scheduler = torch.optim.lr_scheduler.LambdaLR(
        temp_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    temperature = Network(
        network=temp_net,
        optimizer=temp_optimizer,
        scheduler=temp_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=False,
    )

    # normalize network parameters after initialization
    actor.normalize_parameters()
    critic.normalize_parameters()
    target_critic.normalize_parameters()

    return actor, critic, target_critic, temperature


@torch.compile
def _build_truncated_zeta_cdf(mu: float, max_n: int) -> torch.Tensor:
    """
    Build the truncated zeta CDF for the given mu and max_n.
    """
    ns = torch.arange(1, max_n + 1, dtype=torch.float32)
    pmf = ns ** (-mu)
    pmf = pmf / torch.sum(pmf)
    cdf = torch.cumsum(pmf, dim=0)
    return cdf


@torch.compile
def _sample_integer_from_cdf(cdf: torch.Tensor) -> torch.Tensor:
    """
    Sample an integer from the given CDF.
    Returns a 0-d int32 tensor.
    """
    u = torch.rand((), device=cdf.device)
    idx = torch.argmax((u < cdf).to(torch.int32))
    return (idx + 1).to(torch.int32)


def _sample_flashsac_actions(
    actor: Network,
    noise: torch.Tensor,
    observations: torch.Tensor,
    temperature: float,
    cur_count: torch.Tensor,
    cur_n: torch.Tensor,
    zeta_cdf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample actions with noise repeat logic fully in torch."""
    # forward actor → distribution mean and std
    mean, std = actor.apply(
        "get_mean_and_std",
        observations=observations,
        training=False,
    )
    # return deterministic actions without changing noise sampling params
    if temperature == 0.0:
        actions = torch.tanh(mean)
        return noise, actions, cur_count, cur_n

    # reinit noise after a certain number of steps (only during training)
    reinit = (cur_count == 0) | (cur_count >= cur_n)

    new_noise = torch.randn_like(mean)
    new_n = _sample_integer_from_cdf(zeta_cdf)

    noise = torch.where(reinit, new_noise, noise)
    cur_n = torch.where(reinit, new_n, cur_n)
    cur_count = torch.where(reinit, torch.zeros_like(cur_count), cur_count)

    # sample action
    actions = torch.tanh(mean + std * noise * temperature)

    return noise, actions, cur_count + 1, cur_n


def _monitor_slice(batch: dict[str, torch.Tensor], monitor_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Small subset for latent constraint checks (actor obs / action / next obs)."""
    n = int(batch["actor_observation"].shape[0])
    m = min(int(monitor_size), n)
    obs = batch["actor_observation"][:m]
    actions = batch["action"][:m]
    next_obs = batch["actor_next_observation"][:m]
    return obs, actions, next_obs


def _update_networks(
    batch: dict[str, torch.Tensor],
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    cfg: FlashSACConfig,
    do_actor_update: bool,
    device: torch.device,
    grad_scaler: Optional[GradScaler],
    latent_target_trunk: Optional[torch.nn.Module] = None,
    latent_predictor: Optional[torch.nn.Module] = None,
    latent_pred_optimizer: Optional[torch.optim.Optimizer] = None,
    ag_ldc_mods: Optional[AGLDCModules] = None,
    ag_ldc_env_step: int = 0,
    ag_ldc_v2_mods: Optional[AGLDCv2Modules] = None,
    ag_ldc_v2_state: Optional[AGLDCv2State] = None,
    actor_opt_ctrl: Optional[Any] = None,
    rollout_eval_ctrl: Optional[Any] = None,
    replay_buffer: Optional[Any] = None,
    critic_budget_ctrl: Optional[Any] = None,
    resample_batch_fn: Optional[Any] = None,
    update_step: int = 0,
    dgas_state: Optional[Any] = None,
) -> dict[str, torch.Tensor]:
    latent_info: dict[str, float] = {}
    ag_info: dict[str, float] = {}
    ag_v2_info: dict[str, float] = {}
    rollout_info: dict[str, float] = {}
    budget_info: dict[str, float] = {}

    if ag_ldc_enabled(cfg) and (cfg.enable_latent_predictor or cfg.enable_latent_constraint):
        raise RuntimeError("AG-LDC and old latent constraint/predictor must not be enabled together")
    if ag_ldc_v2_enabled(cfg) and (cfg.enable_latent_predictor or cfg.enable_latent_constraint):
        raise RuntimeError("AG-LDC v2 and old latent constraint/predictor must not be enabled together")
    if ag_ldc_enabled(cfg) and ag_ldc_v2_enabled(cfg):
        raise RuntimeError("AG-LDC v1 and v2 must not be enabled together")

    # Latent modes (old LC — unchanged):
    # - constraint: must measure e_old / snapshot BEFORE actor step, then backtrack AFTER.
    # - predictor-only: defer all latent work until AFTER actor+critic+target updates so the
    #   SAC Adam path matches base (avoids pre-actor CUDA side effects on GPU).
    use_latent_modules = (
        (cfg.enable_latent_predictor or cfg.enable_latent_constraint)
        and latent_target_trunk is not None
        and latent_predictor is not None
        and latent_pred_optimizer is not None
    )
    apply_constraint = bool(cfg.enable_latent_constraint and use_latent_modules)
    use_pred_only = bool(use_latent_modules and not apply_constraint)

    use_ag = ag_ldc_enabled(cfg) and ag_ldc_mods is not None
    past_warmup = int(ag_ldc_env_step) >= int(cfg.ag_ldc_warmup_env_steps)

    use_ag_v2 = ag_ldc_v2_enabled(cfg) and ag_ldc_v2_state is not None
    past_warmup_v2 = int(ag_ldc_env_step) >= int(cfg.ag_ldc_v2_warmup_env_steps)
    v2_small, v2_support, v2_latent, v2_gate_supp = _resolve_ag_ldc_v2_arms(cfg)

    old_snap = None
    e_old = None
    mon_obs = mon_act = mon_next = None
    latent_overhead_s = 0.0
    ag_overhead_s = 0.0
    ag_v2_overhead_s = 0.0

    # ----- AG-LDC predictor + Large-only reweight (before SAC) -----
    if use_ag and do_actor_update:
        assert ag_ldc_mods is not None
        t_ag0 = time.perf_counter()
        mon_obs, mon_act, mon_next = _monitor_slice(batch, cfg.ag_ldc_monitor_size)
        pred_stats = update_predictor_with_calib(
            actor_network=actor.network,
            mods=ag_ldc_mods,
            obs=mon_obs,
            actions=mon_act,
            next_obs=mon_next,
            ema_tau=cfg.ag_ldc_ema_tau,
        )
        ag_info.update(pred_stats)
        with torch.no_grad():
            z_m, z_tm = encode_pair(actor.network, ag_ldc_mods.target_trunk, mon_obs, mon_next)
            if cfg.enable_ag_ldc_support or cfg.enable_ag_ldc_small:
                ag_info.update(
                    calibrate_support_threshold(ag_ldc_mods, z_m, z_tm, cfg.ag_ldc_knn_k)
                )
        if cfg.enable_ag_ldc_large and past_warmup:
            with torch.no_grad():
                z_b, z_tb = encode_pair(
                    actor.network,
                    ag_ldc_mods.target_trunk,
                    batch["actor_observation"],
                    batch["actor_next_observation"],
                )
                z_hat_b = frozen_predict(ag_ldc_mods.predictor, z_b, batch["action"])
                d_res = residual_energy(z_hat_b, z_tb)
                w, w_info = dynamics_consistency_weights(
                    d_res,
                    ag_ldc_mods.r_res.value,
                    gamma=cfg.ag_ldc_reweight_gamma,
                    kappa=cfg.ag_ldc_reweight_kappa,
                    w_min=cfg.ag_ldc_w_min,
                    w_max=cfg.ag_ldc_w_max,
                )
                batch["sample_weight"] = w.to(device=device, dtype=torch.float32)
                ag_info.update(w_info)
        ag_overhead_s += time.perf_counter() - t_ag0

    aux_fn = None
    if use_ag and do_actor_update and past_warmup and (cfg.enable_ag_ldc_small or cfg.enable_ag_ldc_support):
        assert ag_ldc_mods is not None

        def aux_fn(actions_pi: torch.Tensor, batch_in: dict[str, torch.Tensor]):
            t1 = time.perf_counter()
            loss, info = compute_actor_aux_loss(
                actor_network=actor.network,
                critic_network=critic.network,
                temperature_net=temperature.network,
                predictor=ag_ldc_mods.predictor,
                target_trunk=ag_ldc_mods.target_trunk,
                obs=batch_in["actor_observation"],
                next_obs=batch_in["actor_next_observation"],
                actions_buf=batch_in["action"],
                actions_pi=actions_pi,
                enable_small=bool(cfg.enable_ag_ldc_small),
                enable_support=bool(cfg.enable_ag_ldc_support),
                lambda_a=cfg.ag_ldc_lambda_a,
                lambda_s=cfg.ag_ldc_lambda_s,
                beta=cfg.ag_ldc_beta,
                knn_k=cfg.ag_ldc_knn_k,
                v_samples=cfg.ag_ldc_v_samples,
                adv_tau=cfg.ag_ldc_adv_tau,
                action_sigma=cfg.ag_ldc_action_kernel_sigma,
                r_supp=ag_ldc_mods.r_supp.value,
                r_supp_floor=cfg.ag_ldc_r_supp_floor,
            )
            nonlocal ag_overhead_s
            ag_overhead_s += time.perf_counter() - t1
            return loss, info

    # ----- AG-LDC v2: predictor calib (if needed) + aux -----
    aux_fn_v2 = None
    enable_grad_diag_v2 = False
    if use_ag_v2 and do_actor_update:
        assert ag_ldc_v2_state is not None
        t_v2 = time.perf_counter()
        if ag_ldc_v2_mods is not None and (v2_support or v2_latent):
            mon_obs_v2, mon_act_v2, mon_next_v2 = _monitor_slice(batch, cfg.ag_ldc_v2_monitor_size)
            pred_stats = update_predictor_v2(
                actor_network=actor.network,
                mods=ag_ldc_v2_mods,
                obs=mon_obs_v2,
                actions=mon_act_v2,
                next_obs=mon_next_v2,
                ema_tau=cfg.ag_ldc_v2_ema_tau,
            )
            ag_v2_info.update(pred_stats)
            if v2_support:
                with torch.no_grad():
                    z_m, z_tm = encode_pair(
                        actor.network, ag_ldc_v2_mods.target_trunk, mon_obs_v2, mon_next_v2
                    )
                    ag_v2_info.update(
                        calibrate_support_threshold_v2(
                            ag_ldc_v2_state,
                            z_m,
                            z_tm,
                            cfg.ag_ldc_v2_knn_k,
                            support_radius_min=cfg.ag_ldc_v2_support_radius_min,
                            support_radius_max=cfg.ag_ldc_v2_support_radius_max,
                        )
                    )
        ag_v2_overhead_s += time.perf_counter() - t_v2

        if past_warmup_v2 and (v2_small or v2_support or v2_latent):
            period = int(cfg.ag_ldc_v2_grad_diag_period)
            enable_grad_diag_v2 = period > 0 and (
                ag_ldc_v2_state.actor_update_count % period == 0
            )

            def aux_fn_v2(actions_pi: torch.Tensor, batch_in: dict[str, torch.Tensor]):
                t1 = time.perf_counter()
                pred = ag_ldc_v2_mods.predictor if ag_ldc_v2_mods is not None else None
                trunk = ag_ldc_v2_mods.target_trunk if ag_ldc_v2_mods is not None else None
                loss, info, comps = compute_actor_aux_loss_v2(
                    actor_network=actor.network,
                    critic_network=critic.network,
                    temperature_net=temperature.network,
                    obs=batch_in["actor_observation"],
                    next_obs=batch_in["actor_next_observation"],
                    actions_buf=batch_in["action"],
                    actions_pi=actions_pi,
                    state=ag_ldc_v2_state,
                    predictor=pred,
                    target_trunk=trunk,
                    enable_small=bool(v2_small),
                    enable_support=bool(v2_support),
                    enable_latent_ablation=bool(v2_latent),
                    gate_support_with_small=bool(v2_gate_supp),
                    lambda_a=cfg.ag_ldc_v2_lambda_a,
                    v_samples=cfg.ag_ldc_v2_v_samples,
                    confidence_gate_enabled=cfg.ag_ldc_v2_confidence_gate_enabled,
                    adv_confidence_threshold=cfg.ag_ldc_v2_adv_confidence_threshold,
                    q_disagreement_threshold=cfg.ag_ldc_v2_q_disagreement_threshold,
                    min_valid_fraction=cfg.ag_ldc_v2_min_valid_fraction,
                    awr_temperature=cfg.ag_ldc_v2_awr_temperature,
                    awr_weight_clip=cfg.ag_ldc_v2_awr_weight_clip,
                    awr_min_weight=cfg.ag_ldc_v2_awr_min_weight,
                    awr_max_weight=cfg.ag_ldc_v2_awr_max_weight,
                    awr_normalize_weights=cfg.ag_ldc_v2_awr_normalize_weights,
                    lambda_s=cfg.ag_ldc_v2_lambda_s,
                    knn_k=cfg.ag_ldc_v2_knn_k,
                    support_distance_mode=cfg.ag_ldc_v2_support_distance_mode,
                    r_supp_floor=cfg.ag_ldc_v2_r_supp_floor,
                    lambda_lat=cfg.ag_ldc_v2_lambda_lat,
                    beta_max=cfg.ag_ldc_v2_beta_max,
                    update_emas=True,
                )
                nonlocal ag_v2_overhead_s
                ag_v2_overhead_s += time.perf_counter() - t1
                return loss, info, comps

    # Prefer v2 aux over v1 when v2 is active (mutually exclusive by config check).
    aux_fn_final = aux_fn_v2 if aux_fn_v2 is not None else aux_fn

    if do_actor_update:
        if apply_constraint:
            assert latent_target_trunk is not None and latent_predictor is not None
            assert latent_pred_optimizer is not None
            mon_obs, mon_act, mon_next = _monitor_slice(batch, cfg.latent_monitor_size)
            t0 = time.perf_counter()
            pred_stats = update_latent_predictor(
                actor_network=actor.network,
                target_trunk=latent_target_trunk,
                predictor=latent_predictor,
                optimizer=latent_pred_optimizer,
                obs=mon_obs,
                actions=mon_act,
                next_obs=mon_next,
            )
            latent_info.update(pred_stats)
            e_old = prediction_error(
                actor.network, latent_target_trunk, latent_predictor, mon_obs, mon_act, mon_next
            )
            latent_info["latent/z_var"] = float(representation_variance(actor.network, mon_obs).item())
            old_snap = snapshot_actor_params(actor.network)
            latent_overhead_s += time.perf_counter() - t0
        elif use_pred_only:
            # Snapshot only (no encode / pred train) so pre-actor compute matches base as closely
            # as possible; Δe is measured after the SAC step via temporary param restore.
            t0 = time.perf_counter()
            old_snap = snapshot_actor_params(actor.network)
            latent_overhead_s += time.perf_counter() - t0

        # Update actor (SAC + optional AG-LDC aux; optional AIOGD Scheme A)
        actor_info = update_actor(
            actor=actor,
            critic=critic,
            temperature=temperature,
            batch=batch,  # type: ignore
            bc_alpha=cfg.actor_bc_alpha,
            device=device,
            use_amp=cfg.use_amp,
            grad_scaler=grad_scaler,
            aux_loss_fn=aux_fn_final,
            enable_grad_diag=bool(enable_grad_diag_v2),
            actor_opt_ctrl=actor_opt_ctrl,
            aiogd_enabled=bool(cfg.aiogd_enabled),
            use_compile=bool(cfg.use_compile),
            aiogd_mode=str(getattr(cfg, "aiogd_mode", "full")),
            dgas_state=dgas_state,
            enable_cvar_actor_q=bool(getattr(cfg, "enable_cvar_actor_q", False)),
            cvar_beta=float(getattr(cfg, "cvar_beta", 0.7)),
            cvar_lambda=float(getattr(cfg, "cvar_lambda", 0.4)),
        )
        if use_ag_v2 and ag_ldc_v2_state is not None:
            ag_ldc_v2_state.actor_update_count += 1

        if apply_constraint:
            assert old_snap is not None and e_old is not None
            assert mon_obs is not None and mon_act is not None and mon_next is not None
            assert latent_target_trunk is not None and latent_predictor is not None
            t1 = time.perf_counter()
            bt = backtrack_actor_params(
                actor_network=actor.network,
                old_snap=old_snap,
                target_trunk=latent_target_trunk,
                predictor=latent_predictor,
                obs=mon_obs,
                actions=mon_act,
                next_obs=mon_next,
                e_old=e_old,
                rho_out=cfg.latent_rho_out,
                alphas=cfg.latent_backtrack_alphas,
                apply=True,
                enable_param_constraint=bool(cfg.enable_latent_param_constraint),
                rho_param=cfg.latent_rho_param,
                param_eps=cfg.latent_param_eps,
            )
            latent_info.update(bt)
            ema_update_actor_trunk(actor.network, latent_target_trunk, cfg.latent_ema_tau)
            latent_overhead_s += time.perf_counter() - t1

        # The inherited Precision signal is measured at the pre-Adam snapshot.
        shift=early.entropy_shift(ag_ldc_env_step,actor_info.get("precision/shift",0.),cfg)
        actor_info["early/applied_shift"]=shift
        actor_info["early/target_entropy"]=cfg.temp_target_entropy-shift
        # Update temperature
        temperature_info = update_temperature(
            temperature=temperature,
            entropy=actor_info["actor/entropy"],
            target_entropy=cfg.temp_target_entropy - shift,
        )
    else:
        actor_info = {}
        temperature_info = {}

    # Critic budget scheduling (default none ⇒ exactly 1 critic step, identical path).
    # EMA remains exactly once per agent.update() regardless of 0/1/2 critic steps.
    n_critic = 1
    if critic_budget_ctrl is not None:
        n_critic, budget_info = critic_budget_ctrl.plan(
            do_actor_update=do_actor_update,
            update_step=int(update_step),
        )
        n_critic = int(max(0, min(2, n_critic)))

    critic_info: dict[str, torch.Tensor] = {}
    for crit_i in range(n_critic):
        if crit_i == 0:
            crit_batch = batch
        else:
            if resample_batch_fn is None:
                raise RuntimeError("E3/double critic step requires resample_batch_fn")
            crit_batch = resample_batch_fn()

        # Innovation 3: experience-quality evaluation → Critic-only weights / n-step compound.
        if rollout_eval_ctrl is not None:
            rollout_info.update(
                rollout_eval_ctrl.before_critic(
                    crit_batch,  # type: ignore[arg-type]
                    critic=critic,
                    target_critic=target_critic,
                    actor=actor,
                    temperature=temperature,
                    buffer=replay_buffer,
                    device=device,
                    gamma=cfg.gamma,
                    n_step=cfg.n_step,
                    min_v=cfg.critic_min_v,
                    max_v=cfg.critic_max_v,
                    num_bins=cfg.critic_num_bins,
                )
            )

        step_info = update_critic(
            ordered_budget=cfg.ordered_budget,
            actor=actor,  # updated
            critic=critic,
            target_critic=target_critic,
            temperature=temperature,  # updated
            batch=crit_batch,  # type: ignore
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
            num_bins=cfg.critic_num_bins,
            gamma=cfg.gamma,
            n_step=cfg.n_step,
            device=device,
            use_amp=cfg.use_amp,
            grad_scaler=grad_scaler,
        )
        critic_info = step_info  # last step wins for logged critic/*
        if dgas_state is not None and "critic/D_mean" in step_info:
            dgas_state.observe_td(float(step_info["critic/D_mean"]))
        if critic_budget_ctrl is not None:
            critic_budget_ctrl.observe(step_info)

        if rollout_eval_ctrl is not None:
            ce_ps = crit_batch.get("critic_ce_per_sample")  # type: ignore[assignment]
            rollout_info.update(
                rollout_eval_ctrl.after_critic(
                    crit_batch,  # type: ignore[arg-type]
                    per_sample_ce=ce_ps if isinstance(ce_ps, torch.Tensor) else None,
                )
            )

    if n_critic == 0:
        # Keep keys present for logging when skipped.
        critic_info = {
            "critic/loss": torch.tensor(0.0, device=device),
            "critic/max_entropy_bonus": torch.tensor(0.0, device=device),
        }

    # Original EMA call site: exactly once per agent.update() (never deleted / never doubled).
    target_critic_info = update_target_network(
        target_network=target_critic,
    )
    if critic_budget_ctrl is not None:
        critic_budget_ctrl.on_ema()
        if hasattr(critic_budget_ctrl, "tracker"):
            budget_info = {**budget_info, **critic_budget_ctrl.tracker.stats()}
        if hasattr(critic_budget_ctrl, "residual"):
            budget_info = {**budget_info, **critic_budget_ctrl.residual.stats()}

    # Predictor-only: encode / train / log AFTER full SAC step (Actor/Critic Adam path ≡ base).
    if use_pred_only and do_actor_update:
        assert old_snap is not None
        assert latent_target_trunk is not None and latent_predictor is not None
        assert latent_pred_optimizer is not None
        mon_obs, mon_act, mon_next = _monitor_slice(batch, cfg.latent_monitor_size)
        t2 = time.perf_counter()
        # Temporarily restore pre-actor params to read e_old, then put the Adam step back.
        new_snap = snapshot_actor_params(actor.network)
        delta = _param_delta(new_snap, old_snap)
        _set_params_from_old_plus_scaled_delta(actor.network, old_snap, delta, 0.0)
        e_old = prediction_error(
            actor.network, latent_target_trunk, latent_predictor, mon_obs, mon_act, mon_next
        )
        _set_params_from_old_plus_scaled_delta(actor.network, old_snap, delta, 1.0)
        bt = backtrack_actor_params(
            actor_network=actor.network,
            old_snap=old_snap,
            target_trunk=latent_target_trunk,
            predictor=latent_predictor,
            obs=mon_obs,
            actions=mon_act,
            next_obs=mon_next,
            e_old=e_old,
            rho_out=cfg.latent_rho_out,
            alphas=cfg.latent_backtrack_alphas,
            apply=False,
            enable_param_constraint=bool(cfg.enable_latent_param_constraint),
            rho_param=cfg.latent_rho_param,
            param_eps=cfg.latent_param_eps,
        )
        pred_stats = update_latent_predictor(
            actor_network=actor.network,
            target_trunk=latent_target_trunk,
            predictor=latent_predictor,
            optimizer=latent_pred_optimizer,
            obs=mon_obs,
            actions=mon_act,
            next_obs=mon_next,
        )
        ema_update_actor_trunk(actor.network, latent_target_trunk, cfg.latent_ema_tau)
        latent_overhead_s += time.perf_counter() - t2
        latent_info.update(pred_stats)
        latent_info.update(bt)
        latent_info["latent/z_var"] = float(representation_variance(actor.network, mon_obs).item())

    if (apply_constraint or use_pred_only) and do_actor_update:
        latent_info["latent/overhead_ms"] = latent_overhead_s * 1000.0
    if use_ag and do_actor_update:
        ag_info["ag_ldc/overhead_ms"] = ag_overhead_s * 1000.0
        ag_info["ag_ldc/warmup_active"] = 0.0 if past_warmup else 1.0
    if use_ag_v2 and do_actor_update:
        ag_v2_info["ag_ldc_v2/overhead_ms"] = ag_v2_overhead_s * 1000.0
        ag_v2_info["ag_ldc_v2/warmup_active"] = 0.0 if past_warmup_v2 else 1.0

    # Merge all info dicts
    update_info = {
        **actor_info,
        **critic_info,
        **target_critic_info,
        **temperature_info,
        **latent_info,
        **ag_info,
        **ag_v2_info,
        **rollout_info,
        **budget_info,
    }

    return update_info


def _resolve_compile_mode(mode: str) -> str:
    """Resolve 'auto' compile mode based on the installed torch version."""
    if mode != "auto":
        return mode
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        return "max-autotune"
    return "reduce-overhead"


class FlashSACAgent(BaseAgent[FlashSACConfig]):
    def __init__(
        self,
        observation_space: gym.spaces.Space[NDArray],
        action_space: gym.spaces.Space[NDArray],
        env_info: dict[str, Any],
        cfg: FlashSACConfig,
    ):
        """
        FlashSAC agent implementation in PyTorch.
        """

        self._critic_observation_dim: int = observation_space.shape[-1]  # type: ignore
        self._action_dim: int = action_space.shape[-1]  # type: ignore
        if cfg.asymmetric_observation:
            self._actor_observation_dim = env_info["actor_observation_size"][-1]
        else:
            self._actor_observation_dim = self._critic_observation_dim

        temp_target_entropy = 0.5 * self._action_dim * math.log(2 * math.pi * math.e * cfg.temp_target_sigma**2)
        compile_mode = _resolve_compile_mode(cfg.compile_mode)
        alphas = tuple(float(a) for a in cfg.latent_backtrack_alphas)
        cfg = replace(
            cfg,
            temp_target_entropy=temp_target_entropy,
            compile_mode=compile_mode,
            latent_backtrack_alphas=alphas,
        )

        super().__init__(
            observation_space,
            action_space,
            env_info,
            cfg,
        )
        self._cfg = cfg

        device_type = cfg.device_type
        device_type = (
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._device = torch.device(device_type)

        # Initialize networks
        (
            self._actor,
            self._critic,
            self._target_critic,
            self._temperature,
        ) = _init_flashsac_networks(
            actor_observation_dim=self._actor_observation_dim,
            critic_observation_dim=self._critic_observation_dim,
            action_dim=self._action_dim,
            cfg=self._cfg,
            device=self._device,
        )
        self._update_step = 0

        # Grad scaler for FP16 AMP
        self._grad_scaler = GradScaler(device=self._device.type, enabled=self._cfg.use_amp)

        # Noise repetition (zeta distribution)
        self._zeta_cdf = _build_truncated_zeta_cdf(
            mu=self._cfg.actor_noise_zeta_mu, max_n=self._cfg.actor_noise_zeta_max
        ).to(self._device)
        self._cur_noise_repeat_n = torch.tensor(1, dtype=torch.int32, device=self._device)
        self._cur_noise_repeat_count = torch.tensor(0, dtype=torch.int32, device=self._device)
        action_shape = tuple(action_space.shape) if action_space.shape is not None else ()
        self._cached_noise = torch.randn(action_shape, device=self._device)

        # Reward normalizer
        self.reward_normalizer = None
        if self._cfg.normalize_reward:
            self.reward_normalizer = RewardNormalizer(
                gamma=self._cfg.gamma,
                G_max=self._cfg.normalized_G_max,
                load_rms=self._cfg.load_reward_normalizer,
                device=self._device,
            )

        # Replay buffer
        self._replay_buffer = TorchUniformBuffer(
            observation_space=observation_space,
            action_space=action_space,
            n_step=self._cfg.n_step,
            gamma=self._cfg.gamma,
            max_length=self._cfg.buffer_max_length,
            min_length=self._cfg.buffer_min_length,
            sample_batch_size=self._cfg.sample_batch_size,
            device_type=self._cfg.buffer_device_type,
        )

        schedule_cfg = ScheduleConfig(
            enable_fresh_stale_mixing=self._cfg.enable_fresh_stale_mixing,
            fresh_data_ratio=self._cfg.fresh_data_ratio,
            stale_data_ratio=self._cfg.stale_data_ratio,
            fresh_data_window=self._cfg.fresh_data_window,
            stale_data_max_age=self._cfg.stale_data_max_age,
            partition_fallback=self._cfg.partition_fallback,
            enable_age_weighted_sampling=self._cfg.enable_age_weighted_sampling,
            age_decay_mode=self._cfg.age_decay_mode,
            age_scale=self._cfg.age_scale,
            age_decay_beta=self._cfg.age_decay_beta,
            age_decay_alpha=self._cfg.age_decay_alpha,
            age_linear_q_min=self._cfg.age_linear_q_min,
            uniform_mix=self._cfg.uniform_mix,
            min_sampling_weight=self._cfg.min_sampling_weight,
            max_sampling_weight=self._cfg.max_sampling_weight,
            age_decay_enable_after_env_steps=self._cfg.age_decay_enable_after_env_steps,
            age_decay_warmup_env_steps=self._cfg.age_decay_warmup_env_steps,
        )
        self._scheduled_sampler = ScheduledSampler(
            buffer=self._replay_buffer,
            cfg=schedule_cfg,
            device=self._device,
        )

        # Optional latent dynamics / constraint modules.
        # Init under isolated RNG so weight init does not shift exploration noise stream.
        self._latent_target_trunk: Optional[FlashSACActorTrunk] = None
        self._latent_predictor: Optional[LatentDynamicsPredictor] = None
        self._latent_pred_optimizer: Optional[optim.Optimizer] = None
        need_latent = self._cfg.enable_latent_predictor or self._cfg.enable_latent_constraint
        if need_latent:
            pred_h = self._cfg.latent_pred_hidden_dim or self._cfg.actor_hidden_dim
            with isolated_torch_rng(int(self._cfg.seed) + 917_341):
                trunk = FlashSACActorTrunk(
                    num_blocks=self._cfg.actor_num_blocks,
                    input_dim=self._actor_observation_dim,
                    hidden_dim=self._cfg.actor_hidden_dim,
                ).to(self._device)
                predictor = LatentDynamicsPredictor(
                    z_dim=self._cfg.actor_hidden_dim,
                    action_dim=self._action_dim,
                    hidden_dim=pred_h,
                ).to(self._device)
            copy_actor_trunk_to_target(self._actor.network, trunk)
            trunk.eval()
            for p in trunk.parameters():
                p.requires_grad_(False)
            use_fused = self._device.type == "cuda" and torch.cuda.is_available()
            pred_opt = optim.Adam(predictor.parameters(), lr=self._cfg.latent_pred_lr, fused=use_fused)
            self._latent_target_trunk = trunk
            self._latent_predictor = predictor
            self._latent_pred_optimizer = pred_opt

        # AG-LDC modules (independent of old LC).
        self._ag_ldc_mods: Optional[AGLDCModules] = None
        self._ag_ldc_env_step: int = 0
        self._ag_ldc_v2_mods: Optional[AGLDCv2Modules] = None
        self._ag_ldc_v2_state: Optional[AGLDCv2State] = None
        if ag_ldc_enabled(self._cfg):
            if need_latent:
                raise RuntimeError("Cannot enable AG-LDC together with old latent_constraint/predictor")
            if ag_ldc_v2_enabled(self._cfg):
                raise RuntimeError("Cannot enable AG-LDC v1 and v2 together")
            pred_h = self._cfg.ag_ldc_pred_hidden_dim or self._cfg.actor_hidden_dim
            with isolated_torch_rng(int(self._cfg.seed) + 827_113):
                self._ag_ldc_mods = build_ag_ldc_modules(
                    self._actor.network,
                    num_blocks=self._cfg.actor_num_blocks,
                    input_dim=self._actor_observation_dim,
                    z_dim=self._cfg.actor_hidden_dim,
                    action_dim=self._action_dim,
                    pred_hidden=pred_h,
                    pred_lr=self._cfg.ag_ldc_pred_lr,
                    device=self._device,
                    quantile_q=self._cfg.ag_ldc_quantile_q,
                    r_ema=self._cfg.ag_ldc_r_ema,
                )
        if ag_ldc_v2_enabled(self._cfg):
            if need_latent:
                raise RuntimeError("Cannot enable AG-LDC v2 together with old latent_constraint/predictor")
            decay = self._cfg.ag_ldc_v2_adv_scale_ema_decay
            self._ag_ldc_v2_state = AGLDCv2State(
                adv_scale=RobustScaleEMA(decay=decay, init=1.0, floor=1e-4),
                q_dis_scale=MedianEMA(decay=decay, init=1.0, floor=1e-6),
                r_supp=_make_v2_r_supp(self._cfg),
            )
            if ag_ldc_v2_needs_predictor(self._cfg):
                pred_h = self._cfg.ag_ldc_v2_pred_hidden_dim or self._cfg.actor_hidden_dim
                with isolated_torch_rng(int(self._cfg.seed) + 927_221):
                    self._ag_ldc_v2_mods = build_ag_ldc_v2_modules(
                        self._actor.network,
                        num_blocks=self._cfg.actor_num_blocks,
                        input_dim=self._actor_observation_dim,
                        z_dim=self._cfg.actor_hidden_dim,
                        action_dim=self._action_dim,
                        pred_hidden=pred_h,
                        pred_lr=self._cfg.ag_ldc_v2_pred_lr,
                        device=self._device,
                        support_quantile=self._cfg.ag_ldc_v2_support_quantile,
                        support_radius_ema_decay=self._cfg.ag_ldc_v2_support_radius_ema_decay,
                        adv_scale_ema_decay=decay,
                    )
                    # Share the agent-level state object with modules.
                    self._ag_ldc_v2_mods.state = self._ag_ldc_v2_state

        # Actor-opt controller (None when method=none ⇒ identical update_actor path).
        self._actor_opt_ctrl = build_actor_opt_controller(self._cfg)
        from flash_rl.agents.flashSAC.dgas import DGASState, normalize_dgas_signal

        signal = normalize_dgas_signal(getattr(self._cfg, "dgas_signal", "off"))
        if signal is None:
            self._dgas_state = None
        else:
            self._dgas_state = DGASState(
                signal,
                lambda_max=float(getattr(self._cfg, "dgas_lambda_max", 0.5)),
                ema_rho=float(getattr(self._cfg, "dgas_ema_rho", 0.99)),
                eps=float(getattr(self._cfg, "dgas_eps", 1e-6)),
            )

        # AIOGD Scheme A: hard-fail incompatible configs at init (no silent degrade).
        if self._cfg.aiogd_enabled:
            from flash_rl.agents.flashSAC.aiogd import validate_aiogd_config

            validate_aiogd_config(self._cfg)

        # Rollout / experience-quality evaluation (legacy critic schemes; None when method=none).
        self._rollout_eval_ctrl = build_rollout_eval_controller(
            self._cfg,
            obs_dim=self._critic_observation_dim,
            act_dim=self._action_dim,
            device=self._device,
        )

        # Rollout exploration (innovation 3 rewrite; None when method=none).
        self._rollout_explore_ctrl = build_rollout_explore_controller(
            self._cfg,
            action_dim=self._action_dim,
            device=self._device,
            actor_module=self._actor.network,
            hidden_dim=int(self._cfg.actor_hidden_dim),
        )
        self._last_rollout_explore_stats: dict[str, float] = {}

        # Critic budget scheduling (None when method=none ⇒ original 1 critic + 1 EMA).
        self._critic_budget_ctrl = build_critic_budget_controller(self._cfg)

    def sample_actions(
        self,
        interaction_step: int,
        prev_transition: MutableMapping[str, Tensor],
        training: bool,
    ) -> Tensor:
        del interaction_step
        if training:
            temperature = 1.0
        else:
            temperature = 0.0

        observations = prev_transition["next_observation"]
        if self._cfg.asymmetric_observation:
            observations = observations[:, : self._actor_observation_dim]

        observations = torch.as_tensor(observations, dtype=torch.float32).to(self._device)

        with torch.no_grad():
            # SDER / LCER: replace ζ path entirely (do not stack).
            ctrl = self._rollout_explore_ctrl
            if training and ctrl is not None and getattr(ctrl, "replaces_zeta", False):
                features = self._actor.apply("encode", observations, training=False)
                mean, std = self._actor.apply(
                    "get_mean_and_std",
                    observations=observations,
                    training=False,
                )
                actions, stats = ctrl.apply_replace(
                    features=features,
                    mean=mean,
                    std=std,
                    temperature=temperature,
                    actor=self._actor,
                    device=self._device,
                )
                self._last_rollout_explore_stats = stats
                return actions.cpu().numpy()

            mean, std = self._actor.apply(
                "get_mean_and_std",
                observations=observations,
                training=False,
            )
            (
                self._cached_noise,
                actions,
                self._cur_noise_repeat_count,
                self._cur_noise_repeat_n,
            ) = _sample_flashsac_actions(
                actor=self._actor,
                noise=self._cached_noise,
                observations=observations,
                temperature=temperature,
                cur_count=self._cur_noise_repeat_count,
                cur_n=self._cur_noise_repeat_n,
                zeta_cdf=self._zeta_cdf,
            )

            # Eval / non-training: never apply extra rollout exploration.
            # Additive schemes (TCE etc.) only — SDER/LCER handled above.
            if training and ctrl is not None and not getattr(ctrl, "replaces_zeta", False):
                actions, stats = ctrl.apply(
                    baseline_actions=actions,
                    observations=observations,
                    mean=mean,
                    std=std,
                    noise=self._cached_noise,
                    temperature=temperature,
                    actor=self._actor,
                    critic=self._critic,
                    prev_transition=prev_transition,
                    device=self._device,
                )
                self._last_rollout_explore_stats = stats

        return actions.cpu().numpy()
    def process_transition(self, transition: MutableMapping[str, Tensor]) -> None:
        # Track write range so the scheduler can reset reuse metadata on overwrite.
        # TorchUniformBuffer only advances `_current_idx` when an n-step transition commits.
        start_idx = int(self._replay_buffer._current_idx)
        self._replay_buffer.add(transition)
        end_idx = int(self._replay_buffer._current_idx)
        if self._scheduled_sampler.enabled and end_idx != start_idx:
            n_written = (end_idx - start_idx) % self._cfg.buffer_max_length
            if n_written > 0:
                self._scheduled_sampler.notify_writes(start_idx, n_written)

        # update reward normalizer
        if self._cfg.normalize_reward:
            assert "reward" in transition and self.reward_normalizer is not None
            self.reward_normalizer.update_reward_stats(
                reward=torch.as_tensor(transition["reward"], device=self._device),
                terminated=torch.as_tensor(transition["terminated"], device=self._device),
                truncated=torch.as_tensor(transition["truncated"], device=self._device),
            )

    def can_start_training(self) -> bool:
        return self._replay_buffer.can_sample()

    def set_schedule_env_step(self, env_step: int) -> None:
        """Propagate train.py environment steps into the A/C sampler (delayed β)."""
        self._ag_ldc_env_step = int(env_step)
        if self._scheduled_sampler.enabled:
            self._scheduled_sampler.set_env_step(int(env_step))

    def _sample_prepared_batch(self) -> dict[str, torch.Tensor]:
        """Sample one A+C (or uniform) batch and apply the same device/obs/reward prep as update()."""
        if self._scheduled_sampler.enabled:
            batch = cast(dict[str, torch.Tensor], self._scheduled_sampler.sample())
        else:
            batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample())

        for k, v in batch.items():
            batch[k] = v.to(self._device, non_blocking=True)

        if self._cfg.asymmetric_observation:
            batch["actor_observation"] = batch["observation"][:, : self._actor_observation_dim]
            batch["actor_next_observation"] = batch["next_observation"][:, : self._actor_observation_dim]
        else:
            batch["actor_observation"] = batch["observation"]
            batch["actor_next_observation"] = batch["next_observation"]

        if self._cfg.normalize_reward:
            assert self.reward_normalizer is not None
            batch["reward"] = self.reward_normalizer.normalize_rewards(batch["reward"])
        return batch

    def update(self) -> dict[str, Any]:
        batch = self._sample_prepared_batch()
        ctrl = self._actor_opt_ctrl
        if ctrl is not None and hasattr(ctrl, "set_progress"):
            ctrl.set_progress(int(self._ag_ldc_env_step))

        actor_due=self._update_step % self._cfg.actor_update_period==0
        if actor_due:
            used_lr=self._actor.optimizer.param_groups[0]['lr']
            if self._cfg.early_kl_end:
                ctrl.kl_threshold=early.budget(self._ag_ldc_env_step,self._cfg)
        # Update step
        _update_info = _update_networks(
            batch=batch,
            actor=self._actor,
            critic=self._critic,
            target_critic=self._target_critic,
            temperature=self._temperature,
            cfg=self._cfg,
            do_actor_update=(self._update_step % self._cfg.actor_update_period == 0),
            device=self._device,
            grad_scaler=self._grad_scaler,
            latent_target_trunk=self._latent_target_trunk,
            latent_predictor=self._latent_predictor,
            latent_pred_optimizer=self._latent_pred_optimizer,
            ag_ldc_mods=self._ag_ldc_mods,
            ag_ldc_env_step=self._ag_ldc_env_step,
            ag_ldc_v2_mods=self._ag_ldc_v2_mods,
            ag_ldc_v2_state=self._ag_ldc_v2_state,
            actor_opt_ctrl=self._actor_opt_ctrl,
            rollout_eval_ctrl=self._rollout_eval_ctrl,
            replay_buffer=self._replay_buffer,
            critic_budget_ctrl=self._critic_budget_ctrl,
            resample_batch_fn=self._sample_prepared_batch if self._critic_budget_ctrl is not None else None,
            update_step=int(self._update_step),
            dgas_state=self._dgas_state,
        )
        if actor_due:
            _update_info["early/actor_lr"]=used_lr
            if hasattr(ctrl,'kl_threshold'):
                _update_info["early/delta"]=ctrl.kl_threshold
        self._update_step += 1
        # Convert tensors to floats
        update_info: dict[str, float] = {}
        for key, value in _update_info.items():
            if isinstance(value, torch.Tensor):
                update_info[key] = value.item()
            elif not isinstance(value, dict):
                update_info[key] = float(value)

        if self._scheduled_sampler.enabled:
            update_info.update(self._scheduled_sampler.get_stats())

        if self._last_rollout_explore_stats:
            update_info.update(self._last_rollout_explore_stats)

        return update_info

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self._actor.save(os.path.join(path, "actor.pt"))
        self._critic.save(os.path.join(path, "critic.pt"))
        self._target_critic.save(os.path.join(path, "target_critic.pt"))
        self._temperature.save(os.path.join(path, "temperature.pt"))
        if self.reward_normalizer is not None:
            self.reward_normalizer.save(os.path.join(path, "reward_normalizer.pt"))

        agent_state: dict[str, Any] = {
            "update_step": self._update_step,
            "grad_scaler_state_dict": self._grad_scaler.state_dict(),
            "ag_ldc_env_step": self._ag_ldc_env_step,
        }
        if self._ag_ldc_mods is not None:
            agent_state["ag_ldc"] = {
                "predictor": self._ag_ldc_mods.predictor.state_dict(),
                "target_trunk": self._ag_ldc_mods.target_trunk.state_dict(),
                "pred_optimizer": self._ag_ldc_mods.pred_optimizer.state_dict(),
                "r_res": self._ag_ldc_mods.r_res.value,
                "r_res_n": self._ag_ldc_mods.r_res.n_updates,
                "r_supp": self._ag_ldc_mods.r_supp.value,
                "r_supp_n": self._ag_ldc_mods.r_supp.n_updates,
            }
        if self._ag_ldc_v2_state is not None:
            st_v2: dict[str, Any] = {
                "adv_scale": self._ag_ldc_v2_state.adv_scale.value,
                "adv_scale_n": self._ag_ldc_v2_state.adv_scale.n_updates,
                "q_dis_scale": self._ag_ldc_v2_state.q_dis_scale.value,
                "q_dis_scale_n": self._ag_ldc_v2_state.q_dis_scale.n_updates,
                "r_supp": self._ag_ldc_v2_state.r_supp.value,
                "r_supp_n": self._ag_ldc_v2_state.r_supp.n_updates,
                "actor_update_count": self._ag_ldc_v2_state.actor_update_count,
            }
            if self._ag_ldc_v2_mods is not None:
                st_v2["predictor"] = self._ag_ldc_v2_mods.predictor.state_dict()
                st_v2["target_trunk"] = self._ag_ldc_v2_mods.target_trunk.state_dict()
                st_v2["pred_optimizer"] = self._ag_ldc_v2_mods.pred_optimizer.state_dict()
            agent_state["ag_ldc_v2"] = st_v2
        if self._actor_opt_ctrl is not None:
            agent_state["actor_opt"] = self._actor_opt_ctrl.state_dict()
        if self._rollout_eval_ctrl is not None and hasattr(self._rollout_eval_ctrl, "state_dict"):
            agent_state["rollout_eval"] = self._rollout_eval_ctrl.state_dict()
        if self._rollout_explore_ctrl is not None and hasattr(self._rollout_explore_ctrl, "state_dict"):
            agent_state["rollout_explore"] = self._rollout_explore_ctrl.state_dict()
            agent_state["cached_noise"] = self._cached_noise.detach().cpu()
            agent_state["cur_noise_repeat_count"] = int(self._cur_noise_repeat_count.item())
            agent_state["cur_noise_repeat_n"] = int(self._cur_noise_repeat_n.item())
        if self._critic_budget_ctrl is not None and hasattr(self._critic_budget_ctrl, "state_dict"):
            agent_state["critic_budget"] = self._critic_budget_ctrl.state_dict()
        torch.save(agent_state, os.path.join(path, "agent_state.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully saved checkpoint {self._update_step} at {path}.")

    def save_replay_buffer(self, path: str) -> None:
        self._replay_buffer.save(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully saved replay buffer at {path}.")

    def load(self, path: str) -> None:
        load_optimizer = self._cfg.load_optimizer
        self._actor.load(os.path.join(path, "actor.pt"), load_optimizer=load_optimizer)
        self._critic.load(os.path.join(path, "critic.pt"), load_optimizer=load_optimizer)
        self._target_critic.load(os.path.join(path, "target_critic.pt"), load_optimizer=False)
        self._temperature.load(os.path.join(path, "temperature.pt"), load_optimizer=load_optimizer)

        # Load agent-level optimizer state
        if load_optimizer:
            agent_state_path = os.path.join(path, "agent_state.pt")
            assert os.path.exists(agent_state_path)
            agent_state = torch.load(agent_state_path, map_location=self._device)
            self._update_step = agent_state["update_step"]
            self._grad_scaler.load_state_dict(agent_state["grad_scaler_state_dict"])
            self._ag_ldc_env_step = int(agent_state.get("ag_ldc_env_step", 0))
            if self._ag_ldc_mods is not None and "ag_ldc" in agent_state:
                st = agent_state["ag_ldc"]
                self._ag_ldc_mods.predictor.load_state_dict(st["predictor"])
                self._ag_ldc_mods.target_trunk.load_state_dict(st["target_trunk"])
                self._ag_ldc_mods.pred_optimizer.load_state_dict(st["pred_optimizer"])
                self._ag_ldc_mods.r_res.value = float(st.get("r_res", self._ag_ldc_mods.r_res.value))
                self._ag_ldc_mods.r_res.n_updates = int(st.get("r_res_n", 0))
                self._ag_ldc_mods.r_supp.value = float(st.get("r_supp", self._ag_ldc_mods.r_supp.value))
                self._ag_ldc_mods.r_supp.n_updates = int(st.get("r_supp_n", 0))
            if self._ag_ldc_v2_state is not None and "ag_ldc_v2" in agent_state:
                st2 = agent_state["ag_ldc_v2"]
                self._ag_ldc_v2_state.adv_scale.value = float(
                    st2.get("adv_scale", self._ag_ldc_v2_state.adv_scale.value)
                )
                self._ag_ldc_v2_state.adv_scale.n_updates = int(st2.get("adv_scale_n", 0))
                self._ag_ldc_v2_state.q_dis_scale.value = float(
                    st2.get("q_dis_scale", self._ag_ldc_v2_state.q_dis_scale.value)
                )
                self._ag_ldc_v2_state.q_dis_scale.n_updates = int(st2.get("q_dis_scale_n", 0))
                self._ag_ldc_v2_state.r_supp.value = float(
                    st2.get("r_supp", self._ag_ldc_v2_state.r_supp.value)
                )
                self._ag_ldc_v2_state.r_supp.n_updates = int(st2.get("r_supp_n", 0))
                self._ag_ldc_v2_state.actor_update_count = int(st2.get("actor_update_count", 0))
                if self._ag_ldc_v2_mods is not None and "predictor" in st2:
                    self._ag_ldc_v2_mods.predictor.load_state_dict(st2["predictor"])
                    self._ag_ldc_v2_mods.target_trunk.load_state_dict(st2["target_trunk"])
                    self._ag_ldc_v2_mods.pred_optimizer.load_state_dict(st2["pred_optimizer"])
            if self._actor_opt_ctrl is not None and "actor_opt" in agent_state:
                self._actor_opt_ctrl.load_state_dict(agent_state["actor_opt"])
            if (
                self._rollout_eval_ctrl is not None
                and "rollout_eval" in agent_state
                and hasattr(self._rollout_eval_ctrl, "load_state_dict")
            ):
                self._rollout_eval_ctrl.load_state_dict(agent_state["rollout_eval"])
            if (
                self._rollout_explore_ctrl is not None
                and "rollout_explore" in agent_state
                and hasattr(self._rollout_explore_ctrl, "load_state_dict")
            ):
                self._rollout_explore_ctrl.load_state_dict(agent_state["rollout_explore"])
            if (
                self._critic_budget_ctrl is not None
                and "critic_budget" in agent_state
                and hasattr(self._critic_budget_ctrl, "load_state_dict")
            ):
                self._critic_budget_ctrl.load_state_dict(agent_state["critic_budget"])
            if "cached_noise" in agent_state:
                self._cached_noise = agent_state["cached_noise"].to(self._device)
            if "cur_noise_repeat_count" in agent_state:
                self._cur_noise_repeat_count = torch.tensor(
                    int(agent_state["cur_noise_repeat_count"]), dtype=torch.int32, device=self._device
                )
            if "cur_noise_repeat_n" in agent_state:
                self._cur_noise_repeat_n = torch.tensor(
                    int(agent_state["cur_noise_repeat_n"]), dtype=torch.int32, device=self._device
                )

        if self._cfg.load_reward_normalizer:
            assert self.reward_normalizer is not None
            self.reward_normalizer.load(os.path.join(path, "reward_normalizer.pt"))

        print(f"\033[32m[FlashSAC]\033[0m Successfully loaded checkpoint from {path}.")

    def load_replay_buffer(self, path: str) -> None:
        self._replay_buffer.load(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully loaded replay buffer from {path}.")

    def get_metrics(self) -> dict[str, Any]:
        if self._scheduled_sampler.enabled:
            return self._scheduled_sampler.get_stats()
        return {}
