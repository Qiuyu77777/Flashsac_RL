"""Factory and protocol for Actor optimization controllers."""

from __future__ import annotations

from typing import Any, Optional, Protocol

from flash_rl.agents.utils.network import Network


class ActorOptController(Protocol):
    """Hooks around Actor Adam step. Must not modify SAC loss construction."""

    method_name: str
    owns_optimizer_step: bool

    def after_backward(self, actor: Network) -> dict[str, float]:
        ...

    def after_step(self, actor: Network) -> dict[str, float]:
        ...

    def state_dict(self) -> dict[str, Any]:
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        ...


def _delta_kwargs(cfg: Any, prefix: str) -> dict[str, Any]:
    return dict(
        delta_init=float(getattr(cfg, f"{prefix}_delta_init", getattr(cfg, "actor_opt_kl_threshold", 0.05))),
        delta_min=float(getattr(cfg, f"{prefix}_delta_min", 0.005)),
        delta_max=float(getattr(cfg, f"{prefix}_delta_max", 0.2)),
        ema_decay=float(getattr(cfg, f"{prefix}_ema_decay", 0.05)),
        low_ratio=float(getattr(cfg, f"{prefix}_low_ratio", 0.3)),
        high_ratio=float(getattr(cfg, f"{prefix}_high_ratio", 0.9)),
        expand=float(getattr(cfg, f"{prefix}_expand", 1.05)),
        contract=float(getattr(cfg, f"{prefix}_contract", 0.95)),
        max_rel_change=float(getattr(cfg, f"{prefix}_max_rel_change", 0.1)),
        hysteresis=int(getattr(cfg, f"{prefix}_hysteresis", 3)),
    )


def build_actor_opt_controller(cfg: Any) -> Optional[ActorOptController]:
    method = str(getattr(cfg, "actor_opt_method", "none")).lower().strip()
    if method=="single_kl" or getattr(cfg,"precision_control",False):
        if (cfg.use_amp or cfg.use_compile or cfg.enable_direction_alignment or cfg.ordered_budget
                or cfg.pool_parity or cfg.dual_mode or cfg.aiogd_enabled or cfg.actor_bc_alpha
                or cfg.enable_cvar_actor_q or cfg.dgas_signal!="off" or not cfg.enable_fresh_stale_mixing
                or not cfg.enable_age_weighted_sampling or (cfg.precision_control and method!="kl")):
            raise ValueError("Use A+C with a single experiment arm")
        from ..single import SingleKL
        from ..precision import CalibratedTemperature
        cls=CalibratedTemperature if cfg.precision_control else SingleKL
        ctrl=cls(kl_threshold=cfg.actor_opt_kl_threshold,max_tries=cfg.actor_opt_kl_max_tries,
                 shrink=cfg.actor_opt_kl_shrink,alpha_min=cfg.actor_opt_kl_alpha_min)
        ctrl.warmup=cfg.study_warmup
        return ctrl
    if method in ("", "none", "null", "off"):
        return None
    if method == "agc":
        from flash_rl.agents.flashSAC.actor_opt.agc import AdaptiveGradientClipping

        return AdaptiveGradientClipping(
            ema_decay=float(getattr(cfg, "actor_opt_agc_ema_decay", 0.05)),
            kappa=float(getattr(cfg, "actor_opt_agc_kappa", 1.5)),
            tau_min=float(getattr(cfg, "actor_opt_agc_tau_min", 1e-3)),
            tau_max=float(getattr(cfg, "actor_opt_agc_tau_max", 50.0)),
            warmup_updates=int(getattr(cfg, "actor_opt_agc_warmup_updates", 100)),
            norm_floor=float(getattr(cfg, "actor_opt_agc_norm_floor", 1e-8)),
        )
    if method == "ass":
        from flash_rl.agents.flashSAC.actor_opt.ass import AdaptiveStepScaling

        return AdaptiveStepScaling(
            ema_decay=float(getattr(cfg, "actor_opt_ass_ema_decay", 0.05)),
            kappa=float(getattr(cfg, "actor_opt_ass_kappa", 2.0)),
            cos_min=float(getattr(cfg, "actor_opt_ass_cos_min", 0.0)),
            alpha_min=float(getattr(cfg, "actor_opt_ass_alpha_min", 0.1)),
            shrink=float(getattr(cfg, "actor_opt_ass_shrink", 0.5)),
            recover=float(getattr(cfg, "actor_opt_ass_recover", 1.05)),
            warmup_updates=int(getattr(cfg, "actor_opt_ass_warmup_updates", 100)),
            norm_floor=float(getattr(cfg, "actor_opt_ass_norm_floor", 1e-8)),
        )
    if method == "joint_kl" or getattr(cfg, "dual_mode", False):
        from ..modes import DualMode, JointKL
        if (cfg.ordered_budget or cfg.pool_parity or cfg.use_amp or cfg.use_compile or cfg.aiogd_enabled
                or cfg.enable_direction_alignment or cfg.enable_cvar_actor_q or cfg.actor_bc_alpha
                or cfg.dgas_signal != "off" or not cfg.enable_fresh_stale_mixing
                or not cfg.enable_age_weighted_sampling or (cfg.dual_mode and method != "kl")):
            raise ValueError("Use either dual_mode + original KL, or joint_kl alone")
        cls = DualMode if cfg.dual_mode else JointKL
        ctrl = cls(kl_threshold=cfg.actor_opt_kl_threshold, max_tries=cfg.actor_opt_kl_max_tries,
                   shrink=cfg.actor_opt_kl_shrink, alpha_min=cfg.actor_opt_kl_alpha_min)
        ctrl.warmup = cfg.study_warmup
        return ctrl
    if method == "drift_kl" or getattr(cfg, "pool_parity", False):
        from ..drift import DriftKL
        from ..parity import ParitySampler
        if (cfg.ordered_budget or cfg.use_amp or cfg.use_compile or cfg.aiogd_enabled
                or cfg.enable_direction_alignment or cfg.enable_cvar_actor_q
                or cfg.actor_bc_alpha or cfg.dgas_signal != "off"
                or not cfg.enable_fresh_stale_mixing
                or (cfg.pool_parity and method != "kl")):
            raise ValueError("Expected an isolated FP32 A+C experiment")
        cls = ParitySampler if cfg.pool_parity else DriftKL
        ctrl = cls(kl_threshold=cfg.actor_opt_kl_threshold, max_tries=cfg.actor_opt_kl_max_tries,
                   shrink=cfg.actor_opt_kl_shrink, alpha_min=cfg.actor_opt_kl_alpha_min)
        ctrl.warmup = cfg.study_warmup
        return ctrl
    if method == "pool_kl":
        from ..study import PoolKL
        if cfg.ordered_budget or cfg.use_amp or cfg.use_compile:
            raise ValueError("pool_kl requires the isolated FP32 arm")
        return PoolKL(kl_threshold=cfg.actor_opt_kl_threshold,
                      max_tries=cfg.actor_opt_kl_max_tries)
    if method == "kl":
        from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion

        direction_gate = None
        if bool(getattr(cfg, "enable_direction_alignment", False)):
            from flash_rl.agents.flashSAC.actor_opt.direction_alignment import (
                DirectionAlignmentGate,
            )

            direction_gate = DirectionAlignmentGate(
                beta=float(getattr(cfg, "dir_beta", 0.7)),
                eta_min=float(getattr(cfg, "dir_min_scale", 0.5)),
                kappa=float(getattr(cfg, "dir_sharpness", 3.0)),
            )
        return KLTrustRegion(
            kl_threshold=float(getattr(cfg, "actor_opt_kl_threshold", 0.05)),
            max_tries=int(getattr(cfg, "actor_opt_kl_max_tries", 4)),
            shrink=float(getattr(cfg, "actor_opt_kl_shrink", 0.5)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_alpha_min", 0.125)),
            direction_gate=direction_gate,
        )
    if method == "natr":
        from flash_rl.agents.flashSAC.actor_opt.natr import NoiseAwareTrustRegion

        return NoiseAwareTrustRegion(
            ema_decay=float(getattr(cfg, "actor_opt_natr_ema_decay", 0.05)),
            cos_min=float(getattr(cfg, "actor_opt_natr_cos_min", 0.1)),
            z_max=float(getattr(cfg, "actor_opt_natr_z_max", 2.0)),
            alpha_min=float(getattr(cfg, "actor_opt_natr_alpha_min", 0.1)),
            shrink=float(getattr(cfg, "actor_opt_natr_shrink", 0.5)),
            recover=float(getattr(cfg, "actor_opt_natr_recover", 1.1)),
            warmup_updates=int(getattr(cfg, "actor_opt_natr_warmup_updates", 100)),
            norm_floor=float(getattr(cfg, "actor_opt_natr_norm_floor", 1e-8)),
        )
    if method in ("kl_adaptive", "kl_adapt"):
        from flash_rl.agents.flashSAC.actor_opt.kl_adaptive import KLAdaptive

        return KLAdaptive(
            **_delta_kwargs(cfg, "actor_opt_kl_adapt"),
            max_tries=int(getattr(cfg, "actor_opt_kl_adapt_max_tries", getattr(cfg, "actor_opt_kl_max_tries", 4))),
            shrink=float(getattr(cfg, "actor_opt_kl_adapt_shrink", getattr(cfg, "actor_opt_kl_shrink", 0.5))),
            alpha_min=float(getattr(cfg, "actor_opt_kl_adapt_alpha_min", getattr(cfg, "actor_opt_kl_alpha_min", 0.125))),
        )
    if method == "kl_backtrack":
        from flash_rl.agents.flashSAC.actor_opt.kl_backtrack import KLBacktrack

        return KLBacktrack(
            kl_threshold=float(getattr(cfg, "actor_opt_kl_backtrack_threshold", getattr(cfg, "actor_opt_kl_threshold", 0.05))),
            max_tries=int(getattr(cfg, "actor_opt_kl_backtrack_max_tries", getattr(cfg, "actor_opt_kl_max_tries", 4))),
            shrink=float(getattr(cfg, "actor_opt_kl_backtrack_shrink", getattr(cfg, "actor_opt_kl_shrink", 0.5))),
            alpha_min=float(getattr(cfg, "actor_opt_kl_backtrack_alpha_min", getattr(cfg, "actor_opt_kl_alpha_min", 0.125))),
        )
    if method == "kl_robust":
        from flash_rl.agents.flashSAC.actor_opt.kl_robust import KLRobust

        return KLRobust(
            kl_threshold=float(getattr(cfg, "actor_opt_kl_robust_threshold", getattr(cfg, "actor_opt_kl_threshold", 0.05))),
            robust_c=float(getattr(cfg, "actor_opt_kl_robust_c", 1.0)),
            also_p95_gate=bool(getattr(cfg, "actor_opt_kl_robust_p95_gate", True)),
            p95_mult=float(getattr(cfg, "actor_opt_kl_robust_p95_mult", 3.0)),
            max_tries=int(getattr(cfg, "actor_opt_kl_robust_max_tries", getattr(cfg, "actor_opt_kl_max_tries", 4))),
            shrink=float(getattr(cfg, "actor_opt_kl_robust_shrink", getattr(cfg, "actor_opt_kl_shrink", 0.5))),
            alpha_min=float(getattr(cfg, "actor_opt_kl_robust_alpha_min", getattr(cfg, "actor_opt_kl_alpha_min", 0.125))),
            on_fail=str(getattr(cfg, "actor_opt_kl_robust_on_fail", "keep_min_alpha")),
        )
    if method == "kl_hybrid":
        from flash_rl.agents.flashSAC.actor_opt.kl_hybrid import KLHybrid

        return KLHybrid(
            **_delta_kwargs(cfg, "actor_opt_kl_hybrid"),
            max_tries=int(getattr(cfg, "actor_opt_kl_hybrid_max_tries", getattr(cfg, "actor_opt_kl_max_tries", 4))),
            shrink=float(getattr(cfg, "actor_opt_kl_hybrid_shrink", getattr(cfg, "actor_opt_kl_shrink", 0.5))),
            alpha_min=float(getattr(cfg, "actor_opt_kl_hybrid_alpha_min", getattr(cfg, "actor_opt_kl_alpha_min", 0.125))),
        )
    if method in ("kl_calibrated", "kl_calib"):
        from flash_rl.agents.flashSAC.actor_opt.kl_calibrated import KLCalibrated

        return KLCalibrated(
            lam=float(getattr(cfg, "actor_opt_kl_calib_lam", 5.0)),
            delta_min=float(getattr(cfg, "actor_opt_kl_calib_delta_min", 0.025)),
            delta_max=float(getattr(cfg, "actor_opt_kl_calib_delta_max", 0.08)),
            ema_decay=float(getattr(cfg, "actor_opt_kl_calib_ema_decay", 0.02)),
            ema_init=float(getattr(cfg, "actor_opt_kl_calib_ema_init", 0.01)),
            local_kl_max=float(getattr(cfg, "actor_opt_kl_calib_local_kl_max", 1.0)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_calib_alpha_min", 1.0 / 256.0)),
            violate_skip=float(getattr(cfg, "actor_opt_kl_calib_violate_skip", 4.0)),
        )
    if method in ("kl_a", "scheme_a"):
        from flash_rl.agents.flashSAC.actor_opt.kl_abc import KLSchemeA

        return KLSchemeA(
            delta=float(getattr(cfg, "actor_opt_kl_a_delta", 0.05)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_a_alpha_min", 0.05)),
            alpha_min_early=float(getattr(cfg, "actor_opt_kl_a_alpha_min_early", 0.1)),
            early_fraction=float(getattr(cfg, "actor_opt_kl_a_early_fraction", 0.05)),
            keep_fraction=float(getattr(cfg, "actor_opt_kl_a_keep_fraction", 0.90)),
            over_ratio=float(getattr(cfg, "actor_opt_kl_a_over_ratio", 1.5)),
            max_halves=int(getattr(cfg, "actor_opt_kl_a_max_halves", 2)),
            eps=float(getattr(cfg, "actor_opt_kl_a_eps", 1e-8)),
            horizon=int(getattr(cfg, "actor_opt_kl_a_horizon", 1_000_000)),
        )
    if method in ("kl_b", "scheme_b"):
        from flash_rl.agents.flashSAC.actor_opt.kl_abc import KLSchemeB

        return KLSchemeB(
            delta_start=float(getattr(cfg, "actor_opt_kl_b_delta_start", 0.12)),
            delta_end=float(getattr(cfg, "actor_opt_kl_b_delta_end", 0.02)),
            ema_keep=float(getattr(cfg, "actor_opt_kl_b_ema_keep", 0.98)),
            ema_scale=float(getattr(cfg, "actor_opt_kl_b_ema_scale", 2.5)),
            corridor_low=float(getattr(cfg, "actor_opt_kl_b_corridor_low", 0.5)),
            corridor_high=float(getattr(cfg, "actor_opt_kl_b_corridor_high", 2.0)),
            horizon=int(getattr(cfg, "actor_opt_kl_b_horizon", 1_000_000)),
            max_tries=int(getattr(cfg, "actor_opt_kl_b_max_tries", 4)),
            shrink=float(getattr(cfg, "actor_opt_kl_b_shrink", 0.5)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_b_alpha_min", 0.125)),
        )
    if method in ("kl_c", "scheme_c"):
        from flash_rl.agents.flashSAC.actor_opt.kl_abc import KLSchemeC

        return KLSchemeC(
            eta=float(getattr(cfg, "actor_opt_kl_c_eta", 0.05)),
            kl_threshold=float(getattr(cfg, "actor_opt_kl_c_threshold", 0.05)),
            max_tries=int(getattr(cfg, "actor_opt_kl_c_max_tries", 4)),
            shrink=float(getattr(cfg, "actor_opt_kl_c_shrink", 0.5)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_c_alpha_min", 0.125)),
        )
    if method == "kl_split":
        from flash_rl.agents.flashSAC.actor_opt.kl_surgical import KLSplit

        return KLSplit()
    if method == "kl_delta08":
        from flash_rl.agents.flashSAC.actor_opt.kl_surgical import KLDelta08

        return KLDelta08()
    if method == "kl_rev":
        from flash_rl.agents.flashSAC.actor_opt.kl_surgical import KLReverse

        return KLReverse()
    if method == "kl_fisher_anneal":
        from flash_rl.agents.flashSAC.actor_opt.kl_fisher_exp import KLFisherAnneal

        return KLFisherAnneal(use_jacobian=False, use_corridor=False)
    if method == "kl_fisher_anneal_jac":
        from flash_rl.agents.flashSAC.actor_opt.kl_fisher_exp import KLFisherAnneal

        return KLFisherAnneal(use_jacobian=True, use_corridor=False)
    if method == "kl_fisher_corridor":
        from flash_rl.agents.flashSAC.actor_opt.kl_fisher_exp import KLFisherAnneal

        return KLFisherAnneal(use_jacobian=False, use_corridor=True)
    if method in ("kl_optimal", "kl_opt"):
        from flash_rl.agents.flashSAC.actor_opt.kl_optimal import KLOptimal

        return KLOptimal(
            kl_threshold=float(getattr(cfg, "actor_opt_kl_opt_threshold", getattr(cfg, "actor_opt_kl_threshold", 0.05))),
            alpha_floor=float(getattr(cfg, "actor_opt_kl_opt_alpha_floor", 1e-6)),
            max_evals=int(getattr(cfg, "actor_opt_kl_opt_max_evals", 8)),
        )
    raise ValueError(
        f"Unknown actor_opt_method={method!r}. "
        f"Allowed: none, agc, ass, kl, natr, kl_adaptive, kl_backtrack, kl_robust, kl_hybrid, kl_calibrated, kl_a, kl_b, kl_c, kl_split, kl_delta08, kl_rev, kl_fisher_anneal, kl_fisher_anneal_jac, kl_fisher_corridor, kl_optimal."
    )
