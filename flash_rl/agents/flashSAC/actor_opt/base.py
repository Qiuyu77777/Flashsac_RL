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
    if method == "kl":
        from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion

        return KLTrustRegion(
            kl_threshold=float(getattr(cfg, "actor_opt_kl_threshold", 0.05)),
            max_tries=int(getattr(cfg, "actor_opt_kl_max_tries", 4)),
            shrink=float(getattr(cfg, "actor_opt_kl_shrink", 0.5)),
            alpha_min=float(getattr(cfg, "actor_opt_kl_alpha_min", 0.125)),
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
    raise ValueError(
        f"Unknown actor_opt_method={method!r}. "
        f"Allowed: none, agc, ass, kl, natr, kl_adaptive, kl_backtrack, kl_robust, kl_hybrid."
    )
