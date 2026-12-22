"""Shared KL line-search primitives for original KL and improvement variants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import torch

from flash_rl.agents.flashSAC.actor_opt.common import (
    get_actor_mean_std,
    get_param_group_lrs,
    restore_optimizer,
    restore_params,
    set_param_group_lrs,
    snapshot_optimizer,
    snapshot_params,
)
from flash_rl.agents.utils.network import Network


def pre_tanh_gaussian_kl_vector(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-state KL(π_new || π_old); shape [B]."""
    var_new = std_new.pow(2)
    var_old = std_old.pow(2).clamp_min(eps)
    term = (
        2.0 * (torch.log(std_old.clamp_min(eps)) - torch.log(std_new.clamp_min(eps)))
        + (var_new + (mean_new - mean_old).pow(2)) / var_old
        - 1.0
    )
    return 0.5 * term.sum(dim=-1)


def pre_tanh_gaussian_kl_mean(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> float:
    v = pre_tanh_gaussian_kl_vector(mean_new, std_new, mean_old, std_old, eps=eps)
    return float(v.mean().item())


@dataclass
class KLStats:
    mean: float
    std: float
    p90: float
    p95: float
    max: float
    robust: float
    n: int

    def as_log_dict(self, prefix: str = "actor_opt/") -> dict[str, float]:
        return {
            f"{prefix}kl_mean": self.mean,
            f"{prefix}kl_std": self.std,
            f"{prefix}kl_p90": self.p90,
            f"{prefix}kl_p95": self.p95,
            f"{prefix}kl_max": self.max,
            f"{prefix}kl_robust": self.robust,
        }


def compute_kl_stats(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    robust_c: float = 1.0,
    eps: float = 1e-8,
    kl_vector_fn=None,
) -> KLStats:
    fn = pre_tanh_gaussian_kl_vector if kl_vector_fn is None else kl_vector_fn
    v = fn(mean_new, std_new, mean_old, std_old, eps=eps)
    if not torch.isfinite(v).all():
        return KLStats(
            mean=float("nan"),
            std=float("nan"),
            p90=float("nan"),
            p95=float("nan"),
            max=float("nan"),
            robust=float("nan"),
            n=int(v.numel()),
        )
    mean = float(v.mean().item())
    std = float(v.std(unbiased=False).item()) if v.numel() > 1 else 0.0
    # quantiles
    q = torch.quantile(v.float(), torch.tensor([0.90, 0.95], device=v.device))
    p90 = float(q[0].item())
    p95 = float(q[1].item())
    mx = float(v.max().item())
    b = max(1, int(v.numel()))
    robust = mean + float(robust_c) * std / (b ** 0.5)
    return KLStats(mean=mean, std=std, p90=p90, p95=p95, max=mx, robust=robust, n=b)


@dataclass
class KLSearchResult:
    accepted: bool
    skipped: bool
    alpha: float
    tries: int
    trial_kls: list[float] = field(default_factory=list)
    accepted_kl: float = 0.0
    constraint_metric: float = 0.0
    stats: Optional[KLStats] = None
    extra_forwards: int = 0


def run_kl_line_search(
    actor: Network,
    *,
    obs: torch.Tensor,
    old_mean: torch.Tensor,
    old_std: torch.Tensor,
    threshold: float,
    max_tries: int = 4,
    shrink: float = 0.5,
    alpha_min: float = 0.125,
    on_fail: Literal["keep_min_alpha", "skip"] = "keep_min_alpha",
    metric: Literal["mean", "robust"] = "mean",
    robust_c: float = 1.0,
    also_p95_gate: bool = False,
    p95_mult: float = 3.0,
    kl_vector_fn=None,
) -> KLSearchResult:
    """Adam-safe LR backtracking under a KL budget.

    on_fail:
      keep_min_alpha — original KL behavior (retain last try)
      skip — restore params+Adam and apply no update
    """
    assert actor.optimizer is not None
    param_snap = snapshot_params(actor)
    opt_snap = snapshot_optimizer(actor.optimizer)
    nominal_lrs = get_param_group_lrs(actor.optimizer)

    alpha = 1.0
    tries = 0
    trial_kls: list[float] = []
    last_stats: Optional[KLStats] = None
    last_metric = float("nan")
    accepted = False
    extra_fwd = 0

    def _metric_ok(stats: KLStats) -> bool:
        if not (stats.mean == stats.mean):
            return False
        m = stats.robust if metric == "robust" else stats.mean
        if m > threshold:
            return False
        if also_p95_gate and stats.p95 > threshold * p95_mult:
            return False
        return True

    for try_i in range(max_tries):
        tries += 1
        if try_i > 0:
            restore_params(actor, param_snap)
            restore_optimizer(actor.optimizer, opt_snap)
            alpha = max(alpha_min, alpha * shrink)

        set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
        actor.optimizer.step()

        mean_new, std_new = get_actor_mean_std(actor, obs)
        extra_fwd += 1
        stats = compute_kl_stats(
            mean_new, std_new, old_mean, old_std, robust_c=robust_c, kl_vector_fn=kl_vector_fn
        )
        last_stats = stats
        last_metric = stats.robust if metric == "robust" else stats.mean
        trial_kls.append(float(last_metric) if last_metric == last_metric else float("nan"))

        if _metric_ok(stats):
            accepted = True
            break
        if alpha <= alpha_min + 1e-12:
            break

    skipped = False
    if not accepted:
        if on_fail == "skip":
            restore_params(actor, param_snap)
            restore_optimizer(actor.optimizer, opt_snap)
            skipped = True
            alpha = 0.0
            # recompute KL at restored (≈0)
            mean_new, std_new = get_actor_mean_std(actor, obs)
            extra_fwd += 1
            last_stats = compute_kl_stats(
                mean_new, std_new, old_mean, old_std, robust_c=robust_c, kl_vector_fn=kl_vector_fn
            )
            last_metric = 0.0
        # else keep_min_alpha: leave last applied step

    set_param_group_lrs(actor.optimizer, nominal_lrs)

    accepted_kl = float(last_metric) if last_metric == last_metric else -1.0
    return KLSearchResult(
        accepted=accepted,
        skipped=skipped,
        alpha=float(alpha),
        tries=tries,
        trial_kls=trial_kls,
        accepted_kl=accepted_kl,
        constraint_metric=accepted_kl,
        stats=last_stats,
        extra_forwards=extra_fwd,
    )


class DeltaController:
    """EMA + hysteresis adaptive KL radius."""

    def __init__(
        self,
        *,
        delta_init: float = 0.05,
        delta_min: float = 0.005,
        delta_max: float = 0.2,
        ema_decay: float = 0.05,
        low_ratio: float = 0.3,
        high_ratio: float = 0.9,
        expand: float = 1.05,
        contract: float = 0.95,
        max_rel_change: float = 0.1,
        hysteresis: int = 3,
    ):
        self.delta = float(delta_init)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.ema_decay = float(ema_decay)
        self.low_ratio = float(low_ratio)
        self.high_ratio = float(high_ratio)
        self.expand = float(expand)
        self.contract = float(contract)
        self.max_rel_change = float(max_rel_change)
        self.hysteresis = int(hysteresis)

        self.kl_ema: float = float(delta_init) * 0.5
        self._ema_init = False
        self._under_streak = 0
        self._over_streak = 0
        self.n_expand = 0
        self.n_contract = 0

    def observe(self, accepted_kl: float, *, was_constrained: bool) -> float:
        """Update delta from accepted KL; return new delta for next update."""
        if accepted_kl != accepted_kl or accepted_kl < 0:
            return self.delta

        if not self._ema_init:
            self.kl_ema = accepted_kl
            self._ema_init = True
        else:
            b = self.ema_decay
            self.kl_ema = (1.0 - b) * self.kl_ema + b * accepted_kl

        ratio = accepted_kl / max(self.delta, 1e-12)
        if was_constrained or ratio >= self.high_ratio:
            self._over_streak += 1
            self._under_streak = 0
        elif ratio <= self.low_ratio:
            self._under_streak += 1
            self._over_streak = 0
        else:
            self._under_streak = 0
            self._over_streak = 0

        target = self.delta
        if self._over_streak >= self.hysteresis:
            target = self.delta * self.contract
            self._over_streak = 0
            self.n_contract += 1
        elif self._under_streak >= self.hysteresis:
            target = self.delta * self.expand
            self._under_streak = 0
            self.n_expand += 1

        # limit relative change
        lo = self.delta * (1.0 - self.max_rel_change)
        hi = self.delta * (1.0 + self.max_rel_change)
        target = min(max(target, lo), hi)
        target = min(max(target, self.delta_min), self.delta_max)
        self.delta = float(target)
        return self.delta

    def state_dict(self) -> dict:
        return {
            "delta": self.delta,
            "kl_ema": self.kl_ema,
            "ema_init": self._ema_init,
            "under_streak": self._under_streak,
            "over_streak": self._over_streak,
            "n_expand": self.n_expand,
            "n_contract": self.n_contract,
        }

    def load_state_dict(self, state: dict) -> None:
        self.delta = float(state.get("delta", self.delta))
        self.kl_ema = float(state.get("kl_ema", self.kl_ema))
        self._ema_init = bool(state.get("ema_init", False))
        self._under_streak = int(state.get("under_streak", 0))
        self._over_streak = int(state.get("over_streak", 0))
        self.n_expand = int(state.get("n_expand", 0))
        self.n_contract = int(state.get("n_contract", 0))
