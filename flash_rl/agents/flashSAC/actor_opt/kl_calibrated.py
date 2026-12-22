"""KL-Calibrated actor step: exact pre-tanh KL constraint, scale-free radius.

SAC actor loss is unchanged. A step is kept only after the closed-form batch KL
is measured and is ≤ δ. The square-root / Newton value is only a proposal.
"""

from __future__ import annotations

import math
from typing import Any, Optional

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
from flash_rl.agents.flashSAC.actor_opt.kl_core import pre_tanh_gaussian_kl_mean
from flash_rl.agents.utils.network import Network


def interpolated_kl(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """KL along the straight path in (μ, log σ) from old to the full step.

    Returns a 0-dim tensor. At α=0 this is 0. At α=1 it matches
    pre_tanh_gaussian_kl on the endpoints. It is the network path only when
    (μ, log σ) move linearly in the step-size; the caller must remeasure.
    """
    var_old = std_old.pow(2).clamp_min(eps)
    u = torch.log(std_full.clamp_min(eps)) - torch.log(std_old.clamp_min(eps))
    dmu2_over_var = (mean_full - mean_old).pow(2) / var_old
    exp_term = torch.exp((2.0 * alpha) * u)
    term = (-2.0 * alpha) * u + exp_term + (alpha ** 2) * dmu2_over_var - 1.0
    return 0.5 * term.sum(dim=-1).mean()


def interpolated_kl_grad(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    var_old = std_old.pow(2).clamp_min(eps)
    u = torch.log(std_full.clamp_min(eps)) - torch.log(std_old.clamp_min(eps))
    dmu2_over_var = (mean_full - mean_old).pow(2) / var_old
    exp_term = torch.exp((2.0 * alpha) * u)
    dterm = (-2.0 * u) + (2.0 * u) * exp_term + (2.0 * alpha) * dmu2_over_var
    return 0.5 * dterm.sum(dim=-1).mean()


def newton_alpha(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    delta: float,
    alpha_min: float,
    *,
    iters: int = 8,
) -> float:
    """Solve interpolated_kl(α)=δ on (alpha_min, 1). Returns a proposal only."""
    alpha = 1.0
    for _ in range(iters):
        g = float(interpolated_kl(mean_old, std_old, mean_full, std_full, alpha).item())
        gp = float(interpolated_kl_grad(mean_old, std_old, mean_full, std_full, alpha).item())
        if not math.isfinite(g):
            break
        if g <= delta:
            return float(min(1.0, max(alpha_min, alpha)))
        if not math.isfinite(gp) or gp <= 1e-12:
            alpha = 0.5 * alpha
        else:
            alpha = alpha - (g - delta) / gp
        if alpha < alpha_min:
            return float(alpha_min)
        if alpha > 1.0:
            alpha = 1.0
    return float(min(1.0, max(alpha_min, alpha)))


class KLCalibrated:
    method_name = "kl_calibrated"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        lam: float = 5.0,
        delta_min: float = 0.025,
        delta_max: float = 0.08,
        ema_decay: float = 0.02,
        ema_init: float = 0.01,
        local_kl_max: float = 1.0,
        alpha_min: float = 1.0 / 256.0,
        max_evals: int = 8,
        violate_skip: float = 4.0,
    ):
        self.lam = float(lam)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.ema_decay = float(ema_decay)
        self.local_kl_max = float(local_kl_max)
        self.alpha_min = float(alpha_min)
        self.max_evals = int(max_evals)
        # Kept for config compatibility. Acceptance does not use a slack multiple.
        self.violate_skip = float(violate_skip)

        self.kl_ema = float(ema_init)
        self.delta = self._delta_from_ema()

        self.n_updates = 0
        self.n_projected = 0
        self.n_skipped = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def _delta_from_ema(self) -> float:
        raw = self.lam * self.kl_ema
        return float(min(self.delta_max, max(self.delta_min, raw)))

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLCalibrated missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 9.0,
            "actor_opt/kl_threshold": float(self.delta),
            "actor_opt/delta": float(self.delta),
        }

    def _apply_alpha(self, actor, param_snap, opt_snap, nominal_lrs, alpha: float):
        restore_params(actor, param_snap)
        restore_optimizer(actor.optimizer, opt_snap)
        set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
        actor.optimizer.step()
        mean_new, std_new = get_actor_mean_std(actor, self._obs)
        kl = pre_tanh_gaussian_kl_mean(mean_new, std_new, self._old_mean, self._old_std)
        return kl, mean_new, std_new

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLCalibrated missing snapshot")

        delta = float(self.delta)
        param_snap = snapshot_params(actor)
        opt_snap = snapshot_optimizer(actor.optimizer)
        nominal_lrs = get_param_group_lrs(actor.optimizer)

        kl_full, mean_full, std_full = self._apply_alpha(
            actor, param_snap, opt_snap, nominal_lrs, 1.0
        )
        evals = 1
        alpha = 1.0
        kl_now = kl_full
        accepted = math.isfinite(kl_full) and kl_full >= 0.0 and kl_full <= delta

        if not accepted:
            if math.isfinite(kl_full) and kl_full > delta:
                proposal = newton_alpha(
                    self._old_mean, self._old_std, mean_full, std_full, delta, self.alpha_min
                )
            else:
                proposal = self.alpha_min
            alpha = min(1.0, max(self.alpha_min, proposal))
            # Exact backtracking: keep a step only when the measured KL is ≤ δ.
            while evals < self.max_evals:
                kl_now, _, _ = self._apply_alpha(actor, param_snap, opt_snap, nominal_lrs, alpha)
                evals += 1
                if math.isfinite(kl_now) and 0.0 <= kl_now <= delta:
                    accepted = True
                    break
                if alpha <= self.alpha_min * (1.0 + 1e-6):
                    break
                if math.isfinite(kl_now) and kl_now > delta:
                    scaled = alpha * math.sqrt(delta / kl_now)
                    nxt = min(alpha * 0.5, max(self.alpha_min, scaled))
                    if nxt >= alpha * (1.0 - 1e-6):
                        nxt = max(self.alpha_min, alpha * 0.5)
                    alpha = nxt
                else:
                    alpha = max(self.alpha_min, alpha * 0.5)

        if not accepted:
            restore_params(actor, param_snap)
            restore_optimizer(actor.optimizer, opt_snap)
            alpha = 0.0
            kl_now = 0.0
            self.n_skipped += 1
        elif alpha < 1.0 - 1e-12:
            self.n_projected += 1

        finite_full = math.isfinite(kl_full) and kl_full > 0.0
        if finite_full and kl_full < self.local_kl_max:
            b = self.ema_decay
            self.kl_ema = (1.0 - b) * self.kl_ema + b * float(kl_full)
            self.delta = self._delta_from_ema()

        set_param_group_lrs(actor.optimizer, nominal_lrs)
        self.n_updates += 1
        info = {
            "actor_opt/kl": float(kl_now),
            "actor_opt/kl_full": float(kl_full) if math.isfinite(kl_full) else -1.0,
            "actor_opt/alpha": float(alpha),
            "actor_opt/kl_tries": float(evals),
            "actor_opt/kl_triggered": 0.0 if accepted and alpha > 1.0 - 1e-12 else 1.0,
            "actor_opt/kl_under_budget": 1.0 if accepted else 0.0,
            "actor_opt/kl_skipped": 0.0 if accepted else 1.0,
            "actor_opt/delta": float(delta),
            "actor_opt/delta_next": float(self.delta),
            "actor_opt/kl_ema": float(self.kl_ema),
            "actor_opt/project_rate": float(self.n_projected) / max(1, self.n_updates),
            "actor_opt/skip_rate": float(self.n_skipped) / max(1, self.n_updates),
            "actor_opt/extra_forwards": float(evals),
        }
        self._obs = None
        self._old_mean = None
        self._old_std = None
        return info

    def after_step(self, actor: Network) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "n_updates": self.n_updates,
            "n_projected": self.n_projected,
            "n_skipped": self.n_skipped,
            "kl_ema": self.kl_ema,
            "delta": self.delta,
            "lam": self.lam,
            "delta_min": self.delta_min,
            "delta_max": self.delta_max,
            "ema_decay": self.ema_decay,
            "alpha_min": self.alpha_min,
            "max_evals": self.max_evals,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_projected = int(state.get("n_projected", 0))
        self.n_skipped = int(state.get("n_skipped", 0))
        self.kl_ema = float(state.get("kl_ema", self.kl_ema))
        self.delta = float(state.get("delta", self.delta))
