"""Optimal KL step: solve the closed-form path for the largest α with K(α)≤δ.

The actor loss is unchanged. δ stays fixed. The path in pre-tanh space is

    μ(α) = μ + α Δμ
    σ(α) = σ exp(α u)

    K(α) = E[ 1/2 Σ_d ( -2α u_d + exp(2α u_d) + α² (Δμ_d)²/σ_d² - 1 ) ]

K(0)=0 and K(1) is the full-step KL. Pure mean shift gives K(α)=α² K(1), so
sqrt(δ/K(1)) is the special case of this solve. The solved α is only a
proposal: the step is kept only after the closed-form KL is measured on the
real network. The floor is low enough that a full-step KL of order 1e5 can
still land inside δ=0.05. If every measured try is over budget, the smallest
tried step is kept. The update is not discarded.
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
from flash_rl.agents.flashSAC.actor_opt.kl_calibrated import interpolated_kl
from flash_rl.agents.flashSAC.actor_opt.kl_core import pre_tanh_gaussian_kl_mean
from flash_rl.agents.utils.network import Network


def solve_path_alpha(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    delta: float,
    *,
    iters: int = 48,
) -> float:
    """Largest α in [0, 1] with path KL K(α) ≤ δ. Proposal only."""
    k_full = float(interpolated_kl(mean_old, std_old, mean_full, std_full, 1.0).item())
    if math.isfinite(k_full) and k_full <= delta:
        return 1.0
    lo = 0.0
    hi = 1.0
    best = 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        k_mid = float(interpolated_kl(mean_old, std_old, mean_full, std_full, mid).item())
        if math.isfinite(k_mid) and k_mid <= delta:
            best = mid
            lo = mid
        else:
            hi = mid
    return float(best)


class KLOptimal:
    """Fixed-radius KL. α is the measured step closest to the path solution."""

    method_name = "kl_optimal"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        kl_threshold: float = 0.05,
        alpha_floor: float = 1e-6,
        max_evals: int = 8,
    ):
        self.kl_threshold = float(kl_threshold)
        self.alpha_floor = float(alpha_floor)
        self.max_evals = int(max_evals)
        self.n_updates = 0
        self.n_projected = 0
        self.n_over_budget = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLOptimal missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 10.0,
            "actor_opt/kl_threshold": float(self.kl_threshold),
        }

    def _apply_alpha(self, actor, param_snap, opt_snap, nominal_lrs, alpha: float):
        restore_params(actor, param_snap)
        restore_optimizer(actor.optimizer, opt_snap)
        set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
        actor.optimizer.step()
        mean_new, std_new = get_actor_mean_std(actor, self._obs)
        kl = pre_tanh_gaussian_kl_mean(mean_new, std_new, self._old_mean, self._old_std)
        return kl

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLOptimal missing snapshot")

        delta = float(self.kl_threshold)
        param_snap = snapshot_params(actor)
        opt_snap = snapshot_optimizer(actor.optimizer)
        nominal_lrs = get_param_group_lrs(actor.optimizer)

        kl_full = self._apply_alpha(actor, param_snap, opt_snap, nominal_lrs, 1.0)
        mean_full, std_full = get_actor_mean_std(actor, self._obs)
        evals = 1
        alpha = 1.0
        kl_now = kl_full
        proposal = 1.0
        accepted = math.isfinite(kl_full) and 0.0 <= kl_full <= delta

        if not accepted and math.isfinite(kl_full) and kl_full > delta:
            proposal = solve_path_alpha(
                self._old_mean, self._old_std, mean_full, std_full, delta
            )
            alpha = min(1.0, max(self.alpha_floor, proposal))
            while evals < self.max_evals:
                kl_now = self._apply_alpha(actor, param_snap, opt_snap, nominal_lrs, alpha)
                evals += 1
                if math.isfinite(kl_now) and 0.0 <= kl_now <= delta:
                    accepted = True
                    break
                if alpha <= self.alpha_floor * (1.0 + 1e-6):
                    break
                if math.isfinite(kl_now) and kl_now > delta:
                    scaled = alpha * math.sqrt(delta / kl_now)
                    nxt = max(self.alpha_floor, min(alpha * 0.5, scaled))
                    if nxt >= alpha * (1.0 - 1e-6):
                        nxt = max(self.alpha_floor, alpha * 0.5)
                    alpha = nxt
                else:
                    alpha = max(self.alpha_floor, alpha * 0.5)

        if not math.isfinite(kl_now):
            restore_params(actor, param_snap)
            restore_optimizer(actor.optimizer, opt_snap)
            alpha = 0.0
            kl_now = 0.0
            self.n_over_budget += 1
        elif not accepted:
            # The last applied step stays. Restoring a finite step would freeze the actor.
            self.n_over_budget += 1
        elif alpha < 1.0 - 1e-12:
            self.n_projected += 1

        set_param_group_lrs(actor.optimizer, nominal_lrs)
        self.n_updates += 1
        info = {
            "actor_opt/kl": float(kl_now) if math.isfinite(kl_now) else -1.0,
            "actor_opt/kl_full": float(kl_full) if math.isfinite(kl_full) else -1.0,
            "actor_opt/alpha": float(alpha),
            "actor_opt/alpha_proposal": float(proposal),
            "actor_opt/kl_tries": float(evals),
            "actor_opt/kl_triggered": 0.0 if accepted and alpha > 1.0 - 1e-12 else 1.0,
            "actor_opt/kl_under_budget": 1.0 if accepted else 0.0,
            "actor_opt/kl_skipped": 0.0,
            "actor_opt/delta": float(delta),
            "actor_opt/project_rate": float(self.n_projected) / max(1, self.n_updates),
            "actor_opt/over_budget_rate": float(self.n_over_budget) / max(1, self.n_updates),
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
            "n_over_budget": self.n_over_budget,
            "kl_threshold": self.kl_threshold,
            "alpha_floor": self.alpha_floor,
            "max_evals": self.max_evals,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_projected = int(state.get("n_projected", 0))
        self.n_over_budget = int(state.get("n_over_budget", 0))
        self.kl_threshold = float(state.get("kl_threshold", self.kl_threshold))
        self.alpha_floor = float(state.get("alpha_floor", self.alpha_floor))
        self.max_evals = int(state.get("max_evals", self.max_evals))
