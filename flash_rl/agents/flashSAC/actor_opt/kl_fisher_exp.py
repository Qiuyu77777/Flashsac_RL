"""Three ablation runs. Schemes A, B and C are not modified.

1. kl_fisher_anneal: bottom-90% KL, Fisher step, cosine radius, one halving, never α=0.
2. kl_fisher_anneal_jac: the same, with the tanh Jacobian weight on KL and g_F.
3. kl_fisher_corridor: experiment 1, with the cosine radius replaced by the corridor.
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
from flash_rl.agents.flashSAC.actor_opt.kl_abc import (
    bottom_fraction_mean,
    corridor_delta,
    fisher_quadratic,
    per_state_fisher,
)
from flash_rl.agents.flashSAC.actor_opt.kl_core import pre_tanh_gaussian_kl_vector
from flash_rl.agents.utils.network import Network


def cosine_delta(progress: float) -> float:
    """δ_t = 0.02 + 0.05 (1 + cos(π p)). Equals 0.12 at the start and 0.02 at the end."""
    p = min(1.0, max(0.0, float(progress)))
    return 0.02 + 0.05 * (1.0 + math.cos(math.pi * p))


def propose_alpha(g_f: float, delta: float, alpha_min: float, eps: float = 1e-8) -> float:
    raw = fisher_quadratic(g_f, delta, eps)
    if not math.isfinite(raw):
        return float(alpha_min)
    return float(min(1.0, max(alpha_min, raw)))


def needs_one_halving(kl_star: float, delta: float, alpha_star: float, alpha_min: float) -> bool:
    return bool(
        math.isfinite(kl_star) and kl_star > 1.5 * delta and alpha_star > alpha_min
    )


def weighted_fisher(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    *,
    eta: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    w = (1.0 - torch.tanh(mean_old).pow(2)).pow(2) + float(eta)
    var = std_old.pow(2).clamp_min(eps)
    dmu = (mean_full - mean_old).pow(2) / var
    dlog = torch.log(std_full.clamp_min(eps)) - torch.log(std_old.clamp_min(eps))
    return (w * (dmu + 2.0 * dlog.pow(2))).sum(dim=-1)


def weighted_kl(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eta: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    w = (1.0 - torch.tanh(mean_old).pow(2)).pow(2) + float(eta)
    var_new = std_new.pow(2)
    var_old = std_old.pow(2).clamp_min(eps)
    term = (
        2.0 * (torch.log(std_old.clamp_min(eps)) - torch.log(std_new.clamp_min(eps)))
        + (var_new + (mean_new - mean_old).pow(2)) / var_old
        - 1.0
    )
    return 0.5 * (w * term).sum(dim=-1)


class KLFisherAnneal:
    method_name = "kl_fisher_anneal"
    owns_optimizer_step = True

    def __init__(self, *, use_jacobian: bool = False, use_corridor: bool = False):
        self.use_jacobian = bool(use_jacobian)
        self.use_corridor = bool(use_corridor)
        if use_jacobian:
            self.method_name = "kl_fisher_anneal_jac"
        elif use_corridor:
            self.method_name = "kl_fisher_corridor"
        self.horizon = 1_000_000
        self.eps = 1e-8
        self.eta = 0.05
        self.keep = 0.90
        self.env_step = 0
        self.n_updates = 0
        self.n_triggered = 0
        self.alpha_sum = 0.0
        # Corridor starts on δ_base: sqrt(δ_start · 2.5 · K̂) = δ_start.
        self.k_hat = 0.12 / 2.5
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_progress(self, env_step: int) -> None:
        self.env_step = max(0, int(env_step))

    def _progress(self) -> float:
        return min(1.0, self.env_step / self.horizon)

    def _alpha_min(self) -> float:
        if self.env_step < 0.05 * self.horizon:
            return 0.1
        return 0.05

    def _delta(self) -> float:
        p = self._progress()
        if not self.use_corridor:
            return cosine_delta(p)
        return corridor_delta(p, self.k_hat)

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLFisherAnneal missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {"actor_opt/method": 14.0, "actor_opt/kl_threshold": float(self._delta())}

    def _apply(self, actor, param_snap, opt_snap, nominal_lrs, alpha: float):
        restore_params(actor, param_snap)
        restore_optimizer(actor.optimizer, opt_snap)
        set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
        actor.optimizer.step()
        return get_actor_mean_std(actor, self._obs)

    def _kl_and_g(self, mean_new, std_new):
        if self.use_jacobian:
            kl = weighted_kl(mean_new, std_new, self._old_mean, self._old_std, eta=self.eta, eps=self.eps)
            g = weighted_fisher(self._old_mean, self._old_std, mean_new, std_new, eta=self.eta, eps=self.eps)
        else:
            kl = pre_tanh_gaussian_kl_vector(mean_new, std_new, self._old_mean, self._old_std, eps=self.eps)
            g = per_state_fisher(self._old_mean, self._old_std, mean_new, std_new, eps=self.eps)
        finite = kl[torch.isfinite(kl)]
        kl_raw = float(finite.mean().item()) if finite.numel() else float("nan")
        return kl_raw, bottom_fraction_mean(kl, self.keep), bottom_fraction_mean(g, self.keep)

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLFisherAnneal missing snapshot")

        delta = self._delta()
        floor = self._alpha_min()
        param_snap = snapshot_params(actor)
        opt_snap = snapshot_optimizer(actor.optimizer)
        nominal_lrs = get_param_group_lrs(actor.optimizer)

        mean_full, std_full = self._apply(actor, param_snap, opt_snap, nominal_lrs, 1.0)
        kl_raw, kl_before, g_f = self._kl_and_g(mean_full, std_full)
        triggered = not (math.isfinite(kl_before) and kl_before <= delta)
        halves = 0
        alpha_star = 1.0
        if not triggered:
            alpha = 1.0
            kl_after = kl_before
        else:
            alpha_star = propose_alpha(g_f, delta, floor, self.eps)
            if alpha_star < 1.0 - 1e-8:
                mean_new, std_new = self._apply(actor, param_snap, opt_snap, nominal_lrs, alpha_star)
                _, kl_star, _ = self._kl_and_g(mean_new, std_new)
            else:
                kl_star = kl_before
            alpha = alpha_star
            kl_after = kl_star
            if needs_one_halving(kl_star, delta, alpha_star, floor):
                alpha = max(0.5 * alpha_star, floor)
                halves = 1
                mean_new, std_new = self._apply(actor, param_snap, opt_snap, nominal_lrs, alpha)
                _, kl_after, _ = self._kl_and_g(mean_new, std_new)

        if self.use_corridor and math.isfinite(kl_after) and kl_after >= 0.0:
            self.k_hat = 0.98 * self.k_hat + 0.02 * float(kl_after)
        if triggered:
            self.n_triggered += 1
        self.n_updates += 1
        self.alpha_sum += float(alpha)
        if not math.isfinite(kl_after):
            kl_after = -1.0
        if not math.isfinite(kl_raw):
            kl_raw = -1.0
        if not math.isfinite(kl_before):
            kl_before = -1.0

        set_param_group_lrs(actor.optimizer, nominal_lrs)
        info = {
            "actor_opt/kl": float(kl_after),
            "actor_opt/alpha": float(alpha),
            "actor_opt/delta": float(delta),
            "actor_opt/kl_raw": float(kl_raw),
            "actor_opt/kl_eff": float(kl_after),
            "actor_opt/delta_t": float(delta),
            "actor_opt/kl_delta": float(delta),
            "actor_opt/alpha_step": float(alpha),
            "actor_opt/alpha_mean": float(self.alpha_sum / self.n_updates),
            "actor_opt/kl_eff_before": float(kl_before),
            "actor_opt/kl_eff_after": float(kl_after),
            "actor_opt/trigger_rate": float(self.n_triggered) / self.n_updates,
            "actor_opt/kl_triggered": 1.0 if triggered else 0.0,
            "actor_opt/kl_halves": float(halves),
            "actor_opt/kl_skipped": 0.0,
            "actor_opt/alpha_min": float(floor),
            "actor_opt/extra_forwards": float(
                1 + (1 if triggered and alpha_star < 1.0 - 1e-8 else 0) + halves
            ),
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
            "env_step": self.env_step,
            "n_updates": self.n_updates,
            "n_triggered": self.n_triggered,
            "alpha_sum": self.alpha_sum,
            "k_hat": self.k_hat,
            "use_jacobian": self.use_jacobian,
            "use_corridor": self.use_corridor,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.env_step = int(state.get("env_step", 0))
        self.n_updates = int(state.get("n_updates", 0))
        self.n_triggered = int(state.get("n_triggered", 0))
        self.alpha_sum = float(state.get("alpha_sum", 0.0))
        self.k_hat = float(state.get("k_hat", self.k_hat))
