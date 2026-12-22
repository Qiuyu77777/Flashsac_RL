"""Three KL schemes. Each one is separate. They are not stacked.

A. Bottom-90% KL, Fisher step, fixed radius, never drop the update.
B. Original line search, radius follows a cosine baseline and the accepted KL.
C. Original line search, KL weighted by the tanh Jacobian.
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
from flash_rl.agents.flashSAC.actor_opt.kl_core import (
    pre_tanh_gaussian_kl_vector,
    run_kl_line_search,
)
from flash_rl.agents.utils.network import Network


def bottom_fraction_mean(values: torch.Tensor, keep: float = 0.90) -> float:
    """Mean of the smallest ``keep`` fraction. Bottom 90% drops the top 10%."""
    v = values.detach().reshape(-1).float()
    v = v[torch.isfinite(v)]
    n = int(v.numel())
    if n == 0:
        return float("nan")
    k = max(1, min(n, int(n * keep)))
    smallest = torch.topk(v, k, largest=False).values
    return float(smallest.mean().item())


def fisher_quadratic(g_f: float, delta: float, eps: float) -> float:
    """α = sqrt(2δ / (g_F+ε)) before the [α_min, 1] clip.

    K(α) ≈ (1/2) α² g_F, so K(α)=δ gives this step.
    """
    g = float(g_f)
    if not math.isfinite(g) or g < 0.0:
        return float("nan")
    return math.sqrt((2.0 * delta) / (g + eps))


def per_state_fisher(
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    mean_full: torch.Tensor,
    std_full: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Σ_d ( (Δμ)²/σ² + 2 (Δlog σ)² ), shape [B]."""
    var = std_old.pow(2).clamp_min(eps)
    dmu = (mean_full - mean_old).pow(2) / var
    dlog = torch.log(std_full.clamp_min(eps)) - torch.log(std_old.clamp_min(eps))
    return (dmu + 2.0 * dlog.pow(2)).sum(dim=-1)


def delta_base(progress: float, delta_start: float, delta_end: float) -> float:
    p = min(1.0, max(0.0, float(progress)))
    return float(delta_end + 0.5 * (delta_start - delta_end) * (1.0 + math.cos(math.pi * p)))


def corridor_delta(
    progress: float,
    k_hat: float,
    *,
    delta_start: float = 0.12,
    delta_end: float = 0.02,
    ema_scale: float = 2.5,
    low: float = 0.5,
    high: float = 2.0,
) -> float:
    """δ_t = clip(sqrt(δ_base · 2.5 · K̂), 0.5 δ_base, 2 δ_base)."""
    base = delta_base(progress, delta_start, delta_end)
    raw = math.sqrt(max(0.0, base * ema_scale * float(k_hat)))
    return float(min(high * base, max(low * base, raw)))


def jacobian_weighted_kl_vector(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eta: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-state KL with w_d = (1-tanh²(μ_d))² + η. Shape [B]."""
    w = (1.0 - torch.tanh(mean_old).pow(2)).pow(2) + float(eta)
    var_new = std_new.pow(2)
    var_old = std_old.pow(2).clamp_min(eps)
    term = (
        2.0 * (torch.log(std_old.clamp_min(eps)) - torch.log(std_new.clamp_min(eps)))
        + (var_new + (mean_new - mean_old).pow(2)) / var_old
        - 1.0
    )
    return 0.5 * (w * term).sum(dim=-1)


class KLSchemeA:
    """Scheme A. Fixed δ. Robust KL. One Fisher step, then at most two halvings."""

    method_name = "kl_a"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        delta: float = 0.05,
        alpha_min: float = 0.05,
        alpha_min_early: float = 0.1,
        early_fraction: float = 0.05,
        keep_fraction: float = 0.90,
        over_ratio: float = 1.5,
        max_halves: int = 2,
        eps: float = 1e-8,
        horizon: int = 1_000_000,
    ):
        self.delta = float(delta)
        self.alpha_min = float(alpha_min)
        self.alpha_min_early = float(alpha_min_early)
        self.early_fraction = float(early_fraction)
        self.keep_fraction = float(keep_fraction)
        self.over_ratio = float(over_ratio)
        self.max_halves = int(max_halves)
        self.eps = float(eps)
        self.horizon = max(1, int(horizon))
        self.env_step = 0
        self.n_updates = 0
        self.n_halved = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_progress(self, env_step: int) -> None:
        self.env_step = max(0, int(env_step))

    def _alpha_floor(self) -> float:
        if self.env_step / self.horizon < self.early_fraction:
            return self.alpha_min_early
        return self.alpha_min

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLSchemeA missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {"actor_opt/method": 11.0, "actor_opt/kl_threshold": float(self.delta)}

    def _apply(self, actor, param_snap, opt_snap, nominal_lrs, alpha: float):
        restore_params(actor, param_snap)
        restore_optimizer(actor.optimizer, opt_snap)
        set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
        actor.optimizer.step()
        mean_new, std_new = get_actor_mean_std(actor, self._obs)
        return mean_new, std_new

    def _robust_kl(self, mean_new, std_new) -> float:
        v = pre_tanh_gaussian_kl_vector(mean_new, std_new, self._old_mean, self._old_std)
        return bottom_fraction_mean(v, self.keep_fraction)

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLSchemeA missing snapshot")

        delta = float(self.delta)
        floor = self._alpha_floor()
        param_snap = snapshot_params(actor)
        opt_snap = snapshot_optimizer(actor.optimizer)
        nominal_lrs = get_param_group_lrs(actor.optimizer)

        mean_full, std_full = self._apply(actor, param_snap, opt_snap, nominal_lrs, 1.0)
        g = per_state_fisher(self._old_mean, self._old_std, mean_full, std_full, eps=self.eps)
        g_f = bottom_fraction_mean(g, self.keep_fraction)
        proposal = fisher_quadratic(g_f, delta, self.eps)
        if not math.isfinite(proposal):
            alpha = floor
        else:
            alpha = min(1.0, max(floor, proposal))

        mean_new, std_new = self._apply(actor, param_snap, opt_snap, nominal_lrs, alpha)
        kl_now = self._robust_kl(mean_new, std_new)
        halves = 0
        limit = self.over_ratio * delta
        while halves < self.max_halves and math.isfinite(kl_now) and kl_now > limit and alpha > floor * (1.0 + 1e-6):
            nxt = max(floor, 0.5 * alpha)
            if nxt >= alpha * (1.0 - 1e-6):
                break
            alpha = nxt
            halves += 1
            mean_new, std_new = self._apply(actor, param_snap, opt_snap, nominal_lrs, alpha)
            kl_now = self._robust_kl(mean_new, std_new)

        if halves:
            self.n_halved += 1
        # The applied step stays. α is never set back to 0.
        if not math.isfinite(kl_now):
            kl_now = -1.0

        set_param_group_lrs(actor.optimizer, nominal_lrs)
        self.n_updates += 1
        info = {
            "actor_opt/kl": float(kl_now),
            "actor_opt/alpha": float(alpha),
            "actor_opt/alpha_proposal": float(proposal),
            "actor_opt/alpha_min": float(floor),
            "actor_opt/g_f": float(g_f) if math.isfinite(g_f) else -1.0,
            "actor_opt/kl_tries": float(1 + halves),
            "actor_opt/kl_halves": float(halves),
            "actor_opt/kl_under_budget": 1.0 if math.isfinite(kl_now) and kl_now <= limit else 0.0,
            "actor_opt/kl_skipped": 0.0,
            "actor_opt/delta": float(delta),
            "actor_opt/extra_forwards": float(2 + halves),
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
            "n_halved": self.n_halved,
            "delta": self.delta,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.env_step = int(state.get("env_step", 0))
        self.n_updates = int(state.get("n_updates", 0))
        self.n_halved = int(state.get("n_halved", 0))
        self.delta = float(state.get("delta", self.delta))


class KLSchemeB:
    """Scheme B. Original line search. δ stays inside the cosine corridor."""

    method_name = "kl_b"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        delta_start: float = 0.12,
        delta_end: float = 0.02,
        ema_keep: float = 0.98,
        ema_scale: float = 2.5,
        corridor_low: float = 0.5,
        corridor_high: float = 2.0,
        horizon: int = 1_000_000,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
    ):
        self.delta_start = float(delta_start)
        self.delta_end = float(delta_end)
        self.ema_keep = float(ema_keep)
        self.ema_scale = float(ema_scale)
        self.corridor_low = float(corridor_low)
        self.corridor_high = float(corridor_high)
        self.horizon = max(1, int(horizon))
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)
        # sqrt(δ_start · 2.5 · K̂) = δ_start ⇒ K̂ starts at δ_start/2.5.
        self.k_hat = float(delta_start) / float(ema_scale)
        self.env_step = 0
        self.n_updates = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_progress(self, env_step: int) -> None:
        self.env_step = max(0, int(env_step))

    def _progress(self) -> float:
        return min(1.0, self.env_step / self.horizon)

    def current_delta(self) -> float:
        return corridor_delta(
            self._progress(),
            self.k_hat,
            delta_start=self.delta_start,
            delta_end=self.delta_end,
            ema_scale=self.ema_scale,
            low=self.corridor_low,
            high=self.corridor_high,
        )

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLSchemeB missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {"actor_opt/method": 12.0, "actor_opt/kl_threshold": float(self.current_delta())}

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLSchemeB missing snapshot")
        delta = self.current_delta()
        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=delta,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail="keep_min_alpha",
            metric="mean",
        )
        accepted = res.accepted_kl
        if math.isfinite(accepted) and accepted >= 0.0:
            b = 1.0 - self.ema_keep
            self.k_hat = self.ema_keep * self.k_hat + b * float(accepted)
        self.n_updates += 1
        info = {
            "actor_opt/kl": float(accepted) if math.isfinite(accepted) else -1.0,
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/kl_skipped": 1.0 if res.skipped else 0.0,
            "actor_opt/delta": float(delta),
            "actor_opt/kl_ema": float(self.k_hat),
            "actor_opt/progress": float(self._progress()),
            "actor_opt/extra_forwards": float(res.extra_forwards),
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
            "k_hat": self.k_hat,
            "env_step": self.env_step,
            "n_updates": self.n_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.k_hat = float(state.get("k_hat", self.k_hat))
        self.env_step = int(state.get("env_step", 0))
        self.n_updates = int(state.get("n_updates", 0))


class KLSchemeC:
    """Scheme C. Original line search on the Jacobian-weighted KL."""

    method_name = "kl_c"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        eta: float = 0.05,
        kl_threshold: float = 0.05,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
    ):
        self.eta = float(eta)
        self.kl_threshold = float(kl_threshold)
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)
        self.n_updates = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLSchemeC missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {"actor_opt/method": 13.0, "actor_opt/kl_threshold": float(self.kl_threshold)}

    def _kl_vector(self, mean_new, std_new, mean_old, std_old, *, eps: float = 1e-8):
        return jacobian_weighted_kl_vector(
            mean_new, std_new, mean_old, std_old, eta=self.eta, eps=eps
        )

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLSchemeC missing snapshot")
        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=self.kl_threshold,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail="keep_min_alpha",
            metric="mean",
            kl_vector_fn=self._kl_vector,
        )
        self.n_updates += 1
        info = {
            "actor_opt/kl": float(res.accepted_kl) if math.isfinite(res.accepted_kl) else -1.0,
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/kl_skipped": 1.0 if res.skipped else 0.0,
            "actor_opt/delta": float(self.kl_threshold),
            "actor_opt/extra_forwards": float(res.extra_forwards),
        }
        self._obs = None
        self._old_mean = None
        self._old_std = None
        return info

    def after_step(self, actor: Network) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {"method": self.method_name, "n_updates": self.n_updates, "eta": self.eta}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.eta = float(state.get("eta", self.eta))
