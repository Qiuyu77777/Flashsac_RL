"""Three small KL changes. The original method ``kl`` is not modified.

1. kl_split: same 4-try, ×0.5, α_min=0.125, keep-min-α skeleton.
   Accept only when batch-mean D_μ ≤ 0.08 and batch-mean D_σ ≤ 0.015.
2. kl_delta08: the original KL and the original line search, with δ = 0.08.
3. kl_rev: the original line search and δ = 0.05, with the written reverse KL.
"""

from __future__ import annotations

from typing import Any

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
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.actor_opt.kl_core import run_kl_line_search
from flash_rl.agents.utils.network import Network


def split_batch_means(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[float, float]:
    """Batch means of the written mean-shift and variance terms.

    D_μ = 1/2 Σ_d (μ'−μ)² / σ²
    D_σ = 1/2 Σ_d (2 log(σ/σ') + σ'²/σ² − 1)
    The sum of the two per-state terms is the original pre-tanh KL.
    """
    var_old = std_old.pow(2).clamp_min(eps)
    var_new = std_new.pow(2)
    d_mu = 0.5 * ((mean_new - mean_old).pow(2) / var_old).sum(dim=-1)
    d_sigma = 0.5 * (
        2.0 * (torch.log(std_old.clamp_min(eps)) - torch.log(std_new.clamp_min(eps)))
        + var_new / var_old
        - 1.0
    ).sum(dim=-1)
    if not torch.isfinite(d_mu).all() or not torch.isfinite(d_sigma).all():
        return float("nan"), float("nan")
    return float(d_mu.mean().item()), float(d_sigma.mean().item())


def reverse_kl_vector(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Written reverse KL, per state.

    KL_rev = 1/2 Σ_d (2 log(σ'/σ) + (σ² + (μ'−μ)²) / σ'² − 1)
    """
    var_new = std_new.pow(2).clamp_min(eps)
    var_old = std_old.pow(2)
    term = (
        2.0 * (torch.log(std_new.clamp_min(eps)) - torch.log(std_old.clamp_min(eps)))
        + (var_old + (mean_new - mean_old).pow(2)) / var_new
        - 1.0
    )
    return 0.5 * term.sum(dim=-1)


def _finish(controller: KLTrustRegion, res, extra: dict[str, float]) -> dict[str, float]:
    constrained = (not res.accepted) or (res.alpha < 1.0 - 1e-12)
    if constrained:
        controller.n_constrained += 1
    controller.n_updates += 1
    info = {
        "actor_opt/kl": res.accepted_kl,
        "actor_opt/alpha": float(res.alpha),
        "actor_opt/kl_tries": float(res.tries),
        "actor_opt/kl_triggered": 0.0
        if res.accepted and abs(res.alpha - 1.0) < 1e-12
        else 1.0,
        "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
        "actor_opt/n_constrained_cum": float(controller.n_constrained),
        "actor_opt/constrain_rate": float(controller.n_constrained) / max(1, controller.n_updates),
        "actor_opt/extra_forwards": float(res.extra_forwards),
    }
    info.update(extra)
    controller._obs = None
    controller._old_mean = None
    controller._old_std = None
    return info


class KLSplit(KLTrustRegion):
    """Original backtracking. Gate is D̄_μ ≤ 0.08 and D̄_σ ≤ 0.015."""

    method_name = "kl_split"

    def __init__(self) -> None:
        super().__init__(kl_threshold=0.05, max_tries=4, shrink=0.5, alpha_min=0.125)
        self.delta_mu = 0.08
        self.delta_sigma = 0.015

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLSplit.set_context must be called before after_backward")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 3.0,
            "actor_opt/delta_mu": self.delta_mu,
            "actor_opt/delta_sigma": self.delta_sigma,
        }

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLSplit missing policy snapshot / context")

        param_snap = snapshot_params(actor)
        opt_snap = snapshot_optimizer(actor.optimizer)
        nominal_lrs = get_param_group_lrs(actor.optimizer)

        alpha = 1.0
        tries = 0
        accepted = False
        extra_fwd = 0
        d_mu = float("nan")
        d_sigma = float("nan")

        for try_i in range(self.max_tries):
            tries += 1
            if try_i > 0:
                restore_params(actor, param_snap)
                restore_optimizer(actor.optimizer, opt_snap)
                alpha = max(self.alpha_min, alpha * self.shrink)

            set_param_group_lrs(actor.optimizer, [lr * alpha for lr in nominal_lrs])
            actor.optimizer.step()
            mean_new, std_new = get_actor_mean_std(actor, self._obs)
            extra_fwd += 1
            d_mu, d_sigma = split_batch_means(mean_new, std_new, self._old_mean, self._old_std)
            finite = d_mu == d_mu and d_sigma == d_sigma
            if finite and d_mu <= self.delta_mu and d_sigma <= self.delta_sigma:
                accepted = True
                break
            if alpha <= self.alpha_min + 1e-12:
                break

        set_param_group_lrs(actor.optimizer, nominal_lrs)
        total = d_mu + d_sigma if d_mu == d_mu and d_sigma == d_sigma else -1.0

        class _Res:
            pass

        res = _Res()
        res.accepted = accepted
        res.alpha = float(alpha)
        res.tries = tries
        res.accepted_kl = float(total)
        res.extra_forwards = extra_fwd
        return _finish(
            self,
            res,
            {
                "actor_opt/d_mu": float(d_mu) if d_mu == d_mu else -1.0,
                "actor_opt/d_sigma": float(d_sigma) if d_sigma == d_sigma else -1.0,
            },
        )

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["delta_mu"] = self.delta_mu
        state["delta_sigma"] = self.delta_sigma
        return state


class KLDelta08(KLTrustRegion):
    """Original KL, original line search, δ raised from 0.05 to 0.08."""

    method_name = "kl_delta08"

    def __init__(self) -> None:
        super().__init__(kl_threshold=0.08, max_tries=4, shrink=0.5, alpha_min=0.125)


class KLReverse(KLTrustRegion):
    """Original line search and δ = 0.05, using the written reverse KL."""

    method_name = "kl_rev"

    def __init__(self) -> None:
        super().__init__(kl_threshold=0.05, max_tries=4, shrink=0.5, alpha_min=0.125)

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLReverse missing policy snapshot / context")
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
            kl_vector_fn=reverse_kl_vector,
        )
        return _finish(self, res, {})
