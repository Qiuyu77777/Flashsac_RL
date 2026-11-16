"""Adaptive Gradient Clipping for FlashSAC Actor (no loss change)."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from flash_rl.agents.utils.network import Network


def global_grad_norm(parameters: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            return float("nan")
        total += float(g.pow(2).sum().item())
    return total ** 0.5


class AdaptiveGradientClipping:
    """Dynamic grad-norm clip using EMA of ||g||.

    Formulas
    --------
    g_t = ||∇_θ L_SAC||_2
    ĝ_t = g_t                 if t = 0 (first finite)
        = (1-β)ĝ_{t-1}+β g_t  else
    τ_t = clip(κ · ĝ_t, τ_min, τ_max)
    If t < warmup: update ĝ only, no clip.
    Else if g_t > τ_t: scale grads so ||g|| = τ_t.

    Does not modify the SAC Actor loss; only scales .grad before Adam.step().
    """

    method_name = "agc"
    owns_optimizer_step = False

    def __init__(
        self,
        *,
        ema_decay: float = 0.05,
        kappa: float = 1.5,
        tau_min: float = 1e-3,
        tau_max: float = 50.0,
        warmup_updates: int = 100,
        norm_floor: float = 1e-8,
    ):
        self.ema_decay = float(ema_decay)
        self.kappa = float(kappa)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.warmup_updates = int(warmup_updates)
        self.norm_floor = float(norm_floor)

        self.grad_norm_ema: float = float(norm_floor)
        self.n_updates: int = 0
        self._ema_initialized: bool = False

    def _params(self, actor: Network) -> list[torch.nn.Parameter]:
        net = getattr(actor.network, "_orig_mod", actor.network)
        return [p for p in net.parameters() if p.requires_grad]

    def after_backward(self, actor: Network) -> dict[str, float]:
        params = self._params(actor)
        g = global_grad_norm(params)
        info: dict[str, float] = {
            "actor_opt/method": 1.0,  # agc encoded; string also logged by agent if needed
            "actor_opt/grad_norm": g if g == g else -1.0,
            "actor_opt/clipped": 0.0,
            "actor_opt/clip_ratio": 1.0,
            "actor_opt/warmup_active": 1.0 if self.n_updates < self.warmup_updates else 0.0,
        }

        if not (g == g) or g < 0:  # NaN
            info["actor_opt/grad_norm_ema"] = self.grad_norm_ema
            info["actor_opt/tau"] = self.tau_max
            self.n_updates += 1
            return info

        g_safe = max(g, self.norm_floor)
        if not self._ema_initialized:
            self.grad_norm_ema = g_safe
            self._ema_initialized = True
        else:
            b = self.ema_decay
            self.grad_norm_ema = (1.0 - b) * self.grad_norm_ema + b * g_safe
            self.grad_norm_ema = max(self.grad_norm_ema, self.norm_floor)

        tau = self.kappa * self.grad_norm_ema
        tau = min(max(tau, self.tau_min), self.tau_max)
        info["actor_opt/grad_norm_ema"] = self.grad_norm_ema
        info["actor_opt/tau"] = tau

        in_warmup = self.n_updates < self.warmup_updates
        if (not in_warmup) and g > tau and g > 0:
            clip_grad_norm_(params, max_norm=tau)
            ratio = float(tau / g)
            info["actor_opt/clipped"] = 1.0
            info["actor_opt/clip_ratio"] = ratio
            info["actor_opt/grad_norm_post"] = tau
        else:
            info["actor_opt/grad_norm_post"] = g

        self.n_updates += 1
        return info

    def after_step(self, actor: Network) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "grad_norm_ema": self.grad_norm_ema,
            "n_updates": self.n_updates,
            "ema_initialized": self._ema_initialized,
            "ema_decay": self.ema_decay,
            "kappa": self.kappa,
            "tau_min": self.tau_min,
            "tau_max": self.tau_max,
            "warmup_updates": self.warmup_updates,
            "norm_floor": self.norm_floor,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.grad_norm_ema = float(state.get("grad_norm_ema", self.grad_norm_ema))
        self.n_updates = int(state.get("n_updates", 0))
        self._ema_initialized = bool(state.get("ema_initialized", self.n_updates > 0))
