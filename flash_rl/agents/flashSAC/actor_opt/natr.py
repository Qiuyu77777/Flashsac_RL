"""Noise-Aware Trust Region (light): short-window grad reliability → LR scale."""

from __future__ import annotations

from typing import Any

from flash_rl.agents.flashSAC.actor_opt.common import (
    actor_trainable_params,
    cosine_similarity,
    get_param_group_lrs,
    global_grad_norm,
    grad_direction_sketch,
    scale_param_group_lrs,
    set_param_group_lrs,
)
from flash_rl.agents.utils.network import Network


class NoiseAwareTrustRegion:
    """Shrink Actor step when grad direction/norm look unstable; recover later.

    No extra sampling or backward. Uses the same temp-LR actuation as ASS.
    """

    method_name = "natr"
    owns_optimizer_step = False

    def __init__(
        self,
        *,
        ema_decay: float = 0.05,
        cos_min: float = 0.1,
        z_max: float = 2.0,
        alpha_min: float = 0.1,
        shrink: float = 0.5,
        recover: float = 1.1,
        warmup_updates: int = 100,
        norm_floor: float = 1e-8,
        sketch_elems: int = 4096,
    ):
        self.ema_decay = float(ema_decay)
        self.cos_min = float(cos_min)
        self.z_max = float(z_max)
        self.alpha_min = float(alpha_min)
        self.shrink = float(shrink)
        self.recover = float(recover)
        self.warmup_updates = int(warmup_updates)
        self.norm_floor = float(norm_floor)
        self.sketch_elems = int(sketch_elems)

        self.grad_norm_ema: float = float(norm_floor)
        self._ema_initialized: bool = False
        self._prev_sketch = None
        self.alpha: float = 1.0
        self.n_updates: int = 0
        self.n_scaled: int = 0
        self._nominal_lrs: list[float] | None = None

    def after_backward(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        params = actor_trainable_params(actor)
        g = global_grad_norm(params)
        sketch = grad_direction_sketch(params, max_elems=self.sketch_elems)
        cos = cosine_similarity(sketch, self._prev_sketch)

        info: dict[str, float] = {
            "actor_opt/method": 4.0,
            "actor_opt/grad_norm": g if g == g else -1.0,
            "actor_opt/grad_cos": cos,
            "actor_opt/warmup_active": 1.0 if self.n_updates < self.warmup_updates else 0.0,
            "actor_opt/scaled": 0.0,
            "actor_opt/unstable": 0.0,
        }

        z = 0.0
        if g == g and g >= 0:
            g_safe = max(g, self.norm_floor)
            if not self._ema_initialized:
                self.grad_norm_ema = g_safe
                self._ema_initialized = True
            else:
                b = self.ema_decay
                self.grad_norm_ema = (1.0 - b) * self.grad_norm_ema + b * g_safe
                self.grad_norm_ema = max(self.grad_norm_ema, self.norm_floor)
            z = abs(g_safe - self.grad_norm_ema) / (self.grad_norm_ema + 1e-8)

        info["actor_opt/grad_norm_ema"] = self.grad_norm_ema
        info["actor_opt/grad_z"] = float(z)

        in_warmup = self.n_updates < self.warmup_updates
        alpha = 1.0
        if not in_warmup and g == g:
            unstable = (cos < self.cos_min) or (z > self.z_max)
            info["actor_opt/unstable"] = 1.0 if unstable else 0.0
            if unstable:
                alpha = max(self.alpha_min, self.alpha * self.shrink)
            else:
                alpha = min(1.0, self.alpha * self.recover)

        self.alpha = float(alpha)
        info["actor_opt/alpha"] = self.alpha

        self._nominal_lrs = scale_param_group_lrs(actor.optimizer, self.alpha)
        info["actor_opt/lr_nominal"] = self._nominal_lrs[0] if self._nominal_lrs else 0.0
        info["actor_opt/lr_scaled"] = float(get_param_group_lrs(actor.optimizer)[0])
        if self.alpha < 1.0 - 1e-12:
            info["actor_opt/scaled"] = 1.0
            self.n_scaled += 1

        if sketch is not None:
            self._prev_sketch = sketch
        self.n_updates += 1
        return info

    def after_step(self, actor: Network) -> dict[str, float]:
        if actor.scheduler is None and self._nominal_lrs is not None and actor.optimizer is not None:
            set_param_group_lrs(actor.optimizer, self._nominal_lrs)
        self._nominal_lrs = None
        return {
            "actor_opt/n_scaled_cum": float(self.n_scaled),
            "actor_opt/scale_rate": float(self.n_scaled) / max(1, self.n_updates),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "grad_norm_ema": self.grad_norm_ema,
            "ema_initialized": self._ema_initialized,
            "alpha": self.alpha,
            "n_updates": self.n_updates,
            "n_scaled": self.n_scaled,
            "prev_sketch": self._prev_sketch,
            "ema_decay": self.ema_decay,
            "cos_min": self.cos_min,
            "z_max": self.z_max,
            "alpha_min": self.alpha_min,
            "shrink": self.shrink,
            "recover": self.recover,
            "warmup_updates": self.warmup_updates,
            "norm_floor": self.norm_floor,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.grad_norm_ema = float(state.get("grad_norm_ema", self.grad_norm_ema))
        self._ema_initialized = bool(state.get("ema_initialized", False))
        self.alpha = float(state.get("alpha", 1.0))
        self.n_updates = int(state.get("n_updates", 0))
        self.n_scaled = int(state.get("n_scaled", 0))
        self._prev_sketch = state.get("prev_sketch", None)
