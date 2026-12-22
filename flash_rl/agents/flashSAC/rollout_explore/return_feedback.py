"""Scheme 4: Return-progress adaptive exploration budget (rollout only).

Short EMA vs long EMA of episode returns → exploration scale with hysteresis
and rate limiting. No neural nets; does not touch SAC temperature.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import torch

from flash_rl.agents.flashSAC.rollout_explore.common import (
    RolloutExploreController,
    action_delta_norm,
    action_saturation_ratio,
    episode_done,
    last_reward,
)


class ReturnFeedbackExplorer(RolloutExploreController):
    method_name = "rollout_return_feedback"

    def __init__(
        self,
        *,
        scale_init: float = 0.12,
        scale_min: float = 0.02,
        scale_max: float = 0.35,
        scale_conservative: float = 0.08,
        short_ema: float = 0.2,
        long_ema: float = 0.02,
        improve_eps: float = 50.0,
        stall_eps: float = 20.0,
        degrade_eps: float = 100.0,
        max_rel_change: float = 0.05,
        hysteresis: int = 3,
        max_pre_tanh: float = 0.5,
        device: torch.device,
    ):
        del device
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.scale_conservative = float(scale_conservative)
        self.short_alpha = float(short_ema)
        self.long_alpha = float(long_ema)
        self.improve_eps = float(improve_eps)
        self.stall_eps = float(stall_eps)
        self.degrade_eps = float(degrade_eps)
        self.max_rel_change = float(max_rel_change)
        self.hysteresis = int(hysteresis)
        self.max_pre_tanh = float(max_pre_tanh)

        self._scale = float(scale_init)
        self._short: Optional[float] = None
        self._long: Optional[float] = None
        self._ep_ret = 0.0
        self._pending_sign = 0  # -1 degrade, 0 stall, +1 improve
        self._pending_count = 0
        self._last_progress = 0.0
        self._last_scale_change = 0.0

    def _finish_episode(self, ep_ret: float) -> None:
        if self._short is None:
            self._short = ep_ret
            self._long = ep_ret
            return
        assert self._long is not None
        self._short = (1.0 - self.short_alpha) * self._short + self.short_alpha * ep_ret
        self._long = (1.0 - self.long_alpha) * self._long + self.long_alpha * ep_ret
        progress = float(self._short - self._long)
        self._last_progress = progress

        if progress > self.improve_eps:
            sign = 1
        elif progress < -self.degrade_eps:
            sign = -1
        elif abs(progress) < self.stall_eps:
            sign = 0
        else:
            sign = self._pending_sign  # maintain band

        if sign == self._pending_sign:
            self._pending_count += 1
        else:
            self._pending_sign = sign
            self._pending_count = 1

        if self._pending_count < self.hysteresis:
            return

        old = self._scale
        target = old
        if sign == 1:
            # Improving → gradually reduce exploration
            target = old * (1.0 - self.max_rel_change)
        elif sign == 0:
            # Stall → small increase
            target = old * (1.0 + self.max_rel_change)
        else:
            # Degrade → conservative
            target = self.scale_conservative

        # Rate limit
        lo = old * (1.0 - self.max_rel_change)
        hi = old * (1.0 + self.max_rel_change)
        if sign == -1:
            # allow jump toward conservative but still clip relative step from old
            target = min(hi, max(lo, target)) if abs(target - old) / max(old, 1e-6) <= self.max_rel_change * 3 else (
                old + max(-old * self.max_rel_change * 3, min(old * self.max_rel_change * 3, target - old))
            )
        else:
            target = min(hi, max(lo, target))

        target = min(self.scale_max, max(self.scale_min, target))
        self._last_scale_change = float(target - old)
        self._scale = float(target)
        self._pending_count = 0

    def apply(
        self,
        *,
        baseline_actions: torch.Tensor,
        observations: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        noise: torch.Tensor,
        temperature: float,
        actor: Any,
        critic: Any,
        prev_transition: Optional[MutableMapping[str, Any]],
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del observations, actor, critic, device
        r = last_reward(prev_transition)
        if r is not None:
            self._ep_ret += r
        if episode_done(prev_transition):
            self._finish_episode(self._ep_ret)
            self._ep_ret = 0.0

        raw = mean + std * noise * float(temperature)
        extra = torch.randn_like(raw) * self._scale
        extra = extra.clamp(-self.max_pre_tanh, self.max_pre_tanh)
        actions = torch.tanh(raw + extra)

        stats = {
            "rollout_explore/return_ema": float(self._short if self._short is not None else 0.0),
            "rollout_explore/long_term_return_ema": float(self._long if self._long is not None else 0.0),
            "rollout_explore/return_progress": float(self._last_progress),
            "rollout_explore/exploration_scale": float(self._scale),
            "rollout_explore/exploration_scale_change": float(self._last_scale_change),
            "rollout_explore/episode_return": float(self._ep_ret),
            "rollout_explore/action_delta_norm": action_delta_norm(actions, baseline_actions),
            "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
        }
        return actions, stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "scale": float(self._scale),
            "short": self._short,
            "long": self._long,
            "ep_ret": float(self._ep_ret),
            "pending_sign": int(self._pending_sign),
            "pending_count": int(self._pending_count),
            "last_progress": float(self._last_progress),
            "last_scale_change": float(self._last_scale_change),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._scale = float(state.get("scale", self._scale))
        s = state.get("short", None)
        l = state.get("long", None)
        self._short = None if s is None else float(s)
        self._long = None if l is None else float(l)
        self._ep_ret = float(state.get("ep_ret", 0.0))
        self._pending_sign = int(state.get("pending_sign", 0))
        self._pending_count = int(state.get("pending_count", 0))
        self._last_progress = float(state.get("last_progress", 0.0))
        self._last_scale_change = float(state.get("last_scale_change", 0.0))
