"""Scheme 3: Twin-Q uncertainty–guided exploration (rollout scale only).

Uses online Q1/Q2 **categorical expectations** (not bin indices).
Disagreement → normalized exploration scale; does not change Critic/Actor losses.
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


class QUncertaintyExplorer(RolloutExploreController):
    method_name = "rollout_q_uncertainty"

    def __init__(
        self,
        *,
        base_scale: float = 0.1,
        scale_min: float = 0.02,
        scale_max: float = 0.4,
        max_pre_tanh: float = 0.5,
        ema_decay: float = 0.05,
        device: torch.device,
    ):
        self.base_scale = float(base_scale)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.max_pre_tanh = float(max_pre_tanh)
        self.ema_decay = float(ema_decay)
        self.device = device
        self._ema_disagree: Optional[float] = None
        self._scale = float(base_scale)
        self._episode_return = 0.0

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
        del actor
        if episode_done(prev_transition):
            self._episode_return = 0.0
        r = last_reward(prev_transition)
        if r is not None and not episode_done(prev_transition):
            self._episode_return += r

        # Critic Network wrapper vs raw module
        crit = critic.network if hasattr(critic, "network") else critic
        with torch.no_grad():
            qs, _info = crit(observations, baseline_actions, training=False)
            # qs: (2, B) categorical expectations
            if qs.dim() == 1:
                disagree = torch.zeros((), device=device)
            else:
                disagree = (qs[0] - qs[1]).abs().mean()

        d = float(disagree.item())
        if self._ema_disagree is None:
            self._ema_disagree = d
        else:
            self._ema_disagree = (1.0 - self.ema_decay) * self._ema_disagree + self.ema_decay * d
        denom = max(self._ema_disagree, 1e-6)
        norm_u = d / denom
        # Map normalized uncertainty to exploration scale with hard bounds
        scale = self.base_scale * float(norm_u)
        scale = min(self.scale_max, max(self.scale_min, scale))
        self._scale = scale

        raw = mean + std * noise * float(temperature)
        # Extra isotropic pre-tanh perturbation scaled by uncertainty
        extra = torch.randn_like(raw) * scale
        extra = extra.clamp(-self.max_pre_tanh, self.max_pre_tanh)
        actions = torch.tanh(raw + extra)

        stats = {
            "rollout_explore/q1_q2_disagreement": d,
            "rollout_explore/normalized_uncertainty": float(norm_u),
            "rollout_explore/exploration_scale": float(scale),
            "rollout_explore/action_delta_norm": action_delta_norm(actions, baseline_actions),
            "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
            "rollout_explore/episode_return": float(self._episode_return),
            "rollout_explore/disagree_ema": float(self._ema_disagree),
        }
        return actions, stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "ema_disagree": self._ema_disagree,
            "scale": float(self._scale),
            "episode_return": float(self._episode_return),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        ed = state.get("ema_disagree", None)
        self._ema_disagree = None if ed is None else float(ed)
        self._scale = float(state.get("scale", self._scale))
        self._episode_return = float(state.get("episode_return", 0.0))
