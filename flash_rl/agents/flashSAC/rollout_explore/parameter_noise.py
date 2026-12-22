"""Scheme 2: Episode-wise parameter-space noise (behavior Actor copy only).

Perturbs policy-head parameters of a rollout-only copy. Never writes into the
trainable Actor or its optimizer. Adaptive scale via action-space distance.
"""

from __future__ import annotations

import copy
from typing import Any, MutableMapping, Optional

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.rollout_explore.common import (
    RolloutExploreController,
    action_saturation_ratio,
    episode_done,
)


def _policy_head_params(module: nn.Module) -> list[nn.Parameter]:
    """Prefer NormalTanhPolicy last-layer parameters; fallback to final Linear-like."""
    pred = getattr(module, "predictor", None)
    if pred is not None:
        params: list[nn.Parameter] = []
        for name in ("mean_w", "std_w"):
            w = getattr(pred, name, None)
            if w is not None and hasattr(w, "w") and hasattr(w.w, "weight"):
                params.append(w.w.weight)
        for name in ("mean_bias", "std_bias"):
            b = getattr(pred, name, None)
            if isinstance(b, nn.Parameter):
                params.append(b)
        if params:
            return params
    # Fallback: last few parameters
    return list(module.parameters())[-4:]


class ParameterNoiseExplorer(RolloutExploreController):
    method_name = "rollout_parameter_noise"

    def __init__(
        self,
        *,
        actor_module: nn.Module,
        device: torch.device,
        initial_stddev: float = 0.05,
        desired_action_distance: float = 0.1,
        stddev_min: float = 1e-4,
        stddev_max: float = 0.5,
        adapt_factor: float = 1.05,
    ):
        self.device = device
        self.desired_action_distance = float(desired_action_distance)
        self.stddev_min = float(stddev_min)
        self.stddev_max = float(stddev_max)
        self.adapt_factor = float(adapt_factor)
        self._stddev = float(initial_stddev)
        self._behavior = copy.deepcopy(actor_module).to(device)
        self._behavior.eval()
        for p in self._behavior.parameters():
            p.requires_grad_(False)
        self._clean_head: list[torch.Tensor] = []
        self._version = 0
        self._episode_return = 0.0
        self._refresh_from_actor(actor_module)

    def _refresh_from_actor(self, actor_module: nn.Module) -> None:
        self._behavior.load_state_dict(actor_module.state_dict())
        heads = _policy_head_params(self._behavior)
        self._clean_head = [p.detach().clone() for p in heads]
        # Apply parameter noise to head only
        with torch.no_grad():
            for p, clean in zip(heads, self._clean_head):
                noise = torch.randn_like(p) * self._stddev
                p.copy_(clean + noise)
        self._version += 1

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
        del critic, device, baseline_actions
        from flash_rl.agents.flashSAC.rollout_explore.common import last_reward

        if episode_done(prev_transition):
            # Adapt scale using last episode's distance EMA already stored; refresh copy.
            src = actor.network if hasattr(actor, "network") else actor
            self._refresh_from_actor(src)
            self._episode_return = 0.0

        r = last_reward(prev_transition)
        if r is not None and not episode_done(prev_transition):
            self._episode_return += r

        # Actions from perturbed behavior mean/std + same ζ noise (composition).
        b_mean, b_std = self._behavior.get_mean_and_std(observations, training=False)
        actions = torch.tanh(b_mean + b_std * noise * float(temperature))

        # Action-space distance vs clean Actor (current mean path with same noise)
        clean_actions = torch.tanh(mean + std * noise * float(temperature))
        dist = (actions - clean_actions).reshape(actions.shape[0], -1).norm(dim=-1).mean()
        dist_f = float(dist.item())

        # Adaptive stddev (Plappert-style)
        if dist_f > self.desired_action_distance:
            self._stddev = max(self.stddev_min, self._stddev / self.adapt_factor)
        else:
            self._stddev = min(self.stddev_max, self._stddev * self.adapt_factor)

        stats = {
            "rollout_explore/parameter_noise_scale": float(self._stddev),
            "rollout_explore/action_distance": dist_f,
            "rollout_explore/behavior_policy_version": float(self._version),
            "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
            "rollout_explore/episode_return": float(self._episode_return),
        }
        return actions, stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "stddev": float(self._stddev),
            "version": int(self._version),
            "episode_return": float(self._episode_return),
            "behavior": {k: v.detach().cpu() for k, v in self._behavior.state_dict().items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._stddev = float(state.get("stddev", self._stddev))
        self._version = int(state.get("version", 0))
        self._episode_return = float(state.get("episode_return", 0.0))
        if "behavior" in state:
            self._behavior.load_state_dict(state["behavior"])
