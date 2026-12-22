"""Scheme A: SDER — State-Dependent Exploration replacing ζ (Raffin et al., CoRL 2022).

delta = P_a @ x, with P_a held for `refresh_period` env steps.
Per-dim RMS calibrated to match ζ effective addend std*T.
Caller must skip ζ when replaces_zeta=True.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import torch

from flash_rl.agents.flashSAC.rollout_explore.common import (
    RolloutExploreController,
    action_delta_norm,
    action_saturation_ratio,
)
from flash_rl.agents.flashSAC.rollout_explore.feature_noise import (
    NoiseStatsTracker,
    calibrate_delta_to_zeta_rms,
    sample_gaussian_matrix,
)


class SDERExplorer(RolloutExploreController):
    method_name = "rollout_sder"
    replaces_zeta = True

    def __init__(
        self,
        *,
        action_dim: int,
        hidden_dim: int,
        device: torch.device,
        refresh_period: int = 4,
        scale_min: float = 0.25,
        scale_max: float = 4.0,
    ):
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.device = device
        self.refresh_period = max(int(refresh_period), 1)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self._P_a = sample_gaussian_matrix(self.action_dim, self.hidden_dim, device)
        self._steps_on_current = 0
        self._tracker = NoiseStatsTracker(self.action_dim, device)

    def apply_replace(
        self,
        *,
        features: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        temperature: float,
        actor: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del actor, device
        x = features if features.dim() == 2 else features.unsqueeze(0)
        # delta = P_a @ x  (batch): x @ P_a.T
        delta_raw = x @ self._P_a.T
        delta, scale = calibrate_delta_to_zeta_rms(
            delta_raw, std, temperature, scale_min=self.scale_min, scale_max=self.scale_max
        )
        actions = torch.tanh(mean + delta)
        eval_actions = torch.tanh(mean)

        self._steps_on_current += 1
        did_refresh = False
        if self._steps_on_current >= self.refresh_period:
            self._P_a = sample_gaussian_matrix(self.action_dim, self.hidden_dim, self.device)
            self._steps_on_current = 0
            did_refresh = True

        stats = self._tracker.update(delta, refreshed=did_refresh)
        stats.update(
            {
                "rollout_explore/action_delta_norm": action_delta_norm(actions, eval_actions),
                "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
                "rollout_explore/actor_policy_std": float(std.detach().mean().item()),
                "rollout_explore/behavior_action_vs_eval_action_distance": action_delta_norm(
                    actions, eval_actions
                ),
                "rollout_explore/calibration_scale_mean": float(scale.mean().item()),
                "rollout_explore/method_sder": 1.0,
            }
        )
        return actions, stats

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
        """Not used for SDER (replaces_zeta). Encode obs and replace."""
        del baseline_actions, noise, critic, prev_transition
        net = actor.network if hasattr(actor, "network") else actor
        x = net.encode(observations, training=False)
        return self.apply_replace(
            features=x, mean=mean, std=std, temperature=temperature, actor=actor, device=device
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "P_a": self._P_a.detach().cpu(),
            "steps_on_current": int(self._steps_on_current),
            "tracker": self._tracker.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "P_a" in state:
            self._P_a = state["P_a"].to(self.device)
        self._steps_on_current = int(state.get("steps_on_current", 0))
        if "tracker" in state:
            self._tracker.load_state_dict(state["tracker"])
