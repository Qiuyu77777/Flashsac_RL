"""Scheme B: LCER — Latent-Correlated Exploration replacing ζ (Chiappa et al., NeurIPS 2023).

delta = P_a @ x + alpha * W @ (P_x @ x)
Introduces cross-action correlation via shared latent perturbation; RMS-calibrated to ζ.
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


def _mean_weight(actor_module: Any) -> torch.Tensor:
    """Read-only mean-head weight W, shape (action_dim, hidden_dim)."""
    pred = getattr(actor_module, "predictor", None)
    if pred is None:
        raise AttributeError("Actor module missing predictor")
    w = pred.mean_w.w.weight.detach()
    return w


class LCERExplorer(RolloutExploreController):
    method_name = "rollout_lcer"
    replaces_zeta = True

    def __init__(
        self,
        *,
        action_dim: int,
        hidden_dim: int,
        device: torch.device,
        alpha: float = 0.25,
        refresh_period: int = 4,
        scale_min: float = 0.25,
        scale_max: float = 4.0,
    ):
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.device = device
        self.alpha = float(alpha)
        self.refresh_period = max(int(refresh_period), 1)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self._P_a = sample_gaussian_matrix(self.action_dim, self.hidden_dim, device)
        self._P_x = sample_gaussian_matrix(self.hidden_dim, self.hidden_dim, device)
        self._steps_on_current = 0
        self._tracker = NoiseStatsTracker(self.action_dim, device)

    def _refresh(self) -> None:
        self._P_a = sample_gaussian_matrix(self.action_dim, self.hidden_dim, self.device)
        self._P_x = sample_gaussian_matrix(self.hidden_dim, self.hidden_dim, self.device)
        self._steps_on_current = 0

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
        del device
        net = actor.network if hasattr(actor, "network") else actor
        W = _mean_weight(net)  # (A, H)
        x = features if features.dim() == 2 else features.unsqueeze(0)

        # term1: P_a @ x → x @ P_a.T
        term1 = x @ self._P_a.T
        # term2: W @ (P_x @ x) → (x @ P_x.T) @ W.T
        x_pert = x @ self._P_x.T
        term2 = x_pert @ W.T
        delta_raw = term1 + self.alpha * term2
        # Numerical stability: clamp extreme pre-calibration values
        delta_raw = torch.nan_to_num(delta_raw, nan=0.0, posinf=0.0, neginf=0.0)
        delta, scale = calibrate_delta_to_zeta_rms(
            delta_raw, std, temperature, scale_min=self.scale_min, scale_max=self.scale_max
        )
        actions = torch.tanh(mean + delta)
        eval_actions = torch.tanh(mean)

        self._steps_on_current += 1
        did_refresh = False
        if self._steps_on_current >= self.refresh_period:
            self._refresh()
            did_refresh = True

        stats = self._tracker.update(delta, refreshed=did_refresh)
        # Correlation diagnostic: fraction of off-diag energy (should be > isotropic noise)
        stats.update(
            {
                "rollout_explore/action_delta_norm": action_delta_norm(actions, eval_actions),
                "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
                "rollout_explore/actor_policy_std": float(std.detach().mean().item()),
                "rollout_explore/behavior_action_vs_eval_action_distance": action_delta_norm(
                    actions, eval_actions
                ),
                "rollout_explore/calibration_scale_mean": float(scale.mean().item()),
                "rollout_explore/lcer_alpha": float(self.alpha),
                "rollout_explore/method_lcer": 1.0,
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
            "P_x": self._P_x.detach().cpu(),
            "steps_on_current": int(self._steps_on_current),
            "alpha": float(self.alpha),
            "tracker": self._tracker.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "P_a" in state:
            self._P_a = state["P_a"].to(self.device)
        if "P_x" in state:
            self._P_x = state["P_x"].to(self.device)
        self._steps_on_current = int(state.get("steps_on_current", 0))
        if "alpha" in state:
            self.alpha = float(state["alpha"])
        if "tracker" in state:
            self._tracker.load_state_dict(state["tracker"])
