"""Scheme 1: TCE-style temporally correlated exploration (rollout only).

Episode-fixed low-dim coefficients w with fixed time bases B(t).
Bounded additive perturbation in pre-tanh space; composes with FlashSAC ζ noise.
Does not change buffer storage, Critic/Actor losses, or eval (caller skips when training=False).
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import torch

from flash_rl.agents.flashSAC.rollout_explore.common import (
    RolloutExploreController,
    action_delta_norm,
    action_saturation_ratio,
    episode_done,
)


class TCEExplorer(RolloutExploreController):
    method_name = "rollout_tce"

    def __init__(
        self,
        *,
        action_dim: int,
        num_basis: int = 4,
        noise_scale: float = 0.15,
        max_pre_tanh: float = 0.5,
        device: torch.device,
    ):
        self.action_dim = int(action_dim)
        self.num_basis = int(num_basis)
        self.noise_scale = float(noise_scale)
        self.max_pre_tanh = float(max_pre_tanh)
        self.device = device
        # w: (num_basis, action_dim) — independent coefficients per action dim
        self._w = torch.zeros(self.num_basis, self.action_dim, device=device)
        self._t = 0
        self._episode_return = 0.0
        self._resample_w()

    def _resample_w(self) -> None:
        self._w = torch.randn(self.num_basis, self.action_dim, device=self.device)
        self._w = self._w / (self._w.norm(dim=0, keepdim=True).clamp_min(1e-6))
        self._t = 0

    def _basis(self, t: int) -> torch.Tensor:
        # Fixed low-frequency bases: const + sin/cos harmonics (length num_basis)
        k = torch.arange(self.num_basis, device=self.device, dtype=torch.float32)
        tt = float(t)
        # B_k(t) ∈ [-1,1]
        odd = (k % 2 == 1).float()
        even = 1.0 - odd
        freq = torch.floor((k + 1) / 2.0).clamp_min(1.0)
        ang = (2.0 * 3.141592653589793 * freq * tt) / 1000.0
        b = even * torch.cos(ang) + odd * torch.sin(ang)
        b[0] = 1.0  # constant term
        return b  # (K,)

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
        if episode_done(prev_transition):
            # Close previous episode accounting then resample for the new one.
            self._resample_w()
            self._episode_return = 0.0

        if "reward" in (prev_transition or {}):
            from flash_rl.agents.flashSAC.rollout_explore.common import last_reward

            r = last_reward(prev_transition)
            if r is not None and not episode_done(prev_transition):
                self._episode_return += r
            elif r is not None and episode_done(prev_transition):
                # reward of terminal step belongs to finished episode; already resampled
                pass

        # Reconstruct pre-tanh raw used by FlashSAC ζ path, then add bounded TCE term.
        raw = mean + std * noise * float(temperature)
        b = self._basis(self._t)  # (K,)
        delta = (b.unsqueeze(-1) * self._w).sum(dim=0)  # (A,)
        delta = delta * self.noise_scale
        delta = delta.clamp(-self.max_pre_tanh, self.max_pre_tanh)
        # Broadcast to batch
        if raw.dim() == 2:
            delta_b = delta.unsqueeze(0).expand_as(raw)
        else:
            delta_b = delta
        actions = torch.tanh(raw + delta_b)
        self._t += 1

        stats = {
            "rollout_explore/temporal_noise_norm": float(delta.norm().item()),
            "rollout_explore/action_delta_norm": action_delta_norm(actions, baseline_actions),
            "rollout_explore/action_saturation_ratio": action_saturation_ratio(actions),
            "rollout_explore/exploration_noise_scale": float(self.noise_scale),
            "rollout_explore/episode_return": float(self._episode_return),
            "rollout_explore/tce_timestep": float(self._t),
        }
        return actions, stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "w": self._w.detach().cpu(),
            "t": int(self._t),
            "episode_return": float(self._episode_return),
            "noise_scale": float(self.noise_scale),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "w" in state:
            self._w = state["w"].to(device=self.device)
        self._t = int(state.get("t", 0))
        self._episode_return = float(state.get("episode_return", 0.0))
