"""Shared helpers for rollout-only exploration (does not touch Critic/Actor losses)."""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import torch


SAT_EPS = 1e-3


def action_saturation_ratio(actions: torch.Tensor, eps: float = SAT_EPS) -> float:
    a = actions.detach().reshape(-1)
    if a.numel() == 0:
        return 0.0
    return float((a.abs() > (1.0 - eps)).float().mean().item())


def action_delta_norm(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a.detach() - b.detach()).reshape(a.shape[0], -1)
    return float(d.norm(dim=-1).mean().item())


def episode_done(prev_transition: Optional[MutableMapping[str, Any]]) -> bool:
    if prev_transition is None:
        return False
    term = prev_transition.get("terminated")
    trunc = prev_transition.get("truncated")
    if term is None and trunc is None:
        return False
    done = False
    if term is not None:
        t = torch.as_tensor(term).reshape(-1)
        done = bool((t > 0.5).any().item()) if t.numel() else False
    if trunc is not None:
        u = torch.as_tensor(trunc).reshape(-1)
        done = done or (bool((u > 0.5).any().item()) if u.numel() else False)
    return done


def last_reward(prev_transition: Optional[MutableMapping[str, Any]]) -> Optional[float]:
    if prev_transition is None or "reward" not in prev_transition:
        return None
    r = torch.as_tensor(prev_transition["reward"]).reshape(-1).float()
    if r.numel() == 0:
        return None
    return float(r[0].item())


class RolloutExploreController:
    """Base: only mutates executed rollout actions; never Actor/Critic parameters."""

    method_name: str = "none"
    # If True, sample_actions must skip ζ and call apply_replace (SDER/LCER).
    replaces_zeta: bool = False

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
        del features, mean, std, temperature, actor, device
        raise NotImplementedError(f"{self.method_name} does not implement apply_replace")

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
        del observations, mean, std, noise, temperature, actor, critic, prev_transition, device
        return baseline_actions, {}

    def state_dict(self) -> dict[str, Any]:
        return {"method": self.method_name}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        del state
