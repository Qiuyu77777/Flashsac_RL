"""Shared helpers for rollout / experience-quality evaluation weights."""

from __future__ import annotations

from typing import Any, Optional

import torch


def mean_normalize(w: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Keep mean weight ≈ 1 so Critic gradient scale matches unweighted CE."""
    w = w.to(dtype=torch.float32)
    return w / w.mean().clamp_min(eps)


def clip_weight(w: torch.Tensor, w_min: float, w_max: float) -> torch.Tensor:
    return torch.clamp(w, min=float(w_min), max=float(w_max))


def weight_stats(w: torch.Tensor, low_thresh: float = 0.25) -> dict[str, float]:
    wf = w.detach().float().reshape(-1)
    if wf.numel() == 0:
        return {
            "rollout_eval/w_mean": 0.0,
            "rollout_eval/w_std": 0.0,
            "rollout_eval/w_p10": 0.0,
            "rollout_eval/w_p50": 0.0,
            "rollout_eval/w_p90": 0.0,
            "rollout_eval/w_low_frac": 0.0,
            "rollout_eval/w_min_hit": 0.0,
            "rollout_eval/w_max_hit": 0.0,
        }
    qs = torch.quantile(wf, torch.tensor([0.1, 0.5, 0.9], device=wf.device))
    return {
        "rollout_eval/w_mean": float(wf.mean().item()),
        "rollout_eval/w_std": float(wf.std(unbiased=False).item()),
        "rollout_eval/w_p10": float(qs[0].item()),
        "rollout_eval/w_p50": float(qs[1].item()),
        "rollout_eval/w_p90": float(qs[2].item()),
        "rollout_eval/w_low_frac": float((wf < float(low_thresh)).float().mean().item()),
        "rollout_eval/w_min": float(wf.min().item()),
        "rollout_eval/w_max": float(wf.max().item()),
    }


def score_stats(x: torch.Tensor, prefix: str) -> dict[str, float]:
    xf = x.detach().float().reshape(-1)
    if xf.numel() == 0:
        return {f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0, f"{prefix}_p10": 0.0, f"{prefix}_p50": 0.0, f"{prefix}_p90": 0.0}
    qs = torch.quantile(xf, torch.tensor([0.1, 0.5, 0.9], device=xf.device))
    return {
        f"{prefix}_mean": float(xf.mean().item()),
        f"{prefix}_std": float(xf.std(unbiased=False).item()),
        f"{prefix}_p10": float(qs[0].item()),
        f"{prefix}_p50": float(qs[1].item()),
        f"{prefix}_p90": float(qs[2].item()),
    }


def attach_critic_weight(batch: dict[str, Any], w: torch.Tensor, w_min: float, w_max: float) -> dict[str, float]:
    """Write clipped + mean-normalized critic_weight; leave sample_weight untouched.

    Order: clip → mean-normalize → clip again so the non-zero floor survives normalization.
    """
    w = clip_weight(w.reshape(-1), w_min, w_max)
    w = mean_normalize(w)
    w = clip_weight(w, w_min, w_max)
    batch["critic_weight"] = w
    stats = weight_stats(w, low_thresh=max(w_min * 1.05, 0.25))
    stats["rollout_eval/w_floor"] = float(w_min)
    stats["rollout_eval/w_ceil"] = float(w_max)
    return stats


class RolloutEvalController:
    """Base controller: mutate batch before Critic; optional post hook."""

    method_name: str = "none"

    def needs_traj_meta(self) -> bool:
        return False

    def before_critic(
        self,
        batch: dict[str, Any],
        *,
        critic: Any,
        target_critic: Any,
        actor: Any,
        temperature: Any,
        buffer: Any,
        device: torch.device,
        gamma: float,
        n_step: int,
        min_v: float,
        max_v: float,
        num_bins: int,
    ) -> dict[str, float]:
        return {}

    def after_critic(
        self,
        batch: dict[str, Any],
        *,
        per_sample_ce: Optional[torch.Tensor],
    ) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return
