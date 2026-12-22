"""Shared helpers for SDER / LCER: ζ-RMS calibration and feature-space noise matrices."""

from __future__ import annotations

from typing import Optional

import torch


def calibrate_delta_to_zeta_rms(
    delta: torch.Tensor,
    std: torch.Tensor,
    temperature: float,
    *,
    scale_min: float = 0.25,
    scale_max: float = 4.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-action-dim scale so RMS(delta) ≈ RMS(std * ε * T) with ε~N(0,1) ⇒ |std|*T.

    Returns calibrated delta and the per-dim scale factors used (broadcastable).
    """
    # delta, std: (B, A)
    target = (std.detach().abs() * float(temperature)).clamp_min(eps)
    cur = delta.detach().pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(eps)  # (1, A)
    scale = (target.mean(dim=0, keepdim=True) / cur).clamp(scale_min, scale_max)
    return delta * scale, scale


def sample_gaussian_matrix(
    rows: int,
    cols: int,
    device: torch.device,
    *,
    normalize_rows: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Sample P ~ N(0,1); optionally L2-normalize rows for covariance stability."""
    p = torch.randn(rows, cols, device=device)
    if normalize_rows:
        p = p / p.norm(dim=1, keepdim=True).clamp_min(eps)
    return p


class NoiseStatsTracker:
    """Running stats for logging: RMS, autocorr, off-diagonal covariance energy."""

    def __init__(self, action_dim: int, device: torch.device, ema: float = 0.05):
        self.action_dim = int(action_dim)
        self.device = device
        self.ema = float(ema)
        self._prev: Optional[torch.Tensor] = None
        self._rms_ema = torch.zeros(action_dim, device=device)
        self._autocorr_ema = 0.0
        self._cov_offdiag_ema = 0.0
        self._cov_diag_ema = 0.0
        self.refresh_count = 0

    def update(self, delta: torch.Tensor, refreshed: bool) -> dict[str, float]:
        d = delta.detach()
        if d.dim() == 1:
            d = d.unsqueeze(0)
        # mean over batch
        d_mean = d.mean(dim=0)  # (A,)
        rms = d.pow(2).mean(dim=0).sqrt()
        self._rms_ema = (1.0 - self.ema) * self._rms_ema + self.ema * rms

        if self._prev is not None:
            num = (d_mean * self._prev).sum()
            den = (d_mean.norm() * self._prev.norm()).clamp_min(1e-6)
            ac = float((num / den).item())
            self._autocorr_ema = (1.0 - self.ema) * self._autocorr_ema + self.ema * ac
        self._prev = d_mean.clone()

        # Empirical cov of batch rows (or single); off-diag energy
        if d.shape[0] >= 2:
            c = d - d.mean(dim=0, keepdim=True)
            cov = (c.T @ c) / max(d.shape[0] - 1, 1)
        else:
            # outer product proxy for single-sample
            v = d_mean
            cov = torch.outer(v, v)
        diag = torch.diag(cov)
        off = cov - torch.diag(diag)
        off_e = float(off.pow(2).mean().item())
        diag_e = float(diag.pow(2).mean().item())
        self._cov_offdiag_ema = (1.0 - self.ema) * self._cov_offdiag_ema + self.ema * off_e
        self._cov_diag_ema = (1.0 - self.ema) * self._cov_diag_ema + self.ema * diag_e

        if refreshed:
            self.refresh_count += 1

        mean_rms = float(self._rms_ema.mean().item())
        # per-dim as flat logs (first 6 dims for HalfCheetah)
        stats: dict[str, float] = {
            "rollout_explore/noise_rms_mean": mean_rms,
            "rollout_explore/noise_temporal_autocorrelation": float(self._autocorr_ema),
            "rollout_explore/noise_cov_offdiag_energy": float(self._cov_offdiag_ema),
            "rollout_explore/noise_cov_diag_energy": float(self._cov_diag_ema),
            "rollout_explore/noise_cov_offdiag_ratio": float(
                self._cov_offdiag_ema / max(self._cov_diag_ema, 1e-12)
            ),
            "rollout_explore/noise_refresh_count": float(self.refresh_count),
        }
        for i in range(min(self.action_dim, 6)):
            stats[f"rollout_explore/noise_rms_dim{i}"] = float(self._rms_ema[i].item())
        return stats

    def state_dict(self) -> dict:
        return {
            "rms_ema": self._rms_ema.detach().cpu(),
            "autocorr_ema": float(self._autocorr_ema),
            "cov_offdiag_ema": float(self._cov_offdiag_ema),
            "cov_diag_ema": float(self._cov_diag_ema),
            "refresh_count": int(self.refresh_count),
            "prev": None if self._prev is None else self._prev.detach().cpu(),
        }

    def load_state_dict(self, state: dict) -> None:
        if "rms_ema" in state:
            self._rms_ema = state["rms_ema"].to(self.device)
        self._autocorr_ema = float(state.get("autocorr_ema", 0.0))
        self._cov_offdiag_ema = float(state.get("cov_offdiag_ema", 0.0))
        self._cov_diag_ema = float(state.get("cov_diag_ema", 0.0))
        self.refresh_count = int(state.get("refresh_count", 0))
        prev = state.get("prev", None)
        self._prev = None if prev is None else prev.to(self.device)
