"""DGAS-SchemeB-Reconstruction.

Actor-side interpolation between min-Q and mean-Q. This is not a recovered
Server B source file: the historical notes only fix λ_max=0.5 and the
qualitative rule "small disagreement → softer Q, large disagreement → min".
The λ formulas below are the reconstruction used for D1–D4.

Critic targets, critic loss, temperature, and replay sampling are untouched.
λ is computed from detached Q values and must not receive gradient.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

SIGNALS = ("off", "rel", "abs", "ema", "calibrated", "stable")
_OFF_TOKENS = ("", "off", "none", "false", "0", "no")


def normalize_dgas_signal(signal: object) -> str | None:
    """Return a DGAS signal name, or None when the actor should use min-Q.

    YAML 1.1 parses an unquoted `off` as boolean false. Scripts that never
    override dgas_signal therefore used to arrive here as the string "false".
    """
    if isinstance(signal, bool):
        if signal:
            raise ValueError(
                "dgas_signal=true is ambiguous; use rel, abs, ema, or calibrated"
            )
        return None
    if signal is None:
        return None
    key = str(signal).lower().strip()
    if key in _OFF_TOKENS:
        return None
    if key not in SIGNALS:
        raise ValueError(f"Unknown dgas signal {signal!r}")
    return key


class DGASState:
    def __init__(
        self,
        signal: str = "rel",
        *,
        lambda_max: float = 0.5,
        ema_rho: float = 0.99,
        eps: float = 1e-6,
        td_beta: float = 0.01,
        td_slow_beta: float = 0.001,
    ):
        key = signal.lower().strip()
        if key not in SIGNALS:
            raise ValueError(f"Unknown dgas signal {signal!r}")
        self.signal = key
        self.lambda_max = float(lambda_max)
        self.ema_rho = float(ema_rho)
        self.eps = float(eps)
        self.td_beta = float(td_beta)
        self.td_slow_beta = float(td_slow_beta)
        self.u_ema = 0.0
        self.u_ema_ready = False
        self.td_ema = 1.0
        self.td_slow = 1.0
        self.td_ready = False

    def observe_td(self, residual: float) -> None:
        """Ingest a detached critic residual from the previous update. Does not train."""
        value = float(residual)
        if not math.isfinite(value) or value < 0.0:
            return
        if not self.td_ready:
            self.td_ema = value
            self.td_slow = value
            self.td_ready = True
            return
        b = self.td_beta
        self.td_ema = (1.0 - b) * self.td_ema + b * value
        bs = self.td_slow_beta
        self.td_slow = (1.0 - bs) * self.td_slow + bs * value

    @torch.no_grad()
    def forward(self, q1: Tensor, q2: Tensor) -> tuple[float, dict[str, float]]:
        q1 = q1.detach().reshape(-1).float()
        q2 = q2.detach().reshape(-1).float()
        diff = (q1 - q2).abs()
        rel = diff / (q1.abs() + q2.abs() + self.eps)
        u_rel = float(rel.mean().item())
        u_abs = float(diff.mean().item())
        prev_u = self.u_ema if self.u_ema_ready else u_rel
        if not self.u_ema_ready:
            self.u_ema = u_rel
            self.u_ema_ready = True
        else:
            rho = self.ema_rho
            self.u_ema = rho * self.u_ema + (1.0 - rho) * u_rel
        norm = self.td_ema / (self.td_slow + self.eps)

        if self.signal == "off":
            u = 0.0
            lam = 0.0
        elif self.signal == "rel":
            u = u_rel
            lam = self.lambda_max / (1.0 + u)
        elif self.signal == "abs":
            u = u_abs
            lam = self.lambda_max / (1.0 + u)
        elif self.signal == "ema":
            u = self.u_ema
            lam = self.lambda_max / (1.0 + u)
        elif self.signal == "stable":
            # Scale-free: compare this batch with the run's own disagreement.
            # The mix toward mean Q is capped at 1/2, so a seed whose critics
            # merely agree cannot jump all the way to the optimistic mean.
            u = u_rel / (prev_u + self.eps)
            excess = max(0.0, u - 1.0)
            weight = 0.5 / (1.0 + excess)
            lam = weight * self.lambda_max
        else:
            u = u_rel * norm
            lam = self.lambda_max / (1.0 + u)

        if not math.isfinite(lam):
            lam = 0.0
        lam = float(min(self.lambda_max, max(0.0, lam)))
        # Soft regime: relative disagreement small enough that a rel-gate would stay near λ_max.
        active = float((rel < 0.05).float().mean().item())
        info = {
            "dgas/q1": float(q1.mean().item()),
            "dgas/q2": float(q2.mean().item()),
            "dgas/q_min": float(torch.minimum(q1, q2).mean().item()),
            "dgas/q_mean": float((0.5 * (q1 + q2)).mean().item()),
            "dgas/dis_abs": u_abs,
            "dgas/dis_rel": u_rel,
            "dgas/dis_ema": float(self.u_ema),
            "dgas/td_ema": float(self.td_ema),
            "dgas/td_norm": float(norm),
            "dgas/lambda": lam,
            "dgas/active_frac": active,
            "dgas/signal_u": float(u),
        }
        return lam, info

    def state_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "u_ema": self.u_ema,
            "u_ema_ready": self.u_ema_ready,
            "td_ema": self.td_ema,
            "td_slow": self.td_slow,
            "td_ready": self.td_ready,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.u_ema = float(state.get("u_ema", 0.0))
        self.u_ema_ready = bool(state.get("u_ema_ready", False))
        self.td_ema = float(state.get("td_ema", 1.0))
        self.td_slow = float(state.get("td_slow", 1.0))
        self.td_ready = bool(state.get("td_ready", False))


def actor_q(q1: Tensor, q2: Tensor, lam: float, lambda_max: float = 0.5) -> Tensor:
    """Interpolate min-Q and mean-Q.

    The written one-line form Q_min + λ(Q_mean-Q_min) makes λ=0.5 the midpoint,
    which contradicts the stated endpoint "λ=λ_max=0.5 is the mean". The mixing
    weight is therefore λ/λ_max, so λ=0 is min and λ=λ_max is the mean.
    """
    if q1.shape != q2.shape:
        raise ValueError(f"Q shape mismatch {q1.shape} vs {q2.shape}")
    q_min = torch.minimum(q1, q2)
    q_mean = 0.5 * (q1 + q2)
    if lambda_max <= 0.0:
        weight = 0.0
    else:
        weight = float(lam) / float(lambda_max)
    weight = min(1.0, max(0.0, weight))
    return q_min + weight * (q_mean - q_min)
