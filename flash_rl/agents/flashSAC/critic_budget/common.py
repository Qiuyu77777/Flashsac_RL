"""Shared types and residual helpers for critic budget scheduling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Optional

import torch


class CriticBudgetController(ABC):
    """Decides how many Critic optimizer.step calls to run this agent.update()."""

    method_name: str = "none"

    @abstractmethod
    def plan(self, *, do_actor_update: bool, update_step: int) -> tuple[int, dict[str, float]]:
        """Return (n_critic_steps in {0,1,2}, log stats). Called before critic loop."""

    def observe(self, critic_info: dict[str, Any]) -> None:
        """Ingest residuals from a completed update_critic forward+step."""

    def on_ema(self) -> None:
        """Called once per agent.update after the single EMA call."""

    def state_dict(self) -> dict[str, Any]:
        return {"method": self.method_name}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        del state


def quantile_threshold(history: deque[float], q: float, default: float) -> float:
    if not history:
        return float(default)
    vals = sorted(history)
    if len(vals) == 1:
        return float(vals[0])
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return float(vals[idx])


class BudgetTracker:
    """Long-horizon UTD ≈ target_ratio with skip/force bias; max consecutive skips."""

    def __init__(
        self,
        *,
        target_update_ratio: float = 0.75,
        max_consecutive_skips: int = 1,
        force_update_on_actor_step: bool = True,
    ):
        self.target_update_ratio = float(target_update_ratio)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.force_update_on_actor_step = bool(force_update_on_actor_step)
        self.env_calls = 0
        self.critic_steps = 0
        self.consecutive_skips = 0
        self.ema_calls = 0
        self.skip_count = 0
        self.update_count_hist = {0: 0, 1: 0, 2: 0}

    def begin_call(self) -> None:
        self.env_calls += 1

    def expected_steps(self) -> float:
        return self.target_update_ratio * float(self.env_calls)

    def ahead(self) -> bool:
        return float(self.critic_steps) > self.expected_steps() + 0.5

    def behind(self) -> bool:
        return float(self.critic_steps) < self.expected_steps() - 0.5

    def can_skip(self, *, do_actor_update: bool) -> bool:
        if self.force_update_on_actor_step and do_actor_update:
            return False
        if self.consecutive_skips >= self.max_consecutive_skips:
            return False
        if self.behind():
            return False
        return True

    def force_due_to_budget(self) -> bool:
        return self.behind()

    def record(self, n: int) -> None:
        n = int(n)
        assert 0 <= n <= 2
        self.critic_steps += n
        self.update_count_hist[n] = self.update_count_hist.get(n, 0) + 1
        if n == 0:
            self.consecutive_skips += 1
            self.skip_count += 1
        else:
            self.consecutive_skips = 0

    def on_ema(self) -> None:
        self.ema_calls += 1

    def stats(self) -> dict[str, float]:
        utd = float(self.critic_steps) / max(float(self.env_calls), 1.0)
        skip_ratio = float(self.skip_count) / max(float(self.env_calls), 1.0)
        return {
            "critic_budget/env_calls": float(self.env_calls),
            "critic_budget/critic_optimizer_steps": float(self.critic_steps),
            "critic_budget/actual_UTD": utd,
            "critic_budget/skip_ratio": skip_ratio,
            "critic_budget/target_ema_count": float(self.ema_calls),
            "critic_budget/consecutive_skips": float(self.consecutive_skips),
            "critic_budget/zero_update_count": float(self.update_count_hist.get(0, 0)),
            "critic_budget/one_update_count": float(self.update_count_hist.get(1, 0)),
            "critic_budget/two_update_count": float(self.update_count_hist.get(2, 0)),
        }


class ResidualState:
    """Warmup calibration + EMA + plateau tracking for D_mean / D_tail (+ optional JS)."""

    def __init__(
        self,
        *,
        warmup_updates: int = 10000,
        ema_decay: float = 0.1,
        history_window: int = 8,
        low_quantile: float = 0.30,
        high_quantile: float = 0.70,
        plateau_relative_tolerance: float = 0.01,
        plateau_patience: int = 3,
    ):
        self.warmup_updates = int(warmup_updates)
        self.ema_decay = float(ema_decay)
        self.history_window = int(history_window)
        self.low_quantile = float(low_quantile)
        self.high_quantile = float(high_quantile)
        self.plateau_relative_tolerance = float(plateau_relative_tolerance)
        self.plateau_patience = int(plateau_patience)

        self.completed_updates = 0
        self.warmup_d_mean: list[float] = []
        self.warmup_d_tail: list[float] = []
        self.warmup_js_mean: list[float] = []
        self.warmup_js_tail: list[float] = []

        self.d_mean_ema: Optional[float] = None
        self.d_tail_ema: Optional[float] = None
        self.js_mean_ema: Optional[float] = None
        self.js_tail_ema: Optional[float] = None

        self.recent_d_mean: deque[float] = deque(maxlen=history_window)
        self.recent_d_tail: deque[float] = deque(maxlen=history_window)
        self.plateau_count = 0

        self.thr_d_mean_low = 0.0
        self.thr_d_mean_high = 0.0
        self.thr_d_tail_low = 0.0
        self.thr_d_tail_high = 0.0
        self.thr_js_mean_low = 0.0
        self.thr_js_tail_high = 0.0
        self.calibrated = False

        self.last_d_mean: Optional[float] = None
        self.last_d_tail: Optional[float] = None
        self.last_js_mean: Optional[float] = None
        self.last_js_tail: Optional[float] = None

    @property
    def in_warmup(self) -> bool:
        return self.completed_updates < self.warmup_updates

    def _ema(self, prev: Optional[float], x: float) -> float:
        if prev is None:
            return float(x)
        a = self.ema_decay
        return (1.0 - a) * float(prev) + a * float(x)

    def observe(
        self,
        *,
        d_mean: float,
        d_tail: float,
        js_mean: Optional[float] = None,
        js_tail: Optional[float] = None,
    ) -> None:
        self.completed_updates += 1
        self.last_d_mean = float(d_mean)
        self.last_d_tail = float(d_tail)
        self.d_mean_ema = self._ema(self.d_mean_ema, d_mean)
        self.d_tail_ema = self._ema(self.d_tail_ema, d_tail)
        self.recent_d_mean.append(float(d_mean))
        self.recent_d_tail.append(float(d_tail))

        if js_mean is not None:
            self.last_js_mean = float(js_mean)
            self.js_mean_ema = self._ema(self.js_mean_ema, js_mean)
        if js_tail is not None:
            self.last_js_tail = float(js_tail)
            self.js_tail_ema = self._ema(self.js_tail_ema, js_tail)

        if self.completed_updates <= self.warmup_updates:
            self.warmup_d_mean.append(float(d_mean))
            self.warmup_d_tail.append(float(d_tail))
            if js_mean is not None:
                self.warmup_js_mean.append(float(js_mean))
            if js_tail is not None:
                self.warmup_js_tail.append(float(js_tail))
            if self.completed_updates == self.warmup_updates:
                self._finalize_calibration()

        # Plateau: recent window relative range small and below low thresholds (after calib)
        if self.calibrated and len(self.recent_d_mean) >= min(3, self.history_window):
            dm = list(self.recent_d_mean)
            mid = sum(dm) / len(dm)
            rel = (max(dm) - min(dm)) / max(abs(mid), 1e-8)
            low_ok = (
                float(d_mean) <= self.thr_d_mean_low * (1.0 + self.plateau_relative_tolerance)
                and float(d_tail) <= self.thr_d_tail_low * (1.0 + self.plateau_relative_tolerance)
            )
            if rel <= self.plateau_relative_tolerance and low_ok:
                self.plateau_count += 1
            else:
                self.plateau_count = 0
        else:
            self.plateau_count = 0

    def _finalize_calibration(self) -> None:
        self.thr_d_mean_low = quantile_threshold(
            deque(self.warmup_d_mean), self.low_quantile, default=0.0
        )
        self.thr_d_mean_high = quantile_threshold(
            deque(self.warmup_d_mean), self.high_quantile, default=1.0
        )
        self.thr_d_tail_low = quantile_threshold(
            deque(self.warmup_d_tail), self.low_quantile, default=0.0
        )
        self.thr_d_tail_high = quantile_threshold(
            deque(self.warmup_d_tail), self.high_quantile, default=1.0
        )
        if self.warmup_js_mean:
            self.thr_js_mean_low = quantile_threshold(
                deque(self.warmup_js_mean), self.low_quantile, default=0.0
            )
        if self.warmup_js_tail:
            self.thr_js_tail_high = quantile_threshold(
                deque(self.warmup_js_tail), self.high_quantile, default=1.0
            )
        self.calibrated = True

    def rising_error(self) -> bool:
        if self.d_mean_ema is None or self.last_d_mean is None:
            return False
        # Clear rise vs EMA
        return float(self.last_d_mean) > float(self.d_mean_ema) * (1.0 + 2.0 * self.plateau_relative_tolerance) + 1e-6

    def high_error(self) -> bool:
        if not self.calibrated or self.last_d_mean is None or self.last_d_tail is None:
            return False
        return (
            float(self.last_d_mean) >= self.thr_d_mean_high
            or float(self.last_d_tail) >= self.thr_d_tail_high
        )

    def low_error(self) -> bool:
        if not self.calibrated or self.last_d_mean is None or self.last_d_tail is None:
            return False
        return (
            float(self.last_d_mean) <= self.thr_d_mean_low
            and float(self.last_d_tail) <= self.thr_d_tail_low
        )

    def plateau_ready(self) -> bool:
        return self.plateau_count >= self.plateau_patience

    def js_blocks_skip(self) -> bool:
        """E2: high JS must update; low JS alone must not authorize skip."""
        if not self.calibrated or self.last_js_mean is None or self.last_js_tail is None:
            return True
        # Block skip if JS not in the "both low enough" region
        if float(self.last_js_mean) > self.thr_js_mean_low:
            return True
        if float(self.last_js_tail) > self.thr_js_tail_high:
            return True
        return False

    def stats(self) -> dict[str, float]:
        out = {
            "critic_budget/D_mean": float(self.last_d_mean or 0.0),
            "critic_budget/D_tail": float(self.last_d_tail or 0.0),
            "critic_budget/D_mean_EMA": float(self.d_mean_ema or 0.0),
            "critic_budget/D_tail_EMA": float(self.d_tail_ema or 0.0),
            "critic_budget/plateau_count": float(self.plateau_count),
            "critic_budget/warmup_done": 0.0 if self.in_warmup else 1.0,
            "critic_budget/completed_critic_updates_obs": float(self.completed_updates),
        }
        if self.last_js_mean is not None:
            out["critic_budget/JS_mean"] = float(self.last_js_mean)
            out["critic_budget/JS_tail"] = float(self.last_js_tail or 0.0)
            out["critic_budget/JS_mean_EMA"] = float(self.js_mean_ema or 0.0)
            out["critic_budget/JS_tail_EMA"] = float(self.js_tail_ema or 0.0)
        return out


@torch.no_grad()
def distributional_residuals(
    *,
    target_probs: torch.Tensor,  # (B, bins) detached preferred
    pred_log_probs: torch.Tensor,  # (2, B, bins)
) -> dict[str, torch.Tensor]:
    """d = KL(p||q) = CE(p,q) - H(p); JS between twin predictive distributions."""
    p = target_probs.detach().clamp_min(1e-8)
    p = p / p.sum(dim=-1, keepdim=True)
    log_p = p.log()
    H = -(p * log_p).sum(dim=-1)  # (B,)
    # CE per head
    ce = -(p.unsqueeze(0) * pred_log_probs.detach()).sum(dim=-1)  # (2, B)
    kl = ce - H.unsqueeze(0)  # (2, B)
    kl = kl.clamp_min(0.0)
    d_mean = 0.5 * (kl[0].mean() + kl[1].mean())
    d_tail = torch.maximum(
        torch.quantile(kl[0].float(), 0.90),
        torch.quantile(kl[1].float(), 0.90),
    )

    log_q1 = pred_log_probs[0].detach()
    log_q2 = pred_log_probs[1].detach()
    q1 = log_q1.exp().clamp_min(1e-8)
    q2 = log_q2.exp().clamp_min(1e-8)
    q1 = q1 / q1.sum(dim=-1, keepdim=True)
    q2 = q2 / q2.sum(dim=-1, keepdim=True)
    m = 0.5 * (q1 + q2)
    log_m = m.clamp_min(1e-8).log()
    js = 0.5 * ((q1 * (q1.log() - log_m)).sum(-1) + (q2 * (q2.log() - log_m)).sum(-1))
    js = js.clamp_min(0.0)
    js_mean = js.mean()
    js_tail = torch.quantile(js.float(), 0.90)
    return {
        "D_mean": d_mean,
        "D_tail": d_tail,
        "JS_mean": js_mean,
        "JS_tail": js_tail,
    }
