"""E2: Dual-Critic Consensus Gating (residual + JS)."""

from __future__ import annotations

from typing import Any

from flash_rl.agents.flashSAC.critic_budget.common import (
    BudgetTracker,
    CriticBudgetController,
    ResidualState,
)


class DCCG(CriticBudgetController):
    method_name = "critic_budget_e2_dccg"

    def __init__(self, **kw: Any):
        self.residual = ResidualState(
            warmup_updates=int(kw.get("warmup_updates", 10000)),
            ema_decay=float(kw.get("ema_decay", 0.1)),
            history_window=int(kw.get("history_window", 8)),
            low_quantile=float(kw.get("low_quantile", 0.30)),
            high_quantile=float(kw.get("high_quantile", 0.70)),
            plateau_relative_tolerance=float(kw.get("plateau_relative_tolerance", 0.01)),
            plateau_patience=int(kw.get("plateau_patience", 3)),
        )
        self.tracker = BudgetTracker(
            target_update_ratio=float(kw.get("target_update_ratio", 0.75)),
            max_consecutive_skips=int(kw.get("max_consecutive_skips", 1)),
            force_update_on_actor_step=bool(kw.get("force_update_on_actor_step", True)),
        )

    def plan(self, *, do_actor_update: bool, update_step: int) -> tuple[int, dict[str, float]]:
        del update_step
        self.tracker.begin_call()
        n, reason = 1, 14.0

        if self.residual.in_warmup or not self.residual.calibrated:
            n, reason = 1, 10.0
        elif do_actor_update and self.tracker.force_update_on_actor_step:
            n, reason = 1, 1.0
        elif self.tracker.force_due_to_budget():
            n, reason = 1, 11.0
        elif self.residual.high_error() or self.residual.rising_error():
            n, reason = 1, 12.0
        elif self.residual.js_blocks_skip():
            # High JS or JS not in skip-safe region → must update.
            # Also: low JS alone never authorizes skip (need residual low+plateau too).
            n, reason = 1, 16.0  # js_gate_update
        else:
            # JS in skip-safe region; still require residual low + plateau + budget.
            candidate_skip = (
                self.residual.low_error()
                and self.residual.plateau_ready()
                and self.tracker.can_skip(do_actor_update=do_actor_update)
            )
            if candidate_skip:
                projected = float(self.tracker.critic_steps) / float(max(self.tracker.env_calls, 1))
                if projected >= self.tracker.target_update_ratio or self.tracker.ahead():
                    n, reason = 0, 20.0
                else:
                    n, reason = 1, 13.0
            else:
                n, reason = 1, 14.0

        if do_actor_update and n == 0:
            n, reason = 1, 1.0
        if n == 0 and not self.tracker.can_skip(do_actor_update=do_actor_update):
            n, reason = 1, 15.0

        self.tracker.record(n)
        stats = {**self.tracker.stats(), **self.residual.stats()}
        stats["critic_budget/trigger_reason"] = float(reason)
        stats["critic_budget/planned_steps"] = float(n)
        return n, stats

    def observe(self, critic_info: dict[str, Any]) -> None:
        dm = critic_info.get("critic/D_mean")
        dt = critic_info.get("critic/D_tail")
        jm = critic_info.get("critic/JS_mean")
        jt = critic_info.get("critic/JS_tail")
        if dm is None or dt is None:
            return

        def _f(x: Any) -> float:
            return float(x.item() if hasattr(x, "item") else x)

        self.residual.observe(
            d_mean=_f(dm),
            d_tail=_f(dt),
            js_mean=_f(jm) if jm is not None else None,
            js_tail=_f(jt) if jt is not None else None,
        )

    def on_ema(self) -> None:
        self.tracker.on_ema()

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "completed_updates": self.residual.completed_updates,
            "calibrated": self.residual.calibrated,
            "plateau_count": self.residual.plateau_count,
            "env_calls": self.tracker.env_calls,
            "critic_steps": self.tracker.critic_steps,
            "ema_calls": self.tracker.ema_calls,
            "skip_count": self.tracker.skip_count,
            "thr_d_mean_low": self.residual.thr_d_mean_low,
            "thr_d_mean_high": self.residual.thr_d_mean_high,
            "thr_d_tail_low": self.residual.thr_d_tail_low,
            "thr_d_tail_high": self.residual.thr_d_tail_high,
            "thr_js_mean_low": self.residual.thr_js_mean_low,
            "thr_js_tail_high": self.residual.thr_js_tail_high,
            "update_count_hist": dict(self.tracker.update_count_hist),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.residual.completed_updates = int(state.get("completed_updates", 0))
        self.residual.calibrated = bool(state.get("calibrated", False))
        self.residual.plateau_count = int(state.get("plateau_count", 0))
        self.tracker.env_calls = int(state.get("env_calls", 0))
        self.tracker.critic_steps = int(state.get("critic_steps", 0))
        self.tracker.ema_calls = int(state.get("ema_calls", 0))
        self.tracker.skip_count = int(state.get("skip_count", 0))
        for k in (
            "thr_d_mean_low",
            "thr_d_mean_high",
            "thr_d_tail_low",
            "thr_d_tail_high",
            "thr_js_mean_low",
            "thr_js_tail_high",
        ):
            if k in state:
                setattr(self.residual, k, float(state[k]))
        hist = state.get("update_count_hist") or {}
        self.tracker.update_count_hist = {int(k): int(v) for k, v in hist.items()}
