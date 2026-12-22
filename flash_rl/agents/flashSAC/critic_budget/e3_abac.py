"""E3: Adaptive Budget Allocation for Critic Updates (0/1/2 steps + tokens)."""

from __future__ import annotations

from typing import Any

from flash_rl.agents.flashSAC.critic_budget.common import (
    BudgetTracker,
    CriticBudgetController,
    ResidualState,
)


class ABAC(CriticBudgetController):
    method_name = "critic_budget_e3_abac"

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
        self.token_income = float(kw.get("token_income", 0.75))
        self.token_max = float(kw.get("token_max", 2.0))
        self.tokens = 0.0
        self.budget_debt = 0.0
        self.extra_update_count = 0

    def plan(self, *, do_actor_update: bool, update_step: int) -> tuple[int, dict[str, float]]:
        del update_step
        self.tracker.begin_call()
        # Income each env training call
        self.tokens = min(self.token_max, self.tokens + self.token_income)

        n, reason = 1, 14.0

        if self.residual.in_warmup or not self.residual.calibrated:
            n, reason = 1, 10.0  # warmup: exactly 1, no skip, no extra
        elif do_actor_update and self.tracker.force_update_on_actor_step:
            # At least 1; maybe 2 if high error and tokens allow
            n, reason = 1, 1.0
            if (self.residual.high_error() or self.residual.rising_error()) and self.tokens >= 2.0:
                n, reason = 2, 21.0  # actor_due_plus_extra
        elif self.residual.high_error() or self.residual.rising_error():
            if self.tokens >= 2.0:
                n, reason = 2, 22.0  # high_error_double
            elif self.tokens >= 1.0:
                n, reason = 1, 12.0
            else:
                # Insufficient tokens: still try 1 with debt if actor-like force not needed
                n, reason = 1, 23.0  # forced_single_low_token
        elif (
            self.residual.low_error()
            and self.residual.plateau_ready()
            and not do_actor_update
            and self.tracker.can_skip(do_actor_update=False)
        ):
            # Skip only if we can afford (tokens stay) and not behind long-term UTD
            projected = float(self.tracker.critic_steps) / float(max(self.tracker.env_calls, 1))
            if projected >= self.tracker.target_update_ratio or self.tracker.ahead():
                n, reason = 0, 20.0
            else:
                n, reason = 1, 13.0
        else:
            n, reason = 1, 14.0

        # Cap at 2; never exceed tokens+limited debt on actor_due
        n = int(min(2, max(0, n)))
        if do_actor_update and n == 0:
            n, reason = 1, 1.0

        # Token accounting
        cost = float(n)
        if cost > self.tokens:
            debt = cost - self.tokens
            # Allow limited debt only when actor_due forced a step
            if do_actor_update and n >= 1:
                self.budget_debt += debt
                self.tokens = 0.0
            else:
                # Cannot afford: reduce n
                n = int(min(n, int(self.tokens))) if self.tokens >= 1.0 else (1 if do_actor_update else 0)
                cost = float(n)
                self.tokens = max(0.0, self.tokens - cost)
                reason = 24.0  # token_capped
        else:
            self.tokens -= cost

        if n == 2:
            self.extra_update_count += 1

        self.tracker.record(n)
        stats = {**self.tracker.stats(), **self.residual.stats()}
        stats["critic_budget/trigger_reason"] = float(reason)
        stats["critic_budget/planned_steps"] = float(n)
        stats["critic_budget/token_balance"] = float(self.tokens)
        stats["critic_budget/budget_debt"] = float(self.budget_debt)
        stats["critic_budget/extra_update_count"] = float(self.extra_update_count)
        return n, stats

    def observe(self, critic_info: dict[str, Any]) -> None:
        dm = critic_info.get("critic/D_mean")
        dt = critic_info.get("critic/D_tail")
        if dm is None or dt is None:
            return
        self.residual.observe(
            d_mean=float(dm.item() if hasattr(dm, "item") else dm),
            d_tail=float(dt.item() if hasattr(dt, "item") else dt),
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
            "tokens": self.tokens,
            "budget_debt": self.budget_debt,
            "extra_update_count": self.extra_update_count,
            "thr_d_mean_low": self.residual.thr_d_mean_low,
            "thr_d_mean_high": self.residual.thr_d_mean_high,
            "thr_d_tail_low": self.residual.thr_d_tail_low,
            "thr_d_tail_high": self.residual.thr_d_tail_high,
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
        self.tokens = float(state.get("tokens", 0.0))
        self.budget_debt = float(state.get("budget_debt", 0.0))
        self.extra_update_count = int(state.get("extra_update_count", 0))
        for k in ("thr_d_mean_low", "thr_d_mean_high", "thr_d_tail_low", "thr_d_tail_high"):
            if k in state:
                setattr(self.residual, k, float(state[k]))
        hist = state.get("update_count_hist") or {}
        self.tracker.update_count_hist = {int(k): int(v) for k, v in hist.items()}
