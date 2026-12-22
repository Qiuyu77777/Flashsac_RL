"""E0: Fixed-UTD-0.75 deterministic schedule with actor-due forcing."""

from __future__ import annotations

from typing import Any

from flash_rl.agents.flashSAC.critic_budget.common import BudgetTracker, CriticBudgetController


class FixedUTD075(CriticBudgetController):
    """Period-4 schedule: critic on steps where (step%4)!=1; UTD→0.75.

    step%4 | actor_due | critic
      0    | yes       | yes
      1    | no        | skip
      2    | yes       | yes
      3    | no        | yes
    """

    method_name = "critic_budget_e0_fixed075"

    def __init__(self, *, target_update_ratio: float = 0.75, force_update_on_actor_step: bool = True):
        self.tracker = BudgetTracker(
            target_update_ratio=target_update_ratio,
            max_consecutive_skips=10**9,  # schedule is hard; no adaptive skip cap
            force_update_on_actor_step=force_update_on_actor_step,
        )

    def plan(self, *, do_actor_update: bool, update_step: int) -> tuple[int, dict[str, float]]:
        self.tracker.begin_call()
        phase = int(update_step) % 4
        if self.tracker.force_update_on_actor_step and do_actor_update:
            n = 1
            reason = 1.0  # actor_due
        elif phase == 1:
            n = 0
            reason = 2.0  # fixed_skip
        else:
            n = 1
            reason = 3.0  # fixed_update
        # Safety: never skip on actor_due even if phase somehow disagrees
        if do_actor_update and n == 0:
            n = 1
            reason = 1.0
        self.tracker.record(n)
        stats = self.tracker.stats()
        stats["critic_budget/trigger_reason"] = reason
        stats["critic_budget/planned_steps"] = float(n)
        return n, stats

    def on_ema(self) -> None:
        self.tracker.on_ema()

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "env_calls": self.tracker.env_calls,
            "critic_steps": self.tracker.critic_steps,
            "ema_calls": self.tracker.ema_calls,
            "skip_count": self.tracker.skip_count,
            "update_count_hist": dict(self.tracker.update_count_hist),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.tracker.env_calls = int(state.get("env_calls", 0))
        self.tracker.critic_steps = int(state.get("critic_steps", 0))
        self.tracker.ema_calls = int(state.get("ema_calls", 0))
        self.tracker.skip_count = int(state.get("skip_count", 0))
        hist = state.get("update_count_hist") or {}
        self.tracker.update_count_hist = {int(k): int(v) for k, v in hist.items()}
