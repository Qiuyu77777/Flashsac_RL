"""Factory for critic budget controllers."""

from __future__ import annotations

from typing import Any, Optional

from flash_rl.agents.flashSAC.critic_budget.common import CriticBudgetController
from flash_rl.agents.flashSAC.critic_budget.e0_fixed import FixedUTD075
from flash_rl.agents.flashSAC.critic_budget.e1_dbr_etcu import DBRETCU
from flash_rl.agents.flashSAC.critic_budget.e2_dccg import DCCG
from flash_rl.agents.flashSAC.critic_budget.e3_abac import ABAC


def build_critic_budget_controller(cfg: Any) -> Optional[CriticBudgetController]:
    method = str(getattr(cfg, "critic_budget_method", "none") or "none").strip().lower()
    if method in ("", "none", "off", "false"):
        return None

    common = dict(
        warmup_updates=int(getattr(cfg, "critic_budget_warmup_updates", 10000)),
        ema_decay=float(getattr(cfg, "critic_budget_ema_decay", 0.1)),
        history_window=int(getattr(cfg, "critic_budget_history_window", 8)),
        low_quantile=float(getattr(cfg, "critic_budget_low_quantile", 0.30)),
        high_quantile=float(getattr(cfg, "critic_budget_high_quantile", 0.70)),
        plateau_relative_tolerance=float(getattr(cfg, "critic_budget_plateau_relative_tolerance", 0.01)),
        plateau_patience=int(getattr(cfg, "critic_budget_plateau_patience", 3)),
        target_update_ratio=float(getattr(cfg, "critic_budget_target_update_ratio", 0.75)),
        max_consecutive_skips=int(getattr(cfg, "critic_budget_max_consecutive_skips", 1)),
        force_update_on_actor_step=bool(getattr(cfg, "critic_budget_force_update_on_actor_step", True)),
    )

    if method in ("critic_budget_e0_fixed075", "e0", "e0_fixed075", "fixed_utd_075"):
        return FixedUTD075(
            target_update_ratio=common["target_update_ratio"],
            force_update_on_actor_step=common["force_update_on_actor_step"],
        )
    if method in ("critic_budget_e1_dbr_etcu", "e1", "e1_dbr_etcu", "dbr_etcu"):
        return DBRETCU(**common)
    if method in ("critic_budget_e2_dccg", "e2", "e2_dccg", "dccg"):
        return DCCG(**common)
    if method in ("critic_budget_e3_abac", "e3", "e3_abac", "abac"):
        return ABAC(
            **common,
            token_income=float(getattr(cfg, "critic_budget_token_income", 0.75)),
            token_max=float(getattr(cfg, "critic_budget_token_max", 2.0)),
        )
    raise ValueError(
        f"Unknown critic_budget_method={method!r}. "
        "Expected none|critic_budget_e0_fixed075|critic_budget_e1_dbr_etcu|"
        "critic_budget_e2_dccg|critic_budget_e3_abac"
    )
