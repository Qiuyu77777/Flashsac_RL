"""Critic optimizer.step budget scheduling (innovation 3; default off)."""

from flash_rl.agents.flashSAC.critic_budget.base import build_critic_budget_controller

__all__ = ["build_critic_budget_controller"]
