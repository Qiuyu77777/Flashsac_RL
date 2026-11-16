"""KL-Backtrack: TRPO-style reject (skip update) if no α meets KL budget."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.actor_opt.common import get_actor_mean_std
from flash_rl.agents.flashSAC.actor_opt.kl_core import run_kl_line_search
from flash_rl.agents.utils.network import Network


class KLBacktrack:
    """Differs from original KL: on_fail=skip (restore params+Adam, α=0)."""

    method_name = "kl_backtrack"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        kl_threshold: float = 0.05,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
    ):
        self.kl_threshold = float(kl_threshold)
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)

        self.n_updates = 0
        self.n_accepted = 0
        self.n_skipped = 0
        self.n_backtracks = 0  # tries > 1 and eventually accepted
        self.sum_tries = 0
        self.sum_extra_fwd = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLBacktrack missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 6.0,
            "actor_opt/kl_threshold": self.kl_threshold,
            "actor_opt/alpha_init": 1.0,
        }

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLBacktrack missing snapshot")

        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=self.kl_threshold,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail="skip",
            metric="mean",
        )

        self.n_updates += 1
        self.sum_tries += res.tries
        self.sum_extra_fwd += res.extra_forwards
        if res.skipped:
            self.n_skipped += 1
        elif res.accepted:
            self.n_accepted += 1
            if res.tries > 1:
                self.n_backtracks += 1

        # pad trial kl logs (up to 4)
        trial_logs = {}
        for i, k in enumerate(res.trial_kls[:4]):
            trial_logs[f"actor_opt/kl_trial_{i}"] = float(k) if k == k else -1.0

        info = {
            "actor_opt/kl": res.accepted_kl,
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/alpha_final": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_triggered": 0.0
            if res.accepted and abs(res.alpha - 1.0) < 1e-12
            else 1.0,
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/kl_skipped": 1.0 if res.skipped else 0.0,
            "actor_opt/accept_rate": float(self.n_accepted) / max(1, self.n_updates),
            "actor_opt/skip_rate": float(self.n_skipped) / max(1, self.n_updates),
            "actor_opt/backtrack_rate": float(self.n_backtracks) / max(1, self.n_updates),
            "actor_opt/avg_tries": float(self.sum_tries) / max(1, self.n_updates),
            "actor_opt/extra_forwards": float(res.extra_forwards),
            "actor_opt/extra_forwards_cum": float(self.sum_extra_fwd),
            **trial_logs,
        }
        self._obs = None
        self._old_mean = None
        self._old_std = None
        return info

    def after_step(self, actor: Network) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "n_updates": self.n_updates,
            "n_accepted": self.n_accepted,
            "n_skipped": self.n_skipped,
            "n_backtracks": self.n_backtracks,
            "sum_tries": self.sum_tries,
            "sum_extra_fwd": self.sum_extra_fwd,
            "kl_threshold": self.kl_threshold,
            "max_tries": self.max_tries,
            "shrink": self.shrink,
            "alpha_min": self.alpha_min,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_accepted = int(state.get("n_accepted", 0))
        self.n_skipped = int(state.get("n_skipped", 0))
        self.n_backtracks = int(state.get("n_backtracks", 0))
        self.sum_tries = int(state.get("sum_tries", 0))
        self.sum_extra_fwd = int(state.get("sum_extra_fwd", 0))
