"""KL-Robust: constrain on mean + c*std/sqrt(B); log tail KL stats."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.actor_opt.common import get_actor_mean_std
from flash_rl.agents.flashSAC.actor_opt.kl_core import run_kl_line_search
from flash_rl.agents.utils.network import Network


class KLRobust:
    """Accept iff robust_kl ≤ δ (and optionally P95 ≤ p95_mult·δ).

    robust_kl is an empirical uncertainty-adjusted batch statistic, NOT a CI.
    """

    method_name = "kl_robust"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        kl_threshold: float = 0.05,
        robust_c: float = 1.0,
        also_p95_gate: bool = True,
        p95_mult: float = 3.0,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
        on_fail: str = "keep_min_alpha",
    ):
        self.kl_threshold = float(kl_threshold)
        self.robust_c = float(robust_c)
        self.also_p95_gate = bool(also_p95_gate)
        self.p95_mult = float(p95_mult)
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)
        self.on_fail = on_fail if on_fail in ("keep_min_alpha", "skip") else "keep_min_alpha"

        self.n_updates = 0
        self.n_constrained = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLRobust missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 7.0,
            "actor_opt/kl_threshold": self.kl_threshold,
            "actor_opt/robust_c": self.robust_c,
        }

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLRobust missing snapshot")

        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=self.kl_threshold,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail=self.on_fail,  # type: ignore[arg-type]
            metric="robust",
            robust_c=self.robust_c,
            also_p95_gate=self.also_p95_gate,
            p95_mult=self.p95_mult,
        )

        constrained = (not res.accepted) or (res.alpha < 1.0 - 1e-12) or res.skipped
        if constrained:
            self.n_constrained += 1
        self.n_updates += 1

        info: dict[str, float] = {
            "actor_opt/kl": res.accepted_kl,
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_triggered": 0.0
            if res.accepted and abs(res.alpha - 1.0) < 1e-12
            else 1.0,
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/kl_skipped": 1.0 if res.skipped else 0.0,
            "actor_opt/constrain_rate": float(self.n_constrained) / max(1, self.n_updates),
            "actor_opt/extra_forwards": float(res.extra_forwards),
        }
        if res.stats is not None:
            info.update(res.stats.as_log_dict())
            # mean vs robust gap highlights tail masking
            if res.stats.mean == res.stats.mean:
                info["actor_opt/kl_mean_vs_robust"] = float(res.stats.robust - res.stats.mean)
                info["actor_opt/kl_p95_vs_mean"] = float(res.stats.p95 - res.stats.mean)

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
            "n_constrained": self.n_constrained,
            "kl_threshold": self.kl_threshold,
            "robust_c": self.robust_c,
            "also_p95_gate": self.also_p95_gate,
            "p95_mult": self.p95_mult,
            "max_tries": self.max_tries,
            "shrink": self.shrink,
            "alpha_min": self.alpha_min,
            "on_fail": self.on_fail,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_constrained = int(state.get("n_constrained", 0))
