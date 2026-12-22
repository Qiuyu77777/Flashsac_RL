"""Original KL-constrained Actor update (behavior preserved for method=kl)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.actor_opt.common import (
    actor_trainable_params,
    get_actor_mean_std,
)
from flash_rl.agents.flashSAC.actor_opt.direction_alignment import DirectionAlignmentGate
from flash_rl.agents.flashSAC.actor_opt.kl_core import run_kl_line_search
from flash_rl.agents.utils.network import Network


class KLTrustRegion:
    """Line-search Actor Adam step under fixed pre-tanh KL budget.

    on_fail=keep_min_alpha (historical): if no α meets δ, keep the smallest-α step.
    """

    method_name = "kl"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        kl_threshold: float = 0.05,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
        direction_gate: Optional[DirectionAlignmentGate] = None,
    ):
        self.kl_threshold = float(kl_threshold)
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)
        self.direction_gate = direction_gate

        self.n_updates: int = 0
        self.n_constrained: int = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        obs = batch["actor_observation"]
        self._obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLTrustRegion.set_context must be called before after_backward")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        return {
            "actor_opt/method": 3.0,
            "actor_opt/kl_threshold": self.kl_threshold,
        }

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLTrustRegion missing policy snapshot / context")

        # Snapshot is only for the optional gate. The line search itself is unchanged.
        param_before = None
        if self.direction_gate is not None:
            param_before = [p.detach().clone() for p in actor_trainable_params(actor)]

        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=self.kl_threshold,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail="keep_min_alpha",
            metric="mean",
        )

        constrained = (not res.accepted) or (res.alpha < 1.0 - 1e-12)
        if constrained:
            self.n_constrained += 1

        self.n_updates += 1
        info = {
            "actor_opt/kl": res.accepted_kl,
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_triggered": 0.0
            if res.accepted and abs(res.alpha - 1.0) < 1e-12
            else 1.0,
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/n_constrained_cum": float(self.n_constrained),
            "actor_opt/constrain_rate": float(self.n_constrained) / max(1, self.n_updates),
            "actor_opt/extra_forwards": float(res.extra_forwards),
        }
        if self.direction_gate is not None and param_before is not None:
            info.update(self.direction_gate.apply(actor, param_before))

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
            "max_tries": self.max_tries,
            "shrink": self.shrink,
            "alpha_min": self.alpha_min,
            "direction_gate": None
            if self.direction_gate is None
            else self.direction_gate.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_constrained = int(state.get("n_constrained", 0))
        gate_state = state.get("direction_gate")
        if self.direction_gate is not None and isinstance(gate_state, dict):
            self.direction_gate.load_state_dict(gate_state)
