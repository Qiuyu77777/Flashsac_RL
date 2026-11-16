"""KL-Adapt: adaptive trust-region radius + original keep_min_alpha search."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.actor_opt.common import get_actor_mean_std
from flash_rl.agents.flashSAC.actor_opt.kl_core import DeltaController, run_kl_line_search
from flash_rl.agents.utils.network import Network


class KLAdaptive:
    method_name = "kl_adaptive"
    owns_optimizer_step = True

    def __init__(
        self,
        *,
        delta_init: float = 0.05,
        delta_min: float = 0.005,
        delta_max: float = 0.2,
        ema_decay: float = 0.05,
        low_ratio: float = 0.3,
        high_ratio: float = 0.9,
        expand: float = 1.05,
        contract: float = 0.95,
        max_rel_change: float = 0.1,
        hysteresis: int = 3,
        max_tries: int = 4,
        shrink: float = 0.5,
        alpha_min: float = 0.125,
    ):
        self.delta_ctrl = DeltaController(
            delta_init=delta_init,
            delta_min=delta_min,
            delta_max=delta_max,
            ema_decay=ema_decay,
            low_ratio=low_ratio,
            high_ratio=high_ratio,
            expand=expand,
            contract=contract,
            max_rel_change=max_rel_change,
            hysteresis=hysteresis,
        )
        self.max_tries = int(max_tries)
        self.shrink = float(shrink)
        self.alpha_min = float(alpha_min)

        self.n_updates = 0
        self.n_constrained = 0
        self._obs: Optional[torch.Tensor] = None
        self._old_mean: Optional[torch.Tensor] = None
        self._old_std: Optional[torch.Tensor] = None
        self._delta_used: float = float(delta_init)

    def set_context(self, *, batch: dict, device: torch.device) -> None:
        self._obs = torch.as_tensor(batch["actor_observation"], device=device, dtype=torch.float32)

    def after_backward(self, actor: Network) -> dict[str, float]:
        if self._obs is None:
            raise RuntimeError("KLAdaptive missing context")
        self._old_mean, self._old_std = get_actor_mean_std(actor, self._obs)
        self._delta_used = float(self.delta_ctrl.delta)
        return {
            "actor_opt/method": 5.0,
            "actor_opt/kl_threshold": self._delta_used,
            "actor_opt/delta": self._delta_used,
        }

    def run_optimizer_step(self, actor: Network) -> dict[str, float]:
        assert actor.optimizer is not None
        if self._obs is None or self._old_mean is None or self._old_std is None:
            raise RuntimeError("KLAdaptive missing snapshot")

        delta = self._delta_used
        res = run_kl_line_search(
            actor,
            obs=self._obs,
            old_mean=self._old_mean,
            old_std=self._old_std,
            threshold=delta,
            max_tries=self.max_tries,
            shrink=self.shrink,
            alpha_min=self.alpha_min,
            on_fail="keep_min_alpha",
            metric="mean",
        )
        was_constrained = (not res.accepted) or (res.alpha < 1.0 - 1e-12)
        if was_constrained:
            self.n_constrained += 1

        # Use first-trial KL for utilization signal when available
        trial0 = res.trial_kls[0] if res.trial_kls else res.accepted_kl
        signal_kl = trial0 if trial0 == trial0 else res.accepted_kl
        new_delta = self.delta_ctrl.observe(signal_kl, was_constrained=was_constrained)

        self.n_updates += 1
        ratio = (signal_kl / max(delta, 1e-12)) if signal_kl == signal_kl else -1.0
        info = {
            "actor_opt/kl": res.accepted_kl,
            "actor_opt/kl_trial0": float(trial0) if trial0 == trial0 else -1.0,
            "actor_opt/kl_ratio": float(ratio),
            "actor_opt/alpha": float(res.alpha),
            "actor_opt/kl_tries": float(res.tries),
            "actor_opt/kl_triggered": 0.0
            if res.accepted and abs(res.alpha - 1.0) < 1e-12
            else 1.0,
            "actor_opt/kl_under_budget": 1.0 if res.accepted else 0.0,
            "actor_opt/delta": float(delta),
            "actor_opt/delta_next": float(new_delta),
            "actor_opt/delta_expand_cum": float(self.delta_ctrl.n_expand),
            "actor_opt/delta_contract_cum": float(self.delta_ctrl.n_contract),
            "actor_opt/constrain_rate": float(self.n_constrained) / max(1, self.n_updates),
            "actor_opt/extra_forwards": float(res.extra_forwards),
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
            "n_constrained": self.n_constrained,
            "delta_ctrl": self.delta_ctrl.state_dict(),
            "max_tries": self.max_tries,
            "shrink": self.shrink,
            "alpha_min": self.alpha_min,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_updates = int(state.get("n_updates", 0))
        self.n_constrained = int(state.get("n_constrained", 0))
        if "delta_ctrl" in state:
            self.delta_ctrl.load_state_dict(state["delta_ctrl"])
