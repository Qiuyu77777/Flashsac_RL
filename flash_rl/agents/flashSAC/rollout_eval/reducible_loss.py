"""Scheme 3: Reducible-Loss / Learnability Evaluation.

Per-slot EMA of Critic CE; weight ∝ smoothed loss reduction.
Adapted from Reducible Loss prioritization → Critic loss weights (not A+C sampling).
Ring overwrite handled via write_generation invalidation.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.rollout_eval.common import (
    RolloutEvalController,
    attach_critic_weight,
    score_stats,
)
from flash_rl.agents.flashSAC.update import (
    _compute_categorical_td_target,
    _select_min_q_log_probs,
)


class ReducibleLossEvaluator(RolloutEvalController):
    method_name = "rollout_reducible_loss"

    def __init__(
        self,
        max_length: int,
        *,
        ema_decay: float = 0.1,
        w_min: float = 0.2,
        w_max: float = 2.0,
        device: torch.device,
    ):
        self.max_length = int(max_length)
        self.ema_decay = float(ema_decay)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.device = device
        # Parallel tables keyed by physical index
        self._loss_ema = torch.zeros(self.max_length, dtype=torch.float32, device=device)
        self._seen = torch.zeros(self.max_length, dtype=torch.bool, device=device)
        self._gen_at_stat = torch.full((self.max_length,), -1, dtype=torch.long, device=device)
        self._last_reducible: Optional[torch.Tensor] = None
        self._last_idxs: Optional[torch.Tensor] = None
        self._last_gens: Optional[torch.Tensor] = None

    def before_critic(
        self,
        batch: dict[str, Any],
        *,
        critic: Any,
        target_critic: Any,
        actor: Any,
        temperature: Any,
        buffer: Any,
        device: torch.device,
        gamma: float,
        n_step: int,
        min_v: float,
        max_v: float,
        num_bins: int,
    ) -> dict[str, float]:
        del buffer
        idxs = batch.get("buffer_idx")
        gens = batch.get("write_gen")
        if idxs is None:
            # No index → uniform weights (cannot track)
            w = torch.ones(batch["reward"].shape[0], device=device)
            stats = attach_critic_weight(batch, w, self.w_min, self.w_max)
            stats["rollout_eval/reducible_missing_idx"] = 1.0
            return stats

        idxs = idxs.to(device=device, dtype=torch.long).reshape(-1)
        if gens is None:
            gens = torch.zeros_like(idxs)
        else:
            gens = gens.to(device=device, dtype=torch.long).reshape(-1)

        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],
                training=False,
            )
            next_actions = next_actions.clone()
            next_ent = temperature() * info["log_prob"].clone()
            obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)
            act_all = torch.cat([batch["action"], next_actions], dim=0)
            qs_t, qinfo_t = target_critic(observations=obs_all, actions=act_all, training=True)
            next_qs = qs_t.chunk(2, dim=1)[1]
            next_log = _select_min_q_log_probs(next_qs, qinfo_t["log_prob"].chunk(2, dim=1)[1])
            target_probs = _compute_categorical_td_target(
                target_log_probs=next_log,
                reward=batch["reward"],
                done=batch["terminated"],
                actor_entropy=next_ent,
                gamma=gamma**n_step,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
            )
            _, qinfo = critic(observations=batch["observation"], actions=batch["action"], training=True)
            ce = -(target_probs.unsqueeze(0) * qinfo["log_prob"]).sum(dim=-1).mean(dim=0)  # (B,)

            valid = self._seen[idxs] & (self._gen_at_stat[idxs] == gens)
            prev = torch.where(valid, self._loss_ema[idxs], ce)
            reducible = torch.clamp(prev - ce, min=0.0)
            # First visit → neutral weight 1 via mid raw
            raw = torch.where(valid, 1.0 + reducible / (prev.abs() + ce.abs() + 1e-6), torch.ones_like(ce))

            self._last_reducible = reducible.detach()
            self._last_idxs = idxs.detach()
            self._last_gens = gens.detach()
            self._pending_ce = ce.detach()

            stats = attach_critic_weight(batch, raw, self.w_min, self.w_max)
            stats.update(score_stats(reducible, "rollout_eval/reducible"))
            stats["rollout_eval/reducible_valid_frac"] = float(valid.float().mean().item())
            stats["rollout_eval/reducible_first_visit_frac"] = float((~valid).float().mean().item())
        return stats

    def after_critic(
        self,
        batch: dict[str, Any],
        *,
        per_sample_ce: Optional[torch.Tensor],
    ) -> dict[str, float]:
        del batch
        if self._last_idxs is None or not hasattr(self, "_pending_ce"):
            return {}
        idxs = self._last_idxs
        gens = self._last_gens
        ce = self._pending_ce if per_sample_ce is None else per_sample_ce.detach().float().reshape(-1)
        ce = ce.to(self.device)
        a = self.ema_decay
        for i in range(idxs.numel()):
            idx = int(idxs[i].item())
            gen = int(gens[i].item())
            if self._seen[idx] and int(self._gen_at_stat[idx].item()) == gen:
                self._loss_ema[idx] = (1 - a) * self._loss_ema[idx] + a * ce[i]
            else:
                self._loss_ema[idx] = ce[i]
                self._seen[idx] = True
                self._gen_at_stat[idx] = gen
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "loss_ema": self._loss_ema.detach().cpu(),
            "seen": self._seen.detach().cpu(),
            "gen_at_stat": self._gen_at_stat.detach().cpu(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "loss_ema" in state:
            self._loss_ema.copy_(state["loss_ema"].to(self.device))
        if "seen" in state:
            self._seen.copy_(state["seen"].to(self.device))
        if "gen_at_stat" in state:
            self._gen_at_stat.copy_(state["gen_at_stat"].to(self.device))
