"""Scheme 2: Twin-Critic Consistency Evaluation.

Uses existing Q1/Q2 disagreement and a CE-style TD residual proxy.
Reliability weight for Critic TD only — does not claim low disagreement ⇒ correct Q.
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


class QConsistencyEvaluator(RolloutEvalController):
    method_name = "rollout_q_consistency"

    def __init__(
        self,
        *,
        disagree_scale: float = 1.0,
        td_scale: float = 1.0,
        w_min: float = 0.2,
        w_max: float = 2.0,
        ema_decay: float = 0.05,
    ):
        self.disagree_scale = float(disagree_scale)
        self.td_scale = float(td_scale)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.ema_decay = float(ema_decay)
        self._ema_disagree: Optional[float] = None
        self._ema_td: Optional[float] = None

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
        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],
                training=False,
            )
            next_actions = next_actions.clone()
            next_logp = info["log_prob"].clone()
            temp_value = temperature()
            next_ent = temp_value * next_logp

            obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)
            act_all = torch.cat([batch["action"], next_actions], dim=0)

            # Online twin Q on current (s,a)
            qs, qinfo = critic(observations=batch["observation"], actions=batch["action"], training=True)
            # qs: (2, B)
            disagree = (qs[0] - qs[1]).abs()

            # TD residual proxy via target distribution vs online pred CE (mean over heads)
            qs_t, qinfo_t = target_critic(observations=obs_all, actions=act_all, training=True)
            next_qs = qs_t.chunk(2, dim=1)[1]
            next_log = qinfo_t["log_prob"].chunk(2, dim=1)[1]
            next_log = _select_min_q_log_probs(next_qs, next_log)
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
            pred_log = qinfo["log_prob"]  # (2, B, bins)
            ce = -(target_probs.unsqueeze(0) * pred_log).sum(dim=-1)  # (2, B)
            td_res = ce.mean(dim=0)  # (B,)

            d_mean = float(disagree.mean().item())
            t_mean = float(td_res.mean().item())
            if self._ema_disagree is None:
                self._ema_disagree = d_mean
                self._ema_td = t_mean
            else:
                a = self.ema_decay
                self._ema_disagree = (1 - a) * self._ema_disagree + a * d_mean
                self._ema_td = (1 - a) * float(self._ema_td) + a * t_mean

            d_ref = max(float(self._ema_disagree), 1e-6)
            t_ref = max(float(self._ema_td), 1e-6)
            # Higher disagreement / residual → lower weight (soft, bounded)
            d_term = disagree / d_ref
            t_term = td_res / t_ref
            penalty = self.disagree_scale * d_term + self.td_scale * t_term
            raw_w = 1.0 / (1.0 + penalty)

            stats = attach_critic_weight(batch, raw_w, self.w_min, self.w_max)
            stats.update(score_stats(disagree, "rollout_eval/q_disagree"))
            stats.update(score_stats(td_res, "rollout_eval/td_residual"))
            stats["rollout_eval/q_disagree_ema"] = float(self._ema_disagree)
            stats["rollout_eval/td_residual_ema"] = float(self._ema_td)
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_disagree": self._ema_disagree,
            "ema_td": self._ema_td,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._ema_disagree = state.get("ema_disagree")
        self._ema_td = state.get("ema_td")
