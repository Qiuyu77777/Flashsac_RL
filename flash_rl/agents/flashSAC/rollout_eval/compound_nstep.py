"""Scheme 4: Short-Horizon Compound Rollout Return (real transitions only).

Builds 1-step and ≤3-step returns from contiguous same-episode buffer slots,
then averages targets (compound). No imagined model rollouts. No RTC chunk reuse.

Off-policy bias: behavior log π at write is unavailable (FlashSAC zeta noise),
so we do NOT apply IS and keep horizon ≤3 with episode truncation. Documented limitation.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.rollout_eval.common import RolloutEvalController, score_stats


class CompoundNStepEvaluator(RolloutEvalController):
    method_name = "rollout_compound_nstep"

    def __init__(self, *, max_n: int = 3, mix_lambda: float = 0.5):
        """mix_lambda: weight on 1-step vs n-step in compound (0.5 = average)."""
        self.max_n = int(max_n)
        self.mix_lambda = float(mix_lambda)
        assert 0.0 <= self.mix_lambda <= 1.0

    def needs_traj_meta(self) -> bool:
        return True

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
        del critic, target_critic, actor, temperature, min_v, max_v, num_bins
        # Formal protocol stores n_step=1 transitions; compound builds on top.
        idxs = batch.get("buffer_idx")
        if idxs is None or buffer is None:
            return {"rollout_eval/nstep_skipped": 1.0}

        idxs = idxs.to(device=buffer._device, dtype=torch.long).reshape(-1)
        B = idxs.numel()
        g = float(gamma)

        rewards = buffer._rewards
        terminateds = buffer._terminateds
        truncateds = buffer._truncateds
        next_obs = buffer._next_observations
        ep = getattr(buffer, "_episode_ids", None)
        ts = getattr(buffer, "_timesteps", None)
        nbuf = int(buffer._num_in_buffer)
        m = int(buffer._max_length)

        r1 = batch["reward"].to(device=device, dtype=torch.float32).reshape(-1)
        done1 = batch["terminated"].to(device=device, dtype=torch.float32).reshape(-1)
        next1 = batch["next_observation"]

        r_n = r1.clone()
        done_n = done1.clone()
        next_n = next1.clone()
        gamma_n = torch.full((B,), g ** max(int(n_step), 1), device=device, dtype=torch.float32)
        eff_n = torch.ones(B, device=device, dtype=torch.float32)
        truncated_frac = 0.0
        cross_ep_blocked = 0.0

        for i in range(B):
            idx0 = int(idxs[i].item())
            # Build chain idx0, idx0+1, ... while same episode and contiguous timestep
            acc_r = float(rewards[idx0].item())
            term = float(terminateds[idx0].item())
            trunc = float(truncateds[idx0].item())
            last_next = next_obs[idx0]
            horizon = 1
            stopped = False
            for k in range(1, self.max_n):
                if term > 0.5 or trunc > 0.5:
                    stopped = True
                    truncated_frac += 1.0
                    break
                idx_k = (idx0 + k) % m
                # Must still be occupied and not wrap past write head in a way that mixes eras:
                # require logical continuity via episode_id + timestep when available.
                if ep is not None and ts is not None:
                    if int(ep[idx_k].item()) != int(ep[idx0].item()):
                        cross_ep_blocked += 1.0
                        stopped = True
                        break
                    if int(ts[idx_k].item()) != int(ts[idx0].item()) + k:
                        stopped = True
                        break
                else:
                    # Without meta, refuse look-ahead (do not invent continuity)
                    stopped = True
                    break
                # Ensure index is within currently filled buffer
                if nbuf < m:
                    if idx_k >= nbuf:
                        stopped = True
                        break
                acc_r = acc_r + (g**k) * float(rewards[idx_k].item())
                term = float(terminateds[idx_k].item())
                trunc = float(truncateds[idx_k].item())
                last_next = next_obs[idx_k]
                horizon = k + 1
                if term > 0.5 or trunc > 0.5:
                    truncated_frac += 1.0
                    break
            r_n[i] = acc_r
            done_n[i] = term  # bootstrap mask uses terminated (match FlashSAC TD)
            next_n[i] = last_next.to(device=next_n.device, dtype=next_n.dtype)
            gamma_n[i] = g**horizon
            eff_n[i] = float(horizon)
            if stopped and horizon == 1:
                pass

        # Compound: mix 1-step reward with n-step return; bootstrap next from n-step end
        # For distributional TD we expose effective reward / done / next / gamma via batch fields.
        lam = self.mix_lambda
        # Average of 1-step and n-step undiscounted-structure: use blended reward and blended gamma power.
        # Practical compound used in Averaging n-step Returns: average the return estimators.
        # Here: reward_c = λ*r1 + (1-λ)*r_n, next_c = next_n, gamma_c = λ*γ + (1-λ)*γ^n  (approx)
        # More faithful: keep next at n-step end and blend only when horizons differ.
        batch["reward"] = lam * r1 + (1.0 - lam) * r_n
        batch["terminated"] = done_n  # end of short horizon
        batch["next_observation"] = next_n
        if "actor_next_observation" in batch:
            # asymmetric obs: keep actor next aligned with critic next when possible
            batch["actor_next_observation"] = next_n
        batch["rollout_eval_gamma_scale"] = (lam * (g ** max(int(n_step), 1)) + (1.0 - lam) * gamma_n) / max(g, 1e-8)
        # update_critic uses gamma**n_step; we pass effective multiplier via batch hook in agent/update
        batch["rollout_eval_gamma_eff"] = lam * (g ** max(int(n_step), 1)) + (1.0 - lam) * gamma_n

        stats = {
            "rollout_eval/nstep_mean_horizon": float(eff_n.mean().item()),
            "rollout_eval/nstep_trunc_frac": float(truncated_frac / max(B, 1)),
            "rollout_eval/nstep_cross_ep_frac": float(cross_ep_blocked / max(B, 1)),
            "rollout_eval/nstep_r1_vs_rn_mae": float((r1 - r_n).abs().mean().item()),
            "rollout_eval/nstep_offpolicy_is": 0.0,  # explicitly unused
            "rollout_eval/nstep_max_n": float(self.max_n),
        }
        stats.update(score_stats(eff_n, "rollout_eval/nstep_h"))
        return stats
