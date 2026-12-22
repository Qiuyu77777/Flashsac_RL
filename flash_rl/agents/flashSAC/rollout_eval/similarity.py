"""Scheme 1: Dual Critic Similarity Evaluation (independent of Q1/Q2).

Supervision (honest labels):
- Positive: same-episode temporal neighbor (|Δt|≤K) when episode_id/timestep exist.
- Fallback positive: lightly noised copy of the same (s,a,s') embedding (self-supervised).
- Negatives: other batch items (InfoNCE).

Similarity score → clipped, mean-normalized Critic TD weight only.
Does NOT replace Twin Q / Target Q. Does NOT change Actor loss or A+C sampling.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_rl.agents.flashSAC.rollout_eval.common import (
    RolloutEvalController,
    attach_critic_weight,
    score_stats,
)


class TransitionEncoder(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, emb: int = 64):
        super().__init__()
        in_dim = obs_dim + act_dim + obs_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act, next_obs], dim=-1)
        z = self.net(x)
        return F.normalize(z, dim=-1)


class SimilarityEvaluator(RolloutEvalController):
    method_name = "rollout_similarity"

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        hidden: int = 256,
        emb: int = 64,
        lr: float = 3.0e-4,
        temperature: float = 0.1,
        temporal_window: int = 5,
        w_min: float = 0.2,
        w_max: float = 2.0,
        low_sim_thresh: float = 0.0,
        device: torch.device,
    ):
        self.encoder = TransitionEncoder(obs_dim, act_dim, hidden=hidden, emb=emb).to(device)
        self.opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.temperature = float(temperature)
        self.temporal_window = int(temporal_window)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.low_sim_thresh = float(low_sim_thresh)
        self.device = device
        self.n_updates = 0
        self.n_temporal_pos = 0
        self.n_noise_pos = 0

    def needs_traj_meta(self) -> bool:
        return True

    def _transition_emb(self, batch: dict[str, Any]) -> torch.Tensor:
        return self.encoder(
            batch["observation"].to(self.device),
            batch["action"].to(self.device),
            batch["next_observation"].to(self.device),
        )

    def _build_positives(self, batch: dict[str, Any], z: torch.Tensor) -> tuple[torch.Tensor, str]:
        """Return positive embeddings aligned with batch rows (vectorized)."""
        B = z.shape[0]
        ep = batch.get("episode_id")
        ts = batch.get("timestep")
        if isinstance(ep, torch.Tensor) and isinstance(ts, torch.Tensor) and ep.numel() == B:
            ep = ep.to(self.device).long().reshape(-1)
            ts = ts.to(self.device).long().reshape(-1)
            # (B,B) masks: same episode, within temporal window, not self
            same = ep[:, None] == ep[None, :]
            dt = (ts[:, None] - ts[None, :]).abs()
            near = same & (dt <= self.temporal_window) & (dt > 0)
            near.fill_diagonal_(False)
            # Pick a random valid neighbor per row (fallback to self index → noise later)
            # Replace invalid with -inf for multinomial via scores
            scores = near.float()
            has_nb = near.any(dim=-1)
            # Avoid all-zero rows for multinomial
            scores = scores + (~has_nb).float().unsqueeze(-1) * torch.eye(B, device=self.device)
            j = torch.multinomial(scores, num_samples=1).squeeze(-1)
            pos = z[j].clone()
            used_temporal = has_nb
            if bool((~used_temporal).any().item()):
                noise_mask = ~used_temporal
                noise = F.normalize(z[noise_mask] + 0.05 * torch.randn_like(z[noise_mask]), dim=-1)
                pos[noise_mask] = noise
                self.n_noise_pos += int(noise_mask.sum().item())
            self.n_temporal_pos += int(used_temporal.sum().item())
            return pos, "temporal"
        pos = F.normalize(z + 0.05 * torch.randn_like(z), dim=-1)
        self.n_noise_pos += B
        return pos, "noise"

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
        del critic, target_critic, actor, temperature, buffer, gamma, n_step, min_v, max_v, num_bins
        self.encoder.train()
        z = self._transition_emb(batch)
        pos, pos_kind = self._build_positives(batch, z.detach())  # stop-grad on z for pos construction from neighbors
        # Recompute z with grad; for temporal, positives come from detached neighbor embeddings
        z = self._transition_emb(batch)
        if pos_kind == "temporal":
            # Rebuild positives from current z (detached neighbors) for InfoNCE
            pos, _ = self._build_positives(batch, z.detach())
        logits = (z @ pos.T) / max(self.temperature, 1e-6)  # (B,B) — diagonal is positive pair score when pos≈aligned
        # Standard InfoNCE: for row i, positive is pos[i]; use labels = arange
        # When pos[i] is neighbor j's embedding, score z[i]·z[j]; we still use diagonal of z@pos.T
        labels = torch.arange(z.shape[0], device=device)
        loss = F.cross_entropy(logits, labels)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.n_updates += 1

        with torch.no_grad():
            z_eval = self._transition_emb(batch)
            # Support score: mean cosine to other batch members (empirical local support)
            sim = z_eval @ z_eval.T
            sim.fill_diagonal_(-2.0)
            # Use top-k mean excluding self
            k = min(8, max(1, z_eval.shape[0] - 1))
            topk = torch.topk(sim, k=k, dim=-1).values
            score = topk.mean(dim=-1)
            # Map score in [-1,1] → weight via softplus-ish shift
            raw_w = torch.sigmoid(2.0 * score)
            stats = attach_critic_weight(batch, raw_w, self.w_min, self.w_max)
            stats.update(score_stats(score, "rollout_eval/sim"))
            stats["rollout_eval/sim_loss"] = float(loss.detach().item())
            stats["rollout_eval/sim_pos_kind_temporal"] = 1.0 if pos_kind == "temporal" else 0.0
            stats["rollout_eval/sim_low_frac"] = float((score < self.low_sim_thresh).float().mean().item())
            stats["rollout_eval/sim_temporal_pos_cum"] = float(self.n_temporal_pos)
            stats["rollout_eval/sim_noise_pos_cum"] = float(self.n_noise_pos)
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder.state_dict(),
            "opt": self.opt.state_dict(),
            "n_updates": self.n_updates,
            "n_temporal_pos": self.n_temporal_pos,
            "n_noise_pos": self.n_noise_pos,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "encoder" in state:
            self.encoder.load_state_dict(state["encoder"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
        self.n_updates = int(state.get("n_updates", 0))
        self.n_temporal_pos = int(state.get("n_temporal_pos", 0))
        self.n_noise_pos = int(state.get("n_noise_pos", 0))
