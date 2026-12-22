"""Factory for rollout / experience-quality evaluation controllers."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.rollout_eval.common import RolloutEvalController
from flash_rl.agents.flashSAC.rollout_eval.compound_nstep import CompoundNStepEvaluator
from flash_rl.agents.flashSAC.rollout_eval.q_consistency import QConsistencyEvaluator
from flash_rl.agents.flashSAC.rollout_eval.reducible_loss import ReducibleLossEvaluator
from flash_rl.agents.flashSAC.rollout_eval.similarity import SimilarityEvaluator


def build_rollout_eval_controller(cfg: Any, *, obs_dim: int, act_dim: int, device: torch.device) -> Optional[RolloutEvalController]:
    method = str(getattr(cfg, "rollout_eval_method", "none") or "none").strip().lower()
    if method in ("", "none", "null"):
        return None
    if method == "rollout_similarity":
        return SimilarityEvaluator(
            obs_dim,
            act_dim,
            hidden=int(getattr(cfg, "rollout_sim_hidden", 256)),
            emb=int(getattr(cfg, "rollout_sim_emb", 64)),
            lr=float(getattr(cfg, "rollout_sim_lr", 3.0e-4)),
            temperature=float(getattr(cfg, "rollout_sim_temperature", 0.1)),
            temporal_window=int(getattr(cfg, "rollout_sim_temporal_window", 5)),
            w_min=float(getattr(cfg, "rollout_eval_w_min", 0.2)),
            w_max=float(getattr(cfg, "rollout_eval_w_max", 2.0)),
            device=device,
        )
    if method == "rollout_q_consistency":
        return QConsistencyEvaluator(
            disagree_scale=float(getattr(cfg, "rollout_qc_disagree_scale", 1.0)),
            td_scale=float(getattr(cfg, "rollout_qc_td_scale", 1.0)),
            w_min=float(getattr(cfg, "rollout_eval_w_min", 0.2)),
            w_max=float(getattr(cfg, "rollout_eval_w_max", 2.0)),
            ema_decay=float(getattr(cfg, "rollout_qc_ema_decay", 0.05)),
        )
    if method == "rollout_reducible_loss":
        return ReducibleLossEvaluator(
            max_length=int(cfg.buffer_max_length),
            ema_decay=float(getattr(cfg, "rollout_rl_ema_decay", 0.1)),
            w_min=float(getattr(cfg, "rollout_eval_w_min", 0.2)),
            w_max=float(getattr(cfg, "rollout_eval_w_max", 2.0)),
            device=device,
        )
    if method == "rollout_compound_nstep":
        return CompoundNStepEvaluator(
            max_n=int(getattr(cfg, "rollout_nstep_max_n", 3)),
            mix_lambda=float(getattr(cfg, "rollout_nstep_mix_lambda", 0.5)),
        )
    raise ValueError(f"Unknown rollout_eval_method={method!r}")
