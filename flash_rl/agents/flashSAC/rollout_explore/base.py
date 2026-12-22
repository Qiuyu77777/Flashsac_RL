"""Factory for rollout exploration controllers."""

from __future__ import annotations

from typing import Any, Optional

import torch

from flash_rl.agents.flashSAC.rollout_explore.common import RolloutExploreController
from flash_rl.agents.flashSAC.rollout_explore.lcer import LCERExplorer
from flash_rl.agents.flashSAC.rollout_explore.parameter_noise import ParameterNoiseExplorer
from flash_rl.agents.flashSAC.rollout_explore.q_uncertainty import QUncertaintyExplorer
from flash_rl.agents.flashSAC.rollout_explore.return_feedback import ReturnFeedbackExplorer
from flash_rl.agents.flashSAC.rollout_explore.sder import SDERExplorer
from flash_rl.agents.flashSAC.rollout_explore.tce import TCEExplorer


def build_rollout_explore_controller(
    cfg: Any,
    *,
    action_dim: int,
    device: torch.device,
    actor_module: Optional[torch.nn.Module] = None,
    hidden_dim: Optional[int] = None,
) -> Optional[RolloutExploreController]:
    method = str(getattr(cfg, "rollout_explore_method", "none") or "none").strip().lower()
    if method in ("", "none", "off", "false"):
        return None
    hdim = int(hidden_dim if hidden_dim is not None else getattr(cfg, "actor_hidden_dim", 128))
    if method == "rollout_tce":
        return TCEExplorer(
            action_dim=action_dim,
            num_basis=int(getattr(cfg, "rollout_tce_num_basis", 4)),
            noise_scale=float(getattr(cfg, "rollout_tce_noise_scale", 0.15)),
            max_pre_tanh=float(getattr(cfg, "rollout_tce_max_pre_tanh", 0.5)),
            device=device,
        )
    if method == "rollout_parameter_noise":
        if actor_module is None:
            raise ValueError("rollout_parameter_noise requires actor_module")
        return ParameterNoiseExplorer(
            actor_module=actor_module,
            device=device,
            initial_stddev=float(getattr(cfg, "rollout_pn_initial_stddev", 0.05)),
            desired_action_distance=float(getattr(cfg, "rollout_pn_desired_distance", 0.1)),
            stddev_min=float(getattr(cfg, "rollout_pn_stddev_min", 1e-4)),
            stddev_max=float(getattr(cfg, "rollout_pn_stddev_max", 0.5)),
            adapt_factor=float(getattr(cfg, "rollout_pn_adapt_factor", 1.05)),
        )
    if method == "rollout_q_uncertainty":
        return QUncertaintyExplorer(
            base_scale=float(getattr(cfg, "rollout_qu_base_scale", 0.1)),
            scale_min=float(getattr(cfg, "rollout_qu_scale_min", 0.02)),
            scale_max=float(getattr(cfg, "rollout_qu_scale_max", 0.4)),
            max_pre_tanh=float(getattr(cfg, "rollout_qu_max_pre_tanh", 0.5)),
            ema_decay=float(getattr(cfg, "rollout_qu_ema_decay", 0.05)),
            device=device,
        )
    if method == "rollout_return_feedback":
        return ReturnFeedbackExplorer(
            scale_init=float(getattr(cfg, "rollout_rf_scale_init", 0.12)),
            scale_min=float(getattr(cfg, "rollout_rf_scale_min", 0.02)),
            scale_max=float(getattr(cfg, "rollout_rf_scale_max", 0.35)),
            scale_conservative=float(getattr(cfg, "rollout_rf_scale_conservative", 0.08)),
            short_ema=float(getattr(cfg, "rollout_rf_short_ema", 0.2)),
            long_ema=float(getattr(cfg, "rollout_rf_long_ema", 0.02)),
            improve_eps=float(getattr(cfg, "rollout_rf_improve_eps", 50.0)),
            stall_eps=float(getattr(cfg, "rollout_rf_stall_eps", 20.0)),
            degrade_eps=float(getattr(cfg, "rollout_rf_degrade_eps", 100.0)),
            max_rel_change=float(getattr(cfg, "rollout_rf_max_rel_change", 0.05)),
            hysteresis=int(getattr(cfg, "rollout_rf_hysteresis", 3)),
            max_pre_tanh=float(getattr(cfg, "rollout_rf_max_pre_tanh", 0.5)),
            device=device,
        )
    if method == "rollout_sder":
        return SDERExplorer(
            action_dim=action_dim,
            hidden_dim=hdim,
            device=device,
            refresh_period=int(getattr(cfg, "rollout_sder_refresh_period", 4)),
            scale_min=float(getattr(cfg, "rollout_sder_scale_min", 0.25)),
            scale_max=float(getattr(cfg, "rollout_sder_scale_max", 4.0)),
        )
    if method == "rollout_lcer":
        return LCERExplorer(
            action_dim=action_dim,
            hidden_dim=hdim,
            device=device,
            alpha=float(getattr(cfg, "rollout_lcer_alpha", 0.25)),
            refresh_period=int(getattr(cfg, "rollout_lcer_refresh_period", 4)),
            scale_min=float(getattr(cfg, "rollout_lcer_scale_min", 0.25)),
            scale_max=float(getattr(cfg, "rollout_lcer_scale_max", 4.0)),
        )
    raise ValueError(
        f"Unknown rollout_explore_method={method!r}. "
        "Expected none|rollout_tce|rollout_parameter_noise|rollout_q_uncertainty|"
        "rollout_return_feedback|rollout_sder|rollout_lcer"
    )
