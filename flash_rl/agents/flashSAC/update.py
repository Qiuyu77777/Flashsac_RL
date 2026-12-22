from typing import Any, Callable, Optional

import torch
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.flashSAC.aiogd import (
    apply_aiogd_to_grad_lists,
    optimizer_params,
    validate_aiogd_runtime,
)
from flash_rl.agents.utils.network import Network
from flash_rl.buffers import Batch


def add_prefix_to_keys(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


@torch.compile
def _select_min_q_log_probs(
    next_qs: torch.Tensor,  # (2, B)
    next_q_log_probs: torch.Tensor,  # (2, B, num_bins)
) -> torch.Tensor:
    """Select log-probs from the min-Q critic and return the next-obs half (batch, num_bins)."""
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_qs.argmin(dim=0)  # (B,)
    selected = torch.gather(
        next_q_log_probs,
        dim=0,
        index=min_indices[None, :, None].expand(1, -1, num_bins),
    )[
        0
    ]  # (B, num_bins)
    return selected


@torch.compile
def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,  # (B, num_bins)
    reward: torch.Tensor,  # (B,)
    done: torch.Tensor,  # (B,)
    actor_entropy: torch.Tensor,  # (B,)
    gamma: float,
    num_bins: int,
    min_v: float,
    max_v: float,
) -> torch.Tensor:
    batch_size = reward.shape[0]

    reward = reward.reshape(-1, 1)
    done = done.reshape(-1, 1)
    actor_entropy = actor_entropy.reshape(-1, 1)

    # Compute target value buckets
    bin_width = (max_v - min_v) / (num_bins - 1)
    bin_values = torch.linspace(
        min_v, max_v, num_bins, device=target_log_probs.device, dtype=target_log_probs.dtype
    ).view(1, -1)

    # target_bin_values
    target_bin_values = reward + gamma * (bin_values - actor_entropy) * (1.0 - done)
    target_bin_values = torch.clamp(target_bin_values, min_v, max_v)

    # update indices
    b = (target_bin_values - min_v) / bin_width
    lower = torch.floor(b).long()
    upper = torch.clamp(lower + 1, 0, num_bins - 1)

    frac = b - lower.float()

    # Compute target probabilities using exp
    target_probs_exp = target_log_probs.exp()
    m_l = target_probs_exp * (1.0 - frac)
    m_u = target_probs_exp * frac

    # Allocate output tensor
    target_probs = torch.zeros(batch_size, num_bins, dtype=target_probs_exp.dtype, device=target_probs_exp.device)

    # Scatter operations
    target_probs.scatter_add_(1, lower, m_l)
    target_probs.scatter_add_(1, upper, m_u)

    return target_probs


def _batch_sample_weight(batch: Batch, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
    """Optional per-sample loss weights (shared path; A+C leaves ones)."""
    w = batch.get("sample_weight")
    if w is None:
        return None
    assert isinstance(w, torch.Tensor)
    w = w.to(device=device, dtype=torch.float32).reshape(-1)
    if w.numel() != batch_size:
        raise ValueError(f"sample_weight length {w.numel()} != batch size {batch_size}")
    return w


def _batch_critic_weight(batch: Batch, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
    """Critic-only quality weights (innovation 3). Prefer critic_weight; never invent from A+C β."""
    w = batch.get("critic_weight")
    if w is None:
        return _batch_sample_weight(batch, batch_size, device)
    assert isinstance(w, torch.Tensor)
    w = w.to(device=device, dtype=torch.float32).reshape(-1)
    if w.numel() != batch_size:
        raise ValueError(f"critic_weight length {w.numel()} != batch size {batch_size}")
    # Mean-normalize to keep Critic gradient scale ~ unweighted CE.
    w = w / w.mean().clamp_min(1.0e-8)
    return w


def update_actor(
    actor: Network,
    critic: Network,
    temperature: Network,
    batch: Batch,
    bc_alpha: float,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    aux_loss_fn: Optional[Callable[..., Any]] = None,
    enable_grad_diag: bool = False,
    actor_opt_ctrl: Optional[Any] = None,
    aiogd_enabled: bool = False,
    use_compile: bool = False,
    aiogd_mode: str = "full",
    dgas_state: Optional[Any] = None,
    enable_cvar_actor_q: bool = False,
    cvar_beta: float = 0.7,
    cvar_lambda: float = 0.4,
) -> dict[str, torch.Tensor]:
    """Update actor network.

    Args:
        actor: Actor network.
        critic: Critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        bc_alpha: BC regularization coefficient.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
        aux_loss_fn: Optional (actions_pi, batch) -> (aux_loss, info_dict)
            or (aux_loss, info_dict, components) for AG-LDC v2 grad diagnostics.
        enable_grad_diag: If True and aux returns components, log SAC/aux grad norms.
        actor_opt_ctrl: Optional Actor-opt controller (AGC/ASS/…). None ⇒ legacy path.
        aiogd_enabled: If True, Scheme A return-priority projection before KL/Adam.
        use_compile: Forwarded for AIOGD hard-fail (compile not supported with AIOGD).
    """

    ag_info: dict[str, float] = {}
    actor_opt_info: dict[str, float] = {}
    aiogd_info: dict[str, float] = {}
    # Kept for AIOGD dual-grad; unused on the legacy single-backward path.
    loss_e: Optional[torch.Tensor] = None
    loss_r: Optional[torch.Tensor] = None

    if aiogd_enabled:
        validate_aiogd_runtime(
            use_amp=use_amp,
            bc_alpha=bc_alpha,
            aux_loss_fn=aux_loss_fn,
            actor_opt_ctrl=actor_opt_ctrl,
            use_compile=use_compile,
        )

    if hasattr(actor_opt_ctrl, "before_training_forward"):
        actor_opt_ctrl.before_training_forward(actor, batch)
    dual = getattr(actor_opt_ctrl, "dual_mode", False)
    if dual:
        actor_opt_info["mode/active"] = 0.
    if dual and actor_opt_ctrl.n_updates >= actor_opt_ctrl.warmup:
        assert not (aux_loss_fn or use_amp or use_compile or aiogd_enabled or bc_alpha)
        actor_obs_all = torch.cat([batch["actor_observation"],batch["actor_next_observation"]])
        critic.network.requires_grad_(False)
        try:
            actor_loss, deployed_loss, lp, actions, diagnostics = actor_opt_ctrl.losses(
                actor, critic, batch, actor_obs_all, temperature().detach())
        finally:
            critic.network.requires_grad_(True)
        actor_opt_info.update(diagnostics)
        entropy = -lp.mean()
        mean_action = actions.mean()
        dgas_info, cvar_info = {}, {}
    else:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            actor_obs_all = torch.cat([batch["actor_observation"], batch["actor_next_observation"]], dim=0)  # type: ignore
            # Disable critic gradients to prevent CUDA graph overwriting
            critic.network.requires_grad_(False)
            paired = hasattr(actor_opt_ctrl, "draw_pair") and actor_opt_ctrl.n_updates >= actor_opt_ctrl.warmup
            try:
                if paired:
                    assert aux_loss_fn is None and not aiogd_enabled and not bc_alpha
                    actions, both_lp, pair_info = actor_opt_ctrl.draw_pair(
                        actor, actor_obs_all, batch, critic, temperature().detach())
                    actor_opt_info.update(pair_info)
                    log_probs = both_lp.mean(0)
                else:
                    actions_all, info = actor(observations=actor_obs_all, training=True)
                    actions = actions_all.chunk(2)[0]
                    log_probs = info["log_prob"].chunk(2)[0]
                    if hasattr(actor_opt_ctrl, "draw_pair"):
                        actor_opt_info["parity/active"] = 0.
                qs, q_infos = critic(
                    observations=batch["observation"].repeat(2,1) if paired else batch["observation"],
                    actions=actions,
                    training=False,
                )
            finally:
                critic.network.requires_grad_(True)
            q_heads = qs
            cvar_info: dict[str, float] = {}
            if enable_cvar_actor_q:
                from flash_rl.agents.flashSAC.cvar_q import critic_bin_values, mix_actor_q

                q_heads, q_cvar = mix_actor_q(
                    qs,
                    q_infos["log_prob"],
                    critic_bin_values(critic),
                    beta=cvar_beta,
                    lam=cvar_lambda,
                )
                cvar_info = {
                    "q_mean": float(torch.minimum(qs[0], qs[1]).detach().mean().item()),
                    "q_cvar": float(torch.minimum(q_cvar[0], q_cvar[1]).detach().mean().item()),
                    "q_tilde": float(torch.minimum(q_heads[0], q_heads[1]).detach().mean().item()),
                }
            q_min = torch.minimum(q_heads[0], q_heads[1])
            dgas_info: dict[str, float] = {}
            if dgas_state is None or getattr(dgas_state, "signal", "off") == "off":
                q = q_min
            else:
                from flash_rl.agents.flashSAC.dgas import actor_q

                lam, dgas_info = dgas_state.forward(q_heads[0], q_heads[1])
                q = actor_q(q_heads[0], q_heads[1], lam, dgas_state.lambda_max)
                dgas_info["dgas/q_act"] = float(q.detach().mean().item())
            if paired:
                q = q.reshape(2,-1).mean(0)

            temp_value = temperature().detach()
            sample_weight = _batch_sample_weight(batch, log_probs.shape[0], device)

            if aiogd_enabled:
                # Split L = L_e + L_r with identical sample_weight semantics as baseline.
                term_e = log_probs * temp_value
                term_r = -q
                if sample_weight is None:
                    loss_e = term_e.mean()
                    loss_r = term_r.mean()
                else:
                    loss_e = (term_e * sample_weight).mean()
                    loss_r = (term_r * sample_weight).mean()
                actor_loss_sac = loss_e + loss_r
                actor_loss = actor_loss_sac
            else:
                per_sample = log_probs * temp_value - q
                if sample_weight is None:
                    actor_loss_sac = per_sample.mean()
                else:
                    actor_loss_sac = (per_sample * sample_weight).mean()

                actor_loss = actor_loss_sac
                if bc_alpha > 0:
                    # https://arxiv.org/abs/2306.02451
                    q_abs = torch.abs(q).mean().detach()
                    bc_sq = ((actions - batch["action"]) ** 2).mean(dim=-1)
                    if sample_weight is None:
                        bc_loss = bc_sq.mean()
                    else:
                        bc_loss = (bc_sq * sample_weight).mean()
                    actor_loss = actor_loss + bc_alpha * q_abs * bc_loss

                if aux_loss_fn is not None:
                    aux_result = aux_loss_fn(actions, batch)
                    aux_parts = None
                    if isinstance(aux_result, tuple) and len(aux_result) == 3:
                        aux_loss, ag_info, aux_parts = aux_result
                    else:
                        aux_loss, ag_info = aux_result  # type: ignore[misc]
                    if enable_grad_diag and aux_parts is not None:
                        from flash_rl.agents.flashSAC.ag_ldc_v2 import actor_grad_diagnostics

                        ag_info.update(
                            actor_grad_diagnostics(actor.network, actor_loss_sac, aux_parts)
                        )
                    actor_loss = actor_loss + aux_loss

            # Keep the temperature optimizer on one draw, as in original A+C+KL.
            entropy = -(both_lp[0] if paired else log_probs).mean()
            mean_action = actions.mean()

    # Gradient step
    assert actor.optimizer is not None
    actor.optimizer.zero_grad(set_to_none=True)
    owns_step = bool(
        actor_opt_ctrl is not None and getattr(actor_opt_ctrl, "owns_optimizer_step", False)
    )
    if actor_opt_ctrl is not None and hasattr(actor_opt_ctrl, "set_context"):
        actor_opt_ctrl.set_context(batch=batch, device=device)

    skip_optimizer = False
    if aiogd_enabled:
        assert loss_e is not None and loss_r is not None
        params = optimizer_params(actor.optimizer)
        g_e = torch.autograd.grad(
            loss_e, params, retain_graph=True, allow_unused=True
        )
        g_r = torch.autograd.grad(
            loss_r, params, retain_graph=False, allow_unused=True
        )
        g_final, aiogd_info, skip_optimizer = apply_aiogd_to_grad_lists(
            g_e, g_r, params, mode=aiogd_mode
        )
        if skip_optimizer:
            for p in params:
                p.grad = None
        else:
            for p, g in zip(params, g_final):
                p.grad = g
            if actor_opt_ctrl is not None:
                actor_opt_info.update(actor_opt_ctrl.after_backward(actor))
            if owns_step:
                actor_opt_info.update(actor_opt_ctrl.run_optimizer_step(actor))
            else:
                # Unreachable under validate_aiogd_runtime (requires KL); keep shape.
                actor.optimizer.step()
    elif use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(actor_loss).backward()
        # Unscale before optional grad controllers that read/write .grad
        if actor_opt_ctrl is not None:
            grad_scaler.unscale_(actor.optimizer)
            actor_opt_info.update(actor_opt_ctrl.after_backward(actor))
        if owns_step:
            # Formal actor_opt arms use use_amp=false; keep AMP path conservative.
            actor_opt_info.update(actor_opt_ctrl.run_optimizer_step(actor))
            grad_scaler.update()
        else:
            grad_scaler.step(actor.optimizer)
            grad_scaler.update()
    else:
        if dual and actor_opt_ctrl.n_updates >= actor_opt_ctrl.warmup:
            actor_opt_info.update(actor_opt_ctrl.backward_both(actor,actor_loss,deployed_loss))
        else:
            actor_loss.backward()
        if actor_opt_ctrl is not None:
            actor_opt_info.update(actor_opt_ctrl.after_backward(actor))
        if owns_step:
            actor_opt_info.update(actor_opt_ctrl.run_optimizer_step(actor))
        else:
            actor.optimizer.step()

    # LR scheduler (LambdaLR overwrites pg['lr'] → clears any temporary ASS/NATR scale)
    # Still advanced on AIOGD nan_skip so one update_actor call ≡ one scheduler tick.
    if actor.scheduler is not None:
        actor.scheduler.step()

    if actor_opt_ctrl is not None:
        actor_opt_info.update(actor_opt_ctrl.after_step(actor))

    # Weight Normalization
    # NOTE: Make sure you finish all computation before this (e.g., computing info values)
    if not getattr(actor_opt_ctrl, "handles_normalization", False):
        actor.normalize_parameters()

    update_info: dict[str, Any] = {
        "loss": actor_loss,
        "entropy": entropy,
        "mean_action": mean_action,
    }
    update_info = add_prefix_to_keys(update_info, "actor")
    update_info.update(add_prefix_to_keys(cvar_info, "actor"))
    update_info.update(ag_info)
    update_info.update(actor_opt_info)
    update_info.update(aiogd_info)
    update_info.update(dgas_info)

    return update_info


def update_critic(
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    batch: Batch,
    min_v: float,
    max_v: float,
    num_bins: int,
    gamma: float,
    n_step: int,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    ordered_budget: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Update critic network.

    Args:
        actor: Actor network.
        critic: Critic network.
        target_critic: Target critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        min_v: Minimum value for categorical distribution.
        max_v: Maximum value for categorical distribution.
        num_bins: Number of bins for categorical distribution.
        gamma: Discount factor.
        n_step: N-step return.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        # Compute target values
        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],
                training=False,
            )
            # Clone variables to prevent overwriting
            next_actions = next_actions.clone()
            next_actor_log_probs = info["log_prob"].clone()

            temp_value = temperature()

            next_actor_entropy = temp_value * next_actor_log_probs
            obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)  # type: ignore
            act_all = torch.cat([batch["action"], next_actions], dim=0)  # type: ignore

            # qs_all: (2, 2*B)
            # q_infos_all['log_probs']: (2, 2*B, num_bins)
            qs_all, q_infos_all = target_critic(
                observations=obs_all,
                actions=act_all,
                training=True,
            )
            next_qs = qs_all.chunk(2, dim=1)[1]
            next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            next_q_log_probs = _select_min_q_log_probs(next_qs, next_q_log_probs)

            # Effective discount: default γ**n_step; compound n-step may override per-batch.
            gamma_eff = batch.get("rollout_eval_gamma_eff")
            if gamma_eff is None:
                gamma_for_td: Any = gamma**n_step
            else:
                assert isinstance(gamma_eff, torch.Tensor)
                gamma_for_td = gamma_eff.to(device=device, dtype=torch.float32).reshape(-1)

            # Compute target probs
            if isinstance(gamma_for_td, torch.Tensor):
                # Per-sample γ: run target with elementwise discount via temporary reshape API.
                # _compute_categorical_td_target expects scalar γ; expand by scaling reward path:
                # target = r + γ_i * (...). Implement via broadcasting in a local copy.
                target_log_probs = next_q_log_probs
                reward = batch["reward"]  # type: ignore
                done = batch["terminated"]  # type: ignore
                actor_entropy = next_actor_entropy
                batch_size = reward.shape[0]
                reward_ = reward.reshape(-1, 1)
                done_ = done.reshape(-1, 1)
                actor_entropy_ = actor_entropy.reshape(-1, 1)
                g_ = gamma_for_td.reshape(-1, 1)
                bin_width = (max_v - min_v) / (num_bins - 1)
                bin_values = torch.linspace(
                    min_v, max_v, num_bins, device=target_log_probs.device, dtype=target_log_probs.dtype
                ).view(1, -1)
                target_bin_values = reward_ + g_ * (bin_values - actor_entropy_) * (1.0 - done_)
                target_bin_values = torch.clamp(target_bin_values, min_v, max_v)
                b = (target_bin_values - min_v) / bin_width
                lower = torch.floor(b).long()
                upper = torch.clamp(lower + 1, 0, num_bins - 1)
                frac = b - lower.float()
                target_probs_exp = target_log_probs.exp()
                m_l = target_probs_exp * (1.0 - frac)
                m_u = target_probs_exp * frac
                target_probs = torch.zeros(
                    batch_size, num_bins, dtype=target_probs_exp.dtype, device=target_probs_exp.device
                )
                target_probs.scatter_add_(1, lower, m_l)
                target_probs.scatter_add_(1, upper, m_u)
            else:
                target_probs = _compute_categorical_td_target(
                    target_log_probs=next_q_log_probs,
                    reward=batch["reward"],  # type: ignore
                    done=batch["terminated"],  # type: ignore
                    actor_entropy=next_actor_entropy,
                    gamma=float(gamma_for_td),
                    num_bins=num_bins,
                    min_v=min_v,
                    max_v=max_v,
                )
            max_entropy_bonus = next_actor_entropy.max()

        # Compute predicted q-value
        pred_qs_all, pred_q_infos = critic(
            observations=obs_all,
            actions=act_all,
            training=True,
        )
        pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]

        ce_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)  # (2, B)
        # Critic-only weights (innovation 3). Actor still uses sample_weight separately.
        critic_weight = _batch_critic_weight(batch, ce_loss.shape[1], device)
        if critic_weight is None:
            critic_loss = ce_loss.mean()
        else:
            critic_loss = (ce_loss * critic_weight.unsqueeze(0)).mean()
        ordered_info = {}
        if ordered_budget > 0:
            from .study import ordered_loss
            extra, ordered_info = ordered_loss(pred_log_probs, target_probs, ordered_budget)
            ordered_info["base_ce"] = critic_loss.detach()
            critic_loss = critic_loss + extra
        # Expose per-sample CE (mean over twin heads) for reducible-loss bookkeeping.
        batch["critic_ce_per_sample"] = ce_loss.mean(dim=0).detach()

        # Scheduling residuals from the SAME forward (detached). Does not alter critic_loss.
        from flash_rl.agents.flashSAC.critic_budget.common import distributional_residuals

        _resid = distributional_residuals(
            target_probs=target_probs.detach(),
            pred_log_probs=pred_log_probs.detach(),
        )

    # Gradient step
    assert critic.optimizer is not None
    critic.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(critic_loss).backward()  # type: ignore
        grad_scaler.step(critic.optimizer)
        grad_scaler.update()
    else:
        critic_loss.backward()  # type: ignore
        critic.optimizer.step()

    # LR scheduler
    if critic.scheduler is not None:
        critic.scheduler.step()

    # Weight Normalization
    critic.normalize_parameters()

    update_info = {
        "loss": critic_loss,
        "max_entropy_bonus": max_entropy_bonus,
        **ordered_info,
        "D_mean": _resid["D_mean"],
        "D_tail": _resid["D_tail"],
        "JS_mean": _resid["JS_mean"],
        "JS_tail": _resid["JS_tail"],
    }
    update_info = add_prefix_to_keys(update_info, "critic")

    return update_info


@torch.no_grad()
def update_target_network(
    target_network: Network,
) -> dict[str, torch.Tensor]:
    # Use prepared/compiled EMA function for update
    target_network.ema_update_parameters()
    info: dict[str, torch.Tensor] = {}
    return info


def update_temperature(
    temperature: Network,
    entropy: torch.Tensor,
    target_entropy: float,
) -> dict[str, torch.Tensor]:
    """Update temperature network.

    Args:
        temperature: Temperature network.
        entropy: Current entropy value.
        target_entropy: Target entropy value.
    """

    temperature_value = temperature().clone()
    temperature_loss = temperature_value * (entropy.detach() - target_entropy).mean()

    assert temperature.optimizer is not None
    temperature.optimizer.zero_grad(set_to_none=True)
    temperature_loss.backward()
    temperature.optimizer.step()
    if temperature.scheduler is not None:
        temperature.scheduler.step()

    update_info = {
        "value": temperature_value,
        "loss": temperature_loss,
    }
    update_info = add_prefix_to_keys(update_info, "temperature")

    return update_info
