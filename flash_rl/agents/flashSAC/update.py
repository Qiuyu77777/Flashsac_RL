from typing import Any, Callable, Optional

import torch
from torch.amp.grad_scaler import GradScaler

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
    """Optional per-sample loss weights. Mean-normalized weights keep scale ~1."""
    w = batch.get("sample_weight")
    if w is None:
        return None
    assert isinstance(w, torch.Tensor)
    w = w.to(device=device, dtype=torch.float32).reshape(-1)
    if w.numel() != batch_size:
        raise ValueError(f"sample_weight length {w.numel()} != batch size {batch_size}")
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
    """

    ag_info: dict[str, float] = {}
    actor_opt_info: dict[str, float] = {}
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        actor_obs_all = torch.cat([batch["actor_observation"], batch["actor_next_observation"]], dim=0)  # type: ignore
        actions_all, info = actor(
            observations=actor_obs_all,
            training=True,
        )
        log_probs_all = info["log_prob"]

        actions = torch.chunk(actions_all, 2, dim=0)[0]
        log_probs = torch.chunk(log_probs_all, 2, dim=0)[0]

        # Disable critic gradients to prevent CUDA graph overwriting
        critic.network.requires_grad_(False)
        qs, q_infos = critic(
            observations=batch["observation"],
            actions=actions,
            training=False,
        )
        q = torch.minimum(qs[0], qs[1])
        critic.network.requires_grad_(True)

        temp_value = temperature().detach()
        per_sample = log_probs * temp_value - q
        sample_weight = _batch_sample_weight(batch, per_sample.shape[0], device)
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

        entropy = -log_probs.mean()
        mean_action = actions.mean()

    # Gradient step
    assert actor.optimizer is not None
    actor.optimizer.zero_grad(set_to_none=True)
    owns_step = bool(
        actor_opt_ctrl is not None and getattr(actor_opt_ctrl, "owns_optimizer_step", False)
    )
    if actor_opt_ctrl is not None and hasattr(actor_opt_ctrl, "set_context"):
        actor_opt_ctrl.set_context(batch=batch, device=device)

    if use_amp:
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
        actor_loss.backward()
        if actor_opt_ctrl is not None:
            actor_opt_info.update(actor_opt_ctrl.after_backward(actor))
        if owns_step:
            actor_opt_info.update(actor_opt_ctrl.run_optimizer_step(actor))
        else:
            actor.optimizer.step()

    # LR scheduler (LambdaLR overwrites pg['lr'] → clears any temporary ASS/NATR scale)
    if actor.scheduler is not None:
        actor.scheduler.step()

    if actor_opt_ctrl is not None:
        actor_opt_info.update(actor_opt_ctrl.after_step(actor))

    # Weight Normalization
    # NOTE: Make sure you finish all computation before this (e.g., computing info values)
    actor.normalize_parameters()

    update_info: dict[str, Any] = {
        "loss": actor_loss,
        "entropy": entropy,
        "mean_action": mean_action,
    }
    update_info = add_prefix_to_keys(update_info, "actor")
    update_info.update(ag_info)
    update_info.update(actor_opt_info)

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

            # Compute target probs
            target_probs = _compute_categorical_td_target(
                target_log_probs=next_q_log_probs,
                reward=batch["reward"],  # type: ignore
                done=batch["terminated"],  # type: ignore
                actor_entropy=next_actor_entropy,
                gamma=gamma**n_step,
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
        sample_weight = _batch_sample_weight(batch, ce_loss.shape[1], device)
        if sample_weight is None:
            critic_loss = ce_loss.mean()
        else:
            # Broadcast weight over the two critics; mean preserves original scale when w≡1.
            critic_loss = (ce_loss * sample_weight.unsqueeze(0)).mean()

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
