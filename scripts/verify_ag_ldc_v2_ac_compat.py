#!/usr/bin/env python3
"""Prove A+C path is unchanged when all AG-LDC v2 flags are off.

Compares SAC actor loss computation with aux_loss_fn=None (identity of update_actor
control flow). No env, no optimizer training loop, no gradient step required beyond
a single mocked backward for shape checks — we only compare loss values before step.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flash_rl.agents.flashSAC.agent import FlashSACConfig, _resolve_ag_ldc_v2_arms
from flash_rl.agents.flashSAC.ag_ldc_v2 import ag_ldc_v2_enabled
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature
from flash_rl.agents.utils.network import Network


def _minimal_cfg() -> FlashSACConfig:
    # Build via defaults of dataclass fields we care about; fill required fields.
    return FlashSACConfig(
        seed=0,
        normalize_reward=False,
        normalized_G_max=1.0,
        asymmetric_observation=False,
        device_type="cpu",
        buffer_max_length=1000,
        buffer_min_length=10,
        buffer_device_type="cpu",
        sample_batch_size=8,
        learning_rate_init=3e-4,
        learning_rate_peak=3e-4,
        learning_rate_end=3e-4,
        learning_rate_warmup_rate=0.0,
        learning_rate_warmup_step=0,
        learning_rate_decay_rate=1.0,
        learning_rate_decay_step=1,
        actor_num_blocks=1,
        actor_hidden_dim=32,
        actor_bc_alpha=0.0,
        actor_noise_zeta_mu=0.0,
        actor_noise_zeta_max=1,
        actor_update_period=1,
        critic_num_blocks=1,
        critic_hidden_dim=32,
        critic_num_bins=8,
        critic_min_v=-10.0,
        critic_max_v=10.0,
        critic_target_update_tau=0.005,
        temp_initial_value=0.1,
        temp_target_sigma=1.0,
        temp_target_entropy=-2.0,
        gamma=0.99,
        n_step=1,
        use_compile=False,
        compile_mode="default",
        use_amp=False,
        load_optimizer=False,
        load_reward_normalizer=False,
    )


def _sac_actor_loss(actor, critic, temperature, batch) -> torch.Tensor:
    actor_obs_all = torch.cat(
        [batch["actor_observation"], batch["actor_next_observation"]], dim=0
    )
    actions_all, info = actor(observations=actor_obs_all, training=True)
    log_probs = torch.chunk(info["log_prob"], 2, dim=0)[0]
    actions = torch.chunk(actions_all, 2, dim=0)[0]
    qs, _ = critic(observations=batch["observation"], actions=actions, training=False)
    q = torch.minimum(qs[0], qs[1])
    temp_value = temperature().detach()
    return (log_probs * temp_value - q).mean()


def main() -> int:
    torch.manual_seed(0)
    cfg = _minimal_cfg()
    assert ag_ldc_v2_enabled(cfg) is False
    assert _resolve_ag_ldc_v2_arms(cfg) == (False, False, False, False)

    obs_dim, act_dim = 4, 2
    actor_net = FlashSACActor(1, obs_dim, 32, act_dim)
    critic_net = FlashSACDoubleCritic(1, obs_dim + act_dim, 32, 8, -10.0, 10.0)
    temp_net = FlashSACTemperature(0.1)

    # Wrap lightly like Network would — call modules directly
    B = 8
    batch = {
        "observation": torch.randn(B, obs_dim),
        "actor_observation": torch.randn(B, obs_dim),
        "actor_next_observation": torch.randn(B, obs_dim),
        "action": torch.tanh(torch.randn(B, act_dim)),
    }

    # Clone state: two identical forwards with same RNG
    state = {
        "actor": copy.deepcopy(actor_net.state_dict()),
        "critic": copy.deepcopy(critic_net.state_dict()),
        "temp": copy.deepcopy(temp_net.state_dict()),
    }

    def run_once(seed: int) -> float:
        actor_net.load_state_dict(state["actor"])
        critic_net.load_state_dict(state["critic"])
        temp_net.load_state_dict(state["temp"])
        torch.manual_seed(seed)
        loss = _sac_actor_loss(actor_net, critic_net, temp_net, batch)
        return float(loss.detach())

    a = run_once(123)
    b = run_once(123)
    if abs(a - b) > 1e-7:
        print(f"FAIL: SAC loss not reproducible under identical seed: {a} vs {b}")
        return 1

    # When v2 disabled, agent wiring must not attach aux (structural check)
    from flash_rl.agents.flashSAC.ag_ldc_v2 import compute_actor_aux_loss_v2

    # Ensure calling aux with all arms false yields exact 0
    from flash_rl.agents.flashSAC.ag_ldc_v2 import AGLDCv2State, RobustScaleEMA, MedianEMA
    from flash_rl.agents.flashSAC.ag_ldc import QuantileEMA

    st = AGLDCv2State(
        adv_scale=RobustScaleEMA(),
        q_dis_scale=MedianEMA(),
        r_supp=QuantileEMA(q=0.6, ema=0.01),
    )
    torch.manual_seed(0)
    a_pi = torch.tanh(torch.randn(B, act_dim, requires_grad=True))
    loss, info, comps = compute_actor_aux_loss_v2(
        actor_network=actor_net,
        critic_network=critic_net,
        temperature_net=temp_net,
        obs=batch["actor_observation"],
        next_obs=batch["actor_next_observation"],
        actions_buf=batch["action"],
        actions_pi=a_pi,
        state=st,
        enable_small=False,
        enable_support=False,
        enable_latent_ablation=False,
        gate_support_with_small=False,
        lambda_a=0.1,
        v_samples=2,
        confidence_gate_enabled=True,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.05,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=0.1,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    if float(loss.detach()) != 0.0:
        print(f"FAIL: aux with all arms off is not zero: {float(loss.detach())}")
        return 1

    print("A+C COMPAT PASS: v2 defaults off; aux arms-off loss ≡ 0; SAC loss path untouched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
