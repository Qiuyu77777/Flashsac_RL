"""Unit tests for innovation-3 rollout / experience-quality evaluators."""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.rollout_eval import build_rollout_eval_controller
from flash_rl.agents.flashSAC.rollout_eval.common import attach_critic_weight
from flash_rl.agents.flashSAC.rollout_eval.compound_nstep import CompoundNStepEvaluator
from flash_rl.agents.flashSAC.rollout_eval.reducible_loss import ReducibleLossEvaluator
from flash_rl.agents.flashSAC.rollout_eval.similarity import SimilarityEvaluator
from flash_rl.agents.flashSAC.update import _batch_critic_weight, _batch_sample_weight
from flash_rl.buffers.torch_buffer import TorchUniformBuffer


def test_critic_weight_does_not_affect_sample_weight():
    batch = {"sample_weight": torch.ones(8), "critic_weight": torch.tensor([2.0] * 8)}
    sw = _batch_sample_weight(batch, 8, torch.device("cpu"))
    cw = _batch_critic_weight(batch, 8, torch.device("cpu"))
    assert sw is not None and torch.allclose(sw, torch.ones(8))
    assert cw is not None and abs(float(cw.mean()) - 1.0) < 1e-5


def test_attach_critic_weight_floor_and_mean():
    batch: dict = {}
    stats = attach_critic_weight(batch, torch.tensor([0.01, 0.01, 10.0, 10.0]), 0.2, 2.0)
    assert float(batch["critic_weight"].min()) >= 0.2 - 1e-5
    # Floor re-clip after normalize can nudge mean slightly off 1.
    assert abs(float(batch["critic_weight"].mean()) - 1.0) < 0.05
    assert "rollout_eval/w_mean" in stats


def test_buffer_stores_traj_meta_and_write_gen():
    obs = gym.spaces.Box(-1, 1, (4,), np.float32)
    act = gym.spaces.Box(-1, 1, (2,), np.float32)
    buf = TorchUniformBuffer(obs, act, 1, 0.99, 64, 1, 8, "cpu")
    for t in range(5):
        buf.add(
            {
                "observation": np.zeros((1, 4), np.float32),
                "action": np.zeros((1, 2), np.float32),
                "reward": np.ones(1, np.float32),
                "terminated": np.zeros(1, np.float32),
                "truncated": np.zeros(1, np.float32),
                "next_observation": np.zeros((1, 4), np.float32),
                "episode_id": np.array([7], np.int64),
                "timestep": np.array([t], np.int64),
                "env_id": np.array([0], np.int64),
            }
        )
    b = buf.sample(sample_idxs=torch.tensor([0, 1, 2]))
    assert "episode_id" in b and "write_gen" in b and "buffer_idx" in b
    assert int(b["episode_id"][0].item()) == 7
    assert int(b["write_gen"][0].item()) >= 1


def test_factory_builds_each_method():
    for m in (
        "rollout_similarity",
        "rollout_q_consistency",
        "rollout_reducible_loss",
        "rollout_compound_nstep",
    ):
        cfg = SimpleNamespace(
            rollout_eval_method=m,
            buffer_max_length=128,
            rollout_eval_w_min=0.2,
            rollout_eval_w_max=2.0,
            rollout_sim_hidden=32,
            rollout_sim_emb=8,
            rollout_sim_lr=3e-4,
            rollout_sim_temperature=0.1,
            rollout_sim_temporal_window=5,
            rollout_qc_disagree_scale=1.0,
            rollout_qc_td_scale=1.0,
            rollout_qc_ema_decay=0.05,
            rollout_rl_ema_decay=0.1,
            rollout_nstep_max_n=3,
            rollout_nstep_mix_lambda=0.5,
        )
        ctrl = build_rollout_eval_controller(cfg, obs_dim=4, act_dim=2, device=torch.device("cpu"))
        assert ctrl is not None
        assert ctrl.method_name == m


def test_similarity_sets_critic_weight():
    ctrl = SimilarityEvaluator(4, 2, device=torch.device("cpu"), hidden=32, emb=8)
    B = 16
    batch = {
        "observation": torch.randn(B, 4),
        "action": torch.randn(B, 2),
        "next_observation": torch.randn(B, 4),
        "episode_id": torch.zeros(B, dtype=torch.long),
        "timestep": torch.arange(B),
        "reward": torch.zeros(B),
        "terminated": torch.zeros(B),
    }

    class _Dummy:
        pass

    stats = ctrl.before_critic(
        batch,
        critic=_Dummy(),
        target_critic=_Dummy(),
        actor=_Dummy(),
        temperature=_Dummy(),
        buffer=None,
        device=torch.device("cpu"),
        gamma=0.99,
        n_step=1,
        min_v=-10,
        max_v=10,
        num_bins=51,
    )
    assert "critic_weight" in batch
    assert abs(float(batch["critic_weight"].mean()) - 1.0) < 1e-3
    assert "rollout_eval/sim_mean" in stats


def test_reducible_slot_tables_bounded():
    ctrl = ReducibleLossEvaluator(32, device=torch.device("cpu"))
    assert ctrl._loss_ema.numel() == 32
    ctrl._seen[3] = True
    ctrl._gen_at_stat[3] = 1
    ctrl._loss_ema[3] = 2.0
    assert float(ctrl._loss_ema[3]) == 2.0


def test_compound_builds_horizon_with_meta():
    obs = gym.spaces.Box(-1, 1, (3,), np.float32)
    act = gym.spaces.Box(-1, 1, (1,), np.float32)
    buf = TorchUniformBuffer(obs, act, 1, 0.99, 32, 1, 4, "cpu")
    for t in range(6):
        buf.add(
            {
                "observation": np.zeros((1, 3), np.float32),
                "action": np.zeros((1, 1), np.float32),
                "reward": np.ones(1, np.float32) * (t + 1),
                "terminated": np.array([1.0 if t == 5 else 0.0], np.float32),
                "truncated": np.zeros(1, np.float32),
                "next_observation": np.zeros((1, 3), np.float32),
                "episode_id": np.array([0], np.int64),
                "timestep": np.array([t], np.int64),
                "env_id": np.array([0], np.int64),
            }
        )
    ctrl = CompoundNStepEvaluator(max_n=3, mix_lambda=0.5)
    batch = {
        "reward": buf._rewards[:4].clone(),
        "terminated": buf._terminateds[:4].clone(),
        "next_observation": buf._next_observations[:4].clone(),
        "buffer_idx": torch.arange(4),
        "observation": buf._observations[:4].clone(),
        "action": buf._actions[:4].clone(),
    }
    stats = ctrl.before_critic(
        batch,
        critic=None,
        target_critic=None,
        actor=None,
        temperature=None,
        buffer=buf,
        device=torch.device("cpu"),
        gamma=0.99,
        n_step=1,
        min_v=-1,
        max_v=1,
        num_bins=51,
    )
    assert stats["rollout_eval/nstep_mean_horizon"] >= 1.0
    assert "rollout_eval_gamma_eff" in batch
    assert stats["rollout_eval/nstep_offpolicy_is"] == 0.0


def test_original_kl_keep_min_alpha_unchanged():
    kl = KLTrustRegion()
    assert kl.method_name == "kl"
