"""Unit tests for Fresh–Stale Mixing + Age-Weighted Sampling."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from flash_rl.buffers.sample_schedule import (
    ScheduleConfig,
    ScheduledSampler,
    compute_age_sampling_probs,
    validate_schedule_config,
)
from flash_rl.buffers.torch_buffer import TorchUniformBuffer


def _make_buffer(max_length: int = 100, min_length: int = 10, batch_size: int = 8):
    obs = gym.spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
    act = gym.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
    return TorchUniformBuffer(
        observation_space=obs,
        action_space=act,
        n_step=1,
        gamma=0.99,
        max_length=max_length,
        min_length=min_length,
        sample_batch_size=batch_size,
        device_type="cpu",
    )


def _fill(buf: TorchUniformBuffer, n: int) -> None:
    for i in range(n):
        obs = np.full((1, 4), float(i), dtype=np.float32)
        act = np.zeros((1, 2), dtype=np.float32)
        rew = np.array([1.0], dtype=np.float32)
        z = np.array([0.0], dtype=np.float32)
        nxt = np.full((1, 4), float(i + 1), dtype=np.float32)
        buf.add(
            {
                "observation": obs,
                "action": act,
                "reward": rew,
                "terminated": z,
                "truncated": z,
                "next_observation": nxt,
            }
        )


def test_ratio_validation_sum():
    with pytest.raises(ValueError):
        validate_schedule_config(
            ScheduleConfig(enable_fresh_stale_mixing=True, fresh_data_ratio=0.4, stale_data_ratio=0.4)
        )


def test_ratio_default_complement():
    cfg = validate_schedule_config(
        ScheduleConfig(enable_fresh_stale_mixing=True, fresh_data_ratio=0.25, stale_data_ratio=None)
    )
    assert cfg.stale_data_ratio == pytest.approx(0.75)


def test_fresh_stale_ratio_approximately():
    torch.manual_seed(0)
    buf = _make_buffer(max_length=200, min_length=20, batch_size=64)
    _fill(buf, 150)
    sampler = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            fresh_data_ratio=0.25,
            stale_data_ratio=0.75,
            fresh_data_window=20,
            enable_age_weighted_sampling=False,
        ),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 150)
    ratios = []
    for _ in range(40):
        batch = sampler.sample(64)
        ratios.append(sampler.get_stats()["schedule/fresh_ratio"])
        assert batch["observation"].shape[0] == 64
        assert "sample_weight" in batch
    assert 0.10 <= float(np.mean(ratios)) <= 0.45


def test_fresh_stale_age_weighted_runs():
    """Fresh–Stale + age-weighted β=1 path used on HalfCheetah."""
    torch.manual_seed(1)
    buf = _make_buffer(max_length=200, min_length=20, batch_size=32)
    _fill(buf, 150)
    sampler = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            fresh_data_ratio=0.3,
            fresh_data_window=20,
            enable_age_weighted_sampling=True,
            age_decay_mode="exponential",
            age_decay_beta=1.0,
            age_scale=100.0,
            uniform_mix=0.1,
        ),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 150)
    batch = sampler.sample(32)
    st = sampler.get_stats()
    assert batch["observation"].shape[0] == 32
    assert st["schedule/c_age_enabled"] == 1.0
    assert 0.05 <= st["schedule/fresh_ratio"] <= 0.6


def test_age_probs_beta1_prefers_newer():
    ages = torch.tensor([0.0, 50.0, 100.0])
    p = compute_age_sampling_probs(ages, "exponential", 100.0, 1.0, 1.0, 0.05, 0.0)
    assert p[0] > p[1] > p[2]


def test_overwrite_updates_birth():
    buf = _make_buffer(max_length=20, min_length=5, batch_size=4)
    _fill(buf, 20)
    sampler = ScheduledSampler(
        buf,
        ScheduleConfig(enable_fresh_stale_mixing=True, fresh_data_window=5),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 20)
    before = int(sampler._global_writes)
    sampler.notify_writes(0, 5)
    assert sampler._global_writes == before + 5
    assert torch.all(sampler._slot_birth[:5] >= 0)


def test_disabled_path_matches_buffer_api():
    buf = _make_buffer()
    _fill(buf, 30)
    sampler = ScheduledSampler(buf, ScheduleConfig(), torch.device("cpu"))
    assert sampler.enabled is False
    batch = sampler.sample()
    assert "observation" in batch
    assert "sample_weight" not in batch
