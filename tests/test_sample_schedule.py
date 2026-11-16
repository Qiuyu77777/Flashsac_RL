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
    effective_age_decay_beta,
    validate_schedule_config,
)
from flash_rl.buffers.torch_buffer import TorchUniformBuffer


def _delayed_cfg(**kwargs) -> ScheduleConfig:
    base = dict(
        enable_fresh_stale_mixing=True,
        fresh_data_ratio=0.3,
        fresh_data_window=20,
        enable_age_weighted_sampling=True,
        age_decay_mode="exponential",
        age_decay_beta=0.2,
        age_scale=100.0,
        uniform_mix=0.1,
        age_decay_enable_after_env_steps=100_000,
        age_decay_warmup_env_steps=0,
    )
    base.update(kwargs)
    return ScheduleConfig(**base)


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


def test_beta0_equals_uniform_even_with_uniform_mix():
    """β=0 must yield equal within-pool probs (A-equivalent uniform)."""
    ages = torch.tensor([0.0, 1e3, 5e4, 1e5, 9e5])
    for mix in (0.0, 0.1, 0.5):
        p = compute_age_sampling_probs(ages, "exponential", 1e5, 0.0, 1.0, 0.05, mix)
        assert torch.allclose(p, torch.full_like(p, 1.0 / p.numel()), atol=1e-6), mix


def test_a_only_vs_ac_beta0_pool_sampling_uniform():
    """A-only (C off) and A+C β=0 both sample uniformly inside a pool."""
    torch.manual_seed(0)
    buf = _make_buffer(max_length=200, min_length=20, batch_size=64)
    _fill(buf, 150)
    a = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            fresh_data_ratio=0.3,
            fresh_data_window=20,
            enable_age_weighted_sampling=False,
        ),
        torch.device("cpu"),
    )
    ac0 = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            fresh_data_ratio=0.3,
            fresh_data_window=20,
            enable_age_weighted_sampling=True,
            age_decay_beta=0.0,
            uniform_mix=0.1,
            age_scale=100.0,
        ),
        torch.device("cpu"),
    )
    a.notify_writes(0, 150)
    ac0.notify_writes(0, 150)
    # Probability vectors on the same fresh pool must be uniform for both.
    n = a._num()
    fw = 20
    fresh = a._physical_by_age_range(0, min(fw, n) - 1)
    pa = a._pool_probs(fresh)
    pc = ac0._pool_probs(fresh)
    assert torch.allclose(pa, torch.full_like(pa, 1.0 / fresh.numel()), atol=1e-6)
    assert torch.allclose(pc, torch.full_like(pc, 1.0 / fresh.numel()), atol=1e-6)
    ac0.sample(32)
    assert ac0.get_stats()["schedule/c_age_enabled"] == 1.0
    assert ac0.get_stats()["schedule/age_beta"] == 0.0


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


# ----- A+C-v2 delayed age-decay β (hard switch) -----


def test_legacy_defaults_use_target_beta_from_step_zero():
    """Missing/default delay fields ⇒ effective β equals target from env_step=0."""
    cfg = ScheduleConfig(
        enable_age_weighted_sampling=True,
        age_decay_beta=0.2,
    )
    assert cfg.age_decay_enable_after_env_steps == 0
    assert cfg.age_decay_warmup_env_steps == 0
    assert (
        effective_age_decay_beta(
            0,
            enable_age_weighted_sampling=True,
            age_decay_beta=0.2,
            age_decay_enable_after_env_steps=cfg.age_decay_enable_after_env_steps,
            age_decay_warmup_env_steps=cfg.age_decay_warmup_env_steps,
        )
        == 0.2
    )
    buf = _make_buffer(max_length=50, min_length=5, batch_size=8)
    _fill(buf, 40)
    sampler = ScheduledSampler(buf, cfg, torch.device("cpu"))
    # No set_env_step: _env_step defaults to 0 with enable_after=0 ⇒ target β.
    sampler.notify_writes(0, 40)
    sampler.sample(8)
    st = sampler.get_stats()
    assert st["schedule/age_beta"] == pytest.approx(0.2)
    assert st["schedule/age_beta_target"] == pytest.approx(0.2)
    assert st["schedule/c_age_enabled"] == 1.0


def test_effective_beta_hard_switch_thresholds():
    kwargs = dict(
        enable_age_weighted_sampling=True,
        age_decay_beta=0.2,
        age_decay_enable_after_env_steps=100_000,
        age_decay_warmup_env_steps=0,
    )
    assert effective_age_decay_beta(99_999, **kwargs) == 0.0
    assert effective_age_decay_beta(100_000, **kwargs) == 0.2
    assert effective_age_decay_beta(100_001, **kwargs) == 0.2
    assert effective_age_decay_beta(1_000_000, **kwargs) == 0.2


def test_sampler_delayed_beta_and_logs_match_sampling():
    buf = _make_buffer(max_length=200, min_length=20, batch_size=32)
    _fill(buf, 150)
    sampler = ScheduledSampler(buf, _delayed_cfg(), torch.device("cpu"))
    sampler.notify_writes(0, 150)

    sampler.set_env_step(99_999)
    sampler.sample(32)
    st = sampler.get_stats()
    assert st["schedule/env_step"] == 99_999.0
    assert st["schedule/age_beta"] == 0.0
    assert st["schedule/age_beta_target"] == pytest.approx(0.2)
    assert sampler.effective_beta() == 0.0
    # Pool probs at β_eff=0 are uniform (C path still on).
    fresh = sampler._physical_by_age_range(0, 19)
    p = sampler._pool_probs(fresh)
    assert torch.allclose(p, torch.full_like(p, 1.0 / fresh.numel()), atol=1e-6)

    sampler.set_env_step(100_000)
    sampler.sample(32)
    st = sampler.get_stats()
    assert st["schedule/env_step"] == 100_000.0
    assert st["schedule/age_beta"] == pytest.approx(0.2)
    assert sampler.effective_beta() == pytest.approx(0.2)
    # Deterministic bias check lives in test_age_sampling_probs_fixed_ages_beta_bias
    # (fixed ages, no RNG). Here only confirm logged β matches effective_beta.

    sampler.set_env_step(250_000)
    sampler.sample(32)
    assert sampler.get_stats()["schedule/age_beta"] == pytest.approx(0.2)


def test_age_sampling_probs_fixed_ages_beta_bias():
    """Fixed ages: β=0 uniform; β=0.2 strictly prefers newer; probs valid. No RNG."""
    # age 0 = newest, age 100 = oldest; age_scale=100 ⇒ u = [0, 0.5, 1.0]
    ages = torch.tensor([0.0, 50.0, 100.0])
    age_scale = 100.0
    uniform_mix = 0.0  # isolate pure age weighting

    p0 = compute_age_sampling_probs(
        ages, "exponential", age_scale, beta=0.0, alpha=1.0, q_min=0.05, uniform_mix=uniform_mix
    )
    assert torch.allclose(p0, torch.full_like(p0, 1.0 / 3.0), atol=1e-6)
    assert float(p0.sum().item()) == pytest.approx(1.0)
    assert torch.all(p0 >= 0)

    p = compute_age_sampling_probs(
        ages, "exponential", age_scale, beta=0.2, alpha=1.0, q_min=0.05, uniform_mix=uniform_mix
    )
    # q = exp(-β u) ⇒ q0=1 > q1=exp(-0.1) > q2=exp(-0.2); same order after normalize.
    assert float(p[0].item()) > float(p[1].item()) > float(p[2].item())
    assert float(p.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert torch.all(p >= 0)

    # With default-like uniform_mix=0.1, newer must still strictly beat older.
    p_mix = compute_age_sampling_probs(
        ages, "exponential", age_scale, beta=0.2, alpha=1.0, q_min=0.05, uniform_mix=0.1
    )
    assert float(p_mix[0].item()) > float(p_mix[2].item())
    assert float(p_mix.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert torch.all(p_mix >= 0)


def test_a_still_works_when_effective_beta_zero():
    """A pools + fallback unchanged while C is on with β_eff=0."""
    torch.manual_seed(0)
    # Small buffer so stale pool is empty early → fill_from_other on stale.
    buf = _make_buffer(max_length=30, min_length=5, batch_size=16)
    _fill(buf, 15)
    sampler = ScheduledSampler(
        buf,
        _delayed_cfg(
            fresh_data_window=20,
            fresh_data_ratio=0.5,
            partition_fallback="fill_from_other",
            age_decay_enable_after_env_steps=100_000,
        ),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 15)
    sampler.set_env_step(1)
    assert sampler.effective_beta() == 0.0
    batch = sampler.sample(16)
    st = sampler.get_stats()
    assert batch["observation"].shape[0] == 16
    assert st["schedule/target_fresh_ratio"] == pytest.approx(0.5)
    assert st["schedule/fresh_count"] + st["schedule/stale_count"] >= 16 - 1e-6
    # Stale pool empty (n=15 < window=20) ⇒ stale fill should fire.
    assert st["schedule/stale_fill_count"] > 0
    assert st["schedule/c_age_enabled"] == 1.0
    assert st["schedule/age_beta"] == 0.0


def test_c_master_switch_off_ignores_delay_fields():
    buf = _make_buffer(max_length=100, min_length=10, batch_size=16)
    _fill(buf, 80)
    cfg = ScheduleConfig(
        enable_fresh_stale_mixing=True,
        fresh_data_ratio=0.3,
        fresh_data_window=20,
        enable_age_weighted_sampling=False,
        age_decay_beta=0.2,
        age_decay_enable_after_env_steps=100_000,
    )
    sampler = ScheduledSampler(buf, cfg, torch.device("cpu"))
    sampler.notify_writes(0, 80)
    sampler.set_env_step(500_000)
    fresh = sampler._physical_by_age_range(0, 19)
    # C-off path: uniform via randint branch, not multinomial.
    p = sampler._pool_probs(fresh)
    assert torch.allclose(p, torch.full_like(p, 1.0 / fresh.numel()), atol=1e-6)
    sampler.sample(16)
    st = sampler.get_stats()
    assert st["schedule/c_age_enabled"] == 0.0
    assert st["schedule/age_beta"] == 0.0
    assert effective_age_decay_beta(
        500_000,
        enable_age_weighted_sampling=False,
        age_decay_beta=0.2,
        age_decay_enable_after_env_steps=100_000,
        age_decay_warmup_env_steps=0,
    ) == 0.0


def test_threshold_uses_env_step_not_updates_or_writes():
    buf = _make_buffer(max_length=50, min_length=5, batch_size=8)
    _fill(buf, 40)
    sampler = ScheduledSampler(buf, _delayed_cfg(), torch.device("cpu"))
    sampler.notify_writes(0, 40)
    sampler.set_env_step(50_000)
    for _ in range(20):
        sampler.sample(8)
        # Extra writes must not unlock β.
        sampler.notify_writes(0, 1)
    assert sampler._updates == 20
    assert sampler._global_writes > 40
    assert sampler.effective_beta() == 0.0
    assert sampler.get_stats()["schedule/age_beta"] == 0.0

    sampler.set_env_step(100_000)
    sampler.sample(8)
    assert sampler.effective_beta() == pytest.approx(0.2)


def test_ring_overwrite_does_not_drift_beta_schedule():
    buf = _make_buffer(max_length=20, min_length=5, batch_size=4)
    _fill(buf, 20)
    sampler = ScheduledSampler(buf, _delayed_cfg(fresh_data_window=5), torch.device("cpu"))
    sampler.notify_writes(0, 20)
    sampler.set_env_step(99_999)
    for _ in range(5):
        sampler.notify_writes(0, 10)
    assert sampler.effective_beta() == 0.0
    sampler.set_env_step(100_000)
    assert sampler.effective_beta() == pytest.approx(0.2)
    phys = torch.arange(20, device=sampler._slot_birth.device)
    ages = sampler.sample_ages(phys)
    assert torch.all(ages >= 0)
    assert int(ages.min().item()) == 0


def test_delay_config_validation_errors():
    with pytest.raises(ValueError, match="age_decay_enable_after_env_steps"):
        validate_schedule_config(
            ScheduleConfig(age_decay_enable_after_env_steps=-1)
        )
    with pytest.raises(ValueError, match="age_decay_warmup_env_steps"):
        validate_schedule_config(
            ScheduleConfig(age_decay_warmup_env_steps=-1)
        )
    with pytest.raises(ValueError, match="not supported yet"):
        validate_schedule_config(
            ScheduleConfig(
                enable_age_weighted_sampling=True,
                age_decay_warmup_env_steps=50_000,
            )
        )


def test_ages_not_full_full_wrap_and_fallback_partition_stable():
    """physical_ages / sample_ages across fill states; delay does not alter A targets."""
    # Not full
    buf = _make_buffer(max_length=50, min_length=5, batch_size=8)
    _fill(buf, 20)
    sampler = ScheduledSampler(
        buf,
        _delayed_cfg(fresh_data_window=5, age_decay_enable_after_env_steps=100_000),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 20)
    newest = (sampler._current_idx() - 1) % 50
    assert int(sampler.physical_ages(torch.tensor([newest]))[0]) == 0
    assert int(sampler.sample_ages(torch.tensor([newest]))[0]) == 0
    fresh_pool = sampler._physical_by_age_range(0, 4)
    assert fresh_pool.numel() == 5

    # Full buffer
    buf_full = _make_buffer(max_length=30, min_length=5, batch_size=8)
    _fill(buf_full, 30)
    s_full = ScheduledSampler(
        buf_full,
        _delayed_cfg(fresh_data_window=5, age_decay_enable_after_env_steps=100_000),
        torch.device("cpu"),
    )
    s_full.notify_writes(0, 30)
    assert s_full._num() == 30
    newest_f = (s_full._current_idx() - 1) % 30
    assert int(s_full.physical_ages(torch.tensor([newest_f]))[0]) == 0
    assert int(s_full.sample_ages(torch.tensor([newest_f]))[0]) == 0

    # Ring wrap: add more transitions and notify the real write range (as agent does).
    start = int(buf_full._current_idx)
    _fill(buf_full, 8)
    end = int(buf_full._current_idx)
    n_written = (end - start) % 30
    assert n_written == 8
    s_full.notify_writes(start, n_written)
    newest_w = (s_full._current_idx() - 1) % 30
    assert int(s_full.physical_ages(torch.tensor([newest_w]))[0]) == 0
    assert int(s_full.sample_ages(torch.tensor([newest_w]))[0]) == 0

    # Fallback: n < fresh window ⇒ stale empty, fill_from_other; target ratio unchanged
    buf_small = _make_buffer(max_length=20, min_length=4, batch_size=8)
    _fill(buf_small, 10)
    s_fb = ScheduledSampler(
        buf_small,
        _delayed_cfg(
            fresh_data_window=15,
            fresh_data_ratio=0.5,
            partition_fallback="fill_from_other",
            age_decay_enable_after_env_steps=100_000,
        ),
        torch.device("cpu"),
    )
    s_fb.notify_writes(0, 10)
    s_fb.set_env_step(50)
    s_fb.sample(8)
    st = s_fb.get_stats()
    assert st["schedule/target_fresh_ratio"] == pytest.approx(0.5)
    assert st["schedule/stale_fill_count"] > 0
    assert s_fb.effective_beta() == 0.0
    # Partition still uses physical age window, independent of β schedule.
    assert s_fb._physical_by_age_range(0, min(15, 10) - 1).numel() == 10


def test_set_env_step_before_sample_order():
    """Simulates train.py: set_schedule_env_step(env_step) then sample inside update."""
    buf = _make_buffer(max_length=80, min_length=10, batch_size=8)
    _fill(buf, 60)
    sampler = ScheduledSampler(buf, _delayed_cfg(), torch.device("cpu"))
    sampler.notify_writes(0, 60)

    sampler.set_env_step(100_000)
    used_beta = sampler.effective_beta()
    sampler.sample(8)
    assert used_beta == pytest.approx(0.2)
    assert sampler.get_stats()["schedule/age_beta"] == used_beta

    sampler.set_env_step(99_999)
    used_beta = sampler.effective_beta()
    sampler.sample(8)
    assert used_beta == 0.0
    assert sampler.get_stats()["schedule/age_beta"] == used_beta
