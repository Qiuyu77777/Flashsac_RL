"""Fresh–Stale Mixing + optional Age-Weighted Sampling for FlashSAC.

HalfCheetah-v4 (seed 0, 1M):
  * Fresh–Stale Mixing only      → ~15111
  * + Age-Weighted Sampling β=1  → ~15198
  * + Age-Weighted Sampling β=0.2 → ~15258  (default in configs / run script)

A+C-v2: optional delayed C via age_decay_enable_after_env_steps (hard switch;
warmup>0 rejected). Defaults (enable_after=0, warmup=0) preserve legacy β from step 0.

Note: A-only (C off) uses torch.randint; C-on with β_eff=0 uses multinomial on a
uniform vector — distributionally equivalent within pools, not bit-identical RNG.

Temporal-chunk scheduling is not included in this release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from flash_rl.buffers.base_buffer import Batch


@dataclass
class ScheduleConfig:
    # Module A
    enable_fresh_stale_mixing: bool = False
    fresh_data_ratio: Optional[float] = 0.3
    stale_data_ratio: Optional[float] = None
    fresh_data_window: int = 10_000
    stale_data_max_age: Optional[int] = None
    partition_fallback: str = "fill_from_other"  # fill_from_other | fill_from_all | truncate

    # Module C: age-weighted *sampling* inside pools (does not change SAC losses)
    enable_age_weighted_sampling: bool = False
    age_decay_mode: str = "exponential"  # uniform | linear | exponential
    age_scale: float = 100_000.0
    age_decay_beta: float = 0.2
    age_decay_alpha: float = 1.0
    age_linear_q_min: float = 0.05
    uniform_mix: float = 0.1
    min_sampling_weight: Optional[float] = None
    max_sampling_weight: Optional[float] = None
    # Delayed C (A+C-v2): gate effective β by environment steps. Defaults keep legacy
    # "use age_decay_beta from step 0" behaviour. Positive warmup is reserved / rejected.
    age_decay_enable_after_env_steps: int = 0
    age_decay_warmup_env_steps: int = 0


def effective_age_decay_beta(
    env_step: int,
    *,
    enable_age_weighted_sampling: bool,
    age_decay_beta: float,
    age_decay_enable_after_env_steps: int,
    age_decay_warmup_env_steps: int,
) -> float:
    """Effective age-decay β for sampling (hard switch only).

    - C disabled → 0.0 (caller should also skip the age-weighted sample path).
    - env_step < enable_after → 0.0 (C path still used when C is enabled; β=0 ⇒ uniform).
    - warmup must be 0; positive values are rejected by validate_schedule_config.
    - else → configured target beta.
    """
    if not enable_age_weighted_sampling:
        return 0.0
    if int(age_decay_warmup_env_steps) != 0:
        raise ValueError(
            "age_decay_warmup_env_steps > 0 is not supported yet "
            f"(got {age_decay_warmup_env_steps}); use 0 for hard switch"
        )
    if int(env_step) < int(age_decay_enable_after_env_steps):
        return 0.0
    return float(age_decay_beta)


def validate_schedule_config(cfg: ScheduleConfig) -> ScheduleConfig:
    if cfg.age_decay_enable_after_env_steps < 0:
        raise ValueError(
            f"age_decay_enable_after_env_steps must be >= 0, "
            f"got {cfg.age_decay_enable_after_env_steps}"
        )
    if cfg.age_decay_warmup_env_steps < 0:
        raise ValueError(
            f"age_decay_warmup_env_steps must be >= 0, got {cfg.age_decay_warmup_env_steps}"
        )
    if cfg.age_decay_warmup_env_steps != 0:
        raise ValueError(
            "age_decay_warmup_env_steps > 0 is not supported yet "
            f"(got {cfg.age_decay_warmup_env_steps}); use 0 for hard switch"
        )

    if cfg.enable_fresh_stale_mixing:
        fresh = cfg.fresh_data_ratio
        stale = cfg.stale_data_ratio
        if fresh is None and stale is None:
            fresh, stale = 0.3, 0.7
        elif fresh is None and stale is not None:
            if not 0.0 <= stale <= 1.0:
                raise ValueError(f"stale_data_ratio must be in [0,1], got {stale}")
            fresh = 1.0 - stale
        elif stale is None and fresh is not None:
            if not 0.0 <= fresh <= 1.0:
                raise ValueError(f"fresh_data_ratio must be in [0,1], got {fresh}")
            stale = 1.0 - fresh
        else:
            assert fresh is not None and stale is not None
            if abs(fresh + stale - 1.0) > 1e-6:
                raise ValueError(
                    f"fresh_data_ratio ({fresh}) + stale_data_ratio ({stale}) must equal 1.0"
                )
            if not (0.0 <= fresh <= 1.0 and 0.0 <= stale <= 1.0):
                raise ValueError("fresh/stale ratios must be in [0, 1]")
        cfg.fresh_data_ratio = float(fresh)
        cfg.stale_data_ratio = float(stale)
        if cfg.partition_fallback not in {"fill_from_other", "fill_from_all", "truncate"}:
            raise ValueError(f"Unknown partition_fallback: {cfg.partition_fallback}")

    if cfg.enable_age_weighted_sampling:
        if cfg.age_decay_mode not in {"uniform", "linear", "exponential"}:
            raise ValueError(f"Unknown age_decay_mode: {cfg.age_decay_mode}")
        if cfg.age_scale <= 0:
            raise ValueError(f"age_scale must be > 0, got {cfg.age_scale}")
        if cfg.age_decay_beta < 0:
            raise ValueError(f"age_decay_beta must be >= 0, got {cfg.age_decay_beta}")
        if not 0.0 <= cfg.uniform_mix <= 1.0:
            raise ValueError(f"uniform_mix must be in [0,1], got {cfg.uniform_mix}")
        if cfg.age_linear_q_min < 0:
            raise ValueError(f"age_linear_q_min must be >= 0, got {cfg.age_linear_q_min}")
        if cfg.min_sampling_weight is not None and cfg.max_sampling_weight is not None:
            if cfg.min_sampling_weight > cfg.max_sampling_weight:
                raise ValueError("min_sampling_weight > max_sampling_weight")
    return cfg


def compute_age_sampling_probs(
    ages: torch.Tensor,
    mode: str,
    age_scale: float,
    beta: float,
    alpha: float,
    q_min: float,
    uniform_mix: float,
    min_weight: Optional[float] = None,
    max_weight: Optional[float] = None,
) -> torch.Tensor:
    """Per-pool sampling probabilities from sample ages (age 0 = newest)."""
    if ages.numel() == 0:
        return ages.to(dtype=torch.float32)
    if age_scale <= 0:
        raise ValueError("age_scale must be > 0")
    u = (ages.to(dtype=torch.float32) / float(age_scale)).clamp(0.0, 1.0)

    if mode == "uniform" or (mode == "exponential" and beta == 0.0):
        q = torch.ones_like(u)
    elif mode == "exponential":
        q = torch.exp(-float(beta) * u)
    elif mode == "linear":
        q = (1.0 - float(alpha) * u).clamp(min=float(q_min))
    else:
        raise ValueError(f"Unknown age_decay_mode: {mode}")

    if min_weight is not None or max_weight is not None:
        q = q.clamp(
            min=min_weight if min_weight is not None else 0.0,
            max=max_weight if max_weight is not None else float("inf"),
        )
    q = q.clamp_min(0.0)
    if float(q.sum().item()) <= 0.0:
        q = torch.ones_like(q)

    mix = float(uniform_mix)
    n = q.numel()
    if mix >= 1.0 - 1e-12:
        return torch.full_like(q, 1.0 / n)
    p_age = q / q.sum().clamp_min(1e-12)
    if mix <= 1e-12:
        return p_age
    return (1.0 - mix) * p_age + mix / n


class ScheduledSampler:
    """Index-level scheduler on top of TorchUniformBuffer (A / A+C only)."""

    def __init__(self, buffer: Any, cfg: ScheduleConfig, device: torch.device):
        self.buffer = buffer
        self.cfg = validate_schedule_config(cfg)
        self.device = device
        self.enabled = bool(
            self.cfg.enable_fresh_stale_mixing or self.cfg.enable_age_weighted_sampling
        )

        m = int(buffer._max_length)
        meta_device = torch.device(buffer._device)
        self._slot_birth = torch.full((m,), -1, dtype=torch.int64, device=meta_device)
        self._global_writes = 0

        self._env_step = 0
        self._stats: dict[str, float] = {
            "schedule/fresh_ratio": 0.0,
            "schedule/stale_ratio": 0.0,
            "schedule/fresh_count": 0.0,
            "schedule/stale_count": 0.0,
            "schedule/target_fresh_ratio": float(self.cfg.fresh_data_ratio or 0.0),
            "schedule/mean_age": 0.0,
            "schedule/fresh_mean_age": 0.0,
            "schedule/stale_mean_age": 0.0,
            "schedule/fresh_prob_mean": 0.0,
            "schedule/stale_prob_mean": 0.0,
            "schedule/unique_frac": 1.0,
            "schedule/fresh_fill_count": 0.0,
            "schedule/stale_fill_count": 0.0,
            "schedule/env_step": 0.0,
            "schedule/age_beta_target": float(self.cfg.age_decay_beta),
            "schedule/age_beta": float(
                effective_age_decay_beta(
                    0,
                    enable_age_weighted_sampling=self.cfg.enable_age_weighted_sampling,
                    age_decay_beta=self.cfg.age_decay_beta,
                    age_decay_enable_after_env_steps=self.cfg.age_decay_enable_after_env_steps,
                    age_decay_warmup_env_steps=self.cfg.age_decay_warmup_env_steps,
                )
            ),
            "schedule/c_age_enabled": 1.0 if self.cfg.enable_age_weighted_sampling else 0.0,
        }
        self._updates = 0

    def set_env_step(self, env_step: int) -> None:
        """Set the current environment step used for delayed age-decay β."""
        self._env_step = int(env_step)

    def effective_beta(self) -> float:
        return effective_age_decay_beta(
            self._env_step,
            enable_age_weighted_sampling=self.cfg.enable_age_weighted_sampling,
            age_decay_beta=self.cfg.age_decay_beta,
            age_decay_enable_after_env_steps=self.cfg.age_decay_enable_after_env_steps,
            age_decay_warmup_env_steps=self.cfg.age_decay_warmup_env_steps,
        )

    def _num(self) -> int:
        return int(self.buffer._num_in_buffer)

    def _current_idx(self) -> int:
        return int(self.buffer._current_idx)

    def _max_length(self) -> int:
        return int(self.buffer._max_length)

    def _oldest_physical(self) -> int:
        if self._num() < self._max_length():
            return 0
        return self._current_idx()

    def logical_to_physical(self, logical: torch.Tensor) -> torch.Tensor:
        oldest = self._oldest_physical()
        return (oldest + logical) % self._max_length()

    def physical_ages(self, physical: torch.Tensor) -> torch.Tensor:
        n = self._num()
        if n == 0:
            return torch.zeros_like(physical, dtype=torch.int64)
        newest = (self._current_idx() - 1) % self._max_length()
        return (newest - physical) % self._max_length()

    def sample_ages(self, physical: torch.Tensor) -> torch.Tensor:
        if physical.numel() == 0:
            return physical.to(dtype=torch.int64)
        birth = self._slot_birth[physical]
        missing = birth < 0
        age = (self._global_writes - 1) - birth
        age = torch.where(missing, torch.full_like(age, max(self._num() - 1, 0)), age)
        return age.clamp_min(0)

    def notify_writes(self, start_idx: int, n_written: int) -> None:
        if n_written <= 0:
            return
        m = self._max_length()
        device = self._slot_birth.device
        idxs = (torch.arange(n_written, device=device) + start_idx) % m
        births = torch.arange(n_written, device=device, dtype=torch.int64) + int(self._global_writes)
        self._slot_birth[idxs] = births
        self._global_writes += int(n_written)

    def _physical_by_age_range(self, age_lo: int, age_hi: int) -> torch.Tensor:
        n = self._num()
        device = self._slot_birth.device
        if n == 0 or age_hi < age_lo:
            return torch.empty(0, dtype=torch.long, device=device)
        age_lo = max(0, age_lo)
        age_hi = min(age_hi, n - 1)
        if age_hi < age_lo:
            return torch.empty(0, dtype=torch.long, device=device)
        newest = (self._current_idx() - 1) % self._max_length()
        ages = torch.arange(age_lo, age_hi + 1, device=device, dtype=torch.long)
        return (newest - ages) % self._max_length()

    def _pool_probs(self, pool: torch.Tensor) -> torch.Tensor:
        if pool.numel() == 0:
            return pool.to(dtype=torch.float32)
        if not self.cfg.enable_age_weighted_sampling:
            return torch.full(
                (pool.numel(),), 1.0 / pool.numel(), device=pool.device, dtype=torch.float32
            )
        ages = self.sample_ages(pool)
        return compute_age_sampling_probs(
            ages=ages,
            mode=self.cfg.age_decay_mode,
            age_scale=float(self.cfg.age_scale),
            beta=float(self.effective_beta()),
            alpha=float(self.cfg.age_decay_alpha),
            q_min=float(self.cfg.age_linear_q_min),
            uniform_mix=float(self.cfg.uniform_mix),
            min_weight=self.cfg.min_sampling_weight,
            max_weight=self.cfg.max_sampling_weight,
        )

    def _sample_from_pool(self, pool: torch.Tensor, k: int) -> torch.Tensor:
        if pool.numel() == 0 or k <= 0:
            return torch.empty(0, dtype=torch.long, device=self._slot_birth.device)
        if pool.numel() == 1:
            return pool.repeat(k)
        if not self.cfg.enable_age_weighted_sampling:
            return pool[torch.randint(0, pool.numel(), (k,), device=pool.device)]
        probs = self._pool_probs(pool)
        choice = torch.multinomial(probs, k, replacement=True)
        return pool[choice]

    def _uniform_occupied(self, k: int) -> torch.Tensor:
        n = self._num()
        m = self._max_length()
        device = self._slot_birth.device
        if n <= 0:
            return torch.empty(0, dtype=torch.long, device=device)
        logical = torch.randint(0, n, (k,), device=device)
        if n < m:
            return logical
        return self.logical_to_physical(logical)

    def _mix_fresh_stale(self, batch_size: int) -> tuple[torch.Tensor, float, float]:
        assert self.cfg.fresh_data_ratio is not None and self.cfg.stale_data_ratio is not None
        n_fresh = int(round(batch_size * self.cfg.fresh_data_ratio))
        n_stale = batch_size - n_fresh
        empty = torch.empty(0, dtype=torch.long, device=self._slot_birth.device)

        n = self._num()
        fw = int(self.cfg.fresh_data_window)
        stale_hi = (
            int(self.cfg.stale_data_max_age)
            if self.cfg.stale_data_max_age is not None
            else n - 1
        )
        fresh_pool = self._physical_by_age_range(0, min(fw, n) - 1) if fw > 0 and n > 0 else empty
        stale_pool = self._physical_by_age_range(fw, stale_hi) if n > fw else empty

        if fresh_pool.numel() > 0:
            fa = self.sample_ages(fresh_pool).to(torch.float32)
            self._stats["schedule/fresh_mean_age"] = float(fa.mean().item())
            self._stats["schedule/fresh_prob_mean"] = float(self._pool_probs(fresh_pool).mean().item())
        if stale_pool.numel() > 0:
            sa = self.sample_ages(stale_pool).to(torch.float32)
            self._stats["schedule/stale_mean_age"] = float(sa.mean().item())
            self._stats["schedule/stale_prob_mean"] = float(self._pool_probs(stale_pool).mean().item())

        fresh_idxs = self._sample_from_pool(fresh_pool, n_fresh)
        stale_idxs = self._sample_from_pool(stale_pool, n_stale)
        fresh_fill = 0
        stale_fill = 0

        def _fallback(have: torch.Tensor, need: int, other: torch.Tensor, which: str) -> torch.Tensor:
            nonlocal fresh_fill, stale_fill
            if have.numel() >= need:
                return have[:need]
            missing = need - have.numel()
            policy = self.cfg.partition_fallback
            if policy == "truncate":
                return have
            filled = 0
            if policy == "fill_from_other":
                extra = self._sample_from_pool(other, missing)
                filled += int(extra.numel())
                if extra.numel() < missing:
                    extra2 = self._uniform_occupied(missing - extra.numel())
                    extra = torch.cat([extra, extra2]) if extra.numel() else extra2
                out = torch.cat([have, extra]) if have.numel() else extra
            else:
                extra = self._uniform_occupied(missing)
                filled += int(extra.numel())
                out = torch.cat([have, extra]) if have.numel() else extra
            if which == "fresh":
                fresh_fill += filled
            else:
                stale_fill += filled
            return out

        fresh_idxs = _fallback(fresh_idxs, n_fresh, stale_pool, "fresh")
        stale_idxs = _fallback(stale_idxs, n_stale, fresh_pool, "stale")
        self._stats["schedule/fresh_fill_count"] = float(fresh_fill)
        self._stats["schedule/stale_fill_count"] = float(stale_fill)
        self._stats["schedule/fresh_count"] = float(fresh_idxs.numel())
        self._stats["schedule/stale_count"] = float(stale_idxs.numel())

        idxs = (
            torch.cat([fresh_idxs, stale_idxs])
            if (fresh_idxs.numel() or stale_idxs.numel())
            else empty
        )
        if idxs.numel() < batch_size:
            pad = self._uniform_occupied(batch_size - idxs.numel())
            idxs = torch.cat([idxs, pad]) if idxs.numel() else pad
        idxs = idxs[:batch_size]
        actual_fresh = float(
            (self.physical_ages(idxs) < int(self.cfg.fresh_data_window)).float().mean().item()
        )
        return idxs, actual_fresh, 1.0 - actual_fresh

    def sample(self, batch_size: Optional[int] = None) -> Batch:
        if not self.enabled:
            return self.buffer.sample()

        bs = int(batch_size or self.buffer._sample_batch_size)
        use_a = bool(self.cfg.enable_fresh_stale_mixing)
        use_c = bool(self.cfg.enable_age_weighted_sampling)

        if use_a:
            idxs, fresh_r, stale_r = self._mix_fresh_stale(bs)
            self._stats["schedule/fresh_ratio"] = fresh_r
            self._stats["schedule/stale_ratio"] = stale_r
        elif use_c:
            n = self._num()
            device = self._slot_birth.device
            logical = torch.arange(n, device=device)
            pool = self.logical_to_physical(logical) if n == self._max_length() else logical
            idxs = self._sample_from_pool(pool, bs)
            ages_ring = self.physical_ages(idxs)
            self._stats["schedule/fresh_ratio"] = float(
                (ages_ring < int(self.cfg.fresh_data_window)).float().mean().item()
            )
            self._stats["schedule/stale_ratio"] = 1.0 - self._stats["schedule/fresh_ratio"]
        else:
            idxs = self._uniform_occupied(bs)

        batch = self.buffer.sample(sample_idxs=idxs)
        if use_a:
            batch["pool_fresh"] = self.physical_ages(idxs) < int(self.cfg.fresh_data_window)
        # Never attach loss weights in this release (sampling-only C).
        batch["sample_weight"] = torch.ones(bs, dtype=torch.float32, device=self.buffer._device)

        self._updates += 1
        ages = self.sample_ages(idxs).to(torch.float32)
        self._stats["schedule/mean_age"] = float(ages.mean().item()) if ages.numel() else 0.0
        self._stats["schedule/unique_frac"] = float(torch.unique(idxs).numel() / max(bs, 1))
        self._stats["schedule/c_age_enabled"] = 1.0 if use_c else 0.0
        beta_eff = float(self.effective_beta())
        self._stats["schedule/env_step"] = float(self._env_step)
        self._stats["schedule/age_beta_target"] = float(self.cfg.age_decay_beta)
        self._stats["schedule/age_beta"] = beta_eff
        self._stats["schedule/target_fresh_ratio"] = float(self.cfg.fresh_data_ratio or 0.0)
        return batch

    def get_stats(self) -> dict[str, float]:
        return dict(self._stats)
