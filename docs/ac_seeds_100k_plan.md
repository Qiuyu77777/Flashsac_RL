# sched_ac_seeds_100k — phase-1 plan (**training not started**)

## Goal

Fair multi-seed test of A+C (β=0.2) vs original FlashSAC on HalfCheetah-v4, **without** latent constraint.

## Arms

| Arm | A (fresh/stale) | C (age-weighted) | Latent |
|---|---|---|---|
| `ac100k_baseline_seedS` | off | off | off |
| `ac100k_a_only_seedS` | on (ratio 0.3, window 10k, fallback fill_from_other) | off | off |
| `ac100k_ac_beta02_seedS` | on (same) | on β=0.2, age_scale=1e5, uniform_mix=0.1 | off |

Seeds: 0,1,2. Steps: 100000. Eval: 50 episodes / every 10k steps.

## Scripts

- `scripts/run_ac_seeds_100k.sh`
- `scripts/verify_ac_seeds_100k_config.py`
- `scripts/summarize_ac_seeds_100k.py`

## Outputs

- `runs/sched_ac_seeds_100k/<exp>/…`
- `models/sched_ac_seeds_100k/<exp>/HalfCheetah-v4/seedS-TIMESTAMP/step100000/`
- `_launch_meta/run_meta.txt` per launch

## Diagnostics when A or C on

Logged via `ScheduledSampler.get_stats()`: `schedule/fresh_ratio`, `stale_ratio`, ages, `fresh_fill_count` / `stale_fill_count` (fallback), `age_beta`, `c_age_enabled`. Baseline: absent → N/A.
