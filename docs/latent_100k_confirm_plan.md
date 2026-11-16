# sched_latent_100k confirmation — phase-1 plan (not started)

## Goal

Check whether Constraint ρ=`5e-5` advantage at 50k (~7060 vs base ~6026) holds at **100k** steps.

## Groups (only these two)

| Exp name | Flags |
|---|---|
| `s100k_ac_beta02_seed0` | predictor=false, constraint=false |
| `s100k_constraint_rho5e-5_seed0` | predictor=true, constraint=true, `latent_rho_out=5e-5` |

## Script

- `scripts/run_latent_100k_confirm.sh`
- Verify: `bash scripts/run_latent_100k_confirm.sh dry_run`

## Paths (new; do not touch 50k)

- TB: `runs/sched_latent_100k/<exp_name>/HalfCheetah-v4_seed0_<timestamp>/`
- CKPT: `models/sched_latent_100k/<exp_name>/HalfCheetah-v4/seed0-<timestamp>/step100000/`
- `agent_load_path` / `buffer_load_path` = null → no resume from 50k

## Diff Base vs Constraint (resolved)

Only: `enable_latent_predictor`, `enable_latent_constraint`, `latent_rho_out` (unused 2e-5 default on base vs 5e-5), `exp_name`, `save_path`.

## vs 50k

Same agent/sampling/buffer/AMP/compile overrides. Only `num_env_steps` 50k→100k (and hydra-derived eval/log/ckpt intervals: 5k/500/50k → 10k/1k/100k).

## Logging caveat

Current logger does **not** emit per-eval P90/P99 / alpha_min without code changes. Phase-1 does not add that. Base latent metrics are omitted (N/A), not zero-filled.
