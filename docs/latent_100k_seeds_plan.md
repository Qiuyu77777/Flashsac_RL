# sched_latent_100k_seeds — phase-1 plan (**training not started**)

## Matrix

| seed | Base | Constraint ρ=5e-5 |
|---|---|---|
| 0 | `s100k_seeds_base_seed0` | `s100k_seeds_constraint_rho5e-5_seed0` |
| 1 | `s100k_seeds_base_seed1` | `s100k_seeds_constraint_rho5e-5_seed1` |
| 2 | `s100k_seeds_base_seed2` | `s100k_seeds_constraint_rho5e-5_seed2` |

Steps: 100000. Group: `sched_latent_100k_seeds`.

## Seed0 reuse decision

Checked against later `sched_latent_100k` runs (`…204422` base, `…210854` constraint):

| Check | Result |
|---|---|
| Hydra knobs / eval / buffer / A+C β | Match |
| `agent_load_path` / buffer load | null |
| Complete `avg_return` to 100k | Yes |
| Constraint latent logs (con) | Yes; base absent = N/A |
| Git hash in TB | **No** |
| Working tree | Dirty; prior run code **not certifiable** |
| Duplicate timestamps under same exp | **Yes** (two full runs each) |

→ **Default: re-run seed0** (`RERUN_SEED0=1`). Do not silently treat old seed0 as same-group without caveat.

## Scripts

- `scripts/run_latent_100k_seeds.sh`
- `scripts/verify_latent_100k_seeds_config.py`
- `scripts/summarize_latent_100k_seeds.py` (after training)

## Outputs

- `runs/sched_latent_100k_seeds/<exp>/…`
- `models/sched_latent_100k_seeds/<exp>/HalfCheetah-v4/seed<S>-TIMESTAMP/step100000/`
- `runs/.../_launch_meta/run_meta.txt` (git head, torch/numpy versions at launch)
