# Formal 1M multi-seed validation (A vs A+C β)

## Reused (do not re-run)

| Config | Seed | Source | Final return |
|---|---:|---|---:|
| A only | 0 | `runs/sched/fresh_stale` | ~15111 |
| A+C β=1.0 | 0 | `runs/sched/ac_E4_beta1` | ~15198 |

## New jobs (`group_name=sched_beta_full`)

| Config | Seeds |
|---|---|
| A+C β=0.75 | 0, 1000, 2000 |
| A only | 1000, 2000 |
| A+C β=1.0 | 1000, 2000 |

Shared: HalfCheetah-v4, 1M steps, batch 512, fresh_ratio 0.3, window 10k,
`age_scale=1e5`, `uniform_mix=0.1`, C exponential, B off.

```bash
CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_ac_beta_full_1m.sh \
  > logs/beta_full_1m.log 2>&1 &
```

ETA: ~7 jobs × ~4–7 h ≈ **1.5–2 days** sequential on one GPU.
