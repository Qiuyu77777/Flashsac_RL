# A+C β short screen (does not overwrite 1M runs)

## Implementation check (seed0 history)

| Run | Final 1M `avg_return` | Notes |
|---|---:|---|
| Baseline | 14653 | — |
| A only | 15111 | C off |
| A+C β=0 | 14434 | C on; β=0 → within-pool uniform |
| A+C β=0.5 | 13028 | worse |
| A+C β=1.0 | 15198 | best single seed |

### β=0 equivalence

In `compute_age_sampling_probs`, `exponential` with `β=0` sets `q=1`, so after normalize
`p_age` is uniform. With any `uniform_mix`,
`P=(1-m)*uniform + m/n` remains uniform.

A-only uses `torch.randint`; A+C β=0 uses `multinomial` on a uniform vector.
Distributionally equivalent within pools; not bit-identical RNG. Prior 1M gap
(A 15111 vs β=0 14434) is therefore **not** explained by β=0 failing to be uniform;
treat as seed/noise unless multi-seed confirms.

B is absent from this release tree. Logs `avg_return` come from `evaluate()`
(periodic + final); final checkpoint step matches `num_env_steps`.

## Short screen protocol

- Budget: `STEPS=100000` (override with env)
- Seed: 0
- Group: `sched_beta_screen` (new dirs; old `sched/ac_E*` untouched)
- Jobs: A, β=0.75, β=1.0, β=1.25
- Same A config: ratio 0.3, window 10k, `uniform_mix=0.1`, `age_scale=1e5`

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_ac_beta_screen.sh
# or one job: bash scripts/run_ac_beta_screen.sh beta075
```

Short returns are **not** comparable to 1M finals. Use them only to pick β for
multi-seed 1M validation vs A.
