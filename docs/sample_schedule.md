# Fresh–Stale Mixing & Age-Weighted Sampling

## Fresh–Stale Mixing

Each batch draws `fresh_data_ratio` of indices from transitions younger than
`fresh_data_window` (age 0 = newest write), and the rest from older transitions.

## Age-Weighted Sampling (optional)

Inside each pool, sampling probabilities can decay with age:

```
u = min(age / age_scale, 1)
q = exp(-beta * u)          # exponential mode
P = (1 - uniform_mix) * q/sum(q) + uniform_mix / n
```

This changes the sampling distribution only; SAC losses are unchanged.

## Code

- `flash_rl/buffers/sample_schedule.py` — `ScheduledSampler`
- Wired in `FlashSACAgent.process_transition` / `update`
- Run: `bash scripts/run_fresh_stale_age_weighted.sh`
