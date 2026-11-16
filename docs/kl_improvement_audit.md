# Current KL Implementation Audit (pre-improvement)

Date: 2026-11-06  
Code under audit: `flash_rl/agents/flashSAC/actor_opt/kl.py`, `common.py`, `update.py` hooks.

Formal seed0 result kept as baseline: **Original KL = 15422.5** (+99 vs A+C 15323.5), trigger ≈1.7%.

---

## 1. Call path

```
update_actor
  → set_context(batch, device)          # stores batch["actor_observation"]
  → actor_loss.backward()
  → after_backward(actor)               # snapshot old mean/std (no_grad forward)
  → run_optimizer_step(actor)           # owns Adam.step (line search)
  → actor.scheduler.step()              # exactly once per update_actor call
  → after_step (noop for KL)
  → normalize_parameters()
```

`owns_optimizer_step=True`. Critic / Temperature / SAC loss untouched.

---

## 2. KL formula and direction

`pre_tanh_gaussian_kl(mean_new, std_new, mean_old, std_old)` in `common.py`:

\[
\mathrm{KL}(\pi_{\mathrm{new}}\|\pi_{\mathrm{old}})
= \tfrac12\sum_i\Big[
  2\log\frac{\sigma_{\mathrm{old},i}}{\sigma_{\mathrm{new},i}}
  + \frac{\sigma_{\mathrm{new},i}^2+(\mu_{\mathrm{new}}-\mu_{\mathrm{old}})_i^2}{\sigma_{\mathrm{old},i}^2}
  - 1
\Big]
\]

- Direction: **new ‖ old** (how much new moved from old).
- Distribution: **pre-tanh diagonal Gaussian** from `get_mean_and_std(..., training=False)`.
- Aggregation: sum over action dims, **mean over batch** → scalar.
- Closed-form; no Monte Carlo on actions.

---

## 3. State batch

Uses `batch["actor_observation"]` (same Actor update batch).  
No extra env sampling. No Critic backward for KL.

Extra cost per try:
- 1× `get_mean_and_std` forward (after each trial `optimizer.step`)
- plus 1× pre-update forward in `after_backward`
- optional param/opt `state_dict` snapshot/restore on retries

---

## 4. Threshold and action on exceed

Config (`flashSAC.yaml` / `FlashSACConfig`):

| Key | Default |
|-----|---------|
| `actor_opt_kl_threshold` | 0.05 |
| `actor_opt_kl_max_tries` | 4 |
| `actor_opt_kl_shrink` | 0.5 |
| `actor_opt_kl_alpha_min` | 0.125 |

On exceed: **already does LR shrink line search** with joint param + Adam restore between tries.

**Critical behavior if all tries still over budget:**  
**keeps the last (smallest-α) applied step** — does **not** skip the update.

---

## 5. Adam / Scheduler safety

| Item | Status |
|------|--------|
| Param rollback on retry | Yes (`snapshot_params` / `restore_params`) |
| Adam state rollback on retry | Yes (`optimizer.state_dict`) |
| Scheduler.step once per Actor update | Yes (outside controller) |
| Mutates `base_lrs` | No; temp `pg['lr']*=α`, then restore nominal before scheduler |

---

## 6. Trigger-rate 1.7% definition

Logged `actor_opt/kl_triggered = 0` iff `accepted_under and alpha≈1`, else `1`.  
`constrain_rate` counts updates where α&lt;1 or never under budget.

So **1.7% ≈ fraction of Actor updates that needed shrink or stayed over budget**.  
Most steps accept α=1 under δ=0.05. Mean logged `actor_opt/kl` over train was inflated by rare large early values; late KL ≪ 0.05 (`last≈0.009`).

**Cannot conclude “threshold too loose” from trigger rate alone** without looking at the KL distribution vs δ; late KL often sits well below δ (under-utilization), while rare spikes drive line search.

---

## 7. Wall-time source

Original KL SPS ~46 vs AGC ~56. Main extras:
- up to `max_tries` Adam steps + policy forwards when constrained
- always ≥1 extra policy forward (old snapshot) + 1 post-step forward
- param/opt cloning on every Actor update (even when α=1 succeeds first try)

---

## 8. Overlap with proposed improvements

| Proposal | Already in original KL? | Required differentiation |
|----------|-------------------------|---------------------------|
| KL-Adapt | No (fixed δ=0.05) | Dynamic δ with EMA/hysteresis |
| KL-Backtrack | **Partial** — already LR shrink + Adam-safe restore | Must **skip** update if no α satisfies KL (TRPO-style reject); richer trial logs. Original **keeps min-α** |
| KL-Robust | No (mean KL only) | Per-state KL stats + robust aggregate for accept |
| KL-Hybrid | No | Adapt δ + skip-on-fail backtrack (no AGC/ASS/NATR) |

Original `method=kl` **must remain bit-compatible** and must not be overwritten by new defaults.

---

## 9. Design implications for v2 methods

1. Factor shared line-search into `kl_core.py` with `on_fail ∈ {keep_min_alpha, skip}`.
2. Original KL continues to use `on_fail=keep_min_alpha`.
3. KL-Backtrack / Hybrid use `on_fail=skip`.
4. KL-Adapt / Hybrid own a `delta_t` controller (checkpointed).
5. KL-Robust accepts on `robust_kl` (and logs P90/P95/max); not advertised as a statistical CI.
6. A+C replay correlation ⇒ report that `std/√B` is a heuristic uncertainty scale only.
