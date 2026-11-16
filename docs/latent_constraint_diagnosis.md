# Latent constraint diagnosis (100k HalfCheetah seed0)

## Confirmed findings

### 1. `delta_e_full` scale (from TensorBoard *window averages*, n=91)

Logging writes `AverageMeter` means every `logging_per_interaction_step` (~1k steps), so these are **not** raw per-update samples. Per-update tails may be heavier.

| run | min | median | p90 | p95 | p99 | max | frac>0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ρ=0.01 | −1.4e−5 | 1.3e−5 | 2.6e−5 | 2.8e−5 | 3.3e−5 | 6.7e−5 | 0.99 |
| ρ=0.05 | −1.3e−5 | 1.3e−5 | 2.8e−5 | 3.1e−5 | 3.7e−5 | 6.7e−5 | 0.99 |
| ρ=0.2 | −1.3e−5 | 7.6e−6 | 2.2e−5 | 2.3e−5 | 2.9e−5 | 6.7e−5 | 0.99 |

Definition in code: \(e=\mathrm{mean}_{b,d}(\hat z-z^{\mathrm{tgt}})^2\) (equiv. batch-mean of \(\frac1d\|\cdot\|_2^2\)).  
`delta_e_full = e_after_full_Adam_step − e_old` (same monitor slice). Sign: positive ⇒ prediction error rose.

### 2. Why ρ never fired

`rho_out ∈ {0.01, 0.05, 0.2}` is **~150–3000×** larger than observed window-avg `delta_e_full` (max ≈ 7e−5). Same numeric units, wrong magnitude → `α≡1`, trigger≡0.

### 3. Mechanism path (code)

- Candidate Actor update: original `update_actor` (Adam + weight-norm). Snapshot taken **before** that step.
- If `delta_e_full > ρ` and `apply=True`: params set to `ψ_old + α Δψ` via in-place `copy_`.
- If not triggered: params left at full step (α=1); **no** rewrite.
- Adam moments are **not** rewound when α&lt;1 (documented).

### 4. Why returns still fell with α≡1 (confirmed side channel)

Enabling latent created `FlashSACActorTrunk` + `LatentDynamicsPredictor` **on the global Torch RNG** during agent `__init__`.  
`train.py` seeds once before agent construction → latent weight init advances RNG → later exploration `torch.randn` differs → trajectory diverges **even when constraint never edits params**.

Evidence: three latent ρ runs share identical early `avg_return` (0 / 10k), all differ from no-latent baseline at 10k (−134.5 vs −170.4).

**Fix:** `isolated_torch_rng` around latent module construction.

**Still unverified (do not treat as conclusion):** whether predictor training / extra `encode(training=False)` BN reads cause additional drift *after* RNG isolation. Use predictor-only control to measure.

### 5. Candidate ρ

**From HalfCheetah 100k TensorBoard window averages** (underestimates per-step peaks):

| strength | ρ_out | rationale |
|---|---:|---|
| mild | `5e-5` | near observed avg max; expect rare triggers |
| medium | `2e-5` | ~P90 of window avgs (default) |
| strong | `1e-5` | ~median of window avgs |

**Offline raw Δe (toy CPU agent, 200 updates, not HalfCheetah):**  
min=−5.6e−4, median≈0, p90=1.1e−4, p99=4.4e−4, max=7.0e−4; with ρ=`2e-5` trigger≈29%.  
Shows backtrack **does** fire at this scale; production HC per-step tails must be re-measured with new logs.

Not “higher trigger rate = better”. Re-estimate after `sched_latent_mech` short runs.

### RNG fix verification (offline)

After `isolated_torch_rng`: post-init `torch.randn` matches baseline vs predictor-only vs constraint (`maxdiff=0`).  
Predictor-only sets `latent/constraint_apply=0` and trigger_rate=0.

### 6. Controls

| flag | meaning |
|---|---|
| both false | original FlashSAC (+ A+C) |
| `enable_latent_predictor=true`, constraint false | predictor+EMA+logs, **no** Actor backtrack |
| `enable_latent_constraint=true` | implies predictor + backtrack |

Do **not** overwrite `runs/sched_latent_screen/` or old checkpoints; use new group `sched_latent_mech`.
