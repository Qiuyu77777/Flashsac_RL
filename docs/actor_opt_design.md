# FlashSAC Actor Optimization Framework

Status: **AGC + ASS + KL + NATR implemented.** Serial 1M pipeline ready.  
Deferred (kept): Adaptive Validation, Direction Stabilizer, all fusion schemes.

No change to SAC Actor loss. No BC/AWR/latent-support aux.

---

## Code facts (Actor update)

- Loss / step: `flash_rl/agents/flashSAC/update.py::update_actor`
- Optimizer: Adam; LR via `LambdaLR` with
  `lr_lambda(step) = warmup_cosine_decay_lr(step) / learning_rate_peak`
- Order: `backward` → controller `after_backward` → `optimizer.step()` (or KL-owned step)
  → **`scheduler.step()`** → controller `after_step` → `normalize_parameters()`
- Critic / Temperature: separate optimizers; untouched by actor_opt

### Scheduler behavior (ASS / NATR)

`LambdaLR.step()` **overwrites** every `param_group['lr']` with  
`base_lrs[i] * lr_lambda(last_epoch)`.

Temp LR scale **before** `optimizer.step()`:

1. Read current `pg['lr']` (nominal from previous scheduler step).
2. `pg['lr'] = nominal * alpha_t`.
3. `optimizer.step()` (Adam moments match applied step).
4. `scheduler.step()` → next nominal LR (clears temporary scale).
5. Do **not** mutate `scheduler.base_lrs`.

### KL Adam-safe pattern

Owns `optimizer.step()` via line search:

1. Snapshot params + `optimizer.state_dict()` before any try.
2. For alpha in `{1, shrink, shrink², …}` up to `max_tries`:
   - restore params **and** optimizer state together
   - set temp LR `nominal * alpha`, `step()`, measure pre-tanh KL
   - accept if KL ≤ threshold
3. Keep smallest-alpha attempt if still over budget.
4. Restore nominal LR; then normal `scheduler.step()`.

Never restore params alone while leaving mismatched Adam moments.

---

## Config surface

```yaml
actor_opt_method: none   # none | agc | ass | kl | natr

# AGC
actor_opt_agc_ema_decay: 0.05
actor_opt_agc_kappa: 1.5
actor_opt_agc_tau_min: 1.0e-3
actor_opt_agc_tau_max: 50.0
actor_opt_agc_warmup_updates: 100
actor_opt_agc_norm_floor: 1.0e-8

# ASS
actor_opt_ass_ema_decay: 0.05
actor_opt_ass_kappa: 2.0
actor_opt_ass_cos_min: 0.0
actor_opt_ass_alpha_min: 0.1
actor_opt_ass_shrink: 0.5
actor_opt_ass_recover: 1.05
actor_opt_ass_warmup_updates: 100
actor_opt_ass_norm_floor: 1.0e-8

# KL
actor_opt_kl_threshold: 0.05
actor_opt_kl_max_tries: 4
actor_opt_kl_shrink: 0.5
actor_opt_kl_alpha_min: 0.125

# NATR
actor_opt_natr_ema_decay: 0.05
actor_opt_natr_cos_min: 0.1
actor_opt_natr_z_max: 2.0
actor_opt_natr_alpha_min: 0.1
actor_opt_natr_shrink: 0.5
actor_opt_natr_recover: 1.1
actor_opt_natr_warmup_updates: 100
actor_opt_natr_norm_floor: 1.0e-8
```

`method=none` → controller is `None` → legacy `update_actor` path.

---

## Algorithms

### AGC

\(g=\|\nabla\|_2\), EMA \(\hat g\), \(\tau=\mathrm{clip}(\kappa\hat g,\tau_{\min},\tau_{\max})\).  
Warmup: EMA only. Else clip grads to \(\tau\). Logs `clipped`, `clip_ratio`.

### ASS

Grad-norm EMA + direction cosine → `alpha_t`. Temp Actor LR scale before Adam.  
Unstable → shrink; stable → recover toward 1.

### KL

Pre-tanh diagonal-Gaussian KL(\(\pi_{\mathrm{new}}\|\pi_{\mathrm{old}}\)) closed form.  
Line-search LR with joint param+Adam restore.

### NATR (light)

Cosine vs prev grad sketch + relative grad-norm jump \(z\).  
Unstable → shrink alpha; else recover. Same temp-LR path as ASS. No extra backward.

---

## Serial pipeline

```bash
# After user confirms start:
CUDA_VISIBLE_DEVICES=0 bash scripts/run_actor_opt_pipeline.sh --seed 0
```

Order: AGC → ASS → KL → NATR. Each full 1M. Auto-continue.  
Abort on failure; resume: `--from <method>`.  
Group: `runs/sched_actor_opt_1m/actor_opt_{method}_seed0/` + `summary/`.

Formal fairness: HalfCheetah-v4, 1M, seed0, batch 512, amp/compile off, A+C sampling on.
