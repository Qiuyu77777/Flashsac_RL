# AG-LDC Code Audit + Revised Definition (v1.2)

Generated for Advantage-Guided Latent Dynamics Constraint research.

**Round-3 status: Combined feasibility re-definition only. No training code, configs, or runs.**

Old LC (`backtrack_actor_params`, `rho_out`, `rho_param`, Actor param scaling) remains **excluded**.

**Round-3 headline:** v1.1 Combined (project \(z^\star\) onto ball around \(g(z,a_{\mathrm{buf}})\)) does **not** constrain the Actor candidate transition \(\hat z_\pi=g(z,a_\pi)\). That definition is **withdrawn** as a JEPA Dynamics Constraint. See **Round-3 Combined Feasibility** below.

---

## 1. Related files and functions

| Area | Path | Role |
|---|---|---|
| Actor / Critic nets | `flash_rl/agents/flashSAC/network.py` | `FlashSACActor.encode`, policy head; `FlashSACDoubleCritic` |
| Categorical Q head | `flash_rl/agents/flashSAC/layer.py` `EnsembleCategoricalValue` | logits → softmax → scalar \(Q=\sum_b p_b v_b\) |
| SAC losses | `flash_rl/agents/flashSAC/update.py` | `update_actor` / `update_critic`; optional `sample_weight` |
| Agent loop | `flash_rl/agents/flashSAC/agent.py` | `_update_networks`, A+C batch keys, old LC hooks |
| Old LC (do not reuse as AG-LDC) | `flash_rl/agents/flashSAC/latent_constraint.py` | predictor MVP + **forbidden** backtrack |
| Replay | `flash_rl/buffers/torch_buffer.py` | `(s,a,r,terminated,s')` |
| A+C sampling | `flash_rl/buffers/sample_schedule.py` | index sampling; **loss `sample_weight` ≡ 1** |
| Config | `configs/agent/flashSAC.yaml` | formal A+C defaults |

---

## 2. Current data flow (formal A+C)

```
env step → TorchBuffer.add
       → ScheduledSampler.sample:
            A: fresh/stale index mix
            C: age-weighted *sampling probabilities* inside pools
            batch["sample_weight"] := ones(B)   # sampling-only C; no loss reweight
       → update_actor: a~π(s), L = mean(α log π − min(Q1,Q2))
       → update_temperature
       → update_critic: categorical soft TD
       → EMA target critic
```

---

## 3. What “JEPA” actually is

**No full JEPA.** Optional one-step latent dynamics MVP:

| Question | Answer |
|---|---|
| Inputs | \(z_t=f_\psi(s_t)=\mathrm{Actor.encode}(s_t)\); \(a_t\); target \(z_{t+1}=f_{\bar\psi}(s_{t+1})\) EMA trunk |
| Multi-step / \(\Sigma(z,a)\) | **No** |
| Loss | \(\|g_\phi(z,a)-z'\|_2^2\) mean; grads **only into \(g_\phi\)** |
| Affects Actor/Critic | Only if old LC backtrack is on — **forbidden for AG-LDC** |

AG-LDC may reuse the **predictor pattern** in a **new module/name**, not the backtrack API.

---

## 4. Round-1 issues addressed in Round-2

1. Large-only named accurately as **Dynamics-Consistency Reweighting** (not candidate constraint).
2. A+C weight semantics corrected (sampling vs loss).
3. Soft Advantage / scalar Q / local kNN choice specified.
4. Projection radius corrected to \(\sqrt{dR}\); actor-centered + `sg` projection **rejected** as primary Combined mechanism.
5. Predictor train vs calibrate separation specified.
6. Predictor-only control added.
7. Three formal arms redefined with shared predictor/calib/A+C base.

---

# Revised Mathematical Definition

## Shared symbols

- \(f_\psi\): online Actor trunk `encode` (stop-grad when used as features for \(g\) / Advantage geometry).
- \(f_{\bar\psi}\): EMA copy of Actor trunk (target next latent).
- \(g_\phi(z,a)\): one-step latent dynamics predictor.
- Latent dim \(d =\) `actor_hidden_dim` (default 128).
- Residual **energy** (mean over dims):

\[
D(z,a,z^\dagger) \;=\; \frac{1}{d}\,\big\|z^\dagger - g_\phi(z,a)\big\|_2^2.
\]

Feasibility ball in Euclidean latent space for a fixed center \(c\):

\[
\big\|z^\dagger - c\big\|_2 \le \rho,\qquad \rho=\sqrt{d\,R}
\quad\Longleftrightarrow\quad D_{\mathrm{euclid}}/d \le R.
\]

**Never write radius \(\sqrt{R}\) when \(D\) is already mean-over-\(d\).**

- Soft temperature \(\alpha = \mathrm{Temperature}()\) (same network as SAC).
- Conservative scalar Q (matches actor loss):

\[
Q(s,a)=\min\big(Q_1(s,a),Q_2(s,a)\big),
\]

where each \(Q_i\) is the categorical expectation from `EnsembleCategoricalValue`:

\[
Q_i(s,a)=\sum_{b=1}^{B} \mathrm{softmax}(\ell_i)_b\, v_b,\quad v_b\in[\texttt{critic\_min\_v},\texttt{critic\_max\_v}].
\]

Use **online** critic for Advantage (same nets as `update_actor`), not target critic.

---

## A. Large-only = Dynamics-Consistency Reweighting

### Algorithm nature (explicit)

This arm does **not** constrain candidate \((z,a_\pi,z^\star)\) transitions.

It applies a **soft loss weight** derived from how well the predictor explains **already sampled real transitions** \((z,a_{\mathrm{buf}},z')\).

Shared score with Combined: the same \(D(\cdot)\).  
**Different object:** Large-only acts on **replay samples’ loss weights**; Combined acts on **Advantage candidate targets / actor guidance**.

### A+C weight semantics (code fact)

In `ScheduledSampler.sample` (current formal protocol):

- A+C bias is entirely in **which indices** are drawn (`compute_age_sampling_probs` + fresh/stale mix).
- `batch["sample_weight"]` is **hard-coded to ones**. Comment: *“Never attach loss weights in this release (sampling-only C).”*
- `_batch_sample_weight` docstring mentions mean-normalization but **does not currently normalize**; with ones this is moot.

Therefore Large-only reweighting:

- Does **not** multiply against preexisting nonzero A+C loss weights (there are none).
- **Does** stack on top of A+C **sampling** bias: batch is already age/fresh skewed; dynamics weights further rebalance the **loss** on that batch.
- Must not be described as “modifying A+C sampling.”

### Soft weight (no hard delete)

\[
D_i = D(z_i,a_i,z'_i)\quad\text{(no grad into SAC; \(\phi\) may be mid-training — see calib rules)},
\]
\[
w^{\mathrm{raw}}_i = \sigma\big(\kappa(R - D_i)\big)\in(0,1).
\]

Stabilizers (**required**):

1. **Floor mix** (retain A+C uniform-on-batch mass):

\[
w'_i = (1-\gamma)\,1 + \gamma\, w^{\mathrm{raw}}_i,\qquad \gamma\in(0,1]\ \text{(default \(0.5\))}.
\]

2. **Clamp**: \(w'_i \leftarrow \mathrm{clip}(w'_i, w_{\min}, w_{\max})\) (defaults \(0.2, 1.5\)).
3. **Mean renormalize** (keep SAC loss scale ~1):

\[
w_i = \frac{w'_i}{\mathrm{mean}_j(w'_j)+\varepsilon}.
\]

4. Apply \(w_i\) (stop-grad) as `sample_weight` for **both** actor and critic losses on that batch.
5. Log **ESS** \(\big(\sum w\big)^2 / \sum w^2\), \(\mathrm{mean}/\mathrm{std}\) of \(w\), fraction with \(D>R\), and correlation of \(w\) with reward / \(|A|\) if available.

### Risks

- High-residual **valuable rare** transitions get soft-downweighted (not deleted). Floor mix + \(w_{\min}\) mitigate extinction.
- Early training: predictor error is not dynamics truth — **warmup** before \(\gamma>0\).
- Weights must be detached so critic/actor do not “game” \(D\) through \(\phi\) or \(f\).

Default: \(\kappa=10\), \(\gamma=0.5\), \(w_{\min}=0.2\), \(w_{\max}=1.5\), \(q=0.9\).

---

## B. Small-only = Local Advantage Guidance

### Scalar Q and soft Advantage (entropy-consistent)

Buffer action evaluation:

\[
Q(s,a_{\mathrm{buf}})=\min(Q_1,Q_2)(s,a_{\mathrm{buf}})\quad\text{(online critic, training=False for BN/RMS path as in actor)}.
\]

Soft value (same soft SAC definition as actor objective):

\[
V_{\mathrm{soft}}(s)=\mathbb{E}_{a\sim\pi(\cdot\mid s)}\big[Q(s,a)-\alpha\log\pi(a\mid s)\big].
\]

Monte Carlo with \(K\) independent samples \(a^{(k)}\sim\pi\) (default \(K=4\)):

\[
\widehat V_{\mathrm{soft}}(s)=\frac1K\sum_{k=1}^K\big[Q(s,a^{(k)})-\alpha\log\pi(a^{(k)}\mid s)\big].
\]

Advantage:

\[
A(s,a_{\mathrm{buf}})=Q(s,a_{\mathrm{buf}})-\widehat V_{\mathrm{soft}}(s).
\]

**Rules:**

- Conservative double-Q: **yes** (`min`).
- All Advantage **coefficients** used for \(d_A\) are **`detach()`** (and preferably computed under `torch.no_grad()`).
- Positive truncation + softplus + mean-normalize over batch positives:

\[
\tilde w_i=\mathrm{softplus}(A_i/\tau_A)\cdot\mathbf{1}[A_i>0],\qquad
w_i=\frac{\tilde w_i}{\mathrm{mean}(\tilde w)+\varepsilon}
\]

(default \(\tau_A=1\) in Q-units; Q lives roughly in \([\texttt{min\_v},\texttt{max\_v}]\) after reward norm).
- Do **not** mix target-critic Q into \(V_{\mathrm{soft}}\).
- Do **not** drop \(\alpha\) in \(V\) while keeping it in the actor loss.

### Local neighborhood: state-kNN vs state-action-kNN

| Scheme | Neighbor metric | Pros | Dynamics mismatch risk |
|---|---|---|---|
| State-local | \(\|z_i-z_j\|_2\) | Matches latent geometry used by \(g\); cheap; stable | Mixes \(\Delta z\) from **different buffer actions** at nearby states → \(d_A\) may be an action-incoherent blend |
| State-action-local | \(\|z_i-z_j\|_2 + \lambda_a\|a_i-a_j\|_2\) (buf actions) | \(\Delta z\) neighbors share similar \(a\) → better local dynamics coherence | Neighborhood shrinks; high-A rare actions underrepresented; still **buf** action geometry ≠ \(a_\pi\) |

**Recommendation for FlashSAC:** **State-local \(k\)NN in \(z\)** (default \(k=32\)), with an **action-coherence kernel on buffer actions only** when aggregating:

\[
\mathcal N(i)=\mathrm{kNN}_z(i;k),\qquad
u_{ij}=\tilde w_j\cdot\exp\big(-\|a_j-a_i\|_2^2/\sigma_a^2\big),\quad j\in\mathcal N(i),
\]
\[
d_A(s_i)=\mathrm{normalize}\Big(\sum_{j\in\mathcal N(i)} u_{ij}\,(z'_j-z_j)\Big).
\]

- \(a_i\) here is **buffer** action of center \(i\) (defines which local dynamics sheet we average).
- **Forbidden:** global mean of all positive-\(A\) \(\Delta z\).
- Do **not** put \(a_\pi\) into the neighbor kernel when building \(d_A\) (ordering/circularity); log \(\cos(d_A, z'_i-z_i)\) and \(\|a_\pi-a_{\mathrm{buf}}\|\) for mismatch diagnostics.

### Guidance loss (Small-only)

\[
z^\star_i=z_i+\beta\,d_A(s_i),\qquad
\mathcal L_{\mathrm{adv}}=\mathbb{E}_i\Big[\frac1d\big\|g_{\bar\phi}(z_i,a_{\pi,i})-\mathrm{sg}(z^\star_i)\big\|_2^2\Big],
\]

- \(a_\pi\sim\pi_\psi(s)\) with gradients into Actor.
- \(z=\mathrm{sg}(f_\psi(s))\); \(g\) parameters **frozen** in this loss (\(g_{\bar\phi}\) = stop-grad copy / `requires_grad_(False)` for the forward used in \(\mathcal L_{\mathrm{adv}}\)).
- Total actor objective: \(\mathcal L_{\mathrm{SAC}}+\lambda_A\mathcal L_{\mathrm{adv}}\).
- Critic unchanged; **no** dynamics reweighting in Small-only.

---

## C. Large+Small — superseded by Round-3

v1.1 “project \(z^\star\) onto ball(\(g(z,a_{\mathrm{buf}})\)) then match \(\hat z_\pi\)” only reshapes the **Advantage target**. It does **not** enforce feasibility of \(\hat z_\pi=g(z,a_\pi)\).

**Withdrawn** as a claim of JEPA Dynamics Constraint. Full replacement: **Round-3 Combined Feasibility** (end of this document).

Briefly retained from v1.1 (still valid): \(\rho=\sqrt{dR}\) when \(D\) is mean-over-\(d\) energy; actor-centered projection + `sg(target)` can zero grads; Large-only reweighting must not be silently mixed into Combined unless named as a separate ablation.

---

## D. Predictor training and threshold calibration

### Training data

- Transitions from the **same A+C-sampled training batch** (or a monitor prefix of size `ag_ldc_monitor_size`).
- Inputs: \(\mathrm{sg}(f_\psi(s))\), \(a_{\mathrm{buf}}\); target \(\mathrm{sg}(f_{\bar\psi}(s'))\).

### EMA target encoder

- Same rule as old MVP: `ema_update_actor_trunk` with \(\tau=\) `ag_ldc_ema_tau` (default `0.01`) **after** predictor step, on actor periods only.
- Target trunk `requires_grad=False`.

### Update frequency

- Align with `actor_update_period` (formal FlashSAC default **2**): update \(g_\phi\) when actor updates.
- Loss: \(\mathcal L_g=\mathrm{mean}\big(\|g_\phi(z,a)-z'\|_2^2\big)\) (equiv. to \(d\cdot D\) up to constant); Adam `ag_ldc_pred_lr=3e-4`.

### Calibration of \(R\) (must not use same-step train error as unbiased \(R\))

**Forbidden:** set \(R\) to the quantile of residuals of the **same minibatch immediately after** that batch’s predictor gradient step and claim an unbiased feasibility threshold.

**Required protocol:**

1. **Warmup** `ag_ldc_warmup_env_steps` (default 20 000): train \(g_\phi\) + EMA only; \(\gamma=0\), no \(\mathcal L_{\mathrm{adv}}\), no projection (or \(\lambda_A=0\)).
2. **Held-out residual stream:** each actor update, split monitor indices into train_pred / calib (e.g. 50/50), **or** compute residuals for calib on a **stop-grad copy of \(\phi\) before** the pred optimizer step, then update \(\phi\) on the train_pred half.
3. Maintain a reservoir / exponential histogram of calib \(D_i\); set

\[
R_t \leftarrow \mathrm{EMA}_\eta\big(\mathrm{Quantile}_q(\text{calib buffer})\big)
\]

(default \(q=0.9\), \(\eta=0.01\)).
4. When residual distribution drifts, \(R_t\) tracks slowly via EMA — no silent manual retuning from return.
5. Log `ag_ldc/R`, `ag_ldc/D_calib_p50/p90`, `ag_ldc/pred_loss_train`, gap train vs calib.

All three formal arms + predictor-only share this predictor + \(R\) machinery; arms differ only in whether reweight / guidance / projection are applied.

---

## E. Predictor-only control

**A+C + predictor only**

- Train \(g_\phi\) + EMA trunk + log \(D\), \(R\) (calib).
- **Off:** Advantage guidance, dynamics reweighting, projection, old LC backtrack.
- Purpose: measure wall-clock / sps / GPU overhead and confirm SAC returns are not silently altered (RNG isolation, update ordering).
- Budget: **smoke or short run first** (e.g. 50k–100k), **not** required 1M before formal arms.

---

## Exact Data Flow

```
batch ← A+C ScheduledSampler          # sample_weight = 1 initially
z, z' ← sg(encode online / EMA trunk)
──────────────────────────────────────
PRED (all AG-LDC-enabled runs, actor period):
  split monitor → train_pred / calib
  L_g on train_pred; Adam φ
  D_calib → update R_EMA
  EMA trunk update
──────────────────────────────────────
LARGE-ONLY (after warmup):
  D_buf on full batch (φ stop-grad)
  w ← mix/clamp/mean-norm(σ(κ(R−D)))
  batch.sample_weight ← w.detach()
  SAC actor + critic with sample_weight
  (no L_adv, no projection)
──────────────────────────────────────
SMALL-ONLY (after warmup):
  A, w_A, state-kNN + action kernel → d_A → z*
  a_π ~ π
  L_adv = ||g_barφ(z, a_π) − sg(z*)||²/d
  L_actor = L_SAC + λ_A L_adv
  critic standard (weight=1)
──────────────────────────────────────
COMBINED (after warmup):
  same d_A, z* as Small
  c = sg(g(z, a_buf)); ρ = sqrt(d R)
  z*_proj = project(z*, c, ρ).detach()
  L_adv = ||g_barφ(z, a_π) − z*_proj||²/d
  L_actor = L_SAC + λ_A L_adv
  critic standard (weight=1)   # not Large-only reweight
──────────────────────────────────────
PRED-ONLY:
  PRED block only + logs; SAC unchanged
```

---

## Pseudocode

```text
# Shared each actor update
z, z_tgt = stopgrad_encode(s), stopgrad_ema_encode(s')
train_idx, calib_idx = split(monitor)
pred_loss = MSE(g(z[train], a[train]), z_tgt[train])
Adam(φ); ema_trunk()
D_cal = energy(z_tgt[calib] - g_sg(z[calib], a[calib]))
R = ema(quantile(D_cal, q))

if env_step < warmup: SAC_only; return

if large_only:
  D = energy(z_tgt - g_sg(z, a_buf))
  w = mean_norm(clip((1-γ) + γ*sigmoid(κ*(R-D)), wmin, wmax))
  sample_weight = w.detach()
  update_actor_SAC(weight); update_critic(weight)

if small_only or combined:
  Q_buf = min(Q1,Q2)(s, a_buf)          # no grad into guidance coeffs
  V = mean_k(minQ(s,a_k) - α logπ(a_k))
  A = (Q_buf - V).detach()
  wA = mean_norm(softplus(A/τ) * (A>0))
  dA = local_state_knn_delta(z, z_tgt, a_buf, wA, k, σ_a)  # stopgrad
  z_star = z + β * dA
  a_π, logp = π(s)                       # grad
  if small_only:
    target = z_star.detach()
  else:  # combined
    c = g(z, a_buf).detach()
    target = project_euclid(z_star, center=c, radius=sqrt(d*R)).detach()
  L_adv = mean(||g(z, a_π).detach_φ_only() - target||^2 / d)
  # implement detach_φ_only via g parameters requires_grad False or .detach() on φ tensors
  L_actor = L_SAC(a_π, logp, Q) + λ_A * L_adv
  Adam(actor); critic without dyn weights
```

---

## Gradient Flow Analysis

| Tensor / module | Pred step | Large-only weights | Small \(\mathcal L_{\mathrm{adv}}\) | Combined \(\mathcal L_{\mathrm{adv}}\) |
|---|---|---|---|---|
| \(g_\phi\) | **grad** | no | **no** (frozen) | **no** (frozen) |
| EMA trunk | EMA only | no | no | no |
| Actor encode \(f_\psi\) as \(z\) | stop-grad features | stop-grad | stop-grad features | stop-grad features |
| Actor policy head / \(a_\pi\) | no | via SAC only | **yes** via \(g(z,a_\pi)\) | **yes** via \(g(z,a_\pi)\) |
| Critic | no | via weighted SAC | SAC only | SAC only |
| \(A,w,d_A,z^\star,\tilde z^\star,c,R\) | — | \(w\) detached | detached targets | detached targets |

SAC actor grads remain \(\partial(\alpha\log\pi-Q)/\partial\psi\). Guidance adds \(\partial\mathcal L_{\mathrm{adv}}/\partial a_\pi\).

---

## Numerical Stability Risks

1. **Q scale / Advantage blow-up** — use \(\tau_A\), positive mask, mean-norm \(w_A\); log \(A\) mean/std.
2. **Empty positive set** — if no \(A>0\), set \(d_A=0\), \(\mathcal L_{\mathrm{adv}}=0\) that step.
3. **kNN self-dominance** — exclude self index \(i\) from \(\mathcal N(i)\) or downweight.
4. **Division by \(d\) vs radius** — always \(\rho=\sqrt{dR}\) when using mean-energy \(D\).
5. **Weight collapse (Large-only)** — floor \(\gamma\), \(w_{\min}\), mean-norm, ESS alert if ESS/B < 0.3.
6. **Predictor collapse** — log `z_var`; rising pred fit + falling variance = warning.
7. **Projection gradient death** — mitigated by **not** centering at \(g(z,a_\pi)\) with `sg` projected target.
8. **AMP/compile** — formal A+C runs with amp/compile **off**; AG-LDC must match.
9. **RNG** — init AG-LDC modules under `isolated_torch_rng` (lesson from old LC).

---

## Runtime Overhead Estimate (HalfCheetah, B=512, d=128, actor period 2)

| Component | Extra work / actor update | Rough cost vs SAC actor step |
|---|---|---|
| Encode \(s,s'\) + pred forward/backward | 2× trunk + 1 MLP | ~10–25% of actor |
| Calib quantile / logs | cheap | <1% |
| \(K=4\) V_soft | 4× policy sample + 4× Q | ~0.5–1× actor forward |
| Q(s, a_buf) | 1× critic | small |
| kNN \(B\times B\) | \(512^2\cdot d\) | few ms on GPU |
| Combined project | elementwise | negligible |
| Large-only weight | 1 pred fwd no-grad | small |

Ballpark: **Small/Combined ~1.3–1.8×** actor-period wall time; **Large-only / pred-only ~1.1–1.3×**. Verify in smoke tests (`ag_ldc/overhead_ms`, env sps).

---

## Three 1M Experiment Configurations

Shared base (formal A+C, seed 0): HalfCheetah-v4, 1M steps, buffer 1M CPU, batch 512, amp/compile off, fresh 0.3 / window 10k, age \(\beta=0.2\), Delay 0. Group: `sched_ag_ldc_1m`.

Shared AG-LDC infra flags (all three + control): predictor on, EMA τ=0.01, warmup 20k, q=0.9, monitor 256, isolated RNG. **Old `enable_latent_constraint=false`.**

| Exp | Name | Small | Large mechanism |
|---|---|---|---|
| 1 | `ag_ldc_large_only_seed0` | off | Dynamics-Consistency Reweighting |
| 2 | `ag_ldc_small_only_seed0` | Local Advantage Guidance | off |
| 3 | `ag_ldc_combined_seed0` | Local Advantage Guidance | Feasibility Projection onto ball(\(c=g(z,a_{\mathrm{buf}})\), \(\rho=\sqrt{dR}\)) |

Do **not** overwrite `sched_ac_fixed_1m` / `sched_ac_latent_balls_1m`.

---

## Predictor-only Control

| Name | Purpose | Budget |
|---|---|---|
| `ag_ldc_pred_only_seed0` | A+C + train \(g_\phi\)/EMA/R logs; no reweight, no guidance, no projection | smoke 50k–100k first; 1M optional later |

Success criteria for smoke: no NaN; sps drop bounded; early return trajectory not systematically wrecked vs A+C (qualitative); overhead logged.

---

## Unit Test Plan

1. **Energy ↔ radius:** \(D\le R \Leftrightarrow \|z^\dagger-c\|_2\le\sqrt{dR}\) (float checks).
2. **Projection:** points inside unchanged; outside land on sphere of radius \(\sqrt{dR}\); center ≠ `g(z,a_π)` in Combined helper API.
3. **Advantage identity:** handmade Q/π batches → \(A=Q-V_{\mathrm{soft}}\) matches formula with `min` double-Q.
4. **Detach:** grads into \(\phi\) are ~0 under \(\mathcal L_{\mathrm{adv}}\); grads into Actor policy nonzero.
5. **kNN:** no global positive-A mean; self excluded; action kernel reduces weight for dissimilar \(a\).
6. **Large weights:** ones when \(\gamma=0\); mean(w)=1 after norm; no hard zeros; ESS formula.
7. **Calib split:** R not equal to post-step train-batch quantile of same indices (by construction in test double).
8. **No old LC calls:** AG-LDC module does not import/call `backtrack_actor_params`.
9. **sample_weight path:** critic/actor honor weights (existing `_batch_sample_weight`).

---

## Smoke Test Plan

1. GPU free check; new group dir empty.
2. `pred_only` 5–10 min / ~20k–50k steps: overhead, pred_loss, R frozen until warmup end.
3. Each formal arm 10k–20k steps: flags, logs (`A` stats, ESS, violation, `L_adv`), no NaN, checkpoint write.
4. Confirm old LC runs untouched; formal A+C config file unchanged.
5. Only then schedule sequential 1M (Large → Small → Combined) on one GPU.

---

## Unresolved issues (updated after Round-3)

1. **True env residual for \(a_\pi\)** is unavailable — cannot implement classical \(r=z'_{\mathrm{env}}-g(z,a_\pi)\) without rolling out or a second world model.
2. **Local support metric** (mean vs Mahalanobis vs nearest) and neighborhood size — defaults only; need smoke diagnostics, not return-tuning.
3. **Hyperparameters** \(\sigma_a,k,\beta,\lambda_A,\lambda_S,\gamma\) — sensitivity unknown.
4. **Large-only rare-transition side effects** — ESS / \(w\) vs \(A\) monitoring still required.
5. **No \(\Sigma(z,a)\) / multi-step / encoder trained by JEPA** — architecture limit.
6. **Formal A+C `sample_weight≡1`** — Large-only still introduces a new loss-weight channel.
7. **Multi-seed** — later.

---

## Ready for implementation? (updated after Round-3)

**Conditionally yes**, only under **lowered Combined claims** (v1.2):

- Large-only = Dynamics-Consistency Reweighting (unchanged).
- Small-only = Local Advantage Guidance (unchanged).
- Combined = Advantage Guidance on \(\hat z_\pi\) **+ Local Empirical Support Constraint on \(\hat z_\pi\)** (Round-3), **not** “true JEPA residual constraint,” **not** v1.1 target-only projection.
- Predictor-only short control first.
- No old LC backtrack.

**Not ready** if Combined must mean classical prediction-residual feasibility \(D=\|z'_{\mathrm{env}}-g(z,a_\pi)\|^2/d\), or full JEPA — that needs architecture extension (see Round-3 final verdict).

---

# Round-3 Combined Feasibility

## Problem with v1.1 Combined

Define the Actor candidate predicted transition:

\[
\hat z_\pi \;=\; g_\phi\big(\mathrm{sg}(z),\, a_\pi\big),\qquad a_\pi\sim\pi_\psi(s).
\]

v1.1 built \(\tilde z^\star=\mathrm{Proj}_{B(c,\rho)}(z^\star)\) with \(c=g(z,a_{\mathrm{buf}})\), then minimized \(\|\hat z_\pi-\tilde z^\star\|^2\).

| Object | Constrained by v1.1? |
|---|---|
| Advantage target \(z^\star\) | Yes (projected) |
| Candidate prediction \(\hat z_\pi\) | Only encouraged to match \(\tilde z^\star\); **no independent feasibility predicate on \(\hat z_\pi\)** |

Matching a pre-projected target is still **Advantage guidance with a reshaped target**. It is **not** a dynamics constraint on the candidate transition. Naming it “JEPA Dynamics Constraint” was incorrect.

---

## Combined Feasibility Definition

### What must be constrained

The constrained object is the **candidate predicted next latent**

\[
\hat z_\pi = g_{\bar\phi}(z, a_\pi)
\]

(with \(\phi\) frozen in the policy loss; \(z=\mathrm{sg}(f_\psi(s))\)).

Advantage still provides a **desired direction / target** \(z^\star=z+\beta d_A\) (Small), used only in the guidance term—not as a substitute for feasibility.

### Scheme A — Prediction residual constraint

Classical residual on a real transition:

\[
D_{\mathrm{res}}(z,a,z')=\frac1d\|z'-g_\phi(z,a)\|_2^2.
\]

For the Actor candidate one would want \(D_{\mathrm{res}}(z,a_\pi,z'_{\mathrm{env}})\).  
**There is no \(z'_{\mathrm{env}}\) for \(a_\pi\)** in the replay batch: the buffer stores the transition for \(a_{\mathrm{buf}}\), not for the freshly sampled \(a_\pi\). The one-step predictor alone does not invent an external true next state.

Degenerate misuse:

\[
D_{\mathrm{res}}(z,a_\pi,\hat z_\pi)=\frac1d\|\hat z_\pi-g(z,a_\pi)\|_2^2\equiv 0.
\]

Using \(z^\star\) as a fake “true” next state,

\[
D_{\mathrm{gap}}=\frac1d\|z^\star-\hat z_\pi\|_2^2,
\]

is **distance-to-Advantage-target**, i.e. a thresholded form of \(\mathcal L_{\mathrm{adv}}\), **not** JEPA residual feasibility. Calibrating its threshold from \(D_{\mathrm{res}}(z,a_{\mathrm{buf}},z')\) is a **category error** (model fit error ≠ guidance gap).

**Verdict (Scheme A):** Classical residual constraint on Actor candidates is **not implementable** with current code (one-step \(g\) only, no env model rollout for \(a_\pi\)). Do not claim it.

### Scheme B — Reference-transition deviation

\[
D_{\mathrm{ref}}=\frac1d\big\|g(z,a_\pi)-g(z,a_{\mathrm{buf}})\big\|_2^2
\quad\text{or}\quad
\frac1d\big\|g(z,a_\pi)-z'\big\|_2^2.
\]

| Form | What it actually limits |
|---|---|
| \(\|g(z,a_\pi)-g(z,a_{\mathrm{buf}})\|\) | Deviation of **predicted next** under \(\pi\) vs under buffer action → primarily **behavioral / action deviation in \(g\)'s image** (Lipschitz \(g\) ⇒ near BC on \(a\)) |
| \(\|g(z,a_\pi)-z'\|\) | Fit \(\pi\) so its prediction matches **this** observed next state → strong **imitation of buffer transition**, not state-conditional physics feasibility |

**Verdict (Scheme B):** Implementable, but it is **not** dynamics feasibility in the JEPA sense. Must not be labeled as such. High risk of collapsing toward \(a_{\mathrm{buf}}\).

### Scheme C (recommended Combined Large) — Local empirical support constraint on \(\hat z_\pi\)

Honest substitute that **does** act on \(\hat z_\pi\) without fabricating \(z'_{\mathrm{env}}\):

1. For each batch index \(i\), take state-local neighbors \(\mathcal N(i)\) in \(z\) (same kNN family as Small; exclude self).
2. Build an empirical **next-latent support** from **real** neighbors:

\[
\mu_i=\mathrm{mean}_{j\in\mathcal N(i)}(z'_j)
\quad\text{(optional: also empirical cov \(S_i\) for Mahalanobis)}.
\]

3. Score the **Actor candidate**:

\[
D^{\mathrm{supp}}_i
=\frac1d\big\|\hat z_{\pi,i}-\mathrm{sg}(\mu_i)\big\|_2^2
\quad\text{(MVP; Mahalanobis if \(S_i\) well-conditioned)}.
\]

4. Calibrate \(R^{\mathrm{supp}}\) as the \(q\)-quantile of the **same score on real next states** (or on \(g(z,a_{\mathrm{buf}})\)), using the **calib split / EMA** protocol from Round-2 — never the post-update train residual of the same indices:

\[
D^{\mathrm{supp,real}}_i=\frac1d\|z'_i-\mathrm{sg}(\mu_i^{(-i)})\|_2^2.
\]

5. Soft constraint **directly on \(\hat z_\pi\)**:

\[
\mathcal L_{\mathrm{supp}}
=\mathbb{E}_i\Big[\big(\mathrm{relu}\big(D^{\mathrm{supp}}_i-R^{\mathrm{supp}}\big)\big)^2\Big].
\]

**Interpretation:** \(\hat z_\pi\) must remain inside the **local empirical cloud of observed next latents** for similar states. That is a weak, data-driven **feasibility / support** notion implied by replay geometry + a frozen \(g\) that maps \(a_\pi\mapsto\hat z_\pi\). It is **not** a full JEPA residual, but it is a non-degenerate constraint on the candidate transition.

Optional Euclidean ball form with \(\rho=\sqrt{d\,R^{\mathrm{supp}}}\):

\[
\mathcal L_{\mathrm{supp}}
=\mathbb{E}_i\Big[\big(\mathrm{relu}\big(\|\hat z_{\pi,i}-\mathrm{sg}(\mu_i)\|_2-\rho\big)\big)^2\Big]/d
\]

(equivalent up to monotonic transforms near the boundary).

### Joint Combined objective (Small + Scheme C)

\[
\begin{aligned}
\mathcal L_{\mathrm{adv}}
&=\mathbb{E}_i\Big[\frac1d\big\|\hat z_{\pi,i}-\mathrm{sg}(z^\star_i)\big\|_2^2\Big],\\
\mathcal L_{\mathrm{actor}}
&=\mathcal L_{\mathrm{SAC}}+\lambda_A\mathcal L_{\mathrm{adv}}+\lambda_S\mathcal L_{\mathrm{supp}}.
\end{aligned}
\]

**Independent roles (not “two losses casually added”):**

| Term | Acts on | Role |
|---|---|---|
| \(\mathcal L_{\mathrm{adv}}\) | \(\hat z_\pi\) toward \(z^\star\) | **Value direction** (Advantage Ball) |
| \(\mathcal L_{\mathrm{supp}}\) | \(\hat z_\pi\) toward / inside local support of \(\{z'\}\) | **Candidate feasibility** (support ball) |
| \(\mathcal L_{\mathrm{SAC}}\) | soft Q / entropy | Base RL |

Same decision variable \(\hat z_\pi(a_\pi)\): Advantage pulls it along \(d_A\); support keeps it inside the local next-latent cloud. If \(z^\star\) lies far outside the cloud, the two terms **conflict**—that conflict is intended and loggable (`cos` of grads, fraction both active).

**Do not** apply Large-only sample reweighting inside formal Combined (keep mechanisms distinct). Shared infrastructure only: \(g_\phi\), trunk EMA, calib protocol (possibly **separate** \(R\) for Large-only residual vs \(R^{\mathrm{supp}}\) for Combined—same codebook, different statistics).

---

## Candidate Transition Data Flow

```
batch (A+C) → z = sg(encode(s)), z' = sg(ema_encode(s'))
           → train g_φ on train_pred split; update R_res (Large-only) and R_supp (Combined) on calib
           → A, d_A, z* = z + β d_A                         # Small geometry (detach)
           → a_π ~ π(s)                                      # Actor stochastic action
           → ẑ_π = g_barφ(z, a_π)                            # CANDIDATE predicted transition
           → μ = mean_{j in kNN(z)} z'_j                     # local empirical next support (detach)
           → L_adv  = ||ẑ_π − sg(z*)||² / d
           → L_supp = relu( ||ẑ_π − sg(μ)||²/d − R_supp )²
           → L = L_SAC + λ_A L_adv + λ_S L_supp
           → Adam(Actor); Critic without dyn reweight
```

No rewrite of buffer \((s,a,s')\). No old LC param backtrack.

---

## Actor Gradient Flow

| Quantity | Detach / freeze? | Grad to Actor? |
|---|---|---|
| \(z\), \(z'\), \(\mu\), \(z^\star\), \(d_A\), \(A\), \(R^{\mathrm{supp}}\) | **yes** (stop-grad) | no |
| \(g_\phi\) weights in \(\mathcal L_{\mathrm{adv}},\mathcal L_{\mathrm{supp}}\) | **frozen** (\(\bar\phi\)) | no into \(\phi\) |
| \(a_\pi\) | live | **yes** |
| path | \(\mathcal L\to\hat z_\pi\to a_\pi\to\) policy head / trunk (trunk only if \(z\) not detached from policy path; **\(z\) is detached**, so grads enter via **action head / pre-tanh path only**, same as needing \(g\) to depend on \(a_\pi\))** | |

**Zero-gradient cases:**

- \(\mathcal L_{\mathrm{supp}}=0\) wherever \(D^{\mathrm{supp}}\le R^{\mathrm{supp}}\) (inactive constraint—expected).
- If \(g\) ignores \(a\) (broken predictor), both guidance terms die — monitor \(\|\partial g/\partial a\|\).
- Scheme B with very small \(\|a_\pi-a_{\mathrm{buf}}\|\) already can flatten exploration — another reason to prefer Scheme C over B.

**Buffer-action imitation risk:**

- Scheme B: **high**.
- Scheme C: **moderate** — support \(\mu\) is built from neighbors’ \(z'\), not from \(a_{\mathrm{buf}}\) directly; still correlated with common local behaviors. Mitigate by not adding \(\|a_\pi-a_{\mathrm{buf}}\|\) penalties; log \(\|a_\pi-a_{\mathrm{buf}}\|\) and entropy.

---

## Predictor Exploitation Risk

| Failure mode | How it appears | Mitigation |
|---|---|---|
| \(\pi\) picks \(a\) so \(\hat z_\pi\) hits \(\mu\) / \(z^\star\) via **\(g\) errors** | Low \(\mathcal L_{\mathrm{supp}}\) while \(\|a_\pi-a_{\mathrm{buf}}\|\) huge and real rollout would diverge | Freeze \(\phi\) in policy losses; keep \(\phi\) fit on real data; log \(D_{\mathrm{res}}(z,a_{\mathrm{buf}},z')\) vs \(D^{\mathrm{supp}}(\hat z_\pi)\); predictor-only control |
| Co-adaptation \(\phi\)–\(\pi\) invents easy fixed points | Pred loss low on-policy, useless OOD | No \(\phi\) grad from \(\mathcal L_{\mathrm{adv/supp}}\) |
| Support collapse (all \(z'\) → point) | \(R^{\mathrm{supp}}\to0\), over-constraint | Log `z_var`, neighbor diameter; floor on \(R^{\mathrm{supp}}\) |

---

## Large-only vs Combined Difference

| | Large-only | Combined (Round-3) |
|---|---|---|
| **Operation** | Soft **loss reweight** of real transitions | Soft **constraint on \(\hat z_\pi\)** |
| **Scored object** | \((z,a_{\mathrm{buf}},z')\) residual \(D_{\mathrm{res}}\) | \(\hat z_\pi\) vs local empirical support \(D^{\mathrm{supp}}\) |
| **Affects** | Which samples dominate SAC grads | Where \(\pi\) may aim its predicted next latent |
| **Advantage** | Off | On (\(\mathcal L_{\mathrm{adv}}\)) |
| **Shared** | \(g_\phi\) training, EMA trunk, calib **protocol** | same |
| **Not shared as the same op** | \(w=\sigma(\kappa(R_{\mathrm{res}}-D_{\mathrm{res}}))\) | \(\mathcal L_{\mathrm{supp}}(\hat z_\pi)\) |
| **Thresholds** | \(R_{\mathrm{res}}\) from residual calib | \(R^{\mathrm{supp}}\) from support-score calib (may differ numerically) |

**Must not** describe reweighting and candidate-support constraint as one algorithm.

---

## Mathematical Consistency Check

| Claim | Status |
|---|---|
| Constrain \(\hat z_\pi\) directly | **Yes** via \(\mathcal L_{\mathrm{supp}}(\hat z_\pi)\) |
| Classical \(D_{\mathrm{res}}(z,a_\pi,z'_{\mathrm{env}})\) | **Impossible** now |
| v1.1 target projection = dynamics constraint on \(\hat z_\pi\) | **False** (withdrawn) |
| Scheme B = dynamics feasibility | **False** (behavior deviation) |
| Scheme C = full JEPA | **False**; = **local empirical support feasibility** |
| \(\rho=\sqrt{dR}\) when \(D\) is mean-energy | **Yes** (geometry check unchanged) |
| Small and Large roles independent on same \(\hat z_\pi\) | **Yes** under Combined objective above |
| Large-only ≡ Combined | **No** |

---

## Whether Current Architecture Supports the Proposed Constraint

| Desired statement | Supported? |
|---|---|
| Large-only residual reweighting on real transitions | **Yes** |
| Small-only local Advantage guidance on \(\hat z_\pi\) | **Yes** |
| Combined: classical JEPA residual constraint on \(a_\pi\) | **No** |
| Combined: reference deviation (Scheme B) | **Yes**, but wrong scientific label |
| Combined: local empirical support constraint on \(\hat z_\pi\) (Scheme C) | **Yes**, with honest labeling |
| Full JEPA (trainable encoder, multi-step, \(\Sigma\)) | **No** |

---

## Final verdict (Round-3)

**Can we implement a reasonable “大小球联合” with only a one-step latent predictor and no full JEPA?**

- **Yes, with lowered claims:** Combined = **Advantage Guidance + Local Empirical Support Constraint on \(\hat z_\pi\)** (Scheme C), sharing predictor training/calib machinery with Large-only but **not** the same algorithmic op as reweighting.
- **No, if the claim must be:** “JEPA residual dynamics feasibility of Actor candidates” in the classical \(z'_{\mathrm{env}}-g(z,a_\pi)\) sense.

**Recommendation:**

1. **Lower the research claim** for the first implementation/1M suite: JEPA-**inspired** one-step predictor; Combined Large ball = **empirical next-latent support** on \(\hat z_\pi\), not full JEPA.
2. **Do not block** Small-only / Large-only / predictor-only on this issue—they remain well-defined.
3. **Extend the architecture first** only if the paper-level claim requires true candidate residual feasibility (need at least one of: short env/model rollout for \(a_\pi\), latent ensemble/\(\Sigma\), or a separately trained world model that scores \((z,a,\hat z)\) without \(\hat z\equiv g(z,a)\)).

**This round ends here: no code changes, no training.**
