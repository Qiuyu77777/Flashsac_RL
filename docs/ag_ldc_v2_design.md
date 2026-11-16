# AG-LDC v2 Design (post 1M failure analysis)

Status: **implemented (code/config/tests)** — see `docs/ag_ldc_v2_impl_report.md`. No training started.
Preserves: formal A+C, prior AG-LDC 1M runs, forbids old LC backtrack.

---

## A. Code-level audit of v1.2 failure

### Key files / symbols

| Piece | Location |
|---|---|
| SAC actor loss | `flash_rl/agents/flashSAC/update.py` `update_actor` (~L93–191): \(L=\mathbb{E}[\alpha\log\pi-Q]\), optional `aux_loss_fn` |
| Soft TD / entropy | `update_critic` (~L188+): `next_actor_entropy = temp * log_prob` |
| Categorical scalar Q | `layer.py` `EnsembleCategoricalValue.forward`: \(Q=\sum_b p_b v_b\) |
| Double-Q | `min(qs[0], qs[1])` in actor and AG-LDC |
| Encode \(z=f(s)\) | `network.py` `FlashSACActor.encode` |
| Predictor \(g_\phi\) | `latent_constraint.py` `LatentDynamicsPredictor`; AG path uses `frozen_predict` |
| AG-LDC core | `ag_ldc.py`: `soft_advantage`, `local_advantage_direction`, `local_next_mean`, `compute_actor_aux_loss`, `dynamics_consistency_weights`, `calibrate_support_threshold` |
| Wiring | `agent.py` `_update_networks` (~L399–521): pred+calib → Large reweight → actor+aux → critic |

### Confirmed facts (from code)

1. **Soft Advantage definition is entropy-consistent.**  
   `V_soft = mean_k[min(Q1,Q2)(s,a_k) − α log π(a_k|s)]` with online critic (`ag_ldc.py` L288–300). Matches SAC soft value convention (Haarnoja et al.).

2. **Categorical Q → scalar** via expectation over bins; **conservative double-Q** via `min`.

3. **Advantage coeffs are detached** (`torch.no_grad` around A / kNN / \(z^\star\)).

4. **Unitization kills magnitude (primary Small bug).**  
   `local_advantage_direction` ends with `d_a / norms` (L229). Then `z_star = z + beta * d_a` with **fixed** `beta` (L306). Logged `guidance_mag = ||z_star−z||` ≈ β constantly — **code-confirmed**, matches 1M logs.

5. **Weak A still participates heavily.**  
   `soft_advantage`: positive mask + softplus + **mean-normalize over full batch including zeros** (L180–187) → many tiny-A positives get non-trivial relative weight; ~65% `A_pos_frac` in logs is consistent.

6. **kNN is batch-local only** (`cdist` on current B), excludes self, mixes neighbors’ **buffer** Δz; action kernel uses `a_buf` similarity, **not** \(a_\pi\) (L219–224). Different actions’ transitions are mixed whenever nearby in \(z\).

7. **Aux grads hit the right candidate.**  
   \(\hat z_\pi = g_{\bar\phi}(z, a_\pi)\) via `frozen_predict`; \(L_{\mathrm{adv}}=\|\hat z_\pi-z^\star\|^2/d\) added inside `update_actor` (L158–160). Gradients → \(a_\pi\) → Actor; \(\phi\) detached.

8. **Support constraint ≠ user’s min-distance formula.**  
   Code uses distance to **local mean** \(\mu=\mathrm{mean}_{j\in kNN} z'_j\) (`local_next_mean`), **not** \(\min_i\|\hat z_\pi-z'_i\|^2/d\).  
   \(R_{\mathrm{supp}}\) = EMA of q-quantile of \(\|z'_i-\mu_i\|^2/d\) on real next states (`calibrate_support_threshold`). Same \(q=0.9\) as residual calib → typically **loose**.

9. **Combined does not use Large-only reweighting.**  
   Formal Combined flags: `small=true, support=true, large=false`. So Combined ≠ reweight + guidance.

10. **Both Combined losses share \(\hat z_\pi\)**, but \(L_{\mathrm{supp}}\) mean≈0.001 vs \(L_{\mathrm{adv}}\)≈0.86 → support effectively off.

11. **Large-only reweight** multiplies `sample_weight` for actor+critic; ESS≈1.0 with floor γ → nearly A+C.

### Log-supported inferences

- Early Small collapse (10k–100k) aligns with always-on unit β guidance once warmup ends (20k).
- Combined ≈ Small because support inactive (D≪R).
- Large ≈ A+C because weights nearly uniform.

### Still hypotheses (need v2 instrumentation)

- Exact cosine between \(\nabla L_{\mathrm{SAC}}\) and \(\nabla L_{\mathrm{adv}}\) (not logged).
- Whether batch-kNN sparsity / action mixing is the dominant noise source vs unit β.
- Whether Q1–Q2 disagreement correlates with bad guidance episodes.

---

## B. Small Ball v2

### Rejected as primary target construction

Pure batch-kNN average of Δz **with unit direction** lacks a clean value semantics: it is not “improve return along Advantage,” it is “imitate local empirical Δz of weakly positive-A neighbors at fixed step size.”

### Recommended Small v2: Magnitude-gated latent BC toward **buffer action of confident positive-A neighbors** (optional latent consistency), not fixed-β unit Δz

**Core idea shift:** Prefer **action-space** advantage-weighted regression toward high-A buffer actions in a local neighborhood (AWR/AWAC-style), with **hard gate** when Advantage quality is poor. Latent guidance, if kept, must use **magnitude-aware** step and the same gate.

#### Variables

- \(Q(s,a)=\min(Q_1,Q_2)\) categorical expectation (unchanged).
- \(A(s,a_{\mathrm{buf}})=Q(s,a_{\mathrm{buf}})-V_{\mathrm{soft}}(s)\) (unchanged definition).
- Batch-local neighbors \(\mathcal N(i)\) in \(z\) (or radius); optional action kernel.
- Disagreement \(\delta Q=|Q_1-Q_2|\).
- Running EMA of \(\mathrm{std}(A^+)\), \(\mathrm{median}(|A|)\), \(\mathrm{mean}(\delta Q)\).

#### Confidence gate (Direction B — required)

\[
c_i=\mathbf{1}\!\left[A_i>\tau_A\cdot \widehat{\mathrm{MAD}}(A)\right]
\cdot\mathbf{1}\!\left[\delta Q_i < \tau_Q\cdot\widehat{\mathrm{median}}(\delta Q)\right]
\cdot\mathbf{1}\![g_{\mathrm{batch}}]
\]

Batch gate \(g_{\mathrm{batch}}\): e.g. `A_std > ε_std` and `A_pos_frac ∈ [p_lo, p_hi]` (not “high pos frac alone”). If fraction of \(c_i=1\) in batch \(< \rho_{\min}\) (e.g. 5%), **set entire \(L_{\mathrm{small}}=0\)** that step.

#### Magnitude-aware weight (Direction A)

\[
w_i^{\mathrm{raw}}=\exp\!\big(\mathrm{clip}(A_i/\eta,\,0,\,A_{\mathrm{clip}})\big)\cdot c_i,
\quad
\eta=\mathrm{EMA}(\mathrm{std}(A^+))+\varepsilon
\]

**No unitization of a latent direction as the sole amplitude.**  

#### Preferred loss (action-space AWR-style on local support)

Let \(a^\star_i\) = advantage-weighted average of **neighbor buffer actions** (or the single best neighbor), stop-grad:

\[
\mathcal L_{\mathrm{small}}
=\lambda_A\,\mathbb{E}_i\Big[c_i\,\|a_{\pi,i}-a^\star_i\|_2^2\Big]
\quad\text{(or }-\,c_i\log\pi(a^\star_i|s_i)\text{)}
\]

Optional latent consistency (secondary, magnitude-aware):

\[
\beta_i=\beta_{\max}\cdot\mathrm{clip}(A_i^+/\eta,0,1)\cdot c_i,
\quad
z^\star_i=z_i+\beta_i\,\mathrm{normalize}(\Delta z^{\mathrm{nbr}}_i),
\quad
\mathcal L_{\mathrm{lat}}=\mathbb{E}[\|g(z,a_\pi)-z^\star\|^2/d]
\]

only when \(c_i=1\); else 0. **Default v2: action-space term primary; latent term off until ablations justify it.**

#### Gradient path

- \(a^\star, c, A, z\) detach.
- Gradients only through \(a_\pi\) / \(\log\pi\) into Actor.
- Critic / predictor not trained by \(\mathcal L_{\mathrm{small}}\).

#### Pseudocode

```
A, dQ = soft_adv_and_disagreement(...)
c, eta = confidence_and_scale(A, dQ, emas)
if mean(c) < rho_min: L_small=0; return
a_star = local_adv_weighted_buf_action(z, a_buf, A, c, k)
L_small = lambda_A * mean(c * ||a_pi - a_star||^2)
# optional latent term with beta_i = beta_max * clip(A+/eta,0,1)*c
```

#### Pros / cons

- Pros: weak A → small/no pull; aligns with AWR/AWAC literature; avoids fixed-β unit Δz failure mode.
- Cons: can bias toward replay actions (BC-like); needs gates to avoid cloning mediocre data; still single-seed fragile.

---

## C. Large Ball v2 (empirical support — not true dynamics)

Correct current score: \(D^{\mathrm{supp}}=\|\hat z_\pi-\mu_{\mathrm{kNN}}\|^2/d\) with \(\mu\) = mean of neighbors’ \(z'\).

### Issues

- Calib uses same loose q=0.9 on \(\|z'-\mu\|^2/d\) → \(R\) large vs on-policy \(D\).
- Centroid distance is soft; not a tight hull.
- Combined never used residual reweighting.

### Scheme L1 — Tighter centroid + asymmetric penalty (low complexity)

- Calibrate \(R\) at **q=0.5 or 0.7** of calib \(D^{\mathrm{real}}\), separate EMA from residual \(R_{\mathrm{res}}\).
- Penalty: \(\lambda_S\cdot\mathrm{relu}(D^{\mathrm{supp}}-R)^2 / (R+\varepsilon)\) (scale-invariant).
- Log violation; if violation < 1% for long window, raise λ or lower q (analysis only — not return tuning).

### Scheme L2 — Local covariance / Mahalanobis support (medium complexity)

- From neighbors’ \(z'\), estimate \(\hat\Sigma\) (diagonal or Ledoit-ish shrink).
- \(D_M=(\hat z_\pi-\mu)^\top(\hat\Sigma+\varepsilon I)^{-1}(\hat z_\pi-\mu)/d\).
- Calibrate \(R_M\) on real \(z'\) scores.
- Better geometry; risk: singular/ill-conditioned Σ in sparse batches.

### Scheme L3 (optional) — Residual reweighting v2 as separate Large-only arm

Keep loss-reweighting but increase distinguishability: higher γ, lower \(w_{\min}\), monitor ESS∈[0.5,0.9]. Still **not** candidate constraint.

**Recommendation:** implement **L1** for Combined gating; evaluate **L2** as secondary formal arm if L1 still inert.

### Anti-BC risk

Support must not force \(\hat z_\pi\to z'_{\mathrm{buf}}\) for the same \(a_{\mathrm{buf}}\). Prefer constraint relative to **local cloud**, with floor on exploration entropy; never add \(\|a_\pi-a_{\mathrm{buf}}\|\) in Large.

---

## D. Combined v2

### Principle

Same candidate \(\hat z_\pi=g(z,a_\pi)\). Small proposes improvement; Large gates/rejects unsafe proposals; **SAC remains primary**.

### Algorithm

1. Compute confidence gate \(c\) (Small v2). If batch gate fails → **Combined degenerates to pure SAC** (not to broken Small).
2. \(\mathcal L_{\mathrm{small}}\) as above (action and/or magnitude-aware latent).
3. Soft support: \(\mathcal L_{\mathrm{supp}}=\lambda_S\cdot\mathrm{mean}[c\cdot\mathrm{relu}(D^{\mathrm{supp}}-R)^2/(R+\varepsilon)]\)  
   — only penalize when guidance is active (`c`), so Large protects the same samples Small pushes.
4. Adaptive mix:

\[
\mathcal L=\mathcal L_{\mathrm{SAC}}+\mathbb{1}_{\mathrm{gate}}\big(\mathcal L_{\mathrm{small}}+\mathcal L_{\mathrm{supp}}\big)
\]

5. Optional gradient budget: if \(\|\nabla\mathcal L_{\mathrm{aux}}\| > \kappa\|\nabla\mathcal L_{\mathrm{SAC}}\|\) (same params, detach norms), scale aux by \(\kappa\|\nabla_{\mathrm{SAC}}\|/\|\nabla_{\mathrm{aux}}\|\).

### Why this avoids v1 Combined failure

- Gate prevents “always-on noise guidance.”
- Support calibrated tighter and **coupled to active guidance samples**.
- Explicit grad-norm coupling keeps SAC dominant.

---

## E. Innovation & related work (verified)

| Paper | Link | Supports |
|---|---|---|
| Haarnoja et al., Soft Actor-Critic, 2018 | https://arxiv.org/abs/1801.01290 | Soft value / entropy-consistent Advantage |
| Fujimoto et al., TD3 / clipped double Q, 2018 | https://arxiv.org/abs/1802.09477 | `min(Q1,Q2)` conservatism |
| Peng et al., AWR, 2019 | https://arxiv.org/abs/1910.00177 | Advantage-weighted regression toward actions |
| Nair et al., AWAC, 2020 | https://arxiv.org/abs/2006.09359 | Advantage-weighted actor with offline+online data |
| Schaul et al., Prioritized Experience Replay, 2015/16 | https://arxiv.org/abs/1511.05952 | Contrast: TD-error priority ≠ latent residual reweight |
| Kumar et al., CQL, 2020 | https://arxiv.org/abs/2006.04779 | Contrast: offline Q conservatism ≠ empirical latent support on \(\hat z_\pi\) |

**Honest novelty stance:**  
v2 is closer to **gated AWR/AWAC-style guidance + empirical latent-support regularizer on a frozen one-step predictor**, on top of A+C. That is a **composition with careful online gating**, not a fundamentally new RL paradigm. Publishable angle only if: (i) show unit-β latent kNN fails for identifiable reasons; (ii) gated magnitude-aware variant restores A+C-level return without destroying SAC; (iii) support term measurably activates and reduces OOD latent predictions. **Do not claim JEPA / true dynamics feasibility.**

Overlap risk: without latent predictor, Small v2 ≈ AWAC-lite; must justify predictor+support as more than decoration.

---

## F. Formal 1M experiment matrix (priority order)

All: HalfCheetah-v4, 1M, seed0, formal A+C base, new group `sched_ag_ldc_v2_1m`, **no overwrite** of prior runs. No short runs as substitutes.

| Pri | Name | Change | Control | Purpose |
|---:|---|---|---|---|
| 1 | `v2_small_gated_awr_seed0` | Small v2 action AWR + confidence gate; no support | A+C; old Small | Does gated Small stop destruction? |
| 2 | `v2_small_mag_latent_seed0` | Magnitude-aware latent β_i only (ablation) | Pri1 | Is latent term needed? |
| 3 | `v2_large_support_tight_seed0` | Support L1 alone (tight R); no Small | A+C; old Combined support | Can Large activate harmlessly? |
| 4 | `v2_large_reweight_stronger_seed0` | Residual reweight higher γ / lower w_min | A+C; old Large | Is reweight ever distinguishable? |
| 5 | `v2_combined_gated_seed0` | Combined v2 (only if Pri1 not catastrophic and Pri3 healthy) | Pri1, Pri3, A+C | Synergy test |
| 6 | Multi-seed later | seeds 1–2 on winners only | — | Variance |

**Order:** 1 → 3 → (2 if needed) → 5 → 4 optional → multi-seed.  
**Do not start Combined until Small v2 proves non-destructive.**

---

## G. Cursor code modification plan (after approval)

| File | Change | Purpose / risk |
|---|---|---|
| `ag_ldc.py` | Rewrite Small: gates, η EMA, action AWR; optional mag-latent; fix support score/calib; grad-norm helpers | Core; risk of BC collapse if gate weak |
| `agent.py` `_update_networks` | Wire new flags; log grad cosines via hook or second backward on detached graph copy | Overhead if naive double backward — use param-group finite hooks carefully |
| `update.py` | Optionally return per-term grads; keep `aux_loss_fn` | Low risk |
| `configs/agent/flashSAC.yaml` | New `ag_ldc_v2_*` flags default **false** | Must not alter A+C defaults |
| `scripts/run_ag_ldc_v2_1m.sh` + chain | New group dirs | Isolation |
| `tests/test_ag_ldc.py` | Tests: β_i→0 when A→0; gate off; no unit-β; support units | Regressions |
| Logging | `beta_i` quantiles, `gate_frac`, grad norms/cosines, `R_supp` vs `D_supp` | Required for claims |

**Do not** touch old LC backtrack paths; do not delete `sched_ag_ldc_1m` or `sched_ac_fixed_1m`.

---

## H. Risks & stop conditions

**Auto-weaken / disable aux when:**

- `gate_frac < ρ_min` for sustained window → aux already 0.
- `\|\nabla aux\|/\|\nabla SAC\| > κ` after scaling attempts still violate → disable aux.
- Entropy collapse vs A+C baseline band.
- NaN/Inf in A, z, losses.

**Stop the research direction if:**

- Gated Small still ≪ A+C by large margin across 1M seed0 **and** ablations show only “aux≡0 reproduces A+C.”
- Support never activates without destroying return.
- Method reduces to AWAC without needing predictor — then AG-LDC branding is unjustified.

**Success (directional, single seed):** Small v2 final within ~3–5% of A+C **or** clearly better sample efficiency with gated aux on; Combined improves on gated Small with measurable support violations >10% without collapse.
