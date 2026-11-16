# AG-LDC v2 Implementation Report

**Status:** code / config / tests complete. **No training was started.**  
Awaiting user confirmation before any 1M run.

---

## A. 修改文件清单

| File | Change |
|---|---|
| `flash_rl/agents/flashSAC/layer.py` | Added `NormalTanhPolicy.log_prob_of_tanh_action` (atanh + Jacobian, matches `forward`) |
| `flash_rl/agents/flashSAC/network.py` | Added `FlashSACActor.log_prob_of_tanh_action` for AWR |
| `flash_rl/agents/flashSAC/ag_ldc_v2.py` | **New:** Small gated AWR, Large L1 support, Combined gate, EMA stats, grad diagnostics |
| `flash_rl/agents/flashSAC/update.py` | Keep SAC loss separate; accept 3-tuple aux `(loss, info, components)`; optional low-freq grad diag |
| `flash_rl/agents/flashSAC/agent.py` | v2 config fields (all default `False`); module/state init; wiring in `_update_networks`; save/load |
| `configs/agent/flashSAC.yaml` | v2 keys appended, all `false` / conservative defaults; A+C & v1 untouched |
| `tests/test_ag_ldc_v2.py` | **New:** unit/grad/detach/gate/compat tests (no training) |
| `scripts/run_ag_ldc_v2_1m.sh` | **New:** isolated group `sched_ag_ldc_v2_1m` (not executed) |
| `scripts/verify_ag_ldc_v2_preflight.py` | Import/config/path checks |
| `scripts/verify_ag_ldc_v2_ac_compat.py` | Arms-off aux ≡ 0; defaults off |
| `docs/ag_ldc_v2_design.md` | Status → implemented |
| `docs/ag_ldc_v2_impl_report.md` | This report |

**Unchanged (preserved):** `ag_ldc.py` v1, old LC backtrack, A+C defaults, existing run dirs under `sched_ag_ldc_1m` / `sched_ac_fixed_1m`.

---

## B. Small v2 实现

### Formula (chosen primary)

Soft Advantage (entropy-consistent, double-Q min, categorical expectation via existing critic):

\[
A(s,a_{\mathrm{buf}})=Q_{\min}(s,a_{\mathrm{buf}})-V_{\mathrm{soft}}(s),\quad
V_{\mathrm{soft}}=\mathbb{E}_{a\sim\pi}[Q_{\min}-\alpha\log\pi]
\]

Confidence gate (sample + batch):

\[
c_i=\mathbf{1}[A_i>\tau_A\eta_A]\cdot\mathbf{1}[\delta Q_i<\tau_Q\eta_{\delta Q}],\quad
\eta_A=\mathrm{EMA}(\mathrm{MAD}(A))
\]

If \(\mathrm{mean}(c)<\rho_{\min}\): \(L_{\mathrm{small}}=0\) (no graph).

AWR weights:

\[
w_i=\exp\!\Big(\mathrm{clip}\big(\max(A_i,0)/(\eta_A T+\varepsilon),\,0,\,c_{\mathrm{clip}}\big)\Big)\,c_i
\]

optional mean-normalize over confident samples; hard max `awr_max_weight`.

**Primary loss (log-π, not MSE):**

\[
L_{\mathrm{small}}=-\lambda_A\frac{\sum_i c_i w_i\log\pi(a_{\mathrm{buf},i}|s_i)}{\sum_i c_i w_i+\varepsilon}
\]

MSE action regression is documented as a future ablation only (not stacked).

### Code locations

- Advantage / gate / weights: `ag_ldc_v2.py` — `soft_advantage_v2`, `confidence_gate`, `awr_weights`
- Loss: `compute_actor_aux_loss_v2` (`enable_small`)
- log-π API: `layer.NormalTanhPolicy.log_prob_of_tanh_action`, `network.FlashSACActor.log_prob_of_tanh_action`

### Gradient path

- \(A,c,w\) computed under `torch.no_grad` / `.detach()` on weights.
- Gradients only through \(\log\pi(a_{\mathrm{buf}}|s)\) → Actor trunk+head.
- Critic / temperature / buffer actions: no aux grads.
- Gate closed → `loss` is a constant zero tensor (`grad_fn is None`).

### Note on v1 soft_advantage

v1 used softplus+mean-normalize weights for latent direction; **v2 does not reuse that weighting** for AWR. Raw \(A=Q_{\min}-V_{\mathrm{soft}}\) matches the design definition. MC \(V_{\mathrm{soft}}\) uses the same \(\alpha\log\pi\) convention as SAC.

### Optional latent ablation (default off)

`enable_ag_ldc_v2_latent_ablation`: magnitude-aware \(\beta_i=\beta_{\max}\mathrm{clip}(A^+/\eta,0,1)\,c_i\) toward local next-mean direction (no fixed unit-β). Independent of default Small AWR arm.

---

## C. Large L1 实现

### Distances (same units \(\|\cdot\|^2/d\))

- **D_mean:** \(\|\hat z_\pi-\mu_{\mathrm{kNN}}\|^2/d\) (centroid; used for penalty by default)
- **D_min:** \(\min_i\|\hat z_\pi-z'_i\|^2/d\)
- Neighbor distance quantiles logged (`D_nbr_p50/p90`)

Penalty uses `ag_ldc_v2_support_distance_mode` ∈ `{mean,min}` (default **mean**).

### Threshold

- Calibrate \(R_{\mathrm{supp}}\) = EMA of quantile `support_quantile` (default **0.6**) of real \(D(z',\mu)\) on monitor batch, winsorized to [p05,p95] before update, then clamped to `[support_radius_min, support_radius_max]`.

### Penalty

\[
L_{\mathrm{supp}}=\lambda_S\,\mathbb{E}\Big[\frac{\mathrm{ReLU}(D-R)^2}{R+\varepsilon}\Big]
\]

Combined: expectation replaced by confident-sample weighted mean; if Small gate fails and `gate_support_with_small`, \(L_{\mathrm{supp}}=0\).

### Gradient path

- \(\hat z_\pi=g_{\bar\phi}(z,a_\pi)\) via `frozen_predict` (φ detached).
- Neighbors / μ / \(z\) references detached.
- Grads → \(a_\pi\) → Actor only. Critic untouched.

**Limitation (logged):** centroid \(D_{\mathrm{mean}}\) can understate distance on multimodal neighbor clouds; \(D_{\min}\) is logged for diagnosis; switch mode via config for ablation.

---

## D. Combined v2 实现

Flags: `enable_ag_ldc_v2_combined=true` ⇒ Small + Large with `gate_support_with_small=True` (unless `ag_ldc_v2_large_independent_of_gate=true`).

\[
L_{\mathrm{total}}=L_{\mathrm{SAC}}+\mathbf{1}_{\mathrm{gate}}(L_{\mathrm{small}}+L_{\mathrm{supp}})
\]

- Gate fail → both aux terms zero → pure SAC for that update.
- Large-only (`enable_ag_ldc_v2_large_l1`) runs support **without** Small gate.
- v1 and v2 mutually exclusive at runtime (`RuntimeError` if both on).
- Small-only AWR does **not** construct predictor (avoids CUDA RNG side effects).

Grad diagnostics every `ag_ldc_v2_grad_diag_period` actor updates (default 50): SAC/Small/Large norms, cosines, aux/SAC ratio. **No dynamic projection / rollback** in v2.1.

---

## E. 新增配置

All default **off** or conservative. Prefix `ag_ldc_v2_` / `enable_ag_ldc_v2_*`.

| Param | Default | Meaning |
|---|---:|---|
| `enable_ag_ldc_v2_small` | false | Gated AWR Small |
| `enable_ag_ldc_v2_large_l1` | false | Support L1 alone |
| `enable_ag_ldc_v2_combined` | false | Small+Large gated |
| `enable_ag_ldc_v2_latent_ablation` | false | Mag-aware latent term |
| `ag_ldc_v2_large_independent_of_gate` | false | Combined: Large ignores Small gate |
| `ag_ldc_v2_warmup_env_steps` | 20000 | Aux off before this env step |
| `ag_ldc_v2_lambda_a` | 0.1 | Small weight |
| `ag_ldc_v2_lambda_s` | 0.1 | Support weight |
| `ag_ldc_v2_lambda_lat` | 0.1 | Latent ablation weight |
| `ag_ldc_v2_beta_max` | 0.5 | Latent ablation β max |
| `ag_ldc_v2_confidence_gate_enabled` | true | Hard gate |
| `ag_ldc_v2_adv_confidence_threshold` | 1.0 | \(\tau_A\) in MAD units |
| `ag_ldc_v2_q_disagreement_threshold` | 2.0 | \(\tau_Q\) vs median-\(\delta Q\) EMA |
| `ag_ldc_v2_min_valid_fraction` | 0.05 | Batch gate \(\rho_{\min}\) |
| `ag_ldc_v2_adv_scale_ema_decay` | 0.01 | EMA for MAD / δQ |
| `ag_ldc_v2_awr_temperature` | 1.0 | \(T\) in AWR exponent |
| `ag_ldc_v2_awr_weight_clip` | 3.0 | Clip inside exp (max≈20) |
| `ag_ldc_v2_awr_max_weight` | 20.0 | Hard weight cap |
| `ag_ldc_v2_awr_normalize_weights` | true | Mean-norm over \(c=1\) |
| `ag_ldc_v2_support_quantile` | 0.6 | Tighter than v1 q=0.9 |
| `ag_ldc_v2_support_radius_{min,max}` | 1e-6 / 10 | Clamp \(R\) |
| `ag_ldc_v2_support_distance_mode` | mean | `mean` or `min` |
| `ag_ldc_v2_grad_diag_period` | 50 | Grad cosines every N actor updates |

**Why these AWR defaults:** HalfCheetah soft-A scale is O(1)–O(10) after warmup; MAD-normalized \(A/\eta\) with clip 3 keeps \(\exp(\cdot)\le e^3\approx 20\), avoiding single-sample domination while still allowing strong positives. \(\tau_A=1\) requires Advantage above noise MAD; \(\rho_{\min}=5\%\) closes batch on sparse confidence.

---

## F. 日志说明

Namespace `ag_ldc_v2/*`:

**Small:** `A_mean/std/median`, `A_pos_frac`, `adv_robust_scale`, `Q_disagreement_*`, `confidence_valid_fraction`, `gate_batch_ok`, `gate_activation_rate`, `awr_w_*`, `awr_ESS`, `L_small`, `small_active`, `logp_buf_mean`, `grad_norm_small`.

**Large:** `D_mean`, `D_min`, `D_nbr_p50/p90`, `R_supp`, `support_violation_rate`, `L_supp`, `support_active`, `grad_norm_large`.

**Combined / budget:** `grad_norm_sac`, `grad_cos_small_sac`, `grad_cos_large_sac`, `grad_cos_small_large`, `grad_ratio_aux_sac`, `L_aux`, `overhead_ms`, `warmup_active`.

**Perf:** `overhead_ms` for aux; env steps/s and GPU util remain in existing train/logger (not reimplemented).

---

## G. 测试报告

Executed with `/data/jhy2/FlashSAC/.venv/bin/python` (no env rollouts, no 1M/short training).

| # | Check | Result |
|---|---|---|
| 1 | Import / syntax | PASS (`preflight`) |
| 2 | Config parse / defaults off | PASS (`preflight` + `test_flashsac_config_v2_defaults_off`) |
| 3 | Unit tests `tests/test_ag_ldc_v2.py` | **14 passed** |
| 4 | Advantage numerical | PASS `test_soft_advantage_definition` |
| 5 | AWR weight stability / clip | PASS `test_awr_weights_stability_and_clip` |
| 6 | Confidence gate switch | PASS `test_confidence_gate_closes_on_weak_adv` |
| 7 | Gate off → Small grad zero | PASS `test_gate_off_small_loss_zero_and_no_grad` |
| 8 | Support D_mean / D_min | PASS `test_support_distances_mean_vs_min` |
| 9 | Reference latent detach | PASS `test_reference_latent_detach_no_grad_into_neighbors` |
| 10 | Actor candidate grad (log-π / a_π) | PASS log_prob + detach tests |
| 11 | Combined gate zeros both | PASS `test_combined_gate_zeros_both_when_closed` |
| 12 | NaN/Inf advantage guard | PASS `test_nan_inf_guard_in_advantage` |
| 13 | v2 off / arms off ≡ 0 aux | PASS `verify_ag_ldc_v2_ac_compat.py` |
| 14 | Output group naming | PASS script uses `sched_ag_ldc_v2_1m` |
| — | v1 regression `tests/test_ag_ldc.py` | **8 passed** |

**Not executed (forbidden this round):** any env interaction, gradient training loop, 10k/100k/1M runs, background train.

---

## H. A+C 兼容性

1. All `enable_ag_ldc_v2_*` default **False** in `FlashSACConfig` and `flashSAC.yaml`.
2. `ag_ldc_v2_enabled(cfg)` is False under defaults → no v2 modules, no aux_fn_v2.
3. `update_actor` with `aux_loss_fn=None` is the same SAC path; `actor_loss_sac` refactor does not change formula when aux absent.
4. Arms-off `compute_actor_aux_loss_v2` returns exact 0.
5. v1 AG-LDC and old LC paths unchanged; co-enable with v2 raises `RuntimeError`.
6. Existing A+C / v1 run directories not written by the new script group name.

---

## I. 尚存风险

1. **AWR ≈ online AWAC-lite:** may still BC toward mediocre buffer actions if gate is too loose; monitor `gate_activation_rate` and entropy vs A+C.
2. **Centroid support** can be weak on multimodal kNN clouds; may still under-fire — use `D_min` mode ablation if needed.
3. **Grad diagnostics** cost extra autograd every N steps; keep period ≥50.
4. **Predictor training** on Large/Combined still runs before actor (like v1); Small-only avoids this.
5. **Single-seed fragility** unchanged; 1M matrix is seed0 first.
6. GPU util % not newly instrumented (rely on existing train metrics if present).

---

## J. 下一轮 1M 实验矩阵（勿启动）

Group: `sched_ag_ldc_v2_1m` via `scripts/run_ag_ldc_v2_1m.sh`.  
Base: HalfCheetah-v4, 1M, seed0, batch 512, eval 50, formal A+C.

| Order | Arm | Command (after approval) |
|---:|---|---|
| 1 | Small gated AWR | `bash scripts/run_ag_ldc_v2_1m.sh small 0 1000000` |
| 2 | Large L1 support | `bash scripts/run_ag_ldc_v2_1m.sh large_l1 0 1000000` |
| 3 | Latent mag ablation (if Small ok) | `bash scripts/run_ag_ldc_v2_1m.sh latent_ablation 0 1000000` |
| 4 | Combined (only if 1 not catastrophic & 2 healthy) | `bash scripts/run_ag_ldc_v2_1m.sh combined 0 1000000` |

**Stop:** waiting for user review/confirmation. Do not train until approved.
