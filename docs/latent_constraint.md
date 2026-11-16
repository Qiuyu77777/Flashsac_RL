# JEPA-inspired latent constraint (MVP) — design notes

## Gap analysis (current FlashSAC)

| Needed | Present? |
|---|---|
| State encoder \(z=f(s)\) | No dedicated module. Best proxy: **Actor trunk** after `post_norm` (obs-only). Critic trunk needs `(s,a)` — not pure \(f(s)\). |
| JEPA predictor \(g(z,a)\) | **No**. Names `predictor` are policy / Q heads only. |
| Target encoder | Only **EMA target critic** (obs+action). Unusable as \(f_{\bar\theta}(s)\). |

Therefore this MVP **adds a tiny dynamics head** and an **EMA copy of the actor trunk**. It does **not** replace Actor/Critic losses.

## Definitions used

- \(z_t = \mathrm{Actor.encode}(s_t)\) (online trunk, no policy head)
- \(\hat z_{t+1} = g_\phi(z_t, a_t)\) (new MLP predictor)
- \(z^{\mathrm{tgt}}_{t+1} = \mathrm{sg}(\mathrm{EMA\_encode}(s_{t+1}))\)
- \(e = \frac{1}{d}\|\hat z - z^{\mathrm{tgt}}\|_2^2\)

Constraint object: **Actor parameters only** (candidate Adam step). Critic / temperature unchanged.

## Adaptive step (retain direction)

1. Snapshot actor params \(\psi\).
2. Run the **original** `update_actor` (same SAC loss).
3. Measure \(\Delta e = e_{\mathrm{new}}-e_{\mathrm{old}}\) on a monitor subset of the batch.
4. If \(\Delta e \le \rho_{\mathrm{out}}\): keep full step (\(\alpha=1\)).
5. Else try \(\alpha \in \{0.5,0.25,0.125,0\}\) by setting \(\psi \leftarrow \psi_{\mathrm{old}}+\alpha(\psi_{\mathrm{new}}-\psi_{\mathrm{old}})\).
6. If no \(\alpha\) works: restore \(\psi_{\mathrm{old}}\) (\(\alpha=0\)).

### Optimizer-state caveat (MVP)

Adam momentum / second moments still correspond to the **full** tentative step. Interpolating parameters does **not** rewind Adam state. This is documented and logged; a future version may use `optimizer.state` snapshots if needed.

## Collapse monitor

Log per-batch mean variance of \(z\) (`latent/z_var`). Falling prediction error **with** collapsing `z_var` is a warning, not a success.

## Cost

Per actor update (period default 2): +1 forward for \(e_{\mathrm{old}}\) (encode×2 + pred), +1 after step, and up to ~4 more if backtracking. Plus a cheap predictor MSE step. Critic path unchanged.

## Thresholds

\(\rho_{\mathrm{out}}\) is a **tunable** hyperparameter (default placeholder). Must be set via short ablations / running stats — not claimed theoretically optimal.

## Sampling

Keep **A+C with \(\beta=0.2\)** as the base sampling config for experiments.

## Implementation map (MVP)

| Piece | Location |
|---|---|
| \(z=f(s)\) | `FlashSACActor.encode` in `network.py` |
| \(g_\phi\) | `LatentDynamicsPredictor` in `latent_constraint.py` |
| EMA target trunk | `FlashSACActorTrunk` + `ema_update_actor_trunk` |
| Backtrack \(\alpha\) | `backtrack_actor_params` after `update_actor` in `_update_networks` |
| Predictor-only control | `enable_latent_predictor=true`, `enable_latent_constraint=false` |
| RNG isolation | `isolated_torch_rng` at latent module init |
| Config | `flashSAC.yaml` / `FlashSACConfig` (both flags default **false**) |
| Diagnosis | `docs/latent_constraint_diagnosis.md` |
| Tests | `tests/test_latent_constraint.py` |

```bash
agent.enable_latent_predictor=true   # control: g_φ only
agent.enable_latent_constraint=true agent.latent_rho_out=2e-5
```

Logged keys: `latent/pred_loss`, `latent/e_old`, `latent/e_full`, `latent/e_new`, `latent/delta_e`, `latent/delta_e_full`, `latent/delta_e_full_pos`, `latent/alpha`, `latent/constraint_triggered`, `latent/update_skipped`, `latent/param_delta_norm`, `latent/param_delta_norm_applied`, `latent/overhead_ms`, `latent/z_var`, `latent/constraint_apply`.

**Not claimed:** that \(\Delta e\) control guarantees stable rollouts or higher return. It is a stability *proxy* for experiments.
