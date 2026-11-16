# Predictor side-effect diagnosis (post-10k mech)

## Checked (code + unit tests)

| Item | Result |
|---|---|
| Pred optimizer params | Only `LatentDynamicsPredictor` weights |
| Target trunk | `requires_grad=False`; EMA copy, not shared storage with Actor |
| `update_latent_predictor` | `z`, `z_tgt` under `no_grad`; backward only into `g_φ` |
| `prediction_error` | Now fully `@torch.no_grad()` |
| Actor/Critic zero_grad / step order | Unchanged when flags off; constraint adds work around actor only |
| Replay / eval / update frequency | Unchanged |
| Adam not rewound on α&lt;1 | Still true; intentional MVP caveat |

## CPU bit-identity

After 30 updates on CPU, **Actor and Critic state_dicts matched base vs pred-only** (`maxdiff=0`) even before the reorder. So there is **no** silent weight write from the predictor path on CPU.

## Why 10k GPU pred-only still lagged base

Leading **hypothesis** (not fully proven on GPU): extra CUDA work **before** `update_actor` (encode + pred Adam) can change subsequent Adam numerics under non-deterministic CUDA, even when the Python control flow intends identical updates.

**Fix applied:** pred-only now:
1. Before actor: **snapshot only** (no encode / pred train).
2. After actor+critic+target: restore briefly to read `e_old`, restore Adam step, then train predictor + EMA + logs.

Constraint mode still needs encode + pred train before actor (to get `e_old` for backtrack).

## Constraint path

α&lt;1 **does** rewrite Actor params via `copy_`. Adam moments stay at the full-step state — can make the next step inconsistent with the scaled weights. Not changed this round.

## Distinguishing “trigger” vs “better policy”

10k: constraint triggered ~30% but return collapsed — **trigger ≠ improvement**.
