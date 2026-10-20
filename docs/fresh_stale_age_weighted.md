# Fresh–Stale Mixing + Age-Weighted Sampling

HalfCheetah-v4, seed 0, 1M steps:

| Method | Final `avg_return` |
|---|---:|
| Baseline FlashSAC | 14653 |
| Fresh–Stale Mixing only (`fresh_ratio=0.3`, `window=10k`) | 15111 |
| Fresh–Stale + Age-Weighted (`β=1.0`) | 15198 |
| **Fresh–Stale + Age-Weighted (`β=0.2`)** | **15258** |

Default in this repo: **A+C with `age_decay_beta=0.2`**.

## What the name means

- **Fresh–Stale Mixing**：每个 batch 按比例从“新经验 / 旧经验”两个年龄池抽样。
- **Age-Weighted Sampling**：在池内再按样本年龄做指数衰减加权（不改 SAC loss）。
  - \(u=\min(\mathrm{age}/\mathrm{age\_scale},1)\)，\(q=e^{-\beta u}\)
  - 更小的 β 表示年龄偏置更温和。

## Reproduce

```bash
# Fresh–Stale + Age-Weighted β=0.2（默认 / 当前最佳单 seed）
bash scripts/run_fresh_stale_age_weighted.sh

# 仅 Fresh–Stale Mixing
bash scripts/run_fresh_stale_age_weighted.sh fresh_stale
```

`configs/agent/flashSAC.yaml` 默认即为 Fresh–Stale + Age-Weighted（`β=0.2`）。
