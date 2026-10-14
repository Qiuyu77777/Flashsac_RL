# Fresh–Stale Mixing + Age-Weighted Sampling

HalfCheetah-v4, seed 0, 1M steps:

| Method | Final `avg_return` |
|---|---:|
| Baseline FlashSAC | 14653 |
| Fresh–Stale Mixing only (`fresh_ratio=0.3`, `window=10k`) | 15111 |
| Fresh–Stale + Age-Weighted Sampling (`β=1`) | **15198** |

## What the name means

- **Fresh–Stale Mixing**：每个 batch 按比例从“新经验 / 旧经验”两个年龄池抽样。
- **Age-Weighted Sampling**：在池内再按样本年龄做指数衰减加权（不改 SAC loss）。

本仓库只包含上述方案；未包含效果差的时间块调度等消融。

## Reproduce

```bash
# Fresh–Stale + Age-Weighted (β=1) — 默认配置
bash scripts/run_fresh_stale_age_weighted.sh

# 仅 Fresh–Stale Mixing
bash scripts/run_fresh_stale_age_weighted.sh fresh_stale
```

`configs/agent/flashSAC.yaml` 默认即为 Fresh–Stale + Age-Weighted（`β=1`）。
