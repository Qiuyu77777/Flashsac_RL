# FlashSAC 实验大汇总（有用结果）

环境统一（除非另行注明）：**HalfCheetah-v4** · FlashSAC · `avg_return`（eval）· buffer 多在 CPU。  
数据截止：2026-10-29。原始抽取：`runs/experiments_grand_summary_data.json`；正式矩阵报告：`runs/sched_ac_fixed_1m/_reports/latest.md`。

---

## 0. 一句话结论

| 优先级 | 结论 |
|---|---|
| **主结论** | 正式 **3×3（Baseline / A-only / A+C β=0.2，seeds 0–2，1M，无 latent）已跑完**。3-seed 均值：A **+1.4%**、A+C **+1.8%** vs Baseline；**A+C 方差大**（seed1 反例）。 |
| **β 选择** | 单 seed 1M 扫描里 **β=0.2 最好（15258）**，故正式矩阵锁 β=0.2。 |
| **Delay ≠ Fixed** | Delayed-A+C（100k 后才开 C）seed0≈14973，弱于 fixed seed0 的 15324；不能混谈。 |
| **Latent** | 短程有信号但不稳；**正式矩阵刻意关掉 latent**。 |
| **100k** | 短程排序噪声极大，**不能**替代 1M 结论。 |

---

## 1. 正式主结果：A / A+C fixed β=0.2 · 3 seeds · 1M（无 latent）

协议：`sched_ac_fixed_1m`（seed0 的 Baseline/A 复用自 `sched_ac_delay_1m`）。  
A = fresh/stale mixing；C = age-weighted sampling，**β=0.2，全程开启**。

| arm | seed0 | seed1 | seed2 | mean ± std |
|---|---:|---:|---:|---:|
| Baseline | 14829 | 14212 | 14777 | **14606 ± 342** |
| A-only | 14705 | 14932 | 14813 | **14817 ± 114** |
| A+C β=0.2 | **15324** | 14184 | **15118** | **14875 ± 607** |

### 相对增益

| seed | A−B | AC−B | AC−A |
|---:|---:|---:|---:|
| 0 | −0.8% | **+3.3%** | **+4.2%** |
| 1 | **+5.1%** | −0.2% | −5.0% |
| 2 | +0.3% | **+2.3%** | **+2.1%** |
| **3-seed mean** | **+1.44%** | **+1.84%** | **+0.39%** |

解读：A-only 最稳；A+C 均值略高于 A，但 **seed-dependent**（0/2 好，1 差）。不宜用单 seed 宣传。

---

## 2. β 扫描（引导选 β=0.2）

### 2.1 早期单 seed 1M（`runs/sched`，文档亦载）

| 方法 | Final |
|---|---:|
| Baseline | 14653 |
| A-only (fresh/stale) | 15111 |
| A+C β=0（池内均匀） | 14434 |
| A+C β=0.5 | 13028 |
| A+C β=1.0 | 15198 |

### 2.2 正式 β rank · seed0 · 1M（`sched_beta_rank1m`）

按 final 降序：

| rank | β | Final |
|---:|---:|---:|
| 1 | **0.20** | **15258** |
| 2 | 0.80 | 15128 |
| 3 | 0.60 | 15045 |
| 4 | 1.60 | 14955 |
| 5 | 2.00 | 14950 |
| 6 | 0.40 | 14862 |
| 7 | 1.80 | 14843 |
| 8 | 6.00 | 14801 |
| 9 | 5.00 | 14779 |
| 10 | 1.20 | 14725 |
| 11 | 4.00 | 14682 |
| 12 | 1.40 | 14600 |
| 13 | 7.00 | 14452 |
| 14 | 10.0 | 14105 |
| 15 | 9.00 | 14014 |
| 16 | 3.00 | 14013 |
| 17 | 8.00 | 13776 |

→ **选 β=0.2 做 3-seed 正式矩阵。**（单 seed，仍有噪声。）

### 2.3 β=0.75 三 seed 1M（`sched_beta_full`，仅有的完整 β 多 seed）

| seed | β=0.75 Final |
|---:|---:|
| 0 | 15168 |
| 1000 | 15004 |
| 2000 | 14355 |
| **mean** | **14842** |

与正式矩阵的 A+C β=0.2 均值（14875）接近；**不能**直接横向比（种子集合不同）。

### 2.4 短程筛 β（仅供参考，不可当真）

- `sched_beta_screen` @100k seed0：β0.75(8601) > β1.25(7439) > β1.0(6725) > A(6358)  
- `sched_beta_grid` @100k：峰值约 β1.40(9910)、β0.40(9646)；**与 1M 排序不一致** → 短程不可靠。

---

## 3. Delayed A+C（≠ fixed）

`sched_ac_delay_1m`：先跑一段时间再开 C（after 100k）。

| | seed0 (1M) | seed1 |
|---|---:|---|
| Baseline | 14829 | （中断未完；正式矩阵另跑 14212） |
| A-only | 14705 | （缺 TB / 未进正式复用路径） |
| Delayed A+C | **14973** | 未完成 |

机制短跑 `sched_ac_delay_mech_120k`：120k 终点 ≈8159（仅机制验证）。

**Delayed seed0 (+144 vs B) ≪ Fixed seed0 (+494 vs B)** → 必须分开报告。

---

## 4. 100k 三 seed 预实验（`sched_ac_seeds_100k`）

| arm | s0 | s1 | s2 | mean |
|---|---:|---:|---:|---:|
| Baseline | 9211 | 10188 | 9309 | **9569** |
| A-only | 7972 | 8952 | 8250 | **8391** |
| A+C β=0.2 | 8408 | 9949 | 7261 | **8539** |

100k 时 Baseline 反而最高 → **早期噪声**；与 1M 正式结论相反，说明必须跑满 1M。

---

## 5. Latent / constraint（非正式矩阵）

正式 3×3 **关闭** latent predictor & constraint。下列为探索：

### 5.1 100k × 3 seeds（`sched_latent_100k_seeds`）

| | s0 | s1 | s2 | mean |
|---|---:|---:|---:|---:|
| base | 10432 | 8899 | 7993 | **9107** |
| constraint ρ=5e-5 | 9738 | 8742 | 9148 | **9209** |

均值几乎打平；seed0 base 更好。

### 5.2 其它短程

| Run | Steps | Final |
|---|---:|---:|
| latent_100k ac β0.2 | 100k | 7957 |
| latent_100k constraint ρ5e-5 | 100k | 9552 |
| screen ac β0.2（无/弱 latent） | 100k | 9436 |
| screen + latent ρ0.01/0.05/0.2 | 100k | 7739 / 7177 / 7818 |
| 50k pred_only / ac / ρ2e-5 / ρ5e-5 | 50k | 5995 / 6026 / 5952 / **7060** |

→ Latent 未进入正式主线；若续做需独立 1M 多 seed。

---

## 6. 其它 / 负结果（可忽略或当对照）

| Run | 说明 |
|---|---|
| `sched/chunk` | Final ≈ −189 @1M（失败/无关配置） |
| `sched_ab/ab_E2_AB` | Final ≈ −356 @1M（失败） |
| `sched_beta_10k` | 仅 6k 步，无信息量 |

---

## 7. 实验时间线（逻辑顺序）

1. 单 seed 1M：Baseline / A / β∈{0,0.5,1} → 见 A+C 潜力与 β 敏感。  
2. β screen / grid @100k → 噪声大。  
3. β rank @1M seed0 → **β=0.2 夺冠**。  
4. β=0.75 三 seed 1M（部分）。  
5. Delay 机制与 delay 1M（部分 seed）。  
6. 100k 三 seed A/AC 预实验。  
7. Latent 短程探索 → **决定正式矩阵关 latent**。  
8. **正式 3×3 fixed β=0.2 · 1M · 3 seeds**（本汇总主表）→ 完成。

---

## 8. 写论文 / 汇报时建议怎么用

**可以强调**
- 完整 3-seed 1M 矩阵（表 §1），报告 mean±std 与逐 seed。  
- A-only 稳定小幅增益；A+C 均值略高但不稳。  
- β=0.2 由 1M 单 seed 扫描选出，并做了 3-seed 验证。

**必须交代**
- A+C seed1 明显差；效应 **seed-dependent**。  
- Delayed ≠ Fixed。  
- 100k / latent 短程 **不作主证据**。  
- 共卡训练可能拉长 wall time，但不改变协议超参。

**不建议**
- 只用 seed0 的 +3.3% 当主卖点。  
- 把 historic β=1.0（15198）与正式矩阵混为一个「A+C」数字。

---

## 9. 关键路径

| 内容 | 路径 |
|---|---|
| 正式矩阵报告 | `runs/sched_ac_fixed_1m/_reports/latest.md` |
| 本汇总数据 JSON | `runs/experiments_grand_summary_data.json` |
| A/C 方法说明 | `docs/fresh_stale_age_weighted.md` |
| β screen / full 计划 | `docs/experiments_beta_screen.md`, `docs/experiments_beta_full_1m.md` |
| 正式矩阵 runs | `runs/sched_ac_fixed_1m/` |
| β rank runs | `runs/sched_beta_rank1m/` |
