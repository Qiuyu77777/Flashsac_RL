# Latent constraint 实验结果纪要（证据整理）

> 本文只根据仓库内**已有**日志、配置、脚本与代码整理；**未**修改算法、**未**启动新训练。  
> 评估标量名为 TensorBoard 中的 `avg_return`（50 episodes，除非另注）。  
> 表述约定：单 seed 结果 ≠ 多 seed 结论；机制触发 ≠ 回报提升。

---

## 1. 研究假设

在 **不替换** FlashSAC Actor/Critic 原始 loss 的前提下，引入 JEPA 启发的隐空间动力学预测器 \(g_\phi(z,a)\) 与 EMA 状态 trunk，用一次 Actor 更新造成的预测误差增量

\[
\Delta e = e(\psi+\Delta\psi)-e(\psi)
\]

作为稳定性代理：当 \(\Delta e>\rho_{\mathrm{out}}\) 时，沿原更新方向缩小步长 \(\alpha\in[0,1]\)（必要时 \(\alpha=0\)），希望限制过大的隐空间预测偏离，同时尽量保留原优化方向。

**不作的主张：** \(\Delta e\) 约束能保证 rollout 合理，或必然提高回报。

实现入口：`flash_rl/agents/flashSAC/latent_constraint.py`，接线：`agent.py` 中 `_update_networks`。设计说明见 `docs/latent_constraint.md`。

---

## 2. 共用实验设定（各阶段脚本覆盖）

除非表中另写，各 latent 实验均：

| 项 | 值（有 TB/脚本依据） |
|---|---|
| 环境 | HalfCheetah-v4（MuJoCo） |
| 采样 | A+C：fresh–stale + age-weighted，`age_decay_beta=0.2` |
| `sample_batch_size` | 512 |
| `use_amp` / `use_compile` | false |
| `updates_per_interaction_step` | 1 |
| `agent_load_path` / `buffer_load_path` | null（无自动 resume） |
| 启动脚本族 | `scripts/run_latent_*.sh` |

**播种路径（代码）：** `train.py` 中 `random` / `numpy` / `torch` / `cuda.manual_seed_all(cfg.seed)`；同时开启 `cudnn.benchmark` 与 TF32 → GPU 运行间可不完全确定。

---

## 3. 实验阶段与结果

### 3.1 早期尺度问题：`sched_latent_screen`（100k，seed=0）

**说明：** 用户提纲中的「10k 初筛 + ρ 尺度不匹配、几乎未触发」与磁盘证据的对应关系是：  
**「未触发」主要来自本组 100k 筛选（ρ∈{0.01, 0.05, 0.2}）**；同日另有 `sched_latent_mech` 的 **10k** 机制检查（见 §3.2），在 ρ=`2e-5` 下**会触发**。二者不要混为同一次 run。

| 配置 | 最终 `avg_return` | 窗口均触发率 |
|---|---:|---:|
| Base（无 latent） | 9436 | N/A（无 latent 标量） |
| ρ=`0.01` | 7739 | ≈0 |
| ρ=`0.05` | 7177 | ≈0 |
| ρ=`0.2` | 7819 | ≈0 |

- 日志：`runs/sched_latent_screen/`  
- 模型：`models/sched_latent_screen/`  
- 依据：TB 中 `latent/delta_e_full` 窗口均值量级约 \(10^{-5}\)，远小于 ρ∈{0.01,0.05,0.2} → α≡1。  
- 同期还存在 RNG/路径副作用问题，后经 `isolated_torch_rng` 与 pred-only 路径调整（见 `docs/latent_constraint_diagnosis.md`、`docs/latent_pred_side_effect.md`）。

### 3.2 机制短程：`sched_latent_mech`（10k，seed=0）

| 配置 | 最终 `avg_return`（约） | 机制备注 |
|---|---:|---|
| Base | 1261 | — |
| Pred-only | 867 | 触发率 0（`apply=0`） |
| Constraint ρ=`2e-5` | 106 | 触发约 30%，α≈0.82 |

- 日志：`runs/sched_latent_mech/`  
- 评估：`num_eval_episodes=20`，`buffer_min_length=5000`（与后续 50k/100k 的 50 eps / min_length=10000 **不同**）。  
- 用途：验证约束可触发与路径副作用，**不**作为性能结论。

### 3.3 筛选：`sched_latent_50k`（50k，seed=0）

评估：50 episodes；eval 每 5k steps。

| 配置 | 最终 `avg_return` |
|---|---:|
| Base | 6026 |
| Pred-only | 5995 |
| Constraint ρ=`5e-5` | **7060** |
| Constraint ρ=`2e-5` | 5952 |

- 日志：`runs/sched_latent_50k/`  
- Checkpoint：`models/sched_latent_50k/*/HalfCheetah-v4/seed0-*/step50000`  
- **单 seed：** ρ=`5e-5` 高于 base；ρ=`2e-5` 无明显收益。  
- **不可外推：** 仅 seed=0，未做统计检验。

### 3.4 单次 100k 确认：`sched_latent_100k`（seed=0）

取**较晚**一次完整时间戳（同 exp 下曾出现重复 run）：

| 配置 | 最终 `avg_return` | 事件目录 |
|---|---:|---|
| Base | 7957 | `.../s100k_ac_beta02_seed0/HalfCheetah-v4_seed0_1020_204422` |
| Constraint ρ=`5e-5` | 9552 | `.../s100k_constraint_rho5e-5_seed0/HalfCheetah-v4_seed0_1020_210854` |

- **单 seed 正向结果。**  
- 同目录另有更早时间戳 run（`…191630` / `…200119`）→ 引用时需固定时间戳。  
- **代码版本：** 本组 **无** `_launch_meta/run_meta.txt` → git dirty/hash **待核实**。

### 3.5 多 seed 确认：`sched_latent_100k_seeds`（100k，seeds 0/1/2）

脚本：`scripts/run_latent_100k_seeds.sh`（`RERUN_SEED0=1`，seed0 **重跑**于新 group）。  
元数据示例（各组 `_launch_meta/run_meta.txt`）：

- `git_head=f9ebf141075e1d15c91c8ce64a3cd6e7a634d6c4`
- `git_dirty=27`
- `python=3.11.14`，`torch=2.9.1+cu128`，`numpy=1.26.4`
- `cuda_visible=0`

评估：50 episodes；eval 每 10k steps。

#### 配对最终 `avg_return`

| seed | Base | Constraint ρ=`5e-5` | 绝对差 | 相对 |
|---:|---:|---:|---:|---:|
| 0 | 10431.6 | 9737.9 | **−693.7** | −6.6% |
| 1 | 8898.6 | 8742.1 | **−156.5** | −1.8% |
| 2 | 7993.1 | 9148.4 | **+1155.3** | +14.5% |
| **均值±样本标准差** | **9107.7 ± 1232.6** | **9209.5 ± 500.7** | 均值差 **+101.7** | — |

- 汇总命令：`PYTHONPATH=. uv run python scripts/summarize_latent_100k_seeds.py`  
- 日志：`runs/sched_latent_100k_seeds/`  
- Checkpoint：`models/sched_latent_100k_seeds/*/HalfCheetah-v4/seed*-*/step100000`

#### 与 §3.4 的关系（重要）

| 来源 | seed0 Base | seed0 Constraint |
|---|---:|---:|
| `sched_latent_100k`（单次） | 7957 | 9552（Constraint 更高） |
| `sched_latent_100k_seeds`（重跑） | 10432 | 9738（Base 更高） |

→ **单次 100k 的正向结果在 seed0 重跑中未复现。** 原因（数值噪声 / 未提交本地改动 / GPU 非确定性等）**待核实**，本文不选定单一解释。

#### 学习曲线（摘要，完整点列见 TB）

- seed0 / seed1：多数评估点上 Constraint 的 `avg_return` **低于** Base。  
- seed2：多数时段 Constraint **高于** Base。  
- **结论依赖完整曲线，不能只看最终一点。**

---

## 4. 机制诊断（运行证据，非性能证明）

以下数字来自 **多 seed Constraint** 训练日志的 **AverageMeter 窗口均值**（非逐步真分布），约：

| 指标 | 约值（三 seed Constraint） |
|---|---|
| `latent/constraint_triggered` 均值 | **约 7%–13%** |
| `latent/alpha` 均值 | **约 0.93–0.96** |
| `latent/update_skipped` 均值 | **≪ 1%** |
| `latent/z_var` 均值 | **约 0.73** |
| `latent/overhead_ms` 中位 | 约数毫秒–十余毫秒量级（见各组 TB） |

解读：

- 说明在 ρ=`5e-5` 下约束**会触发**，且表示方差未塌到近零。  
- **不能**据此声称改善了策略或降低了不合理 rollout。

Base 组：无 `latent/*` 标量 → 记为 **N/A**（不是 0）。

---

## 5. 分项结论（必须分开）

| 问题 | 基于现有证据的结论 |
|---|---|
| 实现是否正常？ | **基本正常**：预测器/约束路径可跑通；pred-only 与 base 在 CPU 上曾测得 Actor/Critic 权重一致；多 seed 有完整 TB 与 checkpoint。 |
| 约束是否实际触发？ | **是**（ρ=`5e-5` 多 seed；ρ=`2e-5` 在 10k mech / 50k 亦曾触发）。早期过大 ρ **几乎不触发**。 |
| 是否改善回报？ | **多 seed 上不能认为稳定改善**：均值差约 +102，三配对中两次为负、一次为正；单 seed 50k/旧 100k 正向**未**在 seeds 重跑中站稳。无正式显著性检验。 |
| 是否降低跨 seed 方差？ | Constraint 终值样本标准差（~501）**小于** Base（~1233），但 **n=3**、且均值几乎持平 → **仅作观察，不作“已证明更稳”**。 |
| 是否值得额外训练开销？ | 以当前多 seed 证据：**不值得**为该 MVP 继续承担大规模（含 1M）训练开销。 |

---

## 6. 当前决策

1. **暂停** latent constraint 的大规模实验。  
2. **不启动 1M**；**不修改** Adam 动量回滚逻辑。  
3. **优先**核验 **A+C（β=0.2）采样** 本身的多 seed 表现（与 latent 解耦）。  
4. 若未来重启 latent：须先固定可复现协议（提交干净 git、记录 hash、避免同 exp 多时间戳混用），再谈 ρ 或结构改动。

---

## 7. 可复现性索引

### 7.1 代码 / 配置入口

| 资源 | 路径 |
|---|---|
| 约束实现 | `flash_rl/agents/flashSAC/latent_constraint.py` |
| Agent 接线 | `flash_rl/agents/flashSAC/agent.py` |
| 默认 agent YAML | `configs/agent/flashSAC.yaml` |
| 训练入口 | `train.py` |
| 多 seed 脚本 | `scripts/run_latent_100k_seeds.sh` |
| 汇总脚本 | `scripts/summarize_latent_100k_seeds.py` |

### 7.2 分组与协议

| Group | Steps | Seeds | Eval episodes | Eval 间隔 | 代码版本记录 |
|---|---:|---|---:|---:|---|
| `sched_latent_screen` | 100000 | 0 | 50（TB） | 10000 | **待核实**（无 run_meta） |
| `sched_latent_mech` | 10000 | 0 | 20 | 1000 | **待核实** |
| `sched_latent_50k` | 50000 | 0 | 50 | 5000 | **待核实** |
| `sched_latent_100k` | 100000 | 0 | 50 | 10000 | **待核实**；且同 exp 多时间戳 |
| `sched_latent_100k_seeds` | 100000 | 0,1,2 | 50 | 10000 | `git_head=f9ebf14…`，**dirty=27** |

### 7.3 Checkpoint（多 seed，已核路径）

- `models/sched_latent_100k_seeds/s100k_seeds_base_seed{0,1,2}/HalfCheetah-v4/seed*-*/step100000`
- `models/sched_latent_100k_seeds/s100k_seeds_constraint_rho5e-5_seed{0,1,2}/HalfCheetah-v4/seed*-*/step100000`

---

## 8. 无法从现有文件核实 / 需标注的缺口

1. **早期「10k 初筛」与「ρ 过大未触发」并非同一 run**：未触发证据在 `sched_latent_screen`（100k）；10k mech 在 ρ=`2e-5` 下会触发。  
2. `sched_latent_screen` / `mech` / `50k` / 单次 `100k`：**无** `_launch_meta` → 精确 **git commit / dirty 状态** 待核实。  
3. `sched_latent_100k` **重复时间戳**：哪一次对应实验记录中的叙述若未写明时间戳则易混；本文对单次正向结果固定为 `…204422` / `…210854`。  
4. 多 seed 的 `git_dirty=27`：dirty 内容清单与是否影响数值 → **待核实**（未在 meta 中展开）。  
5. **逐步** `delta_e_full` 的真 P90/P99、真 `alpha_min`、环境步/秒专用标量：现有 logger 多为窗口均值；精确逐步分布 **待核实/未记录**。  
6. 「不合理 rollout」的操作性定义与发生率：**未在日志中独立记录**。  
7. Actor/Critic 分段耗时 vs constraint 开销：仅有 `latent/overhead_ms` 一类汇总 → 更细拆分 **待核实**。  
8. 单次 100k 正向与 seeds 重跑 seed0 反向的因果解释：**未证实**。  
9. 对均值差或方差差的 **统计显著性检验**：**未做**。  
10. A+C β=0.2 的 **多 seed 基线**（与 latent 无关）：不在本文实验矩阵内 → 作为「下一步优先核验」项，**结果待产生**。

---

## 9. 一句话收束

MVP latent constraint **能跑、能触发**，但在 HalfCheetah-v4、100k×3 seeds、ρ=`5e-5` 上 **没有得到可复现的回报收益**；单 seed 亮点不足以支撑 1M 或宣称有效。当前应暂停该方向大规模实验，转向核验 A+C 采样的多 seed 表现。
