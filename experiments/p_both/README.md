# HalfCheetah-v4 · A+C + 原版 KL + p_both

本目录保存历史实验 `study_dec19/p_both` 的训练参数和评估记录。分支基于 [4df57a7](https://github.com/Qiuyu77777/Flashsac_RL/commit/4df57a7ea5330d529379536cae1e43c4a25749fd)。训练源码与该实验留存快照逐文件核对过。仓库中同时存在的其他策略优化器在这组配置中关闭。

## 结果

每个种子在 HalfCheetah-v4 上独立训练 100 万环境步，每次评估 50 回合。主指标取训练完成后最后一次 `avg_return`。100 万步时例行评估与训练结束评估各执行一次，两个值都保留在 [evaluations.csv](evaluations.csv) 中。末三次均值采用 80 万、90 万、100 万步各自的最后一次评估。

| 种子 | 100 万步最终回报 | 末三次均值 | 训练参数 |
| --- | ---: | ---: | --- |
| 0 | 15645.39 | 15410.69 | [seed0.json](seed0.json) |
| 1 | 15609.44 | 15574.96 | [seed1.json](seed1.json) |
| 2 | 15345.51 | 15276.36 | [seed2.json](seed2.json) |

三种子最终回报均值为 **15533.45**，样本标准差为 **163.75**。这是一次已完成实验的观测值。训练期间未强制开启 PyTorch 严格确定性，同种子重跑仍可能产生不同结果。

## 运行方法

在仓库根目录使用 Python 3.11 和支持 CUDA 的 PyTorch 环境。安装依赖可使用仓库中的 `uv.lock` 和 `uv sync --locked --dev`。使用 uv 时可在下列 Python 命令前加 `uv run --no-sync`。环境版本可参考 [versions.json](versions.json)，其中记录了整理本实验时项目虚拟环境的主要包版本。

```bash
# 在不训练的情况下核对源码、三组参数和历史结果
python run_p_both.py --check

# 使用 GPU 0 复跑 seed 0
CUDA_VISIBLE_DEVICES=0 python run_p_both.py --seed 0

# 或依次运行三个种子
CUDA_VISIBLE_DEVICES=0 python run_p_both.py --seed all
```

[启动脚本](../../run_p_both.py) 按原始顺序向 [train.py](../../train.py) 传入每份 JSON 中的 Hydra overrides。只运行裸命令 `python train.py` 会使用仓库默认配置。可以用 `--seed 1` 和 `--seed 2` 分别启动其他种子。默认写入以下相对路径。

- TensorBoard 记录位于 `runs/study_dec19/p_both/seed*/`。
- 检查点位于 `models/study_dec19/p_both/seed*-*/step*/`，每 10 万步保存一次。
- 独立验证本组配置和 KL 代码路径可运行 `python -m pytest -q tests/test_p_both.py`。

## 方法与对应源码

1. **A+C 回放采样**。每批 512 条，近期窗口为 10000，近期比例为 0.3，正常分配为近期 154 条、历史 358 条。池内使用指数年龄权重，β 为 0.2，尺度为 100000，均匀混合为 0.1。见 [sample_schedule.py](../../flash_rl/buffers/sample_schedule.py)。
2. **原版 KL 信赖域**。使用 `actor_opt_method=kl`，阈值 0.05，最多尝试 4 次，缩小系数 0.5，最小步长系数 0.125。见 [kl.py](../../flash_rl/agents/flashSAC/actor_opt/kl.py) 和 [kl_core.py](../../flash_rl/agents/flashSAC/actor_opt/kl_core.py)。历史实现会在全部尝试失败时保留最小步，可能超过阈值。为保持历史训练路径，保留了原有 Adam 回退逻辑，重试时内部计数可能额外推进。
3. **p_both**。在继承原版 KL 更新的基础上，用 7 点 Gauss–Hermite 求积估算 tanh 后动作离散程度与熵等效尺度的差异，校准目标熵。从 3 万步开始渐进引入该反馈，30 万步达到全量。Actor 学习率在 65 万步降至 0.00015。见 [precision.py](../../flash_rl/agents/flashSAC/precision.py)、[early.py](../../flash_rl/agents/flashSAC/early.py) 和 [agent.py](../../flash_rl/agents/flashSAC/agent.py)。

## 核对数据

[results.json](results.json) 给出未舍入的汇总值、每个最终 Actor 检查点与 TensorBoard 事件文件的 SHA-256 校验值。[source_sha256.json](source_sha256.json) 对应本次训练代码、配置和原始测试快照。新增的复现工具及其测试单独维护。归档不包含原始模型权重、事件文件、服务器配置或其他实验的运行目录。
