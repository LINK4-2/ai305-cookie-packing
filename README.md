# AI305 · 双臂饼干装盒

第七组在 [A3 MuJoCo 仿真器](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd) 上比较了官方专家和四个学习策略。14 个基础场景各按同一组种子评测，Multi-view ACT 在 80 回合中完整成功 9 次，作为两条改进路线的共同起点。

**[实验结果、选型与两人分工](EXPERIMENTS.md)** · [分场景统计](results/by_task.csv) · [400 回合明细](results/episodes.csv)

仓库提供采集程序、训练与评测代码、结果表。原实验的三视角演示约占 28.7 GB，训练数据和模型权重均不进 Git。已有原始演示的同学可以直接使用同一份本地数据。

## 从零采集 14 个场景

在 Linux 上准备 Python 3.12、Git、curl、NVIDIA 驱动及 EGL。先检查空闲 GPU 和磁盘，建议为演示数据单独预留至少 35 GB，Python 环境和训练检查点另计。以下命令都在仓库根目录执行。

```bash
git clone https://github.com/LINK4-2/ai305-cookie-packing.git
cd ai305-cookie-packing
nvidia-smi
df -h .
bash scripts/setup_act.sh
bash scripts/collect.sh --smoke
```

安装脚本会拉取固定版本的仿真器，在 `.venv` 中按原实验环境安装依赖，并校验 ACT 使用的 ImageNet ResNet-18 初始化权重。已有同版本环境及 `code/a3` 检出的机器可以跳过安装。测试命令仅采集或复用标准 2×5 的首条演示，成功时显示 `SMOKE_OK`。

**单卡采集**默认使用 GPU 0。换卡时将 `--devices` 后的数字改为物理 EGL 设备编号。

```bash
bash scripts/collect.sh --devices 0 --workers 4
```

也可用双卡，例如 `bash scripts/collect.sh --devices 0 1 --workers 12`。原实验在双卡、128 个逻辑 CPU 的机器上用了 40 个进程。并发数影响速度，演示配额固定。中断后重新运行同一命令，已记录的种子会被复用。

脚本依次运行 [采集](base14/collect14.py)、[合并与划分](base14/data14.py) 和数据测试。采集直接调用上游专家，不要求预先跑完 80 回合专家评测。

| 本地路径 | 用途 |
|---|---|
| `data/base14/expert/<任务>/<种子>/rgb.bin` | 每帧将正面、左腕和右腕三张 256×256 RGB 图纵向拼接，再编码为 JPEG |
| `signals.npz` | 图像字节偏移、关节状态、末端位姿、力、速度及实际执行的动作 |
| `episode.json` | 场景、种子、成功标记、评测记录或初始化错误 |
| `data/base14/manifest.json` | 每条成功演示的帧范围、训练或验证归属及校验值 |
| `data/base14/frames.npz` | 回合边界、关节状态、动作及图像索引 |
| `data/base14/act/stats.json` | 从训练集计算的 ACT 归一化统计 |

两个标准场景各收集 56 条，另外 12 个场景各 28 条，共 448 条成功演示。按完整回合划分为 400 条训练和 48 条验证。失败尝试只留元数据。同一台机器上用相同种子重采也可能有少量渲染差异，比较方案时请共用同一份生成好的数据，并记录 `sha256sum data/base14/manifest.json`。

## 从采样优化开始

训练侧先看 [Mix14.sample](base14/data14.py)，这里决定每次学习从哪个场景、哪个时间步开始。只改训练抽样逻辑，保留 `valid=True` 分支和验证集。测试时用不同的 `BASE14_RUN` 区分方案，防止误用旧的 `done.json` 或断点。

```bash
source base14/env.sh 0
python -m pytest -q base14/test_base14.py
export BASE14_RUN=act-baseline
python base14/train14.py act
python base14/eval14.py act --workers 4
```

修改采样逻辑后把 `BASE14_RUN` 设为 `act-sampling-v1`，再执行训练和评测。新结果写入 `runs/<BASE14_RUN>/act/`。如果只想检查现有数据，运行 `python -m pytest -q base14/test_base14.py -k test_pool`。缺少本地专家评测报告时，专家报告测试会跳过。

推理侧主要修改 [动作执行与帧历史](experiment/evaluate.py)、[动作还原](base14/nets14.py) 和 [并行评测](base14/eval14.py)。每次测试使用独立的回合输出目录和相同的基线权重。需要重新评测官方专家时，在激活环境后执行 `python base14/expert14.py --workers 4`。

## 复现边界

- [协议清单](results/protocol.json) 固定了仿真器提交、任务、提示词、步数上限及源码摘要。使用上游 `course-v1` 的 `basic` 档基础场景子集，未含 Bonus。
- [训练设置](base14/train14.py) 中的 `RUNS` 记录四个模型的批量、学习率、检查点间隔和时限。ACT、DP 可用本仓库的采集结果训练。RDT-1B、π₀.₅ 还需要另行取得预训练模型、编码器及相关依赖，见 [版本记录](experiment/common.py) 与 [文件摘要](experiment/model.sha256)。
- 上游仿真器的版权及许可见 [UPSTREAM-LICENSE](UPSTREAM-LICENSE)。本仓库的代码已为单卡采集和实验隔离整理，表中成绩来自原实验。
