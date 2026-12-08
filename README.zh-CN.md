# TempoSet

[English](README.md) | [简体中文](README.zh-CN.md)

**TempoSet** 是一个紧凑（**约 39 万参数**）、**无需外部预训练**、**严格零静态特征**的仅观测时序集合网络，用于不规则多变量时序（IMTS）分类。单张 GPU 数分钟即可从零训练，在三大标准基准的正常输入上稳居无预训练深度模型第一梯队，同时在整条传感器通道断联场景下保持极高的稳健性。

### 核心亮点

- **无外部预训练、零静态特征、极轻量**：仅 `392,916`（P12）/ `391,984`（P19）/ `385,239`（PAM）参数从零训练（单张 L4 约 **5.3 分钟/次**），未观测格与插入空行对输出的影响严格为 **`0.00`**。
- **P12 ICU 死亡预测（官方 5 折，36 维动态通道）**：Clean **57.55% AUPRC / 87.33% AUROC**；在 Split 1 严格同协议对照中，Clean 领先 ICLR'26 GARLIC **+5.08 pp**，30% / 50% 整通道掉线分别领先 **+8.32 pp / +5.33 pp**；拔掉一半观测预算的整条通道后仍保持 **49.48% AUPRC**。
- **P19 ICU 脓毒症预警（官方 5 折，95% 缺失、4.19% 极不平衡阳性）**：Clean **60.39% AUPRC / 90.63% AUROC**，超过文献报告的 GARLIC（`55.29%`）、TimeCHEAT（`56.1%`）、MTM（`58.3%`）和 SPECTRA（`59.4%`）；30% / 50% 整通道掉线仍达 **52.88% / 48.98% AUPRC**。
- **PAMAP2 8 类人体活动监测（官方 5 折，17 路带负值 IMU）**：Clean **96.55% Accuracy / 97.07% Macro-F1**（超越 TimeCHEAT、ViTST，领先 Raindrop **+8.05 pp**）；30% 整通道掉线 F1 仅降 **−1.54 pp**，50% 整通道断联后仍守住 **92.35% F1（90.90% Acc）**。

![TempoSet 网络结构图](docs/figures/architecture.png)

## 实验成绩

下文 **Clean** 指数据集原始不规则观测（保留自然缺失）；**10% / 30% / 50% 整通道** 指按子集和选择整条通道、近似删除每样本 10% / 30% / 50% 观测格后的 3 次固定重复均值。标准差统一为总体标准差（`ddof=0`）。

### 1. 三数据集横向总览（P12 / P19 / PAM）

| 方法 | 发表 | 外部预训练 | 静态特征（P12 / P19） | P12 AUPRC / AUROC | P19 AUPRC / AUROC | PAM Acc / F1 | 说明 |
|---|---|:---:|:---:|---:|---:|---:|---|
| GRU-D | Sci. Rep.'18 | 无 | 有 / 有 | 50.7 / 84.5 | 47.8 / 88.7 | 83.3 / 84.8 | 作者报告 |
| Raindrop | ICLR'22 | 无 | 有 / 有 | 45.9 / 83.0 | 46.3 / 87.4 | 88.5 / 89.8 | 作者报告 |
| ViTST | ICLR'24 | 有（视觉） | 有 / 有 | 51.1 / 85.1 | 53.1 / 89.2 | 95.8 / 96.5 | 2D 视觉主干 |
| TimeCHEAT | AAAI'25 | 无 | 有 / 无 | 48.2 / 84.5 | 56.1 / 89.5 | 96.5 / 97.0 | 作者报告 |
| Hi-Patch | ICML'25 | 无 | 有 / 有 | 53.3\* / 86.9 | 61.1 / 92.1 | — | 双 3090 $O(L^2)$ 观测图 |
| SPECTRA | AAAI'26 | 无 | 有 / 有 | 54.4 / 86.3 | 59.4 / 90.0 | — / 98.0 | 官方仓库不可访 |
| GARLIC | ICLR'26 | 无 | 无 / 无 | 56.89† / 86.40 | 55.29 / 90.96 | — | 同协议 P12 S1 复现 `50.61` |
| MTM | KDD'25 | 无 | — | 58.6 / 88.0 | 58.3 / 90.3 | 97.5 / 97.6 | [作者报告](https://arxiv.org/html/2509.17809v1#S5.T3) |
| ViRe | arXiv'26 | 有（CLIP） | 有 / 有 | 60.3 / 88.5 | 62.3 / 91.3 | 98.3 / 98.4 | [冻结 CLIP 编码器](https://arxiv.org/html/2609.34652v1#A9.T17) |
| **TempoSet（本文）** | **2026** | **无** | **无 / 无** | **57.55 / 87.33** | **60.39 / 90.63** | **96.55 / 97.07** | **~39 万参数，单卡数分钟** |

*\* Hi-Patch 的 P12 采用住院时长标签。† GARLIC 原文采用不同划分与预处理；在严格纯训练集归一化、零静态特征的 P12 Split 1 同协议复现中其 Clean AUPRC 为 `50.61%`。*

在严格从零训练（**~39 万参数**）、**仅用动态观测通道（零静态特征）**的约束下，**TempoSet** 在三套标准基准的正常输入上稳居无预训练深度模型第一梯队（P19 超过 GARLIC、TimeCHEAT、MTM 与 SPECTRA），同时在 30%–50% 整通道传感器断联下表现稳健。使用预训练视觉/语言主干（如 ViRe、ViTST）或临床静态属性的方法处于不同输入与算力预算下，列于上表供参考定位。

### 2. 整通道传感器掉线鲁棒性

**P12 第 1 划分严格同协议对照**（相同 36 维动态通道、纯训练集归一化、27 份固定删除计划）：

| 方法（P12，纯动态通道） | Clean AUPRC (%) | 30% 整通道 (%) | 50% 整通道 (%) | Clean AUROC (%) |
|---|---:|---:|---:|---:|
| Raindrop（第 1 划分，1 种子） | 44.12 | 37.84 | 33.11 | — |
| GARLIC（第 1 划分，2 种子均值） | 50.61 | 43.24 | 41.51 | 84.90 |
| **TempoSet（第 1 划分，3 种子均值）** | **55.69 ± 1.31** | **51.56 ± 1.00** | **46.84 ± 0.90** | **88.27 ± 0.26** |
| **TempoSet（官方 5 折，15 次运行）** | **57.55 ± 2.13** | **52.51 ± 1.26** | **49.48 ± 2.25** | **87.33 ± 1.33** |

**三数据集官方五折整通道掉线成绩**（同一紧凑主干，未做跨数据集超参搜索，PAM 启用 `signed_log=True`）：

| 数据集（官方 5 折） | 指标 | Clean | 10% 整通道 | 30% 整通道 | 50% 整通道 |
|---|---|---:|---:|---:|---:|
| **P12**（36 通道，3 种子/折） | AUPRC / AUROC (%) | **57.55 / 87.33** | 53.90 / 85.35 | **52.51 / 84.75** | **49.48 / 83.43** |
| **P19**（34 通道，1 种子/折） | AUPRC / AUROC (%) | **60.39 / 90.63** | 56.03 / 88.91 | **52.88 / 87.33** | **48.98 / 85.15** |
| **PAM**（17 IMU 通道，1 种子/折） | Acc / Macro-F1 (%) | **96.55 / 97.07** | 95.88 / 96.56 | **94.63 / 95.53** | **90.90 / 92.35** |

![P12 本地系统比较与五折结果](docs/figures/results.png)

## 架构概览

1. **仅观测紧缩与稳健归一化**（`temposet/features.py`）：逐通道按时间戳紧缩有效观测，去除空洞后使用纯训练集 IQR `asinh` 与 `[p1, p99]` 截尾 $z$ 归一化，保证对未观测单元格与全空时间行严格 `0.00` 不变。
2. **双路径单通道编码**（`temposet/model.py`）：结合轻量因果门控卷积分支（`3.0K` 参数）与 26 维统计特征 FiLM 分支（`18.9K` 参数）。
3. **共存在通道对数比值注意力**（`temposet/model.py`）：在同一样本中共存在的通道对上计算对数比值与协同异常边特征，注入 3 层边偏置集合 Transformer 与 4 查询 PMA 读出。
4. **双头掉线联合训练**（`temposet/losses.py`）：生理内容头配合常规通道缺失门控头，在干净视图与双档整通道掉线视图（`10–40%`、`30–65%`）间共享单通道编码，结合难负例成对排序损失与 EMA 教师对齐。

## 快速开始

需要 Python 3.9+ 和 PyTorch 2.4+。

```bash
git clone https://github.com/zhenyu-02/TempoSet.git
cd TempoSet
python -m pip install -e .

# 1. 运行 CPU 单元测试（校验参数量、0.00 不变性与合成训练评估闭环）
python -m unittest discover -s tests -v

# 2. 在 PhysioNet 2012 上训练与评估（自动下载并校验官方数据包）
python scripts/train.py \
  --data data/P12data.zip --download \
  --split-id 1 --seeds 42 43 44 --device cuda \
  --config configs/p12_default.json \
  --output runs/p12_split1

# 3. 复现完整五折或五组三种子消融
bash scripts/run_p12_5split.sh data/P12data.zip cuda runs/p12_5split
bash scripts/run_p12_ablations.sh data/P12data.zip cuda runs/p12_ablations
```

### 评估检查点或接入自定义数据集

```bash
python scripts/evaluate.py \
  --checkpoint runs/p12_split1/seed44/temposet_v4/best.pt \
  --data data/P12data.zip --split-id 1 --device cpu \
  --output runs/eval_s1

python scripts/export_pair_weights.py \
  --checkpoint runs/p12_split1/seed44/temposet_v4/best.pt \
  --output runs/p12_pair_weights.json
```

```python
from temposet import TempoSet
from temposet.data.p12 import fit_train_stats

# train_dict 包含 values [N, T, C]、mask [N, T, C]、time [N, T]、标签 y [N]
stats = fit_train_stats(train_dict)
model = TempoSet(
    stats,
    n_channels=train_dict["values"].shape[-1],
    horizon=48.0,
    signed_log=False,  # 带正负号的物理传感器（如 IMU）设为 True
    num_classes=1,     # 1 为二分类；K > 1 为多分类
)
logits = model(values_tensor, mask_tensor, time_tensor)["logit"]
```

<details>
<summary><b>更多 P12 实验图表（模块消融与不同删除方式退化曲线）</b></summary>

![P12 模块消融与开发演进对照](docs/figures/ablations.png)

*左图：第 1 划分逐一移除单个模块后的三种子 AUPRC 变化（时序卷积与成对关系层带来最稳定收益）。右图：开发阶段探索版本对比。*

![P12 匹配观测格预算下的退化曲线](docs/figures/corruption_profiles.png)

*五折平均 AUPRC 与 AUROC 在随机删点、连续时间块删除和整通道删除下的表现。*

从 `docs/benchmark_summary.json` 一键重绘全部 PNG 与 SVG 图表（详见 [docs/README.md](docs/README.md)）：

```bash
python -m pip install -e ".[figures]"
python scripts/plot_figures.py
```

</details>

<details>
<summary><b>仓库目录结构</b></summary>

```text
temposet/
  model.py           # 双分支编码、通道对数比值关系、集合注意力与 PMA-4 读出
  features.py        # 仅观测紧缩与稳健归一化
  losses.py          # 双档掉线增强、排序损失与 EMA 教师对齐
  engine.py          # 训练、验证选模、检查点读写与锁定终末评估
  corruptions.py     # 匹配观测格预算的随机删点、时间块删除与整通道删除
  data/p12.py        # 官方 Figshare P12 零静态特征加载器与训练集统计
  assets/            # P12 第 1 划分 27 份删除计划的 SHA-256 参考校验值
scripts/             # 训练、评估、消融、伙伴权重导出与绘图脚本
configs/             # 已核验的 P12 默认配置与消融配置
tests/               # 合成输入 CPU 单测
checkpoints/         # 检查点格式与本地评估说明
docs/                # 汇总指标 JSON 与 PNG/SVG 矢量图表
```

*（第 1 划分用于架构开发，第 2–5 划分使用冻结配置在同队列其余官方随机划分上评估；本地对照为含各自训练目标的完整系统比较。）*

</details>

## 引用

如果在研究中使用 TempoSet，请引用本仓库（机器可读元数据见 [CITATION.cff](CITATION.cff)）：

```bibtex
@software{temposet2026,
  author  = {Wang, Zhenyu},
  title   = {{TempoSet: Compact Observed-Only Temporal-Set Networks for Irregular Multivariate Time-Series Classification}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhenyu-02/TempoSet}
}
```

## 许可证

本仓库代码基于 [MIT License](LICENSE) 开源；第三方依赖与公开数据集沿用各自原许可条款。
