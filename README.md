# TempoSet

[English](README.md) | [简体中文](README.zh-CN.md) | [**Paper PDF (Preprint)**](paper/TempoSet_preprint.pdf)

> **Paper**: *TempoSet: Learning from Remaining Channels under Sensor Blackout* — Zhenyu Wang, Luobin Wang, Wenyu Zhuang ([Read PDF](paper/TempoSet_preprint.pdf))

**TempoSet** is a compact (**~390K parameters**), pretraining-free, observed-only temporal-set network for irregular multivariate time-series (IMTS) classification using **dynamic observations only (zero static covariates)**. Trained from scratch in minutes on a single GPU, it reaches top-tier clean accuracy across standard IMTS benchmarks while maintaining high resilience when entire sensor channels go offline.

### Highlights

- **No pretraining, zero static covariates, ~390K active params, standard cross-entropy**: `392,915` (P12) / `391,983` (P19) / `385,238` (PAM) active parameters trained from scratch with cross-entropy, achieving **exact `0.00` invariance** to unobserved cells and empty rows and **`1.3×–4.2×` faster per-epoch training** (`3.3×–12.5×` faster inference) on Tesla T4 at matched batch size (`bs=64`).
- **P12 ICU Mortality (5 official splits × 3 seeds = 15 runs, 36 dynamic channels)**: **57.35% Clean AUPRC / 87.16% AUROC**, retaining **52.21% / 49.24% AUPRC** at 30% / 50% whole-channel blackout; beats 3-seed blackout-augmented `ATENet+ChDrop`, `MTM+ChDrop`, and `GARLIC+ChDrop` on Split 1 by **+2.17 / +4.39 / +4.17 pp** at 50% blackout (and beats 5-split `ATENet+ChDrop` by **+2.65 pp**).
- **P19 ICU Sepsis (5 official splits × 3 seeds = 15 runs, 94.9% missing, 4.19% positive)**: **60.48% Clean AUPRC / 90.49% AUROC**, sustaining **56.44% / 52.56% AUPRC** at 30% / 50% blackout; beats 3-seed `MTM+ChDrop` on Split 1 across all regimes (**+2.77 / +1.88 / +1.80 pp**), including under the simplified single-head, single-view `Single-View` control without EMA.
- **PAMAP2 Activity Recognition (5 official splits × 3 seeds = 15 runs, 17 signed IMU sensors)**: **97.17% Accuracy / 97.50% Macro-F1**, holding **95.78% / 93.58% Macro-F1** at 30% / 50% whole-channel blackout (**+2.08 pp** over 3-seed `MTM+ChDrop` on Split 1).

![TempoSet network architecture](docs/figures/architecture.png)

## Benchmark Results

**Clean** denotes each dataset's original irregular observations (preserving natural missingness). **10% / 30% / 50% Ch.** denote whole-channel blackout removing approximately 10% / 30% / 50% of observed cells per sample via subset-sum, averaged over three fixed repeats. Standard deviations use `ddof=0`.

### 1. Multi-Dataset Comparison (P12, P19, PAM)

| Method | Venue | Pretrained? | Static (P12 / P19) | P12 AUPRC / AUROC | P19 AUPRC / AUROC | PAM Acc / F1 | Notes |
|---|---|:---:|:---:|---:|---:|---:|---|
| GRU-D | Sci. Rep.'18 | No | Yes / Yes | 50.7 / 84.5 | 47.8 / 88.7 | 83.3 / 84.8 | Author-reported |
| Raindrop | ICLR'22 | No | Yes / Yes | 45.9 / 83.0 | 46.3 / 87.4 | 88.5 / 89.8 | Author-reported |
| ViTST | ICLR'24 | Yes (Vision) | Yes / Yes | 51.1 / 85.1 | 53.1 / 89.2 | 95.8 / 96.5 | 2D image backbone |
| TimeCHEAT | AAAI'25 | No | Yes / No | 48.2 / 84.5 | 56.1 / 89.5 | 96.5 / 97.0 | Author-reported |
| Hi-Patch | ICML'25 | No | Yes / Yes | 53.3\* / 86.9 | 61.1 / 92.1 | — | Dual-3090 $O(L^2)$ graph |
| SPECTRA | AAAI'26 | No | Yes / Yes | 54.4 / 86.3 | 59.4 / 90.0 | — / 98.0 | Repo unavailable |
| GARLIC | ICLR'26 | No | No / No | 56.89† / 86.40 | 55.29 / 90.96 | — | Fair Split 1 P12: `50.61` |
| MTM | KDD'25 | No | — | 58.6 / 88.0 | 58.3 / 90.3 | 97.5 / 97.6 | [Author-reported](https://arxiv.org/html/2509.17809v1#S5.T3) |
| ViRe | arXiv'26 | Yes (CLIP) | Yes / Yes | 60.3 / 88.5 | 62.3 / 91.3 | 98.3 / 98.4 | [Frozen CLIP encoder](https://arxiv.org/html/2609.34652v1#A9.T17) |
| **TempoSet (Ours)** | **2026** | **No** | **No / No** | **57.35 / 87.16** | **60.48 / 90.49** | **97.17 / 97.50** | **~390K params, 45 runs** |

*\* Hi-Patch evaluates P12 on length-of-stay labels. † Author-reported GARLIC uses a different split/preprocessing than our dynamic-only, training-only-normalized Split 1 reproduction (`50.61%` AUPRC).*

Trained strictly from scratch (**~390K parameters**, **zero static covariates**), **TempoSet** ranks in the top tier of pretraining-free IMTS networks across all three benchmarks—outperforming GARLIC, TimeCHEAT, MTM, and SPECTRA on P19—while delivering strong resilience under whole-channel sensor loss. Methods relying on pretrained vision/language backbones (e.g., ViRe, ViTST) or static clinical covariates operate under different input/compute budgets and are listed for reference.

### 2. Whole-Channel Blackout Robustness

**Same-protocol P12 Split 1 comparison** (identical 36 dynamic channels, training-only normalization, 27 fixed deletion plans, blackout-augmented `+ChDrop` baselines across 3 seeds):

| Method (P12 Split 1, dynamic-only) | Clean AUPRC (%) | 30% Ch. AUPRC (%) | 50% Ch. AUPRC (%) | Clean AUROC (%) |
|---|---:|---:|---:|---:|
| Raindrop + ChDrop (s42) | 45.75 | 39.73 | 37.57 | 83.81 |
| GARLIC + ChDrop (3-seed mean) | 50.41 ± 1.16 | 44.69 ± 1.41 | 42.93 ± 1.09 | 85.43 ± 0.45 |
| MTM + ChDrop (3-seed mean) | 50.73 ± 1.17 | 45.51 ± 0.88 | 42.71 ± 1.38 | 86.10 ± 0.37 |
| ATENet + ChDrop (3-seed mean) | 52.96 ± 0.62 | 46.51 ± 0.90 | 44.93 ± 0.54 | 86.24 ± 0.21 |
| **TempoSet (`Single-View`, 1-head/1-view/no EMA, 3s)** | 53.24 ± 0.09 | 49.15 ± 0.26 | 45.38 ± 0.76 | 87.68 ± 0.43 |
| **TempoSet (Canonical, Split 1, 3-seed mean)** | **54.60 ± 0.69** | **50.92 ± 1.07** | **47.10 ± 0.76** | **87.77 ± 0.78** |
| **TempoSet (5 official splits × 3 seeds = 15 runs)** | **57.35 ± 2.20** | **52.21 ± 1.18** | **49.24 ± 1.59** | **87.16 ± 1.16** |

**Five-split whole-channel blackout across all three datasets** (45 canonical runs: 5 official splits × 3 seeds each, `signed_log=True` for PAM IMU):

| Dataset (5 official splits × 3 seeds) | Metric | Clean | 10% Ch. | 30% Ch. | 50% Ch. |
|---|---|---:|---:|---:|---:|
| **P12** (36 ch, 15 runs) | AUPRC / AUROC (%) | **57.35 / 87.16** | 53.61 / 85.23 | **52.21 / 84.59** | **49.24 / 83.21** |
| **P19** (34 ch, 15 runs) | AUPRC / AUROC (%) | **60.48 / 90.49** | 57.48 / 88.96 | **56.44 / 88.59** | **52.56 / 87.33** |
| **PAM** (17 IMU ch, 15 runs) | Acc / Macro-F1 (%) | **97.17 / 97.50** | — / 96.94 | **— / 95.78** | **92.35 / 93.58** |

![2x2 factorial comparison under 50% whole-channel blackout](docs/figures/results.png)

## How TempoSet Works

1. **Observed-only compaction & robust normalization** (`temposet/features.py`): packs each channel's valid timestamps chronologically without padding holes and applies training-only IQR `asinh` and `[p1, p99]` trimmed $z$-scaling, guaranteeing exact `0.00` invariance to unobserved cells and empty rows.
2. **Dual-path channel encoder** (`temposet/model.py`): combines a lightweight causal GLU Conv1d branch (`3.0K` params) with a 26-statistic channel-FiLM branch (`18.9K` params).
3. **Co-present pairwise log-ratio attention** (`temposet/model.py`): computes scale-preserving log-ratio and co-abnormality edge features across co-present channels, feeding a 3-layer edge-biased Set Transformer and 4-query PMA readout.
4. **Standard cross-entropy blackout training** (`temposet/losses.py`): pairs a physiological content head with an additive missingness head, trained jointly across clean and dual-rate whole-channel deletion views (`10–40%` and `30–65%`) using standard cross-entropy supervision (auxiliary ranking, scalar missingness gating, and EMA alignment remain available as opt-in flags for ablations).

## Quickstart

Requires Python 3.9+ and PyTorch 2.4+.

```bash
git clone https://github.com/zhenyu-02/TempoSet.git
cd TempoSet
python -m pip install -e .

# 1. Run CPU unit tests (parameter count, 0.00 invariance, synthetic round trip)
python -m unittest discover -s tests -v

# 2. Train and evaluate on PhysioNet 2012 (auto-downloads verified official archive)
python scripts/train.py \
  --data data/P12data.zip --download \
  --split-id 1 --seeds 42 43 44 --device cuda \
  --config configs/p12_default.json \
  --output runs/p12_split1

# 3. Full 5-split benchmark or 5 three-seed ablations
bash scripts/run_p12_5split.sh data/P12data.zip cuda runs/p12_5split
bash scripts/run_p12_ablations.sh data/P12data.zip cuda runs/p12_ablations
```

### Evaluate a checkpoint or use TempoSet on custom datasets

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

# train_dict: values [N, T, C], mask [N, T, C], time [N, T], y [N]
stats = fit_train_stats(train_dict)
model = TempoSet(
    stats,
    n_channels=train_dict["values"].shape[-1],
    horizon=48.0,
    signed_log=False,  # True for signed sensors (e.g., IMU)
    num_classes=1,     # 1 for binary; K > 1 for multi-class
)
logits = model(values_tensor, mask_tensor, time_tensor)["logit"]
```

<details>
<summary><b>Additional P12 Figures (Module Ablations & Deletion Geometry Profiles)</b></summary>

![P12 module ablations and exploratory development variants](docs/figures/ablations.png)

*Left: three-seed Split 1 AUPRC deltas when removing one module at a time (sequence convolutions and pairwise relations deliver the largest consistent gains). Right: exploratory development variants on Split 1.*

![P12 matched-budget deletion profiles](docs/figures/corruption_profiles.png)

*Five-split mean AUPRC and AUROC across matched observation-cell deletion budgets (`0%`, `10%`, `30%`, `50%`) for random-point, contiguous-block, and whole-channel deletion.*

Regenerate all PNG and SVG figures from `docs/benchmark_summary.json` (see [docs/README.md](docs/README.md)):

```bash
python -m pip install -e ".[figures]"
python scripts/plot_figures.py
```

</details>

<details>
<summary><b>Repository Layout</b></summary>

```text
temposet/
  model.py           # Dual-path encoder, pairwise relations, set attention, readout
  features.py        # Observed-only compaction and robust normalization
  losses.py          # Dual-rate blackout augmentation, ranking and EMA alignment
  engine.py          # Training, validation selection, checkpoints and evaluation
  corruptions.py     # Matched-budget point, block and whole-channel deletion
  data/p12.py        # Official Figshare P12 dynamic-only loader and train-only stats
  assets/            # Reference SHA-256 checksums for 27 P12 Split 1 deletion plans
scripts/             # Training, checkpoint evaluation, ablations, pair export, plotting
configs/             # Audited P12 default and ablation JSON configs
tests/               # Synthetic CPU unit tests
checkpoints/         # Checkpoint format notes and local evaluation guide
docs/                # Aggregate benchmark summary JSON and PNG/SVG figures
```

*(Split 1 was used for architecture development; Splits 2–5 evaluate the frozen configuration across the remaining official P12 splits of the same cohort. Local baseline comparisons evaluate complete end-to-end systems with their respective training objectives.)*

</details>

## Citation

If you use TempoSet in your research, please cite this repository (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{wang2026temposet,
  author  = {Wang, Zhenyu and Wang, Luobin and Zhuang, Wenyu},
  title   = {{TempoSet: Learning from Remaining Channels under Sensor Blackout}},
  year    = {2026},
  url     = {https://github.com/zhenyu-02/TempoSet}
}
```

## License

Code is released under the [MIT License](LICENSE). Third-party dependencies and datasets remain under their respective licenses.
