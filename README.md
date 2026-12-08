# TempoSet

[English](README.md) | [简体中文](README.zh-CN.md)

**TempoSet** is a compact (**~390K parameters**), pretraining-free, observed-only temporal-set network for irregular multivariate time-series (IMTS) classification using **dynamic observations only (zero static covariates)**. Trained from scratch in minutes on a single GPU, it reaches top-tier clean accuracy across standard IMTS benchmarks while maintaining high resilience when entire sensor channels go offline.

### Highlights

- **No pretraining, zero static covariates, ~390K params**: `392,916` (P12) / `391,984` (P19) / `385,239` (PAM) parameters trained from scratch (~5.3 min/run on a single L4 GPU), with **exact `0.00` invariance** to unobserved cells and inserted empty rows.
- **P12 ICU Mortality (5 official splits, 36 dynamic channels)**: **57.55% Clean AUPRC / 87.33% AUROC**; outperforms our same-protocol ICLR'26 GARLIC reproduction on Split 1 by **+5.08 pp** (Clean), **+8.32 pp** (30% whole-channel blackout), and **+5.33 pp** (50% blackout), retaining **49.48% AUPRC** even after losing half of all observations by whole channels.
- **P19 ICU Sepsis (5 official splits, 95% missing, 4.19% positive)**: **60.39% Clean AUPRC / 90.63% AUROC** — surpassing author-reported GARLIC (`55.29%`), TimeCHEAT (`56.1%`), MTM (`58.3%`), and SPECTRA (`59.4%`) — while sustaining **52.88% / 48.98% AUPRC** under 30% / 50% whole-channel blackout.
- **PAMAP2 Activity Recognition (5 official splits, 17 signed IMU sensors)**: **96.55% Accuracy / 97.07% Macro-F1** (ahead of TimeCHEAT, ViTST, and Raindrop by `+8.05 pp`); loses only **−1.54 pp F1** at 30% blackout and holds **92.35% F1 (90.90% Acc)** at 50% whole-channel blackout.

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
| **TempoSet (Ours)** | **2026** | **No** | **No / No** | **57.55 / 87.33** | **60.39 / 90.63** | **96.55 / 97.07** | **~390K params, single GPU** |

*\* Hi-Patch evaluates P12 on length-of-stay labels. † Author-reported GARLIC uses a different split/preprocessing than our dynamic-only, training-only-normalized Split 1 reproduction (`50.61%` AUPRC).*

Trained strictly from scratch (**~390K parameters**, **zero static covariates**), **TempoSet** ranks in the top tier of pretraining-free IMTS networks across all three benchmarks—outperforming GARLIC, TimeCHEAT, MTM, and SPECTRA on P19—while delivering strong resilience under whole-channel sensor loss. Methods relying on pretrained vision/language backbones (e.g., ViRe, ViTST) or static clinical covariates operate under different input/compute budgets and are listed for reference.

### 2. Whole-Channel Blackout Robustness

**Same-protocol P12 Split 1 comparison** (identical 36 dynamic channels, training-only normalization, 27 fixed deletion plans):

| Method (P12, dynamic-only) | Clean AUPRC (%) | 30% Ch. AUPRC (%) | 50% Ch. AUPRC (%) | Clean AUROC (%) |
|---|---:|---:|---:|---:|
| Raindrop (Split 1, 1 seed) | 44.12 | 37.84 | 33.11 | — |
| GARLIC (Split 1, 2-seed mean) | 50.61 | 43.24 | 41.51 | 84.90 |
| **TempoSet (Split 1, 3-seed mean)** | **55.69 ± 1.31** | **51.56 ± 1.00** | **46.84 ± 0.90** | **88.27 ± 0.26** |
| **TempoSet (5 official splits, 15 runs)** | **57.55 ± 2.13** | **52.51 ± 1.26** | **49.48 ± 2.25** | **87.33 ± 1.33** |

**Five-split whole-channel blackout across all three datasets** (same frozen architecture, no cross-dataset hyperparameter search, `signed_log=True` for PAM IMU):

| Dataset (5 official splits) | Metric | Clean | 10% Ch. | 30% Ch. | 50% Ch. |
|---|---|---:|---:|---:|---:|
| **P12** (36 ch, 3 seeds/split) | AUPRC / AUROC (%) | **57.55 / 87.33** | 53.90 / 85.35 | **52.51 / 84.75** | **49.48 / 83.43** |
| **P19** (34 ch, 1 seed/split) | AUPRC / AUROC (%) | **60.39 / 90.63** | 56.03 / 88.91 | **52.88 / 87.33** | **48.98 / 85.15** |
| **PAM** (17 IMU ch, 1 seed/split) | Acc / Macro-F1 (%) | **96.55 / 97.07** | 95.88 / 96.56 | **94.63 / 95.53** | **90.90 / 92.35** |

![P12 local system comparison and five-split results](docs/figures/results.png)

## How TempoSet Works

1. **Observed-only compaction & robust normalization** (`temposet/features.py`): packs each channel's valid timestamps chronologically without padding holes and applies training-only IQR `asinh` and `[p1, p99]` trimmed $z$-scaling, guaranteeing exact `0.00` invariance to unobserved cells and empty rows.
2. **Dual-path channel encoder** (`temposet/model.py`): combines a lightweight causal GLU Conv1d branch (`3.0K` params) with a 26-statistic channel-FiLM branch (`18.9K` params).
3. **Co-present pairwise log-ratio attention** (`temposet/model.py`): computes scale-preserving log-ratio and co-abnormality edge features across co-present channels, feeding a 3-layer edge-biased Set Transformer and 4-query PMA readout.
4. **Dual-head blackout training** (`temposet/losses.py`): pairs a physiological content head with a routine-absence-gated missingness head, trained jointly across clean and dual-rate whole-channel deletion views (`10–40%` and `30–65%`) with shared per-channel encoding, hard-negative pairwise ranking, and an EMA teacher.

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
@software{temposet2026,
  author  = {Wang, Zhenyu},
  title   = {{TempoSet: Compact Observed-Only Temporal-Set Networks for Irregular Multivariate Time-Series Classification}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhenyu-02/TempoSet}
}
```

## License

Code is released under the [MIT License](LICENSE). Third-party dependencies and datasets remain under their respective licenses.
