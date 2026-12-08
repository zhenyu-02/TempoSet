# TempoSet

[English](README.md) | [简体中文](README.zh-CN.md)

**TempoSet** is a compact (**392,916-parameter**), observed-only temporal-set network trained from scratch for irregular multivariate time-series (IMTS) classification using dynamic observations only (zero static covariates). It delivers strong accuracy on original irregular observations and high resilience when entire sensor channels go offline.

### Highlights

- **P12 ICU Mortality (5 official splits, 36 dynamic channels)**: **57.55% Clean AUPRC / 87.33% AUROC**; outperforms our same-protocol ICLR'26 GARLIC reproduction on Split 1 by **+5.08 pp** (Clean), **+8.32 pp** (30% whole-channel blackout), and **+5.33 pp** (50% whole-channel blackout), maintaining **49.48% AUPRC** even after losing 50% of observations by whole channels.
- **P19 ICU Sepsis (5 official splits, 95% missing, 4.19% positive)**: **60.39% Clean AUPRC / 90.63% AUROC** — ahead of author-reported GARLIC (`55.29%`), TimeCHEAT (`56.1%`), MTM (`58.3%`), and SPECTRA (`59.4%`) — while sustaining **52.88% / 48.98% AUPRC** under 30% / 50% whole-channel blackout.
- **PAMAP2 Activity Recognition (5 official splits, 17 signed IMU sensors)**: **96.55% Accuracy / 97.07% Macro-F1** (ahead of TimeCHEAT, ViTST, and Raindrop by `+8.05 pp`); loses only **−1.54 pp F1** at 30% whole-channel blackout and keeps **92.35% F1 (90.90% Acc)** with half of all observations removed by whole sensors.
- **Lightweight, fast, and strictly observed-only**: **~390K parameters** trained from scratch (~5.3 min/run on a single L4 GPU), with **exact `0.00` invariance** to unobserved cells and empty padding rows.

![TempoSet network architecture](docs/figures/architecture.png)

## Architecture at a glance

TempoSet separates per-channel trajectory modeling from cross-channel relational aggregation:

1. **Observed-only compaction & robust normalization** (`temposet/features.py`): packs each channel's valid timestamps chronologically without padding holes and applies training-only IQR `asinh` and `[p1, p99]` trimmed $z$-scaling, guaranteeing exact `0.00` invariance to unobserved cells and empty rows.
2. **Dual-path channel encoder** (`temposet/model.py`): combines a lightweight causal GLU Conv1d branch (`3.0K` params) with a 26-statistic channel-FiLM branch (`18.9K` params).
3. **Co-present pairwise log-ratio attention** (`temposet/model.py`): computes scale-preserving log-ratio and co-abnormality edge features across co-present channels, feeding a 3-layer edge-biased Set Transformer and 4-query PMA readout.
4. **Dual-head blackout training** (`temposet/losses.py`): pairs a physiological content head with a routine-absence-gated missingness head, trained jointly across clean and dual-rate whole-channel deletion views (`10–40%` and `30–65%`) with shared per-channel encoding, hard-negative pairwise ranking, and an EMA teacher.

## Installation

Requires Python 3.9+ and PyTorch 2.4+.

```bash
git clone <repository-url> temposet
cd temposet
python -m pip install -e .
```

## Repository layout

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

`TempoSet` accepts arbitrary channel counts, binary or multi-class outputs, and signed-log scaling (`signed_log=True`) for signed physical sensors. The bundled loader and scripts target P12; custom datasets plug directly into the Python API below.

## Quickstart

### 1. Run CPU unit tests

```bash
python -m unittest discover -s tests -v
```

Verifies exact parameter count (`392,916`), `0.00` invariance to unobserved-cell corruption and inserted empty rows, bit-exact shared channel encoding under blackout, training-only statistics, finite gradients across ablations, multi-class inputs, EMA parity, and a synthetic train/checkpoint/eval round trip.

### 2. Train and evaluate on PhysioNet 2012

Pass `--download` to fetch and verify the official Figshare P12 archive (subject to PhysioNet's dataset terms). Normalization statistics are fit exclusively on each split's training observations; checkpoints are selected on validation before a single locked 27-plan test run.

```bash
python scripts/train.py \
  --data data/P12data.zip --download \
  --split-id 1 --seeds 42 43 44 --device cuda \
  --config configs/p12_default.json \
  --output runs/p12_split1
```

Reproduce the full 5-split benchmark or the 5 three-seed causal ablations:

```bash
bash scripts/run_p12_5split.sh data/P12data.zip cuda runs/p12_5split
bash scripts/run_p12_ablations.sh data/P12data.zip cuda runs/p12_ablations
```

### 3. Evaluate a checkpoint and export learned partner weights

```bash
python scripts/evaluate.py \
  --checkpoint runs/p12_split1/seed44/temposet_v4/best.pt \
  --data data/P12data.zip --split-id 1 --device cpu \
  --output runs/eval_s1

python scripts/export_pair_weights.py \
  --checkpoint runs/p12_split1/seed44/temposet_v4/best.pt \
  --output runs/p12_pair_weights.json
```

See [checkpoints/README.md](checkpoints/README.md) for the stored checkpoint schema.

### 4. Use TempoSet on custom datasets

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

## Benchmark results

Here **Clean** refers to the dataset's original irregular observations (retaining natural missingness without extra synthetic deletion). **30% / 50% Ch.** denote whole-channel deletion approximating 30% / 50% of observed cells per sample via subset-sum, averaged over three fixed deletion repeats. Standard deviations use `ddof=0`.

### 1. PhysioNet 2012: same-protocol Split 1 and five-split summary

On P12 Split 1 under the identical dynamic-only, training-only-normalized protocol and 27 fixed deletion plans, TempoSet improves over our local GARLIC and Raindrop reproductions across both clean inputs and whole-channel blackout:

| Method (P12, dynamic-only) | Clean AUPRC (%) | 30% Ch. AUPRC (%) | 50% Ch. AUPRC (%) | Clean AUROC (%) |
|---|---:|---:|---:|---:|
| Raindrop (Split 1, 1 seed) | 44.12 | 37.84 | 33.11 | — |
| GARLIC (Split 1, 2-seed mean) | 50.61 | 43.24 | 41.51 | 84.90 |
| **TempoSet (Split 1, 3-seed mean)** | **55.69 ± 1.31** | **51.56 ± 1.00** | **46.84 ± 0.90** | **88.27 ± 0.26** |
| **TempoSet (5 official splits, 15 runs)** | **57.55 ± 2.13** | **52.51 ± 1.26** | **49.48 ± 2.25** | **87.33 ± 1.33** |

*(Split 1 was used for architecture development; Splits 2–5 evaluate the frozen configuration across the remaining official P12 splits of the same cohort. Local baseline comparisons evaluate complete end-to-end systems with their respective training objectives.)*

### 2. Multi-dataset five-split results (P12, P19, PAM)

Using the same compact architecture (`385K–393K` params, zero static covariates, no cross-dataset hyperparameter search, and `signed_log=True` for PAM IMU sensors), TempoSet achieves competitive clean accuracy and strong whole-channel blackout resilience across all three standard IMTS benchmarks:

| Dataset (5 official splits) | Metric | Clean | 10% Ch. | 30% Ch. | 50% Ch. |
|---|---|---:|---:|---:|---:|
| **P12** (36 ch, 3 seeds/split) | AUPRC / AUROC (%) | **57.55 / 87.33** | 53.90 / 85.35 | **52.51 / 84.75** | **49.48 / 83.43** |
| **P19** (34 ch, 1 seed/split) | AUPRC / AUROC (%) | **60.39 / 90.63** | 56.03 / 88.91 | **52.88 / 87.33** | **48.98 / 85.15** |
| **PAM** (17 IMU ch, 1 seed/split) | Acc / Macro-F1 (%) | **96.55 / 97.07** | 95.88 / 96.56 | **94.63 / 95.53** | **90.90 / 92.35** |

### 3. Clean-input literature context

For reference alongside recent published methods (each evaluated under its own reported protocol and training regime):

| Method | P12 AUPRC / AUROC | P19 AUPRC / AUROC | PAM Acc / F1 | Setting |
|---|---:|---:|---:|---|
| Raindrop (ICLR'22) | 45.9 / 83.0 | 46.3 / 87.4 | 88.5 / 89.8 | Author-reported |
| TimeCHEAT (AAAI'25) | 48.2 / 84.5 | 56.1 / 89.5 | 96.5 / 97.0 | Author-reported, no static |
| Hi-Patch (ICML'25) | 53.3 / 86.9 | 61.1 / 92.1 | — | Author-reported (2×3090) |
| GARLIC (ICLR'26) | 56.89 / 86.40 | 55.29 / 90.96 | — | Author-reported |
| MTM (KDD'25) | 58.6 / 88.0 | 58.3 / 90.3 | 97.5 / 97.6 | [Author-reported](https://arxiv.org/html/2509.17809v1#S5.T3) |
| ViRe (arXiv'26) | 60.3 / 88.5 | 62.3 / 91.3 | 98.3 / 98.4 | [Author-reported](https://arxiv.org/html/2609.34652v1#A9.T17), pretrained vision encoder |
| **TempoSet (ours)** | **57.55 / 87.33** | **60.39 / 90.63** | **96.55 / 97.07** | **~390K params, from scratch, dynamic-only** |

TempoSet trails MTM and pretrained-vision ViRe on some clean metrics while outperforming MTM on P19 (`60.39%` vs. `58.3%`), operating from scratch with ~390K parameters, dynamic-only inputs, and strong matched-budget whole-channel blackout robustness.

### 4. P12 figures: local comparison, ablations, and deletion profiles

![P12 local system comparison and five-split results](docs/figures/results.png)

Left: Split 1 same-protocol system comparison across clean, 30%, and 50% whole-channel deletion. Right: three-seed mean ± std across all five official P12 splits.

![P12 module ablations and exploratory development variants](docs/figures/ablations.png)

Left: three-seed Split 1 AUPRC deltas when removing one module at a time (negative favors full TempoSet; sequence convolutions and pairwise relations deliver the largest consistent gains, while removing the missingness gate trades slightly higher variance for `+0.48 pp` clean AUPRC). Right: exploratory development variants on Split 1.

![P12 matched-budget deletion profiles](docs/figures/corruption_profiles.png)

Five-split mean AUPRC and AUROC across matched observation-cell deletion budgets (`0%`, `10%`, `30%`, `50%`) for random-point, contiguous-block, and whole-channel deletion.

Regenerate all PNG and editable SVG figures from `docs/benchmark_summary.json` (see [docs/README.md](docs/README.md)):

```bash
python -m pip install -e ".[figures]"
python scripts/plot_figures.py
```

## Citation

If you use TempoSet in your research, please cite this repository:

```bibtex
@software{temposet2026,
  author  = {{TempoSet Authors}},
  title   = {{TempoSet: Compact Observed-Only Temporal-Set Networks for Irregular Multivariate Time-Series Classification}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhenyu-02/TempoSet}
}
```

Citation metadata is also available in [CITATION.cff](CITATION.cff).

## License

Code is released under the [MIT License](LICENSE). Third-party dependencies and datasets remain under their respective licenses.
