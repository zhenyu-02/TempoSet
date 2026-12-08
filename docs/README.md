# Figures and Benchmark Summary

This directory holds the aggregate P12 results (`benchmark_summary.json`) and four figures rendered in both preview PNG and editable vector SVG formats.

| Figure | PNG | Vector SVG | Scope |
|---|---|---|---|
| Architecture | [PNG](figures/architecture.png) | [SVG](figures/architecture.svg) | Default 36-channel TempoSet pipeline: compaction, dual-path encoder, pairwise log-ratio attention, PMA-4 readout, and gated dual head |
| P12 Results | [PNG](figures/results.png) | [SVG](figures/results.svg) | Split 1 local same-protocol comparison and five official split means (3 seeds/split) |
| Module Ablations | [PNG](figures/ablations.png) | [SVG](figures/ablations.svg) | Five controlled three-seed ablations on Split 1 and descriptive development variants |
| Deletion Profiles | [PNG](figures/corruption_profiles.png) | [SVG](figures/corruption_profiles.svg) | Five-split AUPRC and AUROC across matched observation-cell deletion budgets (0–50%) |

## Data schema and conventions

`benchmark_summary.json` stores aggregate metrics exported from our saved P12 experiment summaries (zero patient IDs, raw labels, or per-sample predictions):

- `runs`: `[mean, std]` in percent across seeds `{42, 43, 44}` (`ddof=0`). `ch30` and `ch50` report whole-channel deletion at 30% and 50% target observed-cell budgets, averaged over three fixed repeats.
- `corruption_profiles`: five-split `[mean, inter-split std]` (`ddof=0`) at budgets 0%, 10%, 30%, and 50% for random-point, contiguous-block, and whole-channel deletion.
- `split1_baselines`: local Split 1 dynamic-only reproductions (Raindrop 1 seed, GARLIC 2 seeds) evaluated on the same 27 deletion plans under their standard training objectives.
- `exploratory_variants`: descriptive Split 1 development checkpoints (`v1–v4`) where architecture, normalization, and training settings evolved jointly.

All ablation deltas are computed as `ablated - full` in percentage points (negative favors full TempoSet; positive favors the ablated variant). Split 1 guided model development; Splits 2–5 evaluate the frozen configuration across the remaining official P12 splits of the same patient cohort. For broader clean-input literature context including MTM and ViRe, see the [root README](../README.md#3-clean-input-literature-context).

## Regenerate figures

```bash
python -m pip install -e ".[figures]"
python scripts/plot_figures.py
```

The script reads `docs/benchmark_summary.json` directly and regenerates all four PNGs and SVGs offline with no dataset or GPU required.
