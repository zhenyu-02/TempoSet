#!/usr/bin/env python3
"""Exact stay-level paired bootstrap 95% percentile CI for 50% whole-channel deletion archives.

In each bootstrap resample b = 1..B over test stays (with replacement), computes each model's
mean metric across all provided (seed x 3 test deletion repeats) prediction arrays on the same
resampled stay indices, takes the paired difference Delta_b = M_A(b) - M_B(b), and reports the
percentile 95% confidence interval (capturing test-stay sampling uncertainty for fixed checkpoints).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def fast_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tie-exact Average Precision matching sklearn.metrics.average_precision_score to ~1e-16."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    n_pos = int(y_sorted.sum())
    if n_pos == 0:
        return float("nan")
    distinct = np.flatnonzero(np.diff(s_sorted))
    thr_idx = np.r_[distinct, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[thr_idx]
    prec = tps / (thr_idx + 1)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def fast_macro_f1(y_true: np.ndarray, pred_cls: np.ndarray, n_classes: int = 8) -> float:
    f1s = []
    for c in range(n_classes):
        yt = y_true == c
        yp = pred_cls == c
        tp = int(np.sum(yt & yp))
        denom = int(np.sum(yt) + np.sum(yp))
        f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def load_preds(npz_paths: list[Path], mode: str = "channel", rate: float = 0.5, binary: bool = True,
               require_stay_ids: bool = False):
    ys = None
    ref_ids = None
    preds = []
    for p in npz_paths:
        z = np.load(p, allow_pickle=False)
        y = z["y"].astype(np.int64).reshape(-1)
        has_ids = "stay_ids" in z
        if require_stay_ids and not has_ids:
            raise ValueError(f"Missing stay_ids array in {p}; omit --require-stay-ids for legacy archives.")
        ids = z["stay_ids"].astype(str).reshape(-1) if has_ids else None
        if ids is not None and len(set(ids.tolist())) != len(ids):
            raise ValueError(f"Duplicate stay_ids found in {p}.")
        order = None
        if ys is None:
            ys = y
            ref_ids = ids
        else:
            if (ref_ids is None) != (ids is None):
                raise ValueError(f"Inconsistent stay_ids presence across archives ({p}).")
            if ref_ids is not None:
                if not np.array_equal(ref_ids, ids):
                    if len(ref_ids) != len(ids) or set(ref_ids.tolist()) != set(ids.tolist()):
                        raise ValueError(f"Stay ID set mismatch in {p}; cannot pair predictions.")
                    idx_map = {sid: i for i, sid in enumerate(ids.tolist())}
                    order = np.asarray([idx_map[sid] for sid in ref_ids.tolist()], dtype=np.int64)
                    y = y[order]
            if not np.array_equal(ys, y):
                raise ValueError(f"Ground-truth label mismatch in {p}")
        for r in range(3):
            k = f"{mode}_{rate}_{r}" if f"{mode}_{rate}_{r}" in z else f"{mode}:{rate}:{r}"
            arr = z[k]
            if order is not None:
                arr = arr[order]
            preds.append(arr.astype(np.float64).reshape(-1) if binary else np.argmax(arr, axis=-1).astype(np.int64))
    return ys, ref_ids, preds


def paired_bootstrap(paths_a: list[Path], paths_b: list[Path], mode: str = "channel", rate: float = 0.5,
                     binary: bool = True, n_classes: int = 8, B: int = 2000, seed: int = 2026,
                     require_stay_ids: bool = False) -> dict:
    y_a, ids_a, pa = load_preds(paths_a, mode=mode, rate=rate, binary=binary, require_stay_ids=require_stay_ids)
    y_b, ids_b, pb = load_preds(paths_b, mode=mode, rate=rate, binary=binary, require_stay_ids=require_stay_ids)
    if (ids_a is None) != (ids_b is None):
        raise ValueError("Cannot mix archives with and without stay_ids.")
    if ids_a is not None and not np.array_equal(ids_a, ids_b):
        if len(ids_a) != len(ids_b) or set(ids_a.tolist()) != set(ids_b.tolist()):
            raise ValueError("Model A and Model B test stay_ids do not match.")
        idx_map = {sid: i for i, sid in enumerate(ids_b.tolist())}
        order = np.asarray([idx_map[sid] for sid in ids_a.tolist()], dtype=np.int64)
        y_b = y_b[order]
        pb = [p[order] for p in pb]
    if not np.array_equal(y_a, y_b):
        raise ValueError("Model A and Model B test labels do not match.")
    fn = fast_ap if binary else (lambda yt, yp: fast_macro_f1(yt, yp, n_classes=n_classes))
    obs_a = float(np.mean([fn(y_a, p) for p in pa])) * 100.0
    obs_b = float(np.mean([fn(y_b, p) for p in pb])) * 100.0
    rng = np.random.default_rng(seed)
    n = len(y_a)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        yb = y_a[idx]
        ma = np.mean([fn(yb, p[idx]) for p in pa])
        mb = np.mean([fn(yb, p[idx]) for p in pb])
        diffs[b] = (ma - mb) * 100.0
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return dict(obs_a=obs_a, obs_b=obs_b, diff_pp=obs_a - obs_b, ci95=(float(lo), float(hi)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", nargs="+", type=Path, required=True, help="Model A per_repeat_preds.npz files")
    ap.add_argument("--b", nargs="+", type=Path, required=True, help="Model B per_repeat_preds.npz files")
    ap.add_argument("--mode", default="channel", choices=["random", "block", "channel"])
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--multiclass", action="store_true")
    ap.add_argument("--n-classes", type=int, default=8)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--require-stay-ids", action="store_true", help="Fail if stay_ids array is missing.")
    args = ap.parse_args()
    res = paired_bootstrap(
        args.a, args.b, args.mode, args.rate, not args.multiclass, args.n_classes, args.B, args.seed,
        require_stay_ids=args.require_stay_ids,
    )
    print(
        f"A={res['obs_a']:.2f}% vs B={res['obs_b']:.2f}% | "
        f"Delta={res['diff_pp']:+.2f} pp | 95% CI [{res['ci95'][0]:+.2f}, {res['ci95'][1]:+.2f}]"
    )


if __name__ == "__main__":
    main()
