#!/usr/bin/env python3
"""Evaluate a saved TempoSet checkpoint on clean + all 27 fixed matched-budget deletion plans.

Example:
    python scripts/evaluate.py --dataset p12 --checkpoint checkpoints/p12/p12_split1_seed42.pt --data data/P12data.zip --split-id 1 --output runs/eval_s1
"""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temposet.data import download_any, load_any
from temposet.engine import final_test, load_checkpoint


DEFAULT_DATA = {
    "p12": Path("data/P12data.zip"),
    "p19": Path("data/P19data.zip"),
    "pam": Path("data/PAMdata.zip"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["p12", "p19", "pam"], default="p12")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to saved checkpoint (.pt)")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--split-id", type=int, choices=range(1, 6), default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()

    data_path = args.data or DEFAULT_DATA[args.dataset]
    if args.download:
        download_any(args.dataset, data_path)
    parts, _, _ = load_any(args.dataset, data_path, split_id=args.split_id)
    model, _ = load_checkpoint(args.checkpoint, device=args.device)

    report = final_test(
        model,
        parts["test"],
        output=args.output,
        split_id=args.split_id,
        synthetic=False,
        batch_size=args.batch_size,
        device=args.device,
        dataset=args.dataset,
    )

    print(f"\n=== TempoSet 27-Plan Evaluation Summary ({args.dataset.upper()}) ===")
    print(f"Checkpoint : {args.checkpoint} ({sum(x.numel() for x in model.parameters()):,} params)")
    s = report["summary"]
    is_binary = getattr(model, "num_classes", 1) == 1
    if is_binary:
        print(f"Clean      : AUPRC = {s['clean']*100:.2f}% | AUROC = {s['clean_auroc']*100:.2f}%")
        row_key = "auprc"
    else:
        print(f"Clean      : Macro-F1 = {s['clean_f1']*100:.2f}% | Acc = {s['clean_acc']*100:.2f}%")
        row_key = "f1"
    for mode in ("random", "block", "channel"):
        vals = []
        for rate in (0.1, 0.3, 0.5):
            sc = np.mean([r[row_key] for r in report["rows"] if r["mode"] == mode and abs(r["target_rate"] - rate) < 1e-6])
            vals.append(f"{int(rate*100)}%={sc*100:.2f}%")
        print(f"{mode:10s} : " + " | ".join(vals))
    print(f"Saved full diagnostics to {args.output / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
