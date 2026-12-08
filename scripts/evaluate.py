#!/usr/bin/env python3
"""Evaluate a saved TempoSet checkpoint on clean + all 27 fixed P12 corruption plans.

Example:
    python scripts/evaluate.py --checkpoint checkpoints/p12_split1_seed44.pt --data data/P12data.zip --split-id 1 --output runs/eval_s1
"""
import argparse
import json
from pathlib import Path
import numpy as np

from temposet.data.p12 import download_p12, load_p12
from temposet.engine import final_test, load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to saved best.pt checkpoint")
    p.add_argument("--data", type=Path, default=Path("data/P12data.zip"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--split-id", type=int, choices=range(1, 6), default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()

    if args.download:
        download_p12(args.data)
    parts, _, _ = load_p12(args.data, split_id=args.split_id)
    model, ckpt = load_checkpoint(args.checkpoint, device=args.device)

    report = final_test(
        model,
        parts["test"],
        output=args.output,
        split_id=args.split_id,
        synthetic=False,
        batch_size=args.batch_size,
        device=args.device,
    )

    print("\n=== TempoSet 27-Plan Evaluation Summary ===")
    print(f"Checkpoint : {args.checkpoint} ({sum(x.numel() for x in model.parameters()):,} params)")
    s = report["summary"]
    print(f"Clean      : AUPRC = {s['clean']*100:.2f}% | AUROC = {s['clean_auroc']*100:.2f}%")
    for mode in ("random", "block", "channel"):
        vals = []
        for rate in (0.1, 0.3, 0.5):
            ap = np.mean([r["auprc"] for r in report["rows"] if r["mode"] == mode and abs(r["target_rate"] - rate) < 1e-6])
            vals.append(f"{int(rate*100)}%={ap*100:.2f}%")
        print(f"{mode:10s} : " + " | ".join(vals))
    print(f"Saved full diagnostics to {args.output / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
