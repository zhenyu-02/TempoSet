#!/usr/bin/env python3
"""Export learned channel-agnostic pairwise partner preferences from a trained TempoSet checkpoint.

Example:
    python scripts/export_pair_weights.py --checkpoint checkpoints/p12/p12_split1_seed42.pt --output runs/pair_weights.json
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temposet.data.p12 import CHANNELS, write_json
from temposet.engine import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()

    model, _ = load_checkpoint(args.checkpoint, device="cpu")
    if not getattr(model, "use_pair", False):
        raise ValueError("This checkpoint was trained with use_pair=False.")

    logits = model.pair_rel.pair_logits.detach().cpu().float()
    n = logits.shape[0]
    names = CHANNELS if n == len(CHANNELS) else [f"ch_{i}" for i in range(n)]

    # Mask self-diagonal and softmax across partners j != i
    off_diag = ~torch.eye(n, dtype=torch.bool)
    masked = logits.masked_fill(~off_diag, -1e9)
    probs = torch.softmax(masked, dim=-1).numpy()

    top_partners = {}
    for i, name in enumerate(names):
        idx = np.argsort(-probs[i])[: args.top_k]
        top_partners[name] = [
            dict(partner=names[j], weight=round(float(probs[i, j]), 5), logit=round(float(logits[i, j]), 4))
            for j in idx
        ]

    payload = dict(
        checkpoint=str(args.checkpoint),
        rel_gate=float(model.pair_rel.rel_gate.detach().cpu().item()),
        channels=names,
        pair_logits=logits.tolist(),
        partner_probs=probs.tolist(),
        top_partners=top_partners,
    )
    write_json(args.output, payload)
    print(f"Exported {n}x{n} pairwise partner matrix (rel_gate={payload['rel_gate']:.4f}) to {args.output}")
    for key in ("PaO2", "FiO2", "HR", "SysABP", "BUN", "Creatinine", "GCS", "Urine", "pH"):
        if key in top_partners:
            row = ", ".join(f"{x['partner']} ({x['weight']:.3f})" for x in top_partners[key])
            print(f"  {key:10s} -> {row}")


if __name__ == "__main__":
    main()
