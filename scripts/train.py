#!/usr/bin/env python3
"""Train and evaluate TempoSet on PhysioNet 2012 (official splits 1..5).

Example:
    python scripts/train.py --data data/P12data.zip --download --split-id 1 --device cuda --output runs/p12_s1
"""
import argparse
import json
from pathlib import Path

from temposet.data.p12 import download_p12, load_p12
from temposet.engine import run_session


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/P12data.zip"), help="Path to official P12data.zip")
    p.add_argument("--download", action="store_true", help="Download official P12data.zip if missing")
    p.add_argument("--split-id", type=int, choices=range(1, 6), default=1, help="Official P12 split (1..5)")
    p.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--config", type=Path, help="Optional JSON model config or list of sweep configs")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=9e-4)
    p.add_argument("--weight-decay", type=float, default=3e-2)
    p.add_argument("--pos-weight", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--drop-path", type=float, default=0.08)
    for flag in (
        "use_seq",
        "use_stat",
        "use_miss_gate",
        "use_jepa",
        "use_set_attn",
        "use_pma",
        "use_pair",
        "use_rank",
        "use_miss_iso",
    ):
        p.add_argument("--" + flag.replace("_", "-"), action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")
    if args.download:
        download_p12(args.data)

    parts, stats, metadata = load_p12(args.data, split_id=args.split_id)

    if args.config is not None:
        raw_cfg = json.loads(args.config.read_text())
        configs = raw_cfg if isinstance(raw_cfg, list) else [raw_cfg]
    else:
        configs = [
            dict(
                name="temposet_v4",
                d_model=args.d_model,
                nhead=args.nhead,
                num_layers=args.num_layers,
                dropout=args.dropout,
                drop_path=args.drop_path,
                use_seq=args.use_seq,
                use_stat=args.use_stat,
                use_miss_gate=args.use_miss_gate,
                use_jepa=args.use_jepa,
                use_set_attn=args.use_set_attn,
                use_pma=args.use_pma,
                use_pair=args.use_pair,
                use_rank=args.use_rank,
                use_miss_iso=args.use_miss_iso,
            )
        ]

    training = dict(
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        pos_weight=args.pos_weight,
    )
    result = run_session(parts, stats, metadata, configs, args.seeds, args.output, training, args.device)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
