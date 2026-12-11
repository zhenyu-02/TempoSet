#!/usr/bin/env python3
"""Train and evaluate TempoSet on PhysioNet 2012, PhysioNet 2019, or PAMAP2 (official splits 1..5).

Examples:
    python scripts/train.py --dataset p12 --data data/P12data.zip --download --split-id 1 --device cuda --output runs/p12_s1
    python scripts/train.py --dataset p19 --data data/P19data.zip --download --split-id 1 --device cuda --output runs/p19_s1
    python scripts/train.py --dataset pam --data data/PAMdata.zip --download --split-id 1 --device cuda --output runs/pam_s1
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temposet.data import download_any, load_any
from temposet.engine import run_session


DEFAULT_DATA = {
    "p12": Path("data/P12data.zip"),
    "p19": Path("data/P19data.zip"),
    "pam": Path("data/PAMdata.zip"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["p12", "p19", "pam"], default="p12", help="Benchmark dataset")
    p.add_argument("--data", type=Path, default=None, help="Path to official dataset archive (defaults by --dataset)")
    p.add_argument("--download", action="store_true", help="Download official dataset archive if missing")
    p.add_argument("--split-id", type=int, choices=range(1, 6), default=1, help="Official split (1..5)")
    p.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--config", type=Path, help="Optional JSON model config (single dict or list of sweep configs)")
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
    for flag, default_val in (
        ("use_seq", True),
        ("use_stat", True),
        ("use_set_attn", True),
        ("use_pma", True),
        ("use_pair", True),
        ("use_miss_head", True),
        ("use_miss_gate", False),
        ("use_ema_align", False),
        ("use_rank", False),
        ("use_miss_iso", False),
    ):
        p.add_argument("--" + flag.replace("_", "-"), action=argparse.BooleanOptionalAction, default=default_val)
    return p.parse_args()


def main():
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")
    data_path = args.data or DEFAULT_DATA[args.dataset]
    if args.download:
        download_any(args.dataset, data_path)

    parts, stats, metadata = load_any(args.dataset, data_path, split_id=args.split_id)

    ds_model_kwargs = dict(
        n_channels=int(metadata["n_channels"]),
        horizon=float(stats.get("horizon", 48.0)),
        signed_log=bool(stats.get("signed_values", False)),
        num_classes=int(metadata.get("n_classes", 1)),
    )

    if args.config is not None:
        raw_cfg = json.loads(args.config.read_text())
        raw_list = raw_cfg if isinstance(raw_cfg, list) else [raw_cfg]
        configs = [{**ds_model_kwargs, **c} for c in raw_list]
    else:
        configs = [
            dict(
                name="temposet",
                d_model=args.d_model,
                nhead=args.nhead,
                num_layers=args.num_layers,
                dropout=args.dropout,
                drop_path=args.drop_path,
                use_seq=args.use_seq,
                use_stat=args.use_stat,
                use_miss_gate=args.use_miss_gate,
                use_ema_align=args.use_ema_align,
                use_set_attn=args.use_set_attn,
                use_pma=args.use_pma,
                use_pair=args.use_pair,
                use_miss_head=args.use_miss_head,
                use_rank=args.use_rank,
                use_miss_iso=args.use_miss_iso,
                **ds_model_kwargs,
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
