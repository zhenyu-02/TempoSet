"""Leak-free dynamic-only data loaders for P12, P19, and PAMAP2."""
from temposet.data.p12 import CHANNELS, download_p12, load_p12
from temposet.data.multi import P19_CHANNELS, download_dataset, load_dataset


def download_any(dataset, path):
    ds = dataset.lower()
    if ds == "p12":
        return download_p12(path)
    if ds in ("p19", "pam"):
        return download_dataset(ds, path)
    raise ValueError(f"Unknown dataset: {dataset}")


def load_any(dataset, path, split_id=1):
    ds = dataset.lower()
    if ds == "p12":
        parts, stats, meta = load_p12(path, split_id)
        stats["horizon"] = 48.0
        stats["signed_values"] = False
        meta["dataset"] = "p12"
        meta["n_classes"] = 1
        meta["n_channels"] = 36
        return parts, stats, meta
    if ds in ("p19", "pam"):
        return load_dataset(ds, path, split_id)
    raise ValueError(f"Unknown dataset: {dataset}")


__all__ = [
    "CHANNELS",
    "P19_CHANNELS",
    "download_p12",
    "load_p12",
    "download_dataset",
    "load_dataset",
    "download_any",
    "load_any",
]
