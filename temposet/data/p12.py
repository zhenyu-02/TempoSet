"""Pinned PhysioNet 2012 (P12) dynamic-only loader and training-only statistics.

PTdict_list is a monolithic pickle containing static fields. DynamicProjectionUnpickler
skips all 23,976 static/extended_static payloads at the bytecode level without decoding
or materializing them (static_fields_decoded = 0).
"""
import hashlib
import io
import json
import pickle
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

MD5 = "ec95a6cae6077e4e7bd14c3b1719ddb8"
SPLIT1_SHA = "bbc265035646548c74f0e16f2ef6a88213df676d885a5ae18b9672de9e54817d"
DOWNLOAD_URL = "https://ndownloader.figshare.com/files/34683085"
CHANNELS = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR",
    "K", "Lactate", "MAP", "MechVent", "Mg", "NIDiasABP", "NIMAP", "NISysABP",
    "Na", "PaCO2", "PaO2", "Platelets", "RespRate", "SaO2", "SysABP", "Temp",
    "TroponinI", "TroponinT", "Urine", "WBC", "pH",
]


def file_hash(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


class DynamicProjectionUnpickler(pickle._Unpickler):
    """Byte-level pickle filter discarding all static fields before decoding."""

    dispatch = pickle._Unpickler.dispatch.copy()
    skipped_fields = 0

    def skip_static(self):
        first = self.read(1)
        if first in (b"h", b"j"):
            self.read(1 if first == b"h" else 4)
            return
        if first not in (b"(", b"]"):
            raise ValueError("Unexpected static serialization; refusing to decode it.")
        closing = b"t" if first == b"(" else b"e"
        while True:
            op = self.read(1)
            if op == closing:
                return
            if op in (b"(", b"]", b"N", b"\x88", b"\x89"):
                continue
            if op in (b"G", b"J", b"K", b"M"):
                self.read({b"G": 8, b"J": 4, b"K": 1, b"M": 2}[op])
            elif op in (b"q", b"r"):
                size = 1 if op == b"q" else 4
                idx = int.from_bytes(self.read(size), "little")
                self.memo[idx] = None
            elif op in (b"h", b"j"):
                self.read(1 if op == b"h" else 4)
            else:
                raise ValueError(f"Unsupported static opcode {op!r}")

    def after_key(self):
        if self.stack and isinstance(self.stack[-1], str) and self.stack[-1] in ("static", "extended_static"):
            op = self.read(1)
            if op in (b"q", b"r"):
                idx = int.from_bytes(self.read(1 if op == b"q" else 4), "little")
                self.memo[idx] = self.stack[-1]
            else:
                raise ValueError("Expected static key memo in pinned archive.")
            self.skip_static()
            self.append(None)
            self.skipped_fields += 1

    def load_unicode_key(self):
        pickle._Unpickler.load_binunicode(self)
        self.after_key()

    def load_get_key(self):
        pickle._Unpickler.load_binget(self)
        if self.stack and isinstance(self.stack[-1], str) and self.stack[-1] in ("static", "extended_static"):
            self.skip_static()
            self.append(None)
            self.skipped_fields += 1

    def load_long_get_key(self):
        pickle._Unpickler.load_long_binget(self)
        if self.stack and isinstance(self.stack[-1], str) and self.stack[-1] in ("static", "extended_static"):
            self.skip_static()
            self.append(None)
            self.skipped_fields += 1

    dispatch[pickle.BINUNICODE[0]] = load_unicode_key
    dispatch[pickle.BINGET[0]] = load_get_key
    dispatch[pickle.LONG_BINGET[0]] = load_long_get_key


def read_dynamic_records(blob):
    stream = io.BytesIO(blob)
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError("Pinned NPY format changed.")
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != (11988,) or dtype != np.dtype("O"):
        raise ValueError("Pinned record shape changed.")
    reader = DynamicProjectionUnpickler(stream, encoding="ASCII")
    records = reader.load()
    if reader.skipped_fields != 2 * len(records):
        raise ValueError("Not every static field was discarded.")
    return [{k: r[k] for k in ("arr", "time", "length", "id")} for r in records], reader.skipped_fields


def download_p12(path):
    """Download the official Figshare P12 archive and verify MD5 checksum."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        with urllib.request.urlopen(DOWNLOAD_URL, timeout=120) as r, temporary.open("wb") as f:
            while b := r.read(2**20):
                f.write(b)
        if file_hash(temporary, "md5") != MD5:
            raise ValueError("Downloaded archive MD5 mismatch.")
        temporary.replace(path)
    return path


def fit_train_stats(train):
    """Fit robust channel normalization & routine-absence statistics strictly on training data.

    Uses true interquartile range (fixing 30x pH / 34x FiO2 outlier scaling blindness)
    and [p1, p99] trimmed mean/std. Never accesses labels, validation, or test splits.
    """
    v, m = train["values"], train["mask"].astype(bool)
    n_channels = v.shape[-1]
    stats = {k: [] for k in ("median", "iqr", "mean", "std")}
    for c in range(n_channels):
        x = v[..., c][m[..., c]].astype(np.float64)
        if len(x):
            q01, q25, median, q75, q99 = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])
            trimmed = x[(x >= q01) & (x <= q99)]
            if len(trimmed) < 2:
                trimmed = x
            mean, sd = trimmed.mean(), trimmed.std()
            iqr_raw = q75 - q25
            iqr_val = iqr_raw if iqr_raw > 1e-4 else max(sd * 0.5, 1e-4)
        else:
            median = mean = 0.0
            iqr_val = sd = 1.0
        for key, value in zip(stats, (median, iqr_val, mean, max(sd, 1e-4))):
            stats[key].append(value)
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
    alive = m.any(1)
    pi = alive.mean(0).astype(np.float32)
    stats["pi"] = pi
    w = pi**4
    w = w / max(float(w.sum()), 1e-6)
    rb = (w * (~alive)).sum(1)
    stats["r0"] = np.asarray(np.quantile(rb, 0.95), dtype=np.float32)
    return stats


def load_p12(path, split_id=1):
    """Load official PhysioNet 2012 split (1..5) with zero static fields and train-only stats."""
    if split_id not in range(1, 6):
        raise ValueError("split_id must be 1..5")
    if file_hash(path, "md5") != MD5:
        raise ValueError("Archive MD5 mismatch BEFORE unpickling.")
    with zipfile.ZipFile(path) as z:
        def blob(name):
            matches = [n for n in z.namelist() if Path(n).name == name and "__MACOSX" not in n]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous/missing {name}")
            return z.read(matches[0])

        def load(name):
            return np.load(io.BytesIO(blob(name)), allow_pickle=True)

        split_bytes = blob(f"phy12_split{split_id}.npy")
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        if split_id == 1 and split_sha != SPLIT1_SHA:
            raise ValueError("Official split1 checksum mismatch.")
        splits = tuple(np.asarray(s, dtype=np.int64) for s in np.load(io.BytesIO(split_bytes), allow_pickle=True))
        if [len(s) for s in splits] != [9590, 1199, 1199] or not np.array_equal(
            np.sort(np.concatenate(splits)), np.arange(11988)
        ):
            raise ValueError("Splits must be disjoint, complete official 80/10/10.")
        if load("ts_params.npy").tolist() != CHANNELS:
            raise ValueError("Exact 36 dynamic channel order mismatch.")
        records, skipped = read_dynamic_records(blob("PTdict_list.npy"))
        outcomes = load("arr_outcomes.npy")

    y = outcomes[:, -1].astype(np.int64)
    if outcomes.shape != (11988, 6) or not np.isin(y, [0, 1]).all() or y.sum() != 1707:
        raise ValueError("Unexpected mortality labels.")
    if any(str(r["id"]) != str(int(o[0])) for r, o in zip(records, outcomes)):
        raise ValueError("Record/outcome ID mismatch.")

    v = np.stack([r["arr"] for r in records]).astype(np.float32)
    t = np.stack([r["time"] for r in records]).reshape(len(y), -1).astype(np.float32) / 60.0
    if v.shape != (11988, 215, 36):
        raise ValueError("Unexpected dynamic tensor shape.")
    lengths = np.array([int(r["length"]) for r in records])
    if not ((lengths > 0) & (lengths <= 215)).all():
        raise ValueError("Bad source lengths.")
    source_rows = np.arange(215)[None, :] < lengths[:, None]
    for i, length in enumerate(lengths):
        order = np.argsort(t[i, :length], kind="stable")
        v[i, :length], t[i, :length] = v[i, :length][order], t[i, :length][order]

    m = (v > 0) & source_rows[..., None]
    v = np.where(m, v, 0.0)
    observed_rows = m.any(-1)
    if not np.isfinite(v).all() or not ((t[observed_rows] >= 0) & (t[observed_rows] <= 48)).all():
        raise ValueError("Nonfinite/out-of-horizon dynamic observations.")

    parts = {
        name: dict(
            values=v[idx],
            mask=m[idx],
            time=t[idx],
            y=y[idx],
            ids=np.asarray([records[i]["id"] for i in idx]).astype(str),
        )
        for name, idx in zip(("train", "val", "test"), splits)
    }
    stats = fit_train_stats(parts["train"])
    meta = dict(
        kind="real_p12",
        archive_md5=MD5,
        split_id=split_id,
        split_sha256=split_sha,
        sizes={k: len(p["y"]) for k, p in parts.items()},
        channels=CHANNELS,
        skipped_static_fields=skipped,
        static_fields_decoded=0,
        train_indices_sha256=hashlib.sha256(splits[0].tobytes()).hexdigest(),
        normalization_fit="training observed cells only; no y",
        time_unit="hours",
    )
    return parts, stats, meta
