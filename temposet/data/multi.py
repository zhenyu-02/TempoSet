"""Pinned P19 & PAM loaders with dynamic-only projection and train-only normalization.

- P19: 38,803 patients, 34 dynamic physiological channels, T<=60, binary sepsis (4.19% pos).
  Static fields (`extended_static`) are strictly discarded (`static_fields_used = 0`).
- PAM: 5,333 segments, 17 IMU channels (signed values, mask = v != 0), T=600, 8 activity classes.
- Normalization stats (median, true robust IQR, [p1, p99] trimmed mean/std, pi, r0) are fit
  STRICTLY on training observed cells only, never touching labels y, val, or test.
"""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

SPECS = dict(
    p19=dict(
        md5='a201f4c29298aa9d10243b7f230e5f30',
        url='https://ndownloader.figshare.com/files/34683070',
        n_channels=34,
        n_classes=1,
        horizon=60.0,
        signed_values=False,
    ),
    pam=dict(
        md5='034e62cf7e0f54006a196fa9f90f3309',
        url='https://ndownloader.figshare.com/files/34683103',
        n_channels=17,
        n_classes=8,
        horizon=600.0,
        signed_values=True,
    ),
)

P19_CHANNELS = [
    'HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2', 'BaseExcess',
    'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos',
    'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct', 'Glucose',
    'Lactate', 'Magnesium', 'Phosphate', 'Potassium', 'Bilirubin_total',
    'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets',
]


def file_hash(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def download_dataset(dataset, path):
    spec = SPECS[dataset]
    path = Path(path)
    if path.exists() and file_hash(path, 'md5') == spec['md5']:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    req = urllib.request.Request(spec['url'], headers={'User-Agent': 'TempoSet-Multi/1.0'})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, 'wb') as out:
        while True:
            chunk = resp.read(2 ** 20)
            if not chunk:
                break
            out.write(chunk)
    if file_hash(tmp, 'md5') != spec['md5']:
        tmp.unlink(missing_ok=True)
        raise ValueError(f'{dataset.upper()} download MD5 mismatch.')
    tmp.replace(path)
    return path


def fit_train_stats(train, horizon, signed_values):
    """Strictly train-split observed cells only; zero labels, val, or test touched."""
    v, m = train['values'], train['mask'].astype(bool)
    n_ch = v.shape[-1]
    stats = {k: [] for k in ('median', 'iqr', 'mean', 'std')}
    for c in range(n_ch):
        x = v[..., c][m[..., c]].astype(np.float64)
        if len(x):
            q01, q25, median, q75, q99 = np.quantile(x, [.01, .25, .5, .75, .99])
            trimmed = x[(x >= q01) & (x <= q99)]
            if len(trimmed) < 2:
                trimmed = x
            mean, sd = trimmed.mean(), trimmed.std()
            iqr_raw = q75 - q25
            iqr_val = iqr_raw if iqr_raw > 1e-4 else max(sd * .5, 1e-4)
        else:
            median = mean = 0.
            iqr_val = sd = 1.
        for key, value in zip(stats, (median, iqr_val, mean, max(sd, 1e-4))):
            stats[key].append(value)
    stats = {k: np.asarray(val, dtype=np.float32) for k, val in stats.items()}
    alive = m.any(1)
    pi = alive.mean(0).astype(np.float32)
    stats['pi'] = pi
    w = (pi ** 4)
    w = w / max(float(w.sum()), 1e-6)
    rb = (w * (~alive)).sum(1)
    stats['r0'] = np.asarray(np.quantile(rb, .95), dtype=np.float32)
    stats['horizon'] = float(horizon)
    stats['signed_values'] = bool(signed_values)
    return stats


def _load_p19(path, split_id):
    spec = SPECS['p19']
    if file_hash(path, 'md5') != spec['md5']:
        raise ValueError('P19data.zip MD5 mismatch.')
    with zipfile.ZipFile(path) as z:
        def blob(name):
            matches = [n for n in z.namelist() if Path(n).name == name and '__MACOSX' not in n]
            if len(matches) != 1:
                raise ValueError(f'Ambiguous/missing {name}')
            return z.read(matches[0])
        labels_ts = np.load(io.BytesIO(blob('labels_ts.npy')), allow_pickle=True).tolist()
        if labels_ts[:34] != P19_CHANNELS:
            raise ValueError('P19 34 dynamic channel order mismatch.')
        split_bytes = blob(f'phy19_split{split_id}_new.npy')
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        splits = tuple(np.asarray(s, dtype=np.int64) for s in np.load(io.BytesIO(split_bytes), allow_pickle=True))
        if [len(s) for s in splits] != [31042, 3880, 3881] or not np.array_equal(
                np.sort(np.concatenate(splits)), np.arange(38803)):
            raise ValueError('P19 splits must be disjoint complete 80/10/10.')
        outcomes = np.load(io.BytesIO(blob('arr_outcomes_6.npy')), allow_pickle=True)
        y = outcomes[:, -1].astype(np.int64)
        if len(y) != 38803 or not np.isin(y, [0, 1]).all() or int(y.sum()) != 1626:
            raise ValueError('Unexpected P19 labels.')
        raw_recs = np.load(io.BytesIO(blob('PT_dict_list_6.npy')), allow_pickle=True)
        # Immediately project to dynamic fields ONLY; discard extended_static
        v = np.stack([r['arr'] for r in raw_recs]).astype(np.float32)
        t = np.stack([r['time'] for r in raw_recs]).reshape(len(y), -1).astype(np.float32)
        lengths = np.array([int(r['length']) for r in raw_recs], dtype=np.int64)
        ids = np.asarray([str(r['id']) for r in raw_recs])
        del raw_recs
    if v.shape != (38803, 60, 34):
        raise ValueError(f'Unexpected P19 tensor shape: {v.shape}')
    if not ((lengths > 0) & (lengths <= 60)).all():
        raise ValueError('Bad P19 lengths.')
    src_rows = np.arange(60)[None, :] < lengths[:, None]
    for i, length in enumerate(lengths):
        order = np.argsort(t[i, :length], kind='stable')
        v[i, :length], t[i, :length] = v[i, :length][order], t[i, :length][order]
    m = (v > 0) & src_rows[..., None]
    v = np.where(m, v, 0.)
    if not np.isfinite(v).all():
        raise ValueError('Non-finite P19 values.')
    parts = {name: dict(values=v[idx], mask=m[idx], time=t[idx], y=y[idx], ids=ids[idx])
             for name, idx in zip(('train', 'val', 'test'), splits)}
    stats = fit_train_stats(parts['train'], spec['horizon'], spec['signed_values'])
    meta = dict(
        dataset='p19', archive_md5=spec['md5'], split_id=split_id, split_sha256=split_sha,
        sizes={k: len(p['y']) for k, p in parts.items()}, n_channels=34, n_classes=1,
        channels=P19_CHANNELS, static_fields_used=0,
        train_indices_sha256=hashlib.sha256(splits[0].tobytes()).hexdigest(),
        normalization_fit='training observed cells only; no y', time_unit='hours',
    )
    return parts, stats, meta


def _load_pam(path, split_id):
    spec = SPECS['pam']
    if file_hash(path, 'md5') != spec['md5']:
        raise ValueError('PAMdata.zip MD5 mismatch.')
    with zipfile.ZipFile(path) as z:
        def blob(name):
            matches = [n for n in z.namelist() if Path(n).name == name and '__MACOSX' not in n]
            if len(matches) != 1:
                raise ValueError(f'Ambiguous/missing {name}')
            return z.read(matches[0])
        split_bytes = blob(f'PAMAP2_split_{split_id}.npy')
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        splits = tuple(np.asarray(s, dtype=np.int64) for s in np.load(io.BytesIO(split_bytes), allow_pickle=True))
        if [len(s) for s in splits] != [4266, 533, 534] or not np.array_equal(
                np.sort(np.concatenate(splits)), np.arange(5333)):
            raise ValueError('PAM splits must be disjoint complete 80/10/10.')
        outcomes = np.load(io.BytesIO(blob('arr_outcomes.npy')), allow_pickle=True)
        y = outcomes.reshape(-1).astype(np.int64)
        if len(y) != 5333 or not np.isin(y, np.arange(8)).all():
            raise ValueError('Unexpected PAM labels.')
        v = np.load(io.BytesIO(blob('PTdict_list.npy')), allow_pickle=True).astype(np.float32)
    if v.shape != (5333, 600, 17):
        raise ValueError(f'Unexpected PAM tensor shape: {v.shape}')
    if not np.isfinite(v).all():
        raise ValueError('Non-finite PAM values.')
    # PAM IMU sensors carry signed readings; missing entries are encoded as exact 0.0 (~60.3%).
    m = (v != 0.0)
    v = np.where(m, v, 0.0)
    t = np.broadcast_to(np.arange(600, dtype=np.float32)[None, :], (5333, 600)).copy()
    ids = np.asarray([f'pam_{i:05d}' for i in range(5333)])
    parts = {name: dict(values=v[idx], mask=m[idx], time=t[idx], y=y[idx], ids=ids[idx])
             for name, idx in zip(('train', 'val', 'test'), splits)}
    stats = fit_train_stats(parts['train'], spec['horizon'], spec['signed_values'])
    meta = dict(
        dataset='pam', archive_md5=spec['md5'], split_id=split_id, split_sha256=split_sha,
        sizes={k: len(p['y']) for k, p in parts.items()}, n_channels=17, n_classes=8,
        static_fields_used=0, mask_rule='v != 0.0 (signed IMU)',
        train_indices_sha256=hashlib.sha256(splits[0].tobytes()).hexdigest(),
        normalization_fit='training observed cells only; no y', time_unit='steps_0_to_599',
    )
    return parts, stats, meta


def load_dataset(dataset, path, split_id=1):
    if split_id not in range(1, 6):
        raise ValueError('split_id must be 1..5')
    if dataset == 'p19':
        return _load_p19(path, split_id)
    if dataset == 'pam':
        return _load_pam(path, split_id)
    raise ValueError(f'Unknown dataset: {dataset}')
