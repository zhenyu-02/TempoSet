"""Observed-only per-channel canonical compaction and dual-scale robust normalization.

Input contract:
    Only observed cells (values, mask, time) enter the model. No static covariates,
    sequence lengths, or padding indicators are accepted. Unobserved/deleted cells
    and inserted empty rows produce exact 0.00e+00 difference on all feature tensors.
"""
import torch
from torch import nn

STAT_NAMES = (
    "mean std min max first last delta slope log_count first_time "
    "last_time span log_mean_dt z_mean z_last z_min z_max early_mean "
    "late_mean late_minus_early late_min late_max log_count_early "
    "log_count_late has_early has_late"
).split()


class FeatureBuilder(nn.Module):
    """Per-channel observed-only feature builder with exact 0.0 padding invariance.

    Args:
        stats: Dict of training-only channel statistics with keys
            ``('median', 'iqr', 'mean', 'std', 'pi', 'r0')``.
        n_channels: Number of dynamic channels (default 36 for P12).
        horizon: Observation horizon in the same unit as ``time`` (default 48.0 hours).
        signed_log: If True, use ``sign(v) * log1p(|v|)`` instead of ``log(clamp_min(v, 1e-4))``
            for signed physical sensors (e.g., IMU accelerometers on PAMAP2).
    """

    def __init__(self, stats, n_channels=None, horizon=48.0, signed_log=False):
        super().__init__()
        for key in ("median", "iqr", "mean", "std", "pi", "r0"):
            self.register_buffer(key, torch.as_tensor(stats[key], dtype=torch.float32).clone())
        self.n_channels = int(n_channels if n_channels is not None else self.median.numel())
        self.horizon = float(horizon)
        self.signed_log = bool(signed_log)
        w = self.pi.pow(4)
        self.register_buffer("pi_w", w / w.sum().clamp_min(1e-6))

    def forward(self, values, mask, time):
        if values.ndim != 3 or values.shape != mask.shape or values.shape[-1] != self.n_channels:
            raise ValueError(f"Expected values/mask [B, T, {self.n_channels}].")
        if values.shape[1] == 0:
            values = values.new_zeros(values.shape[0], 1, self.n_channels)
            mask = torch.zeros_like(values, dtype=torch.bool)
            time = values.new_zeros(values.shape[0], 1)

        m = mask.bool().transpose(1, 2)  # [B, C, T]
        if time.ndim == 2:
            time = time[..., None].expand_as(values)
        if time.shape != values.shape:
            raise ValueError("time must be [B, T] or [B, T, C].")

        v = torch.where(m, values.transpose(1, 2), 0.0)
        t = torch.where(m, time.transpose(1, 2), 0.0)
        count = m.sum(-1)
        alive = count > 0
        k = max(1, int(count.max().item()))

        # Canonical per-channel compaction: sort observed timestamps chronologically,
        # pushing unobserved entries to +inf and slicing to max observed length k.
        order = torch.where(m, t, torch.inf).argsort(dim=-1, stable=True)[..., :k]
        v, t, m = (x.gather(-1, order) for x in (v, t, m))
        t = torch.where(m, t, 0.0)

        # Dual-scale robust normalization (training-only IQR asinh + [p1, p99] trimmed z)
        a = torch.where(
            m,
            torch.asinh((v - self.median[None, :, None]) / self.iqr[None, :, None]),
            0.0,
        )
        z = torch.where(
            m,
            ((v - self.mean[None, :, None]) / self.std[None, :, None]).clamp(-10.0, 10.0),
            0.0,
        )

        # 8-dim observed step sequence features
        prev_a = torch.nn.functional.pad(a[..., :-1], (1, 0))
        prev_t = torch.nn.functional.pad(t[..., :-1], (1, 0))
        has_prev = m & (torch.arange(k, device=v.device) > 0)
        dt = torch.where(has_prev, (t - prev_t).clamp_min(0.0), 0.0)
        prev_a = torch.where(has_prev, prev_a, 0.0)
        delta = torch.where(has_prev, a - prev_a, 0.0)
        rate = torch.where(has_prev, torch.asinh(delta / (dt + 0.5)), 0.0)
        h = self.horizon
        t_rem = torch.where(m, (h - t) / h, 0.0)
        seq = torch.stack((a, z, t / h, dt.log1p(), delta, prev_a, t_rem, rate), -1)
        seq = torch.where(m[..., None], seq, 0.0)
        den = count.clamp_min(1)

        def avg(x, mm=m):
            return torch.where(mm, x, 0.0).sum(-1) / mm.sum(-1).clamp_min(1)

        def extreme(x, mm, maximum=False):
            fill = -torch.inf if maximum else torch.inf
            q = torch.where(mm, x, fill)
            out = q.amax(-1) if maximum else q.amin(-1)
            return torch.where(mm.any(-1), out, 0.0)

        def last(x):
            return x.gather(-1, (den - 1)[..., None]).squeeze(-1)

        # 26-dim observed multi-scale summary statistics
        mean = avg(a)
        std = avg((a - mean[..., None]).square()).clamp_min(0.0).sqrt()
        first, end = a[..., 0], last(a)
        tf, tl = t[..., 0], last(t)
        span = tl - tf
        mt = avg(t)
        tc = torch.where(m, t - mt[..., None], 0.0)
        ac = torch.where(m, a - mean[..., None], 0.0)
        slope = torch.asinh((tc * ac).sum(-1) / tc.square().sum(-1).clamp_min(1e-3))

        half_h = 0.5 * h
        early, late = m & (t <= half_h), m & (t > half_h)
        ce, cl = early.sum(-1), late.sum(-1)
        me, ml = avg(a, early), avg(a, late)

        stat = torch.stack(
            (
                mean,
                std,
                extreme(a, m),
                extreme(a, m, True),
                first,
                end,
                end - first,
                slope,
                count.log1p(),
                tf / h,
                tl / h,
                span / h,
                (span / (count - 1).clamp_min(1)).log1p(),
                avg(z),
                last(z),
                extreme(z, m),
                extreme(z, m, True),
                me,
                ml,
                torch.where((ce > 0) & (cl > 0), ml - me, 0.0),
                extreme(a, late),
                extreme(a, late, True),
                ce.log1p(),
                cl.log1p(),
                (ce > 0).float(),
                (cl > 0).float(),
            ),
            -1,
        )
        stat = torch.where(alive[..., None], stat, 0.0)

        # Strictly observed log-level & cumulative exposure summaries for PairwiseRelationLayer
        if self.signed_log:
            log_v = torch.where(m, torch.sign(v) * v.abs().log1p(), 0.0)
            pos_v = v.abs()
        else:
            log_v = torch.where(m, v.clamp_min(1e-4).log(), 0.0)
            pos_v = v.clamp_min(0.0)

        log_mean = torch.where(alive, avg(log_v), 0.0)
        log_last = torch.where(alive, last(log_v), 0.0)
        log_sum = torch.where(alive, torch.where(m, pos_v, 0.0).sum(-1).log1p(), 0.0)
        log_sum_late = torch.where(cl > 0, torch.where(late, pos_v, 0.0).sum(-1).log1p(), 0.0)
        pair_node = torch.stack((log_mean, log_last, mean, log_sum, log_sum_late), -1)
        pair_node = torch.where(alive[..., None], pair_node, 0.0)

        # Routine-weighted absence score r_b & missingness descriptor
        rb = (self.pi_w * (~alive)).sum(-1)
        miss = torch.cat(
            (
                alive.float(),
                count.log1p(),
                count.sum(-1, keepdim=True).log1p(),
                alive.float().mean(-1, keepdim=True),
                rb[:, None],
            ),
            -1,
        )
        return dict(
            seq=seq,
            seq_mask=m,
            stat=stat,
            alive=alive,
            count=count,
            pair_node=pair_node,
            miss=miss,
            r_b=rb,
        )

    def mask_features(self, f, dropped):
        """Drop whole channels on precomputed features (bit-exact vs. forward(vd, md, t))."""
        keep = ~dropped.bool()
        alive = f["alive"] & keep
        m = f["seq_mask"] & keep[..., None]
        seq = torch.where(m[..., None], f["seq"], 0.0)
        stat = torch.where(alive[..., None], f["stat"], 0.0)
        count = torch.where(alive, f["count"], 0)
        pair_node = torch.where(alive[..., None], f["pair_node"], 0.0)
        rb = (self.pi_w * (~alive)).sum(-1)
        miss = torch.cat(
            (
                alive.float(),
                count.log1p(),
                count.sum(-1, keepdim=True).log1p(),
                alive.float().mean(-1, keepdim=True),
                rb[:, None],
            ),
            -1,
        )
        return dict(
            seq=seq,
            seq_mask=m,
            stat=stat,
            alive=alive,
            count=count,
            pair_node=pair_node,
            miss=miss,
            r_b=rb,
        )
