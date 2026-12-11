"""TempoSet: Compact Observed-Only Temporal-Set Network.

Architecture (392,915 active parameters on 36-channel P12):
    1. Observed-only chronological compaction + dual-scale robust normalization (FeatureBuilder).
    2. Dual-path per-channel encoder:
       - Causal GLU depthwise-separable Conv1d (k=3, 5) + 4-query masked attention pooling (3.0K).
       - 26-statistic MLP + channel-specific FiLM (18.9K).
    3. Channel-agnostic co-observed Pairwise Log-Ratio Relation Layer (7.8K), injecting
       scale-preserving cross-sensor ratios both as Set Transformer edge bias and
       partner-weighted relational messages.
    4. 3-layer Pre-LN Edge-Biased Set Transformer + 4-query PMA readout + dual head
       with additive missingness branch (optional legacy tau gate disabled by default).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from temposet.features import FeatureBuilder, STAT_NAMES


def observed_softmax(scores, mask, dim=-1):
    """Numerically safe masked softmax strictly zeroing absent entries."""
    s = scores.float().masked_fill(~mask, -1e9)
    weights = torch.softmax(s, dim=dim)
    weights = weights * mask
    return (weights / weights.sum(dim, keepdim=True).clamp_min(1e-8)).to(scores.dtype)


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class MaskedTemporalBlock(nn.Module):
    """Causal depthwise-separable Conv1d + GLU residual block on compacted observations."""

    def __init__(self, width, kernel, dilation=1, dropout=0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.depth = nn.Conv1d(width, width, kernel, dilation=dilation, groups=width)
        self.mix = nn.Conv1d(width, 2 * width, 1)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = self.depth(F.pad(x * mask, (self.pad, 0)))
        y = F.glu(self.mix(y), dim=1)
        y = self.drop(F.gelu(self.norm(y.transpose(1, 2)))).transpose(1, 2)
        return (x + y) * mask


class PairwiseRelationLayer(nn.Module):
    """Channel-agnostic co-observed pairwise log-ratio and co-abnormality encoder.

    Computes ``[log(mean_i/mean_j), log(last_i/last_j), a_i - a_j, a_i * a_j]``
    strictly on co-observed channel pairs ``(alive_i & alive_j)``, producing:
      1. Per-channel partner-aggregated relational residual ``[B, C, d_model]``
      2. Per-head attention edge bias ``[B, nhead, C+1, C+1]`` (zero on CLS row/col)
    """

    def __init__(self, n_channels, d_model, nhead, dropout=0.20):
        super().__init__()
        self.n_channels = n_channels
        self.partner_emb = nn.Parameter(torch.randn(n_channels, 12) * 0.05)
        self.pair_logits = nn.Parameter(torch.zeros(n_channels, n_channels))
        self.edge_bias_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, nhead),
        )
        self.edge_msg_mlp = nn.Sequential(
            nn.Linear(4 + 12, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
        )
        self.cum_proj = nn.Linear(2, d_model)
        self.rel_gate = nn.Parameter(torch.tensor(0.25))
        self.register_buffer("off_diag", ~torch.eye(n_channels, dtype=torch.bool))

    def forward(self, pair_node, alive):
        # pair_node: [B, C, 5] = (log_mean, log_last, a_mean, log_sum, log_sum_late)
        b, n, _ = pair_node.shape
        lm, ll, am = pair_node[..., 0], pair_node[..., 1], pair_node[..., 2]
        pair_alive = alive[:, :, None] & alive[:, None, :]  # [B, C, C]
        d_lm = (lm[:, :, None] - lm[:, None, :]).clamp(-10.0, 10.0)
        d_ll = (ll[:, :, None] - ll[:, None, :]).clamp(-10.0, 10.0)
        d_am = (am[:, :, None] - am[:, None, :]).clamp(-10.0, 10.0)
        p_am = (am[:, :, None] * am[:, None, :]).clamp(-16.0, 16.0)
        edge = torch.stack((d_lm, d_ll, d_am, p_am), -1) * pair_alive[..., None]

        # Attention edge bias [B, nhead, C+1, C+1] (CLS row & col are 0)
        eb = self.edge_bias_mlp(edge) * pair_alive[..., None]
        eb = eb.permute(0, 3, 1, 2)
        edge_bias = F.pad(eb, (1, 0, 1, 0), value=0.0)

        # Partner-weighted relational message over co-observed j != i
        valid_pairs = pair_alive & self.off_diag[None]
        w_pair = observed_softmax(self.pair_logits[None].expand(b, -1, -1), valid_pairs, dim=-1)
        p_emb = self.partner_emb[None, None].expand(b, n, -1, -1)
        msg_in = torch.cat((edge, p_emb), dim=-1)
        msg = self.edge_msg_mlp(msg_in) * valid_pairs[..., None]
        rel_h = (w_pair[..., None] * msg).sum(2)

        # Cumulative volume/exposure embedding (e.g., hourly urine output)
        cum_h = self.cum_proj(pair_node[..., 3:5])
        delta_h = (self.rel_gate * rel_h + 0.25 * cum_h) * alive[..., None]
        return delta_h, edge_bias


class PairwiseSetEncoderBlock(nn.Module):
    """Pre-LN Set Transformer block with pairwise attention edge bias and key masking."""

    def __init__(self, d_model, nhead, dropout=0.20, drop_path=0.08):
        super().__init__()
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.dp2 = DropPath(drop_path)

    def forward(self, x, key_padding_mask, edge_bias=None):
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.nhead, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if edge_bias is not None:
            scores = scores + edge_bias
        keep = ~key_padding_mask[:, None, None, :]
        w = observed_softmax(scores, keep, dim=-1)
        w = self.attn_drop(w)
        attn_out = torch.matmul(w, v).transpose(1, 2).reshape(b, l, d)
        x = x + self.dp1(self.out_proj(attn_out))
        x = x + self.dp2(self.ffn(self.norm2(x)))
        return x


class TempoSet(nn.Module):
    """TempoSet classifier for irregular multivariate time series.

    Default arguments reproduce default TempoSet (392,915 active params on P12).
    Supports arbitrary ``n_channels``, ``horizon``, ``signed_log`` (for signed IMU
    sensors such as PAMAP2), and ``num_classes`` (1 for binary, >1 for multi-class).
    """

    def __init__(
        self,
        stats,
        d_model=96,
        nhead=4,
        num_layers=3,
        dropout=0.20,
        drop_path=0.08,
        seq_width=24,
        num_queries=4,
        pma_queries=4,
        feat_noise=0.02,
        use_seq=True,
        use_stat=True,
        use_miss_gate=False,
        use_ema_align=False,
        use_set_attn=True,
        use_pma=True,
        use_pair=True,
        use_miss_head=True,
        n_channels=None,
        horizon=48.0,
        signed_log=False,
        num_classes=1,
    ):
        super().__init__()
        if not (use_seq or use_stat):
            raise ValueError("At least one physiology branch (use_seq or use_stat) is required.")
        self.features = FeatureBuilder(
            stats, n_channels=n_channels, horizon=horizon, signed_log=signed_log
        )
        c = self.features.n_channels
        self.n_channels = c
        self.num_classes = int(num_classes)
        self.config = dict(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            drop_path=drop_path,
            seq_width=seq_width,
            num_queries=num_queries,
            pma_queries=pma_queries,
            feat_noise=feat_noise,
            use_seq=use_seq,
            use_stat=use_stat,
            use_miss_gate=use_miss_gate,
            use_ema_align=use_ema_align,
            use_set_attn=use_set_attn,
            use_pma=use_pma,
            use_pair=use_pair,
            use_miss_head=use_miss_head,
            n_channels=c,
            horizon=float(horizon),
            signed_log=bool(signed_log),
            num_classes=int(num_classes),
        )
        self.use_seq, self.use_stat = use_seq, use_stat
        self.use_miss_gate, self.use_ema_align = use_miss_gate, use_ema_align
        self.use_set_attn, self.use_pma = use_set_attn, use_pma
        self.use_pair = use_pair
        self.use_miss_head = use_miss_head
        self.feat_noise = float(feat_noise)

        self.channel_emb = nn.Parameter(torch.randn(c, d_model) * 0.02)
        if use_seq:
            self.seq_proj = nn.Linear(8, seq_width)
            self.blocks = nn.ModuleList(
                [
                    MaskedTemporalBlock(seq_width, 3, dilation=1, dropout=dropout * 0.5),
                    MaskedTemporalBlock(seq_width, 5, dilation=1, dropout=dropout * 0.5),
                ]
            )
            self.queries = nn.Parameter(torch.randn(num_queries, seq_width) / math.sqrt(seq_width))
        if use_stat:
            self.stat_norm = nn.LayerNorm(len(STAT_NAMES))
            self.stat_mlp = nn.Sequential(
                nn.Linear(len(STAT_NAMES), d_model),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(d_model, d_model),
            )
            self.film = nn.Embedding(c, 2 * d_model)
            nn.init.zeros_(self.film.weight)

        fused = (seq_width * num_queries if use_seq else 0) + (d_model if use_stat else 0)
        self.fuse = nn.Linear(fused, d_model)
        self.rms = nn.RMSNorm(d_model)

        if use_pair:
            self.pair_rel = PairwiseRelationLayer(c, d_model, nhead, dropout=dropout)
            self.post_pair_rms = nn.RMSNorm(d_model)

        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        if use_set_attn:
            rates = [drop_path * i / max(1, num_layers - 1) for i in range(num_layers)]
            self.set_blocks = nn.ModuleList(
                [
                    PairwiseSetEncoderBlock(d_model, nhead, dropout=dropout, drop_path=r)
                    for r in rates
                ]
            )
        if use_pma:
            self.pma_q = nn.Parameter(torch.randn(pma_queries, d_model) / math.sqrt(d_model))
            self.pma_proj = nn.Linear(d_model * (1 + pma_queries), 2 * d_model)
        else:
            self.pool_score = nn.Linear(d_model, 1)

        self.z_norm = nn.LayerNorm(2 * d_model)
        self.phys_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.num_classes),
        )
        miss_dim = 2 * c + 3
        self.miss_head = nn.Sequential(
            nn.Linear(miss_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(24, self.num_classes),
        )
        self.tau = nn.Parameter(torch.tensor(2.0))

    def forward(self, values, mask, time):
        return self.forward_features(self.features(values, mask, time))

    def encode_channels(self, f):
        """Per-channel encoding; independent across channels so it can be shared across blackout views."""
        b, n, k = f["seq_mask"].shape
        alive = f["alive"]
        branches = []
        if self.use_seq:
            m = f["seq_mask"].reshape(b * n, 1, k)
            seq_in = f["seq"]
            if self.training and self.feat_noise > 0:
                seq_in = seq_in + torch.randn_like(seq_in) * self.feat_noise
                seq_in = torch.where(f["seq_mask"][..., None], seq_in, 0.0)
            x = self.seq_proj(seq_in).reshape(b * n, k, -1).transpose(1, 2) * m
            for block in self.blocks:
                x = block(x, m)
            score = torch.einsum("qd,bdt->bqt", self.queries, x)
            w = observed_softmax(score, m, -1)
            pooled = torch.einsum("bqt,bdt->bqd", w, x)
            branches.append(pooled.reshape(b, n, -1))
        if self.use_stat:
            stat_in = f["stat"]
            if self.training and self.feat_noise > 0:
                stat_in = stat_in + torch.randn_like(stat_in) * self.feat_noise
                stat_in = torch.where(alive[..., None], stat_in, 0.0)
            stat = self.stat_mlp(self.stat_norm(stat_in))
            scale, bias = self.film.weight.chunk(2, -1)
            branches.append((stat * (1.0 + scale) + bias) * alive[..., None])
        h = self.rms(self.fuse(torch.cat(branches, -1)) + self.channel_emb)
        return h * alive[..., None]

    def forward_from_channels(self, h, f):
        alive = f["alive"]
        b = alive.shape[0]
        h = h * alive[..., None]
        edge_bias = None
        if self.use_pair:
            delta_h, edge_bias = self.pair_rel(f["pair_node"], alive)
            h = self.post_pair_rms(h + delta_h) * alive[..., None]
        cls = self.cls.expand(b, -1, -1)
        if self.use_set_attn:
            pad = torch.cat((torch.zeros(b, 1, dtype=torch.bool, device=h.device), ~alive), 1)
            x_set = torch.cat((cls, h), 1)
            for block in self.set_blocks:
                x_set = block(x_set, key_padding_mask=pad, edge_bias=edge_bias)
            cls, h = x_set[:, :1], x_set[:, 1:]
        if self.use_pma:
            scores = torch.einsum("qd,bnd->bqn", self.pma_q, h) / math.sqrt(h.shape[-1])
            w_pma = observed_softmax(scores, alive[:, None, :], -1)
            pma = torch.einsum("bqn,bnd->bqd", w_pma, h).reshape(b, -1)
            z = self.z_norm(self.pma_proj(torch.cat((cls[:, 0], pma), -1)))
        else:
            weights = observed_softmax(self.pool_score(h).squeeze(-1), alive)
            pool = (h * weights[..., None]).sum(1)
            z = self.z_norm(torch.cat((cls[:, 0], pool), -1))

        phys = self.phys_head(z)
        miss = self.miss_head(f["miss"]) if self.use_miss_head else torch.zeros_like(phys)
        lam = torch.exp(-4.0 * F.softplus(self.tau) * F.relu(f["r_b"] - self.features.r0))
        if not self.use_miss_gate:
            lam = torch.ones_like(lam)
        if self.num_classes == 1:
            phys = phys.squeeze(-1)
            miss = miss.squeeze(-1)
            logit = phys + lam * miss
        else:
            logit = phys + lam[:, None] * miss
        return dict(
            logit=logit,
            logit_phys=phys,
            logit_miss=miss,
            z_phys=z,
            lam=lam,
            r_b=f["r_b"],
        )

    def forward_features(self, f):
        return self.forward_from_channels(self.encode_channels(f), f)
