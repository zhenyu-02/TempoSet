"""Training objectives, dual-rate whole-channel blackout sampling, and EMA teacher updates."""
import torch
from torch.nn import functional as F


def sample_blackout_channels(alive, rate_low=0.1, rate_high=0.6, generator=None):
    """Sample whole-channel blackout mask on LIVE channels (80% uniform + 20% circular block).

    No learned panel clusters are used; sparse patients with <=2 live channels keep them.
    """
    b, n = alive.shape
    options = dict(device=alive.device, generator=generator)
    rate = rate_low + (rate_high - rate_low) * torch.rand(b, **options)
    drop_n = torch.floor(alive.sum(1) * rate + 0.5).long()
    drop_n = torch.minimum(drop_n.clamp_min(1), (alive.sum(1) - 2).clamp_min(0))
    score = torch.rand(b, n, **options)
    start = torch.randint(n, (b, 1), **options)
    contiguous = (torch.arange(n, device=alive.device)[None] - start) % n
    is_block = torch.rand(b, 1, **options) < 0.2
    score = torch.where(is_block, contiguous.float(), score)
    order = score.masked_fill(~alive, torch.inf).argsort(1)
    ranks = order.argsort(1)
    return alive & (ranks < drop_n[:, None])


def blackout(values, mask, generator=None):
    """Apply whole-channel blackout synchronously to raw values and masks."""
    dropped = sample_blackout_channels(mask.bool().any(1), generator=generator)
    m = mask.bool() & ~dropped[:, None, :]
    return torch.where(m, values, 0.0), m


@torch.no_grad()
def update_ema(teacher, student, decay=0.992):
    """Exponential moving average update for the clean-view teacher model."""
    for tea, stu in zip(teacher.parameters(), student.parameters()):
        if decay == 0:
            tea.copy_(stu)
        else:
            tea.lerp_(stu, 1.0 - decay)
    for tea, stu in zip(teacher.buffers(), student.buffers()):
        tea.copy_(stu)
    teacher.eval()


def top_pairwise_pr_loss(logits, y, margin=0.5, temp=1.5):
    """Hard-negative-weighted pairwise ranking surrogate aligned with AUPRC."""
    s = logits.float()
    pos = s[y > 0.5]
    neg = s[y < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return s.new_tensor(0.0)
    diff = neg[None, :] - pos[:, None]
    w_neg = torch.softmax(neg.detach() / temp, dim=0)
    return (F.softplus(diff + margin) * w_neg[None, :]).sum(-1).mean()


def jepa_loss(drop, teacher, isolated_logit=None):
    """EMA teacher-student latent alignment (RMS-normalized Smooth-L1 + cosine + KL)."""
    zs, zt = drop["z_phys"].float(), teacher["z_phys"].detach().float()
    zs = zs / zs.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    zt = zt / zt.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    magnitude = F.smooth_l1_loss(zs, zt)
    direction = (1.0 - F.cosine_similarity(zs, zt, dim=-1)).mean()
    ls = (isolated_logit if isolated_logit is not None else drop["logit"]).float()
    lt = teacher["logit"].detach().float()
    if ls.ndim == 1:
        ps = torch.sigmoid(ls)
        kl = (
            ps * (F.logsigmoid(ls) - F.logsigmoid(lt))
            + (1.0 - ps) * (F.logsigmoid(-ls) - F.logsigmoid(-lt))
        ).mean()
    else:
        log_ps = F.log_softmax(ls, dim=-1)
        log_pt = F.log_softmax(lt, dim=-1)
        kl = (log_ps.exp() * (log_ps - log_pt)).sum(-1).mean()
    return 0.2 * magnitude + 0.5 * direction + kl


def objective(
    clean,
    drops,
    teacher,
    y,
    pos_weight=1.0,
    use_jepa=False,
    use_rank=False,
    use_miss_iso=False,
):
    """Clean-isolated missingness supervision + dual blackout + JEPA + PR ranking.

    Supports both binary classification (1D logits) and multi-class classification (2D logits).
    """
    if not isinstance(drops, (list, tuple)):
        drops = [drops]
    is_binary = clean["logit"].ndim == 1

    if is_binary:
        pw = y.new_tensor(pos_weight, dtype=torch.float32)
        yf = y.float()

        def cls_loss(logit):
            return F.binary_cross_entropy_with_logits(logit.float(), yf, pos_weight=pw)

        loss_clean = (
            cls_loss(clean["logit"])
            + 0.35 * cls_loss(clean["logit_phys"])
            + (0.15 * cls_loss(clean["logit_miss"]) if use_miss_iso else 0.0)
        )
        if use_rank:
            loss_clean = loss_clean + 0.20 * top_pairwise_pr_loss(clean["logit"], yf)
    else:
        yl = y.long()

        def cls_loss(logit):
            return F.cross_entropy(logit.float(), yl)

        loss_clean = (
            cls_loss(clean["logit"])
            + 0.35 * cls_loss(clean["logit_phys"])
            + (0.15 * cls_loss(clean["logit_miss"]) if use_miss_iso else 0.0)
        )

    loss_drop = 0.0
    loss_jepa = 0.0
    for drop in drops:
        # Stop-grad into miss_head under synthetic blackout so miss_head stays uncorrupted
        # on clean inputs, while lam (tau) still receives gradient to suppress miss_head.
        if use_miss_iso:
            lam = drop["lam"].float() if is_binary else drop["lam"].float()[:, None]
            drop_logit = drop["logit_phys"].float() + lam * drop["logit_miss"].detach().float()
        else:
            drop_logit = drop["logit"].float()

        ld = cls_loss(drop_logit) + 0.35 * cls_loss(drop["logit_phys"])
        if is_binary and use_rank:
            ld = ld + 0.20 * top_pairwise_pr_loss(drop_logit, y.float())
        loss_drop = loss_drop + ld / len(drops)
        if use_jepa and teacher is not None:
            loss_jepa = loss_jepa + jepa_loss(drop, teacher, isolated_logit=drop_logit) / len(drops)

    return loss_clean + loss_drop + (0.5 * loss_jepa if (use_jepa and teacher is not None) else 0.0)
