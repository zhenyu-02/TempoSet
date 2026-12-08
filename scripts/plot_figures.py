#!/usr/bin/env python3
"""Regenerate release PNG/SVG figures from aggregate P12 results (no patient data).

Run from any working directory: python /path/to/scripts/plot_figures.py
Requires the optional 'figures' dependency group. No downloads or model calls.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'docs/benchmark_summary.json').read_text())
OUT = ROOT / 'docs/figures'
OUT.mkdir(parents=True, exist_ok=True)

# Consistent publication styling
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_NAVY = '#1B365D'
C_BLUE = '#2E6F9E'
C_TEAL = '#1E8E7E'
C_AMBER = '#D97706'
C_CORAL = '#C84B31'
C_GRAY = '#64748B'
C_LIGHT = '#E2E8F0'
C_BG_BLUE = '#EEF5FB'
C_BG_TEAL = '#E8F6F3'
C_BG_AMBER = '#FEF5E7'
C_BG_SLATE = '#F1F5F9'


def load_seed_summary(run_name):
    return DATA['runs'][run_name]


def save_both(fig, stem):
    fig.savefig(OUT / f'{stem}.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT / f'{stem}.png', dpi=300, bbox_inches='tight', metadata={'Software': 'TempoSet'})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Visual, Publication-Grade Architecture Diagram (Vector PDF + 400-DPI PNG)
# ---------------------------------------------------------------------------
def make_architecture():
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(16.0, 6.6))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 6.6)
    ax.axis('off')

    # Palette (clean, high-contrast academic theme)
    BG_STAGE = '#F8FAFC'
    BD_SLATE = '#334155'
    BLUE_DK  = '#1E3A5F'
    BLUE_MD  = '#2B6CB0'
    BLUE_LT  = '#EBF4FF'
    TEAL_DK  = '#0F766E'
    TEAL_LT  = '#E6FFFA'
    AMB_DK   = '#B45309'
    AMB_LT   = '#FFFBEB'
    RED_DK   = '#B91C1C'
    RED_LT   = '#FEF2F2'
    DEAD_BG  = '#E2E8F0'

    def card(x, y, w, h, fc, ec, lw=1.35, radius=0.12, ls='-', z=1):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0.02,rounding_size={radius}',
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
        )
        ax.add_patch(p)

    def badge(x, y, text, fc, tc='white', fs=7.7):
        ax.text(x, y, text, ha='left', va='center', fontsize=fs, fontweight='bold', color=tc,
                bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.14', fc=fc, ec='none'), zorder=6)

    def arrow(x1, y1, x2, y2, color=BD_SLATE, ls='-', rad=0.0, lw=1.55, z=5):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle='-|>,head_length=6.0,head_width=3.6',
            color=color, linestyle=ls, linewidth=lw, zorder=z
        )
        ax.add_patch(arr)

    def ortho_arrow(pts, color=BD_SLATE, ls='-', lw=1.55, z=5):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=color, ls=ls, lw=lw, zorder=z, solid_capstyle='round')
        arrow(xs[-2], ys[-2], xs[-1], ys[-1], color=color, ls=ls, lw=lw, z=z)

    # ---- Top Title Banner ----
    ax.text(8.0, 6.42,
            'TempoSet Architecture  (392,916 Parameters  |  Observed-Only Input Contract  |  Zero Static Features)',
            ha='center', va='top', fontsize=12.4, fontweight='bold', color=BLUE_DK)

    # =========================================================================
    # STAGE 1: Irregular Input + Blackout  -->  Observed-Only Compaction
    # x in [0.15, 3.25] (w=3.10)
    # =========================================================================
    card(0.15, 1.85, 3.10, 4.18, BG_STAGE, BLUE_DK, lw=1.55)
    badge(0.30, 5.82, '1. Observed-Only Compaction', BLUE_DK)

    ax.text(1.70, 5.42, r'Raw Irregular Input $(\mathbf{V},\mathbf{M},\mathbf{T})$',
            ha='center', va='center', fontsize=8.4, fontweight='bold', color='#1E293B')

    lbl_x = 0.72
    cell_x0 = 0.80
    grid_y = 4.02
    cw, ch = 0.19, 0.24
    ch_colors = [BLUE_MD, TEAL_DK, RED_DK, '#6366F1']
    ch_names  = ['HR', 'PaO2', 'GCS', 'BUN']
    obs_pat = [
        [1, 0, 1, 1, 0, 1],
        [0, 1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],  # BLACKOUT
        [1, 0, 0, 1, 1, 0],
    ]
    for r in range(4):
        yy = grid_y + (3 - r) * (ch + 0.045)
        ax.text(lbl_x, yy + ch / 2, ch_names[r], ha='right', va='center',
                fontsize=7.0, fontweight='bold' if r == 2 else 'normal',
                color=RED_DK if r == 2 else '#334155')
        for c in range(6):
            xx = cell_x0 + c * (cw + 0.03)
            if r == 2:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc=RED_LT, ec='#FCA5A5', lw=0.7, zorder=3))
                ax.plot([xx + 0.035, xx + cw - 0.035], [yy + 0.035, yy + ch - 0.035], color=RED_DK, lw=0.85, zorder=4)
                ax.plot([xx + 0.035, xx + cw - 0.035], [yy + ch - 0.035, yy + 0.035], color=RED_DK, lw=0.85, zorder=4)
            elif obs_pat[r][c]:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc=ch_colors[r], ec='white', lw=0.7, zorder=3))
            else:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc='white', ec='#CBD5E1', lw=0.6, ls=':', zorder=3))
    ax.text(2.68, grid_y + 1 * (ch + 0.045) + ch / 2, 'Blackout\n(dead)', ha='center', va='center',
            fontsize=7.1, fontweight='bold', color=RED_DK)
    ax.text(1.70, 3.86, 'sparse holes & empty rows', ha='center', va='top', fontsize=7.2, color='#64748B', style='italic')

    # Downward compaction arrow
    arrow(1.70, 3.63, 1.70, 3.30, BLUE_DK, lw=1.65)
    ax.text(1.80, 3.47, 'sort & pack $m=1$', ha='left', va='center', fontsize=7.6, fontweight='bold', color=BLUE_DK)

    # Compacted Observed Strips
    comp_y = 2.04
    counts = [4, 2, 0, 3]
    for r in range(4):
        yy = comp_y + (3 - r) * (ch + 0.045)
        ax.text(lbl_x, yy + ch / 2, ch_names[r], ha='right', va='center',
                fontsize=7.0, fontweight='bold' if r == 2 else 'normal',
                color=RED_DK if r == 2 else '#334155')
        for c in range(4):
            xx = cell_x0 + c * (cw + 0.025)
            if r == 2:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc=DEAD_BG, ec='#CBD5E1', lw=0.6, zorder=3))
            elif c < counts[r]:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc=ch_colors[r], ec='white', lw=0.7, zorder=3))
            else:
                ax.add_patch(Rectangle((xx, yy), cw, ch, fc='#F1F5F9', ec='#CBD5E1', lw=0.5, ls=':', zorder=3))
    ax.text(2.47, 2.66, 'Robust IQR\n' + r'$\operatorname{asinh}$ + trim-$z$' + '\n\nTraining-set\nstatistics',
            ha='center', va='center', fontsize=7.4, color=BLUE_DK,
            bbox=dict(boxstyle='round,pad=0.24', fc=BLUE_LT, ec=BLUE_MD, lw=0.85), zorder=4)

    # =========================================================================
    # STAGE 2 & 3: Dual-Path Per-Channel Encoder + Pairwise Relation Layer
    # x in [3.70, 7.25] (w=3.55)
    # =========================================================================
    # --- 2a: Sequence Branch ---
    card(3.70, 4.58, 3.55, 1.45, BLUE_LT, BLUE_MD, lw=1.4)
    badge(3.84, 5.82, '2a. Sequence Branch', BLUE_MD)
    t_wave = np.linspace(0, 1, 45)
    y_wave = 5.06 + 0.16 * np.sin(2.8 * np.pi * t_wave) * np.exp(-0.45 * t_wave)
    ax.plot(3.88 + 0.82 * t_wave, y_wave, color=BLUE_DK, lw=1.55, zorder=4)
    ax.scatter(3.88 + 0.82 * t_wave[::9], y_wave[::9], s=16, color=TEAL_DK, zorder=5)
    ax.text(4.29, 4.74, 'compact steps', ha='center', va='center', fontsize=6.9, color='#475569')
    ax.text(5.98, 5.12,
            '8-dim obs. step features\n'
            '2x Causal GLU Conv1d ($k{=}3,5$)\n'
            '4-Query Masked Attn Pool',
            ha='center', va='center', fontsize=8.0, color='#1E293B', linespacing=1.38)

    # --- 2b: Stat-FiLM Branch ---
    card(3.70, 3.00, 3.55, 1.38, BLUE_LT, BLUE_MD, lw=1.4)
    badge(3.84, 4.17, '2b. Stat-FiLM Branch', BLUE_MD)
    bx = [3.92, 4.10, 4.32, 4.50]
    bh = [0.24, 0.36, 0.48, 0.56]
    bc = ['#93C5FD', '#93C5FD', BLUE_DK, BLUE_DK]
    for xi, hi, ci in zip(bx, bh, bc):
        ax.add_patch(Rectangle((xi, 3.30), 0.13, hi, fc=ci, ec='white', lw=0.5, zorder=4))
    ax.text(4.27, 3.14, 'early vs. late', ha='center', va='center', fontsize=6.9, color='#475569')
    ax.text(5.98, 3.58,
            '26 obs. multi-scale stats\n'
            '(global + 0-24h / 24-48h)\n'
            r'Channel FiLM $(1+\gamma_c)\odot u + \beta_c$',
            ha='center', va='center', fontsize=7.9, color='#1E293B', linespacing=1.38)

    # --- 3: Pairwise Log-Ratio Relation Layer ---
    card(3.70, 1.15, 3.55, 1.65, TEAL_LT, TEAL_DK, lw=1.85)
    badge(3.84, 2.59, '3. Pairwise Log-Ratio Layer', TEAL_DK)
    mx0, my0, msz = 3.86, 1.44, 0.19
    mat_vals = [
        [0.1, 0.85, 0.0, 0.55],
        [0.85, 0.1, 0.0, 0.40],
        [0.0,  0.0, 0.0, 0.0 ],
        [0.55, 0.40, 0.0, 0.1],
    ]
    for r in range(4):
        for c in range(4):
            xx = mx0 + c * (msz + 0.022)
            yy = my0 + (3 - r) * (msz + 0.022)
            if r == 2 or c == 2:
                ax.add_patch(Rectangle((xx, yy), msz, msz, fc=RED_LT, ec='#FCA5A5', lw=0.5, zorder=3))
                ax.plot([xx + 0.03, xx + msz - 0.03], [yy + 0.03, yy + msz - 0.03], color=RED_DK, lw=0.65, zorder=4)
            elif r == c:
                ax.add_patch(Rectangle((xx, yy), msz, msz, fc='#CCFBF1', ec='#99F6E4', lw=0.5, zorder=3))
            else:
                ax.add_patch(Rectangle((xx, yy), msz, msz, fc=TEAL_DK, alpha=mat_vals[r][c], ec='white', lw=0.5, zorder=3))
    ax.text(4.28, 1.29, r'co-obs $(a_i \wedge a_j)$', ha='center', va='center', fontsize=7.0, color=TEAL_DK, fontweight='bold')
    ax.text(5.98, 1.86,
            r'Edge $\mathbf{r}_{ij}=[\log\frac{\bar{v}_i}{\bar{v}_j},\log\frac{v_i^{\mathrm{last}}}{v_j^{\mathrm{last}}},\Delta\bar{\alpha},\bar{\alpha}_i\bar{\alpha}_j]$' + '\n'
            r'Attn edge bias $\mathbf{B}_{ij}$ + msg $\Delta\mathbf{h}_i$' + '\n'
            'Available-pair messages',
            ha='center', va='center', fontsize=7.7, color='#134E4A', linespacing=1.45)

    # =========================================================================
    # STAGE 4: Edge-Biased Set Transformer + PMA-4 Readout
    # x in [8.00, 12.15] (w=4.15)
    # =========================================================================
    card(8.00, 2.48, 4.15, 3.55, BG_STAGE, BLUE_DK, lw=1.6)
    badge(8.14, 5.82, '4. Edge-Biased Set Encoder & PMA-4', BLUE_DK)

    # Sub-box 4a: Fusion + Channel Tokens
    card(8.18, 4.86, 3.79, 0.74, 'white', BLUE_MD, lw=1.0, radius=0.08, z=2)
    ax.text(10.07, 5.42, r'RMSNorm Fusion + $\mathbf{e}_c$ + $\Delta\mathbf{h}_i$  (live channels only)',
            ha='center', va='center', fontsize=7.7, fontweight='bold', color=BLUE_DK, zorder=3)
    pills = [('[CLS]', BLUE_DK, 'white'), (r'$\mathbf{h}_1$', BLUE_MD, 'white'),
             (r'$\mathbf{h}_2$', TEAL_DK, 'white'), (r'$\times$', DEAD_BG, RED_DK),
             (r'$\mathbf{h}_4$', '#6366F1', 'white')]
    for idx_p, (ptxt, pfc, ptc) in enumerate(pills):
        px = 8.40 + idx_p * 0.69
        ax.add_patch(FancyBboxPatch((px, 4.94), 0.56, 0.29, boxstyle='round,pad=0.02,rounding_size=0.06',
                                    fc=pfc, ec=RED_DK if ptxt == r'$\times$' else 'none', lw=0.85, zorder=3))
        ax.text(px + 0.28, 5.085, ptxt, ha='center', va='center', fontsize=7.6, fontweight='bold', color=ptc, zorder=4)

    arrow(10.07, 4.84, 10.07, 4.58, BLUE_DK, lw=1.4)

    # Sub-box 4b: 3-Layer Pre-LN Set Transformer
    card(8.18, 3.56, 3.79, 0.98, BLUE_LT, BLUE_DK, lw=1.2, radius=0.08, z=2)
    ax.text(10.07, 4.36, '3x Edge-Biased Set Transformer (DropPath 0.08)',
            ha='center', va='center', fontsize=7.6, fontweight='bold', color=BLUE_DK, zorder=3)
    ax.text(10.07, 3.92,
            r'$\mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}_{\mathrm{live}}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}} + \mathbf{B}\right)\mathbf{V}$' + '\n'
            'Attention keys mask unavailable channels',
            ha='center', va='center', fontsize=8.0, color='#1E293B', linespacing=1.35, zorder=3)

    arrow(10.07, 3.54, 10.07, 3.28, BLUE_DK, lw=1.4)

    # Sub-box 4c: PMA-4 Query Readout
    card(8.18, 2.62, 3.79, 0.62, 'white', BLUE_MD, lw=1.0, radius=0.08, z=2)
    q_cols = [BLUE_DK, BLUE_MD, TEAL_DK, '#6366F1']
    for qi, qc in enumerate(q_cols):
        ax.add_patch(Circle((8.44 + qi * 0.24, 2.93), 0.08, fc=qc, ec='white', lw=0.6, zorder=4))
    ax.text(10.56, 2.93,
            'PMA-4 Query Readout + [CLS]\n' + r'$\to \mathbf{z}_{\mathrm{phys}} \in \mathbb{R}^{192} \to \ell_{\mathrm{phys}}$',
            ha='center', va='center', fontsize=7.9, color=BLUE_DK, fontweight='bold', linespacing=1.3, zorder=3)

    # =========================================================================
    # STAGE 5: Clean-Isolated Missingness Head & pi^4 Gate
    # x in [8.00, 12.15] (w=4.15)
    # =========================================================================
    card(8.00, 0.92, 4.15, 1.32, AMB_LT, AMB_DK, lw=1.45)
    badge(8.14, 2.04, r'5. Missingness Head & $\pi^4$ Gate', AMB_DK)
    gx0, gy0, gw, gh = 8.22, 1.08, 0.96, 0.66
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color='#92400E', lw=0.9, zorder=3)
    ax.plot([gx0, gx0], [gy0, gy0 + gh], color='#92400E', lw=0.9, zorder=3)
    rx = np.linspace(0, 1, 50)
    lam_y = np.where(rx < 0.35, 1.0, np.exp(-5.5 * (rx - 0.35)))
    ax.plot(gx0 + gw * rx, gy0 + gh * 0.88 * lam_y, color=AMB_DK, lw=1.9, zorder=4)
    ax.plot([gx0 + gw * 0.35, gx0 + gw * 0.35], [gy0, gy0 + gh * 0.94], color=RED_DK, ls=':', lw=0.95, zorder=3)
    ax.text(gx0 + gw * 0.39, gy0 + 0.08, r'$r_0$', fontsize=7.4, color=RED_DK, fontweight='bold')
    ax.text(gx0 + 0.16, gy0 + gh * 0.93, r'$\lambda(r_b)$', fontsize=7.1, color=AMB_DK, fontweight='bold')

    ax.text(10.62, 1.44,
            r'$r_b = \sum_i w_i (1 - a_i),\; w_i \propto \pi_i^4$' + '\n'
            r'$\lambda(r_b) = \exp(-4\,\mathrm{sp}(\tau)\,[r_b - r_0]_+)$' + '\n'
            r'Stop-grad $\ell_{\mathrm{miss}}$ under blackout',
            ha='center', va='center', fontsize=7.8, color='#78350F', linespacing=1.38)

    # =========================================================================
    # STAGE 6: Output Fusion (Top-Right) & Dual-Rate Training (Bottom-Right)
    # x in [12.90, 15.85] (w=2.95)
    # =========================================================================
    card(12.90, 3.35, 2.95, 2.68, 'white', RED_DK, lw=1.6)
    badge(13.04, 5.82, '6. Dual-Head Prediction', RED_DK)

    card(13.08, 4.58, 2.59, 0.92, RED_LT, RED_DK, lw=1.0, radius=0.08, z=2)
    ax.text(14.375, 5.04,
            r'$\ell = \ell_{\mathrm{phys}} + \lambda(r_b)\,\ell_{\mathrm{miss}}$' + '\n'
            'Clean: content + missingness\n'
            'Blackout: gated missingness',
            ha='center', va='center', fontsize=8.1, fontweight='bold', color='#7F1D1D', linespacing=1.35, zorder=3)

    ax.text(14.375, 3.94,
            'Joint Objective:\n'
            r'$\mathcal{L}_{\mathrm{BCE}} + 0.2\,\mathcal{L}_{\mathrm{PR\text{-}Rank}}$' + '\n'
            r'$+ 0.5\,\mathcal{L}_{\mathrm{EMA\text{-}JEPA}}$',
            ha='center', va='center', fontsize=8.2, color='#1E293B', linespacing=1.4)

    card(12.90, 0.92, 2.95, 2.02, RED_LT, RED_DK, lw=1.25, ls='--')
    badge(13.04, 2.74, 'Dual-Rate Blackout Training', RED_DK)
    ax.text(14.375, 1.76,
            '3 Views per Batch (Shared Encoder):\n'
            '1. Clean (0% drop)\n'
            '2. Moderate blackout (10-40%)\n'
            '3. Heavy blackout (30-65%)\n\n'
            'EMA teacher (0.992) + Top-3 SWA',
            ha='center', va='center', fontsize=7.7, color='#7F1D1D', linespacing=1.38)

    # =========================================================================
    # CLEAN, NON-CROSSING ROUTED ARROWS IN DEDICATED OPEN GUTTERS
    # =========================================================================
    # Stage 1 -> 2a, 2b, 3 (gap x in [3.25, 3.70])
    arrow(3.27, 4.92, 3.68, 5.26, BLUE_MD)
    arrow(3.27, 3.95, 3.68, 3.69, BLUE_MD)
    arrow(3.27, 2.72, 3.68, 1.98, TEAL_DK, lw=1.7)

    # Stage 1 -> Stage 5 via clean bottom gutter (y=0.46)
    ortho_arrow([(1.70, 1.83), (1.70, 0.46), (10.07, 0.46), (10.07, 0.90)], color=AMB_DK, ls='--', lw=1.55)
    ax.text(5.88, 0.24, r'Missingness summary: $a_c,\;\log(1+n_c),\;r_b$  (training-only $\pi_c, r_0$)',
            ha='center', va='center', fontsize=8.0, fontweight='bold', color=AMB_DK)

    # Stage 2a & 2b -> Stage 4a (gap x in [7.25, 8.00])
    arrow(7.27, 5.28, 7.98, 5.28, BLUE_MD)
    ortho_arrow([(7.27, 3.69), (7.52, 3.69), (7.52, 5.04), (7.98, 5.04)], color=BLUE_MD)

    # Stage 3 -> Stage 4b (dedicated channel at x=7.68 in wide open gap [7.25, 8.00])
    ortho_arrow([(7.27, 1.98), (7.68, 1.98), (7.68, 4.02), (7.98, 4.02)], color=TEAL_DK, lw=1.8)
    ax.text(7.63, 2.86, r'$\mathbf{B}_{ij},$' + '\n' + r'$\Delta\mathbf{h}_i$',
            ha='center', va='center', fontsize=7.9, fontweight='bold', color=TEAL_DK,
            bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=TEAL_DK, lw=0.75), zorder=6)

    # Stage 4c -> Stage 6 (gap x in [12.15, 12.90], dedicated lane x=12.44)
    ortho_arrow([(12.17, 2.93), (12.44, 2.93), (12.44, 5.18), (12.88, 5.18)], color=BLUE_DK, lw=1.7)
    ax.text(12.44, 5.36, r'$\ell_{\mathrm{phys}}$', ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=BLUE_DK)

    # Stage 5 -> Stage 6 (dedicated lane x=12.64 in open gap [12.15, 12.90])
    ortho_arrow([(12.17, 1.56), (12.64, 1.56), (12.64, 4.82), (12.88, 4.82)], color=AMB_DK, lw=1.65)
    ax.text(12.56, 3.45, r'$\lambda \ell_{\mathrm{miss}}$', ha='center', va='center', fontsize=7.9, fontweight='bold', color=AMB_DK,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=AMB_DK, lw=0.75), zorder=6)

    # Training box -> Output box
    arrow(14.375, 2.96, 14.375, 3.33, RED_DK, ls='--', lw=1.55)

    fig.savefig(OUT / 'architecture.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT / 'architecture.png', dpi=300, bbox_inches='tight', metadata={'Software': 'TempoSet'})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Local system comparison and repeated random splits
# ---------------------------------------------------------------------------
def make_results():
    s1 = load_seed_summary('split1')
    splits_meta = [
        ('Split 1\n(dev)', 'split1'),
        ('Split 2\n(frozen)', 'split2'),
        ('Split 3\n(frozen)', 'split3'),
        ('Split 4\n(frozen)', 'split4'),
        ('Split 5\n(frozen)', 'split5'),
    ]
    sp_data = [load_seed_summary(dn) for _, dn in splits_meta]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={'width_ratios': [1.05, 1.15]})

    # Panel (a): Complete-system comparison; training objectives and seed counts differ.
    baselines = DATA['split1_baselines']
    models = [row['label'] for row in baselines] + ['TempoSet\n(3 seeds)']
    clean_vals = [row['auprc'][0] for row in baselines] + [s1['clean'][0]]
    ch30_vals = [row['auprc'][1] for row in baselines] + [s1['ch30'][0]]
    ch50_vals = [row['auprc'][2] for row in baselines] + [s1['ch50'][0]]
    clean_err = [float('nan')] * len(baselines) + [s1['clean'][1]]
    ch30_err = [float('nan')] * len(baselines) + [s1['ch30'][1]]
    ch50_err = [float('nan')] * len(baselines) + [s1['ch50'][1]]

    x = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(x - w, clean_vals, w, yerr=clean_err, capsize=2.5, label='Clean (0% drop)', color=C_NAVY, edgecolor='white', lw=0.6)
    b2 = ax1.bar(x,     ch30_vals,  w, yerr=ch30_err,  capsize=2.5, label='30% Whole-Channel', color=C_TEAL, edgecolor='white', lw=0.6)
    b3 = ax1.bar(x + w, ch50_vals,  w, yerr=ch50_err,  capsize=2.5, label='50% Whole-Channel', color=C_AMBER, edgecolor='white', lw=0.6)

    # Annotate TempoSet bars
    for bar, val in zip((b1[-1], b2[-1], b3[-1]), (clean_vals[-1], ch30_vals[-1], ch50_vals[-1])):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f'{val:.1f}',
                 ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=C_NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel('AUPRC (%)')
    ax1.set_ylim(0, 65)
    ax1.set_title('(a) P12 Split 1: Local System Comparison')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(loc='lower left', fontsize=7.2, frameon=True, facecolor='white', framealpha=0.9)

    # Delta callout
    ax1.annotate('+5.08 / +8.32 / +5.33 pp\nvs. local GARLIC',
                 xy=(3.75, 58.6), xytext=(1.95, 59.5),
                 fontsize=7.0, fontweight='bold', color=C_CORAL,
                 arrowprops=dict(arrowstyle='->', color=C_CORAL, lw=1.1, connectionstyle='arc3,rad=-0.12'))

    # Panel (b): Repeated random-split evaluation (shared patient cohort).
    xs = np.arange(5)
    sp_labels = [lbl for lbl, _ in splits_meta]
    sp_clean = [d['clean'][0] for d in sp_data]
    sp_clean_e = [d['clean'][1] for d in sp_data]
    sp_ch30 = [d['ch30'][0] for d in sp_data]
    sp_ch30_e = [d['ch30'][1] for d in sp_data]
    sp_ch50 = [d['ch50'][0] for d in sp_data]
    sp_ch50_e = [d['ch50'][1] for d in sp_data]

    ax2.errorbar(xs, sp_clean, yerr=sp_clean_e, marker='o', lw=2.0, capsize=3, color=C_NAVY, label=f'Clean (5-split mean {np.mean(sp_clean):.2f}%)')
    ax2.errorbar(xs, sp_ch30,  yerr=sp_ch30_e,  marker='s', lw=2.0, capsize=3, color=C_TEAL, label=f'30% Ch. (mean {np.mean(sp_ch30):.2f}%)')
    ax2.errorbar(xs, sp_ch50,  yerr=sp_ch50_e,  marker='^', lw=2.0, capsize=3, color=C_AMBER, label=f'50% Ch. (mean {np.mean(sp_ch50):.2f}%)')

    # Separate development split from later frozen-configuration evaluations.
    ax2.axvline(0.5, color='#94A3B8', ls='-.', lw=1.0)
    ax2.text(2.5, 62.0, 'Splits 2-5: frozen config, shared cohort', ha='center', va='top',
             fontsize=8.0, color=C_TEAL, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.25', fc=C_BG_TEAL, ec=C_TEAL, lw=0.7))

    ax2.set_xticks(xs)
    ax2.set_xticklabels(sp_labels)
    ax2.set_ylabel('AUPRC (%)')
    ax2.set_ylim(43, 63.5)
    ax2.set_title('(b) P12 Repeated Random Splits (15 Runs)')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='lower right', fontsize=7.6, frameon=True, facecolor='white', framealpha=0.92)

    fig.tight_layout()
    save_both(fig, 'results')


# ---------------------------------------------------------------------------
# Figure 3: Module ablations and descriptive development variants
# ---------------------------------------------------------------------------
def make_ablations():
    full = load_seed_summary('split1')
    abl_specs = [
        ('w/o Seq Conv\n(3.0K)', 'no_seq'),
        ('w/o Pairwise\n(7.8K)', 'no_pair'),
        ('w/o Stat-FiLM\n(18.9K)', 'no_stat'),
        ('w/o JEPA\nAlign', 'no_alignment'),
        ('w/o Miss\nGate', 'no_gate'),
    ]
    abl_res = [(lbl, load_seed_summary(dn)) for lbl, dn in abl_specs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={'width_ratios': [1.2, 1.0]})

    # Panel (a): Delta AUPRC (ablation - full)
    y = np.arange(len(abl_res))
    h = 0.25
    d_clean = [r['clean'][0] - full['clean'][0] for _, r in abl_res]
    d_ch30  = [r['ch30'][0]  - full['ch30'][0]  for _, r in abl_res]
    d_ch50  = [r['ch50'][0]  - full['ch50'][0]  for _, r in abl_res]

    ax1.axvline(0.0, color='#334155', lw=1.0)
    ax1.barh(y - h, d_clean, h, label='Clean AUPRC', color=C_NAVY)
    ax1.barh(y,     d_ch30,  h, label='30% Whole-Channel', color=C_TEAL)
    ax1.barh(y + h, d_ch50,  h, label='50% Whole-Channel', color=C_AMBER)

    for i, (dc, d3, d5) in enumerate(zip(d_clean, d_ch30, d_ch50)):
        for off, val in ((-h, dc), (0, d3), (h, d5)):
            xpos = val - 0.08 if val < 0 else val + 0.08
            ha = 'right' if val < 0 else 'left'
            ax1.text(xpos, i + off, f'{val:+.2f}', va='center', ha=ha, fontsize=7.2, color='#1E293B')

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for lbl, _ in abl_res])
    ax1.invert_yaxis()
    ax1.set_xlabel(r'$\Delta$ AUPRC vs. Full TempoSet v4 (percentage points)')
    ax1.set_xlim(-3.0, 1.45)
    ax1.set_title('(a) 3-Seed Module Ablations (P12 Split 1)')
    ax1.grid(axis='x', linestyle='--', alpha=0.35)
    ax1.legend(loc='lower left', bbox_to_anchor=(0, -0.38), ncol=3, fontsize=7.2, frameon=False)

    # Panel (b): Descriptive development variants; multiple factors changed jointly.
    variants = DATA['exploratory_variants']
    params_k = np.array(variants['parameters_thousands'])
    labels_v = variants['labels']
    v_clean = np.array(variants['clean'])
    v_ch30 = np.array(variants['ch30'])
    v_ch50 = np.array(variants['ch50'])

    ax2.plot(params_k, v_clean, marker='o', lw=2.1, color=C_NAVY, label='Clean AUPRC')
    ax2.plot(params_k, v_ch30,  marker='s', lw=2.1, color=C_TEAL, label='30% Whole-Channel')
    ax2.plot(params_k, v_ch50,  marker='^', lw=2.1, color=C_AMBER, label='50% Whole-Channel')

    for px, yc, lbl in zip(params_k, v_clean, labels_v):
        dy = 0.7 if 'v4' not in lbl else 0.7
        ax2.text(px, yc + dy, lbl, ha='center', va='bottom', fontsize=7.8,
                 fontweight='bold' if 'v4' in lbl else 'normal',
                 color=C_CORAL if 'v4' in lbl else '#334155')

    ax2.set_xlabel('Model Parameters (thousands)')
    ax2.set_ylabel('P12 Split 1 AUPRC (%)')
    ax2.set_xlim(330, 945)
    ax2.set_ylim(43.5, 58.6)
    ax2.set_title('(b) Exploratory Development Variants')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92)

    fig.tight_layout()
    save_both(fig, 'ablations')


# ---------------------------------------------------------------------------
# Figure 4: 5-Split Degradation Profiles Across All 3 Corruption Modes
# ---------------------------------------------------------------------------
def make_corruption_profiles():
    profiles = DATA['corruption_profiles']
    ap_mean = {k: [r[0] for r in v['auprc']] for k, v in profiles.items()}
    ap_std = {k: [r[1] for r in v['auprc']] for k, v in profiles.items()}
    ar_mean = {k: [r[0] for r in v['auroc']] for k, v in profiles.items()}
    ar_std = {k: [r[1] for r in v['auroc']] for k, v in profiles.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7))
    x = np.array([0, 10, 30, 50])
    styles = [
        ('random',  'Random Point Deletion',     C_BLUE,  'o', '-'),
        ('block',   'Contiguous Block Deletion', C_TEAL,  's', '--'),
        ('channel', 'Whole-Channel Blackout',    C_CORAL, '^', '-'),
    ]

    for mode, label, color, marker, ls in styles:
        m = np.array(ap_mean[mode]); s = np.array(ap_std[mode])
        ax1.plot(x, m, marker=marker, ls=ls, lw=2.0, color=color, label=label)
        ax1.fill_between(x, m - s, m + s, color=color, alpha=0.12)

        m2 = np.array(ar_mean[mode]); s2 = np.array(ar_std[mode])
        ax2.plot(x, m2, marker=marker, ls=ls, lw=2.0, color=color, label=label)
        ax2.fill_between(x, m2 - s2, m2 + s2, color=color, alpha=0.12)

    ax1.set_xticks(x)
    ax1.set_xlabel('Matched Observation Deletion Budget (%)')
    ax1.set_ylabel('5-Split Mean AUPRC (%)')
    ax1.set_ylim(45.5, 61.0)
    ax1.set_title('(a) AUPRC Across Matched-Budget Corruptions')
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92)

    ax2.set_xticks(x)
    ax2.set_xlabel('Matched Observation Deletion Budget (%)')
    ax2.set_ylabel('5-Split Mean AUROC (%)')
    ax2.set_ylim(81.5, 89.5)
    ax2.set_title('(b) AUROC Across Matched-Budget Corruptions')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92)

    fig.tight_layout()
    save_both(fig, 'corruption_profiles')


if __name__ == '__main__':
    make_architecture()
    make_results()
    make_ablations()
    make_corruption_profiles()
    print('Generated all 4 figures in', OUT)
