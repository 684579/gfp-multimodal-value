import os
# -*- coding: utf-8 -*-
"""图1：研究设计示意（重绘版，统一配色与字号）。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os as _os
import sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d and not _os.path.exists(_os.path.join(_d, "config.py")):
    _d = _os.path.dirname(_d)
if _d:
    _sys.path.insert(0, _d)
from config import DATA_ROOT, ESM650, EXTERNAL_ROOT, GFP_RESULTS, PAPER_ROOT, PROTEINGYM_DIR, PYTHON

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, PURPLE, GREY = '#1f6fb4', '#e08a2e', '#4c9f70', '#8a5fb5', '#555555'
FILL = {'b': '#f2f7fc', 'o': '#fdf5ec', 'g': '#eef6f1', 'p': '#f5f1fa', 'k': '#f7f7f7'}


def box(ax, x, y, w, h, text, color, fill, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.010,rounding_size=0.015',
                                linewidth=1.0, edgecolor=color, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color='#222222',
            fontweight='bold' if bold else 'normal', linespacing=1.35)


def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=8, linewidth=0.9,
                                 color=GREY, shrinkA=1, shrinkB=1))


def main():
    plt.rcParams.update({'font.size': 8.6, 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # A: data
    ax = axes[0]
    ax.set_title('A  Data systems', loc='left', fontsize=11, fontweight='bold')
    box(ax, 0.03, 0.72, 0.94, 0.18,
        'GFP: 4 backgrounds · 141,144 variants\n(4 WT · 4,595 single · 136,545 multi)', BLUE, FILL['b'], 8.8, True)
    names = [('avGFP', '51,715'), ('amacGFP', '33,511'), ('cgreGFP', '24,516'), ('ppluGFP2', '31,402')]
    for i, (n, c) in enumerate(names):
        box(ax, 0.03 + i * 0.24, 0.50, 0.21, 0.16, '%s\n%s' % (n, c), BLUE, 'white', 8.2)
    box(ax, 0.03, 0.27, 0.94, 0.15, 'CreiLOV (ProteinGym): 165,407 variants\ncommon test pool 151,085', ORANGE, FILL['o'], 8.6, True)
    box(ax, 0.03, 0.05, 0.94, 0.15,
        'Targets: brightness percentile (GFP);\nDMS_score (CreiLOV) · never pooled across systems', GREY, FILL['k'], 8.0)

    # B: design
    ax = axes[1]
    ax.set_title('B  Scenarios and controls', loc='left', fontsize=11, fontweight='bold')
    box(ax, 0.03, 0.76, 0.45, 0.15, 'Random split\n70/15/15, stratified', ORANGE, FILL['o'])
    box(ax, 0.52, 0.76, 0.45, 0.15, 'Burden extrapolation\nk≤3→k≥4; k≤5→k≥6', ORANGE, FILL['o'])
    box(ax, 0.03, 0.57, 0.45, 0.15, 'Leave-one-protein-out\n4 GFP backgrounds', ORANGE, FILL['o'])
    box(ax, 0.52, 0.57, 0.45, 0.15, 'Equal-size expansion\n982 → 14,150', GREEN, FILL['g'])
    arrow(ax, (0.255, 0.76), (0.255, 0.72))
    arrow(ax, (0.745, 0.76), (0.745, 0.72))
    arrow(ax, (0.255, 0.57), (0.255, 0.53))
    arrow(ax, (0.745, 0.57), (0.745, 0.53))
    box(ax, 0.03, 0.32, 0.94, 0.17,
        'Content controls: F real · A availability only · O absent · P shuffled\n(all with Q and the other real modality retained)', GREEN, FILL['g'], 8.4, True)
    box(ax, 0.03, 0.05, 0.94, 0.20,
        'Models: CatBoost (5 seeds) × 8 combos of B/Q/S/T\nRidge sensitivity · 650M mean / OHE strong baselines', GREY, FILL['k'], 8.2)

    # C: objectives
    ax = axes[2]
    ax.set_title('C  Four evaluation objectives', loc='left', fontsize=11, fontweight='bold')
    items = [
        ('(i) Overall Spearman', 'pooled across backgrounds and burdens', GREEN, FILL['g']),
        ('(ii) Matched macro Spearman', 'within background × exact k (n≥30)', BLUE, FILL['b']),
        ('(iii) RMSE', 'absolute accuracy in original units', ORANGE, FILL['o']),
        ('(iv) Top-5% screening gain', 'fixed budget, gain over pool mean', PURPLE, FILL['p']),
    ]
    for i, (t, d, c, f) in enumerate(items):
        box(ax, 0.03, 0.78 - i * 0.19, 0.94, 0.15, t + '\n' + d, c, f, 8.4, True)
    ax.text(0.5, 0.04, 'Ranking agreement ≠ comparable error ≠ screening utility',
            ha='center', va='center', fontsize=8.2, style='italic', color='#333333')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig1_design.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig1 saved')


if __name__ == '__main__':
    main()
