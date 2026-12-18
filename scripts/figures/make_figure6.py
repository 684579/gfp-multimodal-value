import os
# -*- coding: utf-8 -*-
"""图6：WP1 — 650M 上追加 S/T 的增量（Ridge 四配置；Ridge vs CatBoost 的 Δ）。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os as _os
import sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d and not _os.path.exists(_os.path.join(_d, "config.py")):
    _d = _os.path.dirname(_d)
if _d:
    _sys.path.insert(0, _d)
from config import DATA_ROOT, ESM650, EXTERNAL_ROOT, GFP_RESULTS, PAPER_ROOT, PROTEINGYM_DIR, PYTHON
plt.rcParams.update({'font.size': 8.6, 'axes.titlesize': 10.0, 'axes.labelsize': 9.0,
                     'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0, 'legend.fontsize': 7.5,
                     'axes.linewidth': 0.8, 'figure.dpi': 100})

ROOT = Path(__file__).resolve().parent
RIDGE_CSV = Path(os.path.join(DATA_ROOT, r'q1_upgrade_20261031\wp1\output\20261031_152007\wp1_650m_st_results.csv'))
CAT_CSV = Path(os.path.join(DATA_ROOT, r'q1_upgrade_20261031\wp1\output_catboost\20261031_152001\wp1_catboost_results.csv'))
R_IV = Path(os.path.join(DATA_ROOT, r'q1_upgrade_20261031\wp1\output_intervals\20261031_152212\wp1_delta_intervals.csv'))
C_IV = Path(os.path.join(DATA_ROOT, r'q1_upgrade_20261031\wp1\output_intervals_catboost\20261031_182522\wp1_catboost_delta_intervals.csv'))
LAB = {'random_reference': 'Random', 'burden_train_le_3': 'k≤3→k≥4', 'burden_train_le_5': 'k≤5→k≥6',
       'lopo_avGFP': 'LOPO avGFP', 'lopo_amacGFP': 'LOPO amacGFP',
       'lopo_cgreGFP': 'LOPO cgreGFP', 'lopo_ppluGFP2': 'LOPO ppluGFP2'}
ORDER = list(LAB)
C = {'650M': '#9aa7b8', '650M+S': '#4c9f70', '650M+T': '#8a5fb5', '650M+S+T': '#1f6fb4'}


def main():
    d = pd.read_csv(RIDGE_CSV)
    piv = d.pivot_table(index='scenario', columns='config', values='matched_macro_spearman').loc[ORDER]
    cat = pd.read_csv(CAT_CSV).pivot_table(index='scenario', columns='config',
                                           values='matched_macro_spearman').loc[ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.4), gridspec_kw={'width_ratios': [1.3, 0.85, 0.85]})
    ax = axes[0]
    x = np.arange(len(ORDER))
    w = 0.2
    for j, cfg in enumerate(['650M', '650M+S', '650M+T', '650M+S+T']):
        ax.bar(x + (j - 1.5) * w, piv[cfg], w, color=C[cfg], label=cfg)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[s] for s in ORDER], rotation=25, ha='right', fontsize=8)
    ax.set_ylabel('Matched macro Spearman (Ridge)', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper right')
    ax.set_title('A  Ridge: four configurations', loc='left', fontsize=9.5, fontweight='bold')

    ax = axes[1]
    delta = piv['650M+S+T'] - piv['650M']
    ax.barh(np.arange(len(ORDER)), delta.to_numpy(), color=C['650M+S+T'], height=0.6)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_yticks(np.arange(len(ORDER)))
    ax.set_yticklabels([LAB[s] for s in ORDER], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Δ (Ridge)', fontsize=8.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('B  Ridge: Δ in 7/7', loc='left', fontsize=9.5, fontweight='bold')

    ax = axes[2]
    d_ridge = delta.to_numpy()
    d_cat = (cat['650M+S+T'] - cat['650M']).to_numpy()
    riv = pd.read_csv(R_IV).set_index('scenario').loc[ORDER]
    civ = pd.read_csv(C_IV).set_index('scenario').loc[ORDER]
    y = np.arange(len(ORDER))
    ax.barh(y - 0.17, d_ridge, 0.32, color=C['650M+S+T'], label='Ridge')
    ax.barh(y + 0.17, d_cat, 0.32, color='#c0392b', label='CatBoost')
    ax.errorbar(d_ridge, y - 0.17,
                xerr=[d_ridge - riv['lo'].to_numpy(), riv['hi'].to_numpy() - d_ridge],
                fmt='none', ecolor='#333333', elinewidth=0.8, capsize=2)
    ax.errorbar(d_cat, y + 0.17,
                xerr=[d_cat - civ['lo'].to_numpy(), civ['hi'].to_numpy() - d_cat],
                fmt='none', ecolor='#333333', elinewidth=0.8, capsize=2)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[s] for s in ORDER], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Δ = (650M+S+T) − 650M', fontsize=8.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.set_title('C  Two learners agree', loc='left', fontsize=9.5, fontweight='bold')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig6_wp1_650m_st_delta.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig6 saved')


if __name__ == '__main__':
    main()
