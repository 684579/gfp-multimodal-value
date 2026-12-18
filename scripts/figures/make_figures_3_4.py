import os
# -*- coding: utf-8 -*-
"""生成论文图件 v1：图3（训练覆盖）与图4（内容对照）。

运行：PyCharm 直接 Run（解释器 D:/ancn/CondaEnvs/LPT_py39/python.exe）
输出：fig3_*.png/pdf、fig4_*.png/pdf
"""
from pathlib import Path
import numpy as np
import pandas as pd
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
S26 = Path(os.path.join(GFP_RESULTS, r'stage26c_control_test_release_python\analysis'))
S27 = Path(os.path.join(GFP_RESULTS, r'stage27_corrected_content_control_resolved36k_python\analysis'))
CL = Path(os.path.join(GFP_RESULTS, r'creilov_joint_test_python\analysis'))

C_GFP = '#1f6fb4'
C_EXT = '#c0392b'
C_S = '#4c9f70'
C_T = '#8a5fb5'


def fig3():
    s26 = pd.read_csv(S26 / 'performance_contrasts_summary.csv')
    s26d = pd.read_csv(S26 / 'performance_contrasts.csv')
    cl = pd.read_csv(CL / 'performance_replicate_summary.csv')

    pol = [('validation_le_3', 'Rule A (≤3)'), ('validation_le_5_matched', 'Rule B (≤5)')]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.1))

    ax = axes[0]
    sub = s26[(s26.model == 'full') & (s26.metric == 'matched_macro_spearman')
              & (s26.min_stratum_n == 30) & (s26.threshold_role == 'primary')]
    det = s26d[(s26d.model == 'full') & (s26d.metric == 'matched_macro_spearman')
               & (s26d.min_stratum_n == 30) & (s26d.threshold_role == 'primary')]
    for i, (lvl, lab) in enumerate(pol):
        row = sub[sub.fixed_level == lvl]
        m, sd = float(row['mean'].iloc[0]), float(row['sd'].iloc[0])
        ax.bar(i, m, 0.55, color=C_GFP, alpha=0.85, yerr=sd, capsize=3)
        d = det[det.fixed_level == lvl].value.to_numpy()
        ax.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d, s=16, color='#222222', zorder=3)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks(range(len(pol)))
    ax.set_xticklabels([p[1] for p in pol], fontsize=8.5)
    ax.set_ylabel('Δ matched macro Spearman', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('A  GFP: ranking gain', loc='left', fontsize=9.5, fontweight='bold')

    ax = axes[1]
    sub = s26[(s26.model == 'full') & (s26.metric == 'neg_matched_macro_rmse')
              & (s26.min_stratum_n == 30) & (s26.threshold_role == 'primary')]
    det = s26d[(s26d.model == 'full') & (s26d.metric == 'neg_matched_macro_rmse')
               & (s26d.min_stratum_n == 30) & (s26d.threshold_role == 'primary')]
    for i, (lvl, lab) in enumerate(pol):
        row = sub[sub.fixed_level == lvl]
        m, sd = float(row['mean'].iloc[0]), float(row['sd'].iloc[0])
        ax.bar(i, m, 0.55, color='#e08a2e', alpha=0.9, yerr=sd, capsize=3)
        d = det[det.fixed_level == lvl].value.to_numpy()
        ax.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d, s=16, color='#222222', zorder=3)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks(range(len(pol)))
    ax.set_xticklabels([p[1] for p in pol], fontsize=8.5)
    ax.set_ylabel('RMSE reduction', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('B  GFP: error reduction', loc='left', fontsize=9.5, fontweight='bold')

    # C: CreiLOV full low vs expanded groups
    ax = axes[2]
    c = cl[(cl.family == 'catboost') & (cl.model == 'full') & (cl.profile == 'creilov_main')
           & (cl.metric == 'matched_macro_spearman') & (cl.min_stratum_n == 30)]
    low = c[c.context == 'burden_low_k2_3']['mean'].iloc[0]
    exp = c[c.context.str.startswith('burden_expanded_matched')].sort_values('context')
    vals = exp['mean'].to_numpy()
    ax.bar(0, low, 0.6, color='#9aa7b8', alpha=0.9)
    ax.scatter(np.zeros(1), [low], s=18, color='#222222', zorder=3)
    ax.bar(1, vals.mean(), 0.6, color=C_EXT, alpha=0.85)
    ax.scatter(np.full(len(vals), 1) + np.linspace(-0.1, 0.1, len(vals)), vals, s=18, color='#222222', zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low (982)', 'Expanded (14,150)'], fontsize=8.5)
    ax.set_ylabel('Matched macro Spearman', fontsize=9)
    ax.set_ylim(0.5, 0.95)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('C  CreiLOV: equal-size expansion', loc='left', fontsize=9.5, fontweight='bold')

    # D: full - B change
    ax = axes[3]
    f = cl[(cl.family == 'catboost') & (cl.profile == 'creilov_main') & (cl.metric == 'matched_macro_spearman')
           & (cl.min_stratum_n == 30) & (cl.model.isin(['full', 'base']))]
    piv = f.pivot_table(index='context', columns='model', values='mean').reset_index()
    piv['diff'] = piv['full'] - piv['base']
    d_low = float(piv[piv.context == 'burden_low_k2_3']['diff'].iloc[0])
    d_exp = piv[piv.context.str.startswith('burden_expanded_matched')]['diff'].to_numpy()
    ax.bar(0, d_low, 0.55, color='#9aa7b8')
    ax.bar(1, d_exp.mean(), 0.55, color='#7f8c8d')
    ax.scatter(np.full(len(d_exp), 1) + np.linspace(-0.08, 0.08, len(d_exp)), d_exp, s=16, color='#222222', zorder=3)
    ax.scatter([0], [d_low], s=16, color='#222222', zorder=3)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low', 'Expanded'], fontsize=8.5)
    ax.set_ylabel('full − B (matched macro Spearman)', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('D  CreiLOV: relative modality gain', loc='left', fontsize=9.5, fontweight='bold')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig3_training_coverage.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig3 saved')


def fig4():
    s27 = pd.read_csv(S27 / 'contrasts_summary.csv')
    s27d = pd.read_csv(S27 / 'contrasts.csv')
    cl = pd.read_csv(CL / 'content_permutation_summary.csv')

    conds = [('train_le_3', 'train ≤3'), ('train_le_5', 'train ≤5')]
    contrasts = [('F_minus_A', 'F − A'), ('F_minus_P', 'F − P')]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.2))

    for ax, metric, ylab, title in (
            (axes[0], 'matched_macro_spearman', 'Δ matched macro Spearman', 'A  GFP: ranking effect'),
            (axes[1], 'neg_matched_macro_rmse', 'RMSE reduction', 'B  GFP: error effect')):
        xs = np.arange(len(conds) * len(contrasts))
        for j, (cond, _) in enumerate(conds):
            for i, (con, _) in enumerate(contrasts):
                x = j * len(contrasts) + i
                for mod, color, off in (('S', C_S, -0.16), ('T', C_T, 0.16)):
                    sub = s27[(s27.metric == metric) & (s27.min_stratum_n == 30)
                              & (s27.threshold_role == 'primary') & (s27.condition == cond)
                              & (s27.contrast == con) & (s27.modality == mod)]
                    det = s27d[(s27d.metric == metric) & (s27d.min_stratum_n == 30)
                               & (s27d.threshold_role == 'primary') & (s27d.condition == cond)
                               & (s27d.contrast == con) & (s27d.modality == mod)]
                    if sub.empty:
                        continue
                    flat = sub['mean'].to_numpy()
                    m = float(flat.mean())
                    sd = float(sub['sd'].to_numpy().mean())
                    ax.bar(x + off, m, 0.28, color=color, alpha=0.9, yerr=sd, capsize=2)
                    vals = det.value.to_numpy()
                    if len(vals):
                        ax.scatter(np.full(len(vals), x + off) + np.linspace(-0.06, 0.06, len(vals)),
                                   vals, s=9, color='#222222', zorder=3)
        ax.axhline(0, color='#333333', lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(['≤3\nF−A', '≤3\nF−P', '≤5\nF−A', '≤5\nF−P'], fontsize=8)
        ax.set_ylabel(ylab, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold')
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=C_S, label='S'), Patch(color=C_T, label='T')],
                   frameon=False, fontsize=8, loc='upper left')

    ax = axes[2]
    c = cl[(cl.profile == 'creilov_main') & (cl.metric == 'matched_macro_spearman')
           & (cl.min_stratum_n == 30) & (cl.modality.isin(['S', 'T']))].drop_duplicates(
        subset=['context', 'modality'])
    low = c[c.context == 'burden_low_k2_3']
    exp = c[c.context.str.startswith('burden_expanded_matched')]
    for j, mod in enumerate(('S', 'T')):
        color = C_S if mod == 'S' else C_T
        val_low = float(low[low.modality == mod]['mean'].iloc[0])
        vals = exp[exp.modality == mod]['mean'].to_numpy()
        ax.bar(j - 0.16, val_low, 0.28, color=color, alpha=0.5)
        ax.bar(j + 0.16, vals.mean(), 0.28, color=color, alpha=0.95)
        ax.scatter(np.full(len(vals), j + 0.16) + np.linspace(-0.05, 0.05, len(vals)), vals,
                   s=12, color='#222222', zorder=3)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['S', 'T'], fontsize=9)
    ax.set_ylabel('Δ matched macro Spearman', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('C  CreiLOV: real vs shuffled', loc='left', fontsize=9.5, fontweight='bold')
    axes[2].legend(handles=[Patch(color='#999999', alpha=0.5, label='low (982)'),
                            Patch(color='#999999', alpha=0.95, label='expanded (5 groups)')],
                   frameon=False, fontsize=7.5, loc='lower right')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig4_content_contrast.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig4 saved')


if __name__ == '__main__':
    fig3()
    fig4()
    print('FIG3_4_OK')
