import os
# -*- coding: utf-8 -*-
"""生成论文图件 v1（只读）

图2：GFP 七场景的模态效用（base vs full 的 matched macro Spearman；Q/S/T Shapley）
图5C：OHE 偏移机制（零系数激活比例 vs 偏差；逐场景覆盖率）

运行：PyCharm 直接 Run（解释器 D:/ancn/CondaEnvs/LPT_py39/python.exe）
输出：本目录 fig2_*.png/pdf、fig5c_*.png/pdf
"""
from pathlib import Path
import io
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.6, 'axes.titlesize': 10.0, 'axes.labelsize': 9.0,
                     'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0, 'legend.fontsize': 7.5,
                     'axes.linewidth': 0.8, 'figure.dpi': 100})
import numpy as np
import pandas as pd
import os as _os
import sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while _d and not _os.path.exists(_os.path.join(_d, "config.py")):
    _d = _os.path.dirname(_d)
if _d:
    _sys.path.insert(0, _d)
from config import DATA_ROOT, ESM650, EXTERNAL_ROOT, GFP_RESULTS, PAPER_ROOT, PROTEINGYM_DIR, PYTHON

ROOT = Path(__file__).resolve().parent
STAGE25 = os.path.join(GFP_RESULTS, r'stage25_main_test_release_36000_python\analysis')
DIAG = os.path.join(DATA_ROOT, r'ohe_offset_diagnosis_20261031\output\20261031_134811_step2\step2_strata.csv')

SCEN_ORDER = ['random_reference', 'burden_train_le_3', 'burden_train_le_5',
              'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2']
SCEN_LABEL = {
    'random_reference': 'Random',
    'burden_train_le_3': 'k≤3 → k≥4',
    'burden_train_le_5': 'k≤5 → k≥6',
    'lopo_avGFP': 'LOPO avGFP',
    'lopo_amacGFP': 'LOPO amacGFP',
    'lopo_cgreGFP': 'LOPO cgreGFP',
    'lopo_ppluGFP2': 'LOPO ppluGFP2',
}
C_BASE = '#9aa7b8'
C_FULL = '#1f6fb4'


def load_tables():
    perf = pd.read_csv(Path(STAGE25) / 'performance.csv')
    summ = pd.read_csv(Path(STAGE25) / 'performance_summary.csv')
    eff = pd.read_csv(Path(STAGE25) / 'effects_summary.csv')
    return perf, summ, eff


def fig2():
    perf, summ, eff = load_tables()
    p = perf[(perf.version == 'budget36000') & (perf.metric == 'matched_macro_spearman')
             & (perf.min_stratum_n == 30) & (perf.threshold_role == 'primary')
             & (perf.model.isin(['base', 'full'])) & (perf.defined.astype(bool))]
    s = summ[(summ.version == 'budget36000') & (summ.metric == 'matched_macro_spearman')
             & (summ.min_stratum_n == 30) & (summ.threshold_role == 'primary')
             & (summ.model.isin(['base', 'full']))]
    e = eff[(eff.version == 'budget36000') & (eff.effect == 'shapley')
            & (eff.metric == 'matched_macro_spearman') & (eff.min_stratum_n == 30)
            & (eff.threshold_role == 'primary')]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), gridspec_kw={'width_ratios': [1.05, 1.0]})
    ax = axes[0]
    x = np.arange(len(SCEN_ORDER))
    rng = np.random.default_rng(0)
    for off, model, color, label in ((-0.14, 'base', C_BASE, 'Base (B)'),
                                     (0.14, 'full', C_FULL, 'Full (BQST)')):
        sub = p[p.model == model]
        for i, scen in enumerate(SCEN_ORDER):
            vals = sub[sub.scenario == scen].value.to_numpy()
            if len(vals) == 0:
                continue
            ax.scatter(np.full(len(vals), x[i] + off) + rng.normal(0, 0.02, len(vals)),
                       vals, s=18, color=color, alpha=0.55, linewidths=0, zorder=2)
            m = vals.mean()
            ax.plot([x[i] + off - 0.11, x[i] + off + 0.11], [m, m], color=color, lw=2.2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SCEN_LABEL[s_] for s_ in SCEN_ORDER], rotation=25, ha='right', fontsize=8.5)
    ax.set_ylabel('Matched macro Spearman (n≥30)', fontsize=9.5)
    ax.set_ylim(0, 0.75)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('A  Full vs base across seven GFP scenarios', loc='left', fontsize=10, fontweight='bold')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C_BASE, marker='o', lw=0, label='Base (B)', markersize=6),
                       Line2D([], [], color=C_FULL, marker='o', lw=0, label='Full (BQST)', markersize=6)],
              frameon=False, fontsize=8.5, loc='upper right')

    ax = axes[1]
    width = 0.26
    mods = [('Q', '#4c9f70'), ('S', '#e08a2e'), ('T', '#8a5fb5')]
    for j, (mod, color) in enumerate(mods):
        sub = e[e.modality == mod].set_index('scenario')
        means = [sub.loc[sc, 'mean'] if sc in sub.index else np.nan for sc in SCEN_ORDER]
        sds = [sub.loc[sc, 'sd'] if sc in sub.index else np.nan for sc in SCEN_ORDER]
        ax.bar(x + (j - 1) * width, means, width, yerr=sds, capsize=2.5,
               color=color, alpha=0.9, label=mod, error_kw=dict(lw=0.8))
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SCEN_LABEL[s_] for s_ in SCEN_ORDER], rotation=25, ha='right', fontsize=8.5)
    ax.set_ylabel('Shapley contribution', fontsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='upper right')
    ax.set_title('B  Modality contributions by scenario', loc='left', fontsize=10, fontweight='bold')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig2_modality_utility.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig2 saved')


def fig5c():
    d = pd.read_csv(DIAG)
    d = d[d.n >= 30]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5), gridspec_kw={'width_ratios': [1.1, 1.0]})

    ax = axes[0]
    palette = {'burden_train_le_3': '#7f7f7f', 'burden_train_le_5': '#2f2f2f',
               'lopo_avGFP': '#1f6fb4', 'lopo_amacGFP': '#4c9f70',
               'lopo_cgreGFP': '#e08a2e', 'lopo_ppluGFP2': '#c0392b'}
    for ctx, sub in d.groupby('context'):
        ax.scatter(sub.zero_coef_frac_mean * 100, sub.bias, s=26,
                   color=palette.get(ctx, '#333333'), label=SCEN_LABEL.get(ctx, ctx), alpha=0.85)
    ax.axhline(0, color='#333333', lw=0.8)
    from scipy.stats import spearmanr
    rho = spearmanr(d.zero_coef_frac_mean.to_numpy(), d.bias.to_numpy()).statistic
    ax.text(0.04, 0.06, 'Spearman ρ = %.3f' % rho, transform=ax.transAxes, fontsize=8.5)
    ax.set_xlabel('Unseen categories among active features (%)', fontsize=9.5)
    ax.set_ylabel('Bias: mean(pred − observed)', fontsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc='lower left', ncol=2)
    ax.set_title('A  Coverage loss tracks prediction bias', loc='left', fontsize=10, fontweight='bold')

    ax = axes[1]
    per = d.groupby('context').agg(zero=('zero_coef_frac_mean', 'mean'), bias=('bias', 'mean')).reset_index()
    per['label'] = per.context.map(SCEN_LABEL)
    per = per.set_index('label').loc[[SCEN_LABEL[c] for c in SCEN_ORDER if SCEN_LABEL[c] in per['label'].values]]
    xs = np.arange(len(per))
    ax.bar(xs, per.zero * 100, color=[palette.get(c, '#333') for c in per.index.map(
        {v: k for k, v in SCEN_LABEL.items()})], alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(per.index, rotation=25, ha='right', fontsize=8.5)
    ax.set_ylabel('Unseen-category share (%)', fontsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('B  Coverage loss by scenario (plain OHE)', loc='left', fontsize=10, fontweight='bold')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig5c_ohe_offset_mechanism.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig5c saved')


if __name__ == '__main__':
    fig2()
    fig5c()
    print('ALL_FIGURES_OK')
