import os
# -*- coding: utf-8 -*-
"""图5：A 强序列基线（GFP）；B full−OHE 配对差及敏感性区间；C CreiLOV 低突变；D 偏移机制。"""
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
GS = Path(os.path.join(GFP_RESULTS, r'gfp_strong_test_python\analysis'))
CL = Path(os.path.join(GFP_RESULTS, r'creilov_joint_test_python\analysis'))
IV = Path(os.path.join(DATA_ROOT, r'stat_intervals_20261031\output\20261031_135730\primary_intervals.csv'))
DIAG = os.path.join(DATA_ROOT, r'ohe_offset_diagnosis_20261031\output\20261031_134811_step2\step2_strata.csv')

SCEN = ['burden_train_le_3', 'burden_train_le_5', 'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2']
LAB = {'burden_train_le_3': 'k≤3→k≥4', 'burden_train_le_5': 'k≤5→k≥6', 'lopo_avGFP': 'LOPO avGFP',
       'lopo_amacGFP': 'LOPO amacGFP', 'lopo_cgreGFP': 'LOPO cgreGFP', 'lopo_ppluGFP2': 'LOPO ppluGFP2'}
C_FULL, C_OHE, C_LLR, C_650 = '#1f6fb4', '#e08a2e', '#8a5fb5', '#4c9f70'


def main():
    d = pd.read_csv(GS / 'performance_model_seed_summary.csv')
    m = d[(d.metric == 'matched_macro_spearman') & (d.min_stratum_n == 30)
          & (d.aggregation_level == 'matched_macro')]
    sel = m[((m.family == 'strong') & (m.model.isin(['seq_ohe_ridge', 'seq_ohe_llr650_ridge', 'seq_esm650_mean_ridge'])))
            | ((m.family == 'catboost') & (m.model == 'full'))]
    cl = pd.read_csv(CL / 'performance_replicate_summary.csv')
    cls = cl[(cl.profile == 'creilov_main') & (cl.metric == 'matched_macro_spearman')
             & (cl.min_stratum_n == 30) & (cl.context == 'burden_low_k2_3')]
    iv = pd.read_csv(IV)

    fig = plt.figure(figsize=(14.2, 3.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.8, 0.62, 0.95])

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(SCEN))
    width = 0.19
    series = [('full', 'Full (CatBoost)', C_FULL), ('seq_ohe_ridge', 'OHE Ridge', C_OHE),
              ('seq_ohe_llr650_ridge', 'OHE+LLR Ridge', C_LLR), ('seq_esm650_mean_ridge', '650M mean Ridge', C_650)]
    for j, (model, lab, color) in enumerate(series):
        vals = []
        for sc in SCEN:
            sub = sel[(sel.context == sc) & (sel.model == model)]
            vals.append(float(sub['mean'].iloc[0]) if not sub.empty else np.nan)
        ax.bar(x + (j - 1.5) * width, vals, width, color=color, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[s] for s in SCEN], rotation=25, ha='right', fontsize=7.8)
    ax.set_ylabel('Matched macro Spearman', fontsize=9)
    ax.set_ylim(0, 0.65)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc='upper right')
    ax.set_title('A  GFP: strong-sequence baselines', loc='left', fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 1])
    sub = iv[iv.interval_id.str.startswith('P') & (iv.interval_id.str[1:].astype(int) >= 8)].set_index('scenario')
    ys = np.arange(len(SCEN))
    pts = [float(sub.loc[sc, 'point']) for sc in SCEN]
    lo = [float(sub.loc[sc, 'lo']) for sc in SCEN]
    hi = [float(sub.loc[sc, 'hi']) for sc in SCEN]
    ax.errorbar(pts, ys, xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)],
                fmt='o', color=C_OHE, ecolor='#666666', capsize=3, markersize=4)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([LAB[s] for s in SCEN], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel('full − OHE (matched macro Spearman)', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('B  Paired difference (95% interval)', loc='left', fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 2])
    models = [('full', 'Full', C_FULL), ('seq_ohe_ridge', 'OHE', C_OHE), ('seq_esm650_mean_ridge', '650M', C_650)]
    for i, (model, lab, color) in enumerate(models):
        sub = cls[cls.model == model]
        if sub.empty:
            continue
        val = float(sub['mean'].iloc[0])
        sd = float(sub['sd'].iloc[0]) if pd.notna(sub['sd'].iloc[0]) else 0.0
        ax.bar(i, val, 0.55, color=color, alpha=0.9, yerr=sd, capsize=3)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m[1] for m in models], fontsize=8.2)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel('Matched macro Spearman', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('C  CreiLOV: low training', loc='left', fontsize=9.5, fontweight='bold')

    ax = fig.add_subplot(gs[0, 3])
    dg = pd.read_csv(DIAG)
    dg = dg[dg.n >= 30]
    palette = {'burden_train_le_3': '#7f7f7f', 'burden_train_le_5': '#2f2f2f',
               'lopo_avGFP': '#1f6fb4', 'lopo_amacGFP': '#4c9f70',
               'lopo_cgreGFP': '#e08a2e', 'lopo_ppluGFP2': '#c0392b'}
    for ctx, s in dg.groupby('context'):
        ax.scatter(s.zero_coef_frac_mean * 100, s.bias, s=20, color=palette.get(ctx, '#333'),
                   label=LAB.get(ctx, ctx), alpha=0.85)
    ax.axhline(0, color='#333333', lw=0.8)
    from scipy.stats import spearmanr
    rho = spearmanr(dg.zero_coef_frac_mean.to_numpy(), dg.bias.to_numpy()).statistic
    ax.text(0.04, 0.9, 'Spearman ρ = %.2f' % rho, transform=ax.transAxes, fontsize=7.2)
    ax.set_xlabel('Unseen categories (%)', fontsize=8)
    ax.set_ylabel('Bias', fontsize=8.5)
    ax.legend(frameon=False, fontsize=5.6, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('D  Coverage-driven offset', loc='left', fontsize=9.5, fontweight='bold')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('fig5_strong_sequence_mechanism.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('fig5 saved')


if __name__ == '__main__':
    main()
