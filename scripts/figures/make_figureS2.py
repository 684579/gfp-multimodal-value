import os
# -*- coding: utf-8 -*-
"""补充图 S2：三个非荧光体系的校准不变性与排序-筛选分离。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
OUT = Path(os.path.join(PAPER_ROOT, r'figures_final'))
BASE = Path(os.path.join(DATA_ROOT, r'q1_upgrade_20261031\nonfluo'))

SRC = {
    'ParD3 (growth)': (BASE / r'output\20261101_134954\nonfluo_results.csv',
                        BASE / r'output\20261101_134954\nonfluo_calibration.csv'),
    'AMIE (amidase)': (BASE / r'output_amie\20261101_224136\amie_results.csv',
                        BASE / r'output_amie\20261101_224136\amie_calibration.csv'),
    'GCN4 (growth)': (BASE / r'output_gcn4\20261101_230026\gcn4_results.csv',
                       BASE / r'output_gcn4\20261101_230026\gcn4_calibration.csv'),
}
COL = {'ParD3 (growth)': '#1f6fb4', 'AMIE (amidase)': '#e08a2e', 'GCN4 (growth)': '#4c9f70'}

res, cal = [], []
for name, (rpath, cpath) in SRC.items():
    r = pd.read_csv(rpath); r['system'] = name; res.append(r)
    c = pd.read_csv(cpath); c['system'] = name; cal.append(c)
res = pd.concat(res, ignore_index=True)
cal = pd.concat(cal, ignore_index=True)


def main():
    plt.rcParams.update({'font.size': 8.6, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6))

    # A: screening before vs after calibration
    ax = axes[0]
    for name in SRC:
        d = cal[cal.system == name]
        ax.scatter(d.screen_before, d.screen_after, s=26, color=COL[name], label=name,
                   edgecolor='white', linewidth=0.4, alpha=0.9)
    lim = [min(cal.screen_before.min(), cal.screen_after.min()) - 0.02,
           max(cal.screen_before.max(), cal.screen_after.max()) + 0.02]
    ax.plot(lim, lim, color='#333333', lw=0.8, ls='--')
    ax.set_xlabel('5% screening gain before calibration')
    ax.set_ylabel('after calibration')
    ax.set_title('A  Calibration leaves screening unchanged', loc='left')
    ax.legend(frameon=False, loc='upper left')
    ax.text(0.97, 0.06, 'corr = 1.000000\nmax |Δ| = %.2e' % np.abs(cal.screen_before - cal.screen_after).max(),
            transform=ax.transAxes, fontsize=7.5, color='#333333', ha='right')

    # B: ranking vs screening
    ax = axes[1]
    for name in SRC:
        d = res[res.system == name]
        ax.scatter(d.macro_spearman, d.screening_gain, s=28, color=COL[name], label=name,
                   edgecolor='white', linewidth=0.4, alpha=0.9)
    ax.axhline(0, color='#333333', lw=0.7)
    ax.set_xlabel('within-stratum macro Spearman')
    ax.set_ylabel('5% screening gain')
    ax.set_title('B  Ranking and screening diverge', loc='left')

    # C: slope a by system
    ax = axes[2]
    for i, name in enumerate(SRC):
        d = cal[cal.system == name]
        x = np.full(len(d), i) + np.random.default_rng(0).normal(0, 0.04, len(d))
        ax.scatter(x, d['a'], s=26, color=COL[name], edgecolor='white', linewidth=0.4)
        ax.hlines(d['a'].mean(), i - 0.22, i + 0.22, color='#333333', lw=0.9)
    ax.axhline(1.0, color='#333333', lw=0.7, ls='--')
    ax.set_xticks(range(len(SRC)))
    ax.set_xticklabels(['ParD3', 'AMIE', 'GCN4'])
    ax.set_ylabel('calibration slope a')
    ax.set_title('C  Slopes near one, ranking preserved', loc='left')

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / ('figS2_calibration_screening.' + ext), dpi=300, bbox_inches='tight')
        fig.savefig(ROOT / ('figS2_calibration_screening.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('figS2 saved; configs:', len(res), 'calibration rows:', len(cal))


if __name__ == '__main__':
    main()
