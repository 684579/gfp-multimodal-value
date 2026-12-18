import os
# -*- coding: utf-8 -*-
"""补充图：P1–P13 敏感性区间森林图。"""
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

ROOT = Path(__file__).resolve().parent
IV = Path(os.path.join(DATA_ROOT, r'stat_intervals_20261031\output\20261031_135730\primary_intervals.csv'))

LAB = {
    'P1': 'random reference', 'P2': 'k≤3→k≥4', 'P3': 'k≤5→k≥6',
    'P4': 'LOPO avGFP', 'P5': 'LOPO amacGFP', 'P6': 'LOPO cgreGFP', 'P7': 'LOPO ppluGFP2',
    'P8': 'k≤3→k≥4', 'P9': 'k≤5→k≥6', 'P10': 'LOPO avGFP',
    'P11': 'LOPO amacGFP', 'P12': 'LOPO cgreGFP', 'P13': 'LOPO ppluGFP2',
}


def main():
    d = pd.read_csv(IV)
    d = d[d.status == 'ok'].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ys = np.arange(len(d))[::-1]
    for y, (_, r) in zip(ys, d.iterrows()):
        color = '#1f6fb4' if r.interval_id.startswith('P') and int(r.interval_id[1:]) <= 7 else '#e08a2e'
        ax.plot([r.lo, r.hi], [y, y], color=color, lw=1.6, solid_capstyle='butt')
        ax.scatter([r.point], [y], color=color, s=22, zorder=3)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_yticks(ys)
    labels = ['%s  %s' % (r.interval_id, LAB.get(r.interval_id, r.scenario)) for _, r in d.iterrows()]
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel('Paired difference (matched macro Spearman)', fontsize=8.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Full − base (P1–P7) and full − OHE (P8–P13)', loc='left', fontsize=9, fontweight='bold')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / ('figS_intervals_forest.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('forest saved')


if __name__ == '__main__':
    main()
