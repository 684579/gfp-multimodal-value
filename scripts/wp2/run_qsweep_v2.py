# -*- coding: utf-8 -*-
"""r2 q-sweep v2：与 §3.6/S11 同口径（full = 5 种子各自 5% 增益的均值）。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
QS = (0.01, 0.02, 0.05, 0.10, 0.20)
SEEDS = (42, 123, 2024, 3407, 8888)


def gq(y, p, q):
    n = int(np.ceil(q * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    gain = float(np.mean(y[sel]) - np.mean(y))
    true_top = np.argsort(-y, kind='stable')[:n]
    prec = float(len(set(sel) & set(true_top)) / n)
    return gain, prec


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_qsweep', stamp); os.makedirs(out, exist_ok=True)
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str}, keep_default_na=False)
        ids = sp[sp.role.eq('test')].record_id.tolist()
        y = np.load(os.path.join(STRONG, 'targets', ctx + '.npz'), allow_pickle=True)['targets'].astype(float)
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
        full = []
        for seed in SEEDS:
            df = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_%d' % seed, 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
            full.append(df.loc[ids, 'y_pred'].to_numpy(np.float64))
        for q in QS:
            g1, pr1 = gq(y, p_ohe, q)
            gains = [gq(y, p, q)[0] for p in full]
            precs = [gq(y, p, q)[1] for p in full]
            g2, pr2 = float(np.mean(gains)), float(np.mean(precs))
            rows.append(dict(context=ctx, q_pct=int(q * 100), ohe_gain=g1, ohe_prec=pr1,
                             full_gain=g2, full_prec=pr2, diff_gain=g2 - g1))
            print(ctx, '%d%%' % (q * 100), 'OHE %+.2f/%.3f  full(5-seed mean) %+.2f/%.3f  diff %+.2f' % (g1, pr1, g2, pr2, g2 - g1), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'qsweep.csv'), index=False, encoding='utf-8-sig')
    print('QSWEEP_V2_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
