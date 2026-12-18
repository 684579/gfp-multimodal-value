# -*- coding: utf-8 -*-
"""r2 §3.4: q∈{1,2,5,10,20}% 筛选曲线 + precision@q（OHE vs full，amacGFP/ppluGFP2）。"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
QS = (0.01, 0.02, 0.05, 0.10, 0.20)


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
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    import io, json
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str}, keep_default_na=False)
        ids = sp[sp.role.eq('test')].record_id.tolist()
        y = ydf.loc[ids, 'brightness_percentile'].to_numpy(float)
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
        p_full = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_42', 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
        p_full = p_full.loc[ids, 'y_pred'].to_numpy(float)
        for q in QS:
            g1, pr1 = gq(y, p_ohe, q)
            g2, pr2 = gq(y, p_full, q)
            rows.append(dict(context=ctx, q_pct=int(q * 100), ohe_gain=g1, ohe_prec=pr1,
                             full_gain=g2, full_prec=pr2, diff_gain=g2 - g1))
            print(ctx, '%d%%' % (q * 100), 'OHE %+.2f/%.3f  full %+.2f/%.3f  diff %+.2f' % (g1, pr1, g2, pr2, g2 - g1), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'qsweep.csv'), index=False, encoding='utf-8-sig')
    print('QSWEEP_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
