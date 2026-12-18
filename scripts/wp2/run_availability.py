# -*- coding: utf-8 -*-
"""r2 P1-5a: 每场景每模态 availability/missingness 与 Γ 回归。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
S_COLS = None
T_COLS = None
COVERAGE = {'burden_train_le_3': 0.39, 'lopo_avGFP': 0.45, 'lopo_amacGFP': 2.37,
            'lopo_cgreGFP': 16.11, 'lopo_ppluGFP2': 37.65}
# full-base increments (S10a P1-P7, scenario order random,k3,k5,av,amac,cgre,pplu)
DELTAS = {'random_reference': 0.1517, 'burden_train_le_3': 0.1309, 'burden_train_le_5': 0.0852,
          'lopo_avGFP': 0.0318, 'lopo_amacGFP': 0.1412, 'lopo_cgreGFP': 0.1008, 'lopo_ppluGFP2': 0.5276}


def main():
    global S_COLS, T_COLS
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_availability', stamp); os.makedirs(out, exist_ok=True)
    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    S_COLS, T_COLS = list(prot['groups']['S']), list(prot['groups']['T'])
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count'] + S_COLS + T_COLS,
                     na_values=[''], keep_default_na=False, low_memory=False)
    rows = []
    for ctx in ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
                'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str}, keep_default_na=False)
        tr_ids = set(sp[sp.role.eq('train')].record_id)
        te = sp[sp.role.eq('test')]
        sub = df[df.record_id.isin(te.record_id)]
        for name, cols in (('S', S_COLS), ('T', T_COLS)):
            m = sub[cols].to_numpy(float)
            n_missing_rows = int((~np.isfinite(m)).any(axis=1).sum())
            missing_share = float((~np.isfinite(m)).sum() / m.size) if m.size else np.nan
            rows.append(dict(context=ctx, modality=name, n_test=len(sub),
                             n_rows_with_missing=n_missing_rows, row_share=n_missing_rows / max(len(sub), 1),
                             cell_missing_share=missing_share))
        # Q8: always available (representation dense)
        rows.append(dict(context=ctx, modality='Q8', n_test=len(sub), n_rows_with_missing=0,
                         row_share=0.0, cell_missing_share=0.0))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'availability_by_scenario.csv'), index=False, encoding='utf-8-sig')
    # gamma regression: delta_m vs coverage (5 scenarios with coverage; n small)
    for mod, dmap in (('full−B', DELTAS),):
        xs, ys = [], []
        for ctx, cov in COVERAGE.items():
            xs.append(cov); ys.append(dmap[ctx])
        xs, ys = np.array(xs, float), np.array(ys, float)
        a1, a0 = np.polyfit(xs, ys, 1)
        r2 = 1 - float(np.sum((ys - (a0 + a1 * xs)) ** 2) / np.sum((ys - ys.mean()) ** 2))
        r = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else np.nan
        gres = dict(modality=mod, n=len(xs), slope=float(a1), intercept=float(a0), r2=r2, r=r)
        print(gres, flush=True)
        json.dump(gres, open(os.path.join(out, 'gamma_regression.json'), 'w'))
    print('AVAILABILITY_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
