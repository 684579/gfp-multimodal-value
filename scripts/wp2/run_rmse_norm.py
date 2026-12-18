# -*- coding: utf-8 -*-
"""r2 P1-3: RMSE/SD_y 归一化数字（§3.6 与 Table 2 涉及的成对数值）。"""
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
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_rmse_norm', stamp); os.makedirs(out, exist_ok=True)
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2', 'lopo_cgreGFP'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str}, keep_default_na=False)
        ids = sp[sp.role.eq('test')].record_id.tolist()
        y = ydf.loc[ids, 'brightness_percentile'].to_numpy(float)
        sdy = float(np.std(y))
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
        p_full = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_42', 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
        p_full = p_full.loc[ids, 'y_pred'].to_numpy(float)
        rows.append(dict(context=ctx, sd_y=sdy,
                         ohe_rmse=float(np.sqrt(np.mean((p_ohe - y) ** 2))),
                         ohe_rmse_over_sd=float(np.sqrt(np.mean((p_ohe - y) ** 2)) / sdy),
                         full_rmse=float(np.sqrt(np.mean((p_full - y) ** 2))),
                         full_rmse_over_sd=float(np.sqrt(np.mean((p_full - y) ** 2)) / sdy)))
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'rmse_norm.csv'), index=False, encoding='utf-8-sig')
    print('RMSE_NORM_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
