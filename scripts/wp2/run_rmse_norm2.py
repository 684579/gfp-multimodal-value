# -*- coding: utf-8 -*-
"""r2 P1-3 补充：层内 RMSE 与层内 RMSE/SD_y（OHE 与 full，三个 LOPO）。"""
from __future__ import annotations

import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
MIN_G = 30


def within_rmse(bg, k, y, p):
    vals = []
    df = pd.DataFrame({'bg': bg, 'k': k, 'y': y, 'p': p})
    for _, g in df.groupby(['bg', 'k']):
        if len(g) < MIN_G:
            continue
        vals.append(float(np.sqrt(np.mean((g.p - g.y) ** 2))))
    return float(np.mean(vals)) if vals else np.nan


def main():
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2', 'lopo_cgreGFP'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                         keep_default_na=False)
        te = sp[sp.role.eq('test')]
        ids = te.record_id.tolist()
        y = ydf.loc[ids, 'brightness_percentile'].to_numpy(float)
        sdy = float(np.std(y))
        bg = te.protein_background.to_numpy(); k = te.mutation_count.astype(int).to_numpy()
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
        p_full = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_42', 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
        p_full = p_full.loc[ids, 'y_pred'].to_numpy(float)
        wo = within_rmse(bg, k, y, p_ohe); wf = within_rmse(bg, k, y, p_full)
        print(ctx, 'SD_y=%.2f withinRMSE OHE=%.2f (%.2f SD) full=%.2f (%.2f SD)' % (
            sdy, wo, wo / sdy, wf, wf / sdy), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
