# -*- coding: utf-8 -*-
"""r2 P0-6: (a_s,b_s) 与 ‖T−id‖ 报告（复用冻结 OHE 验证预测）。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python\runs'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
MIN_G = 30


def affine(p, y):
    if len(p) < 3 or np.var(p) <= 1e-12:
        return 1.0, float(np.mean(y) - np.mean(p))
    a = float(np.cov(p, y, bias=True)[0, 1] / np.var(p))
    if not np.isfinite(a) or a <= 1e-6:
        a = 1e-6
    b = float(np.mean(y) - a * np.mean(p))
    return a, b


def screen(y, p, q=0.05):
    n = int(np.ceil(q * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    return float(np.mean(y[sel]) - np.mean(y))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_calib_params', stamp); os.makedirs(out, exist_ok=True)
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2'):
        split = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        test = split[split.role.eq('test')].reset_index(drop=True)
        val = split[split.role.eq('validation')].reset_index(drop=True)
        jobs = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge']
        job = jobs[0]
        run_id = job['job_id'].replace('strong_', '')
        b = joblib.load(os.path.join(V2, run_id, 'core', 'bundle.joblib'))
        idx = int(b['selection']['selected_index'])
        ohe_test = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                           allow_pickle=True)['prediction'].astype(float)
        va = pd.DataFrame({'background': val.protein_background.astype(str),
                           'k': val.mutation_count.astype(int),
                           'y': b['validation_targets'].astype(float),
                           'p': b['validation_predictions'][:, idx].astype(float)})
        va['stratum'] = va.background + '|' + va.k.astype(str)
        te = pd.DataFrame({'background': test.protein_background.astype(str),
                           'k': test.mutation_count.astype(int),
                           'y': ydf.loc[test.record_id, 'brightness_percentile'].to_numpy(float),
                           'p': ohe_test})
        te['stratum'] = te.background + '|' + te.k.astype(str)
        g0 = affine(va.p.to_numpy(float), va.y.to_numpy(float))
        params = {}
        devs = []
        n_with_param = 0
        for k, g in va.groupby('stratum'):
            if len(g) >= MIN_G:
                params[k] = affine(g.p.to_numpy(float), g.y.to_numpy(float))
                n_with_param += 1
            else:
                params[k] = g0
            a_s, b_s = params[k]
            devs.append(np.abs((a_s - 1) * g.p.to_numpy(float) + b_s))
        a_s = np.array([params[k][0] for k in params])
        b_s = np.array([params[k][1] for k in params])
        dev_all = np.concatenate(devs) if devs else np.array([0.0])
        # apply per-stratum to test; report screening raw vs calibrated vs oracle
        p_cal = np.array([params.get(k, g0)[0] * p + params.get(k, g0)[1] for k, p in zip(te.stratum, te.p.to_numpy(float))])
        oracle = {}
        for k, g in te.groupby('stratum'):
            if len(g) >= MIN_G:
                oracle[k] = affine(g.p.to_numpy(float), g.y.to_numpy(float))
        p_ora = np.array([oracle.get(k, g0)[0] * p + oracle.get(k, g0)[1]
                          for k, p in zip(te.stratum, te.p.to_numpy(float))])
        res = dict(context=ctx, n_strata_fitted=n_with_param,
                   median_abs_a_minus_1=float(np.median(np.abs(a_s - 1))),
                   max_abs_a_minus_1=float(np.max(np.abs(a_s - 1))),
                   median_abs_b=float(np.median(np.abs(b_s))),
                   max_abs_b=float(np.max(np.abs(b_s))),
                   median_dev_id=float(np.median(dev_all)),
                   mean_dev_id=float(np.mean(dev_all)),
                   screen_raw=screen(te.y.to_numpy(float), te.p.to_numpy(float)),
                   screen_source_cal=screen(te.y.to_numpy(float), p_cal),
                   screen_oracle=screen(te.y.to_numpy(float), p_ora))
        rows.append(res)
        pd.DataFrame([(k, params[k][0], params[k][1]) for k in params],
                     columns=['stratum', 'a', 'b']).to_csv(
            os.path.join(out, ctx + '_stratum_params.csv'), index=False, encoding='utf-8-sig')
        print(ctx, res, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'calib_params_summary.csv'), index=False, encoding='utf-8-sig')
    print('CALIB_PARAMS_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
