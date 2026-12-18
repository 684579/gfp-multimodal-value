# -*- coding: utf-8 -*-
"""全部 7 个 GFP 场景：源域分层校准 vs 目标域 oracle，量化覆盖率与可修复性。"""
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
CTX = ['random_reference', 'burden_train_le_3', 'burden_train_le_5',
       'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2']
COVERAGE = {'burden_train_le_3': 0.39, 'lopo_avGFP': 0.45, 'lopo_amacGFP': 2.37,
            'lopo_cgreGFP': 16.11, 'lopo_ppluGFP2': 37.65}
MIN_G = 30


def aff(p, y):
    if len(p) < 3 or np.var(p) <= 1e-12:
        return 1.0, float(np.mean(y) - np.mean(p))
    a = float(np.cov(p, y, bias=True)[0, 1] / np.var(p))
    if not np.isfinite(a) or a <= 1e-6:
        a = 1e-6
    return a, float(np.mean(y) - a * np.mean(p))


def fit(df):
    g = {s: aff(d.p.to_numpy(float), d.y.to_numpy(float)) for s, d in df.groupby('stratum')}
    bg = {b: aff(d.p.to_numpy(float), d.y.to_numpy(float)) for b, d in df.groupby('background')}
    g0 = aff(df.p.to_numpy(float), df.y.to_numpy(float))
    return lambda s, b, p: (g.get(s) or bg.get(b) or g0)[0] * p + (g.get(s) or bg.get(b) or g0)[1]


def metrics(df, pred):
    d = df.copy(); d['pred'] = pred
    rho, wr = [], []
    for _, g in d.groupby(['background', 'k']):
        if len(g) < MIN_G or np.std(g.y) == 0 or np.std(g.pred) == 0:
            continue
        rho.append(float(np.corrcoef(pd.Series(g.pred).rank(), pd.Series(g.y).rank())[0, 1]))
        wr.append(float(np.sqrt(np.mean((g.pred - g.y) ** 2))))
    n = int(np.ceil(0.05 * len(d)))
    sel = np.argsort(-d.pred.to_numpy(float), kind='stable')[:n]
    return float(np.mean(rho)), float(np.mean(wr)), float(np.sqrt(np.mean((d.pred - d.y) ** 2))), \
        float(np.mean(d.y.to_numpy(float)[sel]) - np.mean(d.y.to_numpy(float)))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_calibration_all', stamp)
    os.makedirs(out, exist_ok=True)
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in CTX:
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                         keep_default_na=False)
        te = sp[sp.role.eq('test')].reset_index(drop=True)
        va = sp[sp.role.eq('validation')].reset_index(drop=True)
        base = pd.DataFrame({'background': te.protein_background.astype(str), 'k': te.mutation_count.astype(int),
                             'y': ydf.loc[te.record_id, 'brightness_percentile'].to_numpy(float)})
        base['stratum'] = base.background + '|' + base.k.astype(str)
        vbase = pd.DataFrame({'background': va.protein_background.astype(str), 'k': va.mutation_count.astype(int)})
        vbase['stratum'] = vbase.background + '|' + vbase.k.astype(str)
        jobs = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge']
        if jobs:
            job = jobs[0]
            b = joblib.load(os.path.join(V2, job['job_id'].replace('strong_', ''), 'core', 'bundle.joblib'))
            idx = int(b['selection']['selected_index'])
            p = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
            te_df = base.copy(); te_df['p'] = p
            va_df = vbase.copy(); va_df['y'] = b['validation_targets'].astype(float)
            va_df['p'] = b['validation_predictions'][:, idx].astype(float)
            f_src, f_or = fit(va_df), fit(te_df)
            for tag, pred in [('raw', p),
                              ('src_stratum', np.array([f_src(s, bg, q) for s, bg, q in
                                                        zip(te_df.stratum, te_df.background, p)])),
                              ('oracle_stratum', np.array([f_or(s, bg, q) for s, bg, q in
                                                           zip(te_df.stratum, te_df.background, p)]))]:
                rho, wr, rmse, scr = metrics(te_df, pred)
                rows.append(dict(context=ctx, model='ohe', tag=tag, macro_rho=rho, within_rmse=wr,
                                 rmse=rmse, screen=scr, coverage=COVERAGE.get(ctx, np.nan)))
            print(ctx, 'ohe done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'calibration_all.csv'), index=False, encoding='utf-8-sig')
    wide = res.pivot_table(index=['context', 'coverage'], columns='tag', values='screen').reset_index()
    wide['oracle_gain'] = wide['oracle_stratum'] - wide['src_stratum']
    wide.to_csv(os.path.join(out, 'screening_delta.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 全校准对比（OHE，7 场景）\n',
             '| 场景 | 覆盖率 % | raw | 源域分层 | oracle 分层 | oracle−源域 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for _, r in wide.iterrows():
        lines.append('| %s | %.2f | %+.2f | %+.2f | %+.2f | %+.2f |' % (
            r.context, r.coverage, r.raw, r.src_stratum, r.oracle_stratum, r.oracle_gain))
    io.open(os.path.join(out, 'calibration_all.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print(wide.to_string(index=False))
    print('CAL_ALL_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
