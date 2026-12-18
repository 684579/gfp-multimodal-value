# -*- coding: utf-8 -*-
"""诊断：分层校准为何未修复筛选——比较源域拟合 vs 目标域 oracle，仿射 vs 等渗。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python\runs'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
CTX = ['lopo_amacGFP', 'lopo_ppluGFP2']
MIN_G = 30


def aff(p, y):
    if len(p) < 3 or np.var(p) <= 1e-12:
        return 1.0, float(np.mean(y) - np.mean(p))
    a = float(np.cov(p, y, bias=True)[0, 1] / np.var(p))
    if not np.isfinite(a) or a <= 1e-6:
        a = 1e-6
    return a, float(np.mean(y) - a * np.mean(p))


def metrics(df, pred):
    d = df.copy(); d['pred'] = pred
    rho, wr, bs = [], [], []
    for _, g in d.groupby(['background', 'k']):
        if len(g) < MIN_G or np.std(g.y) == 0 or np.std(g.pred) == 0:
            continue
        rho.append(float(np.corrcoef(pd.Series(g.pred).rank(), pd.Series(g.y).rank())[0, 1]))
        wr.append(float(np.sqrt(np.mean((g.pred - g.y) ** 2))))
        bs.append(float(np.mean(g.pred - g.y)))
    n = int(np.ceil(0.05 * len(d)))
    sel = np.argsort(-d.pred.to_numpy(float), kind='stable')[:n]
    return dict(macro_rho=float(np.mean(rho)), within_rmse=float(np.mean(wr)),
                between_bias=float(np.mean(np.abs(bs))),
                rmse=float(np.sqrt(np.mean((d.pred - d.y) ** 2))),
                screen=float(np.mean(d.y.to_numpy(float)[sel]) - np.mean(d.y.to_numpy(float))))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_per_stratum_diag', stamp)
    os.makedirs(out, exist_ok=True)
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in CTX:
        split = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        te = split[split.role.eq('test')].reset_index(drop=True)
        val = split[split.role.eq('validation')].reset_index(drop=True)
        test = pd.DataFrame({'background': te.protein_background.astype(str), 'k': te.mutation_count.astype(int),
                             'y': ydf.loc[te.record_id, 'brightness_percentile'].to_numpy(float)})
        test['stratum'] = test.background + '|' + test.k.astype(str)
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        b = joblib.load(os.path.join(V2, job['job_id'].replace('strong_', ''), 'core', 'bundle.joblib'))
        idx = int(b['selection']['selected_index'])
        test['p'] = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                            allow_pickle=True)['prediction'].astype(float)
        vdf = pd.DataFrame({'background': val.protein_background.astype(str), 'k': val.mutation_count.astype(int),
                            'y': b['validation_targets'].astype(float),
                            'p': b['validation_predictions'][:, idx].astype(float)})
        vdf['stratum'] = vdf.background + '|' + vdf.k.astype(str)

        variants = {'raw': test.p.to_numpy(float)}
        # source-fitted per-stratum affine (fallback: background -> global)
        g0 = aff(vdf.p.to_numpy(float), vdf.y.to_numpy(float))
        gbg = {b_: aff(d.p.to_numpy(float), d.y.to_numpy(float)) for b_, d in vdf.groupby('background')}
        g = {}
        for s, d in vdf.groupby('stratum'):
            g[s] = aff(d.p.to_numpy(float), d.y.to_numpy(float))
        def param(s, bg):
            return g.get(s) or gbg.get(bg) or g0
        variants['src_stratum_affine'] = np.array([param(s, b_)[0] * p + param(s, b_)[1]
                                                   for s, b_, p in zip(test.stratum, test.background, test.p)])
        # oracle per-stratum affine (test-fitted; upper bound only)
        o = {}
        for s, d in test.groupby('stratum'):
            o[s] = aff(d.p.to_numpy(float), d.y.to_numpy(float))
        variants['oracle_stratum_affine'] = np.array([o[s][0] * p + o[s][1] for s, p in zip(test.stratum, test.p)])
        # source-fitted per-stratum isotonic (fallback: background)
        iso_bg = {b_: IsotonicRegression(out_of_bounds='clip').fit(d.p.to_numpy(float), d.y.to_numpy(float))
                  for b_, d in vdf.groupby('background')}
        iso = {}
        for s, d in vdf.groupby('stratum'):
            iso[s] = IsotonicRegression(out_of_bounds='clip').fit(d.p.to_numpy(float), d.y.to_numpy(float))
        def ipred(s, bg, p):
            if s in iso:
                return iso[s].predict([p])[0]
            if bg in iso_bg:
                return iso_bg[bg].predict([p])[0]
            return p
        variants['src_stratum_isotonic'] = np.array([ipred(s, b_, p)
                                                     for s, b_, p in zip(test.stratum, test.background, test.p)])
        # oracle isotonic
        iso_o = {}
        for s, d in test.groupby('stratum'):
            ir = IsotonicRegression(out_of_bounds='clip').fit(d.p.to_numpy(float), d.y.to_numpy(float))
            iso_o[s] = ir.predict
        variants['oracle_stratum_isotonic'] = np.array([iso_o[s]([p])[0] for s, p in zip(test.stratum, test.p)])

        for tag, pred in variants.items():
            m = metrics(test, pred); m.update(context=ctx, tag=tag); rows.append(m)
            print(ctx, tag, 'rho=%.4f screen=%.2f rmse=%.2f' % (m['macro_rho'], m['screen'], m['rmse']), flush=True)

    res = pd.DataFrame(rows)[['context', 'tag', 'macro_rho', 'within_rmse', 'between_bias', 'rmse', 'screen']]
    res.to_csv(os.path.join(out, 'diag.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 分层校准诊断：源域 vs oracle\n',
             '| 场景 | 校准 | 层内宏 ρ | 层内 RMSE | 层间 bias | 5% 筛选 |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for _, r in res.iterrows():
        lines.append('| %s | %s | %.4f | %.2f | %.2f | %+.2f |' % (
            r.context, r.tag, r.macro_rho, r.within_rmse, r.between_bias, r.screen))
    io.open(os.path.join(out, 'diag.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('DIAG_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
