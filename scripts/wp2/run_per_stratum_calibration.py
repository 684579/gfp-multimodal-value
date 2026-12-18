# -*- coding: utf-8 -*-
"""分层校准实验：raw / global affine / per-background / per-stratum。

校准参数只用验证集拟合；测试集只评估一次。目标：检验"分层校准能否修复池化筛选，
同时保持层内排序"。
"""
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
S23 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage23_corrected_q_main_5seeds_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python\runs'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
CONTEXTS = ['random_reference', 'burden_train_le_3', 'burden_train_le_5',
            'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2']
MIN_G = 30


def affine(p, y):
    if len(p) < 3 or np.var(p) <= 1e-12:
        return 1.0, float(np.mean(y) - np.mean(p))
    a = float(np.cov(p, y, bias=True)[0, 1] / np.var(p))
    if not np.isfinite(a) or a <= 1e-6:
        a = 1e-6
    b = float(np.mean(y) - a * np.mean(p))
    return a, b


def fit_groups(val, key):
    params = {}
    g0 = affine(val['p'].to_numpy(float), val['y'].to_numpy(float))
    for k, g in val.groupby(key):
        if len(g) >= MIN_G:
            params[k] = affine(g['p'].to_numpy(float), g['y'].to_numpy(float))
        else:
            params[k] = g0
    return params, g0


def apply_params(df, params, g0, key):
    a = np.array([params.get(k, g0)[0] for k in df[key]], dtype=float)
    b = np.array([params.get(k, g0)[1] for k in df[key]], dtype=float)
    return a * df['p'].to_numpy(float) + b


def metrics(df, pred, tag):
    d = df.copy()
    d['pred'] = pred
    rho = []
    within_rmse = []
    biases = []
    for _, g in d.groupby(['background', 'k']):
        if len(g) < MIN_G or np.std(g.y) == 0 or np.std(g.pred) == 0:
            continue
        rho.append(float(np.corrcoef(pd.Series(g.pred).rank(), pd.Series(g.y).rank())[0, 1]))
        within_rmse.append(float(np.sqrt(np.mean((g.pred - g.y) ** 2))))
        biases.append(float(np.mean(g.pred - g.y)))
    n_sel = int(np.ceil(0.05 * len(d)))
    sel = np.argsort(-d.pred.to_numpy(float), kind='stable')[:n_sel]
    return dict(tag=tag, macro_rho=float(np.mean(rho)) if rho else np.nan,
                within_rmse=float(np.mean(within_rmse)) if within_rmse else np.nan,
                between_bias=float(np.mean(np.abs(biases))) if biases else np.nan,
                rmse=float(np.sqrt(np.mean((d.pred - d.y) ** 2))),
                bias=float(np.mean(d.pred - d.y)),
                screen=float(np.mean(d.y.to_numpy(float)[sel]) - np.mean(d.y.to_numpy(float))))


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_per_stratum', stamp)
    os.makedirs(out, exist_ok=True)
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in CONTEXTS:
        split = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        test = split[split.role.eq('test')].reset_index(drop=True)
        val = split[split.role.eq('validation')].reset_index(drop=True)

        # full CatBoost
        try:
            fp = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_42', 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
            fv = pd.read_csv(os.path.join(S23, 'runs', ctx, 'seed_42', 'full', 'validation_predictions.csv.gz'),
                             usecols=['record_id', 'y_true', 'y_pred'], keep_default_na=False)
        except Exception as e:
            print('skip full', ctx, e); fp = fv = None
        models = {}
        if fp is not None:
            te = pd.DataFrame({'background': test.protein_background.astype(str),
                               'k': test.mutation_count.astype(int),
                               'y': ydf.loc[test.record_id, 'brightness_percentile'].to_numpy(float)})
            te['p'] = fp.loc[test.record_id, 'y_pred'].to_numpy(float)
            va = pd.DataFrame({'background': fv.record_id.map(dict(zip(val.record_id, val.protein_background))).astype(str),
                               'k': fv.record_id.map(dict(zip(val.record_id, val.mutation_count))).astype(int),
                               'y': fv.y_true.to_numpy(float), 'p': fv.y_pred.to_numpy(float)})
            models['full'] = (te, va)
        # OHE Ridge
        jobs = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge']
        if jobs:
            job = jobs[0]
            run_id = job['job_id'].replace('strong_', '')
            b = joblib.load(os.path.join(V2, run_id, 'core', 'bundle.joblib'))
            idx = int(b['selection']['selected_index'])
            ohe_test = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                               allow_pickle=True)['prediction'].astype(float)
            te = pd.DataFrame({'background': test.protein_background.astype(str),
                               'k': test.mutation_count.astype(int),
                               'y': ydf.loc[test.record_id, 'brightness_percentile'].to_numpy(float),
                               'p': ohe_test})
            va = pd.DataFrame({'background': val.protein_background.astype(str),
                               'k': val.mutation_count.astype(int),
                               'y': b['validation_targets'].astype(float),
                               'p': b['validation_predictions'][:, idx].astype(float)})
            models['ohe'] = (te, va)

        for mname, (te, va) in models.items():
            va = va.copy(); te = te.copy()
            g0 = affine(va.p.to_numpy(float), va.y.to_numpy(float))
            key_bg = 'background'
            key_st = 'stratum'
            va['stratum'] = va.background + '|' + va.k.astype(str)
            te['stratum'] = te.background + '|' + te.k.astype(str)
            bg_params, _ = fit_groups(va, key_bg)
            st_params, _ = fit_groups(va, key_st)
            variants = {
                'raw': te.p.to_numpy(float),
                'global': g0[0] * te.p.to_numpy(float) + g0[1],
                'per_background': apply_params(te, bg_params, g0, key_bg),
                'per_stratum': apply_params(te, st_params, g0, key_st),
            }
            for tag, pred in variants.items():
                m = metrics(te, pred, tag)
                m.update(context=ctx, model=mname)
                rows.append(m)
                np.save(os.path.join(out, '%s__%s__%s.npy' % (ctx, mname, tag)), pred.astype(np.float64))
            print(ctx, mname, 'done', flush=True)

    res = pd.DataFrame(rows)[['context', 'model', 'tag', 'macro_rho', 'within_rmse',
                              'between_bias', 'rmse', 'bias', 'screen']]
    res.to_csv(os.path.join(out, 'per_stratum_metrics.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 分层校准实验（per-stratum calibration）\n', '生成：%s\n' % stamp,
             '校准参数仅用验证集拟合；测试集只评估一次。\n']
    for m in ['full', 'ohe']:
        lines += ['\n## %s\n' % ('Full CatBoost' if m == 'full' else 'OHE Ridge'),
                  '| 场景 | 校准 | 层内宏 ρ | 层内 RMSE | 层间 bias | 总体 RMSE | 5% 筛选 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for _, r in res[res.model == m].iterrows():
            lines.append('| %s | %s | %.4f | %.2f | %.2f | %.2f | %+.2f |' % (
                r.context, r.tag, r.macro_rho, r.within_rmse, r.between_bias, r.rmse, r.screen))
    io.open(os.path.join(out, 'per_stratum_report.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('PER_STRATUM_OK', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
