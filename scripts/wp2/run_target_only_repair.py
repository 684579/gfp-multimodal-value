# -*- coding: utf-8 -*-
"""无标签目标域修复：按层对预测做标准化/分位数对齐，再评估筛选。"""
from __future__ import annotations

import io
import json
import os

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python\runs'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
CTX = ['lopo_amacGFP', 'lopo_ppluGFP2', 'lopo_cgreGFP']
MIN_G = 30


def metrics(df, pred):
    d = df.copy(); d['pred'] = pred
    rho, wr, bs = [], [], []
    for _, g in d.groupby(['background', 'k']):
        if len(g) < MIN_G or np.std(g.y) == 0:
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
    ydf = pd.read_csv(CSV, usecols=['record_id', 'brightness_percentile'],
                      na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in CTX:
        split = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        te = split[split.role.eq('test')].reset_index(drop=True)
        test = pd.DataFrame({'background': te.protein_background.astype(str), 'k': te.mutation_count.astype(int),
                             'y': ydf.loc[te.record_id, 'brightness_percentile'].to_numpy(float)})
        test['stratum'] = test.background + '|' + test.k.astype(str)
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                    allow_pickle=True)['prediction'].astype(float)
        variants = {'raw': p}
        mu, sd = float(np.mean(p)), float(np.std(p))
        z = p.copy()
        for s, idx in test.groupby('stratum').groups.items():
            q = p[idx]
            m, s_ = float(np.mean(q)), float(np.std(q))
            z[idx] = (q - m) / (s_ if s_ > 1e-9 else 1.0) * sd + mu
        variants['target_stratum_zscores'] = z
        # quantile alignment to pooled distribution
        q = np.sort(p)
        qa = p.copy()
        for s, idx in test.groupby('stratum').groups.items():
            sub = p[idx]
            ranks = sub.argsort().argsort() / max(1, len(sub) - 1) * (len(q) - 1)
            qa[idx] = q[np.round(ranks).astype(int)]
        variants['target_stratum_quantile'] = qa
        for tag, pred in variants.items():
            m = metrics(test, pred); m.update(context=ctx, tag=tag); rows.append(m)
            print(ctx, tag, 'rho=%.4f screen=%.2f rmse=%.2f' % (m['macro_rho'], m['screen'], m['rmse']), flush=True)
    res = pd.DataFrame(rows)
    out = os.path.join(ROOT, 'output_per_stratum_diag')
    res.to_csv(os.path.join(out, 'target_only_repair.csv'), index=False, encoding='utf-8-sig')
    print('TARGET_ONLY_OK')


if __name__ == '__main__':
    main()
