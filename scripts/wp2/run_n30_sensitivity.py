# -*- coding: utf-8 -*-
"""n≥30 筛选敏感性与宏 rho 阈值敏感性（冻结预测重算，LOPO amacGFP/ppluGFP2）。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
SEEDS = (42, 123, 2024, 3407, 8888)
ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2'
OUT = os.path.join(ROOT, 'output_n30_sensitivity', datetime.now().strftime('%Y%m%d_%H%M%S'))


def macro_rho(meta, y, p, thr):
    key = meta.protein_background.astype(str) + '|' + meta.mutation_count.astype(int).astype(str)
    vals = []
    for _, idx in pd.Series(np.arange(len(meta))).groupby(key).groups.items():
        if len(idx) < thr or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def gq(y, p, q):
    n = int(np.ceil(q * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    return float(np.mean(y[sel]) - np.mean(y))


def main():
    os.makedirs(OUT, exist_ok=True)
    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    rows = []
    for ctx in ('lopo_amacGFP', 'lopo_ppluGFP2'):
        sp = pd.read_csv(os.path.join(S25, 'contexts', ctx, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str, 'protein_background': str, 'mutation_count': int},
                         keep_default_na=False)
        test = sp[sp.role.eq('test')].reset_index(drop=True)
        ids = test.record_id.tolist()
        y = np.load(os.path.join(STRONG, 'targets', ctx + '.npz'), allow_pickle=True)['targets'].astype(float)
        job = [e for e in plan if e['context'] == ctx and e['model'] == 'seq_ohe_ridge'][0]
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
        full = []
        for seed in SEEDS:
            df = pd.read_csv(os.path.join(S25, 'runs', ctx, 'seed_%d' % seed, 'full', 'predictions.csv.gz'),
                             usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
            full.append(df.loc[ids, 'y_pred'].to_numpy(np.float64))
        full_mean = np.mean(np.vstack(full), axis=0)
        # 层定义与 n≥30 子集
        key = test.protein_background.astype(str) + '|' + test.mutation_count.astype(int).astype(str)
        stratum_sizes = key.map(key.value_counts())
        big = stratum_sizes.to_numpy() >= 30
        # 全池 5% 增益（复现冻结值）
        g_ohe_all = gq(y, p_ohe, 0.05)
        g_full_all = gq(y, full_mean, 0.05)
        # 仅 n≥30 层内 5% 增益
        g_ohe_big = gq(y[big], p_ohe[big], 0.05) if big.sum() else np.nan
        g_full_big = gq(y[big], full_mean[big], 0.05) if big.sum() else np.nan
        # 宏 rho 阈值敏感性（OHE vs full 均种子均值口径，与正文 0.4453/0.4450 对应 seed-42 口径的对比）
        for thr in (30, 50, 100):
            r_ohe = macro_rho(test, y, p_ohe, thr)
            r_full = macro_rho(test, y, full_mean, thr)
            rows.append(dict(context=ctx, threshold=thr, rho_ohe=r_ohe, rho_full=r_full))
            print(ctx, 'thr', thr, 'OHE %.4f full %.4f' % (r_ohe, r_full), flush=True)
        rows.append(dict(context=ctx, threshold=-1, rho_ohe=g_ohe_all, rho_full=g_full_all,
                         note='5% gain all strata OHE/full'))
        rows.append(dict(context=ctx, threshold=-2, rho_ohe=g_ohe_big, rho_full=g_full_big,
                         note='5% gain n>=30 strata OHE/full'))
        print(ctx, '5%% gain: all-strata OHE %+.2f full %+.2f | n30-strata OHE %+.2f full %+.2f | n30 share %.3f' % (
            g_ohe_all, g_full_all, g_ohe_big, g_full_big, float(big.mean())), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, 'n30_sensitivity.csv'), index=False, encoding='utf-8-sig')
    print('N30_SENS_OK', OUT)


if __name__ == '__main__':
    raise SystemExit(main())
