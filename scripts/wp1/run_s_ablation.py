# -*- coding: utf-8 -*-
"""GFP 特征数量消融：650M + S44 vs 650M + 随机 17 列 S（5 组）。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
OUT = os.path.join(ROOT, 'output_s_ablation')
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
SCEN = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
        'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def macro(df, y, p):
    key = df['protein_background'].astype(str) + '|' + df['mutation_count'].astype(int).astype(str)
    vals = []
    for _, idx in df.groupby(key).groups.items():
        if len(idx) < 30 or np.std(p[idx]) == 0 or np.std(y[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)), len(vals)


def fit(xt, yt, xv, yv, xs):
    mu, sd = xt.mean(0), xt.std(0)
    keep = sd > 1e-12
    xt, xv, xs = [(x[:, keep] - mu[keep]) / sd[keep] for x in (xt, xv, xs)]
    ym = float(yt.mean()); yc = yt - ym
    G = np.asarray(xt.T @ xt, dtype=np.float64); b = np.asarray(xt.T @ yc, dtype=np.float64)
    best = None
    for lam in LAMBDAS:
        w = np.linalg.solve(G + float(len(yt)) * lam * np.eye(G.shape[0]), b)
        r = float(np.sqrt(np.mean((xv @ w + ym - yv) ** 2)))
        if best is None or r < best[0]:
            best = (r, w)
    return xs @ best[1] + ym


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(OUT, stamp); os.makedirs(out, exist_ok=True)
    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s, cols_t = list(prot['groups']['S']), list(prot['groups']['T'])
    read = ['record_id', 'protein_background', 'mutation_count', 'brightness_percentile'] + cols_s + cols_t
    df = pd.read_csv(CSV, usecols=read, na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    mean = np.load(os.path.join(ROOT, 'data', 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(ROOT, 'data', 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    rng = np.random.default_rng(20261126)
    subsets = [sorted(rng.choice(len(cols_s), 17, replace=False).tolist()) for _ in range(5)]
    rows = []
    for sc in SCEN:
        sp = pd.read_csv(os.path.join(S25, 'contexts', sc, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                         keep_default_na=False)
        parts = {r: sp[sp.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: parts[r].record_id.tolist() for r in parts}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(float) for r in parts}
        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in parts}
        st = {r: df.loc[ids[r], cols_s + cols_t].to_numpy(float) for r in parts}
        med = np.nanmedian(st['train'], axis=0)
        for r in parts:
            arr = st[r]; m = ~np.isfinite(arr)
            if m.any():
                arr[m] = np.take(med, np.where(m)[1])
        meta = parts['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
        # baseline
        p0 = fit(base['train'], y['train'], base['validation'], y['validation'], base['test'])
        r0, _ = macro(meta, y['test'], p0)
        rows.append(dict(scenario=sc, config='650M', rho=r0, delta=0.0))
        # S44
        x = {r: np.hstack([base[r], st[r]]) for r in parts}
        p = fit(x['train'], y['train'], x['validation'], y['validation'], x['test'])
        r44, _ = macro(meta, y['test'], p)
        rows.append(dict(scenario=sc, config='S44', rho=r44, delta=r44 - r0))
        # S17 subsets
        for j, cols in enumerate(subsets):
            xs = {r: st[r][:, cols] for r in parts}
            p = fit(np.hstack([base['train'], xs['train']]), y['train'],
                    np.hstack([base['validation'], xs['validation']]), y['validation'],
                    np.hstack([base['test'], xs['test']]))
            r17, _ = macro(meta, y['test'], p)
            rows.append(dict(scenario=sc, config='S17_%d' % j, rho=r17, delta=r17 - r0))
        print(sc, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 's_ablation.csv'), index=False, encoding='utf-8-sig')
    agg = res[res.config.str.startswith('S17')].groupby('scenario')['delta'].agg(['mean', 'std']).reset_index()
    agg44 = res[res.config.eq('S44')].set_index('scenario')['delta']
    agg['S44_delta'] = agg.scenario.map(agg44)
    agg.to_csv(os.path.join(out, 's_ablation_summary.csv'), index=False, encoding='utf-8-sig')
    print(agg.to_string(index=False))
    print('S_ABLATION_OK', out)


if __name__ == '__main__':
    main()
