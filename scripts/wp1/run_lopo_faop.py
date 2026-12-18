# -*- coding: utf-8 -*-
"""LOPO F−A 决定性实验：GFP 四 LOPO 场景 × 650M+S/T × F/A/P/O × Ridge+CatBoost × 5 seeds。

A=现值置零保留缺失（冻结 content_transform 规则）；P=背景×负荷×缺失模式×缺失数层内置换；
O=650M 单独。与外部 F/A/O/P 面板同构，与冻结 GFP 内容对照同规则。"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_wp1_ridge import matched_macro, LAMBDAS  # noqa: E402

S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
DATA = os.path.join(ROOT, 'data')
SCENARIOS = ('lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
SEEDS = (42, 123, 2024, 3407, 8888)


def ridge_fit(xt, yt, xv, yv, xs):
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


def catboost_fit(xt, yt, xv, yv, xs, seed):
    m = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7, loss_function='RMSE',
                          random_seed=seed, task_type='GPU', devices='0', gpu_ram_part=0.3,
                          verbose=False, early_stopping_rounds=150, allow_writing_files=False)
    m.fit(xt, yt, eval_set=(xv, yv))
    return m.predict(xs)


def impute(arr, med):
    out = arr.copy()
    mask = ~np.isfinite(out)
    if mask.any():
        out[mask] = np.take(med, np.where(mask)[1])
    return out.astype(np.float32)


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_lopo_faop', stamp); os.makedirs(out, exist_ok=True)
    prot = json.load(open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s = list(prot['groups']['S'])
    cols_t = list(prot['groups']['T'])
    read_cols = ['record_id', 'protein_background', 'mutation_count', 'brightness_percentile'] + cols_s + cols_t
    df = pd.read_csv(CSV, usecols=read_cols, na_values=[''], keep_default_na=False, low_memory=False)
    df = df.set_index('record_id', drop=True)
    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            split = pd.read_csv(os.path.join(S25, 'contexts', scenario, 'seed_%d' % seed, 'split_assignments.csv.gz'),
                                dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                                keep_default_na=False)
            roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
            ids = {r: roles[r].record_id.tolist() for r in roles}
            y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float64) for r in roles}
            meta_test = roles['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
            q = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in roles}
            n = len(ids['test'])
            tr_idx = np.arange(len(ids['train']))
            for mod, cols in (('S', cols_s), ('T', cols_t)):
                F = {r: df.loc[ids[r], cols].to_numpy(dtype=np.float64) for r in roles}
                # A：现值置零保留缺失
                A = {}
                for r in roles:
                    arr = F[r].copy()
                    arr[np.isfinite(arr)] = 0.0
                    A[r] = arr
                # P：背景×负荷×缺失模式×缺失数层内置换（对全数据集行）
                full_ids = pd.concat([roles[r] for r in roles], ignore_index=True)
                pos_of = {rec: i for i, rec in enumerate(full_ids.record_id.tolist())}
                full_F = df.loc[full_ids.record_id.tolist(), cols].to_numpy(dtype=np.float64)
                key = (full_ids.protein_background.astype(str) + '|' + full_ids.mutation_count.astype(int).astype(str)
                       + '|' + pd.DataFrame(np.isnan(full_F)).astype(int).astype(str).agg(''.join, axis=1)
                       + '|' + np.isnan(full_F).sum(1).astype(int).astype(str))
                rng = np.random.default_rng(seed)
                perm = np.empty(len(full_F), dtype=int)
                for _, gidx in pd.Series(np.arange(len(full_F))).groupby(key).groups.items():
                    perm[gidx] = rng.permutation(gidx)
                full_P = full_F[perm]
                P = {}
                for r in roles:
                    P[r] = full_P[np.array([pos_of[i] for i in ids[r]])].copy()
                variants = {'F': F, 'A': A, 'P': P}
                for cond, Xm in variants.items():
                    med = np.nanmedian(np.hstack([q['train'], Xm['train']]), axis=0)
                    X = {r: impute(np.hstack([q[r], Xm[r]]), med) for r in roles}
                    p_r = ridge_fit(X['train'], y['train'], X['validation'], y['validation'], X['test'])
                    p_c = catboost_fit(X['train'], y['train'], X['validation'], y['validation'], X['test'], seed)
                    for learner, p in (('Ridge', p_r), ('CatBoost', p_c)):
                        rho, n_strata = matched_macro(meta_test, y['test'], p)
                        rmse = float(np.sqrt(np.mean((p - y['test']) ** 2)))
                        rows.append(dict(scenario=scenario, seed=seed, modality=mod, condition=cond,
                                         learner=learner, rho=rho, rmse=rmse, n_strata=n_strata))
                # O = 650M alone (once per seed per modality redundant; run once)
            Qx = {r: q[r] for r in roles}
            p_r = ridge_fit(Qx['train'], y['train'], Qx['validation'], y['validation'], Qx['test'])
            p_c = catboost_fit(Qx['train'], y['train'], Qx['validation'], y['validation'], Qx['test'], seed)
            for learner, p in (('Ridge', p_r), ('CatBoost', p_c)):
                rho, n_strata = matched_macro(meta_test, y['test'], p)
                rmse = float(np.sqrt(np.mean((p - y['test']) ** 2)))
                rows.append(dict(scenario=scenario, seed=seed, modality='O', condition='O',
                                 learner=learner, rho=rho, rmse=rmse, n_strata=n_strata))
            pd.DataFrame(rows).to_csv(os.path.join(out, 'lopo_faop_partial.csv'), index=False, encoding='utf-8-sig')
            print(scenario, seed, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'lopo_faop.csv'), index=False, encoding='utf-8-sig')
    print('=== LOPO F-A 汇总（学习者 × 模态 × 场景，5 seeds 均值）===')
    for learner, g in res.groupby('learner'):
        piv = g.pivot_table(index=['scenario', 'modality'], columns='condition', values='rho', aggfunc='mean')
        piv['F-A'] = piv['F'] - piv['A']
        piv['F-P'] = piv['F'] - piv['P']
        print('---', learner, '---')
        print(piv.round(4).to_string())
    print('LOPO_FAOP_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
