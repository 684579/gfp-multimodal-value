# -*- coding: utf-8 -*-
"""WP1：650M 表示 + S/T 增量实验（预注册 01）。

四个配置：650M、650M+S、650M+T、650M+S+T；Ridge（alpha = n_train × λ 网格，验证集选 λ）；
GFP 七场景（seed 42）；matched macro Spearman（n≥30）+ RMSE。
只读冻结划分与目标；不修改任何冻结结果。输出：wp1/output/<时间戳>/。
"""
from __future__ import annotations

import glob
import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data')
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
SCENARIOS = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
             'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
SEED = 42
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def matched_macro(df: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> tuple:
    vals = []
    key = df['protein_background'].astype(str) + '|' + df['mutation_count'].astype(int).astype(str)
    for _, idx in df.groupby(key).groups.items():
        if len(idx) < 30:
            continue
        r = spearman(p[idx], y[idx])
        if np.isfinite(r):
            vals.append(r)
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output', stamp)
    os.makedirs(out_dir, exist_ok=True)

    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s = list(prot['groups']['S'])
    cols_t = list(prot['groups']['T'])
    read_cols = ['record_id', 'protein_background', 'mutation_count', 'brightness_percentile'] + cols_s + cols_t
    df = pd.read_csv(CSV, usecols=read_cols, na_values=[''], keep_default_na=False, low_memory=False)
    df = df.set_index('record_id', drop=True)
    nan_s = int(df[cols_s].isna().any(axis=1).sum())
    nan_t = int(df[cols_t].isna().any(axis=1).sum())
    print('S cols %d, T cols %d, rows %d, S-missing rows %d, T-missing rows %d' % (
        len(cols_s), len(cols_t), len(df), nan_s, nan_t), flush=True)

    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))

    rows_out = []
    for scenario in SCENARIOS:
        split = pd.read_csv(os.path.join(S25, 'contexts', scenario, 'seed_%d' % SEED, 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: roles[r].record_id.tolist() for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float64) for r in roles}
        meta_test = roles['test'][['protein_background', 'mutation_count']].reset_index(drop=True)

        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in roles}
        for r in roles:
            assert (np.array([row_of[i] for i in ids[r]]) >= 0).all(), 'role contains records without 650M features'
        st = {r: df.loc[ids[r], cols_s + cols_t].to_numpy(dtype=np.float64) for r in roles}
        # 缺失处理（预注册补充）：用训练集中位数填补；缺失标记列本身保留在 S/T 中
        med = np.nanmedian(st['train'], axis=0)
        for r in roles:
            arr = st[r]
            nan_mask = ~np.isfinite(arr)
            if nan_mask.any():
                arr[nan_mask] = np.take(med, np.where(nan_mask)[1])
            st[r] = arr.astype(np.float32)
        n = {r: len(ids[r]) for r in roles}

        configs = {
            '650M': (None, None),
            '650M+S': (cols_s, None),
            '650M+T': (cols_t, None),
            '650M+S+T': (cols_s + cols_t, None),
        }
        for cfg, (extra, _) in configs.items():
            def build(role):
                if extra is None:
                    return base[role]
                cols_idx = [ (cols_s + cols_t).index(c) for c in extra ]
                return np.hstack([base[role], st[role][:, cols_idx]])
            xt, xv, xs = build('train'), build('validation'), build('test')
            mu = xt.mean(axis=0)
            sd = xt.std(axis=0)
            keep = sd > 1e-12
            xt = (xt[:, keep] - mu[keep]) / sd[keep]
            xv = (xv[:, keep] - mu[keep]) / sd[keep]
            xs = (xs[:, keep] - mu[keep]) / sd[keep]
            yt, yv, ys = y['train'], y['validation'], y['test']
            y_mean = float(yt.mean())
            yc = yt - y_mean
            G = np.asarray(xt.T @ xt, dtype=np.float64)
            b = np.asarray(xt.T @ yc, dtype=np.float64)
            best = None
            for lam in LAMBDAS:
                alpha = float(n['train']) * lam
                w = np.linalg.solve(G + alpha * np.eye(G.shape[0]), b)
                pred_val = xv @ w + y_mean
                rmse_val = float(np.sqrt(np.mean((pred_val - yv) ** 2)))
                if best is None or rmse_val < best[0]:
                    best = (rmse_val, lam, w)
            rmse_val, lam, w = best
            pred_test = xs @ w + y_mean
            np.save(os.path.join(out_dir, '%s__%s.npy' % (scenario, cfg.replace('+', '_'))),
                    pred_test.astype(np.float64))
            rho, nstr = matched_macro(meta_test, ys, pred_test)
            rmse_test = float(np.sqrt(np.mean((pred_test - ys) ** 2)))
            rows_out.append(dict(scenario=scenario, config=cfg, lambda_selected=lam,
                                 n_train=n['train'], n_test=n['test'], features=int(xt.shape[1]),
                                 val_rmse=rmse_val, test_rmse=rmse_test,
                                 matched_macro_spearman=rho, n_strata=nstr))
            print('%s %s: val=%.3f test=%.3f rho=%.4f (λ=%g)' % (
                scenario, cfg, rmse_val, rmse_test, rho, lam), flush=True)

    res = pd.DataFrame(rows_out)
    res.to_csv(os.path.join(out_dir, 'wp1_650m_st_results.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP1：650M + S/T 增量结果\n', '生成：%s；seed=%d；Ridge，λ∈验证集选择。\n' % (stamp, SEED),
             '| 场景 | 配置 | λ | matched macro Spearman | RMSE |',
             '| --- | --- | ---: | ---: | ---: |']
    for _, r in res.iterrows():
        lines.append('| %s | %s | %g | %.4f | %.3f |' % (
            r.scenario, r.config, r.lambda_selected, r.matched_macro_spearman, r.test_rmse))
    piv = res.pivot_table(index='scenario', columns='config', values='matched_macro_spearman')
    lines.append('\n## Δ = 650M+S+T − 650M（预注册判据：≥5/7 场景为正且无场景 < −0.01）\n')
    for sc in SCENARIOS:
        if sc in piv.index:
            d = float(piv.loc[sc, '650M+S+T'] - piv.loc[sc, '650M'])
            lines.append('- %s: %+.4f' % (sc, d))
    with io.open(os.path.join(out_dir, 'wp1_results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP1_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
