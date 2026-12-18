# -*- coding: utf-8 -*-
"""WP1 稳健性：CatBoost（GPU）在 650M 与 650M+S+T 上的对照。

七场景、seed 42；与既有 CatBoost 配置一致（1800 iters、lr 0.035、depth 7、早停 150）。
只读冻结划分与目标；输出 wp1/output_catboost/<时间戳>/。
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data')
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
SCENARIOS = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
             'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
SEED = 42


def matched_macro(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> tuple:
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30:
            continue
        yy, pp = y[idx], p[idx]
        if np.std(yy) == 0 or np.std(pp) == 0:
            continue
        rho = float(np.corrcoef(pd.Series(pp).rank(), pd.Series(yy).rank())[0, 1])
        if np.isfinite(rho):
            vals.append(rho)
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_catboost', stamp)
    os.makedirs(out_dir, exist_ok=True)

    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s = list(prot['groups']['S'])
    cols_t = list(prot['groups']['T'])
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile'] + cols_s + cols_t,
                     na_values=[''], keep_default_na=False, low_memory=False)
    df = df.set_index('record_id', drop=True)
    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))

    rows = []
    for scenario in SCENARIOS:
        split = pd.read_csv(os.path.join(S25, 'contexts', scenario, 'seed_%d' % SEED, 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: roles[r].record_id.tolist() for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float64) for r in roles}
        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in roles}
        st = {r: df.loc[ids[r], cols_s + cols_t].to_numpy(dtype=np.float32) for r in roles}
        meta_test = roles['test'][['protein_background', 'mutation_count']].reset_index(drop=True)

        for cfg, use_st in (('650M', False), ('650M+S+T', True)):
            X = {r: (np.hstack([base[r], st[r]]) if use_st else base[r]) for r in roles}
            model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7,
                                      loss_function='RMSE', random_seed=SEED,
                                      task_type='GPU', devices='0', verbose=False,
                                      early_stopping_rounds=150, allow_writing_files=False)
            model.fit(X['train'], y['train'], eval_set=(X['validation'], y['validation']))
            pred = model.predict(X['test'])
            rho, nstr = matched_macro(meta_test, y['test'], pred)
            rmse = float(np.sqrt(np.mean((pred - y['test']) ** 2)))
            rows.append(dict(scenario=scenario, config=cfg, matched_macro_spearman=rho,
                             rmse=rmse, n_test=len(pred), n_strata=nstr,
                             best_iteration=int(model.get_best_iteration() or 0)))
            np.save(os.path.join(out_dir, '%s__%s.npy' % (scenario, cfg.replace('+', '_'))),
                    pred.astype(np.float64))
            print('%s %s: rho=%.4f rmse=%.3f' % (scenario, cfg, rho, rmse), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'wp1_catboost_results.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP1 稳健性：CatBoost（650M vs 650M+S+T）\n', '生成：%s；seed=%d。\n' % (stamp, SEED),
             '| 场景 | 650M | 650M+S+T | Δ |', '| --- | ---: | ---: | ---: |']
    piv = res.pivot_table(index='scenario', columns='config', values='matched_macro_spearman')
    for sc in SCENARIOS:
        d = float(piv.loc[sc, '650M+S+T'] - piv.loc[sc, '650M'])
        lines.append('| %s | %.4f | %.4f | %+.4f |' % (sc, piv.loc[sc, '650M'], piv.loc[sc, '650M+S+T'], d))
    with io.open(os.path.join(out_dir, 'wp1_catboost.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('CATBOOST_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
