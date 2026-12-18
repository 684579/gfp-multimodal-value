# -*- coding: utf-8 -*-
"""10 seeds 计划：为 650M vs 650M+S+T CatBoost 补 5 个新种子（原 seed 42 已有）。"""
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
SEEDS = (7, 99, 555, 7777, 31337)


def matched_macro(meta, y, p):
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
    out_dir = os.path.join(ROOT, 'output_catboost_extra_seeds', stamp)
    os.makedirs(out_dir, exist_ok=True)

    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s, cols_t = list(prot['groups']['S']), list(prot['groups']['T'])
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile'] + cols_s + cols_t,
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    split_cache = {}
    rows = []
    for scenario in SCENARIOS:
        split = pd.read_csv(os.path.join(S25, 'contexts', scenario, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: roles[r].record_id.tolist() for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float64) for r in roles}
        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in roles}
        st = {r: df.loc[ids[r], cols_s + cols_t].to_numpy(dtype=np.float32) for r in roles}
        meta_test = roles['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
        for seed in SEEDS:
            for cfg, use_st in (('650M', False), ('650M+S+T', True)):
                X = {r: (np.hstack([base[r], st[r]]) if use_st else base[r]) for r in roles}
                model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7,
                                          loss_function='RMSE', random_seed=seed,
                                          task_type='GPU', devices='0', verbose=False,
                                          early_stopping_rounds=150, allow_writing_files=False)
                model.fit(X['train'], y['train'], eval_set=(X['validation'], y['validation']))
                pred = model.predict(X['test'])
                rho, nstr = matched_macro(meta_test, y['test'], pred)
                rmse = float(np.sqrt(np.mean((pred - y['test']) ** 2)))
                rows.append(dict(scenario=scenario, seed=seed, config=cfg, rho=rho, rmse=rmse, n_strata=nstr))
                np.save(os.path.join(out_dir, '%s__%d__%s.npy' % (scenario, seed, cfg.replace('+', '_'))),
                        pred.astype(np.float64))
                print('%s seed%d %s: rho=%.4f rmse=%.3f' % (scenario, seed, cfg, rho, rmse), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'extra_seeds_results.csv'), index=False, encoding='utf-8-sig')
    print('EXTRA_SEEDS_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
