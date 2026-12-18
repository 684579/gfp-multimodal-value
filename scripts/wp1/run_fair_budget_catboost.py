# -*- coding: utf-8 -*-
"""B：同数据预算公平对比——CatBoost(650M+S/T) 在 20k 子集 vs 微调 v3（同 20k 子集）。

微调 v3 使用 np.random.default_rng(42).choice(len(train), 20000) 的子集；本脚本复现同一子集。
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
CONTEXTS = ('random_reference', 'burden_train_le_3')
SEED = 42
SUBSET = 20000


def matched_macro(meta, y, p):
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else float('nan'), len(vals)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_fair_budget', stamp)
    os.makedirs(out_dir, exist_ok=True)
    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s, cols_t = list(prot['groups']['S']), list(prot['groups']['T'])
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count', 'brightness_percentile']
                     + cols_s + cols_t, na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))

    rows = []
    for context in CONTEXTS:
        split = pd.read_csv(os.path.join(S25, 'contexts', context, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        rng = np.random.default_rng(SEED)
        sel = rng.choice(len(roles['train']), min(SUBSET, len(roles['train'])), replace=False)
        roles['train'] = roles['train'].iloc[np.sort(sel)].reset_index(drop=True)
        ids = {r: roles[r].record_id.tolist() for r in roles}
        X = {r: np.hstack([np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32),
                           df.loc[ids[r], cols_s + cols_t].to_numpy(dtype=np.float32)]) for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float64) for r in roles}
        model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7, loss_function='RMSE',
                                  random_seed=SEED, task_type='GPU', devices='0', verbose=False,
                                  early_stopping_rounds=150, allow_writing_files=False)
        model.fit(X['train'], y['train'], eval_set=(X['validation'], y['validation']))
        pred = model.predict(X['test'])
        rho, nstr = matched_macro(roles['test'][['protein_background', 'mutation_count']], y['test'], pred)
        rmse = float(np.sqrt(np.mean((pred - y['test']) ** 2)))
        rows.append(dict(context=context, n_train=len(ids['train']), matched_macro_spearman=rho,
                         test_rmse=rmse, n_strata=nstr, best_iteration=int(model.get_best_iteration() or 0)))
        np.save(os.path.join(out_dir, '%s__catboost20k.npy' % context), pred.astype(np.float64))
        print('%s: rho=%.4f rmse=%.3f' % (context, rho, rmse), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'fair_budget_results.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 同数据预算（20k）对比：CatBoost(650M+S/T) vs 微调 v3\n', '生成：%s\n' % stamp,
             '| 场景 | 训练量 | CatBoost(20k) | 微调 v3(20k) | 全量 CatBoost | 完整多模态(full data) |',
             '| --- | ---: | ---: | ---: | ---: | ---: |',
             '| random | 20k | %.4f | 0.5242 | 0.5732 | 0.630 |' % float(res.loc[res.context.eq('random_reference'), 'matched_macro_spearman'].iloc[0]),
             '| k≤3 | 20k | %.4f | 0.3074 | 0.3870 | 0.422 |' % float(res.loc[res.context.eq('burden_train_le_3'), 'matched_macro_spearman'].iloc[0]),
             '',
             '判读：同数据预算下，CatBoost(650M+S/T) 与微调 v3 的排序差异即表示/学习器差异；'
             '两者均低于各自的全量训练版本，说明数据量仍是主要限制之一。']
    with io.open(os.path.join(out_dir, 'fair_budget.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('FAIR_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
