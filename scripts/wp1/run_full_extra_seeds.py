# -*- coding: utf-8 -*-
"""主模型（B+Q+S+T CatBoost）补 5 个新种子；同时读取原 5 种子预测做 10 种子一致性。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
SCEN = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
        'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
NEW_SEEDS = (7, 99, 555, 7777, 31337)
OLD_SEEDS = (42, 123, 2024, 3407, 8888)


def macro(meta, y, p):
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    vals = []
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def screening(y, p):
    n = int(np.ceil(0.05 * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    return float(np.mean(y[sel]) - np.mean(y))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_full_extra_seeds', stamp); os.makedirs(out, exist_ok=True)
    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols = list(prot['groups']['B']) + list(prot['groups']['Q']) + list(prot['groups']['S']) + list(prot['groups']['T'])
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile'] + cols,
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    rows = []
    for sc in SCEN:
        split = pd.read_csv(os.path.join(S25, 'contexts', sc, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: roles[r].record_id.tolist() for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(np.float64) for r in roles}
        X = {r: df.loc[ids[r], cols].to_numpy(np.float32) for r in roles}
        meta_test = roles['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
        # original 5 seeds from frozen predictions
        for seed in OLD_SEEDS:
            fp = os.path.join(S25, 'runs', sc, 'seed_%d' % seed, 'full', 'predictions.csv.gz')
            if not os.path.exists(fp):
                continue
            p = pd.read_csv(fp, usecols=['record_id', 'y_pred'], keep_default_na=False).set_index('record_id')
            sub = p.reindex(ids['test'])
            if sub['y_pred'].isna().any():
                print('%s seed%d original predictions incomplete, skip' % (sc, seed), flush=True)
                continue
            pred = sub['y_pred'].to_numpy(np.float64)
            rows.append(dict(scenario=sc, seed=seed, source='original', rho=macro(meta_test, y['test'], pred),
                             rmse=float(np.sqrt(np.mean((pred - y['test']) ** 2))), screen=screening(y['test'], pred)))
        # new 5 seeds trained now
        for seed in NEW_SEEDS:
            model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7,
                                      loss_function='RMSE', random_seed=seed,
                                      task_type='GPU', devices='0', verbose=False,
                                      early_stopping_rounds=150, allow_writing_files=False)
            model.fit(X['train'], y['train'], eval_set=(X['validation'], y['validation']))
            pred = model.predict(X['test'])
            rows.append(dict(scenario=sc, seed=seed, source='new', rho=macro(meta_test, y['test'], pred),
                             rmse=float(np.sqrt(np.mean((pred - y['test']) ** 2))), screen=screening(y['test'], pred)))
            print('%s seed%d: rho=%.4f rmse=%.2f screen=%+.2f' % (sc, seed, rows[-1]['rho'], rows[-1]['rmse'], rows[-1]['screen']), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'full_seeds_results.csv'), index=False, encoding='utf-8-sig')
    agg = res.groupby(['scenario', 'source'])[['rho', 'rmse', 'screen']].agg(['mean', 'std', 'min', 'max'])
    agg.to_csv(os.path.join(out, 'full_seeds_summary.csv'), encoding='utf-8-sig')
    print(agg.to_string())
    print('FULL_SEEDS_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
