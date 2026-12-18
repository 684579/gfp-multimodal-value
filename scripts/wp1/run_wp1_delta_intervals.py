# -*- coding: utf-8 -*-
"""WP1 增量区间：Δ = (650M+S+T) − 650M 的分层配对重采样区间（Ridge，seed42）。"""
from __future__ import annotations

import glob
import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
SCENARIOS = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
             'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
REPS = 2000
SEED = 20261012
CHUNK = 200


def row_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return (a * b).sum(1) / den


def main() -> int:
    dirs = sorted(glob.glob(os.path.join(ROOT, 'output', '*')))
    src = dirs[-1]
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_intervals', stamp)
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count', 'brightness_percentile'],
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')

    rows = []
    for scenario in SCENARIOS:
        split = pd.read_csv(os.path.join(S25, 'contexts', scenario, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        test = split.loc[split.role.eq('test')].reset_index(drop=True)
        ids = test.record_id.tolist()
        y = df.loc[ids, 'brightness_percentile'].to_numpy(dtype=np.float64)
        p0 = np.load(os.path.join(src, '%s__650M.npy' % scenario))
        p1 = np.load(os.path.join(src, '%s__650M_S_T.npy' % scenario))
        key = (test['protein_background'].astype(str) + '|' + test['mutation_count'].astype(int).astype(str)).to_numpy()
        order = np.argsort(key, kind='stable')
        uniq, starts = np.unique(key[order], return_index=True)
        bounds = list(starts[1:]) + [len(order)]
        groups = [order[a:b] for a, b in zip(starts, bounds)]
        groups = [g for g in groups if len(g) >= 30]

        def macro(pred):
            vals = []
            for g in groups:
                yy, pp = y[g], pred[g]
                if np.std(yy) == 0 or np.std(pp) == 0:
                    continue
                r = float(np.corrcoef(rankdata(yy), rankdata(pp))[0, 1])
                if np.isfinite(r):
                    vals.append(r)
            return float(np.mean(vals)) if vals else float('nan')

        point = macro(p1) - macro(p0)
        rng = np.random.default_rng(SEED)
        diffs = np.full(REPS, np.nan)
        for start in range(0, REPS, CHUNK):
            c = min(CHUNK, REPS - start)
            m0 = np.zeros(c); m1 = np.zeros(c); cnt = np.zeros(c)
            for g in groups:
                n = len(g)
                samp = rng.integers(0, n, size=(c, n))
                yy = y[g][samp]
                r0 = row_corr(rankdata(yy, axis=1), rankdata(p0[g][samp], axis=1))
                r1 = row_corr(rankdata(yy, axis=1), rankdata(p1[g][samp], axis=1))
                ok = np.isfinite(r0) & np.isfinite(r1)
                m0 += np.where(ok, r0, 0.0); m1 += np.where(ok, r1, 0.0); cnt += ok
            good = cnt > 0
            diffs[start:start + c] = np.where(good, (m1 - m0) / np.maximum(cnt, 1), np.nan)
        valid = diffs[np.isfinite(diffs)]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if valid.size else (np.nan, np.nan)
        rows.append(dict(scenario=scenario, delta=float(point), lo=float(lo), hi=float(hi),
                         valid=int(valid.size), invalid_rate=float(1 - valid.size / REPS)))
        print('%s Δ=%.4f [%.4f, %.4f]' % (scenario, point, lo, hi), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'wp1_delta_intervals.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP1 Δ 区间（650M+S+T − 650M）\n', '生成：%s；2,000 次分层配对重采样（seed %d）。\n' % (stamp, SEED),
             '| 场景 | Δ | 2.5% | 97.5% | 有效 |', '| --- | ---: | ---: | ---: | ---: |']
    for _, r in res.iterrows():
        lines.append('| %s | %+.4f | %.4f | %.4f | %d |' % (r.scenario, r.delta, r.lo, r.hi, r.valid))
    with io.open(os.path.join(out_dir, 'wp1_delta_intervals.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP1_IV_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
