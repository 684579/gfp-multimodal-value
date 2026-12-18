# -*- coding: utf-8 -*-
"""同一 S builder 敏感性：GFP 用 17 列（与 CreiLOV 同定义）的 S，650M vs 650M+S17。"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
S17 = os.path.join(ROOT, 'data', 'gfp_s17_af2style.csv.gz')
SCEN = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
        'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
S_COLS = [c for c in ['af2_sasa_min', 'af2_sasa_mean', 'af2_sasa_max', 'af2_relative_sasa_min',
                      'af2_relative_sasa_mean', 'af2_relative_sasa_max', 'af2_cb_contacts_8A_min',
                      'af2_cb_contacts_8A_mean', 'af2_cb_contacts_8A_max', 'af2_ca_center_distance_min',
                      'af2_ca_center_distance_mean', 'af2_ca_center_distance_max', 'af2_core_fraction',
                      'af2_mutated_pair_ca_distance_min', 'af2_mutated_pair_ca_distance_mean',
                      'af2_mutated_pair_ca_distance_max', 'af2_mutated_pair_ca_contact_8A_fraction']]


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
    out = os.path.join(ROOT, 'output_s17_sensitivity', stamp); os.makedirs(out, exist_ok=True)
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile'], na_values=[''], keep_default_na=False,
                     low_memory=False).set_index('record_id')
    s17 = pd.read_csv(S17).set_index('record_id')
    mean = np.load(os.path.join(ROOT, 'data', 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(ROOT, 'data', 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    rows = []
    for sc in SCEN:
        sp = pd.read_csv(os.path.join(S25, 'contexts', sc, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                         keep_default_na=False)
        parts = {r: sp[sp.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: parts[r].record_id.tolist() for r in parts}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(float) for r in parts}
        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in parts}
        st = {r: s17.loc[ids[r], S_COLS].to_numpy(float) for r in parts}
        med = np.nanmedian(st['train'], axis=0)
        for r in parts:
            m = ~np.isfinite(st[r])
            if m.any():
                st[r][m] = np.take(med, np.where(m)[1])
        meta = parts['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
        p0 = fit(base['train'], y['train'], base['validation'], y['validation'], base['test'])
        r0, _ = macro(meta, y['test'], p0)
        p1 = fit(np.hstack([base['train'], st['train']]), y['train'],
                 np.hstack([base['validation'], st['validation']]), y['validation'],
                 np.hstack([base['test'], st['test']]))
        r1, nstr = macro(meta, y['test'], p1)
        rows.append(dict(scenario=sc, rho_650M=r0, rho_650M_S17=r1, delta=r1 - r0, n_strata=nstr))
        print(sc, 'rho650=%.4f rhoS17=%.4f delta=%+.4f' % (r0, r1, r1 - r0), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 's17_sensitivity.csv'), index=False, encoding='utf-8-sig')
    print('S17_SENS_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
