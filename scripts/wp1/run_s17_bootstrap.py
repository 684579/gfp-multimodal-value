# -*- coding: utf-8 -*-
"""含训练重采样的分层 bootstrap：LOPO amacGFP，650M vs 650M+S17，Ridge，100 次。"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
S17 = os.path.join(ROOT, 'data', 'gfp_s17_af2style.csv.gz')
S_COLS = ['af2_sasa_min', 'af2_sasa_mean', 'af2_sasa_max', 'af2_relative_sasa_min',
          'af2_relative_sasa_mean', 'af2_relative_sasa_max', 'af2_cb_contacts_8A_min',
          'af2_cb_contacts_8A_mean', 'af2_cb_contacts_8A_max', 'af2_ca_center_distance_min',
          'af2_ca_center_distance_mean', 'af2_ca_center_distance_max', 'af2_core_fraction',
          'af2_mutated_pair_ca_distance_min', 'af2_mutated_pair_ca_distance_mean',
          'af2_mutated_pair_ca_distance_max', 'af2_mutated_pair_ca_contact_8A_fraction']
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def macro(y, p, strata):
    vals = []
    for _, idx in strata.groupby(strata).groups.items():
        if len(idx) < 30 or np.std(p[idx]) == 0 or np.std(y[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def ridge(xt, yt, xv, yv, xs):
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
    out = os.path.join(ROOT, 'output_s17_bootstrap', stamp); os.makedirs(out, exist_ok=True)
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile'], na_values=[''], keep_default_na=False,
                     low_memory=False).set_index('record_id')
    s17 = pd.read_csv(S17).set_index('record_id')
    mean = np.load(os.path.join(ROOT, 'data', 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(ROOT, 'data', 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    sp = pd.read_csv(os.path.join(S25, 'contexts', 'lopo_amacGFP', 'seed_42', 'split_assignments.csv.gz'),
                     dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                     keep_default_na=False)
    tr = sp[sp.role.eq('train')].reset_index(drop=True)
    va = sp[sp.role.eq('validation')].reset_index(drop=True)
    te = sp[sp.role.eq('test')].reset_index(drop=True)
    y_tr = df.loc[tr.record_id, 'brightness_percentile'].to_numpy(float)
    y_va = df.loc[va.record_id, 'brightness_percentile'].to_numpy(float)
    y_te = df.loc[te.record_id, 'brightness_percentile'].to_numpy(float)
    b_tr = np.asarray(mean[np.array([row_of[i] for i in tr.record_id])], dtype=np.float32)
    b_va = np.asarray(mean[np.array([row_of[i] for i in va.record_id])], dtype=np.float32)
    b_te = np.asarray(mean[np.array([row_of[i] for i in te.record_id])], dtype=np.float32)
    s_tr = s17.loc[tr.record_id, S_COLS].to_numpy(float)
    s_va = s17.loc[va.record_id, S_COLS].to_numpy(float)
    s_te = s17.loc[te.record_id, S_COLS].to_numpy(float)
    med = np.nanmedian(s_tr, axis=0)
    for arr in (s_tr, s_va, s_te):
        m = ~np.isfinite(arr)
        if m.any():
            arr[m] = np.take(med, np.where(m)[1])
    strata_tr = tr['protein_background'].astype(str) + '|' + tr['mutation_count'].astype(int).astype(str)
    strata_te = te['protein_background'].astype(str) + '|' + te['mutation_count'].astype(int).astype(str)
    rng = np.random.default_rng(20261126)
    deltas, rho0s, rho1s = [], [], []
    for rep in range(100):
        pool = pd.concat([tr[['record_id']], va[['record_id']]], ignore_index=True)
        y_pool = np.concatenate([y_tr, y_va])
        b_pool = np.vstack([b_tr, b_va])
        s_pool = np.vstack([s_tr, s_va])
        strata_pool = pd.concat([strata_tr.reset_index(drop=True),
                                 (va['protein_background'].astype(str) + '|' + va['mutation_count'].astype(int).astype(str)).reset_index(drop=True)], ignore_index=True)
        chosen = []
        for _, gi in pd.Series(range(len(strata_pool))).groupby(strata_pool).groups.items():
            ii = rng.choice(gi, size=len(gi), replace=True)
            chosen.extend(ii.tolist())
        chosen = np.array(chosen)
        xt, yt = b_pool[chosen], y_pool[chosen]
        xs_ = s_pool[chosen]
        p0 = ridge(xt, yt, b_va, y_va, b_te)
        p1 = ridge(np.hstack([xt, xs_]), yt, np.hstack([b_va, s_va]), y_va, np.hstack([b_te, s_te]))
        r0 = macro(y_te, p0, strata_te)
        r1 = macro(y_te, p1, strata_te)
        deltas.append(r1 - r0); rho0s.append(r0); rho1s.append(r1)
    res = pd.DataFrame(dict(rep=range(100), rho_650M=rho0s, rho_650M_S17=rho1s, delta=deltas))
    res.to_csv(os.path.join(out, 's17_bootstrap.csv'), index=False)
    summ = dict(n=100, delta_mean=float(np.mean(deltas)), delta_sd=float(np.std(deltas)),
                delta_p025=float(np.percentile(deltas, 2.5)), delta_p975=float(np.percentile(deltas, 97.5)),
                n_positive=int(np.sum(np.array(deltas) > 0)))
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'))
    print(summ, flush=True)
    print('S17_BOOT_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
