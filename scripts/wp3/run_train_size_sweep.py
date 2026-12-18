# -*- coding: utf-8 -*-
"""E1：训练量假设。Q8WTC7 上把训练集降采样到 2k/5k/10k/15k/23k，看 ΔS(650M+S − 650M)。"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402
from run_breadth_8systems import parse_mut, fit_ridge  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF_GFP = os.path.join(WP1, 'data', 'af2_gfp')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
SYSID = 'Q8WTC7_9CNID_Somermeyer_2022'
ACC = 'Q8WTC7'
SIZES = (2000, 5000, 10000, 15000, 23000)


def macro(y, p, k):
    vals = []
    for kv in np.unique(k):
        idx = np.where(k == kv)[0]
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_train_size', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    wt = str(meta.loc[SYSID, 'target_seq'])
    import glob
    pdb = sorted(glob.glob(os.path.join(AF_GFP, ACC + '*.pdb')))[0]
    values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
    df = pd.read_csv(os.path.join(DMS_DIR, SYSID + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
    df['muts'] = df.mutant.map(parse_mut)
    df = df[df.muts.notna()].reset_index(drop=True)
    df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
    df['k'] = df.muts.map(len)
    cache = {}
    s_rows = []
    for m in df.muts:
        positions = tuple(sorted(t[1] for t in m))
        if positions not in cache:
            cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
        s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
    S = np.array(s_rows, dtype=np.float64)
    z = np.load(os.path.join(EMB_DIR, SYSID + '.npz'), allow_pickle=True)
    q = z['mut'] - z['wt']
    y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
    k = df.k.to_numpy(int)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(df))
    n_tr = int(0.7 * len(df)); n_va = int(0.15 * len(df))
    te = idx[n_tr + n_va:]
    # fixed full-size validation for lambda selection
    va = idx[n_tr:n_tr + n_va]
    rows = []
    for n in SIZES:
        deltas, r0s, r1s = [], [], []
        for seed in (1, 2, 3):
            tr = idx[:n].copy()
            x0t, x0v, x0s = q[tr], q[va], q[te]
            x1t = np.hstack([q[tr], S[tr]]); x1v = np.hstack([q[va], S[va]]); x1s = np.hstack([q[te], S[te]])
            for x in (x0t, x1t, x1v, x1s):
                if np.isnan(x).any():
                    med = np.nanmedian(x, axis=0)
                    m_ = ~np.isfinite(x)
                    if m_.any():
                        x[m_] = np.take(med, np.where(m_)[1])
            p0 = fit_ridge(x0t, y[tr], x0v, y[va], x0s)
            p1 = fit_ridge(x1t, y[tr], x1v, y[va], x1s)
            r0 = macro(y[te], p0, k[te]); r1 = macro(y[te], p1, k[te])
            deltas.append(r1 - r0); r0s.append(r0); r1s.append(r1)
        rows.append(dict(train_size=n, dS_mean=float(np.mean(deltas)), dS_sd=float(np.std(deltas)),
                         rho650=float(np.mean(r0s)), rhoS=float(np.mean(r1s))))
        print('n=%d dS=%+.4f±%.4f (rho 650M %.4f -> +S %.4f)' % (n, rows[-1]['dS_mean'], rows[-1]['dS_sd'], rows[-1]['rho650'], rows[-1]['rhoS']), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'train_size_sweep.csv'), index=False, encoding='utf-8-sig')
    print('TRAIN_SIZE_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
