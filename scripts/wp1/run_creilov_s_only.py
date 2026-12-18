# -*- coding: utf-8 -*-
"""CreiLOV：650M 与 650M+S / 650M+T / 650M+S+T 分别对照（S-only 口径对齐）。"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
EXT = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_features_python'
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
MEAN_TRAIN = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python\mean\CreiLOV'
MEAN_TEST = r'D:\proproject\scripts\gfp_modality_experiments\results\creilov_test_esm650_features_python_v2\mean_test'
CONTEXTS = ('burden_low_k2_3', 'burden_expanded_matched_42', 'burden_expanded_matched_123',
            'burden_expanded_matched_2024', 'burden_expanded_matched_3407', 'burden_expanded_matched_8888',
            'burden_expanded_all')
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def load_mean_dir(path):
    parts, hashes = [], []
    for b in sorted(glob.glob(os.path.join(path, '*'))):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        parts.append(z['mean'].astype(np.float32))
        hashes.append(z['sequence_sha256'])
    return np.vstack(parts), np.concatenate(hashes).astype('<U64')


def macro(mc, y, p):
    vals = []
    for k in np.unique(mc):
        idx = np.where(mc == k)[0]
        if len(idx) < 30:
            continue
        yy, pp = y[idx], p[idx]
        if np.std(yy) == 0 or np.std(pp) == 0:
            continue
        r = float(np.corrcoef(pd.Series(pp).rank(), pd.Series(yy).rank())[0, 1])
        if np.isfinite(r):
            vals.append(r)
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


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
    out = os.path.join(ROOT, 'output_creilov_s_only', stamp); os.makedirs(out, exist_ok=True)
    schema = json.load(open(os.path.join(EXT, 'feature_schema.json'), encoding='utf-8'))
    cols_s, cols_t = list(schema['S']), list(schema['T'])
    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'mutant_sequence', 'mutation_count', 'DMS_score'])
    feat = pd.read_csv(os.path.join(EXT, 'external_feature_table.csv.gz'),
                       usecols=['record_id'] + cols_s + cols_t, na_values=[''], keep_default_na=False,
                       low_memory=False).set_index('record_id')
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'))
    pop = pop.merge(splits[['record_id'] + list(CONTEXTS)], on='record_id', how='left').set_index('record_id')
    mtr, htr = load_mean_dir(MEAN_TRAIN)
    tr_pos = {h: i for i, h in enumerate(htr.tolist())}
    mte, hte = load_mean_dir(MEAN_TEST)
    te_pos = {h: i for i, h in enumerate(hte.tolist())}
    import hashlib
    rows = []
    for ctx in CONTEXTS:
        tr_ids = pop.index[pop[ctx].eq('train')].tolist()
        va_ids = pop.index[pop[ctx].eq('validation')].tolist()
        te_ids = pop.index[pop[ctx].eq('test')].tolist()

        def mean_rows(ids, lookup):
            hs = [hashlib.sha256(pop.loc[i, 'mutant_sequence'].encode()).hexdigest() for i in ids]
            return [lookup[x] for x in hs]
        try:
            itr, iva, ite = mean_rows(tr_ids, tr_pos), mean_rows(va_ids, tr_pos), mean_rows(te_ids, te_pos)
        except KeyError as exc:
            print(ctx, 'skip', exc, flush=True); continue
        b_tr, b_va, b_te = mtr[itr], mtr[iva], mte[ite]
        st_tr = feat.loc[tr_ids, cols_s + cols_t].to_numpy(float)
        st_va = feat.loc[va_ids, cols_s + cols_t].to_numpy(float)
        st_te = feat.loc[te_ids, cols_s + cols_t].to_numpy(float)
        med = np.nanmedian(st_tr, axis=0)
        for arr in (st_tr, st_va, st_te):
            m = ~np.isfinite(arr)
            if m.any():
                arr[m] = np.take(med, np.where(m)[1])
        y_tr = pop.loc[tr_ids, 'DMS_score'].to_numpy(float)
        y_va = pop.loc[va_ids, 'DMS_score'].to_numpy(float)
        y_te = pop.loc[te_ids, 'DMS_score'].to_numpy(float)
        mc_te = pop.loc[te_ids, 'mutation_count'].to_numpy(int)
        nS = len(cols_s)
        res = {}
        for cfg, xtr, xva, xte in [
            ('650M', b_tr, b_va, b_te),
            ('650M+S', np.hstack([b_tr, st_tr[:, :nS]]), np.hstack([b_va, st_va[:, :nS]]), np.hstack([b_te, st_te[:, :nS]])),
            ('650M+T', np.hstack([b_tr, st_tr[:, nS:]]), np.hstack([b_va, st_va[:, nS:]]), np.hstack([b_te, st_te[:, nS:]])),
            ('650M+S+T', np.hstack([b_tr, st_tr]), np.hstack([b_va, st_va]), np.hstack([b_te, st_te]))]:
            p = ridge(xtr, y_tr, xva, y_va, xte)
            r, n = macro(mc_te, y_te, p)
            res[cfg] = r
        rows.append(dict(context=ctx, **res))
        print(ctx, {k: round(v, 4) for k, v in res.items()}, flush=True)
    out_df = pd.DataFrame(rows)
    out_df['dS'] = out_df['650M+S'] - out_df['650M']
    out_df['dT'] = out_df['650M+T'] - out_df['650M']
    out_df['dST'] = out_df['650M+S+T'] - out_df['650M']
    out_df.to_csv(os.path.join(out, 'creilov_s_only.csv'), index=False, encoding='utf-8-sig')
    print(out_df[['context', '650M', '650M+S', '650M+T', '650M+S+T', 'dS', 'dT', 'dST']].to_string(index=False))
    print('CREILOV_S_ONLY_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
