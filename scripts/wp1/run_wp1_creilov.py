# -*- coding: utf-8 -*-
"""WP1 外部复现：CreiLOV 上的 650M 与 650M+S/T（Ridge）。

上下文：burden_low_k2_3（982 train / 172 val / 151,085 test）与 burden_expanded_all（14,150 train）。
650M：train/val 来自 gfp_strong_sequence_features/mean/CreiLOV；test 来自 creilov_test_esm650_features_python_v2/mean_test。
S/T：stage19_external_features_python/external_feature_table.csv.gz（schema 的 S/T 列）。
只读冻结划分/特征；输出 wp1/output_creilov/<时间戳>/。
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
EXT = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_features_python'
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
MEAN_TRAIN = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python\mean\CreiLOV'
MEAN_TEST = r'D:\proproject\scripts\gfp_modality_experiments\results\creilov_test_esm650_features_python_v2\mean_test'
CONTEXTS = ('burden_low_k2_3', 'burden_expanded_matched_42', 'burden_expanded_matched_123',
            'burden_expanded_matched_2024', 'burden_expanded_matched_3407', 'burden_expanded_matched_8888',
            'burden_expanded_all')
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def load_mean_dir(path: str):
    parts, hashes = [], []
    for b in sorted(glob.glob(os.path.join(path, '*'))):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        parts.append(z['mean'].astype(np.float32))
        hashes.append(z['sequence_sha256'])
    return np.vstack(parts), np.concatenate(hashes).astype('<U64')


def matched_macro(mc: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple:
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
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_creilov', stamp)
    os.makedirs(out_dir, exist_ok=True)

    schema = json.load(io.open(os.path.join(EXT, 'feature_schema.json'), encoding='utf-8'))
    cols_s, cols_t = list(schema['S']), list(schema['T'])

    print('loading population/features/splits...', flush=True)
    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'embedding_row', 'mutant_sequence', 'protein_background',
                               'mutation_count', 'DMS_score'])
    feat = pd.read_csv(os.path.join(EXT, 'external_feature_table.csv.gz'),
                       usecols=['record_id'] + cols_s + cols_t, na_values=[''], keep_default_na=False,
                       low_memory=False).set_index('record_id')
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'))
    pop = pop.merge(splits[['record_id'] + list(CONTEXTS)], on='record_id', how='left')
    pop = pop.set_index('record_id', drop=True)
    print('population', len(pop), 'features', len(feat), flush=True)

    print('loading 650M train/val mean...', flush=True)
    mtr, htr = load_mean_dir(MEAN_TRAIN)
    extras = sorted(glob.glob(os.path.join(ROOT, 'data_creilov_extra*', '*', 'mean_extra')))
    if extras:
        mex, hex_ = load_mean_dir(extras[-1])
        mtr = np.vstack([mtr, mex])
        htr = np.concatenate([htr, hex_])
        print('merged extra mean blocks:', mex.shape, 'from', extras[-1], flush=True)
    tr_pos = {h: i for i, h in enumerate(htr.tolist())}
    print('train mean', mtr.shape, flush=True)

    print('loading 650M test mean...', flush=True)
    mte, hte = load_mean_dir(MEAN_TEST)
    te_pos = {h: i for i, h in enumerate(hte.tolist())}
    print('test mean', mte.shape, flush=True)

    rows = []
    for context in CONTEXTS:
        try:
            tr_ids = pop.index[pop[context].eq('train')].tolist()
            va_ids = pop.index[pop[context].eq('validation')].tolist()
            te_ids = pop.index[pop[context].eq('test')].tolist()
        except KeyError:
            continue
        print('%s: train %d val %d test %d' % (context, len(tr_ids), len(va_ids), len(te_ids)), flush=True)

        def mean_rows(ids, lookup):
            import hashlib
            h = [pop.loc[i, 'mutant_sequence'] for i in ids]
            hs = [hashlib.sha256(s.encode()).hexdigest() for s in h]
            idx = [lookup[x] for x in hs]
            return idx
        try:
            itr, iva = mean_rows(tr_ids, tr_pos), mean_rows(va_ids, tr_pos)
            ite = mean_rows(te_ids, te_pos)
        except KeyError as exc:
            rows.append(dict(context=context, config='not_run', reason='missing 650M mean: ' + str(exc)))
            print('%s skipped: missing mean feature %s' % (context, exc), flush=True)
            continue
        base_tr, base_va, base_te = mtr[itr], mtr[iva], mte[ite]
        st_tr = feat.loc[tr_ids, cols_s + cols_t].to_numpy(dtype=np.float64)
        st_va = feat.loc[va_ids, cols_s + cols_t].to_numpy(dtype=np.float64)
        st_te = feat.loc[te_ids, cols_s + cols_t].to_numpy(dtype=np.float64)
        med = np.nanmedian(st_tr, axis=0)
        for arr in (st_tr, st_va, st_te):
            mask = ~np.isfinite(arr)
            if mask.any():
                arr[mask] = np.take(med, np.where(mask)[1])
        y_tr = pop.loc[tr_ids, 'DMS_score'].to_numpy(dtype=np.float64)
        y_va = pop.loc[va_ids, 'DMS_score'].to_numpy(dtype=np.float64)
        y_te = pop.loc[te_ids, 'DMS_score'].to_numpy(dtype=np.float64)
        mc_te = pop.loc[te_ids, 'mutation_count'].to_numpy(dtype=int)

        n_extra = len(cols_s) + len(cols_t)
        for cfg, extra_s, extra_t in (('650M', False, False), ('650M+S', True, False),
                                      ('650M+T', False, True), ('650M+S+T', True, True)):
            cols = []
            if extra_s:
                cols += list(range(len(cols_s)))
            if extra_t:
                cols += list(range(len(cols_s), n_extra))
            Xtr = np.hstack([base_tr, st_tr[:, cols]]) if cols else base_tr
            Xva = np.hstack([base_va, st_va[:, cols]]) if cols else base_va
            Xte = np.hstack([base_te, st_te[:, cols]]) if cols else base_te
            mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0)
            keep = sd > 1e-12
            Xtr = (Xtr[:, keep] - mu[keep]) / sd[keep]
            Xva = (Xva[:, keep] - mu[keep]) / sd[keep]
            Xte = (Xte[:, keep] - mu[keep]) / sd[keep]
            ym = float(y_tr.mean()); yc = y_tr - ym
            G = np.asarray(Xtr.T @ Xtr, dtype=np.float64)
            b = np.asarray(Xtr.T @ yc, dtype=np.float64)
            best = None
            for lam in LAMBDAS:
                alpha = float(len(tr_ids)) * lam
                w = np.linalg.solve(G + alpha * np.eye(G.shape[0]), b)
                rmse = float(np.sqrt(np.mean((Xva @ w + ym - y_va) ** 2)))
                if best is None or rmse < best[0]:
                    best = (rmse, lam, w)
            rmse_val, lam, w = best
            pred = Xte @ w + ym
            np.save(os.path.join(out_dir, '%s__%s__val.npy' % (context, cfg.replace('+', '_'))),
                    (Xva @ w + ym).astype(np.float64))
            np.save(os.path.join(out_dir, '%s__%s__test.npy' % (context, cfg.replace('+', '_'))),
                    pred.astype(np.float64))
            rho, nstr = matched_macro(mc_te, y_te, pred)
            rows.append(dict(context=context, config=cfg, lambda_selected=lam,
                             val_rmse=rmse_val, matched_macro_spearman=rho, n_strata=nstr,
                             test_rmse=float(np.sqrt(np.mean((pred - y_te) ** 2)))))
            print('%s %s: val=%.3f rho=%.4f' % (context, cfg, rmse_val, rho), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'wp1_creilov_results.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP1 外部复现：CreiLOV（650M 与 +S/T）\n', '生成：%s\n' % stamp,
             '| 上下文 | 配置 | matched macro Spearman | RMSE |', '| --- | --- | ---: | ---: |']
    for _, r in res.iterrows():
        if r.get('config') == 'not_run':
            lines.append('| %s | not run | — | — |' % r['context'])
        else:
            lines.append('| %s | %s | %.4f | %.3f |' % (r.context, r.config, r.matched_macro_spearman, r.test_rmse))
    ok = res[res.config != 'not_run']
    piv = ok.pivot_table(index='context', columns='config', values='matched_macro_spearman')
    lines.append('\n## Δ = 650M+S+T − 650M\n')
    for c in piv.index:
        lines.append('- %s: %+.4f' % (c, float(piv.loc[c, '650M+S+T'] - piv.loc[c, '650M'])))
    with io.open(os.path.join(out_dir, 'wp1_creilov.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP1_CREILOV_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
