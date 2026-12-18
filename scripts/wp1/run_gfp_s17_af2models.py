# -*- coding: utf-8 -*-
"""GFP 背景也用 AF2 模型重算 17 列 S（与 CreiLOV 同源），并跑 650M+S17 敏感性。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402

S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
AF_DIR = os.path.join(ROOT, 'data', 'af2_gfp')
ACC = {'avGFP': 'P42212', 'amacGFP': 'Q8WTC7', 'cgreGFP': 'D7PM05', 'ppluGFP2': 'Q6WV12'}
SCEN = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
        'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def get_af2(acc):
    os.makedirs(AF_DIR, exist_ok=True)
    path = os.path.join(AF_DIR, acc + '.pdb')
    data = None
    for url in ['https://alphafold.ebi.ac.uk/api/prediction/%s' % acc]:
        r = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA, url], capture_output=True)
        try:
            data = json.loads(r.stdout.decode())
        except Exception:
            data = None
    if not data or (isinstance(data, dict) and 'error' in data):
        return None
    entry = data[0] if isinstance(data, list) else data
    ver = entry['latestVersion']
    url = 'https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v%d.pdb' % (acc, ver)
    subprocess.run([CURL, '-L', '-s', '--retry', '5', '--retry-all-errors', '--max-time', '600',
                    '-A', UA, '-o', path, url], capture_output=True)
    if os.path.exists(path) and os.path.getsize(path) > 5000 and b'ENDMDL' in open(path, 'rb').read()[-400:]:
        return path
    return None


def macro(meta, y, p):
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    vals = []
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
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
    out = os.path.join(ROOT, 'output_s17_af2gfp', stamp); os.makedirs(out, exist_ok=True)
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'reference_sequence',
                                   'mutation_string', 'is_wildtype', 'mutation_count',
                                   'brightness_percentile'],
                     na_values=[''], keep_default_na=False, low_memory=False)
    wts = {}
    for bg in ACC:
        wts[bg] = df[(df.protein_background == bg) & (df.is_wildtype.astype(int).eq(1))].reference_sequence.iloc[0]
    mean = np.load(os.path.join(ROOT, 'data', 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(ROOT, 'data', 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))
    s17_rows = []
    cache = {}
    missing = 0
    for bg, acc in ACC.items():
        pdb = get_af2(acc)
        if pdb is None:
            print(bg, 'NO_AF2', acc, flush=True)
            continue
        try:
            values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wts[bg])
        except Exception as e:
            print(bg, 'PARSE_FAIL', str(e)[:100], flush=True)
            continue
        sub = df[df.protein_background.eq(bg)]
        print(bg, acc, 'mapped', len(wt_to_pdb), '/', wtlen, flush=True)
        for rec in sub.itertuples(index=False):
            if rec.mutation_string in ('WT', '', 'wt'):
                positions = []
            else:
                positions = []
                for part in rec.mutation_string.split(':'):
                    part = part.strip()
                    if not part:
                        continue
                    try:
                        positions.append(int(part[1:-1]))
                    except Exception:
                        positions = []
                        break
            key = (bg, tuple(sorted(positions)))
            if key not in cache:
                nums = build_variant(values, ca_full, wt_to_pdb, positions)[0]
                cache[key] = nums
            nums = cache[key]
            if nums is None:
                missing += 1
                s17_rows.append([rec.record_id] + [np.nan] * 17)
            else:
                s17_rows.append([rec.record_id] + nums)
    s17 = pd.DataFrame(s17_rows, columns=['record_id'] + S_COLUMNS).set_index('record_id')
    s17.to_csv(os.path.join(ROOT, 'data', 'gfp_s17_af2_models.csv.gz'), compression='gzip')
    print('S17 AF2 built rows=%d missing=%d' % (len(s17), missing), flush=True)
    rows = []
    for sc in SCEN:
        sp = pd.read_csv(os.path.join(S25, 'contexts', sc, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                         keep_default_na=False)
        parts = {r: sp[sp.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        ids = {r: parts[r].record_id.tolist() for r in parts}
        y = {r: df.set_index('record_id').loc[ids[r], 'brightness_percentile'].to_numpy(float) for r in parts}
        base = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in parts}
        st = {r: s17.loc[ids[r], S_COLUMNS].to_numpy(float) for r in parts}
        med = np.nanmedian(st['train'], axis=0)
        for r in parts:
            m = ~np.isfinite(st[r])
            if m.any():
                st[r][m] = np.take(med, np.where(m)[1])
        meta = parts['test'][['protein_background', 'mutation_count']].reset_index(drop=True)
        p0 = ridge(base['train'], y['train'], base['validation'], y['validation'], base['test'])
        r0 = macro(meta, y['test'], p0)
        p1 = ridge(np.hstack([base['train'], st['train']]), y['train'],
                   np.hstack([base['validation'], st['validation']]), y['validation'],
                   np.hstack([base['test'], st['test']]))
        r1 = macro(meta, y['test'], p1)
        rows.append(dict(scenario=sc, rho_650M=r0, rho_650M_S17_af2=r1, delta=r1 - r0))
        print(sc, 'rho650=%.4f rhoAF2=%.4f delta=%+.4f' % (r0, r1, r1 - r0), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 's17_af2gfp_sensitivity.csv'), index=False, encoding='utf-8-sig')
    print('S17_AF2GFP_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
