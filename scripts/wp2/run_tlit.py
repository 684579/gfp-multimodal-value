# -*- coding: utf-8 -*-
"""T_lit 面板：FireProtDB 实验 ddG 先验（19 列与 CreiLOV 逐列一致）→ {B,650M,B+650M,650M+T_lit} 随机 3 seeds。

一一对照：同一 fit_ridge/metrics/percentile 目标/seeds；单突变子集；位点映射用 WT 氨基酸一致性验证。"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
WP3 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3'
sys.path.insert(0, WP1)
sys.path.insert(0, WP3)
from run_breadth_8systems import b_features, parse_mut, fit_ridge, metrics  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
ESM = os.environ.get('ESM_PATH', r'D:\proproject\esm650')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
SITE_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
# system -> (site csv glob key, FireProtDB sequence id if known else None)
PANEL = [('SPG1_STRSG_Olson_2014', 'sites_immunoglobulin_G*'),
         ('DYR_ECOLI_Nguyen_2023', 'sites_Dihydrofolate_red*'),
         ('P53_HUMAN_Giacomelli_2018_WT_Nutlin', 'sites_Cellular_tumor_*')]
T_COLUMNS = ['single_site_ddg_available_count', 'single_site_ddg_missing_count',
             'single_site_ddg_coverage_fraction', 'ddg_any_missing_flag'] + [
    'single_site_ddg_' + p + '_' + s
    for p, ss in [('raw', ['sum', 'mean', 'min', 'max', 'std']),
                  ('abs', ['sum', 'mean', 'max']),
                  ('signed_log1p', ['sum', 'mean', 'min', 'max', 'std'])]
    for s in ss] + ['single_site_ddg_positive_count', 'single_site_ddg_negative_count']


def site_map(key):
    files = sorted(glob.glob(os.path.join(SITE_DIR, key)))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    return {(int(r.position), r.source_aa): r.ddg for r in d.itertuples(index=False)}


def resolve_offset(wt, sites):
    # find offset o such that wt[o+pos-1]==src_aa for >=90% sites
    best = None
    for o in range(-300, 301):
        ok = 0
        for (pos, src), ddg in sites.items():
            i = o + pos - 1
            if 0 <= i < len(wt) and wt[i] == src:
                ok += 1
        if ok >= max(3, int(0.9 * len(sites))) and (best is None or ok > best[1]):
            best = (o, ok)
    return best


def tlit_row(positions, wt, smap):
    raw = []
    missing = 0
    for p in positions:
        v = smap.get((p, wt[p - 1]))
        if v is None:
            missing += 1
        else:
            raw.append(float(v))
    raw = np.asarray(raw, dtype=np.float64)
    avail = len(raw)
    total = len(positions)
    if avail == 0:
        return [np.nan] * len(T_COLUMNS)
    values = [avail, missing, avail / total, 1 if missing else 0]
    for a, stats in [(raw, ['sum', 'mean', 'min', 'max', 'std']),
                     (np.abs(raw), ['sum', 'mean', 'max']),
                     (np.sign(raw) * np.log1p(np.abs(raw)), ['sum', 'mean', 'min', 'max', 'std'])]:
        for s in stats:
            values.append(float(a.std(ddof=1)) if s == 'std' else float(getattr(a, s)()))
    values += [int((raw > 0).sum()), int((raw < 0).sum())]
    return values


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_tlit', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid, key in PANEL:
        wt = str(meta.loc[sysid, 'target_seq'])
        smap = site_map(key)
        if not smap:
            print(sysid, 'NO_SITES', flush=True); continue
        res = resolve_offset(wt, smap)
        if res is None:
            print(sysid, 'OFFSET_FAIL', flush=True); continue
        off, ok = res
        smap2 = {(p + off, src): v for (p, src), v in smap.items()}
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.muts.map(len).eq(1)].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        T = np.array([tlit_row([m[0][1]], wt, smap2) for m in df.muts], dtype=np.float64)
        cov = float(np.mean(~np.isnan(T[:, 0])))
        print(sysid, 'offset', off, 'verified', ok, '/', len(smap), 'singles', len(df), 'T coverage %.3f' % cov, flush=True)
        cp = os.path.join(EMB_DIR, sysid + '_singles.npz')
        os.makedirs(EMB_DIR, exist_ok=True)
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True)
            wt_emb, mut_emb = z['wt'], z['mut']
        else:
            seqs = [wt] + df.mutated_sequence.tolist()
            out_e = []
            with torch.no_grad():
                for i in range(0, len(seqs), 8):
                    chunk = seqs[i:i + 8]
                    enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(dev)
                    h = model(**enc).last_hidden_state
                    mask = enc['attention_mask'].unsqueeze(-1).float()
                    out_e.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy().astype(np.float32))
            emb = np.vstack(out_e)
            wt_emb, mut_emb = emb[0], emb[1:]
            np.savez_compressed(cp, wt=wt_emb, mut=mut_emb)
        q = mut_emb - wt_emb
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q]), '650M+T': np.hstack([q, T])}
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            for cfg, x in base.items():
                xc = x.copy()
                if np.isnan(xc).any():
                    med = np.nanmedian(xc[tr], axis=0)
                    mask = ~np.isfinite(xc)
                    if mask.any():
                        xc[mask] = np.take(med, np.where(mask)[1])
                p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                m = metrics(y[te], p)
                m.update(system=sysid, split='random_singles', seed=seed, config=cfg)
                rows.append(m)
        print(sysid, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'tlit_metrics.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        piv = g.groupby('config')[['rho', 'screen', 'rmse']].mean()
        dT = piv.loc['650M+T', 'rho'] - piv.loc['650M', 'rho']
        print('%s: B %.3f | 650M %.3f | B+650M %.3f | 650M+T %.3f | dT %+.4f' % (
            sysid, piv.loc['B', 'rho'], piv.loc['650M', 'rho'], piv.loc['B+650M', 'rho'], piv.loc['650M+T', 'rho'], dT), flush=True)
    print('TLIT_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
