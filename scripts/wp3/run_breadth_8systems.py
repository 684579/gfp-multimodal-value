# -*- coding: utf-8 -*-
"""体系宽度实验：8 个 ProteinGym DMS 上的 B vs B+Q（ESM-2 8M delta）Ridge。

随机划分 3 seeds；多突变体系（ParD3/GCN4）额外做 k 外推。
只评估排序、RMSE 与 5% 筛选；不做 S/T（这些体系无结构/稳定性特征）。
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
ESM = os.environ.get('ESM_PATH', r'D:\proproject\esm2')
OUT = os.path.join(ROOT, 'output_breadth')
SYSTEMS = ['DYR_ECOLI_Thompson_2019', 'BLAT_ECOLX_Stiffler_2015', 'AMIE_PSEAE_Wrenbeck_2017',
           'PTEN_HUMAN_Mighell_2018', 'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017',
           'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018']
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
          L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2,
           I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8,
           Y=193.6, V=140.0)
CHARGE = dict(D=-1, E=-1, K=1, R=1, H=0.1)
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def parse_mut(m):
    if not isinstance(m, str) or ':' in m and any(x in m for x in ('ins', 'del')):
        return None
    parts = m.split(':')
    out = []
    for p in parts:
        p = p.strip()
        if not p or p[0] not in 'ACDEFGHIKLMNPQRSTVWY':
            return None
        try:
            wt, pos, mt = p[0], int(p[1:-1]), p[-1]
        except Exception:
            return None
        out.append((wt, pos, mt))
    return out if out else None


def b_features(muts, seq_len):
    pos = np.array([p for _, p, _ in muts], float)
    kd = np.array([KD[m] - KD[w] for w, _, m in muts])
    vol = np.array([VOL[m] - VOL[w] for w, _, m in muts])
    ch = np.array([CHARGE.get(m, 0) - CHARGE.get(w, 0) for w, _, m in muts])
    return [len(muts), len(muts) / seq_len, pos.mean() / seq_len, pos.min() / seq_len,
            pos.max() / seq_len, pos.std() / seq_len, kd.mean(), kd.min(), kd.max(),
            np.abs(kd).mean(), vol.mean() / 100, np.abs(vol).mean() / 100,
            ch.mean(), np.abs(ch).mean(), float((kd > 0).mean()), float((ch != 0).mean())]


def embed(seqs, tok, model, device, batch=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(device)
            h = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy().astype(np.float32))
    return np.vstack(out)


def spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


def fit_ridge(xt, yt, xv, yv, xs):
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


def metrics(y, p):
    n = int(np.ceil(0.05 * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    return dict(rho=spearman(p, y), rmse=float(np.sqrt(np.mean((p - y) ** 2))),
                screen=float(np.mean(y[sel]) - np.mean(y)))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(OUT, stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid in SYSTEMS:
        path = os.path.join(DMS_DIR, sysid + '.csv')
        if not os.path.exists(path):
            print('missing', sysid, flush=True); continue
        wt = str(meta.loc[sysid, 'target_seq'])
        df = pd.read_csv(path)
        df = df[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        print(sysid, 'n', len(df), 'kmax', int(df.k.max()), flush=True)
        if len(df) < 500:
            continue
        # unique sequences: WT + mutants
        seqs = [wt] + df.mutated_sequence.tolist()
        emb = embed(seqs, tok, model, dev)
        wt_emb, mut_emb = emb[0], emb[1:]
        q = mut_emb - wt_emb
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = df.DMS_score.to_numpy(float)
        y = (pd.Series(y).rank(pct=True).to_numpy() * 100)  # percentile target
        base = {'B': b, 'BQ': np.hstack([b, q])}
        seeds = [42, 123, 2024] if df.k.max() == 1 else [42, 123, 2024]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            for cfg, x in base.items():
                p = fit_ridge(x[tr], y[tr], x[va], y[va], x[te])
                m = metrics(y[te], p)
                m.update(system=sysid, split='random', seed=seed, config=cfg)
                rows.append(m)
        # k-extrap for multi-mutant systems
        if df.k.max() >= 3 and (df.k >= 3).sum() >= 300:
            tr = np.where(df.k <= 2)[0]; te = np.where(df.k >= 3)[0]
            rng = np.random.default_rng(7); rng.shuffle(tr)
            n_va = int(0.15 * len(tr)); va, tr = tr[:n_va], tr[n_va:]
            for cfg, x in base.items():
                p = fit_ridge(x[tr], y[tr], x[va], y[va], x[te])
                m = metrics(y[te], p)
                m.update(system=sysid, split='k_extrap', seed=7, config=cfg)
                rows.append(m)
        print(sysid, 'features done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'breadth_metrics.csv'), index=False, encoding='utf-8-sig')
    piv = res.pivot_table(index=['system', 'split', 'seed'], columns='config', values=['rho', 'screen', 'rmse'])
    summ = []
    for sysid in res.system.unique():
        for split in res.split.unique():
            sub = res[(res.system == sysid) & (res.split == split)]
            if sub.empty:
                continue
            for cfg in ['B', 'BQ']:
                s = sub[sub.config == cfg]
                summ.append(dict(system=sysid, split=split, config=cfg,
                                 rho=s.rho.mean(), screen=s.screen.mean(), rmse=s.rmse.mean()))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(out, 'breadth_summary.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 体系宽度（B vs B+Q）\n',
             '| 体系 | 划分 | ρ(B) | ρ(B+Q) | Δρ | 筛选(B) | 筛选(B+Q) |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for (sysid, split), g in sm.groupby(['system', 'split']):
        rb = g[g.config == 'B'].iloc[0]; rq = g[g.config == 'BQ'].iloc[0]
        lines.append('| %s | %s | %.3f | %.3f | %+.3f | %+.2f | %+.2f |' % (
            sysid, split, rb.rho, rq.rho, rq.rho - rb.rho, rb.screen, rq.screen))
    io.open(os.path.join(out, 'breadth_report.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('BREADTH_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
