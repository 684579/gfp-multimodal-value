# -*- coding: utf-8 -*-
"""Somermeyer 2022 三个单背景荧光蛋白 DMS：同蛋白单背景池 vs 四背景池的 S 增量对照。"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402
from run_breadth_8systems import b_features, parse_mut, fit_ridge, metrics  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
ESM = os.environ.get('ESM_PATH', r'D:\proproject\esm650')
AF_GFP = os.path.join(WP1, 'data', 'af2_gfp')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
TARGETS = {'Q8WTC7_9CNID_Somermeyer_2022': 'Q8WTC7',
           'Q6WV12_9MAXI_Somermeyer_2022': 'Q6WV12',
           'D7PM05_CLYGR_Somermeyer_2022': 'D7PM05'}


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_somermeyer3', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid, acc in TARGETS.items():
        wt = str(meta.loc[sysid, 'target_seq'])
        import glob
        cand = sorted(glob.glob(os.path.join(AF_GFP, acc + '*.pdb')))
        if not cand:
            print(sysid, 'NO_STRUCTURE', flush=True); continue
        pdb = cand[0]
        values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        path = os.path.join(DMS_DIR, sysid + '.csv')
        df = pd.read_csv(path)[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        print(sysid, 'n=%d kmax=%d' % (len(df), int(df.k.max())), flush=True)
        cache = {}
        s_rows = []
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            if positions not in cache:
                cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
            s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
        S = np.array(s_rows, dtype=np.float64)
        os.makedirs(EMB_DIR, exist_ok=True)
        cp = os.path.join(EMB_DIR, sysid + '.npz')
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
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q]), '650M+S': np.hstack([q, S])}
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
                m.update(system=sysid, split='random', seed=seed, config=cfg)
                rows.append(m)
        print(sysid, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'somermeyer3.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        d = {r.config: r for _, r in g.iterrows()}
        print(sysid)
        for cfg in ['B', '650M', 'B+650M', '650M+S']:
            r = d[cfg]
            print('  %s rho=%.3f screen=%+.2f' % (cfg, r.rho, r.screen))
    print('SOMERMEYER3_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
