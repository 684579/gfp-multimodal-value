# -*- coding: utf-8 -*-
"""ParD3/GCN4：k 外推下 {B, 650M, B+650M, 650M+S} 四配置（检验覆盖受限时 S 是否提供增量）。"""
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
from run_breadth_8systems import b_features, parse_mut, fit_ridge, metrics  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF_DIR = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
TARGETS = {'F7YBW8_MESOW_Aakre_2015': 'F7YBW8', 'GCN4_YEAST_Staller_2018': 'P03069'}


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_s12_kextrap', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    rows = []
    for sysid, acc in TARGETS.items():
        wt = str(meta.loc[sysid, 'target_seq'])
        import glob
        pdb = None
        for key in (acc, sysid.split('_')[0]):
            for cand in sorted(glob.glob(os.path.join(AF_DIR, key + '*.pdb'))):
                if os.path.getsize(cand) > 5000:
                    pdb = cand
                    break
            if pdb:
                break
        if pdb is None:
            print(sysid, 'NO_PDB', flush=True); continue
        values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        path = os.path.join(DMS_DIR, sysid + '.csv')
        df = pd.read_csv(path)[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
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
        z = np.load(os.path.join(EMB_DIR, sysid + '.npz'), allow_pickle=True)
        q = z['mut'] - z['wt']
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        tr = np.where(df.k <= 2)[0]; te = np.where(df.k >= 3)[0]
        rng = np.random.default_rng(7); rng.shuffle(tr)
        n_va = int(0.15 * len(tr)); va, tr = tr[:n_va], tr[n_va:]
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q]), '650M+S': np.hstack([q, S])}
        for cfg, x in base.items():
            xc = x.copy()
            if np.isnan(xc).any():
                med = np.nanmedian(xc[tr], axis=0)
                mask = ~np.isfinite(xc)
                if mask.any():
                    xc[mask] = np.take(med, np.where(mask)[1])
            p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
            m = metrics(y[te], p)
            m.update(system=sysid, split='k_extrap', config=cfg)
            rows.append(m)
        print(sysid, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 's12_kextrap.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        d = {r.config: r for _, r in g.iterrows()}
        print(sysid)
        for cfg in ['B', '650M', 'B+650M', '650M+S']:
            r = d[cfg]
            print('  %s rho=%.3f screen=%+.2f rmse=%.2f' % (cfg, r.rho, r.screen, r.rmse))
    print('S12_KEXTRAP_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
