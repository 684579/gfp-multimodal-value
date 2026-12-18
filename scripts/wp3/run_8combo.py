# -*- coding: utf-8 -*-
"""8 组合 + B 锚定 Shapley（外部 16 非荧光蛋白，Ridge，3 seeds，与 GFP 同配置定义）。
组合：B, BQ8, BS, BT, BQ8S, BQ8T, BST, BQ8ST（Q8=ESM 8 标量，S=17 列，T=19 列）。
注：外部 8 组合用 Ridge（可行性）；GFP 的 8 组合为冻结 CatBoost，主文注明。
"""
from __future__ import annotations

import glob
import itertools
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_breadth_8systems import fit_ridge, metrics  # noqa: E402

CACHE = os.path.join(ROOT, 'data', 'feature_cache')
Q8_DIR = os.path.join(ROOT, 'data', 'q8_external')
PANEL = {'AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
         'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
         'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
         'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
         'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
         'HECD1_HUMAN_Tsuboyama_2023_3DKM', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin',
         'SPG1_STRSG_Olson_2014'}
COMBOS = {'B': '', 'BQ8': 'Q', 'BS': 'S', 'BT': 'T', 'BQ8S': 'QS', 'BQ8T': 'QT', 'BST': 'ST',
          'BQ8ST': 'QST'}


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_8combo', stamp); os.makedirs(out, exist_ok=True)
    rows = []
    for sysid in sorted(PANEL):
        z = np.load(os.path.join(CACHE, sysid + '.npz'))
        B, S, T, y, n = z['B'], z['S'], z['T'], z['y'], int(z['n'])
        q8f = sorted(glob.glob(os.path.join(Q8_DIR, sysid + '_q8_*.csv')))
        if not q8f:
            print(sysid, 'NO_Q8', flush=True); continue
        Q = pd.read_csv(q8f[-1])
        if sysid == 'SPG1_STRSG_Olson_2014':
            Q = Q[Q.mutant.str.match(r'^[A-Z]\d+[A-Z]$')].reset_index(drop=True)
        Q = Q.drop(columns=['mutant']).to_numpy(np.float32)
        mods = {'Q': Q, 'S': S, 'T': T}
        feat = {}
        for name, spec in COMBOS.items():
            parts = [B]
            for c in spec:
                parts.append(mods[c])
            feat[name] = np.hstack(parts)
        shap_rows = {m: [] for m in 'QST'}
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(n)
            n_tr, n_va = int(0.7 * n), int(0.15 * n)
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            vals = {}
            for name, x in feat.items():
                xc = x.copy()
                if np.isnan(xc).any():
                    med = np.nanmedian(xc[tr], axis=0)
                    mask = ~np.isfinite(xc)
                    if mask.any():
                        xc[mask] = np.take(med, np.where(mask)[1])
                p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                m = metrics(y[te], p)
                vals[name] = m['rho']
                rows.append(dict(system=sysid, split='random', seed=seed, config=name, rho=m['rho'],
                                 rmse=m['rmse'], screen=m['screen']))
            for m_ in 'QST':
                total = 0.0
                for r in range(3):
                    co = ''.join(c for c in 'QST' if c != m_)
                    for k in range(len(co) + 1):
                        for sub in itertools.combinations(co, k):
                            sub2 = ''.join(sub)
                            with_m = ''.join(sorted(sub2 + m_))
                            key_full = ('B' + ''.join('Q8' if c == 'Q' else c for c in with_m)) if with_m else 'B'
                            key_without = ('B' + ''.join('Q8' if c == 'Q' else c for c in sub2)) if sub2 else 'B'
                            v_full = vals[key_full]
                            v_without = vals[key_without]
                            w = math.factorial(len(sub)) * math.factorial(2 - len(sub)) / 6.0
                            total += w * (v_full - v_without)
                shap_rows[m_].append(total)
        for m_ in 'QST':
            rows.append(dict(system=sysid, split='shapley_B_anchored', seed=-1, config=m_,
                             rho=np.mean(shap_rows[m_]), rmse=np.nan, screen=np.nan))
        print(sysid, '8combo done', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'combo8_partial.csv'), index=False, encoding='utf-8-sig')
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'combo8_shapley.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res[res.split == 'random'].groupby('system'):
        piv = g.groupby('config')['rho'].mean()
        print('%-42s full %.3f | B %.3f' % (sysid, piv.get('BQ8ST', np.nan), piv.get('B', np.nan)), flush=True)
    print('COMBO8_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
