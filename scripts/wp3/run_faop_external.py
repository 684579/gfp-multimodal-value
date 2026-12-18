# -*- coding: utf-8 -*-
"""F/A/O/P 外部内容对照（16 非荧光蛋白；同 GFP 构造规则，Ridge 3 seeds）。
F=真实内容（复用五配置结果）；A=保留缺失模式的非信息代理（现值置 0，缺失保留）；
O=模态删除（=650M 配置）；P=负荷块内行置换（破坏行-目标对齐，保留块结构与缺失模式）。
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_breadth_8systems import fit_ridge, metrics  # noqa: E402

CACHE = os.path.join(ROOT, 'data', 'feature_cache')
FIVE = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\output_tprime_five\tprime_five_all.csv'
PANEL = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
         'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
         'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
         'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
         'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
         'HECD1_HUMAN_Tsuboyama_2023_3DKM', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin',
         'SPG1_STRSG_Olson_2014']


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_faop', stamp); os.makedirs(out, exist_ok=True)
    five = pd.read_csv(FIVE)
    rows = []
    for sysid in PANEL:
        z = np.load(os.path.join(CACHE, sysid + '.npz'))
        Q, S, T, y, k, n = z['Q'], z['S'], z['T'], z['y'], z['k'], int(z['n'])
        for mod, X0 in (('S', S), ('T', T)):
            # A: present values -> 0, missing stays NaN
            Xa = X0.copy()
            Xa[np.isfinite(Xa)] = 0.0
            variants = {'F': X0, 'A': Xa, 'O': None, 'P': None}
            for seed in [42, 123, 2024]:
                rng = np.random.default_rng(seed)
                idx = rng.permutation(n)
                n_tr, n_va = int(0.7 * n), int(0.15 * n)
                tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
                # P: 负荷块内行置换（块=唯一 k 时退化为全置换）
                Xp = X0.copy()
                for block in np.unique(k):
                    bmask = np.where(k == block)[0]
                    Xp[bmask] = Xp[rng.permutation(bmask)]
                variants['P'] = Xp
                for cond, Xm in variants.items():
                    if Xm is None:
                        X = Q
                    else:
                        X = np.hstack([Q, Xm])
                    xc = X.copy()
                    if np.isnan(xc).any():
                        med = np.nanmedian(xc[tr], axis=0)
                        mask = ~np.isfinite(xc)
                        if mask.any():
                            xc[mask] = np.take(med, np.where(mask)[1])
                    p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                    m = metrics(y[te], p)
                    m.update(system=sysid, modality=mod, condition=cond, split='random', seed=seed)
                    rows.append(m)
        print(sysid, 'FAOP done', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'faop_partial.csv'), index=False, encoding='utf-8-sig')
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'faop_metrics.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        piv = g.groupby(['modality', 'condition'])['rho'].mean()
        print(sysid, '| S: F%.3f A%.3f P%.3f O%.3f | T: F%.3f A%.3f P%.3f O%.3f' % (
            piv.get(('S', 'F'), np.nan), piv.get(('S', 'A'), np.nan), piv.get(('S', 'P'), np.nan), piv.get(('S', 'O'), np.nan),
            piv.get(('T', 'F'), np.nan), piv.get(('T', 'A'), np.nan), piv.get(('T', 'P'), np.nan), piv.get(('T', 'O'), np.nan)), flush=True)
    print('FAOP_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
