# -*- coding: utf-8 -*-
"""BLAT 双 assay 噪声天花板：A assay 训练 → B assay 测试（650M Ridge），报跨 assay Spearman。"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_breadth_8systems import parse_mut, fit_ridge  # noqa: E402

META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
OUT = os.path.join(ROOT, 'output_blat_ceiling', 'blat_ceiling.csv')


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    A = 'BLAT_ECOLX_Stiffler_2015'
    B = 'BLAT_ECOLX_Firnberg_2014'
    wt = str(meta.loc[A, 'target_seq'])
    rows = []
    for tr_sys, te_sys in ((A, B), (B, A)):
        dtr = pd.read_csv(os.path.join(DMS_DIR, tr_sys + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        dte = pd.read_csv(os.path.join(DMS_DIR, te_sys + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        dtr['muts'] = dtr.mutant.map(parse_mut)
        dte['muts'] = dte.mutant.map(parse_mut)
        dtr = dtr[dtr.muts.notna()].reset_index(drop=True)
        dte = dte[dte.muts.notna()].reset_index(drop=True)
        ztr = np.load(os.path.join(EMB_DIR, tr_sys + '.npz'), allow_pickle=True)
        zte = np.load(os.path.join(EMB_DIR, te_sys + '.npz'), allow_pickle=True)
        q_tr = ztr['mut'] - ztr['wt']
        q_te = zte['mut'] - zte['wt']
        y_tr = pd.Series(dtr.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        y_te = pd.Series(dte.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        # 训练集内 80/20 选 λ
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(dtr))
        n_va = int(0.2 * len(dtr))
        tr, va = perm[n_va:], perm[:n_va]
        p_te = fit_ridge(q_tr[tr], y_tr[tr], q_tr[va], y_tr[va], q_te)
        r = float(np.corrcoef(pd.Series(p_te).rank(), pd.Series(y_te).rank())[0, 1])
        rows.append(dict(train=tr_sys, test=te_sys, cross_assay_rho=r))
        print('train %s -> test %s : cross-assay Spearman %.4f' % (tr_sys, te_sys, r), flush=True)
        # 同 assay 内部天花板（随机划分 650M Ridge，3 seeds 均值，供对照）
        ints = []
        for seed in [42, 123, 2024]:
            rng2 = np.random.default_rng(seed)
            idx = rng2.permutation(len(dtr))
            n_tr, n_v = int(0.7 * len(dtr)), int(0.15 * len(dtr))
            tr2, va2, te2 = idx[:n_tr], idx[n_tr:n_tr + n_v], idx[n_tr + n_v:]
            p2 = fit_ridge(q_tr[tr2], y_tr[tr2], q_tr[va2], y_tr[va2], q_tr[te2])
            ints.append(float(np.corrcoef(pd.Series(p2).rank(), pd.Series(y_tr[te2]).rank())[0, 1]))
        rows.append(dict(train=tr_sys, test=tr_sys + '_internal', cross_assay_rho=float(np.mean(ints))))
        print('train %s internal (3 seeds) rho %.4f' % (tr_sys, float(np.mean(ints))), flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding='utf-8-sig')
    print('BLAT_CEILING_OK', OUT)


if __name__ == '__main__':
    raise SystemExit(main())
