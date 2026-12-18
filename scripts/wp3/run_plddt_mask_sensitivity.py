# -*- coding: utf-8 -*-
"""pLDDT 掩蔽敏感性：对 frac<70 ≥10% 的外部体系（PTEN/GCN4/YAP1/HECD1/P53/GB1）按 CreiLOV 规则
（剔除 pLDDT<70 位点的 S 贡献）重算 650M+S，Ridge 3 seeds，比较掩蔽前后 dS。"""
from __future__ import annotations

import glob
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant  # noqa: E402
from run_breadth_8systems import parse_mut, fit_ridge, metrics  # noqa: E402

META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
AF = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
CACHE = os.path.join(ROOT, 'data', 'feature_cache')
OUT = os.path.join(ROOT, 'output_plddt_mask', datetime.now().strftime('%Y%m%d_%H%M%S'))
TARGETS = {'PTEN_HUMAN_Mighell_2018': 'P60484', 'GCN4_YEAST_Staller_2018': 'GCN4_YEAST',
           'YAP1_HUMAN_Araya_2012': 'YAP1_HUMAN', 'HECD1_HUMAN_Tsuboyama_2023_3DKM': 'HECD1_HUMAN',
           'P53_HUMAN_Giacomelli_2018_WT_Nutlin': 'P04637', 'SPG1_STRSG_Olson_2014': 'P19909'}


def site_plddt(path, wt):
    from Bio import Align
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa
    from Bio.SeqUtils import seq1
    parser = PDBParser(QUIET=True)
    model = list(parser.get_structure('x', str(path)))[0]
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    best = None
    for ch in model:
        res = [r for r in ch if is_aa(r)]
        seq = ''.join(seq1(r.resname) for r in res)
        score = aligner.score(seq, wt)
        if best is None or score > best[0]:
            best = (score, ch, res, seq)
    _, ch, res, seq = best
    aln = next(aligner.align(seq, wt))
    a, b = aln.aligned[0], aln.aligned[1]
    seq2wt = {}
    for (s0, s1), (w0, w1) in zip(a, b):
        for si, wi in zip(range(s0, s1), range(w0, w1)):
            seq2wt[si] = wi + 1
    out = {}
    for i, r in enumerate(res):
        wpos = seq2wt.get(i)
        if wpos is None or 'CA' not in r:
            continue
        out[wpos] = float(r['CA'].get_bfactor())
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    rows = []
    for sysid, pdbkey in TARGETS.items():
        wt = str(meta.loc[sysid, 'target_seq'])
        pdb = sorted(glob.glob(os.path.join(AF, pdbkey + '*.pdb')))
        if not pdb:
            print(sysid, 'NO_PDB', flush=True)
            continue
        plddt = site_plddt(pdb[0], wt)
        low = [p for p, v in plddt.items() if v < 70]
        if not low:
            print(sysid, 'no low sites', flush=True)
            continue
        values, ca_full, wt_to_pdb, wtlen = chain_data(pdb[0], wt)
        ok_sites = {p for p in wt_to_pdb if plddt.get(p, 100) >= 70}
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        if sysid == 'SPG1_STRSG_Olson_2014':
            df = df[df.muts.map(len).eq(1)].reset_index(drop=True)
        cache = {}
        s_rows = []
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            masked = tuple(p for p in positions if p in ok_sites)
            if masked != positions:
                if masked not in cache:
                    cache[masked] = build_variant(values, ca_full, wt_to_pdb, list(masked))[0]
                s_rows.append(cache[masked] if cache[masked] is not None else [np.nan] * 17)
            else:
                if positions not in cache:
                    cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
                s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
        S_mask = np.array(s_rows, dtype=np.float64)
        singles = sysid in ('SPG1_STRSG_Olson_2014', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin')
        z = np.load(os.path.join(EMB_DIR if not singles else r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\data\emb650',
                                 sysid + ('_singles' if singles else '') + '.npz'), allow_pickle=True)
        q = z['mut'] - z['wt']
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            for name, Sx in (('unmasked', None), ('masked', S_mask)):
                X = q if Sx is None else np.hstack([q, Sx])
                xc = X.copy()
                if np.isnan(xc).any():
                    med = np.nanmedian(xc[tr], axis=0)
                    msk = ~np.isfinite(xc)
                    if msk.any():
                        xc[msk] = np.take(med, np.where(msk)[1])
                p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                mm = metrics(y[te], p)
                rows.append(dict(system=sysid, seed=seed, s_version=name, rho=mm['rho'],
                                 rmse=mm['rmse'], screen=mm['screen'], n_low_sites=len(low)))
        print(sysid, 'mask done, low sites', len(low), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, 'plddt_mask_sensitivity.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        piv = g.pivot_table(index='s_version', values='rho', aggfunc='mean')
        print(sysid, 'unmasked %.4f masked %.4f diff %+.4f' % (
            piv.loc['unmasked', 'rho'], piv.loc['masked', 'rho'], piv.loc['masked', 'rho'] - piv.loc['unmasked', 'rho']))
    print('PLDDT_MASK_OK', OUT)


if __name__ == '__main__':
    raise SystemExit(main())
