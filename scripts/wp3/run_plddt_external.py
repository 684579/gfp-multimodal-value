# -*- coding: utf-8 -*-
"""外部 18 体系 AF2 pLDDT（与 GFP/CreiLOV 同口径：WT 比对链上 CA 的 B-factor=pLDDT，mean 与 <70 占比）。"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from Bio import Align
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
from run_gfp_s17_samebuilder import chain_data  # noqa: E402  (仅用于对照校验，不用其输出)

META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\af2'
AF_GFP = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1\data\af2_gfp'
OUT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\plddt_external.csv'
S26_SYSTEMS = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
               'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
               'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
               'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
               'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
               'HECD1_HUMAN_Tsuboyama_2023_3DKM', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin',
               'SPG1_STRSG_Olson_2014']
LABEL2PDB = {'AMIE': 'AMIE_PSEAE', 'BLAT': 'BLAT_ECOLX', 'DYR': 'DYR_ECOLI', 'PTEN': 'P60484',
             'RASH': 'RASH_HUMAN', 'TPK1': 'TPK1_HUMAN', 'VKOR1': 'VKOR1_HUMAN', 'OXDA': 'OXDA_RHOTO',
             'ParD3': 'F7YBW8_MESOW', 'GCN4': 'GCN4_YEAST', 'GRB2': 'GRB2_HUMAN', 'RASK': 'RASK_HUMAN',
             'YAP1': 'YAP1_HUMAN', 'HECD1': 'HECD1_HUMAN', 'P53': 'P04637', 'GB1': 'P19909'}
LABEL = {'AMIE_PSEAE_Wrenbeck_2017': 'AMIE', 'BLAT_ECOLX_Stiffler_2015': 'BLAT', 'BLAT_ECOLX_Firnberg_2014': 'BLAT',
         'DYR_ECOLI_Thompson_2019': 'DYR', 'DYR_ECOLI_Nguyen_2023': 'DYR', 'PTEN_HUMAN_Mighell_2018': 'PTEN',
         'RASH_HUMAN_Bandaru_2017': 'RASH', 'TPK1_HUMAN_Weile_2017': 'TPK1',
         'VKOR1_HUMAN_Chiasson_2020_activity': 'VKOR1', 'OXDA_RHOTO_Vanella_2023_activity': 'OXDA',
         'F7YBW8_MESOW_Aakre_2015': 'ParD3', 'GCN4_YEAST_Staller_2018': 'GCN4',
         'GRB2_HUMAN_Faure_2021': 'GRB2', 'RASK_HUMAN_Weng_2022_abundance': 'RASK',
         'YAP1_HUMAN_Araya_2012': 'YAP1', 'HECD1_HUMAN_Tsuboyama_2023_3DKM': 'HECD1',
         'P53_HUMAN_Giacomelli_2018_WT_Nutlin': 'P53', 'SPG1_STRSG_Olson_2014': 'GB1'}
# 校验对照：GFP 四背景与 CreiLOV（冻结值：GFP 96.53-96.88/<70≤0.023；CreiLOV 91.62/0.102）
CHECKS = [('avGFP', os.path.join(AF_GFP, 'P42212.pdb'), 'P42212'),
          ('amacGFP', os.path.join(AF_GFP, 'Q8WTC7.pdb'), 'Q8WTC7'),
          ('cgreGFP', os.path.join(AF_GFP, 'D7PM05.pdb'), 'D7PM05'),
          ('ppluGFP2', os.path.join(AF_GFP, 'Q6WV12.pdb'), 'Q6WV12'),
          ('CreiLOV', r'D:\gfp_release_metadata\gfp_external_features\assets\PHOT_CHLRE.pdb', 'PHOT_CHLRE')]


def plddt_of_pdb(path, wt):
    parser = PDBParser(QUIET=True)
    s = parser.get_structure('x', str(path))
    model = list(s)[0]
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
    vals = []
    for i, r in enumerate(res):
        if seq2wt.get(i) is None or 'CA' not in r:
            continue
        bf = r['CA'].get_bfactor()
        if bf is not None and np.isfinite(bf):
            vals.append(float(bf))
    if not vals:
        return np.nan, np.nan, len(res)
    v = np.asarray(vals)
    return float(v.mean()), float((v < 70).mean()), len(res)


def main():
    meta = pd.read_csv(META).set_index('DMS_id')
    rows = []
    for sysid in S26_SYSTEMS:
        wt = str(meta.loc[sysid, 'target_seq'])
        key = LABEL2PDB[LABEL[sysid]]
        cands = sorted(glob.glob(os.path.join(AF, key + '*.pdb')))
        if not cands:
            rows.append(dict(system=sysid, mean_plddt=np.nan, frac70=np.nan))
            print(sysid, 'NO_PDB', flush=True)
            continue
        m, f, nres = plddt_of_pdb(cands[0], wt)
        rows.append(dict(system=sysid, mean_plddt=round(m, 2), frac70=round(f, 4), nres=nres))
        print(sysid, 'plddt %.2f frac<70 %.4f' % (m, f), flush=True)
    gfp_tab = pd.read_csv(r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz',
                          usecols=['protein_background', 'reference_sequence', 'is_wildtype'],
                          na_values=[''], keep_default_na=False, low_memory=False)
    gfp_wt = {}
    for bg, sub in gfp_tab.groupby('protein_background'):
        row = sub[sub.is_wildtype.astype(int).eq(1)]
        if len(row):
            gfp_wt[bg] = str(row.reference_sequence.iloc[0])
    for name, path, _acc in CHECKS:
        if name == 'CreiLOV':
            wt = str(meta.loc['PHOT_CHLRE_Chen_2023', 'target_seq'])
        else:
            wt = gfp_wt[name]
        m, f, nres = plddt_of_pdb(path, wt)
        rows.append(dict(system='CHECK_' + name, mean_plddt=round(m, 2), frac70=round(f, 4), nres=nres))
        print('CHECK', name, 'plddt %.2f frac<70 %.4f (frozen: GFP 96.5-96.9/<0.023, CreiLOV 91.62/0.102)' % (m, f), flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding='utf-8-sig')
    print('PLDDT_EXTERNAL_OK', OUT)


if __name__ == '__main__':
    raise SystemExit(main())
