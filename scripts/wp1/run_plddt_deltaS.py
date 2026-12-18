# -*- coding: utf-8 -*-
"""r2 P1-6: pLDDT 与 ΔS 跨设置相关（GFP 7 + CreiLOV 6 + Somermeyer 3 + 12 单突变体系）。"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

ROOT = r'D:\gfp_release_metadata\q1_upgrade_20261031'
AF_GFP = os.path.join(ROOT, 'wp1', 'data', 'af2_gfp')
AF_EXT = os.path.join(ROOT, 'wp3', 'data', 'af2')
CRE_AF = r'D:\gfp_release_metadata\gfp_external_features\assets\PHOT_CHLRE.pdb'
S12_SUM = os.path.join(ROOT, 'wp3', 'output_s12', '20261126_205800', 's12_summary_all.csv')


def mean_plddt(path):
    s = PDBParser(QUIET=True).get_structure('x', path)
    vals, low = [], 0
    for res in s[0]['A']:
        if 'CA' in res:
            b = res['CA'].get_bfactor()
            if b is not None:
                vals.append(b)
                if b < 70:
                    low += 1
    return float(np.mean(vals)), low / max(len(vals), 1)


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'wp1', 'output_plddt_deltaS', stamp); os.makedirs(out, exist_ok=True)
    gfp_d = {'avGFP': 'P42212', 'amacGFP': 'Q8WTC7', 'cgreGFP': 'D7PM05', 'ppluGFP2': 'Q6WV12'}
    pld = {}
    for bg, acc in gfp_d.items():
        cand = sorted(glob.glob(os.path.join(AF_GFP, acc + '*.pdb')))
        pld[bg] = mean_plddt(cand[0]) if cand else (np.nan, np.nan)
    gfp_mean = (float(np.mean([pld[b][0] for b in gfp_d])), float(np.mean([pld[b][1] for b in gfp_d])))
    cre = mean_plddt(CRE_AF)
    som = {'Q8WTC7_9CNID': 'Q8WTC7', 'Q6WV12_9MAXI': 'Q6WV12', 'D7PM05_CLYGR': 'D7PM05'}
    som_pld = {}
    for k, acc in som.items():
        cand = sorted(glob.glob(os.path.join(AF_GFP, acc + '*.pdb')))
        som_pld[k] = mean_plddt(cand[0]) if cand else (np.nan, np.nan)
    rows = []
    # GFP 7 scenarios (AF2 ΔS)
    gfp_dS = [('random', 0.0624, gfp_mean), ('k≤3', 0.0386, gfp_mean), ('k≤5', 0.0319, gfp_mean),
              ('avGFP', 0.0479, pld['avGFP']), ('amacGFP', 0.1758, pld['amacGFP']),
              ('cgreGFP', 0.1506, pld['cgreGFP']), ('ppluGFP2', 0.2336, pld['ppluGFP2'])]
    for name, dS, (mp, fl) in gfp_dS:
        rows.append(dict(setting='GFP_' + name, dS=dS, mean_plddt=mp, frac_low=fl))
    # CreiLOV 6 unmasked
    cre_dS = [-0.0835, -0.0064, -0.0032, 0.0024, 0.0098, -0.0032]
    for i, dS in enumerate(cre_dS):
        rows.append(dict(setting='CreiLOV_%d' % i, dS=dS, mean_plddt=cre[0], frac_low=cre[1]))
    # Somermeyer 3
    for k, dS in zip(('Q8WTC7', 'Q6WV12', 'D7PM05'), (0.046, 0.017, 0.022)):
        rows.append(dict(setting='Som_' + k, dS=dS, mean_plddt=som_pld[k + '_9CNID' if k == 'Q8WTC7' else k + '_9MAXI' if k == 'Q6WV12' else k + '_CLYGR'][0],
                         frac_low=som_pld[k + '_9CNID' if k == 'Q8WTC7' else k + '_9MAXI' if k == 'Q6WV12' else k + '_CLYGR'][1]))
    df = pd.DataFrame(rows)
    # 12 single-mutant assays
    sm = pd.read_csv(S12_SUM)
    piv = sm.pivot_table(index='system', columns='config', values='rho')
    piv['dS'] = piv['650M+S'] - piv['650M']
    ext = {}
    for f in glob.glob(os.path.join(AF_EXT, '*.pdb')):
        if f.endswith('.clean.pdb') or os.path.basename(f).startswith(('test', 'P6')):
            continue
        try:
            ext[os.path.basename(f).split('.')[0]] = mean_plddt(f)
        except Exception:
            continue
    map_acc = {'AMIE_PSEAE': 'AMIE', 'BLAT_ECOLX': 'BLAT', 'DYR_ECOLI': 'DYR', 'PTEN_HUMAN': 'PTEN',
               'RASH_HUMAN': 'RASH', 'TPK1_HUMAN': 'TPK1', 'VKOR1_HUMAN': 'VKOR1', 'OXDA_RHOTO': 'OXDA',
               'F7YBW8_MESOW': 'ParD3', 'GCN4_YEAST': 'GCN4'}
    ext_rows = []
    for sysid, g in piv.iterrows():
        base = sysid.split('_')[0]
        mp, fl = ext.get(base, ext.get(base + '_' + sysid.split('_')[1], (np.nan, np.nan)))
        ext_rows.append(dict(setting='12assay_' + sysid, dS=float(g['dS']), mean_plddt=mp, frac_low=fl))
    ext_df = pd.DataFrame(ext_rows)
    all_df = pd.concat([df, ext_df], ignore_index=True)
    all_df.to_csv(os.path.join(out, 'plddt_deltaS.csv'), index=False, encoding='utf-8-sig')
    for name, sub in [('16 settings', df), ('16 + 12 assays', all_df)]:
        ok = sub.dropna(subset=['dS', 'mean_plddt'])
        r_m = float(np.corrcoef(ok['dS'], ok['mean_plddt'])[0, 1]) if len(ok) > 2 else np.nan
        r_f = float(np.corrcoef(ok['dS'], ok['frac_low'])[0, 1]) if len(ok) > 2 else np.nan
        print(name, 'n=%d r(dS, mean pLDDT)=%.3f r(dS, frac<70)=%.3f' % (len(ok), r_m, r_f), flush=True)
    print('PLDDT_DELTAS_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
