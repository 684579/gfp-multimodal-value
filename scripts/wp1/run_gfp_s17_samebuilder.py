# -*- coding: utf-8 -*-
"""用 CreiLOV 同款 17 列几何定义（S builder）在 4 个 GFP 实验结构上重算 S。

输出：gfp_s17_af2style.csv.gz（record_id + 17 列 + 覆盖率），与 CreiLOV 的
af2_* 列定义完全一致（SASA/相对SASA/CB接触/CA中心距/核心分数/突变对距离）。
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Data.PDBData import residue_sasa_scales
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

ROOT = os.path.dirname(os.path.abspath(__file__))
PDB_DIR = r'D:\proproject\structures\pdb'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
OUT = os.path.join(ROOT, 'data', 'gfp_s17_af2style.csv.gz')

PDB_MAP = {'avGFP': 'avGFP__2wur.pdb', 'amacGFP': 'amacGFP__7lg4.pdb',
           'cgreGFP': 'cgreGFP__2hpw.pdb', 'ppluGFP2': 'ppluGFP2__2g3o.pdb'}
SITE_VALUES = ['sasa', 'relative_sasa', 'cb_contacts_8A', 'ca_center_distance']
S_COLUMNS = ['af2_' + n + '_' + s for n in SITE_VALUES for s in ['min', 'mean', 'max']] + [
    'af2_core_fraction', 'af2_mutated_pair_ca_distance_min', 'af2_mutated_pair_ca_distance_mean',
    'af2_mutated_pair_ca_distance_max', 'af2_mutated_pair_ca_contact_8A_fraction']


def chain_data(path, wt):
    """返回 (values Nx4, ca_coords Nx3, posmap: wt_pos(1-based)->row, coverage_note)。"""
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
    ShrakeRupley(probe_radius=1.4, n_points=960).compute(s, level='R')
    n = len(res)
    ca_full = np.full((n, 3), np.nan, dtype=np.float64)
    for i, r in enumerate(res):
        if 'CA' in r:
            ca_full[i] = r['CA'].coord
    valid = np.isfinite(ca_full[:, 0])
    center = ca_full[valid].mean(0)
    # alignment: pdb seq index -> wt pos
    aln = next(aligner.align(seq, wt))
    a, b = aln.aligned[0], aln.aligned[1]  # blocks: a=seq, b=wt
    seq2wt = {}
    for (s0, s1), (w0, w1) in zip(a, b):
        for si, wi in zip(range(s0, s1), range(w0, w1)):
            seq2wt[si] = wi + 1  # wt pos 1-based
    max_asa = residue_sasa_scales['Sander']
    values = np.full((n, 4), np.nan, dtype=np.float64)
    cb_coords = np.full((n, 3), np.nan, dtype=np.float64)
    pdb_to_wt = {}
    for i, r in enumerate(res):
        wpos = seq2wt.get(i)
        if wpos is None:
            continue
        pdb_to_wt[i] = wpos
        try:
            sasa = float(r.sasa)
            rel = sasa / max_asa[r.resname] if r.resname in max_asa else np.nan
            values[i, 0] = sasa
            values[i, 1] = rel
            values[i, 2] = np.nan  # contacts filled later
            values[i, 3] = float(np.linalg.norm(ca_full[i] - center))
        except Exception:
            values[i, :] = np.nan
        try:
            cb_atom = r['CB'] if (r.resname != 'GLY' and 'CB' in r) else r['CA']
            cb_coords[i] = cb_atom.coord
        except Exception:
            pass
    d = np.linalg.norm(cb_coords[:, None, :] - cb_coords[None, :, :], axis=2)
    ok = np.isfinite(cb_coords[:, 0])
    contacts = ((d < 8.0) & ok[:, None] & ok[None, :] & ~np.eye(n, dtype=bool)).astype(float)
    values[:, 2] = contacts.sum(1)
    wt_to_pdb = {v: k for k, v in pdb_to_wt.items()}
    return values, ca_full, wt_to_pdb, len(wt)


def build_variant(values, ca_arr, wt_to_pdb, positions):
    """positions: 1-based WT positions。返回 (nums17, mapped_count)。"""
    rows = []
    for p in positions:
        r = wt_to_pdb.get(p)
        if r is not None and np.isfinite(values[r, 0]):
            rows.append(r)
    if not rows:
        return None, 0
    v = values[rows]
    nums = []
    for j in range(4):
        nums.extend([np.nanmin(v[:, j]), np.nanmean(v[:, j]), np.nanmax(v[:, j])])
    coords = ca_arr[rows]
    if len(rows) >= 2:
        iu = np.triu_indices(len(rows), 1)
        pair = np.linalg.norm(coords[iu[0]] - coords[iu[1]], axis=1)
        nums.extend([float((np.nanmean(v[:, 1]) < .2) if np.isfinite(v[:, 1]).all() else np.nan),
                     pair.min(), pair.mean(), pair.max(), float((pair < 8).mean())])
    else:
        nums.extend([float(np.nanmean(v[:, 1]) < .2), np.nan, np.nan, np.nan, np.nan])
    return nums, len(rows)


def main():
    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'reference_sequence',
                                   'mutation_string', 'is_wildtype'],
                     na_values=[''], keep_default_na=False, low_memory=False)
    wts = {bg: df[df.protein_background.eq(bg) & df.is_wildtype.astype(int).eq(1)]
           .reference_sequence.iloc[0] for bg in PDB_MAP}
    out_rows = []
    cache = {}
    missing = 0
    for bg in PDB_MAP:
        path = os.path.join(PDB_DIR, PDB_MAP[bg])
        wt = wts[bg]
        values, ca_arr, wt_to_pdb, wtlen = chain_data(path, wt)
        sub = df[df.protein_background.eq(bg)]
        print(bg, 'mapped residues', len(wt_to_pdb), '/', wtlen, flush=True)
        for rec in sub.itertuples(index=False):
            if rec.mutation_string in ('WT', '', 'wt'):
                positions = []
            else:
                positions = []
                for part in re.split('[:,]', rec.mutation_string):
                    part = part.strip()
                    if not part:
                        continue
                    try:
                        positions.append(int(part[1:-1]))
                    except Exception:
                        positions = []
                        break
            key = (bg, tuple(sorted(positions)))
            if key not in cache:
                nums, mapped = build_variant(values, ca_arr, wt_to_pdb, positions)
                cache[key] = (nums, mapped)
            nums, mapped = cache[key]
            if nums is None:
                missing += 1
                out_rows.append([rec.record_id] + [np.nan] * 17 + [0.0, len(positions)])
            else:
                out_rows.append([rec.record_id] + nums + [mapped / max(1, len(positions)), len(positions)])
    res = pd.DataFrame(out_rows, columns=['record_id'] + S_COLUMNS + ['structure_site_coverage_fraction', 'n_mut'])
    res.to_csv(OUT, index=False, compression='gzip')
    print('S17_OK rows=%d missing=%d' % (len(res), missing), OUT)


if __name__ == '__main__':
    main()
