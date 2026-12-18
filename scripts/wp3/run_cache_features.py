# -*- coding: utf-8 -*-
"""CPU 并行：预构建 18 个外部体系的 {B, S17, T'} 特征矩阵 + 650M 嵌入索引，缓存 npz。"""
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
from run_breadth_8systems import b_features, parse_mut  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF_EXT = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
EMB2_DIR = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\data\emb650'
BATCH = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\rasp_runner\batch'
SITE = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
CACHE = os.path.join(ROOT, 'data', 'feature_cache')
T_COLUMNS = ['single_site_ddg_available_count', 'single_site_ddg_missing_count',
             'single_site_ddg_coverage_fraction', 'ddg_any_missing_flag'] + [
    'single_site_ddg_' + p + '_' + s
    for p, ss in [('raw', ['sum', 'mean', 'min', 'max', 'std']),
                  ('abs', ['sum', 'mean', 'max']),
                  ('signed_log1p', ['sum', 'mean', 'min', 'max', 'std'])]
    for s in ss] + ['single_site_ddg_positive_count', 'single_site_ddg_negative_count']
PANEL = {
    'AMIE_PSEAE_Wrenbeck_2017': ('AMIE', False),
    'BLAT_ECOLX_Stiffler_2015': ('BLAT', False),
    'BLAT_ECOLX_Firnberg_2014': ('BLAT', False),
    'DYR_ECOLI_Thompson_2019': ('DYR', False),
    'DYR_ECOLI_Nguyen_2023': ('DYR', False),
    'PTEN_HUMAN_Mighell_2018': ('PTEN', False),
    'RASH_HUMAN_Bandaru_2017': ('RASH', False),
    'TPK1_HUMAN_Weile_2017': ('TPK1', False),
    'VKOR1_HUMAN_Chiasson_2020_activity': ('VKOR1', False),
    'OXDA_RHOTO_Vanella_2023_activity': ('OXDA', False),
    'F7YBW8_MESOW_Aakre_2015': ('ParD3', False),
    'GCN4_YEAST_Staller_2018': ('GCN4', False),
    'GRB2_HUMAN_Faure_2021': ('GRB2', False),
    'RASK_HUMAN_Weng_2022_abundance': ('RASK', False),
    'YAP1_HUMAN_Araya_2012': ('YAP1', False),
    'HECD1_HUMAN_Tsuboyama_2023_3DKM': ('HECD1', False),
    'P53_HUMAN_Giacomelli_2018_WT_Nutlin': ('P53', True),
    'SPG1_STRSG_Olson_2014': (None, True),
}


def load_rasp(label):
    files = sorted(glob.glob(os.path.join(BATCH, label + '_*', label + '_rasp_ddg.csv')))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    out = {}
    for r in d.itertuples(index=False):
        out.setdefault(int(r.position), {})[r.mut_aa] = float(r.ddg)
    return out


def load_gb1_exp():
    f = sorted(glob.glob(os.path.join(SITE, 'sites_immunoglobulin_G*')))[-1]
    d = pd.read_csv(f)
    out = {}
    for r in d.itertuples(index=False):
        out.setdefault(int(r.position) + 227, {})[r.target_aa] = float(r.ddg)
    return out


def t19(row_sites, smap, n_sites):
    raw = []
    for p, mt in row_sites:
        d = smap.get(p)
        v = None if d is None else d.get(mt)
        if v is not None:
            raw.append(float(v))
    miss = n_sites - len(raw)
    if raw:
        raw_a = np.asarray(raw)
        vals = [len(raw), miss, len(raw) / n_sites, 1 if miss else 0]
        for a, stats in [(raw_a, ['sum', 'mean', 'min', 'max', 'std']),
                         (np.abs(raw_a), ['sum', 'mean', 'max']),
                         (np.sign(raw_a) * np.log1p(np.abs(raw_a)), ['sum', 'mean', 'min', 'max', 'std'])]:
            for s in stats:
                if s == 'std':
                    vals.append(float(a.std(ddof=1)) if len(a) > 1 else 0.0)
                else:
                    vals.append(float(getattr(a, s)()))
        vals += [int((raw_a > 0).sum()), int((raw_a < 0).sum())]
    else:
        vals = [0, miss, 0.0, 1] + [np.nan] * 13 + [0, 0]
    return vals


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(CACHE, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    for sysid, (label, singles_only) in PANEL.items():
        wt = str(meta.loc[sysid, 'target_seq'])
        uniprot = str(meta.loc[sysid, 'UniProt_ID'])
        smap = load_gb1_exp() if label is None else load_rasp(label)
        if not smap:
            print(sysid, 'NO_T', flush=True); continue
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        if singles_only:
            df = df[df.k.eq(1)].reset_index(drop=True)
        # S
        pdb = None
        for key in ([label] if label else ['P19909']):
            for cand in sorted(glob.glob(os.path.join(AF_EXT, key + '*.pdb'))):
                pdb = cand
        if pdb is None:
            for key in (label, uniprot):
                for cand in sorted(glob.glob(os.path.join(AF_EXT, key + '*.pdb'))):
                    pdb = cand
                    break
                if pdb:
                    break
        S = None
        if pdb:
            try:
                values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
                cache = {}
                s_rows = []
                for m in df.muts:
                    positions = tuple(sorted(t[1] for t in m))
                    if positions not in cache:
                        cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
                    s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
                S = np.array(s_rows, dtype=np.float64)
            except Exception as e:
                print(sysid, 'S_FAIL', str(e)[:60], flush=True)
        # T'
        t_rows = [t19([(p, mt) for _, p, mt in m], smap, len(m)) for m in df.muts]
        T = np.array(t_rows, dtype=np.float64)
        # B + embeddings + y
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        cp = os.path.join(EMB2_DIR if singles_only else EMB_DIR, sysid + ('_singles' if singles_only else '') + '.npz')
        z = np.load(cp, allow_pickle=True)
        q = z['mut'] - z['wt']
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        k = df.k.to_numpy(int)
        np.savez_compressed(os.path.join(CACHE, sysid + '.npz'), B=b, Q=q, S=S if S is not None else np.zeros((len(df), 0)),
                            T=T, y=y, k=k, n=len(df))
        print(sysid, 'cached n=%d' % len(df), flush=True)
    print('FEATURE_CACHE_OK', CACHE, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
