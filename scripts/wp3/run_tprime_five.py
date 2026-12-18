# -*- coding: utf-8 -*-
"""T' 五配置（统一口径）：16 个非荧光蛋白 {B,650M,B+650M,650M+S,650M+T} 随机 3 seeds。

T 来源：GB1=实验 ddG（FireProtDB，覆盖 96%）；其余 15 个=RaSP 预测 ddG。
S=同款 17 列 builder；划分/seeds/指标与 GFP 一致；嵌入已缓存。
"""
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
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402
from run_breadth_8systems import b_features, parse_mut, fit_ridge, metrics  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF_EXT = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
EMB2_DIR = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\data\emb650'
BATCH = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\rasp_runner\batch'
SITE = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
T_COLUMNS = ['single_site_ddg_available_count', 'single_site_ddg_missing_count',
             'single_site_ddg_coverage_fraction', 'ddg_any_missing_flag'] + [
    'single_site_ddg_' + p + '_' + s
    for p, ss in [('raw', ['sum', 'mean', 'min', 'max', 'std']),
                  ('abs', ['sum', 'mean', 'max']),
                  ('signed_log1p', ['sum', 'mean', 'min', 'max', 'std'])]
    for s in ss] + ['single_site_ddg_positive_count', 'single_site_ddg_negative_count']

# sysid -> (batch label or None for GB1-exp, singles-only flag)
PANEL = {
    'AMIE_PSEAE_Wrenbeck_2017': ('AMIE', False),
    'BLAT_ECOLX_Stiffler_2015': ('BLAT', False),
    'DYR_ECOLI_Thompson_2019': ('DYR', False),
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
    'SPG1_STRSG_Olson_2014': (None, True),   # GB1: experimental ddG
    'DYR_ECOLI_Nguyen_2023': ('DYR', False),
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
        out.setdefault(int(r.position), {})[r.target_aa] = float(r.ddg)
    return out


def resolve_offset(wt, smap):
    best = None
    for o in range(-300, 301):
        ok = sum(1 for p, mt_d in smap.items()
                 if 0 <= o + p - 1 < len(wt) and any(mt for mt in mt_d))
        if ok >= max(3, int(0.9 * len(smap))) and (best is None or ok > best[1]):
            best = (o, ok)
    return best


def tlit_row(positions, wt, smap):
    raw, missing = [], 0
    for p in positions:
        d = smap.get(p)
        v = None if d is None else d.get(wt[p - 1] if False else None)
        # note: map is position->{mut_aa: ddg}; the variant site specifies (wt,pos,mt)
        v = None if d is None else d.get(None)
        if v is None:
            missing += 1
        else:
            raw.append(float(v))
    raw = np.asarray(raw, dtype=np.float64)
    avail = len(raw)
    if avail == 0:
        return [np.nan] * len(T_COLUMNS)
    values = [avail, missing, avail / len(positions), 1 if missing else 0]
    for a, stats in [(raw, ['sum', 'mean', 'min', 'max', 'std']),
                     (np.abs(raw), ['sum', 'mean', 'max']),
                     (np.sign(raw) * np.log1p(np.abs(raw)), ['sum', 'mean', 'min', 'max', 'std'])]:
        for s in stats:
            values.append(float(a.std(ddof=1)) if s == 'std' else float(getattr(a, s)()))
    values += [int((raw > 0).sum()), int((raw < 0).sum())]
    return values


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_tprime_five', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    rows = []
    for sysid, (label, singles_only) in PANEL.items():
        wt = str(meta.loc[sysid, 'target_seq'])
        if label is None:
            smap = load_gb1_exp()
            smap = {p + 227: {m: v for m, v in d.items()} for p, d in smap.items()}
        else:
            smap = load_rasp(label)
        if not smap:
            print(sysid, 'NO_T', flush=True); continue
        # T map keyed by position -> {mut_aa: ddg}
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        if singles_only:
            df = df[df.k.eq(1)].reset_index(drop=True)
        # S
        pdb = None
        if label is None:
            for cand in sorted(glob.glob(os.path.join(AF_EXT, 'P19909*.pdb'))):
                pdb = cand
        else:
            for key in (label, str(meta.loc[sysid, 'UniProt_ID'])):
                for cand in sorted(glob.glob(os.path.join(AF_EXT, key + '*.pdb'))):
                    pdb = cand
                    break
                if pdb:
                    break
            if pdb is None and label == 'P53':
                for cand in sorted(glob.glob(os.path.join(AF_EXT, 'P04637*.pdb'))):
                    pdb = cand
        if pdb is None:
            print(sysid, 'NO_PDB', flush=True); continue
        try:
            values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        except Exception as e:
            print(sysid, 'STRUCT_FAIL', str(e)[:80], flush=True); continue
        cache = {}
        s_rows = []
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            if positions not in cache:
                cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
            s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
        S = np.array(s_rows, dtype=np.float64)
        # T 19-col per row: sites (pos,mt)
        t_rows = []
        for m in df.muts:
            raw = []
            miss = 0
            for _, p, mt in m:
                d = smap.get(p)
                v = None if d is None else d.get(mt)
                if v is None:
                    miss += 1
                else:
                    raw.append(float(v))
            n_sites = len(m)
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
            t_rows.append(vals)
        T = np.array(t_rows, dtype=np.float64)
        # embeddings
        cp = os.path.join(EMB2_DIR if singles_only else EMB_DIR, sysid + ('_singles' if singles_only else '') + '.npz')
        z = np.load(cp, allow_pickle=True)
        q = z['mut'] - z['wt']
        if len(q) != len(df):
            print(sysid, 'EMB_MISMATCH', len(q), len(df), flush=True); continue
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q]),
                '650M+S': np.hstack([q, S]), '650M+T': np.hstack([q, T])}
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
                m.update(system=sysid, split='random', seed=seed, config=cfg, t_source='exp' if label is None else 'rasp')
                rows.append(m)
        print(sysid, 'done n=%d' % len(df), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'tprime_five_metrics.csv'), index=False, encoding='utf-8-sig')
    for sysid, g in res.groupby('system'):
        piv = g.groupby('config')[['rho', 'screen', 'rmse']].mean()
        dT = piv.loc['650M+T', 'rho'] - piv.loc['650M', 'rho']
        print('%-40s dT %+.4f | dS %+.4f' % (sysid, dT, piv.loc['650M+S', 'rho'] - piv.loc['650M', 'rho']), flush=True)
    print('TPRIME_FIVE_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
