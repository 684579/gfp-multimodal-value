# -*- coding: utf-8 -*-
"""外部面板扩展：
Part1 12 体系 CatBoost（seeds 42/7/99）× {B,650M,B+650M,650M+S}；
Part2 6 非荧光体系 CatBoost 同配置；
Part3 GB1/DHFR/P53：650M+S 与 650M+S+T_lit 联合（一一对照，Ridge 3 seeds）。
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402
from run_breadth_8systems import b_features, parse_mut, metrics, fit_ridge  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
AF_DIR = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
SITE_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
S12 = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'DYR_ECOLI_Thompson_2019',
       'PTEN_HUMAN_Mighell_2018', 'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017',
       'VKOR1_HUMAN_Chiasson_2020_activity', 'OXDA_RHOTO_Vanella_2023_activity',
       'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
       'BLAT_ECOLX_Firnberg_2014', 'DYR_ECOLI_Nguyen_2023']
NF = ['GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance',
      'RASK_HUMAN_Weng_2022_binding-DARPin_K55', 'YAP1_HUMAN_Araya_2012',
      'F7YBW8_MESOW_Ding_2023', 'HECD1_HUMAN_Tsuboyama_2023_3DKM']
JOINT = [('SPG1_STRSG_Olson_2014', 'exp'),
         ('DYR_ECOLI_Nguyen_2023', 'rasp:DYR'),
         ('P53_HUMAN_Giacomelli_2018_WT_Nutlin', 'rasp:P53')]
T_COLUMNS = ['single_site_ddg_available_count', 'single_site_ddg_missing_count',
             'single_site_ddg_coverage_fraction', 'ddg_any_missing_flag'] + [
    'single_site_ddg_' + p + '_' + s
    for p, ss in [('raw', ['sum', 'mean', 'min', 'max', 'std']),
                  ('abs', ['sum', 'mean', 'max']),
                  ('signed_log1p', ['sum', 'mean', 'min', 'max', 'std'])]
    for s in ss] + ['single_site_ddg_positive_count', 'single_site_ddg_negative_count']
LAMBDAS = (1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def curl_json(url):
    r = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA, url], capture_output=True)
    try:
        return json.loads(r.stdout.decode())
    except Exception:
        return None


def af_pdb(uniprot):
    os.makedirs(AF_DIR, exist_ok=True)
    path = os.path.join(AF_DIR, uniprot + '.pdb')
    if os.path.exists(path) and os.path.getsize(path) > 5000 and b'ENDMDL' in open(path, 'rb').read()[-400:]:
        return path
    acc = uniprot
    data = curl_json('https://alphafold.ebi.ac.uk/api/prediction/%s' % acc)
    if data is None:
        return None
    if isinstance(data, dict) and 'error' in data:
        d2 = curl_json('https://rest.uniprot.org/uniprotkb/%s.json' % uniprot)
        if isinstance(d2, dict) and 'primaryAccession' in d2:
            acc = d2['primaryAccession']
        data = curl_json('https://alphafold.ebi.ac.uk/api/prediction/%s' % acc)
        if data is None:
            return None
    if isinstance(data, dict) and 'error' in data:
        return None
    entry = data[0] if isinstance(data, list) and data else data
    url = 'https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v%d.pdb' % (acc, entry['latestVersion'])
    subprocess.run([CURL, '-L', '-s', '--retry', '5', '--retry-all-errors', '--max-time', '600',
                    '-A', UA, '-o', path, url], capture_output=True)
    return path if (os.path.exists(path) and os.path.getsize(path) > 5000 and b'ENDMDL' in open(path, 'rb').read()[-400:]) else None


def macro_rho(df_meta, y, p):
    key = df_meta.protein_background.astype(str) + '|' + df_meta.mutation_count.astype(int).astype(str)
    vals = []
    for _, idx in pd.DataFrame({'k': key}).groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def ridge_fit(xt, yt, xv, yv, xs):
    mu, sd = xt.mean(0), xt.std(0)
    keep = sd > 1e-12
    xt, xv, xs = [(x[:, keep] - mu[keep]) / sd[keep] for x in (xt, xv, xs)]
    ym = float(yt.mean()); yc = yt - ym
    G = np.asarray(xt.T @ xt, dtype=np.float64); b = np.asarray(xt.T @ yc, dtype=np.float64)
    best = None
    for lam in LAMBDAS:
        w = np.linalg.solve(G + float(len(yt)) * lam * np.eye(G.shape[0]), b)
        r = float(np.sqrt(np.mean((xv @ w + ym - yv) ** 2)))
        if best is None or r < best[0]:
            best = (r, w)
    return xs @ best[1] + ym


def site_map(key):
    files = sorted(glob.glob(os.path.join(SITE_DIR, key)))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    return {(int(r.position), r.source_aa): r.ddg for r in d.itertuples(index=False)}


def resolve_offset(wt, sites):
    best = None
    for o in range(-300, 301):
        ok = sum(1 for (pos, src), ddg in sites.items()
                 if 0 <= o + pos - 1 < len(wt) and wt[o + pos - 1] == src)
        if ok >= max(3, int(0.9 * len(sites))) and (best is None or ok > best[1]):
            best = (o, ok)
    return best


def tlit_row(positions, wt, smap):
    raw, missing = [], 0
    for p in positions:
        v = smap.get((p, wt[p - 1]))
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


def run_catboost(X_tr, y_tr, X_va, y_va, X_te, seed):
    model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7,
                              loss_function='RMSE', random_seed=seed, task_type='GPU', devices='0',
                              gpu_ram_part=0.3,
                              verbose=False, early_stopping_rounds=150, allow_writing_files=False)
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    return model.predict(X_te)


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_ext_extension', stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    rows = []
    # Part 1+2: CatBoost for 12 + non-fluorescent
    for sysid in S12 + NF:
        wt = str(meta.loc[sysid, 'target_seq'])
        uniprot = str(meta.loc[sysid, 'UniProt_ID'])
        pdb = af_pdb(uniprot)
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        S = None
        if pdb is not None:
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
                print(sysid, 'S skip', str(e)[:60], flush=True)
        z = np.load(os.path.join(EMB_DIR, sysid + '.npz'), allow_pickle=True)
        q = z['mut'] - z['wt']
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q])}
        if S is not None:
            base['650M+S'] = np.hstack([q, S])
        for seed in [42, 7, 99]:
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
                p = run_catboost(xc[tr], y[tr], xc[va], y[va], xc[te], seed)
                m = metrics(y[te], p)
                m.update(system=sysid, split='random', seed=seed, config=cfg, learner='CatBoost')
                rows.append(m)
        print(sysid, 'catboost done', flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(os.path.join(out, 'ext_extension_catboost_partial.csv'), index=False, encoding='utf-8-sig')
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'ext_extension_catboost.csv'), index=False, encoding='utf-8-sig')
    print('CATBOOST_PART_SAVED', out, flush=True)
    # Part 3: joint 650M+S / 650M+S+T_lit for GB1/DHFR/P53 singles
    for sysid, tspec in JOINT:
        wt = str(meta.loc[sysid, 'target_seq'])
        uniprot = str(meta.loc[sysid, 'UniProt_ID'])
        if tspec == 'exp':
            smap = site_map('sites_immunoglobulin_G*')
            off, _ = resolve_offset(wt, smap)
            smap2 = {(p + off, src): v for (p, src), v in smap.items()}
        else:
            label = tspec.split(':')[1]
            import glob as _g
            rf = sorted(_g.glob(os.path.join(r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\rasp_runner\batch',
                                             label + '_*', label + '_rasp_ddg.csv')))[-1]
            rd = pd.read_csv(rf)
            smap2 = {}
            for r in rd.itertuples(index=False):
                smap2.setdefault(int(r.position), {})[r.mut_aa] = float(r.ddg)
        pdb = af_pdb(uniprot)
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.muts.map(len).eq(1)].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        t_rows = []
        for m in df.muts:
            _, p, mt = m[0]
            if tspec == 'exp':
                v = smap2.get((p, wt[p - 1]))
            else:
                v = smap2.get(p, {}).get(mt)
            raw = [] if v is None else [float(v)]
            miss = 0 if raw else 1
            if raw:
                raw_a = np.asarray(raw)
                vals = [1, miss, 1.0, 0]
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
        values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        cache = {}
        s_rows = []
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            if positions not in cache:
                cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
            s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
        S = np.array(s_rows, dtype=np.float64)
        z = np.load(os.path.join(r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\data\emb650', sysid + '_singles.npz'), allow_pickle=True)
        q = z['mut'] - z['wt']
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            xs = np.hstack([q, S]); xst = np.hstack([q, S, T])
            for arr in (xs, xst):
                med = np.nanmedian(arr[tr], axis=0)
                mask = ~np.isfinite(arr)
                if mask.any():
                    arr[mask] = np.take(med, np.where(mask)[1])
            p_s = fit_ridge(xs[tr], y[tr], xs[va], y[va], xs[te])
            p_st = fit_ridge(xst[tr], y[tr], xst[va], y[va], xst[te])
            m_s = metrics(y[te], p_s); m_st = metrics(y[te], p_st)
            m_s.update(system=sysid + '_joint', split='random_singles', seed=seed, config='650M+S', learner='Ridge')
            m_st.update(system=sysid + '_joint', split='random_singles', seed=seed, config='650M+S+T', learner='Ridge')
            rows.append(m_s); rows.append(m_st)
        print(sysid, 'joint done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'ext_extension_metrics.csv'), index=False, encoding='utf-8-sig')
    print('EXT_EXTENSION_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
