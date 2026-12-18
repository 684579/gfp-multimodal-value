# -*- coding: utf-8 -*-
"""r2 §3.2 coverage-transfer calibration：源侧 Γ_s 变化识别 α1，预测目标层偏移并校正筛选。"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python'
STAGE25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
MAPPING_DIR = r'D:\gfp_release_metadata\gfp_strong_sequence_mapping_v2'
CORE_DIR = r'D:\gfp_release_metadata\gfp_strong_sequence_core'
VALIDATION_DIR = r'D:\gfp_release_metadata\gfp_strong_sequence_validation_v2'
MIN_G = 30


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def screen(y, p, q=0.05):
    n = int(np.ceil(q * len(y)))
    sel = np.argsort(-p, kind='stable')[:n]
    return float(np.mean(y[sel]) - np.mean(y))


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_coverage_transfer', stamp); os.makedirs(out, exist_ok=True)
    for d in (MAPPING_DIR, CORE_DIR, VALIDATION_DIR):
        if d not in sys.path:
            sys.path.insert(0, d)
    mapping_core = load_module(os.path.join(MAPPING_DIR, 'mapping_core.py'), '_ct_mapping')
    sources = load_module(os.path.join(VALIDATION_DIR, 'validation_sources.py'), '_ct_sources')
    registry = json.load(io.open(os.path.join(MAPPING_DIR, 'mapping_registry_output', 'mapping_registry.json'),
                                 encoding='utf-8'))
    v2plan = json.load(io.open(os.path.join(V2, 'run_plan.json'), encoding='utf-8'))
    jobs = {(e['original_context'], e['method']): e for e in v2plan if e.get('analysis_role') == 'main'}
    meta = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutant_sequence', 'mutation_count'],
                       keep_default_na=False)
    by_id = {r.record_id: r for r in meta.itertuples(index=False)}

    def build_rows(ids):
        return [{'background': by_id[i].protein_background, 'sequence': by_id[i].mutant_sequence} for i in ids]

    def zero_frac(matrix, coef):
        indptr, indices = matrix.indptr, matrix.indices
        zf = np.empty(matrix.shape[0], dtype=np.float64)
        for i in range(matrix.shape[0]):
            active = indices[indptr[i]:indptr[i + 1]]
            zf[i] = (coef[active] == 0).mean() if active.size else 0.0
        return zf

    def strata_df(ids, p, y, zf):
        df = pd.DataFrame({'id': ids, 'p': p, 'y': y, 'zf': zf})
        df['bg'] = [by_id[i].protein_background for i in ids]
        df['k'] = [int(by_id[i].mutation_count) for i in ids]
        df['stratum'] = df.bg + '|' + df.k.astype(str)
        rows = []
        for s, g in df.groupby('stratum'):
            if len(g) < MIN_G:
                continue
            rows.append(dict(stratum=s, n=len(g), delta=float(np.mean(g.p - g.y)),
                             gamma=float(np.mean(g.zf))))
        return df, pd.DataFrame(rows)

    def load_job(ctx):
        job = jobs[(ctx, 'seq_ohe_ridge')]
        b = joblib.load(os.path.join(V2, 'runs', job['id'], 'core', 'bundle.joblib'))
        idx = int(b['selection']['selected_index'])
        coef = np.asarray(b['selected_model']['coef'], dtype=np.float64)
        return job, b, idx, coef

    report = []
    for target in ('lopo_amacGFP', 'lopo_ppluGFP2'):
        src_ctxs = [c for c in ('lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2') if c != target]
        # collect source strata (delta, gamma)
        src_rows = []
        for ctx in src_ctxs:
            job, b, idx, coef = load_job(ctx)
            memb = json.load(io.open(os.path.join(V2, 'runs', job['id'], 'membership.json'), encoding='utf-8'))
            vids = memb['validation_ids']
            rows = build_rows(vids)
            matrix, names = sources.build_ohe(registry, 'GFP', rows, job['mapping_id'], mapping_core, None)
            zf = zero_frac(matrix, coef)
            p = b['validation_predictions'][:, idx].astype(float)
            y = b['validation_targets'].astype(float)
            _, sdf = strata_df(vids, p, y, zf)
            sdf['fold'] = ctx
            src_rows.append(sdf)
        src = pd.concat(src_rows, ignore_index=True)
        # regression delta ~ gamma across source strata
        x = src.gamma.to_numpy(float); yv = src.delta.to_numpy(float)
        a1, a0 = np.polyfit(x, yv, 1)
        pred = a0 + a1 * x
        r2 = 1 - float(np.sum((yv - pred) ** 2) / np.sum((yv - yv.mean()) ** 2))
        r_corr = float(np.corrcoef(x, yv)[0, 1]) if len(x) > 2 else np.nan
        # leave-one-fold-out transfer check on source folds' TEST sets
        loo = []
        for fold in src_ctxs:
            fit = src[src.fold != fold]
            a1f, a0f = np.polyfit(fit.gamma.to_numpy(float), fit.delta.to_numpy(float), 1)
            job, b, idx, coef = load_job(fold)
            sp = pd.read_csv(os.path.join(STAGE25, 'contexts', fold, 'seed_42', 'split_assignments.csv.gz'),
                             dtype={'record_id': str, 'role': str}, keep_default_na=False)
            te_ids = sp[sp.role.eq('test')].record_id.tolist()
            rows = build_rows(te_ids)
            matrix, names = sources.build_ohe(registry, 'GFP', rows, job['mapping_id'], mapping_core, None)
            zf = zero_frac(matrix, coef)
            p = np.load(os.path.join(STRONG, 'predictions', 'strong_' + job['id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(float)
            y = np.load(os.path.join(STRONG, 'targets', fold + '.npz'), allow_pickle=True)['targets'].astype(float)
            _, sdf = strata_df(te_ids, p, y, zf)
            if sdf.empty:
                continue
            d_hat = a0f + a1f * sdf.gamma.to_numpy(float)
            r_pred = float(np.corrcoef(d_hat, sdf.delta.to_numpy(float))[0, 1]) if len(sdf) > 2 else np.nan
            loo.append(dict(fold=fold, n_strata=len(sdf), r_pred_vs_actual=r_pred,
                            slope=a1f, r2_fit=float(1 - np.sum((fit.delta.to_numpy(float) - (a0f + a1f * fit.gamma.to_numpy(float))) ** 2) / np.sum((fit.delta.to_numpy(float) - fit.delta.to_numpy(float).mean()) ** 2))))
        # target fold
        job, b, idx, coef = load_job(target)
        sp = pd.read_csv(os.path.join(STAGE25, 'contexts', target, 'seed_42', 'split_assignments.csv.gz'),
                         dtype={'record_id': str, 'role': str}, keep_default_na=False)
        te_ids = sp[sp.role.eq('test')].record_id.tolist()
        rows = build_rows(te_ids)
        matrix, names = sources.build_ohe(registry, 'GFP', rows, job['mapping_id'], mapping_core, None)
        zf = zero_frac(matrix, coef)
        p = np.load(os.path.join(STRONG, 'predictions', 'strong_' + job['id'], 'prediction.npz'),
                    allow_pickle=True)['prediction'].astype(float)
        y = np.load(os.path.join(STRONG, 'targets', target + '.npz'), allow_pickle=True)['targets'].astype(float)
        tdf, sdf = strata_df(te_ids, p, y, zf)
        d_hat = a0 + a1 * sdf.gamma.to_numpy(float)
        corr_map = {r.stratum: r.delta for r in sdf.itertuples(index=False)}
        d_map = {r.stratum: a0 + a1 * r.gamma for r in sdf.itertuples(index=False)}
        p_corr = p - np.array([d_map.get(s, 0.0) for s in tdf.stratum])
        # oracle per-stratum affine on test
        oracle = {}
        for s, g in tdf.groupby('stratum'):
            if len(g) < MIN_G or np.var(g.p) <= 1e-12:
                continue
            a = float(np.cov(g.p, g.y, bias=True)[0, 1] / np.var(g.p))
            b = float(np.mean(g.y) - a * np.mean(g.p))
            oracle[s] = (a, b)
        p_ora = np.array([oracle[s][0] * pp + oracle[s][1] if s in oracle else pp
                          for s, pp in zip(tdf.stratum, p)])
        scr_raw = screen(y, p); scr_ct = screen(y, p_corr); scr_ora = screen(y, p_ora)
        recovery = (scr_ct - scr_raw) / (scr_ora - scr_raw) * 100 if abs(scr_ora - scr_raw) > 1e-9 else np.nan
        res = dict(target=target, n_source_strata=len(src), slope_a1=float(a1), intercept_a0=float(a0),
                   r2_source=float(r2), r_delta_gamma=float(r_corr),
                   r_pred_actual_target=float(np.corrcoef(d_hat, sdf.delta.to_numpy(float))[0, 1]) if len(sdf) > 2 else np.nan,
                   screen_raw=float(scr_raw), screen_transfer=float(scr_ct), screen_oracle=float(scr_ora),
                   recovery_pct=float(recovery))
        report.append(res)
        pd.DataFrame(loo).to_csv(os.path.join(out, target + '_loo.csv'), index=False, encoding='utf-8-sig')
        sdf.assign(delta_hat=d_hat).to_csv(os.path.join(out, target + '_strata.csv'), index=False, encoding='utf-8-sig')
        print(res, flush=True)
        print('  LOO:', loo, flush=True)
    res = pd.DataFrame(report)
    res.to_csv(os.path.join(out, 'coverage_transfer_summary.csv'), index=False, encoding='utf-8-sig')
    io.open(os.path.join(out, 'report.md'), 'w', encoding='utf-8').write(
        '# Coverage-transfer calibration\n\n' + res.to_markdown(index=False))
    print('COVERAGE_TRANSFER_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
