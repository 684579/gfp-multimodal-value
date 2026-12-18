# -*- coding: utf-8 -*-
"""完全对齐 GFP 的完整度补齐：
- Q8 = 8 标量 + 2×64 PCA（训练拟合，每 seed）
- 五配置 + 8 组合 + F/A/O/P，CatBoost 与 Ridge 双学习器，5 seeds（42/123/2024/3407/8888）
- Shapley（B 锚定）按 seed 计算
- 每体系落盘 + 断点续跑（已完成体系跳过）
"""
from __future__ import annotations

import glob
import itertools
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_breadth_8systems import fit_ridge, metrics  # noqa: E402

CACHE = os.path.join(ROOT, 'data', 'feature_cache')
Q8PCA_DIR = os.path.join(ROOT, 'data', 'q8_pca')
OUT = os.path.join(ROOT, 'output_fullparity')
PANEL = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
         'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
         'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
         'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
         'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
         'HECD1_HUMAN_Tsuboyama_2023_3DKM', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin',
         'SPG1_STRSG_Olson_2014']
SEEDS = [42, 123, 2024, 3407, 8888]
COMBOS = {'B': '', 'BQ8': 'Q', 'BS': 'S', 'BT': 'T', 'BQ8S': 'QS', 'BQ8T': 'QT', 'BST': 'ST',
          'BQ8ST': 'QST'}


def run_catboost(X_tr, y_tr, X_va, y_va, X_te, seed):
    m = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7, loss_function='RMSE',
                          random_seed=seed, task_type='GPU', devices='0', gpu_ram_part=0.3,
                          verbose=False, early_stopping_rounds=150, allow_writing_files=False)
    m.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    return m.predict(X_te)


def impute(xc, tr):
    if np.isnan(xc).any():
        med = np.nanmedian(xc[tr], axis=0)
        mask = ~np.isfinite(xc)
        if mask.any():
            xc[mask] = np.take(med, np.where(mask)[1])
    return xc


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(OUT, exist_ok=True)
    out_csv = os.path.join(OUT, 'fullparity_%s.csv' % stamp)
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv).system.unique())
    for sysid in PANEL:
        if sysid in done:
            print(sysid, 'skip(done)', flush=True)
            continue
        z = np.load(os.path.join(CACHE, sysid + '.npz'))
        B, S, T, y, k, n = z['B'], z['S'], z['T'], z['y'], z['k'], int(z['n'])
        qe = np.load(sorted(glob.glob(os.path.join(Q8PCA_DIR, sysid + '_*.npz')))[-1])
        scal, seq, site = qe['scal'], qe['seq'], qe['site']
        rows = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(n)
            n_tr, n_va = int(0.7 * n), int(0.15 * n)
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            # PCA 训练拟合（与 GFP 同规则：训练拟合 64 分量 ×2）
            pca_seq = PCA(n_components=64).fit(seq[tr])
            pca_site = PCA(n_components=64).fit(site[tr])
            qpca = np.hstack([pca_seq.transform(seq), pca_site.transform(site)]).astype(np.float32)
            Q = np.hstack([scal, qpca])
            mods = {'Q': Q, 'S': S, 'T': T}
            feat = {}
            for name, spec in COMBOS.items():
                parts = [B]
                for c in spec:
                    parts.append(mods[c])
                feat[name] = np.hstack(parts)
            # F/A/O/P for S and T (on 650M+mod configs; 650M 配置在五配置里)
            feat['650M'] = None  # placeholder; 650M from cache below
            # 650M embeddings are z['Q'] (cache key Q = 650M delta)
            Q650 = z['Q']
            cond_feat = {'S_F': np.hstack([Q650, S]), 'S_A': None, 'S_P': None,
                         'T_F': np.hstack([Q650, T]), 'T_A': None, 'T_P': None}
            Xa_s = S.copy(); Xa_s[np.isfinite(Xa_s)] = 0.0
            Xa_t = T.copy(); Xa_t[np.isfinite(Xa_t)] = 0.0
            Xp_s = S.copy(); Xp_t = T.copy()
            for blk in np.unique(k):
                bm = np.where(k == blk)[0]
                Xp_s[bm] = Xp_s[rng.permutation(bm)]
                Xp_t[bm] = Xp_t[rng.permutation(bm)]
            cond_feat['S_A'] = np.hstack([Q650, Xa_s])
            cond_feat['S_P'] = np.hstack([Q650, Xp_s])
            cond_feat['T_A'] = np.hstack([Q650, Xa_t])
            cond_feat['T_P'] = np.hstack([Q650, Xp_t])
            all_feat = dict(feat)
            all_feat['650M'] = Q650
            all_feat['B+650M'] = np.hstack([B, Q650])
            all_feat['650M+S'] = np.hstack([Q650, S])
            all_feat['650M+T'] = np.hstack([Q650, T])
            for key, cf in cond_feat.items():
                all_feat[key] = cf
            # 运行：8 组合 + 五配置 = COMBOS ∪ {650M, B+650M, 650M+S, 650M+T}
            run_cfgs = dict(COMBOS)
            run_cfgs.update({'650M': '650M', 'B+650M': 'B+650M', '650M+S': '650M+S', '650M+T': '650M+T'})
            run_cfgs.update({'S_F': 'S_F', 'S_A': 'S_A', 'S_P': 'S_P', 'T_F': 'T_F', 'T_A': 'T_A', 'T_P': 'T_P'})
            vals = {}
            for name in run_cfgs:
                x = all_feat[name]
                xc = impute(x.copy(), tr)
                p_ridge = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                p_cb = run_catboost(xc[tr], y[tr], xc[va], y[va], xc[te], seed)
                m_r = metrics(y[te], p_ridge)
                m_c = metrics(y[te], p_cb)
                rows.append(dict(system=sysid, split='random', seed=seed, config=name, learner='Ridge',
                                 rho=m_r['rho'], rmse=m_r['rmse'], screen=m_r['screen']))
                rows.append(dict(system=sysid, split='random', seed=seed, config=name, learner='CatBoost',
                                 rho=m_c['rho'], rmse=m_c['rmse'], screen=m_c['screen']))
                vals[name] = (m_r['rho'], m_c['rho'])
            # Shapley（B 锚定，每 seed × 每学习器）
            for learner_i, learner in enumerate(['Ridge', 'CatBoost']):
                for m_ in 'QST':
                    total = 0.0
                    co = ''.join(c for c in 'QST' if c != m_)
                    for kk in range(len(co) + 1):
                        for sub in itertools.combinations(co, kk):
                            sub2 = ''.join(sub)
                            with_m = ''.join(sorted(sub2 + m_))
                            kf = ('B' + ''.join('Q8' if c == 'Q' else c for c in with_m)) if with_m else 'B'
                            kw = ('B' + ''.join('Q8' if c == 'Q' else c for c in sub2)) if sub2 else 'B'
                            w = math.factorial(len(sub)) * math.factorial(2 - len(sub)) / 6.0
                            total += w * (vals[kf][learner_i] - vals[kw][learner_i])
                    rows.append(dict(system=sysid, split='shapley_B_anchored', seed=seed, config=m_,
                                     learner=learner, rho=total, rmse=np.nan, screen=np.nan))
        pd.DataFrame(rows).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False, encoding='utf-8-sig')
        print(sysid, 'fullparity done n=%d' % n, flush=True)
    print('FULLPARITY_OK', out_csv, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
