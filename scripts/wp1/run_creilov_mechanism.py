# -*- coding: utf-8 -*-
"""C：CreiLOV 负结果的机制分析。

1) S/T 特征质量：GFP vs CreiLOV 的缺失率、近常数列、与目标的相关；
2) 学习器检验：CatBoost 在 CreiLOV 650M 与 650M+S/T 上（低突变/全量扩展）；
3) 数据量对比：GFP 与 CreiLOV 训练规模。
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_GFP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
EXT = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_features_python'
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
MEAN_TRAIN = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python\mean\CreiLOV'
MEAN_TEST = r'D:\proproject\scripts\gfp_modality_experiments\results\creilov_test_esm650_features_python_v2\mean_test'


def load_mean_dir(path):
    parts, hashes = [], []
    for b in sorted(glob.glob(os.path.join(path, '*'))):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        parts.append(z['mean'].astype(np.float32))
        hashes.append(z['sequence_sha256'])
    return np.vstack(parts), np.concatenate(hashes).astype('<U64')


def matched_macro(meta, y, p):
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else float('nan'), len(vals)


def feature_quality():
    prot = json.load(io.open(os.path.join(S25, 'protocol.json'), encoding='utf-8'))
    cols_s, cols_t = list(prot['groups']['S']), list(prot['groups']['T'])
    g = pd.read_csv(CSV_GFP, usecols=['brightness_percentile'] + cols_s + cols_t,
                    na_values=[''], keep_default_na=False, low_memory=False)
    schema = json.load(io.open(os.path.join(EXT, 'feature_schema.json'), encoding='utf-8'))
    cs, ct = list(schema['S']), list(schema['T'])
    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'), usecols=['record_id', 'DMS_score'])
    feat = pd.read_csv(os.path.join(EXT, 'external_feature_table.csv.gz'),
                       usecols=['record_id'] + cs + ct, na_values=[''], keep_default_na=False, low_memory=False)
    c = feat.merge(pop, on='record_id', how='inner')
    rows = []
    for name, d, scols, tcols, target in (('GFP', g, cols_s, cols_t, 'brightness_percentile'),
                                          ('CreiLOV', c, cs, ct, 'DMS_score')):
        for gname, cols in (('S', scols), ('T', tcols)):
            miss = float(d[cols].isna().mean().mean())
            var = d[cols].std(numeric_only=True).to_numpy()
            near_const = int(np.sum(var < 1e-8))
            # 与目标的相关（绝对值中位数）
            corrs = []
            for col in cols:
                v = d[col].to_numpy(dtype=np.float64)
                t = d[target].to_numpy(dtype=np.float64)
                ok = np.isfinite(v)
                if ok.sum() < 100 or np.std(v[ok]) == 0:
                    continue
                corrs.append(abs(float(np.corrcoef(v[ok], t[ok])[0, 1])))
            rows.append(dict(system=name, group=gname, n_cols=len(cols), missing_fraction=miss,
                             near_constant_cols=near_const,
                             median_abs_target_corr=float(np.median(corrs)) if corrs else float('nan')))
    return pd.DataFrame(rows)


def catboost_creilov():
    schema = json.load(io.open(os.path.join(EXT, 'feature_schema.json'), encoding='utf-8'))
    cs, ct = list(schema['S']), list(schema['T'])
    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'mutant_sequence', 'protein_background', 'mutation_count', 'DMS_score'])
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'))
    pop = pop.merge(splits[['record_id', 'burden_low_k2_3', 'burden_expanded_all']], on='record_id')
    pop = pop.set_index('record_id')
    feat = pd.read_csv(os.path.join(EXT, 'external_feature_table.csv.gz'),
                       usecols=['record_id'] + cs + ct, na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    mtr, htr = load_mean_dir(MEAN_TRAIN)
    extras = sorted(glob.glob(os.path.join(ROOT, 'data_creilov_extra_direct', '*', 'mean_extra')))
    if extras:
        mex, hex_ = load_mean_dir(extras[-1])
        mtr = np.vstack([mtr, mex]); htr = np.concatenate([htr, hex_])
    tr_pos = {h: i for i, h in enumerate(htr.tolist())}
    mte, hte = load_mean_dir(MEAN_TEST)
    te_pos = {h: i for i, h in enumerate(hte.tolist())}

    def rows_mean(ids, lookup):
        hs = [hashlib.sha256(pop.loc[i, 'mutant_sequence'].encode()).hexdigest() for i in ids]
        return np.array([lookup[h] for h in hs])

    out = []
    for ctx in ('burden_low_k2_3', 'burden_expanded_all'):
        tr = pop.index[pop[ctx].eq('train')].tolist()
        va = pop.index[pop[ctx].eq('validation')].tolist()
        te = pop.index[pop[ctx].eq('test')].tolist()
        b_tr = mtr[rows_mean(tr, tr_pos)]; b_va = mtr[rows_mean(va, tr_pos)]; b_te = mte[rows_mean(te, te_pos)]
        st_tr = feat.loc[tr, cs + ct].to_numpy(np.float32)
        st_va = feat.loc[va, cs + ct].to_numpy(np.float32)
        st_te = feat.loc[te, cs + ct].to_numpy(np.float32)
        y_tr = pop.loc[tr, 'DMS_score'].to_numpy(np.float64)
        y_va = pop.loc[va, 'DMS_score'].to_numpy(np.float64)
        y_te = pop.loc[te, 'DMS_score'].to_numpy(np.float64)
        meta = pop.loc[te, ['protein_background', 'mutation_count']].reset_index(drop=True)
        for cfg, use_st in (('650M', False), ('650M+S+T', True)):
            X = {r: (np.hstack([b, s]) if use_st else b) for r, b, s in
                 (('train', b_tr, st_tr), ('validation', b_va, st_va), ('test', b_te, st_te))}
            model = CatBoostRegressor(iterations=1800, learning_rate=0.035, depth=7, loss_function='RMSE',
                                      random_seed=42, task_type='GPU', devices='0', verbose=False,
                                      early_stopping_rounds=150, allow_writing_files=False)
            model.fit(X['train'], y_tr, eval_set=(X['validation'], y_va))
            pred = model.predict(X['test'])
            rho, nstr = matched_macro(meta, y_te, pred)
            out.append(dict(context=ctx, config=cfg, matched_macro_spearman=rho, n_strata=nstr,
                            test_rmse=float(np.sqrt(np.mean((pred - y_te) ** 2)))))
            print(ctx, cfg, 'rho=%.4f' % rho, flush=True)
    return pd.DataFrame(out)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_mechanism', stamp)
    os.makedirs(out_dir, exist_ok=True)
    q = feature_quality()
    q.to_csv(os.path.join(out_dir, 'feature_quality.csv'), index=False, encoding='utf-8-sig')
    print(q.to_string(), flush=True)
    cb = catboost_creilov()
    cb.to_csv(os.path.join(out_dir, 'creilov_catboost.csv'), index=False, encoding='utf-8-sig')
    lines = ['# CreiLOV 负结果机制分析\n', '生成：%s\n' % stamp, '## S/T 特征质量\n',
             '| 体系 | 组 | 列数 | 缺失率 | 近常数列 | 与目标\\|r\\|中位数 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for _, r in q.iterrows():
        lines.append('| %s | %s | %d | %.3f | %d | %.3f |' % (
            r.system, r.group, r.n_cols, r.missing_fraction, r.near_constant_cols, r.median_abs_target_corr))
    lines += ['\n## CatBoost 在 CreiLOV 上的 650M vs +S/T\n',
              '| 上下文 | 650M | 650M+S+T | Δ |', '| --- | ---: | ---: | ---: |']
    piv = cb.pivot_table(index='context', columns='config', values='matched_macro_spearman')
    for ctx, row in piv.iterrows():
        lines.append('| %s | %.4f | %.4f | %+.4f |' % (ctx, row['650M'], row['650M+S+T'], row['650M+S+T'] - row['650M']))
    lines += ['', '## 训练规模对比', '',
              '- GFP 随机参考训练集约 9.9 万（5 种子共享划分不同）；k≤3 外推训练集约 7.98 万。',
              '- CreiLOV 低突变训练 982、验证 172；全量扩展训练 14,150、验证 172。',
              '', '判读：若 CatBoost 下 Δ 仍近零，则"线性模型无法利用"不能解释负结果，'
              '更可能是体系（结构质量/覆盖）与数据规模共同限制。']
    with io.open(os.path.join(out_dir, 'mechanism.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('MECH_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
