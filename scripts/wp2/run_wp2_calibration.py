# -*- coding: utf-8 -*-
"""WP2：筛选可靠性诊断（预注册 02）。

对 GFP 六场景的 full CatBoost 与 OHE Ridge：
 1) 逐层（background×k）计算 Spearman、RMSE、bias、scale；
 2) 用验证集拟合仿射校准（a,b），固定后应用到测试；
 3) 检验校准是否改变排序/筛选（理论上正斜率不改变 top-k 选择）；
 4) 输出诊断表与结论（偏差是覆盖/表示问题，不是校准问题）。

只读冻结结果。输出：wp2/output/<时间戳>/。
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
S23 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage23_corrected_q_main_5seeds_36000_python'
V2 = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_validation_v2_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
CONTEXTS = ('burden_train_le_3', 'burden_train_le_5', 'lopo_avGFP',
            'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')
SEED = 42


def layer_metrics(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    d = meta.copy()
    d['y'] = y
    d['p'] = p
    rows = []
    for (bg, k), g in d.groupby(['protein_background', 'mutation_count']):
        if len(g) < 30:
            continue
        yy = g['y'].to_numpy()
        pp = g['p'].to_numpy()
        if np.std(pp) == 0 or np.std(yy) == 0:
            rho = float('nan')
        else:
            rho = float(np.corrcoef(pd.Series(pp).rank(), pd.Series(yy).rank())[0, 1])
        rows.append(dict(background=bg, k=int(k), n=len(g),
                         spearman=rho,
                         rmse=float(np.sqrt(np.mean((pp - yy) ** 2))),
                         bias=float(np.mean(pp - yy)),
                         scale=float(np.std(pp) / np.std(yy)) if np.std(yy) > 0 else float('nan'),
                         y_sd=float(np.std(yy))))
    return pd.DataFrame(rows)


def screening_gain(y: np.ndarray, p: np.ndarray, fraction: float = 0.05) -> float:
    n = len(y)
    n_sel = int(np.ceil(fraction * n))
    sel = np.argsort(-p, kind='stable')[:n_sel]
    return float(np.mean(y[sel]) - np.mean(y))


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output', stamp)
    os.makedirs(out_dir, exist_ok=True)

    plan = json.load(io.open(os.path.join(STRONG, 'run_plan.json'), encoding='utf-8'))
    ohe_jobs = {(e['context'], e['model']): e for e in plan
                if e['model'] == 'seq_ohe_ridge' and e['analysis_role'] == 'main'}

    all_rows, cal_rows = [], []
    for context in CONTEXTS:
        split = pd.read_csv(os.path.join(S25, 'contexts', context, 'seed_%d' % SEED, 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        test_meta = split.loc[split.role.eq('test')].reset_index(drop=True)
        ids = test_meta.record_id.tolist()

        # full CatBoost：验证 + 测试预测
        val = pd.read_csv(os.path.join(S23, 'runs', context, 'seed_%d' % SEED, 'full', 'validation_predictions.csv.gz'),
                          usecols=['record_id', 'y_true', 'y_pred'], keep_default_na=False)
        tst = pd.read_csv(os.path.join(S25, 'runs', context, 'seed_%d' % SEED, 'full', 'predictions.csv.gz'),
                          usecols=['record_id', 'y_pred'], keep_default_na=False)
        full_val = val.set_index('record_id')
        full_test = tst.set_index('record_id').loc[ids]
        y_test = full_test['y_true'].to_numpy() if 'y_true' in full_test else \
            pd.read_csv(os.path.join(S25, 'runs', context, 'seed_%d' % SEED, 'full', 'predictions.csv.gz'),
                        usecols=['record_id', 'y_true'], keep_default_na=False).set_index('record_id').loc[ids]['y_true'].to_numpy()
        p_full = full_test['y_pred'].to_numpy(dtype=np.float64)

        # OHE：验证来自 bundle，测试来自强序列预测
        job = ohe_jobs[(context, 'seq_ohe_ridge')]
        bundle = joblib.load(os.path.join(V2, 'runs', job['job_id'].replace('strong_', ''), 'core', 'bundle.joblib'))
        sel_idx = int(bundle['selection']['selected_index'])
        ohe_val_pred = np.asarray(bundle['validation_predictions'], dtype=np.float64)[:, sel_idx]
        ohe_val_y = np.asarray(bundle['validation_targets'], dtype=np.float64)
        p_ohe = np.load(os.path.join(STRONG, 'predictions', job['job_id'], 'prediction.npz'),
                        allow_pickle=True)['prediction'].astype(np.float64)
        assert len(p_ohe) == len(ids)

        # 校准（验证集拟合）
        def fit_affine(pv, yv):
            a = float(np.cov(pv, yv, bias=True)[0, 1] / np.var(pv))
            b = float(np.mean(yv) - a * np.mean(pv))
            return a, b

        for model, p_val, y_val, p_test in (('full', full_val['y_pred'].to_numpy(dtype=np.float64),
                                             full_val['y_true'].to_numpy(dtype=np.float64), p_full),
                                            ('ohe', ohe_val_pred, ohe_val_y, p_ohe)):
            a, b = fit_affine(p_val, y_val)
            p_cal = a * p_test + b
            for tag, p in (('raw', p_test), ('calibrated', p_cal)):
                lay = layer_metrics(test_meta, y_test, p)
                if not lay.empty:
                    lay['context'] = context
                    lay['model'] = model
                    lay['state'] = tag
                    all_rows.append(lay)
            cal_rows.append(dict(context=context, model=model, a=a, b=b,
                                 val_rmse=float(np.sqrt(np.mean((p_val - y_val) ** 2))),
                                 corr_pre_post=float(np.corrcoef(p_test, p_cal)[0, 1]),
                                 screening_raw=screening_gain(y_test, p_test),
                                 screening_cal=screening_gain(y_test, p_cal)))

    lay = pd.concat(all_rows, ignore_index=True)
    lay.to_csv(os.path.join(out_dir, 'wp2_layer_metrics.csv'), index=False, encoding='utf-8-sig')
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(os.path.join(out_dir, 'wp2_calibration.csv'), index=False, encoding='utf-8-sig')

    lines = ['# WP2：筛选可靠性诊断（校准不改变排序/筛选）\n', '生成：%s\n' % stamp,
             '仿射校准 a,b 仅用验证集拟合；测试只评估一次。\n',
             '| 场景 | 模型 | a | corr(raw,cal) | 筛选增益 raw | 筛选增益 cal |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for _, r in cal.iterrows():
        lines.append('| %s | %s | %.4f | %.6f | %.3f | %.3f |' % (
            r.context, r.model, r.a, r.corr_pre_post, r.screening_raw, r.screening_cal))
    lines.append('\n## 逐层偏差（示例：LOPO amacGFP）\n')
    sub = lay[(lay.context == 'lopo_amacGFP')]
    lines.append('| 模型 | 状态 | background | k | n | bias | scale | RMSE | Spearman |')
    lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for _, r in sub.iterrows():
        lines.append('| %s | %s | %s | %d | %d | %.3f | %.3f | %.3f | %.4f |' % (
            r.model, r.state, r.background, r.k, r.n, r.bias, r.scale, r.rmse, r.spearman))
    lines.append('\n结论：校准只改变截距/尺度（若 a>0 则排序不变），因此不能修复 top-k 筛选；'
                 '绝对预测与筛选的失效需要回到表示与覆盖，而非事后校准。')
    with io.open(os.path.join(out_dir, 'wp2_results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP2_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
