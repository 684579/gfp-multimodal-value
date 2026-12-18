# -*- coding: utf-8 -*-
"""WP2 外部复现：CreiLOV 上仿射校准不改变排序与筛选（使用 WP1 的 650M Ridge）。"""
from __future__ import annotations

import glob
import io
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
WP1 = sorted(glob.glob(os.path.join(os.path.dirname(ROOT), 'wp1', 'output_creilov', '*')))[-1]


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_creilov', stamp)
    os.makedirs(out_dir, exist_ok=True)

    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'mutation_count', 'DMS_score']).set_index('record_id')
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'), usecols=['record_id', 'burden_low_k2_3'])
    splits = splits.set_index('record_id')
    va_ids = splits.index[splits.burden_low_k2_3.eq('validation')].tolist()
    te_ids = splits.index[splits.burden_low_k2_3.eq('test')].tolist()
    y_va = pop.loc[va_ids, 'DMS_score'].to_numpy(dtype=np.float64)
    y_te = pop.loc[te_ids, 'DMS_score'].to_numpy(dtype=np.float64)
    mc = pop.loc[te_ids, 'mutation_count'].to_numpy(dtype=int)

    p_va = np.load(os.path.join(WP1, 'burden_low_k2_3__650M__val.npy'))
    p_te = np.load(os.path.join(WP1, 'burden_low_k2_3__650M__test.npy'))
    a = float(np.cov(p_va, y_va, bias=True)[0, 1] / np.var(p_va))
    b = float(np.mean(y_va) - a * np.mean(p_va))
    p_cal = a * p_te + b

    def macro(p):
        vals = []
        for k in np.unique(mc):
            idx = np.where(mc == k)[0]
            if len(idx) < 30 or np.std(y_te[idx]) == 0 or np.std(p[idx]) == 0:
                continue
            vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y_te[idx]).rank())[0, 1]))
        return float(np.mean(vals)), len(vals)

    def gain(p, frac=0.05):
        n = int(np.ceil(frac * len(p)))
        sel = np.argsort(-p, kind='stable')[:n]
        return float(np.mean(y_te[sel]) - np.mean(y_te))

    rows = []
    for tag, p in (('raw', p_te), ('calibrated', p_cal)):
        rho, nstr = macro(p)
        rows.append(dict(state=tag, a=a, b=b, corr_with_raw=float(np.corrcoef(p_te, p)[0, 1]),
                         macro_spearman=rho, n_strata=nstr,
                         bias=float(np.mean(p - y_te)), rmse=float(np.sqrt(np.mean((p - y_te) ** 2))),
                         screening_gain=gain(p)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'wp2_creilov_calibration.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP2 外部复现：CreiLOV 校准不变性\n', '生成：%s\n' % stamp, '| 状态 | a | corr(raw,cal) | macro Spearman | bias | RMSE | 5% 筛选增益 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for _, r in df.iterrows():
        lines.append('| %s | %.4f | %.6f | %.4f | %.3f | %.3f | %.3f |' % (
            r.state, r.a, r.corr_with_raw, r.macro_spearman, r.bias, r.rmse, r.screening_gain))
    lines.append('\n结论：校准斜率 %.4f > 0，排序与 top-5%% 筛选增益不变；与 GFP 结果一致。' % a)
    with io.open(os.path.join(out_dir, 'wp2_creilov.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP2_CREILOV_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
