# -*- coding: utf-8 -*-
"""筛选可靠性规则检验：bias/scale 阈值 vs 实际筛选失效（amacGFP 5% 背景池）。"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

BASE = r'D:\gfp_release_metadata\q1_upgrade_20261031'
WP2 = os.path.join(BASE, r'wp2\output\20261031_151842\wp2_layer_metrics.csv')
POOLS = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python\analysis\screening_pools.csv'
OUT = os.path.join(BASE, 'wp2', 'output', 'screening_rule')

BIAS_RULE = 0.5
SCALE_LO, SCALE_HI = 0.8, 1.25


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    lay = pd.read_csv(WP2)
    lay = lay[(lay.state == 'raw') & (lay.n >= 30)]
    pools = pd.read_csv(POOLS)
    pools = pools[(pools.pool_type == 'background') & (pools.budget_percent == 5)
                  & (pools.protein_background == 'amacGFP')]

    rows = []
    for (ctx, model), g in lay.groupby(['context', 'model']):
        med_bias = float(np.median(np.abs(g.bias) / g.y_sd))
        med_scale = float(np.median(g.scale))
        flag = (med_bias > BIAS_RULE) or (med_scale < SCALE_LO) or (med_scale > SCALE_HI)
        pool = pools[(pools.context == ctx)
                     & (pools.model == ('seq_ohe_ridge' if model == 'ohe' else 'full'))]
        if pool.empty:
            gain = np.nan
        else:
            gain = float(pool.gain_over_pool.mean())
        rows.append(dict(context=ctx, model=model, median_abs_bias_over_sd=med_bias,
                         median_scale=med_scale, flagged=bool(flag),
                         screening_gain=gain,
                         screening_failed=bool(gain <= 0) if np.isfinite(gain) else None))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'screening_rule_check.csv'), index=False, encoding='utf-8-sig')
    known = df[np.isfinite(df.screening_gain)]
    tp = int(((known.flagged) & (known.screening_failed)).sum())
    tn = int(((~known.flagged) & (~known.screening_failed)).sum())
    fp = int(((known.flagged) & (~known.screening_failed)).sum())
    fn = int(((~known.flagged) & (known.screening_failed)).sum())
    acc = (tp + tn) / len(known) if len(known) else float('nan')
    lines = ['# 筛选可靠性规则检验\n',
             '规则：层内 |bias|/sd(y) 中位数 > %.1f，或 scale 中位数 ∉ [%.2f, %.2f] → 标记"绝对预测不可用于筛选"。\n' % (BIAS_RULE, SCALE_LO, SCALE_HI),
             '| 场景 | 模型 | 中位 |bias|/sd | 中位 scale | 标记 | 5% 筛选增益 | 筛选失效 |',
             '| --- | --- | ---: | ---: | :---: | ---: | :---: |']
    for _, r in df.iterrows():
        lines.append('| %s | %s | %.3f | %.3f | %s | %s | %s |' % (
            r.context, r.model, r.median_abs_bias_over_sd, r.median_scale,
            '是' if r.flagged else '否',
            'NA' if not np.isfinite(r.screening_gain) else '%.3f' % r.screening_gain,
            'NA' if r.screening_failed is None else ('是' if r.screening_failed else '否')))
    lines.append('\n混淆矩阵（仅已知筛选增益的 %d 行）：TP=%d, TN=%d, FP=%d, FN=%d；一致率 %.2f。' % (
        len(known), tp, tn, fp, fn, acc))
    lines.append('说明：样本量小（每场景两模型），本表用于展示规则方向，不宣称普适阈值。')
    with io.open(os.path.join(OUT, 'screening_rule.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('RULE_OK', OUT, 'TP/TN/FP/FN', tp, tn, fp, fn, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
