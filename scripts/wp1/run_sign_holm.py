# -*- coding: utf-8 -*-
"""主集合的符号一致性 + 精确二项检验 + Holm（描述性，n=5 种子）。

说明：n=5 时双侧二项检验最小 p=0.0625，无法达到 0.05，因此本表用于透明报告
"方向一致性"，不替代区间；Holm 结果会显示这一点。
"""
from __future__ import annotations

import io
import os
from math import comb

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
STRONG = r'D:\proproject\scripts\gfp_modality_experiments\results\gfp_strong_test_python'
SEEDS = (42, 123, 2024, 3407, 8888)
SCEN = ('random_reference', 'burden_train_le_3', 'burden_train_le_5',
        'lopo_avGFP', 'lopo_amacGFP', 'lopo_cgreGFP', 'lopo_ppluGFP2')


def binom_two_sided(k: int, n: int) -> float:
    """精确双侧二项 p（p=0.5）。"""
    tail = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(tail + 1)) / (2 ** n))


def main() -> int:
    out_dir = os.path.join(ROOT, 'output_sign_holm')
    os.makedirs(out_dir, exist_ok=True)
    perf = pd.read_csv(os.path.join(S25, 'analysis', 'performance.csv'))
    perf = perf[(perf.version == 'budget36000') & (perf.metric == 'matched_macro_spearman')
                & (perf.min_stratum_n == 30) & (perf.threshold_role == 'primary')
                & perf.defined.astype(bool)]
    piv = perf.pivot_table(index=['scenario', 'seed'], columns='model', values='value')

    rows = []
    for i, sc in enumerate(SCEN, start=1):
        sub = piv.loc[sc]
        diffs = (sub['full'] - sub['base']).to_numpy()
        k = int((diffs > 0).sum())
        rows.append(dict(interval_id='P%d' % i, scenario=sc, comparison='full-base',
                         positive=int(k), n=len(diffs),
                         p_raw=binom_two_sided(k, len(diffs)),
                         diffs=';'.join('%.4f' % d for d in diffs)))

    strong = pd.read_csv(os.path.join(STRONG, 'analysis', 'performance_per_job.csv'))
    strong = strong[(strong.metric == 'matched_macro_spearman') & (strong.min_stratum_n == 30)
                    & (strong.threshold_role == 'primary') & strong.value.notna()]
    ohe = strong[(strong.model == 'seq_ohe_ridge') & (strong.analysis_role == 'main')].set_index('context')['value']
    for j, sc in enumerate(SCEN[1:], start=8):
        sub = piv.loc[sc]
        k = 0
        ds = []
        for seed in SEEDS:
            d = float(sub.loc[seed, 'full']) - float(ohe.loc[sc])
            ds.append(d)
            k += d > 0
        rows.append(dict(interval_id='P%d' % j, scenario=sc, comparison='full-OHE',
                         positive=int(k), n=len(ds),
                         p_raw=binom_two_sided(k, len(ds)),
                         diffs=';'.join('%.4f' % d for d in ds)))

    df = pd.DataFrame(rows)
    # Holm
    order = df.sort_values('p_raw').index.tolist()
    m = len(df)
    adj = {}
    prev = 0.0
    for rank, idx in enumerate(order, start=1):
        val = min(1.0, df.loc[idx, 'p_raw'] * (m - rank + 1))
        prev = max(prev, val)
        adj[idx] = prev
    df['p_holm'] = [adj[i] for i in df.index]
    df.to_csv(os.path.join(out_dir, 'sign_consistency.csv'), index=False, encoding='utf-8-sig')

    lines = ['# 主集合符号一致性与多重性（描述性）\n',
             'n=5 个模型种子时，双侧精确二项检验的最小 p 为 0.0625，因此无法达到 0.05；本表用于透明报告方向一致性，不替代区间。\n',
             '| ID | 场景 | 对比 | 正向/总数 | p_raw | p_Holm | 逐种子差 |',
             '| --- | --- | --- | ---: | ---: | ---: | --- |']
    for _, r in df.iterrows():
        lines.append('| %s | %s | %s | %d/%d | %.4f | %.4f | %s |' % (
            r.interval_id, r.scenario, r.comparison, r.positive, r.n, r.p_raw, r.p_holm, r.diffs))
    with io.open(os.path.join(out_dir, 'sign_consistency.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('SIGN_OK', out_dir, 'min_p=%.4f' % df.p_raw.min(), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
