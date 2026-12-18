# -*- coding: utf-8 -*-
"""r2 §3.5: A1/A2 模拟研究（Lemma 1、Prop 2、coverage-transfer 恢复 vs 源侧 Γ 变化）。"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
REPS = 200
S = 10
N_PER = 200
ALPHA0 = 0.0
ALPHA1 = 30.0
U_SD = 0.5


def sim(rep, spread):
    rng = np.random.default_rng(100000 + rep)
    beta = rng.uniform(0.5, 1.5, S)
    gT = rng.beta(2.0, 2.0, S) * 0.6
    # source split: gamma varies per stratum with given spread
    gS = (rng.beta(2.0, 2.0, S) * 0.6) * spread + 1e-6
    uS = rng.normal(0, U_SD, S)
    uT = rng.normal(0, U_SD, S)
    aS = ALPHA0 + ALPHA1 * gS + uS
    aT = ALPHA0 + ALPHA1 * gT + uT
    src, tgt = {}, {}
    for i in range(S):
        r = rng.normal(0, 1, N_PER)
        eps = rng.normal(0, 0.2, N_PER)
        eta = rng.normal(0, 0.2, N_PER)
        ps = aS[i] + beta[i] * r + eps
        ys = aS[i] + beta[i] * r + eta
        pt = aT[i] + beta[i] * r + eps
        yt = aT[i] + beta[i] * r + eta
        src[i] = (ps, ys)
        tgt[i] = (pt, yt)
    # (a) within-stratum Spearman invariance
    rho_before, rho_after = [], []
    for i in range(S):
        p, y = tgt[i]
        rb = np.corrcoef(pd.Series(p).rank(), pd.Series(y).rank())[0, 1]
        a = np.cov(p, y, bias=True)[0, 1] / np.var(p)
        b = np.mean(y) - a * np.mean(p)
        q = a * p + b
        ra = np.corrcoef(pd.Series(q).rank(), pd.Series(y).rank())[0, 1]
        rho_before.append(rb); rho_after.append(ra)
    rho_inv = float(np.max(np.abs(np.array(rho_before) - np.array(rho_after))))
    # (c) source-fitted per-stratum maps applied to target
    ps_all = np.concatenate([src[i][0] for i in range(S)])
    ys_all = np.concatenate([src[i][1] for i in range(S)])
    pt_all = np.concatenate([tgt[i][0] for i in range(S)])
    yt_all = np.concatenate([tgt[i][1] for i in range(S)])
    idxs = np.arange(S * N_PER)
    sid = idxs // N_PER
    p_cal = np.empty_like(pt_all)
    for i in range(S):
        m = sid == i
        a = np.cov(ps_all[m], ys_all[m], bias=True)[0, 1] / np.var(ps_all[m])
        b = np.mean(ys_all[m]) - a * np.mean(ps_all[m])
        p_cal[m] = a * pt_all[m] + b
    p_ora = np.empty_like(pt_all)
    for i in range(S):
        m = sid == i
        a = np.cov(pt_all[m], yt_all[m], bias=True)[0, 1] / np.var(pt_all[m])
        b = np.mean(yt_all[m]) - a * np.mean(pt_all[m])
        p_ora[m] = a * pt_all[m] + b
    bias_src = np.mean(np.abs(p_cal - yt_all))
    bias_ora = np.mean(np.abs(p_ora - yt_all))
    # (d) coverage-transfer from source strata
    dS = np.array([np.mean(src[i][0] - src[i][1]) for i in range(S)])
    if np.std(gS) > 1e-12:
        a1, a0 = np.polyfit(gS, dS, 1)
    else:
        a1, a0 = 0.0, float(np.mean(dS))
    dT_hat = a0 + a1 * gT
    p_ct = pt_all - dT_hat[sid]
    # screening gain at 5%
    n_sel = int(np.ceil(0.05 * S * N_PER))

    def scr(p):
        sel = np.argsort(-p, kind='stable')[:n_sel]
        return float(np.mean(yt_all[sel]) - np.mean(yt_all))
    s_raw, s_ct, s_ora = scr(pt_all), scr(p_ct), scr(p_ora)
    rec = (s_ct - s_raw) / (s_ora - s_raw) * 100 if abs(s_ora - s_raw) > 1e-9 else np.nan
    return dict(rep=rep, spread=spread, rho_inv=rho_inv,
                bias_source_cal=float(bias_src), bias_oracle=float(bias_ora),
                a1_hat=float(a1), screen_raw=s_raw, screen_transfer=s_ct, screen_oracle=s_ora,
                recovery_pct=rec)


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_simulation', stamp); os.makedirs(out, exist_ok=True)
    rows = []
    for spread in (0.0, 0.1, 0.3, 0.6):
        for rep in range(REPS):
            rows.append(sim(rep, spread))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'simulation.csv'), index=False, encoding='utf-8-sig')
    g = res.groupby('spread').agg(
        rho_inv=('rho_inv', 'max'), bias_ratio=('bias_source_cal', lambda x: float(np.mean(x / res.loc[x.index, 'bias_oracle']))),
        a1_bias=('a1_hat', lambda x: float(np.mean(np.abs(x - ALPHA1)))),
        recovery_mean=('recovery_pct', 'mean'), recovery_sd=('recovery_pct', 'std'))
    g.to_csv(os.path.join(out, 'simulation_summary.csv'), encoding='utf-8-sig')
    print(g.to_string(), flush=True)
    print('SIMULATION_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
