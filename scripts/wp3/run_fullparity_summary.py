# -*- coding: utf-8 -*-
"""fullparity 完成后的最终表生成器（Table S26–S28 底稿，5 seeds 双学习器）。
用法：fullparity CSV 完成后运行；输出 summary csv + 打印核心对比。"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

OUT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\output_fullparity'
SUMMARY = os.path.join(OUT, 'fullparity_summary.csv')


def main():
    f = sorted(glob.glob(os.path.join(OUT, 'fullparity_*.csv')))[-1]
    d = pd.read_csv(f)
    print('rows', len(d), 'systems', d.system.nunique())
    rnd = d[d.split == 'random']
    # 五配置
    five = rnd[rnd.config.isin(['B', '650M', 'B+650M', '650M+S', '650M+T'])]
    piv = five.pivot_table(index=['system', 'learner'], columns='config', values='rho', aggfunc='mean')
    piv['dS'] = piv['650M+S'] - piv['650M']
    piv['dT'] = piv['650M+T'] - piv['650M']
    # 8 组合全模型 vs B
    c8 = rnd[rnd.config.isin(['B', 'BQ8', 'BS', 'BT', 'BQ8S', 'BQ8T', 'BST', 'BQ8ST'])]
    piv8 = c8.pivot_table(index=['system', 'learner'], columns='config', values='rho', aggfunc='mean')
    piv8['full_minus_B'] = piv8['BQ8ST'] - piv8['B']
    # F/A/O/P
    faop = rnd[rnd.config.isin(['S_F', 'S_A', 'S_P', 'T_F', 'T_A', 'T_P'])]
    pivf = faop.pivot_table(index=['system', 'learner'], columns='config', values='rho', aggfunc='mean')
    pivf['S_FA'] = pivf['S_F'] - pivf['S_A']
    pivf['S_FP'] = pivf['S_F'] - pivf['S_P']
    pivf['T_FA'] = pivf['T_F'] - pivf['T_A']
    pivf['T_FP'] = pivf['T_F'] - pivf['T_P']
    # Shapley
    sh = d[d.split == 'shapley_B_anchored']
    pivs = sh.pivot_table(index=['system', 'learner'], columns='config', values='rho', aggfunc='mean')
    pivs.columns = ['shap_' + c for c in pivs.columns]
    merged = piv.join(piv8[['full_minus_B']]).join(pivf[['S_FA', 'S_FP', 'T_FA', 'T_FP']]).join(pivs)
    merged.to_csv(SUMMARY, encoding='utf-8-sig')
    print('=== 五配置（5 seeds 双学习器）===')
    print(merged[['dS', 'dT']].round(4).to_string())
    print()
    print('=== 汇总 ===')
    for learner in ['Ridge', 'CatBoost']:
        sub = merged.xs(learner, level='learner')
        print(learner, '| dS mean %.4f (min %.4f max %.4f) | dT mean %.4f (min %.4f max %.4f) | '
              'full-B mean %.4f | S_FA max %.4f | T_FA max %.4f | shap S mean %.4f | shap T mean %.4f' % (
                  sub.dS.mean(), sub.dS.min(), sub.dS.max(), sub.dT.mean(), sub.dT.min(), sub.dT.max(),
                  sub.full_minus_B.mean(), sub.S_FA.abs().max(), sub.T_FA.abs().max(),
                  sub.shap_S.mean(), sub.shap_T.mean()))
    print('FULLPARITY_SUMMARY_OK', SUMMARY)


if __name__ == '__main__':
    raise SystemExit(main())
