# -*- coding: utf-8 -*-
"""扩展 4 个体系（共 12 个）：复用 8 体系脚本的函数，ESM-2 650M。"""
import io
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from run_breadth_8systems import (DMS_DIR, META, SYSTEMS, embed, parse_mut, b_features,
                                  fit_ridge, metrics, spearman)

EXTRA = ['BLAT_ECOLX_Firnberg_2014', 'DYR_ECOLI_Nguyen_2023',
         'VKOR1_HUMAN_Chiasson_2020_activity', 'OXDA_RHOTO_Vanella_2023_activity']
ESM = os.environ.get('ESM_PATH', r'D:\proproject\esm2')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output_breadth_extra')
from transformers import AutoModel, AutoTokenizer
import torch


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(OUT, stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid in EXTRA:
        path = os.path.join(DMS_DIR, sysid + '.csv')
        if not os.path.exists(path):
            print('missing', sysid); continue
        wt = str(meta.loc[sysid, 'target_seq'])
        df = pd.read_csv(path)[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        print(sysid, 'n', len(df), flush=True)
        if len(df) < 500:
            continue
        seqs = [wt] + df.mutated_sequence.tolist()
        emb = embed(seqs, tok, model, dev)
        q = emb[1:] - emb[0]
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        base = {'B': b, 'BQ': np.hstack([b, q])}
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            for cfg, x in base.items():
                p = fit_ridge(x[tr], y[tr], x[va], y[va], x[te])
                m = metrics(y[te], p)
                m.update(system=sysid, split='random', seed=seed, config=cfg)
                rows.append(m)
        print(sysid, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'extra_metrics.csv'), index=False, encoding='utf-8-sig')
    sm = []
    for sysid in res.system.unique():
        for cfg in ['B', 'BQ']:
            s = res[(res.system == sysid) & (res.config == cfg)]
            sm.append(dict(system=sysid, config=cfg, rho=s.rho.mean(), screen=s.screen.mean(), rmse=s.rmse.mean()))
    pd.DataFrame(sm).to_csv(os.path.join(out, 'extra_summary.csv'), index=False, encoding='utf-8-sig')
    print(sm)
    print('EXTRA_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
