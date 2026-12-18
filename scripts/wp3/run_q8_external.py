# -*- coding: utf-8 -*-
"""Q8 外部：ESM-2 8M WT-context 单掩码边际 → 8 标量（与 GFP 官方 Q 组同公式同模型）。
官方定义（repair_gfp_masked_scalars_in_pycharm.py）：
  m(site)=logP(mt|WT_{-site}) − logP(wt|WT_{-site})；变体聚合 sum/mean/min/max/std(ddof=0)/abs_sum/pos_count/neg_count；WT 全 0。
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL_DIR = r'D:\gfp_release_metadata\gfp_external_features\assets\esm2_t6_8M_UR50D'
DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
OUT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\q8_external'
SYSTEMS = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
           'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
           'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
           'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
           'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
           'HECD1_HUMAN_Tsuboyama_2023_3DKM',
           'Q8WTC7_9CNID_Somermeyer_2022', 'Q6WV12_9MAXI_Somermeyer_2022', 'D7PM05_CLYGR_Somermeyer_2022']
COLS = ['esm_masked_sum', 'esm_masked_mean', 'esm_masked_min', 'esm_masked_max',
        'esm_masked_std', 'esm_masked_abs_sum', 'esm_masked_positive_count', 'esm_masked_negative_count']
AA = 'ACDEFGHIKLMNPQRSTVWY'


def parse_mut(s):
    out = []
    for part in s.split(':'):
        p = part.strip()
        out.append((p[0], int(p[1:-1]), p[-1]))
    return out


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR, local_files_only=True).to(dev).eval()
    mask_id = tok.mask_token_id
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA]
    for sysid in SYSTEMS:
        wt = str(meta.loc[sysid, 'target_seq'])
        ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in wt], dtype=torch.long)
        L = len(ids)
        logp = np.zeros((L, 20), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, L, 8):
                batch = []
                for p in range(start, min(start + 8, L)):
                    ids2 = ids.clone()
                    ids2[p] = mask_id
                    batch.append(ids2)
                inp = torch.stack(batch).to(dev)
                out = model(inp).logits
                for j, p in enumerate(range(start, min(start + 8, L))):
                    lp = torch.log_softmax(out[j, p, :], dim=0)
                    wt_lp = lp[ids[p]].item()
                    for a_i, a_id in enumerate(aa_ids):
                        logp[p, a_i] = lp[a_id].item() - wt_lp
        np.savez_compressed(os.path.join(OUT, sysid + '_site_marginals_%s.npz' % stamp), m=logp, wt=wt)
        # per-variant aggregation
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'), usecols=['mutant']).dropna()
        rows = []
        for s in df.mutant:
            muts = parse_mut(s)
            if not muts:
                rows.append([0.0] * 8)
                continue
            a = np.asarray([logp[p - 1, AA.index(mt)] for _, p, mt in muts], dtype=np.float64)
            rows.append([a.sum(), a.mean(), a.min(), a.max(), a.std(ddof=0),
                         np.abs(a).sum(), (a > 0).sum(), (a < 0).sum()])
        out_df = pd.DataFrame(rows, columns=COLS)
        out_df.insert(0, 'mutant', df.mutant.to_numpy())
        out_df.to_csv(os.path.join(OUT, sysid + '_q8_%s.csv' % stamp), index=False, encoding='utf-8-sig')
        print(sysid, 'Q8_OK L=%d' % L, flush=True)
    print('Q8_EXTERNAL_OK', OUT, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
