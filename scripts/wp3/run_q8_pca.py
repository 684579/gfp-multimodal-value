# -*- coding: utf-8 -*-
"""Q8 完整版（与 GFP 同构）：8 掩码边际标量 + 2×64 PCA（序列差嵌入 + 突变位点均值差嵌入）。
GFP 规则：8 标量（WT-context 单掩码边际聚合）+ 训练拟合 PCA 64 分量 ×2；此处 PCA 训练拟合在每 seed 训练集上。
输出：每体系 {q8_scalars(8), seq_delta(320), site_delta(320)} 缓存 npz + 每 seed 的 136 列特征。
"""
from __future__ import annotations

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = r'D:\gfp_release_metadata\gfp_external_features\assets\esm2_t6_8M_UR50D'
DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
OUT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\q8_pca'
CACHE = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\feature_cache'
PANEL = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'BLAT_ECOLX_Firnberg_2014',
         'DYR_ECOLI_Thompson_2019', 'DYR_ECOLI_Nguyen_2023', 'PTEN_HUMAN_Mighell_2018',
         'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017', 'VKOR1_HUMAN_Chiasson_2020_activity',
         'OXDA_RHOTO_Vanella_2023_activity', 'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
         'GRB2_HUMAN_Faure_2021', 'RASK_HUMAN_Weng_2022_abundance', 'YAP1_HUMAN_Araya_2012',
         'HECD1_HUMAN_Tsuboyama_2023_3DKM', 'P53_HUMAN_Giacomelli_2018_WT_Nutlin',
         'SPG1_STRSG_Olson_2014']
AA = 'ACDEFGHIKLMNPQRSTVWY'


def parse_mut(s):
    return [(p[0], int(p[1:-1]), p[-1]) for p in s.split(':')]


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).to(dev).eval()
    for sysid in PANEL:
        z = np.load(os.path.join(CACHE, sysid + '.npz'))
        n = int(z['n'])
        wt = str(meta.loc[sysid, 'target_seq'])
        # 从 DMS 文件恢复变异行（与 feature_cache 同序）
        df = pd.read_csv(os.path.join(DMS_DIR, sysid + '.csv'))[['mutant', 'mutated_sequence']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        if sysid == 'SPG1_STRSG_Olson_2014':
            df = df[df.muts.map(len).eq(1)].reset_index(drop=True)
        assert len(df) == n, (sysid, len(df), n)
        wt_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in wt], dtype=torch.long)
        seq_deltas = np.zeros((n, 320), dtype=np.float32)
        site_deltas = np.zeros((n, 320), dtype=np.float32)
        with torch.no_grad():
            hw = model(wt_ids.unsqueeze(0).to(dev)).last_hidden_state[0].cpu().numpy()
            for i in range(0, n, 16):
                chunk = df.mutated_sequence.iloc[i:i + 16].tolist()
                enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(dev)
                h = model(**enc).last_hidden_state.cpu().numpy()
                for j, s in enumerate(chunk):
                    Ls = len(s)
                    hm = h[j, 1:Ls + 1]
                    delta = hm - hw[:Ls]
                    seq_deltas[i + j] = delta.mean(0)
                    pos = [p - 1 for _, p, _ in df.muts.iloc[i + j]]
                    site_deltas[i + j] = delta[pos].mean(0)
        q8 = pd.read_csv(sorted(glob.glob(os.path.join(r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\q8_external',
                                                       sysid + '_q8_*.csv')))[-1])
        if sysid == 'SPG1_STRSG_Olson_2014':
            q8 = q8[q8.mutant.str.match(r'^[A-Z]\d+[A-Z]$')].reset_index(drop=True)
        scal = q8.drop(columns=['mutant']).to_numpy(np.float32)
        assert len(scal) == n
        np.savez_compressed(os.path.join(OUT, sysid + '_%s.npz' % stamp), scal=scal, seq=seq_deltas, site=site_deltas)
        print(sysid, 'emb done', flush=True)
    print('Q8_PCA_EMB_OK', OUT, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
