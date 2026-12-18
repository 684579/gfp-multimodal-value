# -*- coding: utf-8 -*-
"""WP1 数据准备：拼装 GFP 650M 均值特征矩阵（只读缓存，不训练）。

输入：551+1 个 mean/GFP 缓存块（256×1280 float32）
输出（本目录 data/）：
  - gfp_650m_mean.npy    (141,139 × 1280 float32)
  - gfp_650m_hashes.npy  (141,139, <U64)
  - gfp_record_index.npz (record_id 数组 → 行号；含 141,144 行，4 条 WT 与重复序列映射到同一行)
运行：PyCharm 直接 Run（解释器 D:/ancn/CondaEnvs/LPT_py39/python.exe）。
"""
from __future__ import annotations

import hashlib
import glob
import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
FEAT = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
OUT = os.path.join(ROOT, 'data')


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    blocks = sorted(glob.glob(os.path.join(FEAT, 'mean', 'GFP', '*')))
    print('blocks:', len(blocks), flush=True)

    parts, hashes = [], []
    for i, b in enumerate(blocks):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        parts.append(z['mean'].astype(np.float32))
        hashes.append(z['sequence_sha256'])
        if (i + 1) % 100 == 0:
            print('loaded', i + 1, flush=True)
    mean = np.vstack(parts)
    hashes = np.concatenate(hashes).astype('<U64')
    del parts

    # 按哈希排好，便于查找
    order = np.argsort(hashes, kind='stable')
    mean = mean[order]
    hashes = hashes[order]

    np.save(os.path.join(OUT, 'gfp_650m_mean.npy'), mean)
    np.save(os.path.join(OUT, 'gfp_650m_hashes.npy'), hashes)
    print('mean shape', mean.shape, 'dtype', mean.dtype, flush=True)

    # record_id → row index（含 WT 与重复序列）
    df = pd.read_csv(CSV, usecols=['record_id', 'mutant_sequence'], keep_default_na=False)
    seq_hash = df['mutant_sequence'].map(lambda s: hashlib.sha256(s.encode()).hexdigest()).to_numpy(dtype='<U64')
    pos = np.searchsorted(hashes, seq_hash)
    pos_c = np.minimum(pos, len(hashes) - 1)
    present = hashes[pos_c] == seq_hash
    # 3 条非 avGFP 野生型不在特征范围（WT 不参与建模），置 -1
    row = np.where(present, pos_c, -1).astype(np.int32)
    missing = int((~present).sum())
    print('records missing from mean cache:', missing, flush=True)
    np.savez_compressed(os.path.join(OUT, 'gfp_record_index.npz'),
                        record_id=df['record_id'].to_numpy(), row=row)
    meta = dict(n_unique=int(len(hashes)), n_records=int(len(df)), n_missing=missing,
                dim=int(mean.shape[1]), source='strong_sequence_features_python/mean/GFP',
                hash='sha256(sequence)', missing_policy='row=-1 (wild-type only)')
    with io.open(os.path.join(OUT, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('WP1_DATA_OK', OUT, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
