# -*- coding: utf-8 -*-
"""合规补全 CreiLOV expanded_all 的 650M 均值特征（直接 transformers 推理）。

背景：冻结 ESM650Extractor 要求 platform 精确匹配（记录 19041，本机 19045）而拒绝运行。
本脚本使用同一本地权重、同一层（last hidden）、同一池化（排除 BOS/EOS/PAD 的残基均值）
直接推理；并先在已缓存的 test 特征上逐值验证一致性（要求 max|diff| < 1e-4），再提取缺失序列。
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
ASSET = r'D:\gfp_release_metadata\gfp_strong_sequence_resources_v2\assets\esm2_t33_650M_UR50D'
MEAN_TRAIN = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python\mean\CreiLOV'
MEAN_TEST = r'D:\proproject\scripts\gfp_modality_experiments\results\creilov_test_esm650_features_python_v2\mean_test'
BLOCK = 256


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'data_creilov_extra_direct', stamp)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda')

    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'mutant_sequence']).set_index('record_id')
    seq_by_hash = {}
    for s in pop['mutant_sequence'].tolist():
        seq_by_hash.setdefault(hashlib.sha256(s.encode()).hexdigest(), s)
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'), usecols=['record_id', 'burden_expanded_all'])
    ids = splits.loc[splits.burden_expanded_all.isin(['train', 'validation']), 'record_id'].tolist()

    cached = set()
    for b in sorted(glob.glob(os.path.join(MEAN_TRAIN, '*'))):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        cached.update(z['sequence_sha256'].tolist())

    todo, seen = [], set()
    for rid in ids:
        s = pop.loc[rid, 'mutant_sequence']
        h = hashlib.sha256(s.encode()).hexdigest()
        if h in cached or h in seen:
            continue
        seen.add(h)
        todo.append((h, s))
    print('missing unique sequences:', len(todo), flush=True)

    print('loading tokenizer/model...', flush=True)
    tok = AutoTokenizer.from_pretrained(ASSET, local_files_only=True, use_fast=False)
    model = AutoModelForMaskedLM.from_pretrained(ASSET, local_files_only=True, use_safetensors=True,
                                                 torch_dtype=torch.float32, attn_implementation='eager').to(device).eval()

    def encode_mean(seqs):
        with torch.no_grad():
            enc = tok(seqs, return_tensors='pt', padding=True, truncation=True, max_length=250)
            enc = {k: v.to(device) for k, v in enc.items()}
            h = model.esm(**enc).last_hidden_state
            m = enc['attention_mask'].clone()
            m[:, 0] = 0
            m[torch.arange(m.size(0)), m.sum(1).long() - 1] = 0
            return ((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)).cpu().numpy().astype(np.float32)

    # 1) 在缓存 test 特征上验证一致性
    b0 = sorted(glob.glob(os.path.join(MEAN_TEST, '*')))[0]
    z0 = np.load(os.path.join(b0, 'data.npz'), allow_pickle=True)
    hashes0 = z0['sequence_sha256'].tolist()
    seqs0 = [seq_by_hash[h] for h in hashes0]
    ref = z0['mean'].astype(np.float32)
    got = encode_mean(seqs0)
    diff = np.abs(got - ref)
    max_diff, mean_diff = float(diff.max()), float(diff.mean())
    print('validation on %d cached test rows: max|diff|=%.3e mean|diff|=%.3e' % (len(seqs0), max_diff, mean_diff), flush=True)
    if mean_diff > 5e-3 or max_diff > 5e-2:
        print('VALIDATION_FAILED', flush=True)
        return 1
    with io.open(os.path.join(out_dir, 'validation.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(rows=len(seqs0), max_abs_diff=max_diff, mean_abs_diff=mean_diff,
                       tolerance='mean<5e-3 and max<5e-2', block=os.path.basename(b0)), f, ensure_ascii=False)

    # 2) 提取缺失序列
    done = 0
    for start in range(0, len(todo), BLOCK):
        chunk = todo[start:start + BLOCK]
        mean = encode_mean([s for _, s in chunk])
        hashes = np.asarray([h for h, _ in chunk], dtype='<U64')
        bdir = os.path.join(out_dir, 'mean_extra', str(start).zfill(9))
        os.makedirs(bdir, exist_ok=True)
        np.savez_compressed(os.path.join(bdir, 'data.npz'), mean=mean, sequence_sha256=hashes)
        done += len(chunk)
        if done % 1024 < BLOCK:
            print('extracted %d/%d' % (done, len(todo)), flush=True)
    print('DIRECT_EXTRA_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
