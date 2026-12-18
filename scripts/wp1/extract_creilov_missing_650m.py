# -*- coding: utf-8 -*-
"""补全 CreiLOV expanded_all 训练/验证缺失的 650M 均值特征。

复用冻结的 feature_inference.ESM650Extractor（同一模型/层/池化），只提取 5,106 缓存之外
且属于 burden_expanded_all 训练/验证集的唯一序列。输出与缓存同格式的 256 行块。
运行：PyCharm 直接 Run（解释器 D:/ancn/CondaEnvs/LPT_py39/python.exe）。
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
FEATURES = r'D:\gfp_release_metadata\gfp_strong_sequence_features'
PREP = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19_external_prepare_python'
MEAN_CACHE = r'D:\proproject\scripts\gfp_modality_experiments\results\strong_sequence_features_python\mean\CreiLOV'
if FEATURES not in sys.path:
    sys.path.insert(0, FEATURES)


def main() -> int:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'data_creilov_extra', stamp)
    os.makedirs(out_dir, exist_ok=True)

    pop = pd.read_csv(os.path.join(PREP, 'model_population.csv.gz'),
                      usecols=['record_id', 'mutant_sequence']).set_index('record_id')
    splits = pd.read_csv(os.path.join(PREP, 'split_assignments.csv.gz'), usecols=['record_id', 'burden_expanded_all'])
    ids = splits.loc[splits.burden_expanded_all.isin(['train', 'validation']), 'record_id'].tolist()
    seqs = pop.loc[ids, 'mutant_sequence'].tolist()
    print('expanded_all train/val records:', len(ids), flush=True)

    cached = set()
    for b in sorted(glob.glob(os.path.join(MEAN_CACHE, '*'))):
        z = np.load(os.path.join(b, 'data.npz'), allow_pickle=True)
        cached.update(z['sequence_sha256'].tolist())
    print('cached sequences:', len(cached), flush=True)

    todo, seen = [], set()
    for s in seqs:
        h = hashlib.sha256(s.encode()).hexdigest()
        if h in cached or h in seen:
            continue
        seen.add(h)
        todo.append((h, s))
    print('missing unique sequences:', len(todo), flush=True)
    with io.open(os.path.join(out_dir, 'missing_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(records=len(ids), missing=len(todo), cached=len(cached)), f, ensure_ascii=False)

    from feature_inference import ESM650Extractor

    runtime = os.path.join(out_dir, 'runtime')
    if os.path.exists(runtime):
        import shutil
        shutil.rmtree(runtime)
    extractor = ESM650Extractor(runtime)
    block = 256
    done = 0
    for start in range(0, len(todo), block):
        chunk = todo[start:start + block]
        mean = extractor.mean([s for _, s in chunk])
        hashes = np.asarray([h for h, _ in chunk], dtype='<U64')
        bdir = os.path.join(out_dir, 'mean_extra', str(start).zfill(9))
        os.makedirs(bdir, exist_ok=True)
        np.savez_compressed(os.path.join(bdir, 'data.npz'), mean=mean.astype(np.float32), sequence_sha256=hashes)
        done += len(chunk)
        print('extracted %d/%d' % (done, len(todo)), flush=True)
    extractor.close()
    print('CREILOV_EXTRA_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
