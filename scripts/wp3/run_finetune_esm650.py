# -*- coding: utf-8 -*-
"""WP3：ESM-2 650M 部分微调（last block + 回归头）在 GFP 两个上下文上的基线。

预注册见 ../03_预注册_微调pLM基线.md。只读冻结划分与目标。
运行：PyCharm 直接 Run（解释器 D:/ancn/CondaEnvs/LPT_py39/python.exe）。
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
ASSET = r'D:\gfp_release_metadata\gfp_strong_sequence_resources_v2\assets\esm2_t33_650M_UR50D'
CONTEXTS = ('random_reference', 'burden_train_le_3')
SEED = 42
SUBSET = 10000
EPOCHS = 2
BATCH = 8
MAXLEN = 250


def matched_macro(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> tuple:
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        r = float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1])
        if np.isfinite(r):
            vals.append(r)
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output', stamp)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda')

    print('loading tokenizer/model...', flush=True)
    tok = AutoTokenizer.from_pretrained(ASSET, local_files_only=True, use_fast=False)
    model = AutoModelForMaskedLM.from_pretrained(ASSET, local_files_only=True, use_safetensors=True,
                                                 torch_dtype=torch.float32)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    last = model.esm.encoder.layer[-1]
    for p in last.parameters():
        p.requires_grad_(True)
    head = nn.Linear(1280, 1).to(device)

    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile', 'mutant_sequence'],
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')

    rows = []
    for context in CONTEXTS:
        split = pd.read_csv(os.path.join(S25, 'contexts', context, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        if len(roles['train']) > SUBSET:
            rng = np.random.default_rng(SEED)
            sel = rng.choice(len(roles['train']), SUBSET, replace=False)
            roles['train'] = roles['train'].iloc[np.sort(sel)].reset_index(drop=True)
        def batch(role):
            ids = roles[role].record_id.tolist()
            seqs = df.loc[ids, 'mutant_sequence'].tolist()
            y = df.loc[ids, 'brightness_percentile'].to_numpy(dtype=np.float32)
            return seqs, y, roles[role][['protein_background', 'mutation_count']].reset_index(drop=True)
        tr_seq, tr_y, _ = batch('train')
        va_seq, va_y, _ = batch('validation')
        te_seq, te_y, te_meta = batch('test')
        print('%s: train %d val %d test %d' % (context, len(tr_seq), len(va_seq), len(te_seq)), flush=True)

        params = [{'params': last.parameters(), 'lr': 1e-5},
                  {'params': head.parameters(), 'lr': 1e-4}]
        opt = AdamW(params, weight_decay=0.0)

        def predict(seqs):
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(seqs), 16):
                    enc = tok(seqs[i:i + 16], return_tensors='pt', padding=True, truncation=True, max_length=MAXLEN)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    h = model.esm(**enc).last_hidden_state
                    m = enc['attention_mask'].clone()
                    m[:, 0] = 0
                    m[torch.arange(m.size(0)), m.sum(1).long() - 1] = 0
                    pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
                    out.append(head(pooled).squeeze(-1).cpu().numpy())
            return np.concatenate(out)

        best = None
        for epoch in range(EPOCHS):
            model.train()
            idx = np.random.default_rng(SEED + epoch).permutation(len(tr_seq))
            total = 0.0
            for s in range(0, len(idx), BATCH):
                b = idx[s:s + BATCH]
                enc = tok([tr_seq[j] for j in b], return_tensors='pt', padding=True, truncation=True, max_length=MAXLEN)
                enc = {k: v.to(device) for k, v in enc.items()}
                y = torch.tensor(tr_y[b], device=device)
                h = model.esm(**enc).last_hidden_state
                m = enc['attention_mask'].clone()
                m[:, 0] = 0
                m[torch.arange(m.size(0)), m.sum(1).long() - 1] = 0
                pooled = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
                pred = head(pooled).squeeze(-1)
                loss = torch.mean((pred - y) ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                total += float(loss.detach())
                if (s // BATCH) % 200 == 0:
                    print('  epoch %d step %d loss %.4f' % (epoch, s // BATCH, total / ((s // BATCH) + 1)), flush=True)
            pv = predict(va_seq)
            rmse = float(np.sqrt(np.mean((pv - va_y) ** 2)))
            print('%s epoch %d val_rmse %.4f' % (context, epoch, rmse), flush=True)
            if best is None or rmse < best[0]:
                best = (rmse, epoch)
        pt = predict(te_seq)
        rho, nstr = matched_macro(te_meta, te_y.astype(np.float64), pt)
        rmse_test = float(np.sqrt(np.mean((pt - te_y) ** 2)))
        rows.append(dict(context=context, best_epoch=best[1], val_rmse=best[0],
                         matched_macro_spearman=rho, n_strata=nstr, test_rmse=rmse_test))
        np.save(os.path.join(out_dir, '%s__finetuned.npy' % context), pt.astype(np.float64))
        print('%s: rho=%.4f test_rmse=%.3f' % (context, rho, rmse_test), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'wp3_finetune_results.csv'), index=False, encoding='utf-8-sig')
    lines = ['# WP3：ESM-2 650M 部分微调基线\n', '生成：%s；10k 子集、2 epochs、last block+head。\n' % stamp,
             '| 上下文 | best epoch | val RMSE | matched macro Spearman | test RMSE |',
             '| --- | ---: | ---: | ---: | ---: |']
    for _, r in res.iterrows():
        lines.append('| %s | %d | %.3f | %.4f | %.3f |' % (
            r.context, r.best_epoch, r.val_rmse, r.matched_macro_spearman, r.test_rmse))
    with io.open(os.path.join(out_dir, 'wp3_finetune.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WP3_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
