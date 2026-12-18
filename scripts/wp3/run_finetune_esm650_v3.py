# -*- coding: utf-8 -*-
"""WP3 v3：更大预算的部分微调（最后 8 层 + 回归头）。

与 v1/v2 的差别（仅基于验证集设计）：解冻 8 层、20k 训练子集、3 epochs、
池化特征固定 z-score、head lr 1e-3、层 lr 2e-5、余弦退火、梯度裁剪 1.0。
验证集选 epoch，测试仅一次。上下文由 WP3_CONTEXTS 指定（默认 random_reference）。
"""
from __future__ import annotations

import io
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
ASSET = r'D:\gfp_release_metadata\gfp_strong_sequence_resources_v2\assets\esm2_t33_650M_UR50D'
CONTEXTS = tuple(x for x in os.environ.get('WP3_CONTEXTS', 'random_reference').split(',') if x)
SEED = 42
SUBSET = 20000
EPOCHS = 3
BATCH = 8
MAXLEN = 250
N_LAYERS = 8


def matched_macro(meta, y, p):
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else float('nan'), len(vals)


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_v3', stamp)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda')

    print('loading model/tokenizer...', flush=True)
    tok = AutoTokenizer.from_pretrained(ASSET, local_files_only=True, use_fast=False)
    model = AutoModelForMaskedLM.from_pretrained(ASSET, local_files_only=True, use_safetensors=True,
                                                 torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for layer in model.esm.encoder.layer[-N_LAYERS:]:
        for p in layer.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    head = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    print('trainable tensors:', len(trainable), flush=True)

    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count',
                                   'brightness_percentile', 'mutant_sequence'],
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')

    def encode(seqs):
        return {k: v.to(device) for k, v in tok(seqs, return_tensors='pt', padding=True,
                                                truncation=True, max_length=MAXLEN).items()}

    def pooled(enc):
        h = model.esm(**enc).last_hidden_state
        m = enc['attention_mask'].clone()
        m[:, 0] = 0
        m[torch.arange(m.size(0)), m.sum(1).long() - 1] = 0
        return (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)

    for context in CONTEXTS:
        split = pd.read_csv(os.path.join(S25, 'contexts', context, 'seed_42', 'split_assignments.csv.gz'),
                            dtype={'record_id': str, 'protein_background': str, 'mutation_count': int, 'role': str},
                            keep_default_na=False)
        roles = {r: split.loc[split.role.eq(r)].reset_index(drop=True) for r in ('train', 'validation', 'test')}
        if len(roles['train']) > SUBSET:
            rng = np.random.default_rng(SEED)
            sel = rng.choice(len(roles['train']), SUBSET, replace=False)
            roles['train'] = roles['train'].iloc[np.sort(sel)].reset_index(drop=True)
        seqs = {r: df.loc[roles[r].record_id.tolist(), 'mutant_sequence'].tolist() for r in roles}
        y = {r: df.loc[roles[r].record_id.tolist(), 'brightness_percentile'].to_numpy(dtype=np.float32) for r in roles}

        model.eval()
        with torch.no_grad():
            stats = [pooled(encode(seqs['train'][i:i + 16])).cpu().numpy()
                     for i in range(0, min(2000, len(seqs['train'])), 16)]
        pool_tr = np.concatenate(stats)
        mu_t = torch.tensor(pool_tr.mean(0), device=device)
        sd_t = torch.tensor(pool_tr.std(0) + 1e-6, device=device)

        params = [{'params': trainable, 'lr': 2e-5}, {'params': list(head.parameters()), 'lr': 1e-3}]
        opt = torch.optim.AdamW(params, weight_decay=1e-4)
        steps_per_epoch = math.ceil(len(seqs['train']) / BATCH)
        total_steps = steps_per_epoch * EPOCHS
        warm = max(1, total_steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

        def predict(list_seqs):
            model.eval(); out = []
            with torch.no_grad():
                for i in range(0, len(list_seqs), 16):
                    z = (pooled(encode(list_seqs[i:i + 16])) - mu_t) / sd_t
                    out.append(head(z).squeeze(-1).cpu().numpy())
            return np.concatenate(out)

        best = None
        for epoch in range(EPOCHS):
            model.train()
            idx = np.random.default_rng(SEED + epoch).permutation(len(seqs['train']))
            total = 0.0; n = 0
            for s in range(0, len(idx), BATCH):
                b = idx[s:s + BATCH]
                z = (pooled(encode([seqs['train'][j] for j in b])) - mu_t) / sd_t
                yb = torch.tensor(y['train'][b], device=device)
                loss = torch.mean((head(z).squeeze(-1) - yb) ** 2)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable + list(head.parameters()), 1.0)
                opt.step(); sched.step()
                total += float(loss.detach()); n += 1
                if n % 500 == 0:
                    print('  ep%d step %d loss %.2f' % (epoch, n, total / n), flush=True)
            pv = predict(seqs['validation'])
            rmse = float(np.sqrt(np.mean((pv - y['validation']) ** 2)))
            print('%s epoch %d val_rmse %.4f' % (context, epoch, rmse), flush=True)
            if best is None or rmse < best[0]:
                best = (rmse, epoch, {k: v.detach().clone() for k, v in head.state_dict().items()},
                        [p.detach().clone() for p in trainable])
        rmse, epoch, head_sd, trainable_sd = best
        head.load_state_dict(head_sd)
        with torch.no_grad():
            for p, saved in zip(trainable, trainable_sd):
                p.copy_(saved)
        pt = predict(seqs['test'])
        meta = roles['test'][['protein_background', 'mutation_count']]
        rho, nstr = matched_macro(meta, y['test'].astype(np.float64), pt)
        rmse_test = float(np.sqrt(np.mean((pt - y['test']) ** 2)))
        pd.DataFrame([dict(context=context, best_epoch=epoch, val_rmse=rmse,
                           matched_macro_spearman=rho, n_strata=nstr, test_rmse=rmse_test)]
                     ).to_csv(os.path.join(out_dir, '%s__v3.csv' % context), index=False, encoding='utf-8-sig')
        np.save(os.path.join(out_dir, '%s__v3.npy' % context), pt.astype(np.float64))
        print('%s: rho=%.4f test_rmse=%.3f' % (context, rho, rmse_test), flush=True)
    print('WP3_V3_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
