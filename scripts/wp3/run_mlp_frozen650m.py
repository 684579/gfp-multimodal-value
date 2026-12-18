# -*- coding: utf-8 -*-
"""诊断/补充基线：冻结 650M 均值特征 + MLP 回归头（random 与 k3 上下文）。

目的：区分"650M 特征本身不可用"与"部分微调调参失败"。
只读缓存特征与冻结划分；输出 wp3/output_mlp/<时间戳>/。
"""
from __future__ import annotations

import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(ROOT), 'wp1', 'data')
S25 = r'D:\proproject\scripts\gfp_modality_experiments\results\stage25_main_test_release_36000_python'
CSV = r'D:\proproject\scripts\gfp_modality_experiments\results\stage19b_gfp_q_repair_python\gfp_model_ready_corrected_q.csv.gz'
CONTEXTS = ('random_reference', 'burden_train_le_3')
SEED = 42
SUBSET = 10000


def matched_macro(meta, y, p):
    vals = []
    key = meta['protein_background'].astype(str) + '|' + meta['mutation_count'].astype(int).astype(str)
    for _, idx in meta.groupby(key).groups.items():
        if len(idx) < 30 or np.std(y[idx]) == 0 or np.std(p[idx]) == 0:
            continue
        vals.append(float(np.corrcoef(pd.Series(p[idx]).rank(), pd.Series(y[idx]).rank())[0, 1]))
    return float(np.mean(vals)) if vals else float('nan'), len(vals)


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(ROOT, 'output_mlp', stamp)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = pd.read_csv(CSV, usecols=['record_id', 'protein_background', 'mutation_count', 'brightness_percentile'],
                     na_values=[''], keep_default_na=False, low_memory=False).set_index('record_id')
    mean = np.load(os.path.join(DATA, 'gfp_650m_mean.npy'), mmap_mode='r')
    idx = np.load(os.path.join(DATA, 'gfp_record_index.npz'), allow_pickle=True)
    row_of = dict(zip(idx['record_id'].tolist(), idx['row'].tolist()))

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
        ids = {r: roles[r].record_id.tolist() for r in roles}
        X = {r: np.asarray(mean[np.array([row_of[i] for i in ids[r]])], dtype=np.float32) for r in roles}
        y = {r: df.loc[ids[r], 'brightness_percentile'].to_numpy(dtype=np.float32) for r in roles}
        mu = X['train'].mean(0); sd = X['train'].std(0) + 1e-9
        for r in roles:
            X[r] = (X[r] - mu) / sd

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))
            def forward(self, x):
                return self.net(x).squeeze(-1)

        model = MLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt = torch.tensor(X['train'], device=device)
        yt = torch.tensor(y['train'], device=device)
        Xv = torch.tensor(X['validation'], device=device)
        yv = y['validation']
        best = None
        for epoch in range(30):
            model.train()
            perm = torch.randperm(len(Xt), device=device)
            for s in range(0, len(Xt), 256):
                b = perm[s:s + 256]
                loss = torch.mean((model(Xt[b]) - yt[b]) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(Xv).cpu().numpy()
            rmse = float(np.sqrt(np.mean((pv - yv) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[2]); model.eval()
        with torch.no_grad():
            Xs = torch.tensor(X['test'], device=device)
            pt = model(Xs).cpu().numpy()
        rho, nstr = matched_macro(roles['test'][['protein_background', 'mutation_count']], y['test'].astype(np.float64), pt)
        rmse_test = float(np.sqrt(np.mean((pt - y['test']) ** 2)))
        rows.append(dict(context=context, best_epoch=best[1], val_rmse=best[0],
                         matched_macro_spearman=rho, n_strata=nstr, test_rmse=rmse_test))
        np.save(os.path.join(out_dir, '%s__mlp.npy' % context), pt.astype(np.float64))
        print('%s: rho=%.4f test_rmse=%.3f (epoch %d)' % (context, rho, rmse_test, best[1]), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'wp3_mlp_results.csv'), index=False, encoding='utf-8-sig')
    print('MLP_OK', out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
