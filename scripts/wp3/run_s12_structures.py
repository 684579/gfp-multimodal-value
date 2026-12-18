# -*- coding: utf-8 -*-
"""12 体系 S：从 AlphaFold DB 下载结构 → 同款 17 列 S → {B,650M,B+650M,650M+S} Ridge。

T（ddG）对这些体系不可得，配置为 4 组（不含 T）。随机划分 3 seeds。
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
WP1 = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1'
sys.path.insert(0, WP1)
sys.path.insert(0, ROOT)
from run_gfp_s17_samebuilder import chain_data, build_variant, S_COLUMNS  # noqa: E402
from run_breadth_8systems import b_features, parse_mut, fit_ridge, metrics  # noqa: E402

DMS_DIR = r'D:\gfp_release_metadata\nonfluo_external\raw\DMS_ProteinGym_substitutions'
META = r'D:\proproject\paper2_budget\data\external_raw\DMS_substitutions.csv'
ESM = os.environ.get('ESM_PATH', r'D:\proproject\esm650')
OUT = os.path.join(ROOT, 'output_s12')
AF_DIR = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
SYSTEMS = ['AMIE_PSEAE_Wrenbeck_2017', 'BLAT_ECOLX_Stiffler_2015', 'DYR_ECOLI_Thompson_2019',
           'PTEN_HUMAN_Mighell_2018', 'RASH_HUMAN_Bandaru_2017', 'TPK1_HUMAN_Weile_2017',
           'VKOR1_HUMAN_Chiasson_2020_activity', 'OXDA_RHOTO_Vanella_2023_activity',
           'F7YBW8_MESOW_Aakre_2015', 'GCN4_YEAST_Staller_2018',
           'BLAT_ECOLX_Firnberg_2014', 'DYR_ECOLI_Nguyen_2023']


def af_pdb(uniprot):
    os.makedirs(AF_DIR, exist_ok=True)
    path = os.path.join(AF_DIR, uniprot + '.pdb')
    if os.path.exists(path) and os.path.getsize(path) > 5000:
        return path
    import subprocess
    CURL = 'C:\\Windows\\System32\\curl.exe'
    UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'

    def curl_json(url):
        r = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA, url], capture_output=True)
        if r.returncode != 0 or not r.stdout.strip():
            print('  CURL_FAIL', r.returncode, r.stderr.decode(errors='replace')[:120], flush=True)
            return None
        try:
            return json.loads(r.stdout.decode())
        except Exception as e:
            print('  JSON_FAIL', str(e)[:80], r.stdout[:80], flush=True)
            return None

    acc = uniprot
    api = 'https://alphafold.ebi.ac.uk/api/prediction/%s' % acc
    data = curl_json(api)
    if data is None:
        return None
    if isinstance(data, dict) and 'error' in data:
        d2 = curl_json('https://rest.uniprot.org/uniprotkb/%s.json' % uniprot)
        if isinstance(d2, dict) and 'primaryAccession' in d2:
            acc = d2['primaryAccession']
        elif isinstance(d2, list) and d2 and 'primaryAccession' in d2[0]:
            acc = d2[0]['primaryAccession']
        data = curl_json('https://alphafold.ebi.ac.uk/api/prediction/%s' % acc)
        if data is None:
            return None
    if isinstance(data, dict) and 'error' in data:
        print('  AF_API_ERROR', uniprot, data.get('error'), flush=True)
        return None
    entry = data[0] if isinstance(data, list) and data else data
    ver = entry['latestVersion']
    url = 'https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v%d.pdb' % (acc, ver)
    subprocess.run([CURL, '-L', '-s', '--max-time', '600', '-A', UA, '-o', path, url], capture_output=True)
    return path if (os.path.exists(path) and os.path.getsize(path) > 5000) else None


def embed(seqs, tok, model, device, batch=8):
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(device)
            h = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy().astype(np.float32))
    return np.vstack(out)


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(OUT, stamp); os.makedirs(out, exist_ok=True)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid in SYSTEMS:
        uniprot = str(meta.loc[sysid, 'UniProt_ID'])
        wt = str(meta.loc[sysid, 'target_seq'])
        pdb = af_pdb(uniprot)
        if pdb is None:
            print(sysid, 'NO_AF2', flush=True); continue
        try:
            values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        except Exception as e:
            print(sysid, 'STRUCT_FAIL', str(e)[:120], flush=True); continue
        path = os.path.join(DMS_DIR, sysid + '.csv')
        df = pd.read_csv(path)[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        df['k'] = df.muts.map(len)
        # S17
        cache = {}
        s_rows = []
        n_missing = 0
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            if positions not in cache:
                nums, mapped = build_variant(values, ca_full, wt_to_pdb, list(positions))
                cache[positions] = nums
            nums = cache[positions]
            if nums is None:
                n_missing += 1
                s_rows.append([np.nan] * 17)
            else:
                s_rows.append(nums)
        S = np.array(s_rows, dtype=np.float64)
        # 650M embeddings (cache to npz)
        os.makedirs(EMB_DIR, exist_ok=True)
        cache_path = os.path.join(EMB_DIR, sysid + '.npz')
        if os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=True)
            wt_emb, mut_emb = z['wt'], z['mut']
        else:
            seqs = [wt] + df.mutated_sequence.tolist()
            emb = embed(seqs, tok, model, dev)
            wt_emb, mut_emb = emb[0], emb[1:]
            np.savez_compressed(cache_path, wt=wt_emb, mut=mut_emb)
        q = mut_emb - wt_emb
        b = np.array([b_features(m, len(wt)) for m in df.muts], dtype=np.float32)
        y = pd.Series(df.DMS_score.to_numpy(float)).rank(pct=True).to_numpy() * 100
        base = {'B': b, '650M': q, 'B+650M': np.hstack([b, q]), '650M+S': np.hstack([q, S])}
        for seed in [42, 123, 2024]:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(df))
            n_tr, n_va = int(0.7 * len(df)), int(0.15 * len(df))
            tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
            for cfg, x in base.items():
                xc = x.copy()
                if np.isnan(xc).any():
                    med = np.nanmedian(xc[tr], axis=0)
                    mask = ~np.isfinite(xc)
                    if mask.any():
                        xc[mask] = np.take(med, np.where(mask)[1])
                p = fit_ridge(xc[tr], y[tr], xc[va], y[va], xc[te])
                m = metrics(y[te], p)
                m.update(system=sysid, split='random', seed=seed, config=cfg)
                rows.append(m)
        print(sysid, 'done mapped=%d/%d s_missing=%d' % (len(wt_to_pdb), wtlen, n_missing), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 's12_metrics.csv'), index=False, encoding='utf-8-sig')
    sm = res.groupby(['system', 'config'])[['rho', 'screen', 'rmse']].mean().reset_index()
    sm.to_csv(os.path.join(out, 's12_summary.csv'), index=False, encoding='utf-8-sig')
    lines = ['# 12 体系（AF2 结构 + 650M）\n', '| 体系 | ρB | ρ650M | ρB+650M | ρ650M+S |',
             '| --- | ---: | ---: | ---: | ---: |']
    for sysid in SYSTEMS:
        g = sm[sm.system.eq(sysid)]
        if g.empty:
            lines.append('| %s | — | — | — | — |' % sysid); continue
        d = {r.config: r.rho for _, r in g.iterrows()}
        lines.append('| %s | %.3f | %.3f | %.3f | %.3f |' % (sysid, d.get('B', np.nan),
                     d.get('650M', np.nan), d.get('B+650M', np.nan), d.get('650M+S', np.nan)))
    io.open(os.path.join(out, 's12_report.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('S12_OK', out)


if __name__ == '__main__':
    raise SystemExit(main())
