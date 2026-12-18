# -*- coding: utf-8 -*-
"""补齐 PTEN 与 F7YBW8（ParD3）两个体系：修复结构获取后跑四配置。"""
import json
import os
import subprocess
import sys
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
AF_DIR = os.path.join(ROOT, 'data', 'af2')
EMB_DIR = os.path.join(ROOT, 'data', 'emb650')
CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
TARGETS = ['PTEN_HUMAN_Mighell_2018', 'F7YBW8_MESOW_Aakre_2015']


def curl_json(url):
    for _ in range(3):
        r = subprocess.run([CURL, '-L', '-s', '--retry', '5', '--retry-all-errors', '--max-time', '90', '-A', UA, url],
                           capture_output=True)
        if r.returncode == 0 and r.stdout.strip():
            try:
                return json.loads(r.stdout.decode())
            except Exception:
                pass
    return None


def sanitize(path):
    ok, bad = [], 0
    for ln in open(path, errors='replace'):
        if ln.startswith(('ATOM  ', 'HETATM')) and len(ln) >= 54:
            try:
                float(ln[30:38]); float(ln[38:46]); float(ln[46:54])
                ok.append(ln)
            except Exception:
                bad += 1
                continue
        else:
            ok.append(ln)
    out = path + '.clean.pdb'
    with open(out, 'w') as f:
        f.writelines(ok)
    return out, bad


def _complete(path):
    return os.path.exists(path) and os.path.getsize(path) > 5000 and \
        b'ENDMDL' in open(path, 'rb').read()[-400:]


def dl(url, path):
    for _ in range(3):
        subprocess.run([CURL, '-L', '-s', '--retry', '5', '--retry-all-errors', '--max-time', '600',
                        '-A', UA, '-o', path, url], capture_output=True)
        if _complete(path):
            return True
        subprocess.run(['powershell.exe', '-NoProfile', '-Command',
                        "Invoke-WebRequest -Uri '%s' -OutFile '%s' -UseBasicParsing -TimeoutSec 300" % (url, path)],
                       capture_output=True)
        if _complete(path):
            return True
    return False


def get_pdb(uniprot):
    os.makedirs(AF_DIR, exist_ok=True)
    path = os.path.join(AF_DIR, uniprot + '.pdb')
    data = curl_json('https://alphafold.ebi.ac.uk/api/prediction/%s' % uniprot)
    if data is None:
        return None
    if isinstance(data, dict) and 'error' in data:
        d2 = curl_json('https://rest.uniprot.org/uniprotkb/%s.json' % uniprot)
        acc = uniprot
        if isinstance(d2, dict) and 'primaryAccession' in d2:
            acc = d2['primaryAccession']
        data = curl_json('https://alphafold.ebi.ac.uk/api/prediction/%s' % acc)
        if data is None:
            return None
        uniprot = acc
    if isinstance(data, dict) and 'error' in data:
        return None
    entry = data[0] if isinstance(data, list) and data else data
    vers = [entry['latestVersion']] + [v for v in entry.get('allVersions', []) if v != entry['latestVersion']][::-1]
    for ver in vers:
        url = 'https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v%d.pdb' % (uniprot, ver)
        if dl(url, path):
            try:
                return sanitize(path)[0]
            except Exception:
                continue
    return None


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(ROOT, 'output_s12', '20261126_205800', 'fix_%s.csv' % stamp)
    meta = pd.read_csv(META).set_index('DMS_id')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    model = AutoModel.from_pretrained(ESM, local_files_only=True).to(dev).eval()
    rows = []
    for sysid in TARGETS:
        uniprot = str(meta.loc[sysid, 'UniProt_ID'])
        wt = str(meta.loc[sysid, 'target_seq'])
        pdb = get_pdb(uniprot)
        if pdb is None:
            print(sysid, 'STILL_NO_STRUCTURE', flush=True)
            continue
        try:
            values, ca_full, wt_to_pdb, wtlen = chain_data(pdb, wt)
        except Exception as e:
            print(sysid, 'PARSE_FAIL', str(e)[:120], flush=True)
            continue
        path = os.path.join(DMS_DIR, sysid + '.csv')
        df = pd.read_csv(path)[['mutant', 'mutated_sequence', 'DMS_score']].dropna()
        df['muts'] = df.mutant.map(parse_mut)
        df = df[df.muts.notna()].reset_index(drop=True)
        df = df[df.mutated_sequence.str.len().eq(len(wt))].reset_index(drop=True)
        cache = {}
        s_rows = []
        for m in df.muts:
            positions = tuple(sorted(t[1] for t in m))
            if positions not in cache:
                cache[positions] = build_variant(values, ca_full, wt_to_pdb, list(positions))[0]
            s_rows.append(cache[positions] if cache[positions] is not None else [np.nan] * 17)
        S = np.array(s_rows, dtype=np.float64)
        os.makedirs(EMB_DIR, exist_ok=True)
        cp = os.path.join(EMB_DIR, sysid + '.npz')
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True)
            wt_emb, mut_emb = z['wt'], z['mut']
        else:
            seqs = [wt] + df.mutated_sequence.tolist()
            out_e = []
            with torch.no_grad():
                for i in range(0, len(seqs), 8):
                    chunk = seqs[i:i + 8]
                    enc = tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(dev)
                    h = model(**enc).last_hidden_state
                    mask = enc['attention_mask'].unsqueeze(-1).float()
                    out_e.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy().astype(np.float32))
            emb = np.vstack(out_e)
            wt_emb, mut_emb = emb[0], emb[1:]
            np.savez_compressed(cp, wt=wt_emb, mut=mut_emb)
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
        print(sysid, 'done mapped=%d/%d' % (len(wt_to_pdb), wtlen), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False, encoding='utf-8-sig')
    print('FIX2_OK', out, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
