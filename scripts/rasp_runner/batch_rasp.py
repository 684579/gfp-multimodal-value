# -*- coding: utf-8 -*-
"""RaSP 批量：20 个蛋白逐个 parse → infer（一一对齐，与 CreiLOV 冒烟同管线）。"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from datetime import datetime

RUNNER = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\rasp_runner'
PY_ENV = r'D:\gfp_release_metadata\nonfluo_external\env_rasp\Scripts\python.exe'
PY_TORCH = r'D:\ancn\CondaEnvs\LPT_py39\python.exe'
AF_EXT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3\data\af2'
AF_GFP = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp1\data\af2_gfp'
CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
OUT = r'D:\gfp_release_metadata\q1_upgrade_20261031\wp2\rasp_runner\batch'

TARGETS = {
    'AMIE': ('AMIE_PSEAE', AF_EXT), 'BLAT': ('BLAT_ECOLX', AF_EXT), 'DYR': ('DYR_ECOLI', AF_EXT),
    'PTEN': ('P60484', AF_EXT), 'RASH': ('RASH_HUMAN', AF_EXT), 'TPK1': ('TPK1_HUMAN', AF_EXT),
    'VKOR1': ('VKOR1_HUMAN', AF_EXT), 'OXDA': ('OXDA_RHOTO', AF_EXT),
    'ParD3': ('F7YBW8_MESOW', AF_EXT), 'GCN4': ('GCN4_YEAST', AF_EXT),
    'GRB2': ('GRB2_HUMAN', AF_EXT), 'RASK': ('RASK_HUMAN', AF_EXT), 'YAP1': ('YAP1_HUMAN', AF_EXT),
    'HECD1': ('HECD1_HUMAN', AF_EXT),
    'Q8WTC7': ('Q8WTC7', AF_GFP), 'Q6WV12': ('Q6WV12', AF_GFP), 'D7PM05': ('D7PM05', AF_GFP),
    'avGFP': ('P42212', AF_GFP),
}
EXTRA = {'GB1': 'P19909', 'P53': 'P04637'}


def af_download(acc, dest):
    r = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA,
                        'https://alphafold.ebi.ac.uk/api/prediction/%s' % acc], capture_output=True)
    try:
        data = json.loads(r.stdout.decode())
    except Exception:
        return None
    if isinstance(data, dict) and 'error' in data:
        r2 = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA,
                             'https://rest.uniprot.org/uniprotkb/%s.json' % acc], capture_output=True)
        try:
            d2 = json.loads(r2.stdout.decode())
            acc = d2['primaryAccession']
        except Exception:
            return None
        r = subprocess.run([CURL, '-L', '-s', '--max-time', '60', '-A', UA,
                            'https://alphafold.ebi.ac.uk/api/prediction/%s' % acc], capture_output=True)
        try:
            data = json.loads(r.stdout.decode())
        except Exception:
            return None
    if isinstance(data, dict) and 'error' in data:
        return None
    entry = data[0] if isinstance(data, list) else data
    url = 'https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v%d.pdb' % (acc, entry['latestVersion'])
    subprocess.run([CURL, '-L', '-s', '--retry', '5', '--retry-all-errors', '--max-time', '600',
                    '-A', UA, '-o', dest, url], capture_output=True)
    return dest if (os.path.exists(dest) and os.path.getsize(dest) > 5000 and b'ENDMDL' in open(dest, 'rb').read()[-400:]) else None


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(OUT, exist_ok=True)
    for label, (key, d) in TARGETS.items():
        cands = sorted(glob.glob(os.path.join(d, key + '*.pdb')))
        if not cands:
            print(label, 'NO_PDB', flush=True)
            continue
        pdb = cands[0]
        d_out = os.path.join(OUT, label + '_' + stamp)
        os.makedirs(d_out, exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        r1 = subprocess.run([PY_TORCH, '-X', 'utf8', os.path.join(RUNNER, 'parse_one.py'),
                             '--pdb', pdb, '--out_dir', d_out], capture_output=True, text=True, env=env)
        npz = os.path.join(d_out, os.path.splitext(os.path.basename(pdb))[0] + '_clean_coordinate_features.npz')
        if r1.returncode != 0 or not os.path.exists(npz):
            print(label, 'PARSE_FAIL', r1.stdout[-120:], r1.stderr[-200:], flush=True)
            continue
        r2 = subprocess.run([PY_TORCH, '-X', 'utf8', os.path.join(RUNNER, 'rasp_infer.py'),
                             '--npz', npz, '--out_csv', os.path.join(d_out, label + '_rasp_ddg.csv')],
                            capture_output=True, text=True, env=env)
        ok = r2.returncode == 0 and os.path.exists(os.path.join(d_out, label + '_rasp_ddg.csv'))
        print(label, 'RASP_OK' if ok else 'RASP_FAIL', r2.stdout[-80:], r2.stderr[-150:], flush=True)
    for label, acc in EXTRA.items():
        dest = os.path.join(AF_EXT, acc + '.pdb')
        if not (os.path.exists(dest) and os.path.getsize(dest) > 5000):
            if not af_download(acc, dest):
                print(label, 'NO_AF2', flush=True)
                continue
        d_out = os.path.join(OUT, label + '_' + stamp)
        os.makedirs(d_out, exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        r1 = subprocess.run([PY_TORCH, '-X', 'utf8', os.path.join(RUNNER, 'parse_one.py'),
                             '--pdb', dest, '--out_dir', d_out], capture_output=True, text=True, env=env)
        npz = os.path.join(d_out, acc + '_clean_coordinate_features.npz')
        if r1.returncode != 0 or not os.path.exists(npz):
            print(label, 'PARSE_FAIL', r1.stdout[-120:], r1.stderr[-200:], flush=True)
            continue
        r2 = subprocess.run([PY_TORCH, '-X', 'utf8', os.path.join(RUNNER, 'rasp_infer.py'),
                             '--npz', npz, '--out_csv', os.path.join(d_out, label + '_rasp_ddg.csv')],
                            capture_output=True, text=True, env=env)
        ok = r2.returncode == 0
        print(label, 'RASP_OK' if ok else 'RASP_FAIL', r2.stdout[-80:], r2.stderr[-150:], flush=True)
    print('BATCH_RASP_DONE', OUT, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
