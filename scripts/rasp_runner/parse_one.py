# -*- coding: utf-8 -*-
"""parse_one.py：AF2 PDB → cleaned → coordinate_features.npz（RaSP 解析管线，OpenMM 加氢）。"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

RUNNER = os.path.dirname(os.path.abspath(__file__))
PY = r'D:\gfp_release_metadata\nonfluo_external\env_rasp\Scripts\python.exe'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdb', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.pdb))[0]
    clean = os.path.join(args.out_dir, base + '_clean.pdb')
    r1 = subprocess.run([PY, os.path.join(RUNNER, 'clean_pdb.py'),
                         '--pdb_file_in', args.pdb, '--out_dir', args.out_dir],
                        capture_output=True, text=True)
    if r1.returncode != 0 or not os.path.exists(clean):
        print('CLEAN_FAIL', r1.returncode, r1.stdout[-200:], r1.stderr[-400:], flush=True)
        return 1
    r2 = subprocess.run([PY, os.path.join(RUNNER, 'extract_environments.py'),
                         '--pdb_in', clean, '--out_dir', args.out_dir],
                        capture_output=True, text=True)
    print('EXTRACT', r2.returncode, r2.stdout[-200:], r2.stderr[-300:], flush=True)
    feat = os.path.join(args.out_dir, base + '_clean_coordinate_features.npz')
    print('PARSE_OK' if os.path.exists(feat) else 'PARSE_MISSING', feat, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
