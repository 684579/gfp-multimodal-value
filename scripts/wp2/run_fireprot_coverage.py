# -*- coding: utf-8 -*-
"""FireProtDB 覆盖检查：12 个 ProteinGym 体系的蛋白。"""
from __future__ import annotations

import json
import os
import subprocess
from urllib.parse import quote

import numpy as np
import pandas as pd

CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
BASE = 'https://loschmidt.chemi.muni.cz/fireprotdb/api'
OUT = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
NAMES = ['Beta-lactamase TEM', 'Dihydrofolate reductase', 'amidase',
         'phosphatase and tensin homolog', 'GTPase HRas', 'thiamin pyrophosphokinase',
         'vitamin K epoxide reductase', 'D-amino acid oxidase', 'GCN4', 'antitoxin']


def curl(url):
    r = subprocess.run([CURL, '-L', '-s', '--max-time', '900', '-A', UA, url], capture_output=True)
    return r.stdout.decode('utf-8', errors='replace')


def jsonl(url):
    return [json.loads(l) for l in curl(url).splitlines() if l.strip()]


def q(s):
    return quote(json.dumps(s, separators=(',', ':')))


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in NAMES:
        seq_ids = set()
        for e in jsonl('%s/search?query=%s&format=jsonl&limit=100000' % (BASE, q({'fulltext': name}))):
            if e.get('sequence'):
                seq_ids.add(e['sequence']['id'])
        sites = {}
        for sid in seq_ids:
            tree = {'tree': {'operator': 'AND', 'children': [
                {'variable': 'SOURCE_SEQUENCE_ID', 'operator': 'EQUAL_TO', 'value': sid},
                {'variable': 'MUTATED_POSITION', 'operator': 'IS_EMPTY', 'value': False}]}}
            for e in jsonl('%s/search?query=%s&format=jsonl' % (BASE, q(tree))):
                m = e.get('mutant')
                if not m or len(m.get('substitutions', [])) != 1:
                    continue
                ddgs = [x['numValue'] for x in m['experiment']['measurements']
                        if x['type'] == 'DDG' and x.get('numValue') is not None]
                if not ddgs:
                    continue
                sub = m['substitutions'][0]
                sites[(sub['position'], sub['sourceAa'])] = float(np.median(ddgs))
        print('%-32s seqs %3d  ddG sites %4d' % (name, len(seq_ids), len(sites)), flush=True)
    print('COVERAGE_CHECK_OK', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
