# -*- coding: utf-8 -*-
"""FireProtDB fetch v2: 正确解析 substitutions；只取单点突变；每 (pos,wt,mt) 取 ddG 中位数。"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd

CURL = 'C:\\Windows\\System32\\curl.exe'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
BASE = 'https://loschmidt.chemi.muni.cz/fireprotdb/api'
OUT = r'D:\gfp_release_metadata\nonfluo_external\raw\fireprotdb\api'
TARGETS = ['Beta-lactamase TEM', 'immunoglobulin G-binding protein G',
           'Dihydrofolate reductase', 'Cellular tumor antigen p53']


def curl(url):
    r = subprocess.run([CURL, '-L', '-s', '--max-time', '900', '-A', UA, url], capture_output=True)
    return r.stdout.decode('utf-8', errors='replace')


def jsonl(url):
    return [json.loads(l) for l in curl(url).splitlines() if l.strip()]


def q(s):
    return quote(json.dumps(s, separators=(',', ':')))


def main():
    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary = []
    for name in TARGETS:
        all_rows = []
        seq_ids = set()
        for e in jsonl('%s/search?query=%s&format=jsonl&limit=100000' % (BASE, q({'fulltext': name}))):
            if e.get('sequence'):
                seq_ids.add(e['sequence']['id'])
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
                all_rows.append(dict(position=sub['position'], source_aa=sub['sourceAa'],
                                     target_aa=sub['targetAa'], ddg=float(np.median(ddgs)), n_exp=len(ddgs)))
        if not all_rows:
            summary.append(dict(name=name, sites=0))
            print(name, 'NO DDG', flush=True)
            continue
        df = pd.DataFrame(all_rows)
        site = df.groupby(['position', 'source_aa', 'target_aa'])['ddg'].median().reset_index()
        site.to_csv(os.path.join(OUT, 'sites_%s_%s.csv' % (name.replace(' ', '_')[:20], stamp)),
                    index=False, encoding='utf-8-sig')
        summary.append(dict(name=name, sites=len(site), raw_rows=len(df)))
        print(name, 'sites', len(site), 'raw', len(df), flush=True)
    pd.DataFrame(summary).to_csv(os.path.join(OUT, 'summary_%s.csv' % stamp), index=False, encoding='utf-8-sig')
    print('FIREDB_V2_OK', OUT, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
