# -*- coding: utf-8 -*-
"""补跑 ParD3 与 P53 两个缺失体系的五配置。"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\gfp_release_metadata\q1_upgrade_20261031\wp3')
from run_tprime_five import PANEL  # noqa: E402

# temporarily restrict PANEL then call main
import run_tprime_five as rtf

rtf.PANEL = {'F7YBW8_MESOW_Aakre_2015': ('ParD3', False),
             'P53_HUMAN_Giacomelli_2018_WT_Nutlin': ('P53', True)}
raise SystemExit(rtf.main())
