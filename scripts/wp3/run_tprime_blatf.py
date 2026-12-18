# -*- coding: utf-8 -*-
"""补 BLAT_Firnberg 五配置（同蛋白重复 assay）。"""
import sys

import run_tprime_five as rtf

rtf.PANEL = {'BLAT_ECOLX_Firnberg_2014': ('BLAT', False)}
raise SystemExit(rtf.main())
