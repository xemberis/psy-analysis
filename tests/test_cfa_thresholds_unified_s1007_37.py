# -*- coding: utf-8 -*-
"""CFA 阈值四键与 thresholds.py 单源归一钉桩（P0-2：srmr 0.08 单源闭合）。"""
from src.analysis import cfa
from src.analysis import thresholds as th


def test_four_keys_unified_with_thresholds_module():
    """cfi/tli/rmsea/srmr 四键全部与 thresholds.py 单源逐位相等。"""
    assert cfa.FIT_THRESHOLDS["cfi"] == {"good": th.CFA.good, "acceptable": th.CFA.acceptable}
    assert cfa.FIT_THRESHOLDS["tli"] == {"good": th.TLI.good, "acceptable": th.TLI.acceptable}
    assert cfa.FIT_THRESHOLDS["rmsea"] == {"good": th.RMSEA.good, "acceptable": th.RMSEA.acceptable}
    assert cfa.FIT_THRESHOLDS["srmr"] == {"good": th.SRMR.good, "acceptable": th.SRMR.acceptable}
    assert th.SRMR.good == 0.08 and th.SRMR.acceptable == 0.08
