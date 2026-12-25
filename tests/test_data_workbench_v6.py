# -*- coding: utf-8 -*-
"""Batch 3: SPSS/jamovi 变量属性与计算变量引擎测试。"""
import numpy as np
import pandas as pd
import pytest

from src.ui.data_workbench import apply_variable_transform


def _sample_df():
    return pd.DataFrame({
        "Q1": [1, 2, 3, 4, 5],
        "Q2": [2, 3, 4, 5, 1],
        "RT": [200.0, 300.0, 400.0, 500.0, 600.0],
        "Const": [3, 3, 3, 3, 3],
    })


def test_zscore_and_centering_are_exact_and_non_mutating():
    df = _sample_df()
    out_z, msg_z = apply_variable_transform(df, "zscore", ["RT"], new_col="RT_z")
    assert "RT_z" not in df.columns
    assert out_z["RT_z"].mean() == pytest.approx(0.0, abs=1e-6)
    assert out_z["RT_z"].std(ddof=1) == pytest.approx(1.0, abs=1e-6)
    assert "Z 标准化" in msg_z

    out_c, _ = apply_variable_transform(df, "center", ["RT"], new_col="RT_c")
    assert out_c["RT_c"].mean() == pytest.approx(0.0, abs=1e-6)


def test_composite_mean_sum_reverse_and_log1p():
    df = _sample_df()
    out_m, _ = apply_variable_transform(df, "mean_composite", ["Q1", "Q2"], new_col="Scale_M")
    assert list(out_m["Scale_M"]) == [1.5, 2.5, 3.5, 4.5, 3.0]

    out_s, _ = apply_variable_transform(df, "sum_composite", ["Q1", "Q2"], new_col="Scale_S")
    assert list(out_s["Scale_S"]) == [3.0, 5.0, 7.0, 9.0, 6.0]

    out_r, _ = apply_variable_transform(df, "reverse", ["Q1"], new_col="Q1_r", min_score=1, max_score=5)
    assert list(out_r["Q1_r"]) == [5.0, 4.0, 3.0, 2.0, 1.0]

    out_l, _ = apply_variable_transform(df, "log1p", ["RT"], new_col="RT_log")
    assert out_l["RT_log"].iloc[0] == pytest.approx(np.log1p(200.0), abs=1e-5)


def test_invalid_transforms_raise_clear_value_error():
    df = _sample_df()
    with pytest.raises(ValueError, match="标准差为 0"):
        apply_variable_transform(df, "zscore", ["Const"], new_col="C_z")
    with pytest.raises(ValueError, match="不能为空"):
        apply_variable_transform(df, "center", ["RT"], new_col="   ")
