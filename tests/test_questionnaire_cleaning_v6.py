# -*- coding: utf-8 -*-
"""Batch 2: 问卷清洗增强（中文时长/Attention Check/Longstring/剔除漏斗/论文筛选段）测试。"""
import pandas as pd
import pytest

from src.questionnaire.import_cleaning import (
    ScaleDimension,
    compute_longstring,
    generate_exclusion_report_zh,
    parse_duration_series,
    run_questionnaire_cleaning,
)


def test_parse_duration_series_handles_wenjuanxing_and_credamo_formats():
    s = pd.Series(["125秒", "2分15秒", "1小时1分5秒", "00:02:10", "90", None, "无效"])
    parsed = parse_duration_series(s)
    assert parsed.iloc[0] == pytest.approx(125.0)
    assert parsed.iloc[1] == pytest.approx(135.0)
    assert parsed.iloc[2] == pytest.approx(3665.0)
    assert parsed.iloc[3] == pytest.approx(130.0)
    assert parsed.iloc[4] == pytest.approx(90.0)
    assert pd.isna(parsed.iloc[5])
    assert pd.isna(parsed.iloc[6])


def test_compute_longstring_identifies_straightlining():
    df = pd.DataFrame({
        "Q1": [3, 1, 5],
        "Q2": [3, 2, 5],
        "Q3": [3, 3, 5],
        "Q4": [3, 4, 2],
        "Q5": [3, 5, 2],
    })
    ls = compute_longstring(df, ["Q1", "Q2", "Q3", "Q4", "Q5"])
    assert list(ls) == [5, 1, 3]


def test_cleaning_funnel_with_attention_check_and_longstring():
    df = pd.DataFrame({
        "作答时长": ["20秒", "150秒", "180秒", "160秒", "140秒"],
        "Q1": [3, 2, 4, 1, 2],
        "Q2": [4, 3, 4, 2, 3],
        "Q3": [2, 4, 4, 3, 4],
        "Q4": [5, 3, 4, 4, 2],
        "Q5": [3, 2, 4, 5, 4],
        "注意题": [3, 1, 3, 3, 3],  # 期望值为 3，第 2 行失败
    })
    dims = [ScaleDimension(name="焦虑", items=["Q1", "Q2", "Q3", "Q4", "Q5"], reverse_items=["Q2"], min_score=1, max_score=5)]
    res = run_questionnaire_cleaning(
        df,
        dimensions=dims,
        duration_column="作答时长",
        min_duration_seconds=60,
        max_identical_ratio=0.95,
        attention_checks=[("注意题", "3")],
        max_longstring=4,
    )
    # 第 0 行时长 < 60s，第 1 行注意题失败，第 2 行 longstring=5 >= 4；剩第 3, 4 行
    assert res.summary["original_n"] == 5
    assert res.summary["valid_n"] == 2
    assert res.summary["invalid_n"] == 3
    assert len(res.exclusion_funnel) >= 4
    report = generate_exclusion_report_zh(res)
    assert "原始问卷 5 份" in report
    assert "有效样本 2 份" in report
    assert "40.0%" in report
