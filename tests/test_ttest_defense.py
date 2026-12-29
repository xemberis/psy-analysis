"""独立、配对、单样本 t 检验答辩需能回到本次分析记录。"""
import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown


def answers(kind, output):
    ctx = dict(test_type=kind, dv="左", iv="班", sample_size=9999)
    items = generate_defense_qa(None, output, ctx, max_items=12)
    assert {"method", "data", "effect", "infer"} <= {item.category for item in items}
    md = render_qa_as_markdown(items)
    for fake in ("G*Power", "便利抽样", "自陈量表", "9999 行", "待补充", "横断面"):
        assert fake not in md
    return md


def run(kind, frame, **kwargs):
    plan = AnalysisPlan(kind, confidence_level=.9, **kwargs)
    output = run_analysis(pd.DataFrame(frame), plan)
    assert output.get("result") is not None, output.get("errors")
    return answers(kind, output)


def test_equal_deviations_do_not_imply_homogeneity():
    md = run("independent_ttest", {"左": [1, 3, 8, 10, 10], "班": ["乙", "乙", "甲", "甲", None]},
             dependent_vars=["左"], independent_vars=["班"])
    assert "乙 − 甲" in md and "均值差 = -7.000" in md
    assert "Levene 检验没有可用结果" in md and "Welch" in md
    assert "4 行" in md and "缺少分组 1 行" in md
    assert "通过" not in md and "Shapiro" not in md


def test_valid_group_checks_and_actual_method():
    md = run("independent_ttest", {"左": [1, 4, 5, 7, 5, 8, 9, 11], "班": ["乙"] * 4 + ["甲"] * 4},
             dependent_vars=["左"], independent_vars=["班"])
    assert "等方差 t 检验" in md and "Levene" in md
    assert "乙组" in md and "甲组" in md and md.count("Shapiro") == 2
    assert "90%" in md and "Cohen's d = -" in md


def test_pair_is_not_necessarily_before_after():
    md = run("paired_ttest", {"左": [1, 2, 4, 6, 9], "右": [3, 4, None, 6, 10]},
             dependent_vars=["左", "右"])
    assert "左 − 右" in md and "4 个完整配对" in md and "未纳入 1 行" in md
    assert "Cohen's dz = -" in md and "均值差 = -1.250" in md
    assert "未提供差值的正态性检验" in md and "Shapiro" not in md
    assert "前测" not in md and "后测" not in md


@pytest.mark.parametrize("value", [0, 7, -1.5])
def test_actual_reference_including_zero(value):
    md = run("one_sample_ttest", {"左": [value - 1, value, value + 1]},
             dependent_vars=["左"], test_value=value)
    assert f"参照值为 {value:.3f}" in md and "Cohen's d = 0.000" in md
    assert "t(2) = 0.000" in md and "p = 1.0000" in md
    assert "90%" in md and "未提供测量值的正态性检验" in md


@pytest.mark.parametrize("kind", ["independent_ttest", "paired_ttest", "one_sample_ttest"])
def test_legacy_or_incomplete_evidence(kind):
    md = answers(kind, {"result": {"effect_size": np.nan, "p_value": 2, "t_statistic": True,
                                  "ci_lower": 2, "ci_upper": 1, "confidence_level": .99,
                                  "assumption_equal_var": {"passed": True}, "n_used": False}})
    assert "未提供有效样本量" in md and "未提供有效效应量" in md
    assert "p =" not in md and "t(" not in md and "通过" not in md and "99%" not in md
    assert "nan" not in md and "参照值为 0" not in md


def test_report_recorded_method_even_when_indicator_differs():
    md = answers("independent_ttest", {"effect_size": 0, "result": {
        "assumption_equal_var": {"passed": True, "p_value": .7}, "is_welch": True,
        "effect_size": -.21, "effect_size_name": "Cohen's d", "p_value": .049999,
        "n_used": 8, "n_input": 8, "comparison": "B − A",
    }})
    assert "Welch" in md and "等方差 t 检验" not in md
    assert "p = 0.049999" in md and "Cohen's d = -0.210" in md


def test_preprocessing_not_double_counted():
    out = {"result": {"n_input": 5, "n_used": 4},
           "missing_meta": {"original_n": 7, "n_after": 5, "rows_removed": 2}}
    md = answers("paired_ttest", out)
    assert "预处理前 7 行，其中未纳入 2 行" in md and "输入 5 行，未纳入 1 行" in md
    out["missing_meta"]["n_after"] = 4
    assert "预处理前" not in answers("paired_ttest", out)
