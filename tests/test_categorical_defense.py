"""从实际列联表、预期比例和数值字段生成答辩，不从警告文本反推。"""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from src.analysis.chi_square import chi_square_gof, chi_square_independence
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown


def report(kind, result, **extra):
    items = generate_defense_qa(None, dict(test_type=kind, result=result, **extra), {}, max_items=12)
    assert {"data", "effect", "infer", "method"} <= {item.category for item in items}
    md = render_qa_as_markdown(items)
    for phrase in ("待补充", "G*Power", "方便抽样", "本研究为横断面", "自陈量表", "我们拒绝零假设"):
        assert phrase not in md
    return md


def fit(counts):
    rows = [(i, j) for i, row in enumerate(counts) for j, n in enumerate(row) for _ in range(n)]
    return chi_square_independence(pd.DataFrame(rows + [(None, 2)], columns=["班级", "选择"]), "班级", "选择")


@pytest.mark.parametrize("kind", ["chi_square_independence", "chi_square", "chi_square_test"])
def test_low_expected_frequencies_even_when_warning_absent(kind):
    r = fit([[1, 2], [3, 8]])
    md = report(kind, replace(r, warning=""))
    assert "14 条" in md and "班级" in md and "选择" in md
    assert "4 个单元格中有 3 个小于 5" in md
    assert "Yates" in md and "Cramér" in md and f"χ²(1) = {r.chi_sq:.3f}" in md


def test_confidence_warning_is_not_a_frequency_warning():
    r = fit([[5, 5, 5], [5, 5, 5]])
    md = report("chi_square_independence", replace(
        r, effect_size_ci_lower=None, effect_size_ci_upper=None, warning="效应量区间无法估计"))
    assert "6 个单元格均不低于 5" in md and "区间未提供" in md
    assert "V = 0.000" in md and "Yates" not in md and "p = 1.0000" in md


@pytest.mark.parametrize("props, detail", [([.1, .2, .7], "3 个类别中有 2 个小于 5"),
                                           (None, "3 个类别均不低于 5")])
def test_gof_uses_observed_n_and_recorded_expected_counts(props, detail):
    frame = pd.DataFrame({"类别": ["甲"] * 4 + ["乙"] * 6 + ["丙"] * 10 + [None]})
    r = chi_square_gof(frame, "类别", expected_props=props)
    md = report("chi_square_gof", r)
    assert "20 条" in md and detail in md
    assert "Cohen's w =" in md and "χ²(2)" in md
    if props:
        assert "70%" in md and "10%" in md and "均匀分布" not in md


@pytest.mark.parametrize("expected", [None, [[10, np.nan], [10, 10]], [[10, 10]], [[True, True], [True, True]]])
def test_bad_expected_cells_do_not_pass(expected):
    r = fit([[10, 10], [10, 10]])
    md = report("chi_square_independence", replace(
        r, expected_table=None if expected is None else pd.DataFrame(expected)))
    assert "没有完整的期望频数" in md and "均不低于 5" not in md


@pytest.mark.parametrize("kind", ["unknown", "chi_square_independence", "chi_square_gof"])
def test_missing_results_never_imply_zero_or_significance(kind):
    md = report(kind, {"p_value": np.nan, "effect_size": False})
    assert "未提供" in md and "= 0.000" not in md and "p <" not in md


@pytest.mark.parametrize("value, text", [(0., "p < .0001"), (.049999, "p = 0.049999"),
                                         (.05, "p = 0.0500"), (.8, "p = 0.8000")])
def test_generic_probability_tracks_the_record(value, text):
    md = report("unknown", {"p_value": value, "effect_size_name": "示例指标", "effect_size": 0.})
    assert text in md and "示例指标 = 0.000" in md and "已通过" not in md


@pytest.mark.parametrize("gap", [0, 1e-11])
def test_gof_frequency_at_or_really_below_five(gap):
    frame = pd.DataFrame({"g": np.repeat(list("abcd"), [6, 34, 13, 9])})
    result = chi_square_gof(frame, "g", [(5-gap)/62, (35+gap)/62, 13/62, 9/62])
    note = report("chi_square_gof", result)
    assert ("期望频数小于5" in result.warning) == bool(gap)
    assert ("1 个小于 5" in note) == bool(gap)
    if not gap:
        assert "4 个类别均不低于 5" in note
        assert result.chi_sq == pytest.approx(1/5+1/35, abs=1e-12)
