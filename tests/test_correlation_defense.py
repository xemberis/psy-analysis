"""用真实相关分析结果与错位、残缺的兼容表检验答辩。"""
import numpy as np
import pandas as pd
import pytest

from src.analysis.correlation import correlation_matrix, partial_correlation, point_biserial_corr
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown


def report(kind, result):
    items = generate_defense_qa(None, {"test_type": kind, "result": result}, {"sample_size": 9999})
    assert {"method", "data", "effect", "infer"} <= {it.category for it in items[:4]}
    md = render_qa_as_markdown(items)
    for phrase in ("G*Power", "待补充", "横断面", "N = 9999", "自陈量表", "nan", "既然显著"):
        assert phrase not in md
    return md


@pytest.mark.parametrize("method, symbol", [("pearson", "r"), ("spearman", "ρ")])
def test_pairwise_n_and_missing_first_pair(method, symbol):
    df = pd.DataFrame({"常数": [0, 0, 0, 0, 0, 0], "甲": [2, 1, None, 5, 4, 3],
                       "乙": [1, 2, 3, 4, 5, None], "丙": [1, 2, 3, 3, 1, 3]})
    r = correlation_matrix(df, list(df), method=method, confidence=.9)
    md = report(method + "_correlation", r)
    assert "共 6 对" in md and "3 对可估计" in md
    assert "常数与甲（N = 5）" in md and "无法估计" in md
    assert "甲与乙（N = 4）" in md and "乙与丙（N = 5）" in md
    assert f"{symbol} = " in md and "90%" in md and "Holm" in md


def matrix(x, y, z):
    return pd.DataFrame([[1., x, y], [x, 1., z], [y, z, 1.]], index=list("ABC"), columns=list("ABC"))


def test_match_by_labels_and_show_adjusted_boundary():
    md = report("pearson_corr", dict(
        corr_matrix=matrix(0., .3, -.6), raw_corr_matrix=matrix(.000012, .3, -.6),
        n_matrix=matrix(20, 21, 22).loc[list("BCA"), list("CAB")],
        raw_p_matrix=matrix(.8, .03, .01),
        adjusted_p_matrix=matrix(.8, .06, .049999).loc[list("CAB"), list("BCA")]))
    assert "A与B（N = 20），r = 1.2e-05" in md
    assert "B与C（N = 22），r = -0.600" in md
    assert "原始 p = 0.0300" in md and "Holm 校正 p = 0.0600" in md
    assert "Holm 校正 p = 0.049999" in md and "1 对小于 .05" in md


def test_partial_controls_change_with_pair():
    frame = pd.DataFrame({"A": [2, 5, 1, 4, 3, 6, 0], "B": [0, 2, 4, 3, 1, 0, 1],
                          "C": [4, 3, 3, 3, 5, 2, np.nan]})
    r = partial_correlation(frame, list("ABC"))
    md = report("partial_correlation", r)
    for pair, control in (("A与B", "C"), ("A与C", "B"), ("B与C", "A")):
        assert f"{pair}（N = 6，控制 {control}）" in md
    assert "Holm" in md and "因果" in md


def test_binary_contrast_direction_and_no_made_up_adjustment():
    frame = pd.DataFrame(dict(x=[5, 2, 6, 4, 8, 9], g=["B", "A", "B", "A", "B", "A"]))
    for data in (frame, frame.iloc[::-1]):
        md = report("point_biserial", point_biserial_corr(data, "x", "g"))
        assert "g（0 = A，1 = B）" in md and "x与g（N = 6）" in md and "rpb =" in md
        assert "Holm" not in md and "原始 p" in md


@pytest.mark.parametrize("kind", ["pearson_corr", "spearman_corr", "partial_corr", "point_biserial"])
def test_incomplete_record_has_no_default_coefficient(kind):
    md = report(kind, {})
    assert "未提供" in md and "= 0.000" not in md and "小于 .05" not in md


def test_large_matrix_has_bounded_detail_but_full_counts():
    df = pd.DataFrame({f"x{i}": [i, 1, 2, 3, 4, 5] for i in range(7)})
    md = report("pearson_corr", correlation_matrix(df, list(df)))
    assert "共 21 对" in md and "21 对可估计" in md and "其余 15 对" in md
    assert md.count("（N = ") == 6
