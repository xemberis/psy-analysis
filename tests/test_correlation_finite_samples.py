"""仅使用合成样例核验有效样本、检验条件和结果卡。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.correlation import (
    CorrResult, _stars_matrix_holm, correlation_matrix, partial_correlation, point_biserial_corr,
)
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import chart_frame, run_analysis
from src.output.correlation_audit import correlation_audit_rows
from src.parser.intent_resolver import AnalysisPlan


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_finite_pair_before_ranking_or_testing(method):
    frame = pd.DataFrame({"x": ["1", "2", "3", "4", np.inf, "6"], "y": [1, 3, 2, 4, 5, -np.inf]})
    result = correlation_matrix(frame, list(frame), method)
    np.testing.assert_array_equal(result.n_matrix, [[5, 4], [4, 5]])
    assert result.corr_matrix.iat[0, 1] == .8
    assert result.p_matrix.iat[0, 1] == .2
    assert correlation_audit_rows(result).iloc[0]["使用 N"] == 4


def test_tied_ranks_only_use_complete_pairs():
    frame = pd.DataFrame({"x": [1, 1, 2, 3, 1.5], "y": [1, 2, 2, 3, np.inf]})
    result = correlation_matrix(frame, list(frame), "spearman")
    assert result.corr_matrix.iat[0, 1] == .833


@pytest.mark.parametrize("strategy, expected", [("listwise", 4), ("pairwise", 5)])
@pytest.mark.parametrize("as_text", [True, False])
def test_runner_sample_and_scatter_agree(strategy, expected, as_text):
    frame = pd.DataFrame({"x": range(5), "y": [0, 1, 3, 2, 4], "z": [2, 3, 1, 4, np.inf]})
    if as_text:
        frame["z"] = frame["z"].astype(str)
    plan = AnalysisPlan("pearson_corr", dependent_vars=list(frame))
    plan.missing_strategy = strategy
    output = run_analysis(frame, plan)
    assert output["result"].n_matrix.iat[0, 1] == expected
    assert list(output["descriptive"]["N"]) == [expected, expected, 4]
    assert len(chart_frame(frame, output)) == expected
    assert np.isinf(float(frame.iat[-1, -1]))


def test_partial_complete_rows_include_controls_and_card_labels():
    frame = pd.DataFrame({"x": [2, 0, -2, 0, 99], "y": [8, -2, 0, -6, -99], "z": [1, -1, -1, 1, np.inf]})
    plan = AnalysisPlan("partial_corr", dependent_vars=list(frame))
    plan.missing_strategy = "pairwise"
    output = run_analysis(frame, plan)
    result = output["result"]
    assert (result.n_matrix.to_numpy() == 4).all()
    assert list(output["descriptive"]["N"]) == [4, 4, 4]
    assert result.corr_matrix.iat[0, 1] == .6
    assert result.p_matrix.iat[0, 1] == .5903
    card = build_card_from_output(output)
    assert "Pearson 偏相关" in card.apa_text and "控制" in card.apa_text
    assert "Holm" in card.plain_language_summary


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_zero_degrees_of_freedom_never_get_stars(method):
    frame = pd.DataFrame({"x": [0, 1, 0], "y": [1, 0, 1], "z": [-1, 0, 1]})
    result = partial_correlation(frame, list(frame), method)
    rows = correlation_audit_rows(result)
    assert rows["使用 N"].eq(3).all()
    assert rows["原始 p（未校正）"].eq("—").all()
    assert rows["显著性标记（Holm 校正）"].eq("").all()
    assert rows["95% CI 下限"].isna().all()


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_singular_controls_and_perfect_residuals(method):
    frame = pd.DataFrame({"x": [1, 1, -1, -1], "y": [1, -1, 1, -1],
                          "z": [1, -1, -1, 1], "w": [3, -1, -1, 3]})
    frame = pd.concat([frame, frame], ignore_index=True)  # 留足检验自由度，单独验证秩亏。
    result = partial_correlation(frame, list(frame), method)
    assert pd.isna(result.corr_matrix.at["x", "y"])
    assert pd.isna(result.p_matrix.at["x", "z"])
    assert result.corr_matrix.at["z", "w"] == 1
    assert result.sig_mask.at["x", "y"] == ""


def test_point_biserial_does_not_overwrite_measurements():
    frame = pd.DataFrame({"_binary": [0, 1, 2, 3, 4, np.inf, 7], "group": [1, 1, 1, 0, 0, 0, np.inf]})
    result = point_biserial_corr(frame, "_binary", "group")
    assert result.n_matrix.iat[0, 1] == 5
    # 原来按首行出现顺序把 1 反编码成 0。数值二分类应保留 0/1 方向。
    pair = frame.iloc[:5]
    assert result.corr_matrix.iat[0, 1] == round(pair["_binary"].corr(pair["group"]), 3)
    assert result.corr_matrix.iat[0, 1] == -.866


def test_card_uses_saved_marks_even_at_rounded_boundary_and_supports_legacy():
    names = list("xyz")
    raw = pd.DataFrame([[0, .03, .2], [.03, 0, .004], [.2, .004, 0]], index=names, columns=names)
    result = CorrResult("pearson", raw * 2, raw, raw * 0 + 20, _stars_matrix_holm(raw))
    card = build_card_from_output({"test_type": "pearson_corr", "result": result})
    assert "y与z" in card.apa_text and "Holm 校正后有 1 对" in card.plain_language_summary
    result.p_matrix.loc["y", "z"] = .05
    assert "Holm 校正后有 1 对" in build_card_from_output(
        {"test_type": "pearson_corr", "result": result}
    ).plain_language_summary
    legacy = SimpleNamespace(corr_matrix=result.corr_matrix, p_matrix=raw)
    card = build_card_from_output({"test_type": "pearson_corr", "result": legacy})
    assert "未校正有 1 对" in card.plain_language_summary and "x与y" in card.apa_text
