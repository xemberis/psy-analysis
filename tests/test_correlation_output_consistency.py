"""A single pairwise computation supplies both triangles and all written summaries."""
from itertools import combinations

import numpy as np
import pandas as pd
import pingouin
import pytest
from scipy import stats

from src.analysis import correlation
from src.output import formatter
from src.output.html_report import build_analysis_html
from src.output.interpretation import generate_interpretation


@pytest.mark.parametrize("method, symbol", [("spearman", "ρ"), ("pearson", "r")])
def test_heatmap_uses_the_actual_method_counts_and_stored_marks(method, symbol):
    from src.analysis.runner import _correlation_charts
    from src.output.correlation_audit import correlation_display_matrix
    from src.output.result_tables import result_tables
    from src.visualization.charts import build_result_charts

    frame = pd.DataFrame({"group": ["a"] * 9, "a": range(9), "b": range(9), "c": range(9)})
    frame.loc[[0, 4], "b"] = np.nan
    result = correlation.correlation_matrix(frame, list(frame), method=method)
    result.sig_mask.iloc[0, 1] = "*"  # 画图不能按原始 p 值重新打星
    original = result.sig_mask.copy()
    charts, skipped = build_result_charts(_correlation_charts(result), frame)
    assert not skipped and len(charts) == 2
    heatmap, scatter = charts[0][0], charts[1][0]
    assert result.method_label() in heatmap.layout.title.text
    assert "Holm" in heatmap.layout.title.text and "N = 7–9" in heatmap.layout.title.text
    assert heatmap.data[0].colorbar.title.text == symbol
    assert heatmap.data[0].customdata[0][1] == 7
    cells = correlation_display_matrix(result.corr_matrix, result.sig_mask)
    assert cells.iat[0, 0] == "1.000" and cells.iat[0, 1] == "1.000*"
    np.testing.assert_array_equal(heatmap.data[0].text, cells.values)
    assert len(scatter.data[0].x) == 7 and charts[1][2] == ["a", "b"]
    assert len(scatter.data) == (1 if method == "spearman" else 3)
    assert not any("p=" in trace.name or "p<" in trace.name for trace in scatter.data)
    tables = result_tables(result, matrices=True)
    assert f"相关矩阵 ({symbol})" in tables and tables["显著性标记（Holm 校正）"].iat[0, 0] == ""
    pd.testing.assert_frame_equal(result.sig_mask, original)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_mirrored_pairs_are_evaluated_once_with_their_own_effective_rows(monkeypatch, method):
    data = pd.DataFrame(np.random.default_rng(2).normal(size=(20, 5)), columns=list("abcde"))
    data.loc[[0, 2], "a"] = np.nan
    data.loc[[0, 1, 4], "c"] = np.nan
    actual = getattr(stats, method + "r")
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return actual(*args, **kwargs)

    monkeypatch.setattr(stats, method + "r", record)
    result = correlation.correlation_matrix(data, list(data.columns), method=method)
    assert len(calls) == 10
    for a, b in combinations(data.columns, 2):
        pair = data[[a, b]].dropna()
        r, p = actual(pair[a], pair[b])
        assert result.corr_matrix.at[a, b] == pytest.approx(round(r, 3))
        assert result.p_matrix.at[a, b] == pytest.approx(round(p, 4))
        assert result.n_matrix.at[a, b] == len(pair)
    for matrix in (result.corr_matrix, result.p_matrix, result.n_matrix,
                   result.sig_mask, result.ci_low_matrix, result.ci_high_matrix):
        pd.testing.assert_frame_equal(matrix, matrix.T)


def test_partial_pairs_have_the_same_control_set_in_either_direction(monkeypatch):
    data = pd.DataFrame(np.random.default_rng(42).normal(size=(25, 4)), columns=list("abcd"))
    calls = []
    actual = pingouin.partial_corr

    def record(*args, **kwargs):
        calls.append((kwargs["x"], kwargs["y"], kwargs["covar"]))
        return actual(*args, **kwargs)

    monkeypatch.setattr(pingouin, "partial_corr", record)
    result = correlation.partial_correlation(data, list(data.columns))
    assert len(calls) == 6
    for a, b, controls in calls:
        assert set(controls) == set(data.columns) - {a, b}
    for matrix in (result.p_matrix, result.corr_matrix, result.sig_mask):
        pd.testing.assert_frame_equal(matrix, matrix.T)
    summary = formatter.format_result_summary({"result": result})
    assert "Pearson" in summary and "Spearman" not in summary
    assert "Holm" in summary


def test_interpretation_uses_corrected_stars_not_rounded_raw_p():
    names = list("ABC")
    raw = pd.DataFrame([[0, .03, .20], [.03, 0, .004], [.20, .004, 0]], columns=names, index=names)
    corr = pd.DataFrame([[1, .28, .12], [.28, 1, .48], [.12, .48, 1]], columns=names, index=names)
    mask = correlation._stars_matrix_holm(raw)
    result = correlation.CorrResult("partial_pearson", corr, raw, raw * 0 + 30, mask)
    output = {"result": result, "test_type": "partial_corr"}
    for view in (generate_interpretation(output), build_analysis_html(output)):
        assert "Pearson 偏相关" in view and "Holm" in view
        assert "B ↔ C" in view and "A ↔ B" not in view
        assert "原始 p=0.0040" in view and "Spearman" not in view


def test_not_estimable_and_point_biserial_are_labelled_separately():
    frame = pd.DataFrame({"x": [1, 2], "y": [1, 2]})
    unavailable = correlation.correlation_matrix(frame, ["x", "y"])
    text = generate_interpretation({"result": unavailable})
    assert "没有可用于判断显著性" in text and "所有p" not in text
    frame = pd.DataFrame({"x": [1, 2, 4, 5, 1, 2], "y": ["a", "b", "b", "b", "a", "a"]})
    point = correlation.point_biserial_corr(frame, "x", "y")
    text = generate_interpretation({"result": point})
    assert "点二列相关" in text and "Holm" not in text and "Spearman" not in text


@pytest.mark.parametrize("func", [correlation.correlation_matrix, correlation.partial_correlation])
def test_unsupported_method_and_duplicate_variables_are_rejected(func):
    frame = pd.DataFrame({"x": [1, 2], "y": [1, 2]})
    with pytest.raises(ValueError, match="pearson"):
        func(frame, ["x", "y"], method="not_pearson")
    with pytest.raises(ValueError, match="重复"):
        func(frame, ["x", "x"])
