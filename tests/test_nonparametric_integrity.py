"""非参数检验使用同一批有限观测，秩、推断、报告和绘图保持一致。"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.nonparametric import (
    _apply_mc_correction, friedman_test, kruskal_wallis, mann_whitney, wilcoxon_signed_rank,
)
from src.analysis.runner import chart_frame, run_analysis
from src.output.apa_tables import generate_tables_from_card
from src.output.interpretation import generate_interpretation
from src.parser.intent_resolver import AnalysisPlan


def test_signed_rank_pairs_by_position_and_distinguishes_zero_differences():
    frame = pd.DataFrame({
        "x": [1, None, 4, 7, np.inf, 2, "bad", 1],
        "y": [2, 3, None, 8, 1, 2, 3, -np.inf],
    }, index=[0, 0, 1, 1, 1, 1, 2, 2])
    result = wilcoxon_signed_rank(frame, "x", "y")
    assert result.group_stats["N"].tolist() == [3] * 3
    assert result.group_stats["检验有效N"].tolist() == [2] * 3
    assert result.group_stats["中位数"].tolist() == [2, 2, -1]
    assert (result.statistic, result.p_value, result.effect_size) == (0, .5, -1)


def test_signed_rank_unsigned_and_ties():
    # 4 个 2.5 秩、1 个 5 秩，低尾 1 + 4 + 6 + 1 种，双尾 24/32。
    frame = pd.DataFrame({"x": [2, 2, 1, 1, 3], "y": [1, 1, 2, 2, 1]}, dtype="uint8")
    result = wilcoxon_signed_rank(frame, "x", "y")
    assert (result.statistic, result.p_value, result.effect_size) == (5, .75, .333)
    assert "精确" in result.warning
    approx = wilcoxon_signed_rank(frame, "x", "y", exact=False)
    assert approx.p_value == round(stats.wilcoxon([1, 1, -1, -1, 2], method="approx").pvalue, 4)
    assert "渐近" in approx.warning
    table, = generate_tables_from_card({"method": "wilcoxon", "result": result})
    assert "rank-biserial" in table.note and {"W", "p", result.effect_size_name} <= set(table.columns)


def test_signed_rank_zero_and_small_effective_count():
    frame = pd.DataFrame({"x": [1] * 12, "y": [1] * 11 + [2]})
    result = wilcoxon_signed_rank(frame, "x", "y")
    assert "有效 n=1。" in result.warning and "精确" in result.warning
    assert result.p_value == 1
    frame["y"] = 1
    output = run_analysis(frame, AnalysisPlan("wilcoxon", ["x", "y"]))
    assert output["result"] is None
    assert any("全部为零" in err["message"] for err in output["errors"])


@pytest.mark.parametrize("kind", ["mann_whitney", "kruskal_wallis"])
def test_grouped_sample_and_chart(kind):
    frame = pd.DataFrame({
        "x": [np.inf, 1, 1, 1, 2, "bad", 9, 5, 8],
        "g": ["A", "A", "B", "A", "B", "C", " ", None, np.inf],
    })
    output = run_analysis(frame, AnalysisPlan(kind, ["x"], independent_vars=["g"], missing_strategy="pairwise"))
    result = output["result"]
    assert result.group_stats["N"].tolist() == [2, 2]
    assert result.group_stats["平均秩"].tolist() == [2, 3]
    assert chart_frame(frame, output).index.tolist() == [1, 2, 3, 4]
    if kind == "mann_whitney":
        assert (result.statistic, result.p_value, result.effect_size) == (1, 1, .5)
        table, = generate_tables_from_card({"method": kind, "result": result})
        assert "|Z|/√N" in table.note and "U" in table.columns


def test_friedman_runner_and_report_use_complete_cases():
    frame = pd.DataFrame({
        "x": [1, 3, 2, 4, np.inf], "y": [3, 4, 1, 2, 9], "z": [1, 2, 3, "bad", 0],
    })
    output = run_analysis(frame, AnalysisPlan("friedman", ["x", "y", "z"], missing_strategy="pairwise"))
    result = output["result"]
    assert output["descriptive"] is result.group_stats
    assert result.group_stats["N"].tolist() == [3] * 3
    assert chart_frame(frame, output).index.tolist() == [0, 1, 2]
    assert result.p_value == round(stats.friedmanchisquare([1, 3, 2], [3, 4, 1], [1, 2, 3]).pvalue, 4)
    table, = generate_tables_from_card({"method": "friedman", "result": result})
    assert {"χ²", "p", "Kendall's W"} <= set(table.columns)


@pytest.mark.parametrize("fn, args", [
    (mann_whitney, ("x", "g")), (kruskal_wallis, ("x", "g")),
    (friedman_test, (["x", "y", "z"],)), (friedman_test, (["x", "y"],)),
    (friedman_test, (["x", "y", "y"],)), (wilcoxon_signed_rank, ("x", "y")),
])
def test_degenerate_inputs_do_not_return_a_p_value(fn, args):
    frame = pd.DataFrame({"x": 1, "y": 1, "z": 1, "g": ["A", "B", "A"]})
    with pytest.raises(ValueError):
        fn(frame, *args)


@pytest.mark.parametrize("method,label", [
    ("holm", "Holm-Bonferroni"), ("fdr", "FDR-BH"), ("bonferroni", "Bonferroni"), ("none", "未校正"),
])
def test_dunn_uses_tie_corrected_variance_and_reports_actual_method(method, label):
    frame = pd.DataFrame({"g": np.repeat(["A", "B", "C"], 5), "x": np.repeat([1, 2, 3], 5)})
    result = kruskal_wallis(frame, "x", "g", mc_method=method)
    # 平均秩为 3、8、13，离均差平方和为 250。
    z = 10 / np.sqrt((250 / 14) * (2 / 5))
    assert result.post_hoc.loc[1, "Z"] == round(z, 3)
    assert f"p ({label})" in result.post_hoc
    text = generate_interpretation({"test_type": "kruskal_wallis", "result": result})
    assert label in text and "A vs C" in text
    from src.output.reasoning import generate_reasoning

    reasoning = generate_reasoning({"test_type": "kruskal_wallis", "result": result})
    assert f"p ({label})" in reasoning.interpretation_guide
    if method != "holm":
        assert "Holm" not in reasoning.interpretation_guide + "".join(reasoning.analysis_steps)


def test_fdr_correction_and_invalid_probabilities():
    assert _apply_mc_correction([.04, .02, .021], "fdr") == [.04, .0315, .0315]
    with pytest.raises(ValueError):
        _apply_mc_correction([np.nan, .9], "holm")


def test_invalid_p_rejected_before_reporting(monkeypatch):
    monkeypatch.setattr(stats, "kruskal", lambda *args: (1, np.nan))
    with pytest.raises(ValueError, match="p 值"):
        kruskal_wallis(pd.DataFrame({"g": ["A", "B", "A"], "x": [1, 2, 3]}), "x", "g")


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_signed_rank_decimal_ties_are_invariant_to_scale_and_sign(direction, scale, dtype):
    frame = pd.DataFrame({"x": [.4] * 7 + [.2], "y": [.3] * 8}, dtype=dtype) * scale
    cols = ("x", "y") if direction == 1 else ("y", "x")
    result = wilcoxon_signed_rank(frame, *cols)
    assert (result.statistic, result.p_value, result.effect_size) == (4.5, round(18 / 256, 4), direction * .75)
    assert result.effect_size_ci is None
    approx = wilcoxon_signed_rank(frame, *cols, exact=False)
    assert approx.p_value == round(stats.wilcoxon([1] * 7 + [-1], method="approx").pvalue, 4)


@pytest.mark.parametrize("outlier", [np.nextafter(.2, 1), "0.2000000000000000001"])
def test_signed_rank_preserves_true_nearby_differences(outlier):
    frame = pd.DataFrame({"x": [.4] * 7 + [outlier], "y": [.3] * 8})
    result = wilcoxon_signed_rank(frame, "x", "y")
    assert result.statistic == 1 and result.p_value == .0156


@pytest.mark.parametrize("kind,stat", [("mann_whitney", "U = 0.0"), ("kruskal_wallis", "H(1) = ")])
def test_rank_cards_read_actual_result_fields(kind, stat):
    from src.analysis.result_card import build_card_from_output

    frame = pd.DataFrame({"x": range(12), "g": ["A"] * 6 + ["B"] * 6})
    output = run_analysis(frame, AnalysisPlan(kind, ["x"], independent_vars=["g"]))
    result = output["result"]
    card = build_card_from_output(output)
    assert stat in card.apa_text
    assert card.effect_sizes == [{"name": result.effect_size_name, "value": result.effect_size}]
    assert not card.warnings
    if kind == "mann_whitney":
        assert result.effect_size_ci is None and "n₁ = 6, n₂ = 6" in card.apa_text


def test_signed_rank_underflow_renders_as_bound_with_zero_statistic():
    from src.analysis.result_card import build_card_from_output

    frame = pd.DataFrame({"x": [1] * 2000, "y": [0] * 2000})
    output = run_analysis(frame, AnalysisPlan("wilcoxon", ["x", "y"]))
    card = build_card_from_output(output)
    assert "W = 0.0" in card.apa_text
    assert "N = 2000" in card.apa_text
    for text in (card.apa_text, generate_interpretation(output)):
        assert "p < .001" in text
        assert "p=0" not in text and "p = 0" not in text


def test_kruskal_singleton_groups_do_not_report_a_zero_effect():
    frame = pd.DataFrame({"y": [1, 2, 3], "g": ["A", "B", "C"]})
    output = run_analysis(frame, AnalysisPlan("kruskal_wallis", ["y"], independent_vars=["g"]))
    assert output["result"] is None
    assert any("各组均仅有一个" in err["message"] and "η²H" in err["message"] for err in output["errors"])


def test_imputation_cannot_create_an_intermediate_group():
    frame = pd.DataFrame({"y": [1, 2, 3, 4, 9], "g": [1, 1, 2, 2, None]})
    plan = AnalysisPlan("kruskal_wallis", ["y"], independent_vars=["g"], missing_strategy="mean_imputation")
    output = run_analysis(frame, plan)
    assert output["result"].group_stats["N"].tolist() == [2, 2]
    assert output["missing_meta"]["imputed_cells"] == {}
    assert chart_frame(frame, output)["g"].tolist() == [1, 1, 2, 2]
