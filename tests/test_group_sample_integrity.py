"""合成测量由独立的 SciPy、statsmodels 结果或手算值校验。"""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats
from statsmodels.stats.oneway import confint_effectsize_oneway

from src.analysis.anova import one_way_anova, welch_anova
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import chart_frame, run_analysis
from src.output.apa_tables import generate_tables_from_card
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.output.result_tables import analysis_tables
from src.output.wizard_draft import result_paragraph
from src.analysis.ttest import _cohens_d_ci, independent_ttest, one_sample_ttest, paired_ttest
from src.parser.intent_resolver import AnalysisPlan


def test_pairwise_finite_rows_with_duplicate_indices_and_unsigned_difference():
    frame = pd.DataFrame({"x": [2, 100, None, 7, 9], "y": [1, None, 99, 4, np.inf]},
                         index=[4, 4, 2, 2, 1])
    output = run_analysis(frame, AnalysisPlan("paired_ttest", ["x", "y"], missing_strategy="pairwise"))
    result = output["result"]
    assert (result.n_used, result.mean_diff, result.t_statistic, result.df) == (2, 2, 2, 1)
    assert chart_frame(frame, output).values.tolist() == [[2, 1], [7, 4]]
    unsigned = pd.DataFrame({"x": [1, 4], "y": [2, 7]}, dtype="uint8")
    result = paired_ttest(unsigned, "x", "y")
    assert (result.mean_diff, result.t_statistic) == (-2, -2)


def test_finite_single_sample_and_chart():
    frame = pd.DataFrame({"x": [1, " 3 ", np.inf, "-Infinity", "bad"]})
    output = run_analysis(frame, AnalysisPlan("one_sample_ttest", ["x"], test_value=0, missing_strategy="pairwise"))
    result = output["result"]
    assert (result.n_used, result.df, result.t_statistic) == (2, 1, 2)
    assert result.p_value == pytest.approx(stats.ttest_1samp([1, 3], 0).pvalue, abs=5e-5)
    assert chart_frame(frame, output).x.tolist() == [1, 3]


@pytest.mark.parametrize("kind", ["independent_ttest", "one_way_anova", "welch_anova"])
def test_one_finite_sample_for_stats_description_and_chart(kind):
    frame = pd.DataFrame({
        "x": ["bad", 1, 9, 2, 10, 3, 11, np.inf, 55, 66, "-Infinity"],
        "g": pd.Categorical(["B", "A", "B", "A", "B", "A", "B", "A", None, " ", "C"],
                            categories=["A", "B", "C", " ", "unused"]),
    })
    original = frame.copy(deep=True)
    output = run_analysis(frame, AnalysisPlan(kind, ["x"], independent_vars=["g"],
                                             confidence_level=0.90, missing_strategy="pairwise"))
    result = output["result"]
    assert result is not None, output["errors"]
    assert result.confidence_level == 0.90
    assert output["descriptive"]["N"].tolist() == [3, 3]
    assert chart_frame(frame, output)["x"].tolist() == [1, 9, 2, 10, 3, 11]
    pd.testing.assert_frame_equal(frame, original)
    if kind == "independent_ttest":
        assert result.comparison == "B − A" and result.mean_diff == 8
        assert (result.n_used, result.n_missing_group) == (6, 2)
        assert set(output["assumptions"]["normality"]) == {"A", "B"}
    else:
        assert result.table["df"].tolist() == [1, 4, 5]
        assert result.table.iloc[0]["F"] == 96
        if kind == "one_way_anova":
            expected = confint_effectsize_oneway(96, (1, 4), alpha=0.1).eta2
            assert json.loads(result.effect_size_ci) == pytest.approx(expected, abs=5e-4)
        else:
            assert result.is_welch and not result.effect_size_ci


def test_classical_anova_allows_one_singleton_if_residual_variance_is_estimable():
    frame = pd.DataFrame({"x": [1, 2, 2, 3, 5, 100], "g": ["A", "B", "B", "C", "C", None]})
    result = one_way_anova(frame, "x", "g")
    reference = stats.f_oneway([1], [2, 2], [3, 5])
    assert result.table["SS"].tolist() == pytest.approx([7.2, 2, 9.2])
    assert result.table["df"].tolist() == [2, 2, 4]
    assert result.table.iloc[0]["F"] == pytest.approx(reference.statistic)
    assert result.table.iloc[0]["p"] == pytest.approx(reference.pvalue, abs=5e-5)
    with pytest.raises(ValueError, match="每组"):
        welch_anova(frame, "x", "g")


@pytest.mark.parametrize("d", [-3, 0, 0.35, 3])
def test_pooled_d_uses_observed_t_and_independent_inverse_ncp(d):
    scale = np.sqrt(30 * 34 / 64)
    expected = special.nctdtrinc(62, [0.975, 0.025], d * scale) / scale
    assert _cohens_d_ci(d, 30, 34) == pytest.approx(expected, abs=5e-4)


@pytest.mark.parametrize("function, values, groups", [
    (independent_ttest, [1, 3, np.inf, -np.inf], "AABB"),
    (independent_ttest, [1, 3, 5], "AAB"),
    (independent_ttest, [1, 1, 2, 2], "AABB"),
    (one_way_anova, [1, 2], "AB"),
    (one_way_anova, [1, 1, 2, 2], "AABB"),
    (welch_anova, [1, 1, 2, 3], "AABB"),
])
def test_no_invalid_group_inference(function, values, groups):
    with pytest.raises(ValueError):
        function(pd.DataFrame({"x": values, "g": list(groups)}), "x", "g")


@pytest.mark.parametrize("values", [[2, 2], [1, np.inf], [0.1] * 3])
def test_undefined_single_sample_and_paired_statistics_are_not_zero_effects(values):
    frame = pd.DataFrame({"x": values, "y": 0})
    with pytest.raises(ValueError):
        one_sample_ttest(frame, "x", 2)
    with pytest.raises(ValueError):
        paired_ttest(frame, "x", "y")


@pytest.mark.parametrize("value", [np.inf, np.nan, True])
def test_invalid_reference_and_confidence(value):
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "g": list("AABB")})
    with pytest.raises(ValueError, match="检验值"):
        one_sample_ttest(frame, "x", value)
    with pytest.raises(ValueError, match="置信水平"):
        one_way_anova(frame, "x", "g", confidence=value)


def test_rendered_methods_do_not_claim_failed_levene_or_mislabel_posthoc(monkeypatch):
    from src.ui import renderers

    st = MagicMock()
    monkeypatch.setattr(renderers, "st", st)
    frame = pd.DataFrame({"x": [1, 2, 3, 10, 11, 12, 24, 25, 26], "g": list("AAABBBCCC")})
    for function, expected in [(one_way_anova, "Tukey HSD"), (welch_anova, "Games-Howell")]:
        st.reset_mock()
        renderers.render_result_table(function(frame, "x", "g"))
        assert expected in str(st.caption.call_args_list)
        st.warning.assert_not_called()
    tiny = pd.DataFrame({"x": [1, 2, 3, 4], "g": list("AABB")})
    result = independent_ttest(tiny, "x", "g")
    assert result.assumption_equal_var is None and result.is_welch
    renderers.render_result_table(result)
    assert "无法计算 Levene" in str(st.caption.call_args_list)
    st.warning.assert_not_called()

@pytest.mark.parametrize("target", [0.04999, 0.05001])
@pytest.mark.parametrize("kind", ["one_sample_ttest", "paired_ttest", "independent_ttest",
                                  "one_way_anova", "welch_anova"])
def test_actual_p_on_both_sides_of_threshold_survives_reporting(kind, target):
    # n=5，双侧检验。区间置信水平与既有的显著性阈值 .05 分开。
    scores = np.arange(-2, 3, dtype=float)
    se = scores.std(ddof=1) / np.sqrt(len(scores))
    if kind in ("one_sample_ttest", "paired_ttest"):
        shift = stats.t.isf(target / 2, 4) * se
        frame = pd.DataFrame({"x": scores + shift, "y": 0.0})
        plan = AnalysisPlan(kind, ["x", "y"] if kind == "paired_ttest" else ["x"],
                            confidence_level=.90, test_value=0)
    else:
        shift = stats.t.isf(target / 2, 8) * np.sqrt(2) * se
        frame = pd.DataFrame({"x": np.r_[scores + shift, scores], "g": list("AAAAABBBBB")})
        plan = AnalysisPlan(kind, ["x"], independent_vars=["g"], confidence_level=.90)
    output = run_analysis(frame, plan)
    result = output["result"]
    assert result is not None, output["errors"]
    card = build_card_from_output(output)
    tables = analysis_tables(output)
    apa, = generate_tables_from_card({"method": kind, "result": result})
    if kind.endswith("anova"):
        assert "F(1, 8)" in card.apa_text
        assert ("Welch" in card.apa_text) == ("Welch" in apa.title) == result.is_welch
        raw = tables["方差分析表"].iloc[0]["p"]
        if not result.is_welch:
            assert "90% CI" in card.apa_text
            assert tables["效应量"].iloc[0]["置信水平"] == "90%"
        apa_p = apa.rows[0]["p"]
    else:
        raw = tables["t 检验结果"].iloc[0]["p"]
        apa_p = apa.rows[-1]["p"]
    assert raw == pytest.approx(target, abs=1e-9)
    assert float(apa_p) == pytest.approx(target, abs=1e-8)
    assert ("未达到统计显著水平" in card.plain_language_summary) == (target > .05)
    for text in (card.apa_text, generate_interpretation(output), format_result_summary(output),
                 result_paragraph(output)):
        assert str(target) in text


def test_welch_real_table_preserves_fractional_df_and_adjusted_method():
    frame = pd.DataFrame({"g": list("AAAABBBBCCCC"), "x": [1, 2, 3, 4, 11, 13, 17, 19, 30, 31, 32, 39]})
    output = run_analysis(frame, AnalysisPlan("welch_anova", ["x"], independent_vars=["g"]))
    result = output["result"]
    card = build_card_from_output(output)
    apa, = generate_tables_from_card({"method": "welch_anova", "result": result})
    expected = stats.f_oneway(*[g.x for _, g in frame.groupby("g")], equal_var=False)
    assert result.table.iloc[0]["p"] == pytest.approx(expected.pvalue, abs=1e-12)
    df2 = result.table.iloc[1]["df"]
    assert not float(df2).is_integer()
    assert f"F(2, {df2:g})" in card.apa_text and float(apa.rows[1]["df"]) == df2
    assert card.assumption_status == "not_checked"
    text = generate_interpretation(output)
    assert "Games-Howell" in text and "Tukey" not in text and "建议考虑使用Welch" not in text


def test_zero_anova_statistic_is_present_in_card():
    frame = pd.DataFrame({"g": list("AAABBB"), "x": [1, 2, 3, 1, 2, 3]})
    output = run_analysis(frame, AnalysisPlan("one_way_anova", ["x"], independent_vars=["g"]))
    card = build_card_from_output(output)
    assert "F(1, 4) = 0.000" in card.apa_text and card.effect_sizes[0]["value"] == 0


def test_welch_retains_mean_interval_without_equal_variance_d_interval():
    a = 5 + 10 * np.array([-1.5, -.5, .5, 1.5]) / np.std(np.arange(4), ddof=1)
    b = (np.arange(40) - 19.5) / np.std(np.arange(40), ddof=1)
    frame = pd.DataFrame({"x": np.r_[a, b], "g": ["A"] * 4 + ["B"] * 40})
    output = run_analysis(frame, AnalysisPlan("independent_ttest", ["x"], independent_vars=["g"]))
    result = output["result"]
    expected = stats.ttest_ind(a, b, equal_var=False)
    assert result.is_welch and result.p_value == pytest.approx(expected.pvalue)
    assert (result.ci_lower, result.ci_upper) == pytest.approx(expected.confidence_interval())
    assert result.ci_lower < 0 < result.ci_upper
    assert result.effect_size_ci_lower is result.effect_size_ci_upper is None
    card = build_card_from_output(output)
    assert card.apa_text.count("95% CI") == 1 and "仅报告点估计" in card.to_markdown()
    assert "ci_low" not in card.effect_sizes[0]
    effect = analysis_tables(output)["效应量"].iloc[0]
    assert pd.isna(effect["区间下限"]) and "仅报告点估计" in effect["说明"]


@pytest.mark.parametrize("kind", ["one_sample_ttest", "paired_ttest", "independent_ttest"])
def test_small_differences_retain_raw_units_in_every_mean_interval(kind):
    x = np.arange(1, 6) * 1e-5
    if kind == "independent_ttest":
        y = x - 3e-5
        frame = pd.DataFrame({"x": np.r_[x, y], "g": list("AAAAABBBBB")})
        plan = AnalysisPlan(kind, ["x"], independent_vars=["g"])
        expected = stats.ttest_ind(x, y)
    else:
        frame = pd.DataFrame({"x": x, "y": 0.0})
        plan = AnalysisPlan(kind, ["x", "y"] if kind == "paired_ttest" else ["x"], test_value=0)
        expected = stats.ttest_1samp(x, 0)
    output = run_analysis(frame, plan)
    result = output["result"]
    assert result.mean_diff == pytest.approx(3e-5, abs=1e-15)
    assert (result.ci_lower, result.ci_upper) == pytest.approx(expected.confidence_interval(), abs=1e-15)
    assert result.ci_lower > 0
    for text in (build_card_from_output(output).apa_text, format_result_summary(output), result_paragraph(output)):
        assert "3e-05" in text and f"{result.ci_lower:.6g}" in text and f"{result.ci_upper:.6g}" in text
    apa, = generate_tables_from_card({"method": kind, "result": result})
    assert f"{result.ci_lower:.6g}" in apa.rows[-1]["均值差 95% CI"]
    assert analysis_tables(output)["t 检验结果"].iloc[0]["均值差"] == result.mean_diff


def test_small_anova_raw_sums_and_apa_table_keep_units():
    a = 1e-5 * np.arange(5)
    b = a + 1e-4
    frame = pd.DataFrame({"x": np.r_[a, b], "g": list("AAAAABBBBB")})
    result = one_way_anova(frame, "x", "g")
    assert result.table.iloc[0]["F"] == 100
    assert result.table["SS"].tolist() == pytest.approx([2.5e-8, 2e-9, 2.7e-8], abs=1e-18)
    assert result.table.iloc[1]["MS"] == pytest.approx(2.5e-10, abs=1e-20)
    apa, = generate_tables_from_card({"method": "one_way_anova", "result": result})
    assert float(apa.rows[0]["SS"]) == 2.5e-8 and float(apa.rows[1]["MS"]) == 2.5e-10


@pytest.mark.parametrize("sizes,status,passes", [
    ((5, 5), "passed", [True, True]),
    ((2, 2), "not_checked", [None, None]),
    ((2, 5), "partial", [None, True]),
])
def test_group_normality_distinguishes_insufficient_data(sizes, status, passes):
    a, b = sizes
    frame = pd.DataFrame({"x": np.r_[np.arange(a), np.arange(b)], "g": ["A"] * a + ["B"] * b})
    output = run_analysis(frame, AnalysisPlan("independent_ttest", ["x"], independent_vars=["g"]))
    card = build_card_from_output(output)
    assert card.assumption_status == status
    assert [check["passed"] for check in card.assumptions] == passes
    assert [check["name"] for check in card.assumptions] == ["正态性（A组）", "正态性（B组）"]


@pytest.mark.parametrize("n", [5, 8])
def test_route_counts_each_complete_pair_once(n):
    frame = pd.DataFrame({"x": np.arange(n + 1), "y": [0.0] * n + [np.inf]})
    output = run_analysis(frame, AnalysisPlan("paired_ttest", ["x", "y"], missing_strategy="pairwise"))
    assert output["routing"]["sample_size"] == output["result"].n_used == n
    assert output["routing"]["hard_route_allowed"] is False


def test_route_accepts_numpy_false_only_for_observed_tests():
    from src.analysis.assumption_router import check_route
    from src.analysis.assumptions import AssumptionResult

    plan = AnalysisPlan("independent_ttest", ["x"], independent_vars=["g"])
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "g": list("AABB")})
    check = AssumptionResult("Shapiro-Wilk", np.nan, np.nan, np.bool_(False), "样本不足")
    output = {"assumptions": {"normality": {"A": check}}}
    assert not check_route(frame, plan, output).has_suggestion
    check.statistic, check.p_value = .73, .001
    assert check_route(frame, plan, output).suggested_test == "mann_whitney"
    output = {"assumptions": {"homogeneity": {"passed": np.bool_(False), "p_value": .01}}}
    plan.test_type = "one_way_anova"
    assert check_route(frame, plan, output).suggested_test == "welch_anova"


@pytest.mark.parametrize("status,method", [
    ("met", "success"), ("passed", "success"), ("failed", "warning"),
    ("violated", "warning"), ("not_checked", "caption"), ("partial", "info"),
])
def test_assumption_status_renders_legacy_and_current_names(status, method, monkeypatch):
    from src.ui import result_card_panel

    st = MagicMock()
    monkeypatch.setattr(result_card_panel, "st", st)
    card = build_card_from_output({"test_type": "independent_ttest"})
    card.assumption_status = status
    result_card_panel._render_assumption_status(card)
    getattr(st, method).assert_called_once()


def test_single_sample_tiny_positive_difference_keeps_sign_in_both_languages(monkeypatch):
    from src.output import formatter

    frame = pd.DataFrame({"x": np.arange(1, 6) * 1e-5})
    output = run_analysis(frame, AnalysisPlan("one_sample_ttest", ["x"], test_value=0))
    for language, text in (("zh", "显著高于检验值"), ("en", "significantly higher than")):
        monkeypatch.setattr(formatter, "get_output_language", lambda: language)
        assert text in format_result_summary(output)


@pytest.mark.parametrize("kind", [
    "independent_ttest", "one_way_anova", "welch_anova", "mann_whitney", "kruskal_wallis", "point_biserial",
])
def test_impute_only_measures_after_removing_unassigned_rows(kind):
    frame = pd.DataFrame({
        "y": [1, 2, None, 4, 5, 8, 900, 800, 700],
        "g": [1, 1, 1, 2, 2, 2, None, " ", np.inf],
        "unused": [None] + list(range(8)),
    }, index=[0, 0, 1, 1, 2, 2, 3, 3, 4])
    original = frame.copy(deep=True)
    plan = AnalysisPlan(kind, ["y"], independent_vars=["g"], missing_strategy="mean_imputation")
    output = run_analysis(frame, plan)
    assert output["result"] is not None, output["errors"]
    meta = output["missing_meta"]
    assert (meta["original_n"], meta["rows_removed"], meta["n_missing_group"], meta["n_after"]) == (9, 3, 3, 6)
    assert meta["imputed_cells"] == {"y": 1}
    assert "插补前排除" in meta["description_zh"]
    assert chart_frame(frame, output)["y"].tolist() == [1, 2, 4, 4, 5, 8]
    pd.testing.assert_frame_equal(frame, original)
