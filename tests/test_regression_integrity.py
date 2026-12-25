"""合成数据验证回归的样本、模型推断、图表和解释。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis import regression, runner
from src.analysis.result_card import build_card_from_output
from src.output.interpretation import generate_interpretation
from src.output.result_tables import analysis_tables
from src.parser.intent_resolver import AnalysisPlan


def _frame():
    return pd.DataFrame({
        "x": pd.array(range(1, 9), dtype="Int64"),
        "z": [0, 0, 1, 1, 0, 1, 0, 1],
        "y": [2, 4, 3, 7, 6, 8, 7, 8],
    }, index=[1, 1, 2, 2, 3, 3, 4, 4])


def test_simple_summary_and_significance_match_independent_reference():
    df = _frame()
    result = regression.linear_regression(df, "y", "x")
    ref = stats.linregress(df.x.to_numpy(dtype=float), df.y)
    assert result.n_used == 8
    assert result.f_stat == pytest.approx((ref.slope / ref.stderr) ** 2)
    assert result.f_p == pytest.approx(ref.pvalue)
    assert result.adj_r_squared == round(1 - (1 - ref.rvalue ** 2) * 7 / 6, 4)
    summary = result.model_summary.set_index("指标")["值"]
    assert summary["调整R²"] != summary["R²"]
    assert summary["F"] == result.f_stat and summary["p"] == result.f_p
    assert "整体回归模型显著" in generate_interpretation({"result": result})


@pytest.mark.parametrize("method", ["linear_regression", "multiple_regression", "hierarchical_regression"])
def test_effective_sample_is_shared_by_analysis_description_export_and_plot(method):
    df = _frame().assign(y=["2", "4", "3", "7", "6", "bad", "-inf", "8"],
                         z=[0, 0, 1, 1, 0, 1, 0, np.inf], unused=None)
    original = df.copy(deep=True)
    simple = method == "linear_regression"
    plan = AnalysisPlan(method, ["y"], ["x"] if simple else ["x", "z"],
                        blocks=[["x"], ["z"]] if method == "hierarchical_regression" else [],
                        missing_strategy="pairwise")
    output = runner.run_analysis(df, plan)
    n = 6 if simple else 5
    assert not [e for e in output["errors"] if e["severity"] == "error"]
    assert output["missing_meta"]["n_after"] == 8
    assert any(f"有效 N={n}" in e["message"] for e in output["errors"])
    result = output["result"]
    assert result.n_used == n == len(result.diagnostics)
    assert set(output["descriptive"]["N"]) == {n}
    assert f"N={n}" in generate_interpretation(output)
    table = analysis_tables(output)["模型摘要"]
    if method == "hierarchical_regression":
        assert table["N"].tolist() == [5, 5]
        assert result.f_stat is not None and result.f_p is not None
    else:
        assert table.set_index("指标").loc["N", "值"] == n
        plot = runner.chart_frame(df, output)
        assert plot["x"].tolist() == ([1, 2, 3, 4, 5, 8] if simple else [1, 2, 3, 4, 5])
        assert np.isfinite(plot["y"]).all()
        assert runner.chart_frame(df, {**output, "result": replace(result, n_used=n + 1)}) is None
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("change, reason", [
    ({"y": 9}, "常量列"),
    ({"z": [1, 1, 1, 1, 1, 1, 1, None]}, "常量列"),
    ({"z": range(2, 10)}, "秩不足"),
    ({"y": [2, 4, 3, "oops", np.inf, -np.inf, None, None]}, "N=3"),
])
def test_invalid_design_has_actionable_error_and_no_result(change, reason):
    df = _frame().assign(**change)
    output = runner.run_analysis(df, AnalysisPlan("multiple_regression", ["y"], ["x", "z"],
                                                 missing_strategy="pairwise"))
    assert output["result"] is None
    assert any(reason in e["message"] for e in output["errors"] if e["severity"] == "error")
    with pytest.raises(ValueError):
        analysis_tables(output)


@pytest.mark.parametrize("blocks", [[["x"], []], [["x"], ["x"]], [["x"], ["y"]]])
def test_invalid_blocks_are_rejected_before_fitting(blocks):
    with pytest.raises(regression.RegressionInputError):
        regression.hierarchical_regression(_frame(), "y", blocks)


def test_perfect_fit_never_reports_fake_null_test_or_spurious_significance():
    df = _frame()
    result = regression.hierarchical_regression(df.assign(y=df.x + df.z), "y", [["x"], ["z"]])
    assert result.r_squared == 1 and result.f_p is None and result.f_stat is None
    assert pd.isna(result.block_tests.iloc[-1]["ΔF p"])
    assert result.coef_table["p"].isna().all()
    text = generate_interpretation({"result": result})
    assert "无法判断显著性" in text and "显著预测变量" not in text


def test_inference_uses_unrounded_probability_at_threshold():
    x = np.arange(-4, 5, dtype=float)
    noise = x ** 2 - (x ** 2).mean()
    t = stats.t.isf(.04998 / 2, len(x) - 2)
    y = noise + x * t * np.linalg.norm(noise) / (np.linalg.norm(x) * np.sqrt(len(x) - 2))
    result = regression.linear_regression(pd.DataFrame({"x": x, "y": y}), "y", "x")
    assert result.f_p == pytest.approx(.04998)
    assert "显著预测变量" in generate_interpretation({"result": result})


def test_result_card_uses_real_fields_even_when_r_squared_is_zero():
    result = regression.multiple_regression(_frame(), "y", ["x", "z"])
    card = build_card_from_output({"test_type": "multiple_regression", "result": replace(
        result, r_squared=0., f_stat=0., f_p=1.,
    )})
    assert "R² = 0.000" in card.apa_text and "F = 0.000" in card.apa_text
    assert "N = 8" in card.apa_text


def test_quality_report_separates_infinity_from_nulls_and_checks_finite_values():
    from src.analysis.data_quality import data_quality_check

    df = pd.DataFrame({"x": [1., 2., 3., 4., np.inf, -np.inf, np.nan],
                       "z": [np.inf] * 7})
    report = data_quality_check(df, check_normality=True)
    assert report.missing_cols == ["x"] and report.n_complete == 6
    assert any("2 个无穷值" in warning for warning in report.warnings)
    assert "z" not in report.normality_checks
    assert report.normality_checks["x"]["statistic"] == round(stats.shapiro([1, 2, 3, 4]).statistic, 4)
    assert np.isinf(df["z"]).all()


def _balanced_frame():
    x = np.arange(1., 13.)
    z = np.array([0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1, 0])
    return pd.DataFrame({"x": x, "z": z, "y": 2 * x + z + 1e-9 * (x - 6) ** 2})


@pytest.mark.parametrize("offset", [0, 500, 1e9])
def test_shift_does_not_turn_roundoff_into_significance_or_influential_cases(offset):
    df = _balanced_frame()
    output = runner.run_analysis(df.assign(y=offset + 2 * df.x), AnalysisPlan("linear_regression", ["y"], ["x"]))
    result = output["result"]
    assert result.f_p is None and result.f_stat is None
    assert result.coef_table["p"].isna().all()
    assert result.diagnostics[["Cook's D", "学生化删除残差"]].isna().all().all()
    assert not result.high_influence_cases
    assert "显著预测变量" not in generate_interpretation(output)
    card = build_card_from_output(output)
    assert "简单线性回归" in card.apa_text and "显著" not in card.apa_text


def test_near_perfect_fit_preserves_residual_inference_and_nonzero_uncertainty():
    import statsmodels.api as sm
    from src.output.apa_tables import regression_result_table

    df = _balanced_frame()
    full = sm.OLS(df.y, sm.add_constant(df[["x", "z"]])).fit()
    reduced = sm.OLS(df.y, sm.add_constant(df[["x"]])).fit()
    expected_f, expected_p, _ = full.compare_f_test(reduced)
    assert expected_f == pytest.approx(5.7022e16, rel=1e-5)
    assert expected_p == pytest.approx(2.01685e-72, rel=1e-5, abs=0)
    result = regression.hierarchical_regression(df, "y", [["x"], ["z"]])
    block = result.block_tests.iloc[-1]
    assert block["ΔF"] == pytest.approx(expected_f)
    assert block["ΔF p"] == pytest.approx(expected_p, rel=1e-12, abs=0)
    assert block["Cohen's f² (ΔR²)"] == pytest.approx(expected_f / full.df_resid)
    for fitted in [result, regression.multiple_regression(df, "y", ["x", "z"])]:
        assert fitted.f_p is not None and fitted.f_stat > 0
        assert fitted.f2_effect_sizes.iloc[-1]["Cohen's f²"] == pytest.approx(full.ess / full.ssr)
        np.testing.assert_allclose(fitted.coef_table["SE"], full.bse, atol=0)
        np.testing.assert_allclose(fitted.coef_table["t"], full.tvalues, atol=0)
        assert all(float(row["SE"]) > 0 for row in regression_result_table(fitted).rows)
    card = build_card_from_output({"result": result, "test_type": "hierarchical_regression"})
    assert "第2步" in card.apa_text and "ΔF" in card.apa_text and "p < .001" in card.apa_text


def test_vif_uses_intercept_and_is_invariant_to_shifts():
    df = _balanced_frame()
    for shift in (0, 100):
        result = regression.multiple_regression(df.assign(x=df.x + shift, z=df.z + shift), "y", ["x", "z"])
        np.testing.assert_allclose(result.vif_table["VIF"], [1., 1.])
        assert "共线性" not in generate_interpretation({"result": result})


def test_small_slope_is_not_rounded_away_in_data_apa_or_interpretation():
    from src.output.apa_tables import regression_result_table

    x = np.arange(-5., 6.)
    df = pd.DataFrame({"x": x * 1e5, "y": x * 2 + np.sin(x)})
    output = runner.run_analysis(df, AnalysisPlan("linear_regression", ["y"], ["x"]))
    result = output["result"]
    ref = stats.linregress(df.x, df.y)
    row = result.coef_table.iloc[1]
    assert row["B"] == pytest.approx(ref.slope, rel=1e-12, abs=0)
    assert row["SE"] == pytest.approx(ref.stderr, rel=1e-12, abs=0)
    apa = regression_result_table(result).rows[1]
    assert float(apa["B"]) > 0 and float(apa["SE"]) > 0
    assert f"B={ref.slope:.5g}" in generate_interpretation(output)
    assert "p < .001" in build_card_from_output(output).apa_text


def test_last_one_variable_block_matches_coefficient_probability_near_cutoff():
    from src.output.apa_tables import regression_result_table

    df = _balanced_frame()
    design = np.column_stack([np.ones(len(df)), df.x, df.z])
    noise = df.x.to_numpy() ** 2
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    t = stats.t.isf(.04998 / 2, 9)
    df["y"] = df.x + noise + df.z * t * np.linalg.norm(noise) / (np.linalg.norm(df.z) * 3)
    result = regression.hierarchical_regression(df, "y", [["x"], ["z"]])
    assert result.block_tests.iloc[-1]["ΔF p"] == pytest.approx(.04998)
    assert result.block_tests.iloc[-1]["ΔF p"] == pytest.approx(result.coef_table.iloc[-1]["p"])
    assert regression_result_table(result).rows[-1]["p"] == ".04998"
    card = build_card_from_output({"result": result, "test_type": "hierarchical_regression"})
    assert "p = 0.04998" in card.apa_text


@pytest.mark.parametrize("dvs, ivs", [(["y", "z"], ["x"]), (["y"], ["x", "z"])])
def test_simple_model_rejects_extra_variables_instead_of_silently_dropping_them(dvs, ivs):
    output = runner.run_analysis(_frame(), AnalysisPlan("linear_regression", dvs, ivs))
    assert output["result"] is None
    assert any(e["severity"] == "error" and "一个因变量和一个自变量" in e["message"] for e in output["errors"])


def test_card_uses_fitted_variables_even_if_plan_changes_later():
    plan = AnalysisPlan("linear_regression", ["y"], ["x"])
    output = runner.run_analysis(_frame(), plan)
    plan.independent_vars.append("z")
    plan.dependent_vars[0] = "other"
    card = build_card_from_output(output)
    assert card.variables["dependent"] == ["y"]
    assert card.variables["independent"] == ["x"]
    assert "other" not in card.apa_text and "z" not in card.apa_text


@pytest.mark.parametrize("method, label, count", [
    ("linear_regression", "简单线性回归", 1),
    ("multiple_regression", "多元回归", 2),
    ("hierarchical_regression", "层次回归最终模型", 2),
])
def test_main_result_panel_shows_real_model_and_all_coefficients(method, label, count):
    from streamlit.testing.v1 import AppTest

    ui = AppTest.from_string(f"""
import streamlit as st
import numpy as np
import pandas as pd
from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.output.formatter import format_result_summary
from src.ui.renderers import render_result_table
st.session_state.output_language = "zh"
x = np.arange(-5., 6.)
df = pd.DataFrame(dict(x=x * 1e5, z=x ** 2, y=x * 2 + np.sin(x)))
method = {method!r}
ivs = ["x"] if method == "linear_regression" else ["x", "z"]
blocks = [["x"], ["z"]] if method == "hierarchical_regression" else []
output = run_analysis(df, AnalysisPlan(method, ["y"], ivs, blocks=blocks))
st.text(format_result_summary(output))
render_result_table(output["result"])
""", default_timeout=30).run()
    assert not ui.exception
    summary = ui.text[0].value
    assert label in summary and "N = 11" in summary and "调整 R²" in summary and "p < .001" in summary
    assert len(ui.dataframe) == count
    coefs = ui.dataframe[0].value
    assert {"B", "SE", "t", "p"} <= set(coefs)
    assert 0 < coefs.iloc[1]["SE"] < .0005 and 0 < coefs.iloc[1]["B"] < .0005
    if method != "linear_regression":
        assert coefs["变量"].tolist() == ["常量", "x", "z"]
        assert coefs.iloc[-1]["p"] > .05
        assert ("VIF" if method == "multiple_regression" else "ΔF p") in ui.dataframe[1].value


def test_large_intercept_still_allows_resolvable_noise_and_english_summary(monkeypatch):
    from src.output import formatter

    monkeypatch.setattr(formatter, "_lang", lambda: "en")
    df = _balanced_frame()
    fit = regression.linear_regression(df.assign(y=1e9 + 2 * df.x + 1e-5 * df.z), "y", "x")
    assert fit.f_p is not None and fit.coef_table.iloc[1]["SE"] > 0
    assert "Simple linear regression" in formatter.format_result_summary({"result": fit})
    exact = regression.linear_regression(df.assign(y=1e9 + 2 * df.x), "y", "x")
    assert "F test unavailable" in formatter.format_result_summary({"result": exact})
