"""Synthetic, offline regression tests for resampling and its report surfaces."""

import io
from types import SimpleNamespace

import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest
import statsmodels.api as sm

from src.analysis.advanced import _bootstrap_paths, mediation_analysis, MediationInputError
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import _run_mediation
from src.output.apa_tables import mediation_result_table
from src.output.formatter import format_result_summary
from src.output.html_report import build_analysis_html
from src.output.interpretation import generate_interpretation
from src.output.mediation_summary import mediation_summary
from src.output.reasoning import generate_reasoning
from src.output.result_tables import analysis_tables, csv_tables, excel_tables
from src.output.wizard_draft import result_paragraph


def _frame():
    rng = np.random.default_rng(420)
    df = pd.DataFrame(rng.normal(size=(54, 4)), columns=["X", "M1", "M2", "Y"])
    df["M1"] += .45 * df.X
    df["Y"] += .35 * df.M1 + .2 * df.M2
    return df


def _reference(df, steps, seed):
    """Independent reference retaining the prior explicit pandas/OLS operations."""
    rng = np.random.default_rng(seed)
    mediators = list(df.columns[1:-1])
    samples = []
    for _ in range(steps):
        sample = df.iloc[rng.integers(0, len(df), size=len(df))]
        if (sample.nunique() == 1).any():
            continue
        z = sample.copy()
        for col in sample:
            z[col] = (sample[col] - sample[col].mean()) / sample[col].std()
        a = [sm.OLS(z[m], sm.add_constant(z.X)).fit().params["X"] for m in mediators]
        b = sm.OLS(z.Y, sm.add_constant(z[["X", *mediators]])).fit().params
        samples.append([v * b[m] for v, m in zip(a, mediators)])
    return np.asarray(samples)


@pytest.mark.parametrize("cols", [["X", "M1", "Y"], ["X", "M1", "M2", "Y"]])
def test_every_draw_matches_previous_ols_sequence(cols):
    frame = _frame()[cols]
    copy = frame.copy()
    actual = _bootstrap_paths(frame.to_numpy(), 32, 15, None)
    np.testing.assert_allclose(actual, _reference(frame, 32, 15), rtol=1e-12, atol=1e-14)
    pd.testing.assert_frame_equal(frame, copy)


def test_constant_resamples_are_excluded_as_whole_draws():
    frame = _frame()
    frame["X"] = 0.
    frame.loc[0, "X"] = 1.
    expected = _reference(frame, 50, 9)
    assert 0 < len(expected) < 50
    np.testing.assert_allclose(_bootstrap_paths(frame.to_numpy(), 50, 9, None), expected,
                               rtol=1e-12, atol=1e-14)
    result = mediation_analysis(frame, "X", ["M1", "M2"], "Y", n_bootstrap=50, seed=9)
    assert result.bootstrap_ci["Bootstrap n"].tolist() == [len(expected)] * 3
    assert result.bootstrap_ci["尝试次数"].tolist() == [50] * 3
    assert f"排除 {50 - len(expected)} 次" in result.missing_warning
    assert f"有效 {len(expected)} / 尝试 50 次" in result.model_summary.iloc[-1]["值"]


def test_failed_ols_is_never_substituted_with_zero(monkeypatch):
    data = _frame()
    expected = _reference(data, 9, 33)
    original = sm.OLS
    calls = []

    def fail_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("synthetic singular fit")
        return original(*args, **kwargs)

    monkeypatch.setattr(sm, "OLS", fail_first)
    np.testing.assert_allclose(_bootstrap_paths(data.to_numpy(), 9, 33, None), expected[1:],
                               rtol=1e-12, atol=1e-14)


def test_zero_successful_draws_stop_even_with_progress():
    ticks = []
    with pytest.raises(MediationInputError, match="所有重采样"):
        _bootstrap_paths(np.ones((40, 3)), 1000, 4, lambda *args: ticks.append(args))
    assert ticks == [(500, 1000), (1000, 1000)]


@pytest.mark.parametrize("value", [0, np.inf, -np.inf, np.nan])
def test_impossible_results_propagate_to_runner_and_block_export(value):
    frame = _frame()
    frame["Y"] = value
    output = {"errors": [], "test_type": "mediation"}
    _run_mediation(frame, SimpleNamespace(independent_vars=["X", "M1"], dependent_vars=["Y"]), output)
    assert "result" not in output
    assert output["errors"][0]["severity"] == "error"
    assert "无法计算" in output["errors"][0]["message"]
    with pytest.raises(ValueError, match="未完成"):
        analysis_tables(output)


@pytest.mark.parametrize("m,steps", [("X", 10), ("missing", 10), ([], 10), ("M1", 0), ("M1", True)])
def test_invalid_configuration_fails_before_fitting(m, steps):
    with pytest.raises(MediationInputError):
        mediation_analysis(_frame(), "X", m, "Y", n_bootstrap=steps)


def test_real_result_reaches_summary_card_and_all_exports():
    result = mediation_analysis(_frame(), "X", ["M1", "M2"], "Y", n_bootstrap=23)
    output = {"test_type": "mediation", "result": result}
    card = build_card_from_output(output)
    assert len(card.effect_sizes) == 3
    assert "23 valid bootstrap samples" in mediation_summary(result, en=True)
    for text in (mediation_summary(result), format_result_summary(output), result_paragraph(output),
                 generate_interpretation(output), card.apa_text, build_analysis_html(output)):
        assert "M1" in text and "M2" in text and "总间接效应" in text
        assert "23" in text and "5000" not in text
    assert "23 valid bootstrap samples" in mediation_result_table(result)[-1].note
    assert "有效 23 次" in generate_reasoning(output).data_requirements[-1].result
    tables = analysis_tables(output)
    pd.testing.assert_frame_equal(tables["Bootstrap 区间"], result.bootstrap_ci)
    assert "Bootstrap 区间" in csv_tables(tables).decode("utf-8-sig")
    workbook = load_workbook(io.BytesIO(excel_tables(tables)))
    assert list(workbook["Bootstrap 区间"].values)[-1][4:6] == (23, 23)


@pytest.mark.parametrize("parallel", [False, True])
def test_charts_show_only_observed_paths_and_exact_interval_endpoints(monkeypatch, parallel):
    from src.analysis import advanced
    from src.visualization.charts import build_result_charts
    from src.ui.undergrad_wizard import _build_figure_specs

    frame = _frame()
    mediators = ["M1", "M2"] if parallel else ["M1"]
    result = mediation_analysis(frame, "X", mediators, "Y", n_bootstrap=23)
    result.bootstrap_ci.loc[0, ["CI下限", "CI上限"]] = [0.00012, 0.00013]
    before = result.bootstrap_ci.copy()
    monkeypatch.setattr(advanced, "mediation_analysis", lambda *args, **kw: result)
    output = {"test_type": "mediation", "errors": []}
    _run_mediation(frame, SimpleNamespace(independent_vars=["X", *mediators], dependent_vars=["Y"]), output)
    monkeypatch.setattr(advanced, "mediation_analysis", lambda *_: pytest.fail("绘图不可重新执行检验"))
    charts, skipped = build_result_charts(output["charts_data"], frame)
    specs = _build_figure_specs(output, {}, {"df": frame})
    assert not skipped and len(charts) == len(specs) == (1 if parallel else 2)
    assert [s["chart_type"] for s in specs] == [chart[1] for chart in charts]
    assert all(s["variables"] == ["X", *mediators, "Y"] for s in specs)
    if not parallel:
        path = charts[0][0]
        annotations = [a.text for a in path.layout.annotations]
        assert f"a = {result.coef_table.iloc[2]['β']:.3f}" in annotations
        assert any("0.00012" in label for label in annotations)
        assert len([a for a in path.layout.annotations if a.showarrow]) == 3
    interval = charts[-1][0]
    assert "有效 23 次" in interval.layout.title.text
    assert interval.data[0].x[:3] == (0.00012, 0.00013, None)
    assert list(interval.data[1].x) == before["β"].tolist()
    assert list(interval.layout.yaxis.ticktext) == before["效应"].tolist()
    pd.testing.assert_frame_equal(result.bootstrap_ci, before)


def test_invalid_intervals_and_incomplete_paths_do_not_generate_zeros():
    from src.visualization.charts import mediation_interval_plot, mediation_diagram

    result = mediation_analysis(_frame(), "X", ["M1", "M2"], "Y", n_bootstrap=12)
    result.bootstrap_ci.loc[0, "CI下限"] = np.nan
    interval = mediation_interval_plot(result.bootstrap_ci)
    assert len(interval.data[1].x) == 2 and "1 个区间" in interval.layout.title.text
    with pytest.raises(ValueError, match="缺少有效"):
        mediation_interval_plot(result.bootstrap_ci.iloc[:1])
    with pytest.raises(ValueError, match="单中介路径"):
        mediation_diagram(result.coef_table, result.bootstrap_ci)
    with pytest.raises(ValueError, match="缺少完整"):
        mediation_diagram(result.coef_table.iloc[:2], result.bootstrap_ci)


def test_legacy_unavailable_interval_cannot_be_described_as_not_significant():
    result = mediation_analysis(_frame(), "X", "M1", "Y", n_bootstrap=12)
    result.bootstrap_ci.loc[0, "CI下限"] = np.nan
    result.bootstrap_ci.loc[0, "判断"] = "⚠ 不显著"
    result.warning = "⚠ 不显著"
    output = {"test_type": "mediation", "result": result}
    for text in (mediation_summary(result), generate_interpretation(output),
                 build_card_from_output(output).to_markdown(), build_analysis_html(output)):
        assert "缺少有效" in text
        assert "不显著" not in text
    assert analysis_tables(output)["Bootstrap 区间"].iloc[0]["判断"] == "无法计算"
    assert mediation_result_table(result)[-1].rows[0]["判断"] == "无法计算"
    assert result.bootstrap_ci.iloc[0]["判断"] == "⚠ 不显著"


def test_nonzero_interval_endpoint_is_preserved_in_apa_table_and_text(monkeypatch):
    from src.analysis import advanced

    monkeypatch.setattr(advanced, "_bootstrap_paths", lambda *args: np.array([[.00012], [.00012]]))
    result = mediation_analysis(_frame(), "X", "M1", "Y", n_bootstrap=2)
    assert result.bootstrap_ci.iloc[0]["CI下限"] == pytest.approx(.00012)
    assert "0.00012" in mediation_summary(result)
    markdown = build_card_from_output({"result": result, "test_type": "mediation"}).to_markdown()
    assert "CI [0.000, 0.000]" not in markdown
    assert mediation_result_table(result)[-1].rows[0]["CI下限"] == "0.00012"


def test_render_mediation_displays_intervals_and_supporting_tables():
    from streamlit.testing.v1 import AppTest

    ui = AppTest.from_string("""
import numpy as np
import pandas as pd
from src.analysis.advanced import mediation_analysis
from src.ui.renderers import render_result_table
frame = pd.DataFrame(np.random.default_rng(5).normal(size=(40, 3)), columns=['x', 'm', 'y'])
render_result_table(mediation_analysis(frame, "x", "m", "y", n_bootstrap=15))
""", default_timeout=30).run()
    assert not ui.exception
    assert len(ui.dataframe) == 3
    assert ui.dataframe[0].value.iloc[0]["Bootstrap n"] == 15
    assert "CI95" in ui.dataframe[1].value
    assert "有效 15 / 尝试 15 次" in ui.dataframe[2].value.iloc[-1]["值"]
