"""Independent residual and mean checks for a single common-slope ANCOVA model."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.advanced import ancova
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown
from src.parser.intent_resolver import AnalysisPlan


def example():
    x = np.array([0, 1, 2, 3, 6, 7, 8, 9], dtype=float)
    y = 4 + 2*x + np.repeat([0, 3], 4) + np.tile([1, -1, -1, 1], 2)
    return pd.DataFrame({"y": y, "g": ["01"] * 4 + ["1"] * 4, "x": x})


def test_known_common_slope_not_raw_or_separate_group_fit():
    df = example()
    r = ancova(df, "y", "g", ["x"])
    assert r.coef_table["原始均值"].tolist() == pytest.approx([7, 22])
    # At the overall x mean 4.5 the conditional means are 13 and 16.
    assert r.coef_table["调整后均值"].tolist() == pytest.approx([13, 16])
    assert r.coef_table["组别"].tolist() == ["01", "1"]
    assert (r.df_between, r.df_within, r.n_used) == (1, 5, 8)
    assert r.model_summary.iloc[-1]["平方和(SS)"] == pytest.approx(8)
    assert "外推" in r.warning
    # Opposite within-group trends, pooled slope unchanged.
    df["y"] += np.tile([-1.5, -.5, .5, 1.5], 2) * np.repeat([-1., 1.], 4)
    assert ancova(df, "y", "g", ["x"]).coef_table["调整后均值"].tolist() == pytest.approx([13, 16])


@pytest.mark.parametrize("scale", [1e-8, 1., 1e8])
def test_nonformula_column_names_multiple_controls_and_adjusted_inference(scale):
    rng = np.random.default_rng(607)
    g = np.repeat([1, 7, 10], [13, 17, 19])
    x, z, err = rng.normal(size=(3, len(g)))
    x += g/4
    y = 4 + x - .8*z + .22*g + err
    df = pd.DataFrame({"总 分'": y, "组 + 别": g, "C": z, "上次(分) + Q": x*scale})
    r = ancova(df, "总 分'", "组 + 别", ["C", "上次(分) + Q"])
    ind = (g[:, None] == np.unique(g)).astype(float)
    def fit(mat):
        b = np.linalg.lstsq(mat, y, rcond=None)[0]
        return b, np.sum((y-mat@b)**2)
    beta, full = fit(np.column_stack((ind, x-x.mean(), z-z.mean())))
    _, reduced = fit(np.column_stack((np.ones(len(g)), x, z)))
    f = (reduced-full)/2/(full/44)
    np.testing.assert_allclose(r.coef_table["调整后均值"], beta[:3], atol=1e-10)
    assert r.f_statistic == pytest.approx(f, rel=1e-10)
    assert r.p_value == pytest.approx(stats.f.sf(f, 2, 44), rel=1e-10)
    assert r.effect_size == pytest.approx(1-full/reduced, rel=1e-10)


@pytest.mark.parametrize("case", ["repeated", "empty", "collinear", "perfect", "one", "saturated"])
def test_unidentifiable_models_never_report_fallback_means(case):
    df = example()
    covs = ["x"]
    if case == "repeated": covs += ["x"]
    if case == "empty": covs = []
    if case == "collinear": df["x"] = np.repeat([1, 2], 4)
    if case == "perfect": df["y"] = 2*df.x + np.repeat([3, 5], 4)
    if case == "one": df["g"] = "same"
    if case == "saturated": df = df.iloc[[0, 1, 6]]
    with pytest.raises(ValueError):
        ancova(df, "y", "g", covs)


def test_runner_card_text_and_answers_use_same_sample_and_threshold():
    df = example()
    df.loc[8] = [127, "01", np.nan]
    df.loc[9] = [127, "  ", 1]
    df.loc[10] = [127, "1", np.inf]
    plan = AnalysisPlan("ancova", ["y"], ["g"], covariates=["x"],
                        missing_strategy="pairwise", confidence_level=.90)
    out = run_analysis(df, plan)
    r = out["result"]
    assert r is not None and r.n_used == out["descriptive"]["N"].sum() == 8
    from src.analysis.runner import chart_frame
    from src.output.reasoning import generate_reasoning
    assert len(chart_frame(df, out)) == 8
    req = generate_reasoning(out).data_requirements[0]
    assert not req.passed and "尚未检验" in req.result
    card = build_card_from_output(out)
    assert card.effect_sizes == [{"name": "η²p", "value": r.effect_size}]
    assert any("外推" in w for w in card.warnings)
    qa = render_qa_as_markdown(generate_defense_qa(plan, out, {"sample_size": 999}))
    for text in [card.apa_text, generate_interpretation(out), format_result_summary(out), qa]:
        assert "F(1, 5)" in text and "η²p" in text and "90%" in text
        assert "未达显著" in text if r.p_value >= .1 else "差异显著" in text
    assert "13.000" in qa and "16.000" in qa and "N = 8" in qa
    assert "n ≥ 30" not in qa and "r > .30" not in qa and "999" not in qa


def test_zero_group_effect_is_valid_and_retains_full_precision():
    df = example()
    df["x"] = np.tile([-3., -1., 1., 3.], 2)
    df["y"] = np.tile([0., 1., 2., 5.], 2)
    out = run_analysis(df, AnalysisPlan("ancova", ["y"], ["g"], covariates=["x"]))
    r = out["result"]
    assert r.f_statistic == pytest.approx(0, abs=1e-20)
    assert r.p_value == pytest.approx(1.)
    assert "未达显著" in build_card_from_output(out).apa_text


def test_saved_summary_and_rendered_tables_retain_adjustment_values():
    from streamlit.testing.v1 import AppTest
    from src.output.result_tables import saved_details

    result = ancova(example(), "y", "g", ["x"])
    tables = saved_details({"result": result})
    assert "回归系数" not in tables
    assert tables["调整位置"].iloc[0].tolist() == ["x", 4.5]
    assert tables["调整后均值"]["调整后均值"].tolist() == pytest.approx([13., 16.])
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from src.ui.renderers import render_result_table\n"
        "render_result_table(st.session_state.fit)\n", default_timeout=20)
    app.session_state.fit = result
    app.run()
    assert not app.exception
    assert any("外推" in item.value for item in app.warning)
    assert app.dataframe[1].value["调整后均值"].tolist() == pytest.approx([13., 16.])


def test_missing_result_omits_unverified_sample_and_test_claims():
    qa = render_qa_as_markdown(generate_defense_qa(None, {"test_type": "ancova", "result": None},
                                                 {"sample_size": 980}))
    assert "未提供" in qa and "差异显著" not in qa and "980" not in qa
