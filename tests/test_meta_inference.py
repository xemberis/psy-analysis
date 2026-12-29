"""Public MetaResult integration, including the legacy rounded fields."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from src.analysis import meta_analysis as meta
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.output.apa_tables import generate_tables_from_card
from src.output.plotly_renderers import plotly_meta_forest
from src.visualization.charts import meta_forest_plot


def sample():
    return pd.DataFrame(dict(y=[.02, .31, -.1, .47, .72, .25],
                             s=[.12, .20, .13, .17, .07, .17], x=[0,1,2,3,4,5]))


@pytest.mark.parametrize("scale", [1., 1e-3, 1e-6, 1e3])
def test_reml_rescales_and_reaches_exact_boundary(scale):
    vals = np.arange(1,5) * .01 * scale
    v = np.full(4, (.001 * scale)**2)
    assert meta._estimate_tau2_reml(vals, v) == pytest.approx(vals.var(ddof=1) - v[0], rel=1e-10, abs=0)
    assert meta._estimate_tau2_reml(np.ones(4)*scale, v) == 0.
    assert meta._estimate_tau2_reml(np.ones(4)*scale, v*np.arange(1,5)) == 0.


@pytest.mark.parametrize("model", ["random", "fixed", "reml"])
@pytest.mark.parametrize("col,value", [("s", -1.),("s", 0.),("s", np.nan),("s", np.inf),("y", np.nan),("y", np.inf)])
def test_invalid_studies_never_enter_pool(model,col,value):
    d = sample()
    d.loc[0,col] = value
    with pytest.raises(ValueError):
        meta.run_meta_analysis(d,"y","s",model=model,generate_plot=False)


@pytest.mark.parametrize("extras", [{"model":"rmle"},{"confidence":0.0},{"confidence":1.},{"confidence":np.nan}])
def test_invalid_options_cannot_silently_change_estimator(extras):
    with pytest.raises(ValueError):
        meta.run_meta_analysis(sample(),"y","s",generate_plot=False,**extras)


@pytest.mark.parametrize("lo,hi", [(.5,.3),(.2,.2),(.1,.9),(float("nan"),.2)])
def test_invalid_input_intervals(lo,hi):
    d = sample().assign(lo=-1., hi=1.)
    d.loc[0,["lo","hi"]] = lo,hi
    with pytest.raises(ValueError):
        meta.run_meta_analysis(d,"y",ci_lower_col="lo",ci_upper_col="hi",generate_plot=False)


@pytest.mark.parametrize("confidence", [.90, .99])
def test_actual_level_propagates_to_narrative_tables_and_both_forest_plots(confidence):
    d = sample()
    p = AnalysisPlan(test_type="meta_analysis", confidence_level=confidence,
                     meta_cols=dict(effect_col="y",se_col="s",model="reml",effect_type="g"))
    output = run_analysis(d,p)
    r = output["result"]
    assert r.confidence == confidence and r.tau_method == "REML"
    z = stats.norm.isf((1-confidence)/2)
    assert r.study_cis[0][1] == pytest.approx(.02+.12*z)
    assert (r.trim_and_fill["ci_upper"] - r.trim_and_fill["ci_lower"]) == pytest.approx(
        2*z*r.trim_and_fill["adjusted_se"], abs=.0004)
    level = f"{confidence:.0%}"
    report = meta.format_meta_report(r)
    assert "REML" in report and "DerSimonian" not in report and level in report and "95% CI" not in report
    card = build_card_from_output(output)
    assert level in card.apa_text
    table = generate_tables_from_card({"method":"meta_analysis", "result":r})[0]
    assert f"{level} CI" in table.columns and f"{level} CI" in table.rows[-1]
    assert level in meta_forest_plot(r).layout.xaxis.title.text
    fig = plotly_meta_forest(r)
    assert level in fig.layout.xaxis.title.text and level in fig.data[0].hovertemplate
    assert "Hedges" in fig.layout.xaxis.title.text


def test_meta_regression_reml_residual_and_standard_errors():
    d = sample()
    d["s"] = .08
    x = np.c_[np.ones(len(d)),d.x]
    b = np.linalg.lstsq(x,d.y,rcond=None)[0]
    expected = np.sum((d.y-x@b)**2)/(len(d)-2)
    r = meta.meta_regression(d,"y","s",["x"],model="reml")
    assert r["tau2_residual"] == pytest.approx(expected - .08**2,abs=5.1e-5)
    fixed = meta.meta_regression(d,"y","s",["x"],model="fixed")
    want = np.sqrt(np.diag(np.linalg.inv(x.T@x)))*.08
    np.testing.assert_allclose(fixed["coef_table"].SE, want,atol=5.1e-5)


def test_reml_unequal_variances_never_substitute_dl():
    from src.analysis.meta_variance import estimate_variance
    d = sample()
    x = np.c_[np.ones(len(d)), d.x]
    actual = meta.meta_regression(d,"y","s",["x"],model="reml")
    other = meta.meta_regression(d,"y","s",["x"],model="random")
    v = estimate_variance(d.y, d.s**2,x)
    assert actual["tau2_residual"] == pytest.approx(v,abs=5.1e-5)
    assert abs(actual["tau2_residual"]-other["tau2_residual"]) > .0001


def test_meta_regression_rejects_rank_loss_and_empty_subgroups():
    with pytest.raises(ValueError):
        meta.meta_regression(sample().assign(x=1),"y","s",["x"],model="reml")
    with pytest.raises(ValueError):
        meta.subgroup_meta_analysis(sample().assign(g="one"),"y","s","g")
    with pytest.raises(ValueError):
        meta.egger_regression_test(np.arange(4.),np.ones(4))


def test_subgroup_q_preserves_units_even_when_rounded_weights_are_zero():
    d=sample().assign(g=["A"]*3+["B"]*3)
    ordinary=meta.subgroup_meta_analysis(d,"y","s","g",model="reml")
    d[["y","s"]] *= 1e-6
    tiny=meta.subgroup_meta_analysis(d,"y","s","g",model="reml")
    assert tiny["q_between"] == pytest.approx(ordinary["q_between"],abs=1e-7)
    assert tiny["q_between"] > 0


def test_card_and_plot_use_unrounded_values():
    d=sample()
    d[["y","s"]] *= 1e-5
    r=meta.run_meta_analysis(d,"y","s",model="reml",generate_plot=False)
    c=build_card_from_output(dict(test_type="meta_analysis",result=r))
    assert c.effect_sizes[0]["value"] > 0
    assert c.effect_sizes[0]["ci_low"] < c.effect_sizes[0]["ci_high"]
    fig=meta_forest_plot(r)
    assert fig.data[0].x[0] == pytest.approx(d.y[0],abs=1e-14)
    assert all(v>0 for v in fig.data[0].error_x.arrayminus)


def test_result_cards_keep_the_real_chi_square_fields():
    from src.analysis.chi_square import chi_square_gof, chi_square_independence
    from src.analysis.result_card import build_card_from_output
    g = chi_square_gof(pd.DataFrame({"x": list("A"*84+"BCDE"*4)}), "x")
    c = build_card_from_output(dict(test_type="chi_square_gof", result=g))
    assert "拟合优度" in c.apa_text and "χ²(4)" in c.apa_text and "Cohen's w" in c.apa_text
    assert c.effect_sizes[0]["ci_low"] > 1 and "p < .001" in c.apa_text
    assert "关联" not in c.plain_language_summary
    frame = pd.DataFrame({"x": [0, 0, 1, 1]*5, "y": [0, 1, 0, 1]*5})
    t = chi_square_independence(frame, "x", "y")
    c = build_card_from_output(dict(test_type="chi_square_independence", result=t))
    assert "χ²(1) = 0.000" in c.apa_text and "Yates" in c.apa_text
    assert c.effect_sizes[0]["value"] == 0 and "区间" in " ".join(c.warnings)


def test_modeler_to_interactive_summary_reads_selected_model_and_level():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from src.ui.analysis_studio import render_structured_modeler
from src.ui.renderers import _render_meta_analysis
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
data = pd.DataFrame(dict(y=[.02, .31, -.1, .47, .72, .25],s=[.12,.20,.13,.17,.07,.17]))
plan = render_structured_modeler(data)
if plan:
    result = run_analysis(data, plan)
    st.markdown(build_card_from_output(result).apa_text)
    _render_meta_analysis(result["result"])
""", default_timeout=25).run()
    assert not app.exception
    select = app.selectbox(key="_studio_group")
    select.select(next(t for t in select.options if "元分析" in t)).run()
    assert not app.exception
    app.selectbox(key="_st_meta_model").select("reml")
    app.select_slider(key="_st_conf").set_value(.99)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception
    assert any("REML" in item.value and "99% CI" in item.value for item in app.markdown)
    assert any("99% CI" in item.delta for item in app.metric)


def test_fixed_effect_confidence_and_heterogeneity_preserve_tail_information():
    r = meta.run_meta_analysis(sample(), "y", "s", model="fixed", generate_plot=False)
    full = r.full_precision()
    weights = 1/sample().s**2
    ref = np.average(sample().y, weights=weights)
    assert full.pooled_effect == pytest.approx(ref, rel=1e-12)
    assert full.p_value == pytest.approx(2*stats.norm.sf(abs(ref)*np.sqrt(weights.sum())), rel=1e-10, abs=0)
    assert 0 < full.q_p_value < .001
    assert "p = 0.0000" not in meta.format_meta_report(r)


@pytest.mark.parametrize("kind,invalid", [
    ("t_n", dict(t=1.3,n1=0,n2=12)),
    ("t_n", dict(t=1.3,n1=4.2,n2=12)),
    ("means_sd", dict(m1=0,m2=1,sd1=-2,sd2=1,n1=4,n2=5)),
    ("r_n", dict(r=.3,n=np.nan)),
    ("or_ci", dict(odds_ratio=2.,ci_lower=.4,ci_upper=1.8)),
])
def test_bad_conversions(kind, invalid):
    with pytest.raises(ValueError):
        meta.convert_to_effect_size(kind, **invalid)


def test_conversion_does_not_round_a_small_se_to_zero():
    z, s = meta.convert_to_effect_size("or_ci",odds_ratio=1.,ci_lower=.99999,ci_upper=1.00001)
    assert z == 0 and 0 < s < 1e-5


def test_reml_truncation_is_explicit_for_homogeneous_studies():
    data = pd.DataFrame(dict(y=[1.,1.,1.,1.],s=[.2,.2,.2,.2]))
    r=meta.run_meta_analysis(data,"y","s",model="reml",generate_plot=False)
    assert r.full_precision().tau_squared==0. and r.egger_test is None
    assert any("Egger" in message for message in r.diagnostics)
    assert r.trim_and_fill["adjusted_effect"]==pytest.approx(1.)
