"""Bootstrap preferences survive runner, outputs, figures and reproducibility exports."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.advanced import (mediation_analysis, serial_mediation_analysis,
    moderated_mediation_analysis, MediationInputError)
from src.analysis.bootstrap_interval import interval, excludes_zero
from src.analysis.runner import run_analysis, _snapshot_prefix
from src.analysis.result_card import build_card_from_output
from src.parser.intent_resolver import AnalysisPlan
from src.output.apa_tables import generate_tables_from_card
from src.output.code_exporter import generate_reproducible_code
from src.visualization.charts import mediation_interval_plot, conditional_indirect_plot, mediation_diagram


def data():
    x, v, w, u, c, e = np.random.default_rng(879).normal(size=(6,65))
    m = .36*x + v + .3*w*x
    q = .2*x + .55*m + u
    y = .2*x+.6*m+.22*q+.2*w*m + e
    return pd.DataFrame(dict(X=x, M=m, Q=q, W=w, C=c, Y=y))


def plan_for(family="mediation", confidence=.99, seed=0, method="percentile"):
    m = {"mediation":["X","M"],"serial_mediation":["X","M","Q"],"moderated_mediation":["X","M","W"]}[family]
    plan = AnalysisPlan(test_type=family, independent_vars=m, dependent_vars=["Y"], covariates=["C"],
                        confidence_level=confidence, n_bootstrap=53, bootstrap_seed=seed)
    plan.bootstrap_method = method
    plan.process_model="model7"
    return plan


@pytest.mark.parametrize("family", ["mediation","serial_mediation","moderated_mediation"])
@pytest.mark.parametrize("method", ["bc","percentile"])
def test_runner_level_method_and_seed_reach_actual_interval_and_reporting(family,method):
    df=data()
    plan=plan_for(family,method=method)
    result=run_analysis(df,plan)
    r=result["result"]
    assert r is not None and r.confidence_level == .99 and r.bootstrap_method==method
    assert r.bootstrap_seed==0
    kwargs=dict(covariates=["C"],n_bootstrap=53,seed=0,confidence=.99,method=method)
    if family=="mediation":
        direct=mediation_analysis(df,"X","M","Y",**kwargs)
        assert "CI99" in r.coef_table and "CI95" not in r.coef_table
        assert any("99% CI" in a.text for a in mediation_diagram(r.coef_table,r.bootstrap_ci).layout.annotations)
    elif family=="serial_mediation":
        direct=serial_mediation_analysis(df,"X",["M","Q"],"Y",**kwargs)
        assert "99%" in r.warning and "99%" in r.contrasts["置信水平"].values
    else:
        direct=moderated_mediation_analysis(df,"X","M","Y","W",**kwargs)
        assert "99%" in r.warning and "99%" in r.imm_table["置信水平"].values
    pd.testing.assert_frame_equal(direct.bootstrap_ci, r.bootstrap_ci)
    assert set(r.bootstrap_ci["尝试次数"])=={53}
    small=run_analysis(df,plan_for(family,confidence=.90,method=method))["result"]
    different=run_analysis(df,plan_for(family,seed=42,method=method))["result"]
    assert not different.bootstrap_ci["CI上限"].equals(r.bootstrap_ci["CI上限"])
    assert (small.bootstrap_ci["CI下限"] >= r.bootstrap_ci["CI下限"]).all()
    assert (small.bootstrap_ci["CI上限"] <= r.bootstrap_ci["CI上限"]).all()
    assert not small.bootstrap_ci["CI下限"].equals(r.bootstrap_ci["CI下限"])
    card=build_card_from_output(result)
    assert "99%" in card.apa_text and "95%" not in card.apa_text
    tables=generate_tables_from_card(dict(method=family,result=r))
    assert any("99%" in table.note for table in tables)
    assert not any("95%" in table.note for table in tables)
    if family=="moderated_mediation":
        plot=conditional_indirect_plot(r.conditional_indirect,"W")
    else:
        plot=mediation_interval_plot(r.bootstrap_ci)
    assert "99%" in plot.layout.title.text and "95%" not in plot.layout.title.text
    snippets = generate_reproducible_code(plan,file_name="test.csv")
    assert "seed=0" in snippets["python"] and "confidence=0.99" in snippets["python"]
    assert f"method='{method}'" in snippets["python"] and "covariates=['C']" in snippets["python"]
    assert "99%" in snippets["r"] and "95%" in snippets["r"]
    compile(snippets["python"],"export","exec")


@pytest.mark.parametrize("family", ["mediation","serial_mediation","moderated_mediation"])
@pytest.mark.parametrize("field,value", [("confidence_level",1.),("bootstrap_seed",-1),
                                         ("n_bootstrap",0),("n_bootstrap",1.2),("bootstrap_method","other")])
def test_invalid_interval_settings_never_revert_to_defaults(family,field,value):
    p=plan_for(family)
    setattr(p,field,value)
    r=run_analysis(data(),p)
    assert any(x["severity"]=="error" for x in r["errors"]) and r.get("result") is None


def test_mid_rank_symmetric_ties_and_percentile_interpolation():
    x=[-1., -1.,0.,0.,0.,1.,1.]
    assert interval(x,0.,.90,"bc")==pytest.approx((-1.,1.))
    y=np.array([-2.,-1.,1.,4.,10.])
    assert interval(y,0.,.8,"percentile")==pytest.approx((-1.6,7.6))
    assert excludes_zero(1e-214,1e-212)
    assert excludes_zero(-1e-212,-1e-214)
    assert not excludes_zero(0.,2.) and not excludes_zero(-2.,0.)


def test_binary_text_moderator_does_not_turn_missing_into_the_first_level():
    df=data()
    df["W"]=np.where(df.W<0,"a","b")
    df.loc[[0,2,4],"W"]=None
    r=moderated_mediation_analysis(df,"X","M","Y","W",n_bootstrap=35,seed=0)
    assert dict(r.model_summary.values)["有效样本 N"]==62
    assert "3" in r.missing_warning


def test_bootstrap_settings_belong_to_snapshot_identity():
    df=data()
    choices=[plan_for(),plan_for(seed=42),plan_for(method="bc"),plan_for(confidence=.90)]
    extra=plan_for();extra.n_bootstrap=99;choices.append(extra)
    assert len({_snapshot_prefix(df,p) for p in choices})==len(choices)


def test_meta_snapshot_and_export_match_model_and_column_choices():
    df=data()
    p=AnalysisPlan(test_type="meta_analysis",confidence_level=.90,
                   meta_cols=dict(effect_col="M",se_col="C",model="random",effect_type="g"))
    first=_snapshot_prefix(df,p)
    snippets=generate_reproducible_code(p,file_name="test.csv")
    assert "model='random'" in snippets["python"] and "confidence=0.9" in snippets["python"]
    assert "effect_col='M'" in snippets["python"] and "se_col='C'" in snippets["python"]
    assert '"DL"' in snippets["r"] and "level = 90" in snippets["r"]
    compile(snippets["python"],"export","exec")
    p.meta_cols["model"]="reml"
    assert first!=_snapshot_prefix(df,p)


def test_interactive_mediation_uses_the_requested_settings():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import numpy as np
import pandas as pd
import streamlit as st
from src.ui.analysis_studio import render_structured_modeler
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
x,m,e = np.random.default_rng(12).normal(size=(3,40))
data = pd.DataFrame(dict(Y=x*.25+m*.5+e,X=x,M=m+x*.3))
plan = render_structured_modeler(data)
if plan:
    output = run_analysis(data, plan)
    r = output['result']
    st.markdown(build_card_from_output(output).apa_text)
    st.code(f"{r.bootstrap_seed}, {r.bootstrap_method}, {r.bootstrap_ci.iloc[0]['尝试次数']}")
""",default_timeout=20).run()
    assert not app.exception
    group=app.selectbox(key="_studio_group")
    group.select(next(i for i in group.options if "中介与调节" in i)).run()
    assert not app.exception
    app.select_slider(key="_st_conf").set_value(.99)
    app.selectbox(key="_st_boot_method").select("percentile")
    app.number_input(key="_st_boot_n").set_value(51)
    app.number_input(key="_st_boot_seed").set_value(0)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception
    assert any("99% CI" in p.value and "百分位" in p.value for p in app.markdown)
    assert any("0, percentile, 51" in p.value for p in app.code)


@pytest.mark.parametrize("family", ["mediation","covariate","serial_mediation","moderated_mediation"])
def test_rank_deficient_draws_are_excluded_even_when_no_variable_is_constant(family):
    df=data()
    # A single observation separates two otherwise identical predictors.
    observed=df.index[0]
    if family=="moderated_mediation":
        df["W"]=df["X"]
        df.loc[observed,"W"]+=2.
        result=moderated_mediation_analysis(df,"X","M","Y","W",n_bootstrap=53,seed=97)
    else:
        df["M"]=df["X"]
        df.loc[observed,"M"]+=2.
        if family=="serial_mediation":
            result=serial_mediation_analysis(df,"X",["M","Q"],"Y",n_bootstrap=53,seed=97)
        else:
            result=mediation_analysis(df,"X","M","Y",covariates=(["C"] if family=="covariate" else None),
                                      n_bootstrap=53,seed=97)
    rng=np.random.default_rng(97)
    expected=sum(observed in rng.integers(0,len(df),len(df)) for _ in range(53))
    assert 2 < expected < 53
    assert set(result.bootstrap_ci["Bootstrap n"])=={expected}
    assert str(53-expected) in result.missing_warning


@pytest.mark.parametrize("family", ["serial_mediation", "moderated_mediation"])
def test_no_invalid_interval_becomes_zero_in_saved_result(family):
    output=run_analysis(data(),plan_for(family))
    r=output["result"]
    frame=r.imm_table if family=="moderated_mediation" else r.bootstrap_ci
    frame["CI下限"]=np.nan
    card=build_card_from_output(output)
    assert not card.effect_sizes
    assert "无法" in card.plain_language_summary
    assert "nan" not in card.apa_text


def test_moderated_paths_with_interaction_names_are_not_overwritten():
    df=data()
    a=moderated_mediation_analysis(df,"X","M","Y","W",model_type="model59",n_bootstrap=53,seed=13)
    b=moderated_mediation_analysis(df.rename(columns={"X":"XW","M":"MW"}),"XW","MW","Y","W",
                                    model_type="model59",n_bootstrap=53,seed=13)
    pd.testing.assert_frame_equal(a.conditional_indirect,b.conditional_indirect)
    assert a.effect_size==pytest.approx(b.effect_size)


@pytest.mark.parametrize("kind", ["model7","model8","model14","model15","model58","model59"])
def test_binary_effect_is_the_difference_of_the_two_observed_groups(kind):
    df=data()
    df["W"]=np.where(df.W<-.35,"组甲","组乙")
    result=moderated_mediation_analysis(df,"X","M","Y","W",model_type=kind,n_bootstrap=37,seed=21)
    conditional=result.conditional_indirect
    assert set(conditional["W 水平"])=={"组甲","组乙"}
    first,second=conditional["条件间接效应 (β)"]
    assert result.effect_size==pytest.approx(second-first)
    assert "组甲" in result.effect_size_name and "组乙" in result.effect_size_name
    assert "组甲" in result.warning


def test_nonlinear_difference_is_not_presented_as_an_omnibus_index():
    r=moderated_mediation_analysis(data(),"X","M","Y","W",model_type="model59",n_bootstrap=45)
    assert "整体" in r.warning and "差" in r.warning
    assert "IMM" not in r.effect_size_name
