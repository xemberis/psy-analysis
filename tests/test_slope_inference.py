"""Observed-level conditional regressions compared with independently re-centered OLS."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
import statsmodels.api as sm

from src.analysis.advanced import moderation_analysis,compute_johnson_neyman
from src.analysis.slope_inference import crossings,pointwise
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.parser.intent_resolver import AnalysisPlan
from src.output.apa_tables import moderation_result_table
from src.output.code_exporter import generate_reproducible_code
from src.output.interpretation import generate_interpretation
from src.visualization.charts import johnson_neyman_plot,simple_slopes_plot


def sample(desired_p=.032):
    x,w,c,e=np.random.default_rng(617).normal(size=(4,87))
    x=40+7*x
    w=13+2*w
    c=5+c
    a=x-x.mean()
    b=w-w.mean()
    mat=np.stack([np.ones(len(x)),a,b,a*b,c],axis=1)
    resid=e-mat@np.linalg.lstsq(mat,e,rcond=None)[0]
    df=len(x)-mat.shape[1]
    se=(resid@resid/df*np.linalg.inv(mat.T@mat)[3,3])**.5
    y=50+.2*a+.7*b+stats.t.isf(desired_p/2,df)*se*a*b+.3*c+resid
    return pd.DataFrame(dict(投入=x,支持=w,年龄=c,成绩=y))


def plan(level):
    return AnalysisPlan(test_type="moderation",independent_vars=["投入","支持"],
                        covariates=["年龄"],dependent_vars=["成绩"],confidence_level=level)


def ref(df,value):
    x=df.投入-df.投入.mean()
    w=df.支持-value
    Z=np.column_stack((np.ones(len(df)),x,w,x*w,df.年龄))
    return sm.OLS(df.成绩.to_numpy(),Z).fit()


@pytest.mark.parametrize("conf", [.90,.95,.99])
def test_interaction_and_jn_confidence_from_real_runner(conf):
    df=sample()
    out=run_analysis(df,plan(conf))
    r=out["result"]
    assert r.confidence_level==conf
    assert r.interaction_p==pytest.approx(.032)
    assert r.interaction_b==pytest.approx(ref(df,df.支持.mean()).params[3])
    assert r.jn_result["confidence_level"]==conf
    assert r.f_change==pytest.approx(ref(df,df.支持.mean()).tvalues[3]**2)
    assert r.r2_change>0
    expected="未达显著" if conf==.99 else "显著"
    card=build_card_from_output(out)
    assert "支持" in card.apa_text and "年龄" not in card.apa_text and "投入" in card.apa_text
    assert card.effect_sizes and "ΔR²" in card.apa_text
    for text in (card.apa_text,r.warning,generate_interpretation(out)):
        assert expected in text and f"{100*conf:g}%" in text
        assert ("未达" in text)==(conf==.99)
    for _,row in r.simple_slopes.iterrows():
        model=ref(df,row["支持实际值"])
        assert row["简单斜率"]==pytest.approx(model.params[1],rel=1e-10)
        assert row["SE"]==pytest.approx(model.bse[1],rel=1e-10)
        assert row["p"]==pytest.approx(model.pvalues[1],rel=1e-8,abs=1e-25)
        assert [row["CI下限"],row["CI上限"]]==pytest.approx(model.conf_int(1-conf)[1])
    jn=r.jn_result
    direct=sum(ref(df,value).pvalues[1]<1-conf for value in df.支持)
    assert jn["n_significant"]==direct
    assert jn["pct_significant"]==pytest.approx(direct*100/len(df))
    for v in jn["bounds_in_range"]:
        assert ref(df,v).pvalues[1]==pytest.approx(1-conf,abs=1e-10)
    fig=johnson_neyman_plot(jn)
    assert f"{100*conf:g}%" in fig.data[0].name
    assert all(f"{100*conf:g}%" in t.note for t in moderation_result_table(r))
    code=generate_reproducible_code(plan(conf),file_name="demo.csv")
    assert f"confidence={conf}" in code["python"] and "simple_slopes" in code["python"]
    assert f"{100*conf:g}%" in code["r"]
    compile(code["python"],"report","exec")


def test_prediction_lines_use_actual_values_and_condition_on_mean_covariates():
    df=sample(.0001)
    r=moderation_analysis(df,"投入","支持","成绩",["年龄"])
    plot=simple_slopes_plot(r.simple_slopes,"投入","支持","成绩")
    for trace,(_,row) in zip(plot.data,r.simple_slopes.iterrows()):
        x=np.asarray(trace.x,dtype=float)
        assert min(x)>=df.投入.min() and max(x)<=df.投入.max() and x[1]==pytest.approx(df.投入.mean())
        shifted=ref(df,row["支持实际值"])
        predicted=shifted.params[0]+shifted.params[1]*(x-df.投入.mean())+shifted.params[4]*df.年龄.mean()
        np.testing.assert_allclose(trace.y,predicted,atol=1e-10)


@pytest.mark.parametrize("text",[True,False])
def test_binary_has_only_two_observed_groups_and_no_continuous_region(text):
    df=sample()
    df["支持"]=np.where(df.支持<12,"组甲","组乙") if text else np.where(df.支持<12,3.,7.)
    df.loc[[4,6,8],"支持"]=None
    r=run_analysis(df,plan(.99))["result"]
    assert r.jn_result is None and len(r.simple_slopes)==2
    assert "3" in r.missing_warning and "84" in r.missing_warning
    assert "组甲" in str(r.simple_slopes) if text else set(r.simple_slopes["支持实际值"])=={3.,7.}
    assert "SD" not in moderation_result_table(r)[1].note
    for _,row in r.simple_slopes.iterrows():
        d=df.dropna().copy()
        if text:
            d["支持"]=d.支持.map({key:i for i,key in enumerate(sorted(d.支持.unique()))})
        assert row["简单斜率"]==pytest.approx(ref(d,row["支持实际值"]).params[1])


def test_critical_values_survive_scale_and_original_column_name_collisions():
    df=sample(.000001)
    base=moderation_analysis(df,"投入","支持","成绩",["年龄"])
    assert base.jn_result["bounds_in_range"]
    for scale in (1e-12,1e12):
        d=df.rename(columns={"投入":"XM","支持":"X_c","年龄":"M_c","成绩":"const"})
        d["const"]*=scale
        d["X_c"]*=1e-7
        r=moderation_analysis(d,"XM","X_c","const",["M_c"])
        assert r.interaction_p==pytest.approx(base.interaction_p,rel=1e-8)
        np.testing.assert_allclose(np.asarray(r.jn_result["bounds_in_range"])*1e7,
                                   base.jn_result["bounds_in_range"],rtol=1e-9)


@pytest.mark.parametrize("mode",["missing","singular","duplicate","infinite","category","confidence"])
def test_invalid_model_never_returns_statistical_claims(mode):
    df=sample()
    p=plan(.95)
    if mode=="missing":p.covariates=["missing"]
    if mode=="singular":df["年龄"]=df["投入"]
    if mode=="duplicate":p.covariates=["支持"]
    if mode=="infinite":df.loc[3,"投入"]=np.inf
    if mode=="category":df["支持"]=np.resize(["a","b","c"],len(df))
    if mode=="confidence":p.confidence_level=1.
    out=run_analysis(df,p)
    assert out["result"] is None and any(e["severity"]=="error" for e in out["errors"])


def test_linear_equation_repeated_boundary_and_very_small_valid_values():
    assert crossings([1.,1.],np.eye(2),1.)==pytest.approx([0.])
    assert crossings([1.,0.],np.eye(2),1.)==pytest.approx([0.])
    assert crossings([0.,0.],np.eye(2),1.)==[]
    assert crossings([0.,2e-110],np.eye(2)*1e-220,1.)==pytest.approx([-1/3**.5,1/3**.5])
    with pytest.raises(ValueError):
        pointwise(0.,[1.,2.],np.zeros((2,2)),2.)


def test_legacy_public_jn_adapter_uses_residual_degrees_of_freedom():
    df=sample(.0001)
    x=df.投入-df.投入.mean();w=df.支持-df.支持.mean()
    fit=sm.OLS(df.成绩,sm.add_constant(pd.DataFrame(dict(X_c=x,M_c=w,XM=x*w,C=df.年龄)))).fit()
    j=compute_johnson_neyman(fit,df.支持,m_mean=df.支持.mean(),alpha=.01,n_grid=29)
    assert j["confidence_level"]==.99 and len(j["jn_table"])==29
    assert j["bounds_in_range"]
    for b in j["bounds_in_range"]:
        assert ref(df,b).pvalues[1]==pytest.approx(.01,abs=1e-10)


@pytest.mark.parametrize("family",["moderation","moderated_mediation"])
def test_imputation_does_not_invent_third_binary_level(family):
    df=sample()
    df["支持"]=(df.支持>11).astype(float)
    df.loc[[0,2,5,7],"支持"]=np.nan
    df.loc[21,"投入"]=np.nan
    p=plan(.95)
    p.missing_strategy="mean_imputation"
    if family=="moderated_mediation":
        p.test_type=family
        df["中介"]=np.random.default_rng(31).normal(size=len(df))
        p.independent_vars=["投入","中介","支持"]
        p.n_bootstrap=39
    out=run_analysis(df,p)
    r=out["result"]
    table=r.simple_slopes if family=="moderation" else r.conditional_indirect
    assert len(table)==2
    assert out["missing_meta"]["n_missing_group"]==4
    assert out["missing_meta"]["imputed_cells"]=={"投入":1}
    assert "4" in r.missing_warning and "83" in r.missing_warning


def test_real_figure_adapter_uses_fitted_intercepts_and_observed_x(monkeypatch):
    from src.output import apa_figures
    r=moderation_analysis(sample(),"投入","支持","成绩",["年龄"])
    calls=[]
    monkeypatch.setattr(apa_figures,"generate_simple_slopes_figure",lambda **kwargs:calls.append(kwargs))
    apa_figures.generate_figures_from_card({"method":"moderation","result":r})
    assert len(calls)==1
    low,high=calls[0]["x_range"]
    assert low<sample().投入.mean()<high and min(sample().投入)<=low<high<=max(sample().投入)
    for _,row in r.simple_slopes.iterrows():
        a,b=calls[0]["slopes"][row.iloc[0]]
        assert a+b*sample().投入.mean()==pytest.approx(row["X均值处预测值"])


def test_interactive_moderation_render_and_percentile_caption():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_string("""
import streamlit as st
import numpy as np
import pandas as pd
from src.ui.analysis_studio import render_structured_modeler
from src.ui.renderers import render_result_table
from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
x,m,w,e=np.random.default_rng(14).normal(size=(4,48))
df=pd.DataFrame(dict(Y=x+.6*x*w+e,X=x,M=m,W=w,Group=np.where(w>0,'A','B')))
plan=render_structured_modeler(df)
if plan:
    output=run_analysis(df,plan)
    st.markdown(build_card_from_output(output).apa_text)
    render_result_table(output['result'])
""",default_timeout=20).run()
    group=at.selectbox(key="_studio_group")
    group.select(next(g for g in group.options if "中介与调节" in g)).run()
    at.selectbox(key="_st_boot_method").select("percentile")
    at.select_slider(key="_st_conf").set_value(.99)
    at.number_input(key="_st_boot_n").set_value(52)
    at.button(key="_studio_run_btn").click().run()
    assert not at.exception
    assert any("99%" in t.value and "百分位" in t.value for t in at.caption)
    at.selectbox(key="_studio_method_idx").select(2).run()
    at.selectbox(key="_st_proc_w").select("Group")
    at.select_slider(key="_st_conf").set_value(.99)
    at.button(key="_studio_run_btn").click().run()
    assert not at.exception
    assert any("Group" in t.value and "99% CI" in t.value for t in at.markdown)
    assert any("99%" in t.value and "简单斜率" in t.value for t in at.caption)
    assert not any("Johnson" in t.value for t in at.info)
    at.selectbox(key="_st_proc_w").select("W")
    at.button(key="_studio_run_btn").click().run()
    assert not at.exception
    assert any("逐点" in t.value and "Johnson" in t.value for t in at.info)
