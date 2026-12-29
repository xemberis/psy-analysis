"""Checks against independent examples and actual reporting paths for rating agreement."""
import contextlib
import io
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import cohens_kappa as sm_kappa

from src.analysis.reliability import intraclass_correlation, cohens_kappa, fleiss_kappa
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis, chart_frame
from src.parser.intent_resolver import AnalysisPlan
from src.output.apa_tables import generate_tables_from_card
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.output.result_tables import result_tables
from src.output.wizard_draft import result_paragraph
from src.ui import renderers


def numeric_example():
    rng = np.random.default_rng(658934+320)
    x = rng.normal(size=(48,1))*1.25 + rng.normal(size=(48,2)) + np.array([-1.8,1.8])
    return pd.DataFrame(x, columns=["A","B"])


def ratings():
    return pd.DataFrame({"A":["low","mid","high","low","mid","high","mid"]*5,
                         "B":["low","mid","low","mid","high","high","mid"]*5,
                         "C":["low","high","mid","mid","high","low","mid"]*5})


@pytest.mark.parametrize("method,ref", [
    ("ICC2", (.16039,-.05529,.47404)), ("ICC3", (.60884,.39498,.76010)),
    ("ICC2k", (.27644,-.11705,.64318)),
])
def test_bias_matters_for_agreement_and_average_follows_psych(method,ref):
    # Colab sample 320, R psych::ICC 2.6.9, lmer=FALSE
    r = intraclass_correlation(numeric_example(), ["A","B"], method)
    assert (r.estimate,r.ci_lower,r.ci_upper) == pytest.approx(ref, abs=6e-6)
    if method.endswith("k"):
        assert "均分" in r.agreement_design


@pytest.mark.parametrize("kind", ["ICC1", "ICC2", "ICC3"])
def test_average_identity_through_both_bounds_and_width(kind):
    df = numeric_example()
    lo = intraclass_correlation(df,list(df),kind,.90)
    hi = intraclass_correlation(df,list(df),kind,.99)
    avg = intraclass_correlation(df,list(df),kind+"k",.99)
    assert hi.ci_lower < lo.ci_lower < lo.ci_upper < hi.ci_upper
    for a,b in zip([hi.estimate, hi.ci_lower, hi.ci_upper], [avg.estimate, avg.ci_lower, avg.ci_upper]):
        assert b == pytest.approx(2*a/(1+a), abs=1e-11)


def test_icc_boundary_never_reports_bogus_precision():
    df = pd.DataFrame({"x":np.arange(20.),"y":np.arange(20.)})
    result = intraclass_correlation(df,list(df),"ICC(A,1)")
    assert result.estimate == 1 and not result.has_interval
    with pytest.raises(ValueError):
        intraclass_correlation(df,["x","x"])
    with pytest.raises(ValueError):
        intraclass_correlation(df*0,list(df))


@pytest.mark.parametrize("weights", [None,"linear","quadratic"])
def test_ordered_kappa_matches_independent_package(weights):
    df = ratings()
    order = ["low","mid","high"]
    r = cohens_kappa(df, "A","B", weights, confidence=.99, category_order=order)
    expected = cohen_kappa_score(df.A,df.B,labels=order,weights=weights)
    table = pd.crosstab(df.A,df.B).reindex(index=order,columns=order).to_numpy()
    se = sm_kappa(table,wt=weights).std_kappa
    assert r.estimate == pytest.approx(expected,abs=1e-12)
    limits=expected+norm.ppf([.005,.995])*se
    assert (r.ci_lower,r.ci_upper) == pytest.approx(limits,abs=.000501)
    if weights:
        assert r.estimate != pytest.approx(cohen_kappa_score(df.A,df.B,weights=weights))


def test_ordered_dtype_and_invalid_label_orders():
    df=ratings()
    labels=["low","mid","high"]
    df["A"]=pd.Categorical(df.A,categories=labels,ordered=True)
    r=cohens_kappa(df,"A","B","linear")
    assert r.category_order==labels
    for order in (["low","high"],["low","mid","low","high"]):
        with pytest.raises(ValueError,match="类别顺序"):
            cohens_kappa(df,"A","B","linear",category_order=order)


@pytest.mark.parametrize("method", ["cohens_kappa","fleiss_kappa"])
def test_textual_missingness_and_no_category_imputation(method):
    df=ratings()
    df.loc[0,"A"]="  "
    df["B"]=df["B"].astype(object)
    df.loc[1,"B"]=np.inf
    df["outside"]=np.nan
    p=AnalysisPlan(method,dependent_vars=list("ABC") if method=="fleiss_kappa" else ["A","B"],
                   missing_strategy="pairwise")
    out=run_analysis(df,p)
    assert out["result"].n_cases==33
    assert len(chart_frame(df,out))==33
    assert out["missing_meta"]["rows_removed"]==2
    assert out["missing_strategy"]=="listwise" and df.A.iloc[0]=="  "
    p.missing_strategy="mean_imputation"
    rejected=run_analysis(df,p)
    assert rejected.get("result") is None and any("均值插补" in e["message"] for e in rejected["errors"])


@pytest.mark.parametrize("method", ["icc","cohens_kappa","fleiss_kappa"])
def test_reporting_and_python_export_use_actual_method(method,tmp_path,monkeypatch):
    df=numeric_example() if method=="icc" else ratings()
    p=AnalysisPlan(method,dependent_vars=list("ABC") if method=="fleiss_kappa" else ["A","B"],
                   icc_type="ICC2k", confidence_level=.99, kappa_weights="quadratic",
                   category_order=["low","mid","high"] if method=="cohens_kappa" else [])
    out=run_analysis(df,p)
    r=out["result"]
    table=generate_tables_from_card({"method":method,"result":r})[0]
    card=build_card_from_output(out)
    ui=Mock()
    ui.columns.side_effect=lambda n:[ui]*n
    monkeypatch.setattr(renderers,"st",ui)
    renderers._render_reliability(r)
    assert card.effect_sizes and "评分者数" in result_tables(r)["信度结果"]
    public=[card.apa_text,card.to_markdown(),generate_interpretation(out),format_result_summary(out),
            result_paragraph(out),str(table.columns),str(ui.metric.call_args_list)]
    if method=="fleiss_kappa":
        assert all("% CI" not in s for s in public)
    else:
        for s in public:
            assert "99% CI" in s and "95% CI" not in s
    if method=="cohens_kappa":
        assert "二次加权" in card.apa_text and "low → mid → high" in card.apa_text
    path=tmp_path/"test.csv"
    df.to_csv(path,index=False)
    scripts=generate_reproducible_code(p,out,file_name=str(path))
    assert "cronbach" not in scripts["python"]
    scope={}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(scripts["python"],scope)
    other=scope["result"]
    assert other.test_type==method
    assert other.estimate==pytest.approx(r.estimate,abs=1e-12)
    if r.has_interval:
        assert (other.ci_lower,other.ci_upper)==pytest.approx([r.ci_lower,r.ci_upper])


def test_rating_order_and_omega_draws_change_snapshot():
    from src.analysis.runner import snapshot_matches_input
    df = ratings()
    plan = AnalysisPlan("cohens_kappa", dependent_vars=["A","B"], kappa_weights="linear",
                        category_order=["low","mid","high"])
    out = run_analysis(df, plan)
    assert snapshot_matches_input(df,out)
    plan.category_order = ["mid","low","high"]
    assert not snapshot_matches_input(df,out)
    x = pd.DataFrame(np.random.default_rng(18).normal(size=(80,4)),columns=list("ABCD"))
    omega = AnalysisPlan("omega", dependent_vars=list(x), n_bootstrap=0, bootstrap_seed=0)
    out = run_analysis(x,omega)
    assert out["result"] and snapshot_matches_input(x,out)
    omega.bootstrap_seed = 99
    assert not snapshot_matches_input(x,out)
    omega.bootstrap_seed = 0
    omega.n_bootstrap = 99
    assert not snapshot_matches_input(x,out)


def test_agreement_studio_runs_all_new_controls():
    from streamlit.testing.v1 import AppTest
    from src.ui.analysis_studio import STUDIO_METHOD_GROUPS
    app=AppTest.from_string("""
from src.ui.analysis_studio import render_structured_modeler
from src.analysis.runner import run_analysis
from src.ui.renderers import render_result_table
import numpy as np
import pandas as pd
import streamlit as st
rng=np.random.default_rng(981)
y=rng.normal(size=(60,1))+rng.normal(size=(60,3))
df=pd.DataFrame(np.rint(y), columns=["X","Y","Z"])
df["L"]=["low","mid","high","low","mid","high"]*10
df["R"]=["low","high","mid","high","mid","high"]*10
df["Q"]=df["L"]
p=render_structured_modeler(df)
if p:
    out=run_analysis(df,p)
    r=out["result"]
    if r:
        st.code(str((r.test_type,r.icc_type,r.kappa_weights,r.category_order,r.confidence_label)))
        render_result_table(r)
    else:st.error(str(out["errors"]))
""",default_timeout=30).run()
    group=next(g for g,rows in STUDIO_METHOD_GROUPS.items() if any(row[0]=="icc" for row in rows))
    app.selectbox(key="_studio_group").select(group).run()
    def select(name):
        idx=next(i for i,row in enumerate(STUDIO_METHOD_GROUPS[group]) if row[0]==name)
        app.selectbox(key="_studio_method_idx").select(idx).run()
        assert not app.exception
    def run(expected):
        app.button(key="_studio_run_btn").click().run()
        assert not app.exception and not app.error
        assert expected in app.code[0].value
    select("icc")
    app.selectbox(key="_st_icc_type").select("ICC2k")
    app.select_slider(key="_st_conf").set_value(.99)
    run("'icc', 'ICC2k'")
    assert "99%" in app.code[0].value
    select("cohens_kappa")
    app.selectbox(key="_st_k_left").select("L").run()
    app.selectbox(key="_st_k_right").select("R").run()
    app.selectbox(key="_st_k_weights").select("二次加权").run()
    app.multiselect(key="_st_k_order_L_R").set_value(["low","mid","high"])
    run("'quadratic', ['low', 'mid', 'high']")
    select("fleiss_kappa")
    app.multiselect(key="_st_fk_items").set_value(["L","R","Q"])
    run("'fleiss_kappa'")
    select("test_retest")
    run("'test_retest'")
