"""Panel and growth contracts for interactive plans, numerical estimates, and scripts."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.longitudinal import cross_lagged_panel_model,latent_growth_curve_model
from src.analysis.runner import run_analysis,_snapshot_prefix
from src.analysis.result_card import build_card_from_output
from src.parser.intent_resolver import AnalysisPlan
from src.output.apa_tables import generate_tables_from_card
from src.output.code_exporter import generate_reproducible_code

X=["测量 X1","测量 X2","测量 X3","测量 X4"]
Y=["测量 Y1","测量 Y2","测量 Y3","测量 Y4"]
W=["初始 I","随访-1","随访-2","随访-3"]
TIME=[1.,2.,4.,7.]


def example():
    rng=np.random.default_rng(61227)
    n=250
    base=rng.normal(size=(n,2))
    state=rng.normal(size=(n,2))
    d={}
    for x,y in zip(X,Y):
        d[x],d[y]=(state+base).T
        state=state@np.array([[.2,.1],[.19,.38]])+rng.normal(size=(n,2))
    x,i,s=rng.standard_normal((3,n))
    d["控制 C"]=x+8
    for name,t in zip(W,TIME):
        d[name]=4+.7*x+i+(.65+.18*x+.33*s)*t+rng.normal(size=n)*.45
    return pd.DataFrame(d)


def panel(ri=False):
    return AnalysisPlan(test_type="clpm",dependent_vars=X+Y,confidence_level=.99,
                        longitudinal_waves=[dict(x_waves=X,y_waves=Y,random_intercept=ri)])


def growth():
    return AnalysisPlan(test_type="lgcm",dependent_vars=W,confidence_level=.90,
                        longitudinal_waves=[dict(waves=W,time_scores=TIME,predictors=["控制 C"])])


@pytest.mark.parametrize("ri",[False,True])
def test_structured_panel_spec_and_only_structural_paths(ri):
    df=example()
    o=run_analysis(df,panel(ri))
    r=o["result"]
    assert r is not None and r.subtype==("RI-CLPM" if ri else "CLPM")
    assert r.fit_indices["DoF"]==(9 if ri else 12)
    assert r.path_table["类型"].value_counts().to_dict()=={"自回归 (AR)":6,"交叉滞后 (CL)":6}
    assert set(r.path_table["置信水平"])=={"99%"}
    assert "测量 X1 → 测量 Y2" in set(r.path_table["路径"])
    assert not r.path_table["路径"].str.contains("rix|riy",regex=True).any()
    assert "99%" in build_card_from_output(o).apa_text
    assert r.n_obs==len(df)
    tables=generate_tables_from_card(dict(method="clpm",result=r))
    assert "df" in tables[0].columns and "p" in tables[0].columns
    assert any("99%" in tab.note for tab in tables)


def test_classic_paths_match_all_shifted_equations_even_with_same_initial():
    df=example()
    r=cross_lagged_panel_model(df,X,Y)
    for t in range(1,len(X)):
        pred=[X[t-1],Y[t-1]]
        A=np.column_stack([np.ones(len(df)),df[pred]])
        for to in (X[t],Y[t]):
            v=df[to].to_numpy()
            fit=np.linalg.lstsq(A,v,rcond=None)[0]
            resid=v-A@fit
            sigma2=resid@resid/len(df)
            for d,source in enumerate(pred,1):
                row=r.path_table.loc[r.path_table["路径"]==source+" → "+to].iloc[0]
                assert row.B==pytest.approx(fit[d],rel=1e-10)
                se=(sigma2*np.linalg.inv(A.T@A)[d,d])**.5
                assert row.SE==pytest.approx(se)
                assert row.p==pytest.approx(2*stats.norm.sf(abs(fit[d]/se)),rel=1e-8,abs=0)


def test_saturated_two_wave_panel_cannot_claim_global_fit():
    r=cross_lagged_panel_model(example(),X[:2],Y[:2])
    assert r.fit_indices["DoF"]==0
    assert not ({"CFI","TLI","RMSEA","chi2 p-value","chi2/df"} & r.fit_indices.keys())
    assert "饱和" in r.apa_text_zh
    with pytest.raises(ValueError):
        cross_lagged_panel_model(example(),X[:2],Y[:2],random_intercept=True)


def test_growth_keeps_actual_times_and_distinguishes_means_from_loadings():
    df=example()
    out=run_analysis(df,growth())
    r=out["result"]
    assert r is not None and r.fit_indices["DoF"]==7
    assert r.time_scores==TIME and r.n_waves==4 and r.n_obs==250
    assert r.growth_params.iloc[0]["估计值"]==pytest.approx(4.,abs=.20)
    assert r.growth_params.iloc[1]["估计值"]==pytest.approx(.65,abs=.08)
    assert "时间 0" in r.growth_params.iloc[0]["说明"]
    assert set(r.path_table["路径"])=={"控制 C → I","控制 C → S"}
    assert set(r.path_table["置信水平"])=={"90%"}
    assert "90%" in r.apa_text_zh
    assert r.growth_params.iloc[1]["CI下限"]>0
    assert len(generate_tables_from_card(dict(method="lgcm",result=r)))==3
    basic=latent_growth_curve_model(df,W,time_scores=TIME)
    assert basic.path_table.empty and basic.fit_indices["DoF"]==5
    assert len(generate_tables_from_card(dict(method="lgcm",result=basic)))==2


def test_affine_time_change_keeps_same_likelihood_and_corrects_units():
    df=example()
    f=latent_growth_curve_model(df,W,time_scores=TIME,predictors=["控制 C"])
    g=latent_growth_curve_model(df,W,time_scores=[2*t-2 for t in TIME],predictors=["控制 C"])
    fv=f.growth_params["估计值"].to_numpy()
    gv=g.growth_params["估计值"].to_numpy()
    assert gv[:2]==pytest.approx([fv[0]+fv[1],fv[1]/2])
    assert gv[2:]==pytest.approx([fv[2]+2*fv[4]+fv[3],fv[3]/4,(fv[4]+fv[3])/2])
    assert g.fit_indices["chi2"]==pytest.approx(f.fit_indices["chi2"],abs=1e-8)


@pytest.mark.parametrize("kind",["time","times_length","reverse","empty","bad_cov","overlap","twice","nonfinite","constant","invalid_level","bad_ri"])
def test_bad_inputs_are_not_reinterpreted(kind):
    df=example();p=growth();row=p.longitudinal_waves[0]
    if kind=="time":row["time_scores"]=[0,1,1,3]
    if kind=="times_length":row["time_scores"]=[0,1,2]
    if kind=="reverse":row["time_scores"]=[3,2,1,0]
    if kind=="empty":row["waves"]=[]
    if kind=="bad_cov":row["predictors"]=["absent"]
    if kind=="overlap":row["predictors"]=[W[0]]
    if kind=="twice":row["waves"]=[W[0],W[1],W[1],W[3]]
    if kind=="nonfinite":df.loc[4,W[2]]=np.inf
    if kind=="constant":df[W[1]]=3.
    if kind=="invalid_level":p.confidence_level=1.
    if kind=="bad_ri":p=panel();p.longitudinal_waves[0]["random_intercept"]="False"
    out=run_analysis(df,p)
    assert out["result"] is None and any(e["severity"]=="error" for e in out["errors"])


def test_model_choices_change_snapshot_even_when_columns_are_identical():
    df=example()
    assert _snapshot_prefix(df,panel())!=_snapshot_prefix(df,panel(True))
    a=growth();b=growth();b.longitudinal_waves[0]["time_scores"]=[0,1,2,3]
    assert _snapshot_prefix(df,a)!=_snapshot_prefix(df,b)


def test_old_two_list_and_flat_plan_forms_work():
    df=example()
    x=AnalysisPlan(test_type="clpm",longitudinal_waves=[X,Y])
    y=AnalysisPlan(test_type="clpm",independent_vars=X,dependent_vars=Y)
    s=AnalysisPlan(test_type="lgcm",longitudinal_waves=W,meta_cols=dict(time_scores=TIME))
    pd.testing.assert_frame_equal(run_analysis(df,x)["result"].path_table,run_analysis(df,y)["result"].path_table)
    assert run_analysis(df,s)["result"].time_scores==TIME


@pytest.mark.parametrize("make_plan",[panel,lambda:panel(True),growth])
def test_exported_python_replays_actual_analysis(tmp_path,make_plan):
    p=make_plan()
    df=example()
    path=tmp_path/"synthetic.csv"
    df.to_csv(path,index=False)
    scripts=generate_reproducible_code(p,file_name=str(path))
    for script in scripts.values():
        assert "Q1 + Q2 + Q3" not in script
        assert (W[3] if p.test_type=="lgcm" else X[3]) in script
    assert ("growth(" if p.test_type=="lgcm" else "lavaan(") in scripts["r"]
    ns={}
    exec(compile(scripts["python"],"export","exec"),ns)
    ref=run_analysis(df,p)["result"]
    assert ns["res"].subtype==ref.subtype
    pd.testing.assert_frame_equal(ns["res"].path_table,ref.path_table,rtol=1e-6,atol=1e-8)


def test_complete_tables_and_saved_interpretation_for_growth():
    from src.output.formatter import format_result_summary
    from src.output.result_tables import analysis_tables,pack_result_tables,unpack_result_tables,excel_tables
    from src.output.html_report import build_analysis_html
    from src.output.wizard_draft import result_paragraph
    from src.output.interpretation import generate_interpretation
    from openpyxl import load_workbook
    import io
    out=run_analysis(example(),growth())
    tables=analysis_tables(out)
    assert {"纵向模型拟合","增长参数","纵向路径","测量设置"}<=set(tables)
    assert "控制 C → S" in tables["纵向路径"]["路径"].values
    snapshot=unpack_result_tables(pack_result_tables(out))
    pd.testing.assert_frame_equal(snapshot["纵向路径"],tables["纵向路径"])
    wb=load_workbook(io.BytesIO(excel_tables(tables)),read_only=True)
    assert "增长参数" in wb.sheetnames and len(list(wb["增长参数"].values))==6
    assert list(wb["增长参数"].values)[2][1]==pytest.approx(out["result"].growth_params.iloc[1]["估计值"])
    wb.close()
    for text in (format_result_summary(out),result_paragraph(out),generate_interpretation(out),build_analysis_html(out)):
        assert "LGCM" in text and "90%" in text and "未知结果" not in text
    assert W[2] in build_analysis_html(out)
    assert not any("nan" in str(t.rows).lower() for t in generate_tables_from_card(dict(method="lgcm",result=out["result"])))


def test_interactive_real_models_show_only_fitted_paths():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import numpy as np
import pandas as pd
import streamlit as st
from src.ui.analysis_studio import render_structured_modeler
from src.ui.renderers import render_result_table
from src.analysis.runner import run_analysis
rng=np.random.default_rng(61227)
n=250
base=rng.normal(size=(n,2))
state=rng.normal(size=(n,2))
d={}
for wave in range(1,5):
    d[f"x{wave}"],d[f"y{wave}"]=(base+state).T
    state=state@np.array([[.2,.1],[.19,.38]])+rng.normal(size=(n,2))
a,b,c=rng.normal(size=(3,n))
d["c"]=c
for j,t in enumerate([0,1,3,4]):
    d[f"z{j}"]=2+a+t*(.8+.2*c+.3*b)+rng.normal(size=n)*.4
df=pd.DataFrame(d)
p=render_structured_modeler(df)
if p:
    out=run_analysis(df,p)
    if out["result"] is None:st.error(str(out["errors"]))
    else:
        r=out["result"]
        render_result_table(r)
        st.code(str((r.subtype,r.time_scores,len(r.path_table),r.confidence_level)))
""",default_timeout=25).run()
    group=app.selectbox(key="_studio_group")
    group.select(next(g for g in group.options if "纵向追踪" in g)).run()
    app.selectbox(key="_studio_method_idx").select(1).run()
    app.multiselect(key="_st_clpm_x").set_value(["x1","x2","x3","x4"]).run()
    app.multiselect(key="_st_clpm_y").set_value(["y1","y2","y3","y4"])
    app.select_slider(key="_st_conf").set_value(.99)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception and not app.error
    assert any("('CLPM', [], 12, 0.99)" in s.value for s in app.code)
    app.checkbox(key="_st_clpm_ri").check()
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception and not app.error
    assert any("('RI-CLPM', [], 12, 0.99)" in s.value for s in app.code)
    app.selectbox(key="_studio_method_idx").select(2).run()
    app.multiselect(key="_st_lgcm_w").set_value(["z0","z1","z2","z3"]).run()
    app.multiselect(key="_st_lgcm_predictors").set_value(["c"])
    app.text_input(key="_st_lgcm_times").set_value("0，1，3，4")
    app.select_slider(key="_st_conf").set_value(.90)
    app.button(key="_studio_run_btn").click().run()
    assert not app.exception and not app.error
    assert any("('LGCM', [0.0, 1.0, 3.0, 4.0], 2, 0.9)" in s.value for s in app.code)
    assert any("LGCM" in s.value and "90%" in s.value for s in app.info)


@pytest.mark.parametrize("method,subtype",[("ri_clpm","RI-CLPM"),("cross_lagged","CLPM"),("latent_growth","LGCM")])
def test_model_aliases_select_the_intended_estimator(method,subtype):
    p=AnalysisPlan(test_type=method,independent_vars=X,dependent_vars=Y)
    if method=="latent_growth":
        p.independent_vars=[];p.dependent_vars=W
    out=run_analysis(example(),p)
    assert out["result"].subtype==subtype


def test_singular_series_and_insufficient_rows_fail_without_estimates():
    df=example()
    df[X[0]]=df[Y[0]]
    with pytest.raises(ValueError):
        cross_lagged_panel_model(df,X,Y)
    with pytest.raises(ValueError):
        latent_growth_curve_model(df.iloc[:29],W)


def test_time_zero_is_a_mean_at_centered_predictors_even_if_raw_names_collide():
    df=example()
    r=latent_growth_curve_model(df,W,predictors=["控制 C"],time_scores=TIME)
    shifted=df.rename(columns=dict(zip(W,["i","s","rix","wx1"])))
    shifted["控制 C"]+=1000
    s=latent_growth_curve_model(shifted,["i","s","rix","wx1"],predictors=["控制 C"],time_scores=TIME)
    assert r.growth_params["估计值"].to_numpy()==pytest.approx(s.growth_params["估计值"].to_numpy(),rel=1e-6)
    assert len(r.path_table)==len(s.path_table)==2
