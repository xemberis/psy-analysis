"""Outcome coding, numerical checks and reporting contracts for logistic models."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import logistic_regression as logit
from src.analysis.runner import run_analysis, _snapshot_prefix, chart_frame
from src.analysis.result_card import build_card_from_output
from src.parser.intent_resolver import AnalysisPlan


def sample():
    rng = np.random.default_rng(402)
    x = rng.normal(size=180)
    y = (x+rng.logistic(size=180)>0).astype(int)
    cat = np.where(x+rng.logistic(size=180)>.7, "Z", np.where(x+rng.logistic(size=180)<0,"T","A"))
    return pd.DataFrame(dict(x=x,y=y,c=cat))


def test_numeric_reference_reverses_dated_example():
    d = sample()
    a,b = [logit.binary_logistic(d, "y", ["x"], reference=v) for v in (0,1)]
    assert (a.n_events,b.n_events) == (88,92)
    assert a.coef_table.iloc[1]["OR"] * b.coef_table.iloc[1]["OR"] == pytest.approx(1.)
    assert b.categories == ["1","0"]
    assert list(b.classification_table.index) == ["1","0"]


def test_nominal_reference_really_changes_the_contrasts():
    d = sample()
    a,b = [logit.multinomial_logistic(d,"c",["x"],reference=v) for v in ("A","Z")]
    def value(result, label):
        row = result.coef_table
        return row.loc[(row["对比"] == label) & (row["变量"] == "x"),"B"].item()
    assert value(a,"Z vs A") == pytest.approx(-value(b,"A vs Z"))
    assert value(b,"T vs Z") == pytest.approx(value(a,"T vs A") - value(a,"Z vs A"))


def test_ordinal_thresholds_are_on_latent_scale_and_use_declared_order():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    d = sample()
    d["c"] = pd.Categorical(d["c"],categories=["Z","A","T"],ordered=True)
    fit = logit.ordinal_logistic(d,"c",["x"])
    expected = OrderedModel(d.c,d[["x"]],distr="logit").fit(method="bfgs",disp=False)
    assert fit.categories == ["Z","A","T"]
    assert fit.coef_table["B"].to_numpy()[1:] == pytest.approx(
        expected.model.transform_threshold_params(expected.params)[1:-1],abs=2e-4)


def test_no_fabricated_calibration_groups_when_probabilities_tie():
    probability = np.repeat([.2,.8], 60)
    y = np.tile([0,1],60)
    answer = logit._hosmer_lemeshow(y, probability)
    assert answer is None or pd.isna(answer["p"])


def test_unknown_reference_is_not_reinterpreted():
    with pytest.raises(ValueError,match="参照"):
        logit.binary_logistic(sample(),"y",["x"],reference=2)
    with pytest.raises(ValueError,match="参照"):
        logit.multinomial_logistic(sample(),"c",["x"],reference="B")


def test_confidence_and_actual_result_card():
    p = AnalysisPlan(test_type="binary_logistic",dependent_vars=["y"],independent_vars=["x"],confidence_level=.99)
    out = run_analysis(sample(),p)
    assert "OR 99%CI" in out["result"].coef_table.columns
    card = build_card_from_output(out)
    assert "99%" in card.apa_text and "OR" in card.apa_text and "参照" in card.apa_text


@pytest.mark.parametrize("method",["binary","ordinal","multinomial"])
def test_replay_table_card_chart_and_workbook(method, tmp_path):
    from src.output.formatter import format_result_summary
    from src.output.wizard_draft import result_paragraph
    from src.output.code_exporter import generate_reproducible_code
    from src.output.interpretation import generate_interpretation
    from src.output.apa_tables import generate_tables_from_card
    from src.output.html_report import build_analysis_html
    from src.output.result_tables import analysis_tables, excel_tables, pack_result_tables, unpack_result_tables
    from openpyxl import load_workbook
    import io
    frame = sample().assign(blank=np.nan)
    dv = "y" if method=="binary" else "c"
    frame.loc[0,dv] = np.nan
    frame.loc[1,"x"] = np.inf
    order = ["T","Z","A"] if method=="ordinal" else []
    ref = 1 if method=="binary" else "Z" if method=="multinomial" else None
    p = AnalysisPlan(test_type=method+"_logistic",dependent_vars=[dv],independent_vars=["x"],
                     confidence_level=.99,reference_category=ref,category_order=order,classification_threshold=.67)
    output = run_analysis(frame,p)
    r = output["result"]
    assert r is not None, output["errors"]
    assert r.n_obs == output["missing_meta"]["n_after"] == 178
    assert len(chart_frame(frame,output)) == 178
    assert r.classification_table.to_numpy().sum() == r.n_obs
    assert r.accuracy == pytest.approx(np.trace(r.classification_table)/r.n_obs)
    assert r.baseline_accuracy == pytest.approx(max(r.counts)/r.n_obs)
    if order:assert r.categories == order
    else:assert r.reference == str(ref)
    tables = analysis_tables(output)
    assert {"回归模型","回归系数","结局类别","分类表"} <= set(tables)
    assert len(tables["回归系数"]) == len(r.coef_table)
    restored = unpack_result_tables(pack_result_tables(output))
    assert restored["分类表"].to_numpy().tolist() == r.classification_table.to_numpy().tolist()
    book = load_workbook(io.BytesIO(excel_tables(tables)),read_only=True)
    vals = list(book["回归系数"].values)
    assert vals[1][vals[0].index("B")] == pytest.approx(r.coef_table.iloc[0]["B"])
    assert len(list(book["分类表"].values)) == len(r.categories)+1
    book.close()
    apa = generate_tables_from_card(dict(method=p.test_type,result=r))
    assert "99%" in apa[0].note
    card = build_card_from_output(output)
    for item in (card.apa_text, format_result_summary(output), result_paragraph(output),
                 generate_interpretation(output), build_analysis_html(output)):
        assert all(t in item for t in ("99%", "OR", "样本内", "多数类", "178"))
        assert "未知结果" not in item
        if method=="ordinal":
            assert "从低到高" in item
        else:
            assert f"参照类别为 {ref}" in item
    file = tmp_path / (method+".csv")
    frame.to_csv(file,index=False)
    bundle = generate_reproducible_code(p,output,file_name=str(file))
    template = {"ordinal":"MASS::polr", "multinomial":"nnet::multinom", "binary":"glm("}
    assert template[method] in bundle["r"] and "level <- 0.99" in bundle["r"]
    assert "x" in bundle["r"] and ("0.67" in bundle["r"]) == (method=="binary")
    env = {}
    exec(bundle["python"], env)
    assert env["res"].categories == r.categories
    assert env["res"].coef_table["B"].to_numpy() == pytest.approx(r.coef_table["B"].to_numpy(),abs=2e-5)


def test_mean_imputation_never_invents_an_outcome():
    frame = sample().assign(other=np.nan)
    frame.loc[0,"y"] = np.nan
    frame.loc[0,"x"] = 1e6
    frame.loc[1,"x"] = np.nan
    p = AnalysisPlan(test_type="binary_logistic",dependent_vars=["y"],independent_vars=["x"],
                     missing_strategy="mean_imputation")
    out = run_analysis(frame,p)
    r = out["result"]
    assert r and r.n_obs == 179 and "插补" in r.warning
    assert out["missing_meta"]["imputed_cols"] == ["x"]
    assert out["missing_meta"]["n_missing_group"] == 1
    clean = chart_frame(frame,out)
    assert clean.y.isna().sum()==0 and clean.x.iloc[0] == pytest.approx(frame.x.iloc[2:].mean())
    original = _snapshot_prefix(frame,p)
    p.reference_category = 1
    assert original != _snapshot_prefix(frame,p)
    p.reference_category = None
    p.classification_threshold = .8
    assert original != _snapshot_prefix(frame,p)


def test_binary_ties_and_label_integrity():
    d = pd.DataFrame({"g":[0]*60+[1]*60, "y":["A"]*50+["B"]*10+["A"]*35+["B"]*25})
    a = logit.binary_logistic(d,"y",["g"],reference="A")
    b = logit.binary_logistic(d.sample(frac=1,random_state=2),"y",["g"],reference="A")
    for fit in (a,b):
        assert fit.classification_table["B"].sum() == 0
        assert fit.coef_table.iloc[1]["OR"] == pytest.approx(25*50/(35*10))
        assert pd.isna(fit.hosmer_lemeshow["p"])
        assert "未计算" in fit.warning
    assert a.accuracy == b.accuracy == 85/120


def test_hosmer_grouping_matches_after_reordering_with_ties():
    rng = np.random.default_rng(12)
    p = np.repeat([.13,.32,.61,.85], 60)
    y = (rng.uniform(size=len(p)) < p).astype(int)
    idx = rng.permutation(len(p))
    first = logit._hosmer_lemeshow(y,p)
    second = logit._hosmer_lemeshow(y[idx],p[idx])
    # Decile cutpoints .13, .32, .465, .61, .85 leave one empty interval.
    # The lowest occupied interval is closed at both ends and contains .13 and .32.
    expected = 0.
    for subset in (p <= .32, p == .61, p == .85):
        count, events, mean = subset.sum(), y[subset].sum(), p[subset].mean()
        expected += (events-count*mean)**2/(count*mean*(1-mean))
    assert first["groups"] == 3 and first["df"] == 1
    assert first["chi2"] == pytest.approx(expected)
    assert first["chi2"] == pytest.approx(second["chi2"])


@pytest.mark.parametrize("bad",["constant","duplicate","perfect","invalid","wrong_order","unlabelled","missing_reference"])
def test_categorical_guards(bad):
    frame = sample()
    if bad=="constant":frame["x"] = 1.
    if bad=="duplicate":frame["x2"] = frame.x*7
    if bad=="perfect":frame["y"] = (frame.x>0).astype(int)
    if bad=="invalid":frame["x"] = frame.x.astype(object);frame.loc[1,"x"]="oops"
    with pytest.raises(ValueError):
        if bad=="wrong_order":
            logit.ordinal_logistic(frame,"c",["x"],order=["Z","A","A"])
        elif bad=="unlabelled":
            logit.ordinal_logistic(frame,"c",["x"])
        elif bad=="missing_reference":
            logit.multinomial_logistic(frame,"c",["x"],reference="G")
        else:
            logit.binary_logistic(frame,"y",["x","x2"] if bad=="duplicate" else ["x"])


def test_small_p_values_do_not_round_to_zero_and_large_units_do_not_break_fit():
    d = sample()
    r = logit.binary_logistic(d,"y",["x"])
    d["x"] = (d.x + 19)*1e-5
    scaled = logit.binary_logistic(d,"y",["x"])
    assert 0 < r.coef_table.iloc[1]["p"] < .0001
    assert scaled.coef_table.iloc[1].B*1e-5 == pytest.approx(r.coef_table.iloc[1].B)
    assert np.isfinite(scaled.coef_table["B"]).all()
    assert not np.isinf(scaled.coef_table["OR"].to_numpy(dtype=float)).any()
    assert "数值范围" in scaled.warning


def test_studio_controls_reach_the_real_results():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
from src.ui.analysis_studio import render_structured_modeler
from src.ui.renderers import render_result_table
from src.analysis.runner import run_analysis
import streamlit as st
import numpy as np
import pandas as pd
rng=np.random.default_rng(758)
x=rng.normal(size=185)
df=pd.DataFrame(dict(y=(x+rng.logistic(size=185)>0).astype(int),x=x,
                     c=np.array(["低","中","高"])[np.digitize(.6*x+rng.logistic(size=185),[-.7,.6])]))
p=render_structured_modeler(df)
if p:
    output=run_analysis(df,p)
    r=output["result"]
    if not r:st.error(str(output["errors"]))
    else:
        st.code(str((r.test_type,r.categories,r.ci_label,r.threshold)))
        render_result_table(r)
""",default_timeout=30).run()
    group=app.selectbox(key="_studio_group")
    group.select(next(g for g in group.options if "相关与回归" in g)).run()
    def run():
        app.multiselect(key="_st_reg_ivs").set_value(["x"])
        app.select_slider(key="_st_conf").set_value(.99)
        app.button(key="_studio_run_btn").click().run()
        assert not app.exception and not app.error
        assert any(t.value=="分类表" for t in app.caption)
    app.selectbox(key="_studio_method_idx").select(5).run()
    app.selectbox(key="_st_logit_ref_binary_logistic_y").select("1")
    app.slider(key="_st_logit_threshold").set_value(.72)
    run()
    assert "('binary', ['1', '0'], '99%', 0.72)" in app.code[-1].value
    app.selectbox(key="_studio_method_idx").select(6).run()
    app.selectbox(key="_st_reg_dv").select("c").run()
    app.multiselect(key="_st_logit_order_c").set_value(["低","中","高"])
    run()
    assert "('ordinal', ['低', '中', '高'], '99%', None)" in app.code[-1].value
    app.selectbox(key="_studio_method_idx").select(7).run()
    app.selectbox(key="_st_logit_ref_multinomial_logistic_c").select("高")
    run()
    assert "('multinomial', ['高'," in app.code[-1].value


def test_learning_card_distinguishes_odds_and_probability():
    from src.output.learning_card import generate_learning_card, format_learning_card_text
    text = format_learning_card_text(generate_learning_card("binary_logistic"))
    assert "风险翻倍" not in text
    assert "33.3%" in text and "20%" in text
    assert "未检出" in text


def test_complete_case_reordering_and_nullable_integer_outcome():
    d=sample()
    d["y"]=d.y.astype("Int64")
    d.loc[0,"y"]=pd.NA
    p=AnalysisPlan(test_type="binary_logistic",dependent_vars=["y"],independent_vars=["x"],
                   reference_category="1", missing_strategy="pairwise")
    out=run_analysis(d,p)
    assert out["result"].reference == "1" and out["result"].event == "0"
    assert out["result"].n_obs == len(chart_frame(d,out)) == 179
    assert out["missing_strategy"] == "listwise"


def test_ordered_settings_control_snapshot():
    d=sample()
    p=AnalysisPlan(test_type="ordinal_logistic",dependent_vars=["c"], independent_vars=["x"],
                   category_order=["T","Z","A"])
    first=_snapshot_prefix(d,p)
    p.category_order.reverse()
    assert first != _snapshot_prefix(d,p)
