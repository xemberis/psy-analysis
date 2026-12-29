"""Multivariate group contrasts are categorical, with one common estimation sample."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.multivariate.manova import MANOVA

from src.analysis.manova import manova
from src.analysis.runner import run_analysis, chart_frame
from src.analysis.result_card import build_card_from_output
from src.output.result_tables import saved_details
from src.output.apa_tables import generate_tables_from_card
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.parser.intent_resolver import AnalysisPlan


def sample():
    i = np.repeat([0, 1, 2], [15, 21, 16])
    age, x, y, extra = np.random.default_rng(61).normal(size=(4, len(i)))
    age += 1.1*i
    return pd.DataFrame(dict(a=x+1.2*age+(i==1)*.6, b=y-.9*age, z=extra, age=age,
                             group=np.array([1, 2, 17])[i]))


@pytest.mark.parametrize("controls", [[], ["age"], ["age", "z"]])
@pytest.mark.parametrize("rename", [False, True])
def test_group_codes_do_not_become_a_trend_and_followups_use_identical_controls(controls, rename):
    frame = sample()
    names = {"a":"记忆 + 1","b":"Q","age":"年龄（岁）","group":"班'级","z":"C"} if rename else {}
    ref = MANOVA.from_formula("a + b ~ C(group)" + "".join(" + "+c for c in controls), frame)
    stats_ref = ref.mv_test().results["C(group)"]["stat"]
    result = manova(frame.rename(columns=names),[names.get(x,x) for x in ["a","b"]],
                    names.get("group","group"),[names.get(c,c) for c in controls])
    for _, row in result.multivariate_tests.iterrows():
        base = stats_ref.loc[row["检验"]]
        np.testing.assert_allclose([row[c] for c in ["统计量","F","假设 df","误差 df","p"]],
                                   base[["Value","F Value","Num DF","Den DF","Pr > F"]].to_numpy(dtype=float),
                                   rtol=1e-8,atol=1e-11)
    reduced = np.column_stack([np.ones(len(frame)),frame[controls]])
    full = np.column_stack([reduced,frame.group==2,frame.group==17])
    df = len(frame)-full.shape[1]
    for i, column in enumerate(["a","b"]):
        y = frame[column].to_numpy()
        def rss(X):
            return np.sum((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2)
        error, null = rss(full),rss(reduced)
        f = (null-error)/2/(error/df)
        item = result.univariate_tests.iloc[i]
        assert item["F"] == pytest.approx(f,rel=1e-10)
        assert item["p"] == pytest.approx(stats.f.sf(f,2,df),rel=1e-10)
        assert item["偏 η²" if controls else "η²"] == pytest.approx(1-error/null,rel=1e-10)


def test_identical_group_centers_and_no_hidden_truncation_of_probabilities():
    df = pd.DataFrame({"a":[-1,1,-2,2]*3,"b":[1,1,-1,-1]*3,"group":np.repeat(["A","B","C"],4)})
    out = manova(df, ["a","b"], "group")
    assert out.multivariate_tests["F"].tolist() == pytest.approx([0]*4)
    assert out.multivariate_tests["p"].tolist() == pytest.approx([1]*4)
    assert out.univariate_tests["p"].tolist() == pytest.approx([1]*2)
    df.loc[8:,"a"] += 30.
    # The only nonzero root is 2400/30=80. Pillai's trace can approach only 1
    # of 2 here, while Wilks' lambda is 1/81.
    rows = manova(df, ["a","b"], "group").multivariate_tests.set_index("检验")
    pillai = stats.f.sf(18/4*80/82, 4, 18)
    wilks = stats.f.sf(16/4*(9-1), 4, 16)
    assert rows.loc["Pillai's trace","p"] == pytest.approx(pillai)
    assert 0 < rows.loc["Wilks' lambda","p"] < .0001
    assert rows.loc["Wilks' lambda","p"] == pytest.approx(wilks, rel=1e-10)


@pytest.mark.parametrize("problem", ["duplicate","singular","constant","missing","confounded","few"])
def test_invalid_design_stops_without_spurious_partial_results(problem):
    df = sample()
    if problem=="singular": df["b"]=df.a*3
    if problem=="constant": df["b"]=df.group*2.
    if problem=="missing": df=df.drop(columns="age")
    if problem=="confounded": df["age"]=df.group
    if problem=="few": df=df.groupby("group").head(1)
    with pytest.raises(ValueError):
        manova(df,["a","a" if problem=="duplicate" else "b"],"group",["age"])


def test_outputs_use_full_sample_and_named_wilks_with_covariates():
    df = sample()
    df["group"]=df.group.astype(str)
    df.loc[0,"group"]=" "
    df.loc[1,"age"]=np.inf
    df.loc[2,"a"]=np.nan
    plan=AnalysisPlan("manova",["a","b"],["group"],covariates=["age"],
                      missing_strategy="pairwise", confidence_level=.99)
    out=run_analysis(df,plan)
    result=out["result"]
    assert result and result.n_obs == len(chart_frame(df,out)) == 49
    assert result.n_groups==3
    card=build_card_from_output(out)
    for text in (card.apa_text, format_result_summary(out),generate_interpretation(out)):
        assert "MANCOVA" in text and "age" in text and "99%" in text and "Wilks" in text
        assert "N = 49" in text
    assert "未校正" in generate_interpretation(out)
    details=saved_details(out)
    assert details["逐项协方差分析（未校正）"].equals(result.univariate_tests)
    assert details["多元检验"].equals(result.multivariate_tests)
    tables=generate_tables_from_card({"method_id":"manova","result":result})
    assert tables and "MANCOVA" in tables[0].title
    result.multivariate_tests=result.multivariate_tests.iloc[[0]]
    card=build_card_from_output(out)
    assert "Wilks" not in card.apa_text and "Pillai" in card.apa_text


def test_displays_joint_and_unadjusted_followups_with_matching_covariates():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from src.ui.renderers import render_result_table\n"
        "render_result_table(st.session_state.fit)\n", default_timeout=20)
    app.session_state.fit = manova(sample(), ["a","b"], "group", ["age"])
    app.run()
    assert not app.exception
    assert len(app.dataframe[0].value)==4 and len(app.dataframe[1].value)==2
    assert any("逐项协方差" in x.value and "未校正" in x.value for x in app.caption)


def test_relabel_and_measurement_units_leave_all_joint_statistics_intact():
    df = sample()
    reference = manova(df, ["a","b"], "group", ["age"])
    df["group"] = df.group.map({1:"9", 2:"NA", 17:"01"})
    df["a"] *= 1e-8
    df["b"] *= 1e6
    df["age"] *= 1e8
    result = manova(df, ["a","b"], "group", ["age"])
    pd.testing.assert_frame_equal(result.multivariate_tests, reference.multivariate_tests,
                                  rtol=1e-9, atol=1e-10)
    pd.testing.assert_frame_equal(result.univariate_tests, reference.univariate_tests,
                                  rtol=1e-9, atol=1e-10)


def test_inference_uses_unrounded_probability_and_explicit_level():
    plan=AnalysisPlan("manova",["a","b"],["group"],confidence_level=.99)
    out=run_analysis(sample(),plan)
    table=out["result"].multivariate_tests
    which=table["检验"]=="Wilks' lambda"
    table.loc[which,"p"]=.01
    assert "未达显著" in build_card_from_output(out).plain_language_summary
    table.loc[which,"p"]=.009999
    card=build_card_from_output(out)
    assert "联合检验显著" in card.plain_language_summary and "p < 0.01" in card.apa_text
