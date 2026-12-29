"""Run real correlation plans and the generated Python scripts against tiny examples."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.correlation import correlation_matrix, partial_correlation, point_biserial_corr
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.apa_figures import generate_figures_from_card
from src.output.apa_tables import generate_tables_from_card
from src.output.code_exporter import generate_reproducible_code
from src.output.correlation_audit import correlation_audit_rows, probability_text
from src.output.wizard_draft import result_paragraph
from src.parser.intent_resolver import AnalysisPlan


def sample():
    return pd.DataFrame({"x":[1,3,2,5,4,8,7,6], "y":[2,1,5,7,2,6,4,9],
                         "z":[1,1,4,3,2,3,5,4], "g":[1,1,1,0,0,0,1,0]})


@pytest.mark.parametrize("kind", ["pearson_corr","spearman_corr","partial_corr","point_biserial"])
def test_runner_scripts_and_cards_use_declared_method_and_level(tmp_path, kind):
    df = sample()
    binary = kind == "point_biserial"
    plan = AnalysisPlan(kind, dependent_vars=["x"] if binary else ["x","y","z"],
                        independent_vars=["g"] if binary else [], confidence_level=.99)
    out = run_analysis(df, plan)
    result = out["result"]
    rows = correlation_audit_rows(result)
    u, v = df.x, df.g if binary else df.y
    n = len(df)
    if kind == "partial_corr":
        design = np.column_stack((np.ones(n), df.z))
        xy = np.stack((u,v),axis=1)
        u, v = (xy - design @ np.linalg.lstsq(design,xy,rcond=None)[0]).T
        n -= 1
    if kind == "spearman_corr":
        u, v = stats.rankdata(u), stats.rankdata(v)
    r = np.corrcoef(u,v)[0,1]
    expected = np.tanh(np.arctanh(r)+np.array([-1,1])*stats.norm.ppf(.995)/np.sqrt(n-3))
    assert rows["相关系数"].iloc[0] == round(r,3)
    assert rows.loc[0,["99% CI 下限","99% CI 上限"]].tolist() == list(np.round(expected,3))
    assert "95% CI 下限" not in rows
    card = build_card_from_output(out)
    assert "99% CI" in card.apa_text and "99% CI" in result_paragraph(out)
    assert card.effect_sizes[0]["confidence_label"] == "99%"
    if binary:
        assert "0 = 0" in rows.loc[0,"分组编码"] and "1 = 1" in card.apa_text
        assert "Holm 校正 p" not in rows
    else:
        assert "Holm 校正 p" in rows
    table = generate_tables_from_card({"method":kind,"result":result})[0]
    assert table.rows[1]["1"].rstrip("*") == f"{r:.2f}"
    assert result.method_label("en") in table.title
    path = tmp_path/"data.csv"
    df.to_csv(path,index=False)
    code = generate_reproducible_code(plan,out,file_name=str(path))
    namespace = {}
    exec(compile(code["python"],"replay.py","exec"),namespace)
    assert namespace["result"].corr_matrix.iat[0,1] == round(r,3)
    assert namespace["result"].confidence_level == .99
    assert "0.99" in code["r"] and "correlation_pairs(df[" in code["r"]
    if kind == "partial_corr":
        assert "partial_pearson" in code["r"] and "lm.fit" in code["r"]
        assert abs(r - df.x.corr(df.y)) > .2


@pytest.mark.parametrize("levels", [(0,1),(-2,10),("A","Z"),("低","高")])
def test_binary_encoding_does_not_depend_on_order(levels):
    df = sample()
    df["g"] = df.g.map(dict(enumerate(levels)))
    ref = stats.pearsonr(df.x, (df.g == sorted(levels)[1]).astype(float))
    for data in (df,df.iloc[::-1]):
        result = point_biserial_corr(data, "x", "g", .90)
        assert result.binary_levels == tuple(sorted(levels))
        assert result.corr_matrix.iat[0,1] == round(ref.statistic,3)
        assert result.observed_p.iat[0,1] == pytest.approx(ref.pvalue)


@pytest.mark.parametrize("alias,kind", [
    ("pearson_correlation", "pearson"), ("spearman_correlation", "spearman"),
    ("partial_correlation", "partial_pearson")
])
def test_aliases_produce_inference_without_mutating_the_request(alias,kind):
    plan = AnalysisPlan(alias,dependent_vars=["x","y","z"],confidence_level=.90)
    output = run_analysis(sample(), plan)
    assert output["result"].test_type == kind
    assert output["result"].confidence_level == .90
    assert plan.test_type == alias


def test_changing_units_of_controls_cannot_change_partial_correlation():
    df = sample()[["x","y","z"]]
    for scale in (1e-10,1,1e10):
        data = df.assign(z=df.z*scale)
        r = partial_correlation(data,list(data))
        assert r.corr_matrix.iat[0,1] == .271
        assert r.p_matrix.iat[0,1] == .5565


def test_adjusted_values_and_boundary_display():
    df = sample()[["x","y","z"]]
    r = correlation_matrix(df,list(df))
    ix = np.triu_indices(3,k=1)
    raw = np.array([stats.pearsonr(df[a],df[b]).pvalue for a,b in [("x","y"),("x","z"),("y","z")]])
    expected = np.minimum(1,np.maximum.accumulate(np.sort(raw)*[3,2,1]))
    assert np.sort(r.adjusted_p_matrix.to_numpy()[ix]) == pytest.approx(expected)
    assert float(probability_text(.049999)) < .05
    assert float(probability_text(.050001)) > .05
    assert probability_text(.00008) == "<0.0001"


def test_ranked_scatter_identifies_the_actual_method():
    df = sample()
    fig = generate_figures_from_card(dict(method="spearman_corr", x_data=df.x, y_data=df.y,
                                         r_value=.539,p_value=.1681))[0]
    assert fig.method == "spearman_corr" and "Spearman" in fig.caption
    assert "best-fit" not in fig.caption and fig.png_bytes.startswith(b"\x89PNG")


@pytest.mark.parametrize("value", [0,1,-.2,1.01,float("nan")])
def test_invalid_confidence_never_silently_replaced(value):
    with pytest.raises(ValueError,match="置信水平"):
        correlation_matrix(sample(),["x","y"],confidence=value)
