"""Actual non-parametric results and saved representations in defense handbooks."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.analysis.nonparametric import friedman_test, kruskal_wallis, mann_whitney, wilcoxon_signed_rank
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown
from src.parser.intent_resolver import AnalysisPlan


def markdown(method, result):
    out = {"test_type": method, "result": result}
    qa = generate_defense_qa(None, out, {})
    assert {"method","data","effect","infer"} <= {q.category for q in qa}
    text = render_qa_as_markdown(qa)
    for claim in ("本研究因正态性", "显著偏离正态", "违反了", "Cohen 标准", "Shapiro-Wilk p", "nan"):
        assert claim not in text
    return text


@pytest.mark.parametrize("alias", ["mann_whitney","mann_whitney_u"])
@pytest.mark.parametrize("tied", [True,False])
def test_mann_whitney_uses_actual_inference_and_group_counts(alias, tied):
    df = pd.DataFrame(dict(x=[1,2,2 if tied else 3,4,5,6,7,8,9,None],g=["a"]*4+["b"]*6))
    res = mann_whitney(df,"x","g")
    text = markdown(alias,res)
    assert "U = 0" in text and "a 组 4" in text and "b 组 5" in text and "N = 9" in text
    assert ("精确置换" if tied else "精确分布") in text
    assert f"r = {res.calculation['effect_size']:.4f}" in text and "方向" in text


@pytest.mark.parametrize("alias",["wilcoxon","wilcoxon_signed_rank"])
def test_signed_effect_is_not_an_unsigned_z_and_zero_pairs_are_counted(alias):
    df = pd.DataFrame(dict(left=[0,1,1,1,3,8,None],right=[4,3,3,2,3,8,9]))
    plan = AnalysisPlan("wilcoxon",["left","right"])
    out = run_analysis(df, plan)
    md = markdown(alias,out["result"])
    assert "完整配对 6 对" in md and "零差 2 对" in md and "有效 n = 4" in md
    assert "匹配对秩双列相关 = -1.0000" in md and "left − right" in md
    assert "精确符号翻转" in md and "W = 0" in md
    assert "前后测" not in build_card_from_output(out).apa_text


@pytest.mark.parametrize("method,label", [("holm","Holm-Bonferroni"),("bonferroni","Bonferroni"),
                                           ("none","未校正"),("fdr","FDR-BH")])
def test_dunn_uses_actual_method_and_count(method,label):
    df = pd.DataFrame({"x":range(30),"g":["a"]*10+["b"]*10+["c"]*10})
    res = kruskal_wallis(df,"x","g",mc_method=method)
    actual = res.calculation["post_hoc"]
    md = markdown("kruskal_wallis",res)
    assert label in md and "Dunn" in md and "a vs b" in md
    assert "N = 30" in md and f"η²H = {res.calculation['effect_size']:.4f}" in md
    assert f"{int((actual[res.dunn_p_column]<.05).sum())}/3" in md and "ε²" not in md


def test_dunn_absent_and_rounding_safe():
    df = pd.DataFrame({"x":list(range(5))*3,"g":["a"]*5+["b"]*5+["c"]*5})
    result = kruskal_wallis(df,"x","g")
    assert "未记录 Dunn" in markdown("kruskal_wallis",result)
    payload = asdict(result)
    payload["group_stats"] = result.group_stats.to_dict("records")
    payload["calculation"] = dict(statistic=8.91,p_value=.01162,effect_size=.155551,post_hoc=[
        {"比较":"a vs b","p (未校正)":.035,"p (Holm-Bonferroni)":.050001},
        {"比较":"a vs c","p (未校正)":.016,"p (Holm-Bonferroni)":.049999},
        {"比较":"b vs c","p (未校正)":.2,"p (Holm-Bonferroni)":.2}])
    text = markdown("kruskal_wallis",payload)
    assert "1/3" in text and "0.050001" in text and "0.049999" in text and "0.1556" in text


def test_friedman_conditions_are_not_independent_samples():
    data = pd.DataFrame(dict(A=[1,2,3,4,5,6,7],B=[3,4,5,6,7,8,9],C=[2,5,6,4,7,10,None]))
    result = friedman_test(data,["A","B","C"])
    text = markdown("friedman",result)
    assert "N = 6" in text and "3 个条件" in text and "渐近" in text
    assert f"Kendall's W = {result.calculation['effect_size']:.4f}" in text
    assert "未记录两两比较" in text and "Bonferroni" not in text


@pytest.mark.parametrize("kind", ["mann_whitney","wilcoxon","kruskal_wallis","friedman"])
def test_invalid_legacy_values_do_not_generate_claims(kind):
    text = markdown(kind,dict(statistic=float("nan"),p_value=False,effect_size=4))
    assert "未记录" in text and "p = 0" not in text and "显著偏离" not in text


def test_conflicting_method_or_effect_in_legacy_record():
    for changes in (dict(test_type="friedman"), dict(effect_size_name="Cohen's d")):
        result = dict(statistic=2, p_value=.045, effect_size=.47, **changes)
        md = markdown("wilcoxon", result)
        assert "匹配对秩双列相关 =" not in md and "未记录可核实的效应量" in md


def test_dunn_counts_full_table_even_when_preview_is_limited():
    df = pd.DataFrame({"x": np.arange(80), "g": np.repeat(list("ABCDEFGH"),10)})
    fit = kruskal_wallis(df,"x","g")
    table = fit.calculation["post_hoc"]
    md = markdown("kruskal_wallis",fit)
    assert f"{int((table['p (Holm-Bonferroni)'] < .05).sum())}/28" in md
    assert "仅列前六对" in md and "G vs H" not in md
