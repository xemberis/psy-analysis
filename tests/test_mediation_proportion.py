"""Signed paths and cancellation in raw, exported and legacy summaries."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.advanced import mediation_analysis
from src.analysis.result_card import build_card_from_output
from src.output.formatter import format_result_summary
from src.output.html_report import build_analysis_html
from src.output.mediation_summary import mediation_summary
from src.output.result_tables import analysis_tables


def orthogonal(direct, ab, other=0.):
    v=np.random.default_rng(532).normal(size=(60,6))
    x,e,f,u,c=np.linalg.qr(np.column_stack([np.ones(60),v]))[0][:,1:6].T
    m=x+e+.5*c
    q=x+f
    y=direct*x+ab*m+other*q+.6*u-.2*c
    return pd.DataFrame(dict(X=x,M=m,Q=q,Y=y,C=c))


def fit(direct,ab,other=0.):
    return mediation_analysis(orthogonal(direct,ab,other),"X",["M","Q"] if other else "M","Y",
                              covariates=["C"],n_bootstrap=21,seed=13,confidence=.9)


@pytest.mark.parametrize("direct,ab,other", [(-.5,.5,0.),(-.5,.7,0.),(.9,-.4,0.),
                                              (.5,-.5,0.),(-.3,.4,-.1),(0.,0.,0.)])
def test_cancellation_not_a_proportion(direct,ab,other):
    result=fit(direct,ab,other)
    output={"test_type":"mediation","result":result}
    record=result.model_summary.set_index("指标").at["中介效应占比","值"]
    assert "%" not in record and "不适用" in record
    assert result.effect_size_name=="总间接效应"
    assert result.effect_size==pytest.approx(result.bootstrap_ci.iloc[-1]["β"])
    assert result.mediated_proportion is None
    card=build_card_from_output(output)
    for s in [format_result_summary(output),build_analysis_html(output),card.apa_text]:
        assert "不报告占比" in s and "90% CI" in s
    assert "proportion" in mediation_summary(result,en=True)
    assert len(card.effect_sizes)==len(result.bootstrap_ci)
    assert any("不报告占比" in w for w in card.warnings)
    assert any("不适用" in str(t) for t in analysis_tables(output).values())


@pytest.mark.parametrize("direct,ab,other",[(.3,.7,0.),(-.5,-.3,0.),(.4,.4,-.2),
                                              (.00003,.00002,0.),(.25,0.,0.),(0.,.3,0.)])
def test_consistent_sign_uses_unrounded_ratio(direct,ab,other):
    result=fit(direct,ab,other)
    ratio=(ab+other)/(ab+other+direct)
    assert result.mediated_proportion==pytest.approx(ratio,abs=1e-9)
    assert result.effect_size_name=="中介效应占比"
    assert result.effect_size==pytest.approx(ratio,abs=1e-9)
    summary=result.model_summary.set_index("指标")["值"]
    assert summary["中介效应占比"].split("。")[0]==f"{ratio:.1%}"
    assert summary["总间接效应"]/summary["总效应 (c)"]==pytest.approx(ratio,abs=1e-9)
    if other<0:
        assert "方向不一" in mediation_summary(result)


@pytest.mark.parametrize("total,ab,expected",[(0.,.5,None),(.3,-.15,None),(.3,.6,None),
                                                (-.4,-.1,.25),(.4,0.,0.)])
def test_legacy_card_never_uses_absolute_ratio_or_control_as_mediator(total,ab,expected):
    plan=SimpleNamespace(independent_vars=["投入","反馈"],dependent_vars=["成绩"],covariates=["年龄"])
    r=SimpleNamespace(ab=ab,c=total,c_prime=total-ab,ci_lower=-.5,ci_upper=.65,confidence_level=.90)
    card=build_card_from_output({"test_type":"mediation","result":r,"plan":plan})
    assert "反馈" in card.apa_text and "年龄" not in card.apa_text
    assert "90% CI" in card.apa_text and "95%" not in card.apa_text
    ratio=[s["value"] for s in card.effect_sizes if s["name"]=="中介效应占比"]
    if expected is None:
        assert not ratio and "不报告占比" in card.plain_language_summary
    else:
        assert ratio==pytest.approx([expected])


def test_missing_legacy_level_not_invented():
    r=SimpleNamespace(ab=.4,c=.8,ci_lower=-.1,ci_upper=.6)
    card=build_card_from_output({"test_type":"mediation","result":r})
    assert "95%" not in card.apa_text and "未记录" in card.apa_text


def test_inconsistent_saved_components_are_not_interpreted_as_a_share():
    r=SimpleNamespace(ab=.2,c=.4,c_prime=.3)
    card=build_card_from_output({"test_type":"mediation","result":r})
    assert "不一致" in card.plain_language_summary and len(card.effect_sizes)==1


def test_html_retains_small_effect_and_real_attempt_count():
    result=fit(.0000003,.0000002)
    html=build_analysis_html({"test_type":"mediation","result":result})
    assert f"{result.bootstrap_ci.iloc[0]['β']:.10g}" in html
    assert "有效 21 次，尝试 21 次" in html
