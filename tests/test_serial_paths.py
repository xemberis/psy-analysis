"""Exercise the chain product, paired contrasts and cancellation in the real reports."""
import json
import numpy as np
import pandas as pd
import pytest

from src.analysis.advanced import serial_mediation_analysis
from src.analysis.result_card import build_card_from_output
from src.desk.advanced_methods import analyze
from src.output.formatter import format_result_summary
from src.output.html_report import build_analysis_html
from src.output.mediation_summary import mediation_summary


def fixture(direct,second=.4,scale=1.):
    A=np.random.default_rng(1327).normal(size=(64,4))
    x,e,f,u=np.linalg.qr(np.column_stack([np.ones(64),A]))[0][:,1:].T
    m=x+e
    q=second*x+.6*m+f
    y=scale*(direct*x+.25*m+.5*q)+u
    return pd.DataFrame(dict(X=x,M=m,Q=q,Y=y))


def run(direct,second=.4,scale=1.):
    df=fixture(direct,second,scale)
    r=serial_mediation_analysis(df,"X",["M","Q"],"Y",seed=0,n_bootstrap=31,
                                method="percentile",confidence=.90)
    return {"test_type":"serial_mediation","result":r}


@pytest.mark.parametrize("direct,second,scale", [(-.75,.4,1.),(-.35,.4,1.),(-1.1,.4,1.),
                                                  (.2,-2.,1.),(.1,-1.3,1.)])
def test_offset_chain_effects_retain_signed_paths_not_unbounded_share(direct,second,scale):
    out=run(direct,second,scale)
    result=out["result"]
    assert result.effect_size_name=="总间接效应"
    assert result.effect_size==pytest.approx(result.bootstrap_ci.iloc[3]["β"])
    assert result.mediated_proportion is None
    summary=result.model_summary.set_index("指标")["值"]
    assert "不适用" in summary["总中介占比"] and "不报告占比" in result.warning
    card=build_card_from_output(out)
    for text in [card.apa_text,format_result_summary(out),build_analysis_html(out)]:
        assert "不报告占比" in text and "90% CI" in text
        assert all(key in text for key in ["Ind3","C1","C2","C3","31"])
    assert "proportion" in mediation_summary(result,en=True)


@pytest.mark.parametrize("direct,second,scale",[(.2,.4,1.),(.2,-.2,1.),(.2,.4,.000001),(-.2,-2.,1.)])
def test_valid_net_ratio_and_raw_values(direct,second,scale):
    out=run(direct,second,scale)
    result=out["result"]
    indirect=.25+.5*second+.3
    assert result.mediated_proportion==pytest.approx(indirect/(direct+indirect),abs=1e-9)
    assert result.effect_size==pytest.approx(indirect/(direct+indirect),abs=1e-9)
    assert result.effect_size_name=="总中介占比"
    summary=result.model_summary.set_index("指标")["值"]
    assert summary["总间接效应"]/summary["总效应 (c)"]==pytest.approx(result.effect_size)
    assert summary["链式路径 Ind3"]==pytest.approx(result.bootstrap_ci.iloc[2]["β"])
    if second<0:
        assert "方向不一" in format_result_summary(out)


def test_desk_has_contrasts_and_valid_fallback_statistic():
    df=fixture(-.75)
    res=analyze(df,{"method":"serial_mediation","variables":list(df),"groups":[],
                    "options":{"n_bootstrap":100,"seed":0}})
    json.dumps(res,allow_nan=False)
    assert res["statistics"]["effect_size_name"]=="总间接效应"
    assert res["statistics"]["effect_size"]==pytest.approx(.75*df.X.std()/df.Y.std())
    assert "不报告占比" in res["summary"] and "C1" in res["summary"]
    assert any("不报告占比" in text for text in res["warnings"])


def test_stale_verdict_is_not_reused_or_inferred_from_total():
    out=run(.2)
    fit=out["result"]
    fit.warning="旧缓存宣称显著"
    fit.bootstrap_ci.loc[2,["CI下限","CI上限"]]=[0.,.2]
    fit.bootstrap_ci=fit.bootstrap_ci.iloc[::-1].copy()
    fit.contrasts.loc[1,"CI下限"]=np.nan
    card=build_card_from_output(out)
    assert "旧缓存" not in card.plain_language_summary and "含零" in card.plain_language_summary
    assert "对比" in card.apa_text and "无法" in card.apa_text and "nan" not in card.apa_text
    assert len(card.effect_sizes)==4


def test_missing_chain_does_not_inherit_ordinary_indirect_path_result():
    out=run(.2)
    out["result"].bootstrap_ci=out["result"].bootstrap_ci.drop(index=2)
    card=build_card_from_output(out)
    assert "无法" in card.plain_language_summary
