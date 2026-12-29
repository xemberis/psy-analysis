"""Harman and ULMC use raw, comparable fits and keep the limits of screening visible."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis import cmv
from src.analysis.result_card import build_card_from_output
from src.output.apa_tables import generate_tables_from_card


def at_pct(pct):
    # Four standardized equicorrelated variables, known largest root 1 + 3*rho.
    rho=(4*pct/100-1)/3
    q,_=np.linalg.qr(np.eye(60,4)-1/60)
    r=np.full((4,4),rho)
    np.fill_diagonal(r,1.)
    return pd.DataFrame(q@np.linalg.cholesky(r).T,columns=list("abcd"))


@pytest.mark.parametrize("pct,below",[(39.996,True),(40,False),(40.004,False)])
def test_harman_reference_and_display(pct,below):
    fit=cmv.common_method_bias(at_pct(pct))
    assert fit.harman_pass is below
    assert fit.harman_first_eigenvalue==pytest.approx(pct*.04,abs=1e-12)
    assert fit.harman_first_factor_pct==pytest.approx(pct,abs=1e-12)
    card=build_card_from_output({"test_type":"common_method_bias","result":fit})
    assert "可继续" not in card.plain_language_summary
    assert "不能" in card.plain_language_summary
    row=generate_tables_from_card({"method":"cmv","result":fit})[0].rows[0]
    assert float(row["Variance Explained (%)"])==pytest.approx(pct,abs=1e-12)
    if pct!=40:
        assert f"{pct:.3f}" in card.apa_text


def test_reject_duplicate_and_missing_items():
    for items in [list("abcda"),list("abcdZ")]:
        with pytest.raises(ValueError):
            cmv.common_method_bias(at_pct(36),items)


def test_repeated_unit_roots_are_not_new_components():
    x=np.linalg.qr(np.eye(60,8)-1/60)[0]
    df=pd.DataFrame(x,columns=list("abcdefgh"))
    assert cmv.common_method_bias(df).harman_n_factors_gt1==0


def design():
    g=np.random.default_rng(31)
    d=g.normal(size=(230,8))*.68+g.normal(size=(230,2))[:,np.arange(8)//4]
    return pd.DataFrame(d,columns=list("abcdefgh")),{"A":list("abcd"),"B":list("efgh")}


def test_same_definition_for_both_models():
    df,f=design()
    r=cmv.common_method_bias(df,factor_structure=f)
    assert r.ulmc_performed,r.warnings
    rows=r.ulmc_comparison
    for i in [0,1]:
        x,v=rows.loc[i,["χ²","df"]]
        assert rows.loc[i,"RMSEA"]==pytest.approx(np.sqrt(max(0,x-v)/(229*v)),abs=1e-12)
        assert 0 <= rows.loc[i,"CFI"] <= 1
    for name,delta in [("RMSEA",r.delta_rmsea),("CFI",r.delta_cfi),("TLI",r.delta_tli)]:
        assert delta == pytest.approx(rows.loc[1,name]-rows.loc[0,name],abs=1e-12)
    assert "不存在严重" not in r.apa_text_zh


def test_no_partial_model_if_factor_items_do_not_match():
    df,f=design()
    f["C"]=["not_here","also_not_here","missing"]
    r=cmv.common_method_bias(df,items=list(df),factor_structure=f)
    assert not r.ulmc_performed and r.ulmc_pass is None
    assert any("题项" in msg and "ULMC" in msg for msg in r.warnings)


def test_nonconverged_second_fit_cannot_pass(monkeypatch):
    df,f=design()
    original=cmv.semopy.Model.fit
    def failed(model,*a,**kw):
        fit=original(model,*a,**kw)
        if len(model.vars["latent"])==3:
            return SimpleNamespace(success=False,x=fit.x,fun=fit.fun)
        return fit
    monkeypatch.setattr(cmv.semopy.Model,"fit",failed)
    r=cmv.common_method_bias(df,factor_structure=f)
    assert not r.ulmc_performed and r.ulmc_pass is None
    assert any("收敛" in w for w in r.warnings)


def test_live_summary_at_boundary():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from src.ui.renderers import _render_cmv
_render_cmv(st.session_state["value"])
""")
    app.session_state["value"]=cmv.common_method_bias(at_pct(39.996))
    app.run(timeout=20)
    assert not app.exception
    assert float(app.metric[0].value.rstrip("%"))==pytest.approx(39.996,abs=1e-10)
    assert not app.success and not app.warning


@pytest.mark.parametrize("index,cutoff",[("CFI",.010),("RMSEA",.015)])
@pytest.mark.parametrize("direction",[-1,1])
@pytest.mark.parametrize("offset",[-.000003,0.,.000003])
def test_both_cutoffs_before_rounding(index,cutoff,direction,offset):
    base=dict(CFI=.920001,RMSEA=.05345,TLI=.9,chi2=81,DoF=19)
    extra=dict(base,DoF=11)
    extra[index]+=direction*(cutoff+offset)
    changes,small=cmv._fit_changes(base,extra)
    assert small is (offset<0)
    raw=changes["delta_"+index.lower()]
    assert (abs(float(cmv.near_limit(raw,cutoff)))<cutoff)==(offset<0)


def test_invalid_fits_cannot_look_like_a_small_change():
    base=dict(CFI=.93,RMSEA=.04,TLI=.9,chi2=25,DoF=19)
    for extra in (dict(base),dict(base,DoF=0),dict(base,DoF=11,TLI=np.nan)):
        with pytest.raises(ValueError):
            cmv._fit_changes(base,extra)


def test_serialized_results_and_missing_evidence():
    from dataclasses import asdict
    r=cmv.common_method_bias(at_pct(39.996))
    assert not generate_tables_from_card({"method":"common_method_bias","result":{}})
    row=generate_tables_from_card({"method":"harman","result":asdict(r)})[0].rows[0]
    assert "39.996" in row["Variance Explained (%)"]


def test_labeled_columns_and_missing_observations_use_same_sample():
    df,groups=design()
    mapping={v:f"题 {j+1} (A)" for j,v in enumerate(df)}
    df.iloc[0,0]=np.inf
    df.iloc[1,2]=np.nan
    groups={"第 "+k:[mapping[c] for c in terms] for k,terms in groups.items()}
    r=cmv.common_method_bias(df.rename(columns=mapping),factor_structure=groups)
    assert r.ulmc_performed and r.n_obs==228
    card=build_card_from_output({"test_type":"common_method_bias","result":r})
    assert "不能" in card.plain_language_summary
    assert len(generate_tables_from_card({"method":"common_method_bias","result":r}))==2
    assert "ΔCFI" in r.apa_text_zh
