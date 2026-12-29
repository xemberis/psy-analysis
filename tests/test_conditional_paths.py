"""Index vs contrast, valid conditional intervals and on-disk summaries."""
import io
import json
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.desk.advanced_methods import analyze
from src.output.formatter import format_result_summary
from src.output.html_report import build_analysis_html
from src.output.result_tables import analysis_tables, excel_tables, pack_result_tables, unpack_result_tables
from tests.test_bootstrap_levels import data, plan_for


def run_model(model,binary=False):
    df=data()
    if binary:
        df["W"]=np.where(df.W<-.3,"组乙","组甲")
    plan=plan_for("moderated_mediation",confidence=.9)
    plan.process_model=model
    return run_analysis(df,plan)


@pytest.mark.parametrize("model",["model7","model8","model14","model15","model58","model59"])
@pytest.mark.parametrize("binary",[False,True])
def test_contrast_labels_and_summaries_survive_download(model,binary):
    out=run_model(model,binary)
    r=out["result"]
    assert r is not None
    linear=not binary and model not in ("model58","model59")
    heading="有调节中介指数" if linear else "条件间接效应差"
    card=build_card_from_output(out)
    assert len(card.effect_sizes)==1
    for text in [card.apa_text,format_result_summary(out),build_analysis_html(out)]:
        assert heading in text and "90%" in text and "53" in text
        assert model.upper() in text and all(v in text for v in r.conditional_indirect.iloc[:,0])
        if not binary and not linear:
            assert "整体" in text and "IMM" not in text
    tables=unpack_result_tables(json.loads(json.dumps(pack_result_tables(out),allow_nan=False)))
    assert heading in tables and "条件间接效应" in tables
    pd.testing.assert_frame_equal(tables["条件间接效应"],r.conditional_indirect,check_dtype=False)
    workbook=load_workbook(io.BytesIO(excel_tables(analysis_tables(out))))
    assert heading in workbook.sheetnames and "条件间接效应" in workbook.sheetnames


def test_binary_desk_title_and_summary_are_contrasts():
    df=data()
    df["W"]=np.where(df.W>0,2.,10.)
    res=analyze(df,{"method":"moderated_mediation","variables":["X","M","W","Y"],"groups":[],
                    "options":{"process_model":"model7","n_bootstrap":100,"seed":0}})
    titles=[tab["title"] for tab in res["tables"]]
    assert "条件间接效应差" in titles and "有调节中介指数" not in titles
    assert "条件间接效应差" in res["summary"] and "MODEL7" in res["summary"]


@pytest.mark.parametrize("policy",["listwise","pairwise","mean_imputation","drop_column"])
def test_blank_group_is_missing_not_a_third_category(policy):
    df=data()
    df["W"]=np.where(df.W<.25,"01","NA")
    df.loc[0,"W"]="  "
    df.loc[0,"X"]=1e6
    df.loc[4,"M"]=np.nan
    plan=plan_for("moderated_mediation")
    plan.missing_strategy=policy
    plan.independent_vars=["X","M"]
    plan.grouping_var="W"
    fit=run_analysis(df,plan)["result"]
    clean=run_analysis(df.iloc[1:].copy(),plan)["result"]
    assert fit is not None and fit.model_summary.iat[1,1]==clean.model_summary.iat[1,1]
    pd.testing.assert_frame_equal(fit.conditional_indirect,clean.conditional_indirect)


def test_invalid_third_text_level_does_not_get_silently_dropped():
    df=data()
    df["W"]=np.where(df.W<.25,"01","02")
    df.loc[0,"W"]="other group"
    output=run_analysis(df,plan_for("moderated_mediation"))
    assert output["result"] is None
    assert any("调节变量" in e["message"] for e in output["errors"] if e["severity"]=="error")


def test_old_verdict_does_not_override_actual_intervals():
    out=run_model("model58")
    r=out["result"]
    r.warning="旧结论"
    r.imm_table.loc[0,["CI下限","CI上限"]]=[0.,.4]
    r.conditional_indirect.loc[1,"CI下限"]=np.nan
    card=build_card_from_output(out)
    assert "含零" in card.plain_language_summary and "旧结论" not in card.plain_language_summary
    assert "无法" in card.apa_text and "nan" not in card.apa_text
    assert analysis_tables(out)["条件间接效应"].iloc[1]["判断"]=="无法计算"
    assert r.conditional_indirect.iloc[1]["判断"]!="无法计算"


def test_serial_contrasts_preserved():
    out=run_analysis(data(),plan_for("serial_mediation"))
    saved=unpack_result_tables(pack_result_tables(out))
    assert len(saved["重抽样区间"])==4 and len(saved["间接效应差异"])==3
    pd.testing.assert_frame_equal(saved["间接效应差异"],out["result"].contrasts,check_dtype=False)


def test_index_does_not_inherit_level_or_count_from_another_table():
    out=run_model("model7")
    fit=out["result"]
    fit.imm_table.loc[0,"置信水平"]="99%"
    text=build_card_from_output(out).apa_text
    assert "99% Bootstrap CI" in text and "90% CI" in text
    fit.imm_table.loc[0,"尝试次数"]=2
    card=build_card_from_output(out)
    assert not card.effect_sizes and "无法" in card.plain_language_summary


def test_serial_download_rechecks_contrasts_without_mutating_record():
    out=run_analysis(data(),plan_for("serial_mediation"))
    r=out["result"]
    r.contrasts.loc[0,"CI上限"]=np.nan
    r.contrasts.loc[1,["CI下限","CI上限","判断"]]=[0.,.4,"显著"]
    saved=unpack_result_tables(pack_result_tables(out))["间接效应差异"]
    assert saved.iloc[0]["判断"]=="无法计算" and "不显著" in saved.iloc[1]["判断"]
    assert r.contrasts.iloc[1]["判断"]=="显著"
