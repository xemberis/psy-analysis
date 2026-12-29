"""Exercise the actual moderation runner, paper ZIP and downloaded scripts."""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.output.code_exporter import generate_reproducible_code
from src.parser.intent_resolver import AnalysisPlan
from tests.test_ancova_reproduction import downloaded


def fixture(kind,policy):
    x,w,c,y=np.random.default_rng(1426).normal(size=(4,67))
    y+=x*.21+c*.5+w*x*.72
    if kind=="num":
        w=np.where(w>0,2.,10.)
    if kind=="text":
        w=np.where(w>0,"NA","低").astype(object)
    if kind=="codes":
        w=np.where(w>0,"01","1").astype(object)
    df=pd.DataFrame({"投入 +":x,"W'":w,"年龄":c,"Y":y,
                     "无关文本":np.where(np.arange(len(x))%3,"001",None),
                     "无关数值":np.where(np.arange(len(x))%5,0.,np.nan)})
    df.loc[1,"投入 +"]=np.nan
    df.loc[3,"年龄"]=932 if policy=="mean_imputation" else np.nan
    df.loc[5,"W'"]=None
    df.loc[7,"Y"]=np.nan
    plan=AnalysisPlan("moderation",["Y"],["投入 +","W'"],covariates=["年龄"],
                      confidence_level=.99 if kind!="continuous" else .90,
                      missing_strategy=policy,item_ranges={"年龄":[-10,10]})
    return df,plan


def run_r(code,fit):
    exe=os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not exe:
        exe=next((Path(os.getenv("LOCALAPPDATA","."))/"Programs"/"R").glob("R-*/bin/Rscript.exe"),None)
    if not exe:
        pytest.skip("R missing")
    coef=fit.coef_table[["B","SE","p","CI下限","CI上限"]].to_numpy().T.flatten()
    slopes=fit.simple_slopes[["W'实际值","简单斜率","SE","p","CI下限","CI上限","X均值处预测值"]].to_numpy().T.flatten()
    bounds=fit.jn_result["bounds_in_range"] if fit.jn_result else []
    target=[*coef,*slopes,fit.r2_change,*bounds]
    checks=[f"stopifnot(answer$n=={fit.model_summary.iat[0,1]},answer$confidence=={fit.confidence_level})",
            "obs <- c(as.matrix(answer$coefficients[,c('B','SE','p','lower','upper')]),as.matrix(answer$slopes[,c('w','slope','se','p','lower','upper','predicted')]),answer$change,answer$bounds)",
            f"stopifnot(length(obs)=={len(target)},max(abs(obs-c({','.join(map(str,target))})))<1e-7)"]
    if fit.jn_result:
        checks.append(f"stopifnot(answer$significant=={fit.jn_result['n_significant']})")
    else:
        checks.append("stopifnot(is.null(answer$significant),length(answer$bounds)==0)")
    Path("verify.R").write_text("\n".join([code,*checks]),encoding="utf8")
    p=subprocess.run([exe,"--vanilla","verify.R"],capture_output=True,timeout=20)
    assert p.returncode==0,p.stderr.decode(errors="replace")[-440:]


@pytest.mark.parametrize("kind",["num","continuous","text","codes"])
@pytest.mark.parametrize("policy",["listwise","pairwise","mean_imputation","drop_column"])
def test_scripts(tmp_path,monkeypatch,kind,policy):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture(kind,policy)
    out=run_analysis(df,plan)
    fit=out["result"]
    assert fit is not None
    direct=generate_reproducible_code(plan,out)
    bundle=downloaded(out)
    df.to_csv("data.csv",index=False)
    for codes in [direct,bundle]:
        assert all("无关" not in code for code in codes.values())
        ns={}
        exec(compile(codes["python"],"download.py","exec"),ns)
        replay=ns["res"]
        assert replay.confidence_level==fit.confidence_level
        for name in ["coef_table","simple_slopes","model_summary"]:
            pd.testing.assert_frame_equal(getattr(replay,name),getattr(fit,name),rtol=1e-8,atol=1e-10)
    assert direct["r"]==bundle["r"]
    run_r(bundle["r"],fit)


def test_whitespace_excluded_before_imputation_and_ambiguous_codes_preserved():
    df,plan=fixture("codes","mean_imputation")
    df.loc[4,"W'"]="  "
    df.loc[4,"投入 +"]=8e5
    out=run_analysis(df,plan)
    result=out["result"]
    assert result is not None
    assert list(result.simple_slopes.iloc[:,0])==["01","1"] and result.jn_result is None
    assert result.model_summary.iat[0,1]==65
    assert result.simple_slopes.attrs["x_mean"]==pytest.approx(df.drop(index=[4,5])["投入 +"].mean())


def test_changes_detected(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture("text","pairwise")
    out=run_analysis(df,plan)
    cfg=build_card_from_output(out).provenance["moderation_settings"]
    assert "低" not in repr(cfg) and "无关" not in repr(cfg)
    code=downloaded(out)["python"]
    df.loc[13,"Y"]=np.nan
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="有效人数"):
        exec(compile(code,"download.py","exec"),{})


def test_continuous_no_controls(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture("continuous","pairwise")
    plan.covariates=[]
    out=run_analysis(df,plan)
    df.to_csv("data.csv",index=False)
    run_r(downloaded(out)["r"],out["result"])


def test_categorical_label_with_missing_values():
    df,plan=fixture("text","pairwise")
    df["W'"]=pd.Categorical(df["W'"])
    result=run_analysis(df,plan)["result"]
    assert result is not None and result.model_summary.iat[0,1]==len(df[["投入 +","W'","年龄","Y"]].dropna())
    assert result.simple_slopes.iloc[:,0].tolist()==["NA","低"]
