"""Actual Python and R correlation downloads, including saved cards."""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.parser.intent_resolver import AnalysisPlan
from tests.test_ancova_reproduction import downloaded


def fixture(method, policy, labels=("01", "1")):
    x,y,z=np.random.default_rng(883).normal(size=(3,39))
    df=pd.DataFrame({"A +1":x,"题'2":y+x,"Y":np.round(z,1),
                     "标签":np.resize(labels,len(x)),
                     "额外数值":np.where(np.arange(len(x))%5,0.,np.nan),
                     "额外文本":np.where(np.arange(len(x))%2,"001",None)})
    df.loc[1,"A +1"]=np.nan
    df.loc[2,"题'2"]=np.inf if policy=="listwise" else np.nan
    df.loc[3,"Y"]=501. if policy=="mean_imputation" else np.nan
    df.loc[5,"标签"]=None
    binary=method=="point_biserial"
    plan=AnalysisPlan(method,["A +1"] if binary else ["A +1","题'2","Y"],["标签"] if binary else [],
                      confidence_level=.99,missing_strategy=policy,item_ranges={"Y":[-10,10]})
    return df,plan


def check_r(code,fit):
    exe=os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not exe:
        exe=next((Path(os.getenv("LOCALAPPDATA","."))/"Programs"/"R").glob("R-*/bin/Rscript.exe"),None)
    if not exe:
        pytest.skip("R missing")
    ix=np.triu_indices(len(fit.n_matrix),1)
    adjusted=fit.adjusted_p_matrix if fit.adjusted_p_matrix is not None else fit.raw_p_matrix
    target=np.concatenate([m.to_numpy()[ix] for m in (fit.n_matrix,fit.raw_corr_matrix,fit.raw_p_matrix,adjusted)])
    checks=["stopifnot(all(answer$level==.99))",
            "values <- c(answer$N,answer$r,answer$p,answer$p_used)",
            f"stopifnot(max(abs(values-c({','.join(map(str,target))})))<1e-8)"]
    Path("verify.R").write_text("\n".join([code,*checks]),encoding="utf8")
    p=subprocess.run([exe,"--vanilla","verify.R"],capture_output=True,timeout=20)
    assert p.returncode==0,p.stderr.decode(errors="replace")[-480:]


def compare(df,plan,bundle):
    out=run_analysis(df,plan)
    fit=out["result"]
    assert fit is not None
    codes=downloaded(out) if bundle else generate_reproducible_code(plan,out)
    assert all("额外" not in code for code in codes.values())
    df.to_csv("data.csv",index=False)
    ns={}
    exec(compile(codes["python"],"download.py","exec"),ns)
    replay=ns["result"]
    assert replay.confidence_level==fit.confidence_level
    for name in ("n_matrix","raw_corr_matrix","raw_p_matrix","ci_low_matrix","ci_high_matrix","sig_mask"):
        pd.testing.assert_frame_equal(getattr(replay,name),getattr(fit,name),atol=1e-10,rtol=1e-8)
    check_r(codes["r"],fit)


@pytest.mark.parametrize("method",["pearson_corr","spearman_corr","point_biserial","partial_corr"])
@pytest.mark.parametrize("policy",["listwise","mean_imputation","pairwise","drop_column"])
def test_zip_corr(method,policy,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    compare(*fixture(method,policy),True)


@pytest.mark.parametrize("labels",[("NA","01"),("10","2"),(10,2),("01","1"),("低","高")])
def test_binary_order(labels,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    compare(*fixture("point_biserial","listwise",labels),False)


def test_sample_size_guard_and_subset(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture("spearman_corr","pairwise")
    df["地区"]="abc"
    plan.dependent_vars.append("地区")
    out=run_analysis(df,plan)
    settings=build_card_from_output(out).provenance["correlation_settings"]
    assert "额外" not in repr(settings) and "地区" not in repr(settings)
    codes=downloaded(out)
    df.loc[8,"Y"]=np.nan
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="有效人数"):
        exec(compile(codes["python"],"download.py","exec"),{})
