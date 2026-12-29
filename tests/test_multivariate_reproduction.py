"""Check direct and ZIP downloads against actual multivariate fits."""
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


def fixture(policy, adjust, numeric):
    groups = np.repeat([1, 2, 14], [19, 12, 20])
    x,y,u,w,z = np.random.default_rng(653).normal(size=(5, len(groups)))
    x = x + groups*.21
    df = pd.DataFrame({"记忆+1": y+x, "反 应": u-x, "Q": w, "前测'": x, "C": z,
                       "组 名": groups if numeric else np.repeat(["01","NA","1"],[19,12,20]),
                       "unused_numeric": np.where(np.arange(len(groups))%5==0,np.nan,1.),
                       "unused_text": np.where(np.arange(len(groups))%2==0,None,"001")})
    df.loc[1,"记忆+1"] = np.nan
    df.loc[4,"C"] = np.nan
    df.loc[2,"反 应"] = 811. if policy == "mean_imputation" else np.nan
    df.loc[3,"前测'"] = 921. if policy == "mean_imputation" else 1.
    if not numeric:
        df.loc[6,"组 名"] = "  "
    plan = AnalysisPlan("manova", ["记忆+1","反 应","Q"], ["组 名"],
                        covariates=["前测'","C"] if adjust else [],
                        missing_strategy=policy, confidence_level=.90,
                        item_ranges={"前测'":[-10,10],"反 应":[-12,12]})
    return df,plan


def r_check(code, expected, labels, n):
    exe = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not exe:
        exe = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not exe:
        pytest.skip("R missing")
    extra = [f"stopifnot(answer$n=={n},answer$confidence==.90)",
             f"stopifnot(identical(answer$groups,c({','.join(map(repr,labels))})))",
             "obs <- c(as.matrix(answer$joint[,c('value','F','df1','df2','p')]),answer$terms$F,answer$terms$p)",
             f"stopifnot(max(abs(obs-c({','.join(map(str,expected))})))<1e-8)"]
    Path("check.R").write_text("\n".join([code,*extra]),encoding="utf8")
    proc=subprocess.run([exe,"--vanilla","check.R"],capture_output=True,timeout=20)
    assert not proc.returncode,proc.stderr.decode(errors="replace")[-650:]


@pytest.mark.parametrize("policy", ["listwise", "pairwise", "mean_imputation", "drop_column"])
@pytest.mark.parametrize("zipped", [True,False])
@pytest.mark.parametrize("adjust,numeric", [(True,False),(False,True)])
def test_both_downloads(tmp_path,monkeypatch,policy,zipped,adjust,numeric):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture(policy,adjust,numeric)
    out=run_analysis(df,plan)
    result=out["result"]
    assert result is not None
    scripts=downloaded(out) if zipped else generate_reproducible_code(plan,out)
    assert all("unused_" not in s for s in scripts.values())
    df.to_csv("data.csv",index=False)
    ns={}
    exec(compile(scripts["python"],"download.py","exec"),ns)
    fit=ns["answer"]
    assert fit.covariates==plan.covariates and fit.confidence_level==.90
    assert fit.n_obs==result.n_obs and fit.n_groups==3
    for field in ["multivariate_tests","univariate_tests","descriptive"]:
        pd.testing.assert_frame_equal(getattr(fit,field),getattr(result,field),rtol=1e-8,atol=1e-10)
    expected=[*result.multivariate_tests[["统计量","F","假设 df","误差 df","p"]].to_numpy().T.flatten(),
              *result.univariate_tests["F"],*result.univariate_tests["p"]]
    r_check(scripts["r"],expected,["1","2","14"] if numeric else ["01","NA","1"],result.n_obs)


def test_model_change_and_changed_sample_do_not_silently_reproduce(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,plan=fixture("pairwise",True,False)
    out=run_analysis(df,plan)
    saved=build_card_from_output(out).provenance["manova_settings"]
    assert saved["confidence_level"]==.90 and "unused_" not in repr(saved)
    script=downloaded(out)["python"]
    df.loc[10,"组 名"]="NA"
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="组.*人数"):
        exec(compile(script,"download.py","exec"),{})
    plan.covariates=[]
    with pytest.raises(ValueError,match="变量"):
        generate_reproducible_code(plan,out)
