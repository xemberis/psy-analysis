"""Direct and ZIP scripts fit the requested paths, including exact resample streams."""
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
from tests.test_bootstrap_levels import data


def case(kind,policy,model="model7",text=False):
    frame=data().rename(columns={"X":"投 入","M":"反馈'","C":"控制","W":"支持+1"})
    if text:
        frame["支持+1"]=np.where(frame["支持+1"]<-.3,"01","NA")
    frame["未用数值"]=np.where(frame.index%7,0.,np.nan)
    frame["未用文本"]=np.where(frame.index%3,"001",None)
    frame.loc[3,"投 入"]=np.nan
    frame.loc[4,"反馈'"]=np.nan
    frame.loc[5,"控制"]=899. if policy=="mean_imputation" else np.nan
    frame.loc[6,"支持+1"]=None
    method="mediation" if kind in ("simple","parallel") else kind
    ivs=["投 入","反馈'"]
    if kind in ("parallel","serial_mediation"):
        ivs.append("Q")
    if kind=="moderated_mediation" and not text:
        ivs.append("支持+1")
    plan=AnalysisPlan(method,["Y"],ivs,covariates=["控制"],n_bootstrap=29,bootstrap_seed=0,
        missing_strategy=policy,confidence_level=.90,bootstrap_method="bc" if text else "percentile",
        process_model=model,grouping_var="支持+1" if text else None,item_ranges={"控制":[-10,10]})
    return frame,plan


def r_compare(code,fit):
    exe=os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not exe:
        exe=next((Path(os.getenv("LOCALAPPDATA","."))/"Programs"/"R").glob("R-*/bin/Rscript.exe"),None)
    if not exe:
        pytest.skip("R missing")
    if fit.imm_table is not None:
        est=[*fit.conditional_indirect["条件间接效应 (β)"],fit.imm_table.iat[0,1]]
        both=pd.concat([fit.conditional_indirect,fit.imm_table])
    else:
        both=pd.concat([fit.bootstrap_ci,fit.contrasts],ignore_index=True)
        est=both["β"].tolist()
    values=[*est,*both["CI下限"],*both["CI上限"]]
    ix=np.random.default_rng(0).integers(0,fit.mediation_n,(29,fit.mediation_n))
    np.savetxt("draws.csv",ix+1,delimiter=",",fmt="%d")
    extra=["stopifnot(answer$n>0,answer$attempts==29,answer$confidence==.90,answer$seed==0)",
           "draws <- as.matrix(read.csv('draws.csv',header=FALSE))",
           "same <- replay_draws(draws)",
           f"target <- c({','.join(map(str,values))})",
           "obs <- c(same$estimate,same$lower,same$upper)",
           "stopifnot(length(obs)==length(target),max(abs(obs-target))<1e-7)"]
    Path("check.R").write_text("\n".join([code,*extra]),encoding="utf8")
    proc=subprocess.run([exe,"--vanilla","check.R"],capture_output=True,timeout=20)
    assert proc.returncode==0,proc.stderr.decode(errors="replace")[-500:]


def compare(frame,plan):
    out=run_analysis(frame,plan)
    fit=out["result"]
    assert fit is not None
    frame.to_csv("data.csv",index=False)
    direct=generate_reproducible_code(plan,out)
    bundle=downloaded(out)
    assert "n_bootstrap=29" in bundle["python"] and "seed=0" in bundle["python"]
    assert direct==bundle and all("未用" not in value for value in bundle.values())
    ns={}
    exec(compile(bundle["python"],"download.py","exec"),ns)
    res=ns["res"]
    assert np.array_equal(next(ns["resample_positions"]()),
                          np.random.default_rng(0).integers(0,fit.mediation_n,fit.mediation_n)+1)
    assert res.bootstrap_seed==0 and res.confidence_level==.90 and res.bootstrap_method==plan.bootstrap_method
    for key in ["bootstrap_ci","contrasts","imm_table","coef_table"]:
        if getattr(fit,key) is not None:
            pd.testing.assert_frame_equal(getattr(fit,key),getattr(res,key),atol=1e-9,rtol=1e-8)
    r_compare(direct["r"],fit)


@pytest.mark.parametrize("kind",["simple","parallel","serial_mediation"])
@pytest.mark.parametrize("policy",["listwise","mean_imputation","pairwise","drop_column"])
def test_standard(kind,policy,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    compare(*case(kind,policy))


@pytest.mark.parametrize("model",["model7","model8","model14","model15","model58","model59"])
@pytest.mark.parametrize("text",[True,False])
def test_moderated(model,text,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    compare(*case("moderated_mediation","mean_imputation" if text else "listwise",model,text))


def test_updated_plan_does_not_relabel_fitted_settings_and_wrong_n_stops(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan=case("moderated_mediation","pairwise","model59",True)
    out=run_analysis(frame,plan)
    plan.bootstrap_seed=100
    plan.n_bootstrap=111
    plan.bootstrap_method="percentile"
    plan.process_model="model7"
    cfg=build_card_from_output(out).provenance["mediation_settings"]
    assert cfg["process_model"]=="model59" and cfg["bootstrap_method"]=="bc"
    assert cfg["bootstrap_seed"]==0 and cfg["n_bootstrap"]==29
    assert "未用" not in repr(cfg) and "01" not in repr(cfg)
    code=downloaded(out)["python"]
    frame.iloc[7:, :].to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="有效人数"):
        exec(compile(code,"download.py","exec"),{})


@pytest.mark.parametrize("kind",["simple","parallel","serial_mediation","moderated_mediation"])
def test_no_controls(kind,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan=case(kind,"pairwise","model58")
    plan.covariates=[]
    if kind=="moderated_mediation":
        frame["支持+1"]=np.where(frame["支持+1"]<0,2,10)
    compare(frame,plan)


def test_permuted_path_fails_before_export():
    frame,plan=case("serial_mediation","listwise")
    out=run_analysis(frame,plan)
    plan.independent_vars[1:]=plan.independent_vars[1:][::-1]
    with pytest.raises(ValueError,match="变量"):
        generate_reproducible_code(plan,out)


def test_numeric_text_groups_are_not_merged(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan=case("moderated_mediation","pairwise","model15",True)
    frame["支持+1"]=frame["支持+1"].replace("NA","1")
    compare(frame,plan)
