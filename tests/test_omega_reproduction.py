"""Compare the fitted omega with both downloaded scripts and aligned resampling."""
import io
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def packed(card):
    paper = PaperDraftBundle(title="sample", source="test", sections={
        "results": PaperSection(name="results", markdown="sample", source="test")})
    bundle = ResearchDeliverableBundle(project_id="sample", title="sample", paper_bundle=paper,
                                       analysis_cards=[json.loads(json.dumps(asdict(card), default=str))])
    return zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full")))


def example(method="omega", policy="listwise", count=0, seed=0):
    rng = np.random.default_rng(22)
    names = ["反应 (一)","q-2","3 得分","q_4"]
    x = rng.normal(size=(78,1)) + rng.normal(size=(78,4))*.95
    df = pd.DataFrame(x,columns=names)
    df.loc[0,"3 得分"] = np.nan
    df["unused"] = 1.
    df.loc[1,"unused"] = np.nan
    df["文本编号"] = ["001"]*52+[None]*26
    if policy=="mean_imputation":
        df.loc[4,"q_4"]=999
    p = AnalysisPlan(method, names,missing_strategy=policy,confidence_level=.90,
                     n_bootstrap=count,bootstrap_seed=seed,item_ranges={"q_4":[-10,10]})
    out = run_analysis(df,p)
    assert out["result"] is not None, out["errors"]
    return df,p,out


@pytest.mark.parametrize("method",["mcdonald_omega","mcdonalds_omega","omega"])
def test_zero_draws_and_seed_stay_zero_in_archive(method,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    data,plan,out=example(method)
    card=build_card_from_output(out)
    with packed(card) as z:
        scripts={lang:z.read("reproduce/analysis."+ext).decode() for lang,ext in (("python","py"),("r","R"))}
    assert "n_bootstrap=0," in scripts["python"] and "random_state=0," in scripts["python"]
    assert "B <- 0" in scripts["r"]
    assert scripts == generate_reproducible_code(plan,out)
    data.to_csv("data.csv",index=False)
    ns={}
    exec(scripts["python"],ns)
    assert ns["result"].bootstrap_requested == 0 and not ns["result"].has_interval
    assert ns["result"].n_cases == 76
    assert ns["result"].estimate == pytest.approx(out["result"].estimate,abs=1e-10)
    assert list(ns["resample_positions"]()) == []


@pytest.mark.parametrize("policy,count,n,seed",[("listwise",9,76,0),("mean_imputation",11,78,47),
                                                ("pairwise",1,77,2**32)])
def test_real_downloads_match_observations(tmp_path,monkeypatch,policy,count,n,seed):
    monkeypatch.chdir(tmp_path)
    data,plan,out=example("omega",policy,count,seed)
    data.to_csv("data.csv",index=False)
    fit=out["result"]
    assert fit.n_cases==n
    plan.item_ranges.clear()
    plan.bootstrap_seed=28
    plan.confidence_level=.99
    plan.n_bootstrap=3
    plan.missing_strategy="pairwise"
    plan.dependent_vars=["other"]
    direct=generate_reproducible_code(plan,out)
    with packed(build_card_from_output(out)) as z:
        assert direct["python"] == z.read("reproduce/analysis.py").decode()
        assert direct["r"] == z.read("reproduce/analysis.R").decode()
    assert not any("文本编号" in s or "unused" in s for s in direct.values())
    ns={}
    exec(direct["python"],ns)
    assert len(ns["x"])==n
    observed=ns["result"]
    assert (observed.bootstrap_requested,observed.bootstrap_seed,observed.confidence_level)==(count,seed,.9)
    assert observed.estimate == pytest.approx(fit.estimate,abs=1e-10)
    if count>1:
        assert [observed.ci_lower,observed.ci_upper]==pytest.approx([fit.ci_lower,fit.ci_upper],abs=1e-9)
    else:
        assert not observed.has_interval
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    np.savetxt("positions.csv",np.array(list(ns["resample_positions"]())),delimiter=",",fmt="%d")
    path=tmp_path/"check.R"
    path.write_text(direct["r"]+'''
at <- as.matrix(read.csv("positions.csv",header=FALSE))
fixed <- replay_draws(at)
write.csv(as.data.frame(as.list(fixed)),"aligned.csv",row.names=FALSE)
at[1,1] <- 0
stopifnot(inherits(try(replay_draws(at),silent=TRUE),"try-error"))
''',encoding="utf8")
    subprocess.run(["Rscript","--vanilla",str(path)],check=True,timeout=20)
    r=pd.read_csv("aligned.csv").iloc[0]
    assert r["N"]==n and r["requested"]==count and r["valid"]==fit.bootstrap_valid
    assert r["omega"]==pytest.approx(fit.estimate,abs=2e-5)
    if count>1:
        assert [r["lower"],r["upper"]]==pytest.approx([fit.ci_lower,fit.ci_upper],abs=2e-5)
    else:
        assert np.isnan(r["lower"]) and np.isnan(r["upper"])


def test_direct_download_does_not_infer_screen_columns_again(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    data,p,out=example()
    data.to_csv("data.csv",index=False)
    ns={}
    exec(generate_reproducible_code(p,out)["python"],ns)
    assert len(ns["x"])==out["result"].n_cases==76
    data["unused"]=1.
    data.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="缺失"):
        exec(generate_reproducible_code(p,out)["python"],{})


def test_thresholds_do_not_round_up_and_legacy_card_does_not_start_draws():
    from src.analysis.reliability import ReliabilityResult
    from src.output.apa_tables import reliability_table
    r=ReliabilityResult("mcdonald_omega",.7,None,None,4,72,omega_value=.7,raw_estimate=.69998)
    card=build_card_from_output({"test_type":"omega","result":r})
    assert "0.69998" in card.apa_text and "未达到" in card.plain_language_summary
    assert "ω=0.69998" in card.to_markdown()
    assert reliability_table(r).rows[0]["值"]=="0.69998"
    assert card.effect_sizes[0]["value"]==.69998
    card.provenance.clear()
    with packed(card) as z:
        assert "reproduce/analysis.py" not in z.namelist()
        assert any("重抽" in msg for msg in json.loads(z.read("manifest.json"))["warnings"])


def test_three_items_reversed_direction_and_degenerate_draws(tmp_path,monkeypatch):
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    monkeypatch.chdir(tmp_path)
    rng=np.random.default_rng(1101)
    # Centered, orthonormal columns give the exact sample covariance.
    a=rng.normal(size=(90,4))
    factors=np.linalg.qr(a-a.mean(axis=0))[0]
    load=np.array([.55,.70,-.65])
    raw=factors[:,[0]]*load+factors[:,1:]*np.sqrt(1-load**2)
    data=pd.DataFrame(raw,columns=["a","b","c"])
    p=AnalysisPlan("omega",list(data),n_bootstrap=10,bootstrap_seed=0)
    out=run_analysis(data,p)
    correct=load.sum()**2/(load.sum()**2+(1-load**2).sum())
    assert out["result"].estimate==pytest.approx(correct,abs=2e-6)
    data.to_csv("data.csv",index=False)
    script=generate_reproducible_code(p,out)["r"]
    path=tmp_path/"check.R"
    path.write_text(script+f"""
stopifnot(abs(point-{correct})<1e-9)
pos <- matrix(rep(seq_len(n),each=10),nrow=10)
pos[1:2,] <- 1
res <- replay_draws(pos)
stopifnot(res['valid']==8,is.na(res['lower']),is.na(res['upper']))
pos[1:2,] <- rep(seq_len(n),each=2)
same <- replay_draws(pos)
stopifnot(same['valid']==10,is.na(same['lower']),is.na(same['upper']))
""",encoding="utf8")
    subprocess.run(["Rscript","--vanilla",str(path)],timeout=15,check=True)


@pytest.mark.parametrize("attr,value",[("bootstrap_seed",-1),("n_bootstrap",False),
                                       ("n_bootstrap",.8),("bootstrap_seed",True)])
def test_malformed_draw_settings_are_not_cast(attr,value):
    p=AnalysisPlan("omega",["a","b","c"],n_bootstrap=0)
    setattr(p,attr,value)
    with pytest.raises(ValueError,match="非负整数"):
        generate_reproducible_code(p)
