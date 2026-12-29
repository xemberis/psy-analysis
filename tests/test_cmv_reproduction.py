import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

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


def download(df,p):
    out=run_analysis(df,p)
    fit=out["result"]
    assert fit is not None,out["errors"]
    card=build_card_from_output(out)
    assert card.variables.get("dependent") == list(fit.source_items)
    code=generate_reproducible_code(p,out)
    with packed(card) as z:
        assert code=={k:z.read("reproduce/analysis."+v).decode()
                      for k,v in (("python","py"),("r","R"))}
    df.to_csv("data.csv",index=False)
    ns={}
    exec(code["python"],ns)
    assert ns["result"].n_obs==fit.n_obs
    assert ns["result"].harman_first_factor_pct==pytest.approx(fit.harman_first_factor_pct,abs=1e-10)
    assert ns["result"].harman_pass==fit.harman_pass
    p.scale_items=["other"]
    if p.item_ranges:
        p.item_ranges.clear()
    p.missing_strategy="pairwise"
    if p.factor_structure:
        p.factor_structure.clear()
    assert generate_reproducible_code(p,out)==code
    if not shutil.which("Rscript"):
        pytest.skip("requires Rscript")
    Path("analysis.R").write_text(code["r"]+r'''
writeLines(sprintf("%.17g",c(n,pct,as.numeric(below),if(exists("delta")) delta else NULL)), "check.txt")
''',encoding="utf8")
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PSY_PROJECT_PYTHON=sys.executable,PYTHONPATH=str(root))
    proc=subprocess.run(["Rscript","--vanilla","analysis.R"],env=env,capture_output=True,timeout=40)
    assert proc.returncode==0,proc.stderr
    expected=[fit.n_obs,fit.harman_first_factor_pct,int(fit.harman_pass)]
    if fit.ulmc_performed:
        expected.extend([fit.delta_cfi,fit.delta_rmsea])
        assert ns["result"].ulmc_performed
        assert ns["result"].delta_cfi==pytest.approx(fit.delta_cfi,abs=1e-7)
    np.testing.assert_allclose(np.loadtxt("check.txt"),expected,atol=1e-7,rtol=0)
    if fit.ulmc_performed:
        env.pop("PSY_PROJECT_PYTHON")
        standalone = subprocess.run(["Rscript", "--vanilla", "analysis.R"], env=env,
                                    capture_output=True, timeout=20)
        assert standalone.returncode == 0, standalone.stderr
        assert b"PSY_PROJECT_PYTHON" in standalone.stderr
        np.testing.assert_allclose(np.loadtxt("check.txt"), expected[:3], atol=1e-7, rtol=0)
    return fit


@pytest.mark.parametrize("pct",[39.996,40.,40.004])
def test_zip_and_direct_checks_use_the_first_principal_component(tmp_path,monkeypatch,pct):
    monkeypatch.chdir(tmp_path)
    rho=(4*pct/100-1)/3
    q,_=np.linalg.qr(np.eye(60,4)-1/60)
    corr=np.full((4,4),rho)
    np.fill_diagonal(corr,1.)
    items=["a 1","b-2","题三","d"]
    df=pd.DataFrame(q@np.linalg.cholesky(corr).T,columns=items)
    df["unused"]=1.
    df.loc[60]=df.iloc[0]
    df.loc[60,"unused"]=np.nan
    df["编号"]=["001"]*37+[None]*24
    p=AnalysisPlan({39.996:"harman",40.:"common_method_bias",40.004:"cmv"}[pct],["unused"],scale_items=items)
    fit=download(df,p)
    assert fit.n_obs==60 and fit.harman_pass==(pct<40)
    assert fit.harman_first_factor_pct==pytest.approx(pct,abs=1e-10)


def test_optional_model_uses_fitted_map_and_imputation(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    g=np.random.default_rng(31)
    x=g.normal(size=(230,8))*.68+g.normal(size=(230,2))[:,np.arange(8)//4]
    items=[f"题 {i}-分" for i in range(8)]
    df=pd.DataFrame(x,columns=items)
    df.iloc[2,7]=999
    df.iloc[3,2]=np.nan
    p=AnalysisPlan("common_method_bias",[],factor_structure={"甲":items[:4],"乙":items[4:]},
                   missing_strategy="mean_imputation",item_ranges={items[-1]:[-8,8]})
    fit=download(df,p)
    assert fit.n_obs==230 and fit.ulmc_performed


def test_legacy_without_settings_cannot_fabricate_missing_items():
    df=pd.DataFrame(np.random.default_rng(3).normal(size=(50,4)),columns=list("abcd"))
    out=run_analysis(df,AnalysisPlan("common_method_bias",list(df)))
    card=build_card_from_output(out)
    card.provenance.clear()
    with packed(card) as z:
        assert "reproduce/analysis.py" not in z.namelist()
        assert "reproduce/analysis.R" not in z.namelist()
