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


def example(m=3, strategy="listwise", method="efa"):
    rng = np.random.default_rng(92)
    labels = [f"题 {j+1}-分" for j in range(9)]
    scores = rng.normal(size=(164, m))[:,np.arange(9)%m] + rng.normal(size=(164,9))*.39
    data = pd.DataFrame(scores, columns=labels)
    data.loc[0,labels[0]] = np.nan
    data["unused"] = 2.
    data.loc[1,"unused"] = np.nan
    data["visit"] = ["001"]*109+[None]*55
    if strategy == "mean_imputation":
        data.loc[2,labels[-1]] = -999
    p = AnalysisPlan(method, labels, missing_strategy=strategy, item_ranges={labels[-1]:[-9,9]})
    return data,p,run_analysis(data,p)


def scripts_for(plan,out):
    assert out["result"] is not None, out["errors"]
    card=build_card_from_output(out)
    direct=generate_reproducible_code(plan,out)
    with packed(card) as z:
        assert direct == {k:z.read("reproduce/analysis."+v).decode()
                          for k,v in (("python","py"),("r","R"))}
    return direct


@pytest.mark.parametrize("m,policy,n,method",[(3,"listwise",162,"efa"),(1,"mean_imputation",164,"efa"),
                                              (2,"pairwise",163,"exploratory_factor_analysis")])
def test_actual_fit(tmp_path,monkeypatch,m,policy,n,method):
    monkeypatch.chdir(tmp_path)
    data,plan,out=example(m,policy,method)
    scripts=scripts_for(plan,out)
    fit=out["result"]
    assert (fit.n_factors,fit.n_cases)==(m,n)
    data.to_csv("data.csv",index=False)
    ns={}
    exec(scripts["python"],ns)
    assert ns["result"].n_factors==m and ns["result"].n_cases==n
    np.testing.assert_allclose(ns["result"].loadings,fit.loadings,atol=2e-6)
    np.testing.assert_allclose(ns["result"].communalities["共同度"],fit.communalities["共同度"],atol=2e-6)
    plan.dependent_vars=["other"]
    plan.item_ranges.clear()
    plan.missing_strategy="drop_column"
    assert generate_reproducible_code(plan,out)==scripts
    compare_r(tmp_path,scripts["r"],fit)


def compare_r(folder,code,fit):
    if not shutil.which("Rscript"):
        pytest.skip("requires R")
    file=folder/"analysis.R"
    file.write_text(code+r'''
writeLines(sprintf("%.17g",c(n,m,kmo,bartlett,communality,cumulative[m])),"actual.txt")
''',encoding="utf8")
    proc=subprocess.run(["Rscript","--vanilla",str(file)],capture_output=True,timeout=30)
    assert proc.returncode==0,proc.stderr
    vals=np.loadtxt("actual.txt")
    np.testing.assert_allclose(vals[:4],[fit.n_cases,fit.n_factors,fit.kmo,fit.bartlett_chi2],rtol=1e-8)
    expected=[*fit.communalities["共同度"],fit.variance_explained["累计比例"].iloc[-1]]
    np.testing.assert_allclose(vals[4:],expected,atol=1e-4)


@pytest.mark.parametrize("extraction,rotation",[("minres","promax"),("ml",None),("principal","varimax")])
def test_explicit_fit(tmp_path,monkeypatch,extraction,rotation):
    from src.analysis.factor_analysis import exploratory_factor_analysis
    monkeypatch.chdir(tmp_path)
    data,p,out=example(2,"pairwise")
    fit=exploratory_factor_analysis(data,p.dependent_vars,2,rotation,extraction)
    out["result"]=fit
    data.to_csv("data.csv",index=False)
    scripts=scripts_for(p,out)
    ns={}
    exec(scripts["python"],ns)
    assert ns["result"].rotation==rotation
    np.testing.assert_allclose(ns["result"].loadings,fit.loadings,atol=2e-6)
    compare_r(tmp_path,scripts["r"],fit)


def test_cannot_substitute_default_dimensions():
    _,_,out=example()
    card=build_card_from_output(out)
    card.provenance.clear()
    with packed(card) as z:
        assert "reproduce/analysis.py" not in z.namelist()


@pytest.mark.parametrize("key,value",[("seed",True),("reference",[.5]),("rotation","other"),("count",0)])
def test_invalid_saved_factor_settings_are_not_run(key,value):
    _,_,out=example()
    card=build_card_from_output(out)
    card.provenance["scale_settings"]["efa_fit"][key]=value
    with packed(card) as z:
        assert "reproduce/analysis.py" not in z.namelist()
        assert "reproduce/analysis.R" not in z.namelist()


def test_changed_dimension_detected(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    _,p,out=example(3)
    scripts=scripts_for(p,out)
    data,_,_=example(1)
    data.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="因子数|因素数"):
        exec(scripts["python"],{})
    if shutil.which("Rscript"):
        f=tmp_path/"changed.R"
        f.write_text(scripts["r"],encoding="utf8")
        assert subprocess.run(["Rscript","--vanilla",str(f)],capture_output=True,timeout=30).returncode!=0
