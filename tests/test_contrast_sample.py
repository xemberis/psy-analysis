"""Standalone output must reproduce the fitted rows and remain invariant to a common origin."""
from dataclasses import asdict
import io
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind, ttest_1samp, ttest_rel

from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def setup(kind, shifted, policy):
    baseline=2**51 if shifted else 0
    x=np.array([1,0,4,2,2,0,5,4,4,3,2,1,8,2,7,6],dtype=float)
    y=np.array([3,2,5,5,6,7,4,2,1,0,5,7,3,4,5,3],dtype=float)
    if policy=="mean_imputation":
        x[3]=np.nan
        x[3]=np.nanmean(x)
    take=np.arange(len(x))!=6 if policy=="listwise" else np.ones(len(x),bool)
    frame=pd.DataFrame({"x":x+baseline,"y":y+baseline,"arm":["01","1"]*8,
                        "id":["002"]*16,"extra":[1.]*16})
    frame.loc[2,"id"]=None
    frame.loc[6,"extra"]=np.nan
    if policy=="mean_imputation":
        frame.loc[3,"x"]=np.nan
    target=2.
    if kind=="independent":
        a=x[take & (np.arange(16)%2==0)]
        b=x[take & (np.arange(16)%2==1)]
        from scipy.stats import levene
        expected=ttest_ind(a,b,equal_var=levene(a,b).pvalue>.05)
        diff=a.mean()-b.mean()
    elif kind=="paired":
        expected=ttest_rel(x[take],y[take])
        diff=(x[take]-y[take]).mean()
    else:
        expected=ttest_1samp(x[take],target)
        diff=x[take].mean()-target
    plan=AnalysisPlan(kind+"_ttest",["x","y"] if kind=="paired" else ["x"],
                      ["arm"] if kind=="independent" else [],missing_strategy=policy,
                      test_value=target+baseline,confidence_level=.90)
    return frame,plan,expected,diff,int(take.sum())


@pytest.mark.parametrize("kind",["independent","one_sample","paired"])
@pytest.mark.parametrize("shifted,policy",[(True,"pairwise"),(False,"listwise"),(False,"mean_imputation")])
@pytest.mark.parametrize("lang",["python","r"])
def test_effect_and_sample(kind,shifted,policy,lang,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan,expected,diff,n=setup(kind,shifted,policy)
    out=run_analysis(frame,plan)
    fit=out["result"]
    assert fit.mean_diff==pytest.approx(diff,abs=1e-12)
    assert fit.p_value==pytest.approx(expected.pvalue,abs=1e-11)
    assert fit.n_used==n
    code=generate_reproducible_code(plan,out)[lang]
    card=build_card_from_output(out)
    assert "002" not in str(card.provenance)
    paper=PaperDraftBundle(title="T",source="test",sections={
        "results":PaperSection(name="results",markdown="test",source="test")})
    bundle=ResearchDeliverableBundle(project_id="test",title="T",paper_bundle=paper,
                                      analysis_cards=[asdict(card)])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle,mode="full"))) as z:
        assert z.read("reproduce/analysis."+("py" if lang=="python" else "R")).decode()==code
    frame.to_csv("data.csv",index=False)
    if lang=="python":
        ns={}
        exec(code,ns)
        ans=ns["answer"]
    else:
        exe=shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path=tmp_path/"check.R"
        path.write_text(code+'\nwrite.csv(answer,"out.csv",row.names=FALSE)\n',encoding="utf8")
        subprocess.run([exe,"--vanilla",str(path)],check=True,timeout=30)
        ans=pd.read_csv("out.csv").iloc[0]
    assert ans["n_input"]==fit.n_input
    assert ans["n_used"]==n
    assert ans["t"]==pytest.approx(expected.statistic,abs=1e-10)
    assert ans["p"]==pytest.approx(expected.pvalue,abs=1e-11)
    assert ans["difference"]==pytest.approx(diff,abs=1e-11)
    assert ans["low"]==pytest.approx(fit.ci_lower,abs=1e-9)
    assert ans["high"]==pytest.approx(fit.ci_upper,abs=1e-9)
    if kind=="independent":
        assert ans["comparison"]=="01 − 1"


def test_equal_group_counts_still_reject_reversed_rows(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan,*_=setup("independent",False,"pairwise")
    frame["arm"]=["NA","甲"]*8
    out=run_analysis(frame,plan)
    code=generate_reproducible_code(plan,out)["python"]
    frame.to_csv("data.csv",index=False)
    ns={}
    exec(code,ns)
    assert ns["answer"]["comparison"]=="NA − 甲"
    frame.iloc[::-1].to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="分组顺序"):
        exec(code,{})


def test_big_origin_keeps_the_display_unit_and_reference():
    frame,plan,_,diff,_=setup("one_sample",True,"pairwise")
    result=run_analysis(frame,plan)["result"]
    assert result.test_value==2**51+2
    assert result.group_stats["M"].iloc[0]==2**51+3
    assert result.group_stats["M"].iloc[1]==result.test_value
    assert result.mean_diff==diff


def test_nonnumeric_measure_keeps_original_missing_policy(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan,*_=setup("paired",False,"mean_imputation")
    frame["x"]=frame["x"].astype("string")
    out=run_analysis(frame,plan)
    assert out["result"].n_used==15
    frame.to_csv("data.csv",index=False)
    ns={}
    exec(generate_reproducible_code(plan,out)["python"],ns)
    assert ns["answer"]["n_used"]==15


def test_changed_pair_counts_are_rejected(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan,*_=setup("paired",False,"pairwise")
    out=run_analysis(frame,plan)
    frame.loc[0,"y"]=np.nan
    frame.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="样本量"):
        exec(generate_reproducible_code(plan,out)["python"],{})
