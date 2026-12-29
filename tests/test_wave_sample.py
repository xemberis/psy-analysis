"""Repeat measurements from CSV with labels and auxiliary columns prone to coercion."""
from dataclasses import asdict
import io
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def fixture(layout,policy):
    rng=np.random.default_rng(70)
    columns=["w1","w2","w3"]
    d=pd.DataFrame(rng.normal(size=(16,3)),columns=columns)
    d.loc[8:,"w3"]+=3
    d["arm"]=["NA"]*8+["乙"]*8
    d["subject"]=["01","1"]+[str(i) for i in range(2,16)]
    d["serial"]=["003"]*16
    d["extra"]=1.
    d.loc[2,"serial"]=None
    d.loc[3,"extra"]=np.nan
    d.loc[4,"w1"]=np.nan
    if layout=="long":
        d=d.melt(id_vars=["subject","arm","serial","extra"],var_name="wave",value_name="score")
        d["wave"]=d.wave.map({"w1":"01","w2":"1","w3":"NA"})
    mixed=layout!="repeated"
    plan=AnalysisPlan("mixed_anova" if mixed else "repeated_anova",
                      ["score"] if layout=="long" else columns,
                      ["arm","wave"] if layout=="long" else (["arm"] if mixed else []),
                      grouping_var="subject" if mixed else None,missing_strategy=policy,
                      confidence_level=.9,n_bootstrap=59,bootstrap_seed=7)
    return d,plan


@pytest.mark.parametrize("layout",["long","wide","repeated"])
@pytest.mark.parametrize("lang",["python","r"])
@pytest.mark.parametrize("policy",["listwise","mean_imputation"])
def test_direct_and_zip(tmp_path,monkeypatch,layout,lang,policy):
    monkeypatch.chdir(tmp_path)
    d,plan=fixture(layout,policy)
    out=run_analysis(d,plan)
    fit=out["result"]
    assert fit.n_subjects==(14 if policy=="listwise" else 16)
    code=generate_reproducible_code(plan,out)[lang]
    card=build_card_from_output(out)
    assert "乙" not in str(card.provenance) and "serial" not in str(card.provenance)
    paper=PaperDraftBundle(title="T",source="test",sections={
        "results":PaperSection(name="results",markdown="test",source="test")})
    bundle=ResearchDeliverableBundle(project_id="test",title="T",paper_bundle=paper,
                                      analysis_cards=[asdict(card)])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle,mode="full"))) as z:
        assert z.read("reproduce/analysis."+("py" if lang=="python" else "R")).decode()==code
    d.to_csv("data.csv",index=False)
    if lang=="python":
        ns={}
        exec(code,ns)
        answer=ns["answer"]
        if layout=="long":
            assert ns["groups"]==["NA","乙"] and ns["waves"]==["01","1","NA"]
    else:
        exe=shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path=tmp_path/"check.R"
        path.write_text(code+'\nwrite.csv(answer,"out.csv",row.names=FALSE)\n',encoding="utf8")
        subprocess.run([exe,"--vanilla",str(path)],check=True,timeout=30)
        answer=pd.read_csv("out.csv")
    assert answer.n.iloc[0]==fit.n_subjects
    if layout=="repeated":
        assert answer.f.iloc[0]==pytest.approx(fit.table.iloc[0]["F"],abs=1e-10)
        assert answer.valid.iloc[0]==fit.bootstrap_valid
    else:
        np.testing.assert_allclose(answer.f,fit.table["F"],rtol=1e-9)
        np.testing.assert_allclose(answer.report_p,fit.table["报告p"],atol=1e-9)
        np.testing.assert_allclose(answer.lower,fit.table["区间下限"],atol=1e-9)
        np.testing.assert_allclose(answer.upper,fit.table["区间上限"],atol=1e-9)


@pytest.mark.parametrize("change,pattern", [
    ("order","测次"),("id","重复记录"),("membership","被试人数"),("extra","筛选列")])
def test_long_rejects_changed_layout(tmp_path,monkeypatch,change,pattern):
    monkeypatch.chdir(tmp_path)
    d,plan=fixture("long","listwise")
    code=generate_reproducible_code(plan,run_analysis(d,plan))["python"]
    if change=="order":
        d=pd.concat([d.iloc[16:32],d.iloc[:16],d.iloc[32:]])
    elif change=="id":
        # A duplicated visit is still invalid if its external covariate is missing.
        d.loc[3,"subject"]="1"
    elif change=="membership":
        d.loc[d.subject=="1","arm"]="乙"
    elif change=="extra":
        d["extra"]=1.
    d.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match=pattern):
        exec(code,{})


def test_textual_measurement_is_parsed_before_missing_screen(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d,plan=fixture("repeated","listwise")
    d["w2"]=d.w2.astype(str)
    d.loc[8,"w2"]="bad"
    out=run_analysis(d,plan)
    assert out["result"].n_subjects==13
    d.to_csv("data.csv",index=False)
    ns={}
    exec(generate_reproducible_code(plan,out)["python"],ns)
    assert ns["answer"].n.iloc[0]==13
