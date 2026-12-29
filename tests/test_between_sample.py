"""Replay standalone files with ambiguity that CSV inference cannot resolve."""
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


def example():
    d = pd.DataFrame([
        (g, h, (a+1)*(20+7*b) + i*.2, "001" if i else None, 1. if i != 2 else np.nan)
        for a,g in enumerate(["01","1","NA","丙"]) for b,h in enumerate(["X","Y"])
        for i in range(5)], columns=["group A","group B","measure","serial","other"])
    d.loc[3,"measure"] = np.nan
    return d


def scripts(d, method, policy):
    factors = ["group A"] + (["group B"] if method=="two_way_anova" else [])
    plan = AnalysisPlan(method, ["measure"], factors, missing_strategy=policy, confidence_level=.90)
    out = run_analysis(d,plan)
    assert not [e for e in out["errors"] if e["severity"]=="error"]
    code = generate_reproducible_code(plan,out)
    card = build_card_from_output(out)
    extra = card.provenance.get("between_sample", {})
    assert "丙" not in str(extra) and "serial" not in str(extra)
    paper = PaperDraftBundle(title="Study",source="test",sections={
        "results": PaperSection(name="results",markdown="results",source="test")})
    bundle = ResearchDeliverableBundle(project_id="test",title="Study",paper_bundle=paper,
                                       analysis_cards=[asdict(card)])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle,mode="full"))) as z:
        for lang,ext in [("python","py"),("r","R")]:
            assert z.read("reproduce/analysis."+ext).decode()==code[lang]
    return code, out["result"]


@pytest.mark.parametrize("method",["one_way_anova","welch_anova","two_way_anova"])
@pytest.mark.parametrize("lang",["python","r"])
@pytest.mark.parametrize("policy",["listwise","mean_imputation"])
def test_csv_roundtrip(method,lang,policy,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d=example()
    if method!="two_way_anova":
        d["group A"]=pd.Categorical(d["group A"],categories=["NA","丙","1","01"],ordered=True)
    code, fit=scripts(d,method,policy)
    d.to_csv("data.csv",index=False)
    two=method=="two_way_anova"
    post="pairs" if two else "post_hoc"
    if lang=="python":
        ns={}
        exec(code[lang],ns)
        result=ns["answer"] if two else pd.DataFrame([ns["answer"]])
        pairs=ns[post]
    else:
        exe=shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path=tmp_path/"check.R"
        path.write_text(code[lang]+'\nwrite.csv(as.data.frame(answer),"main.csv",row.names=FALSE)\n'
                        f'write.csv({post},"pairs.csv",row.names=FALSE)\n',encoding="utf8")
        subprocess.run([exe,"--vanilla",str(path)],check=True,timeout=30)
        result=pd.read_csv("main.csv")
        pairs=pd.read_csv("pairs.csv",dtype=str,keep_default_na=False)
    target=fit.factorial_stats[:3] if two else [fit.oneway_stats]
    assert result["n"].iloc[0]==(31 if policy=="listwise" else 40)
    np.testing.assert_allclose(result["F"].iloc[:len(target)], [v["F"] for v in target],rtol=1e-10)
    expected=fit.simple_effects if two else fit.post_hoc
    assert list(pairs["first"]+" vs "+pairs["second"])==list(expected["比较"])


@pytest.mark.parametrize("method",["one_way_anova","two_way_anova"])
def test_changed_counts_block_export_replay(method,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d=example()
    code,_=scripts(d,method,"listwise")
    d.loc[0,"group A"]="丙"
    d.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="样本|分组"):
        exec(code["python"],{})


@pytest.mark.parametrize("numeric",[False,True])
def test_numeric_order_or_exact_text_labels(numeric,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d=example()
    d["group A"]=d["group A"].map(dict(zip(["01","1","NA","丙"],
                            [10,2,-1,30] if numeric else ["01","1","10","2"])))
    d["serial"]="001"
    d.loc[0,"serial"]=None
    d.loc[0,"other"]=None
    d.loc[3,"measure"]=17.
    d["other"]=1.
    code, fit=scripts(d,"one_way_anova","listwise")
    d.to_csv("data.csv",index=False)
    ns={}
    exec(code["python"],ns)
    assert ns["answer"]["n"]==40
    pairs=ns["post_hoc"]
    assert list(pairs["first"]+" vs "+pairs["second"])==list(fit.post_hoc["比较"])
    assert ns["answer"]["F"]==pytest.approx(fit.oneway_stats["F"])


def test_group_policy_and_sample_are_checked_before_rendering():
    plan=AnalysisPlan("one_way_anova",["measure"],["group A"],missing_strategy="listwise")
    out=run_analysis(example(),plan)
    saved=build_card_from_output(out).provenance["between_sample"]
    assert saved["sizes"]==[7,8,8,8]
    assert saved["positions"]==[3,5]
    assert saved["order"]=="text"
    out["between_sample"]["order"]=[1,1,3,4]
    with pytest.raises(ValueError,match="分组顺序"):
        generate_reproducible_code(plan,out)


def test_legacy_card_warns_without_reconstructing_private_groups():
    plan=AnalysisPlan("two_way_anova",["measure"],["group A","group B"])
    code=generate_reproducible_code(plan)
    assert all("未保存原分析" in code[lang] for lang in ["python","r"])
