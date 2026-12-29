"""The archive must replay the fitted reference, cutoff, predictor screening and order."""
from dataclasses import asdict
import io
import json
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


def case(kind, numeric, policy="mean_imputation"):
    rng=np.random.default_rng(236)
    x,z=rng.normal(size=(2,180))
    k=2 if kind=="binary" else 3
    levels=(["弱","中","强"] if numeric=="zh" else [1,2,10] if numeric else ["01","1","NA"])[:k]
    labels=np.array(levels)[np.digitize(.4*x-.25*z+rng.normal(size=len(x)), [0.] if k==2 else [-.35,.5])]
    d=pd.DataFrame({"choice":labels,"x score":x,"z":z,"ignore":np.nan})
    d.loc[1,"choice"]=None
    d.loc[1,"x score"]=1000
    d.loc[4,"z"]=np.nan
    d.loc[7,"x score"]=99.
    plan=AnalysisPlan(kind+"_logistic",["choice"],["x score","z"],missing_strategy=policy,
                      confidence_level=.99,classification_threshold=.71,
                      reference_category=None if kind=="ordinal" else levels[-1],
                      category_order=[levels[2],levels[0],levels[1]] if kind=="ordinal" else [],
                      item_ranges={"x score":(-4.,4.)})
    out=run_analysis(d,plan)
    assert out["result"] is not None,out["errors"]
    return d,plan,out


def archive(out,lang):
    card=build_card_from_output(out)
    paper=PaperDraftBundle(title="T",source="test",sections={
        "results":PaperSection(name="results",markdown="test",source="test")})
    bundle=ResearchDeliverableBundle(project_id="test",title="T",paper_bundle=paper,
                                      analysis_cards=[json.loads(json.dumps(asdict(card),default=str))])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle,mode="full"))) as z:
        return z.read("reproduce/analysis."+("py" if lang=="python" else "R")).decode()


@pytest.mark.parametrize("kind",["binary","ordinal","multinomial"])
@pytest.mark.parametrize("numeric",[False,True,"zh"])
@pytest.mark.parametrize("lang",["python","r"])
def test_reproduce_card_and_raw(kind,numeric,lang,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame,plan,out=case(kind,numeric)
    fitted=out["result"]
    frame.to_csv("data.csv",index=False)
    code=archive(out,lang)
    assert code==generate_reproducible_code(plan,out)[lang]
    assert fitted.n_obs==179
    if lang=="python":
        ns={}
        exec(code,ns)
        replay=ns["res"]
        assert replay.categories==fitted.categories
        assert replay.confidence==.99 and replay.threshold==fitted.threshold
        np.testing.assert_allclose(replay.coef_table["B"],fitted.coef_table["B"],atol=2e-5)
        np.testing.assert_array_equal(replay.classification_table,fitted.classification_table)
    else:
        exe=shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path=tmp_path/"check.R"
        path.write_text(code+'\nwrite.csv(data.frame(levels=labels),"labels.csv",row.names=FALSE)\n'
                       'write.csv(data.frame(value=as.vector(t(b))),"b.csv",row.names=FALSE)\n'
                       'write.csv(as.data.frame.matrix(table(d$y,factor(labels[pred],levels=labels))),'
                       '"matrix.csv",row.names=FALSE)\n',encoding="utf8")
        subprocess.run([exe,"--vanilla",str(path)],check=True,timeout=30)
        assert pd.read_csv("labels.csv",dtype=str,keep_default_na=False).levels.tolist()==fitted.categories
        coef=fitted.coef_table
        np.testing.assert_allclose(pd.read_csv("b.csv").value,coef.loc[coef["类型"]!="阈值","B"],atol=3e-4)
        np.testing.assert_array_equal(pd.read_csv("matrix.csv").to_numpy(),fitted.classification_table)


def test_textual_zero_and_literal_na_survive_direct_download(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d,p,out=case("multinomial",False,"pairwise")
    d.to_csv("data.csv",index=False)
    ns={}
    exec(generate_reproducible_code(p,out)["python"],ns)
    assert ns["res"].categories==["NA","01","1"]
    assert ns["res"].n_obs==178


def test_no_silent_category_loss_when_replaying(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    d,p,out=case("binary",False)
    d.iloc[:-1].to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="类别|人数|样本"):
        exec(archive(out,"python"),{})


def test_model_settings_survive_later_edits():
    _, plan, out = case("binary", False)
    initial = generate_reproducible_code(plan, out)
    plan.item_ranges["x score"] = (1, 2)
    plan.confidence_level = .9
    plan.classification_threshold = .1
    plan.reference_category = "01"
    assert generate_reproducible_code(plan, out) == initial
    assert archive(out, "python") == initial["python"]
    assert archive(out, "r") == initial["r"]


def test_corrupt_coding_refused_and_legacy_warned():
    from types import SimpleNamespace
    _, plan, out = case("ordinal", False)
    params = build_card_from_output(out).provenance["logistic_settings"]["logistic_settings"]
    assert params["ranks"] == [3, 1, 2]
    assert not set(params).intersection({"categories", "labels", "predictions"})
    pseudo = SimpleNamespace(**vars(plan), logistic_settings=dict(params, ranks=[1, 1, 2]))
    with pytest.raises(ValueError, match="类别顺序"):
        generate_reproducible_code(pseudo, {})
    for source in generate_reproducible_code(plan, {}).values():
        assert "未保存拟合编码" in source
