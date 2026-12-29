"""Exercise actual rank-test downloads with text groups, missing rows and non-default corrections."""
import io
import os
from pathlib import Path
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


def downloaded(out):
    card = build_card_from_output(out)
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    bundle = ResearchDeliverableBundle(project_id="p_rank", title="demo",
                                        paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        return {lang: zf.read("reproduce/analysis." + ext).decode()
                for lang, ext in [("python", "py"), ("r", "R")]}


def check_files(tmp_path, monkeypatch, frame, plan, zipped):
    monkeypatch.chdir(tmp_path)
    out = run_analysis(frame, plan)
    original = out["result"].full_precision()
    scripts = downloaded(out) if zipped else generate_reproducible_code(plan,out)
    assert all("private_aux" not in s and "private_text" not in s for s in scripts.values())
    frame.to_csv("data.csv",index=False)
    ns = {}
    exec(compile(scripts["python"], "download.py","exec"), ns)
    fit = ns["result"].full_precision()
    assert ns["plan"].mc_method == plan.mc_method
    expected = [original.statistic, original.p_value, original.effect_size]
    np.testing.assert_allclose([fit.statistic,fit.p_value,fit.effect_size], expected, atol=1e-10)
    pd.testing.assert_frame_equal(fit.group_stats, original.group_stats)
    grouped = original.test_type in ("mann_whitney","kruskal_wallis")
    n = original.group_stats["N"].sum() if grouped else original.group_stats["N"].iloc[0]
    checks = [f"stopifnot(answer$N=={n})",
              f"stopifnot(max(abs(answer$test-c({','.join(map(str,expected))})))<1e-8)"]
    if original.test_type == "wilcoxon":
        checks.append(f"stopifnot(answer$nonzero == {original.group_stats['检验有效N'].iloc[0]})")
    if original.post_hoc is not None:
        pd.testing.assert_frame_equal(fit.post_hoc, original.post_hoc)
        p = original.post_hoc[original.dunn_p_column]
        checks += [f'stopifnot(answer$adjustment=="{plan.mc_method}")',
                   f"stopifnot(max(abs(answer$dunn$adjusted-c({','.join(map(str,p))})))<1e-8)"]
    r = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not r:
        r = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not r:
        pytest.skip("R missing")
    Path("check.R").write_text("\n".join([scripts["r"],*checks]), encoding="utf-8")
    proc = subprocess.run([r,"--vanilla","check.R"], capture_output=True, timeout=20)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-540:]


@pytest.mark.parametrize("adjust", ["none","holm","bonferroni","fdr"])
@pytest.mark.parametrize("zipped", [False,True])
def test_dunn_preserves_actual_order_and_policy(tmp_path,monkeypatch,adjust,zipped):
    names = ["NA","1","01","3"]
    g = pd.Categorical(np.repeat(names,12),categories=["3","01","NA","1"],ordered=True)
    df = pd.DataFrame({"g":g,"y":np.arange(48,dtype=float),
                       "private_aux":[1.]*47+[None], "private_text":["002",None]*24})
    assert df.g.nunique()==4
    plan = AnalysisPlan("kruskal_wallis",["y"],["g"],mc_method=adjust)
    check_files(tmp_path,monkeypatch,df,plan,zipped)


@pytest.mark.parametrize("adjust", ["none","fdr","bonferroni"])
def test_zip_uses_original_dunn_correction(tmp_path,monkeypatch,adjust):
    df = pd.DataFrame({"g":np.repeat(["A","B","C"],12),"y":np.arange(36)})
    plan = AnalysisPlan("kruskal_wallis",["y"],["g"],mc_method=adjust)
    check_files(tmp_path,monkeypatch,df,plan,True)


@pytest.mark.parametrize("kind", ["mann_whitney","wilcoxon","friedman"])
@pytest.mark.parametrize("policy", ["listwise","pairwise","mean_imputation"])
def test_three_policies_keep_numeric_text_blank_groups_and_zero_differences(tmp_path,monkeypatch,kind,policy):
    rng = np.random.default_rng(802)
    data = pd.DataFrame(rng.integers(1,7,size=(24,3)),columns=["u","v","z"],dtype=float)
    data["private_text"] = ["001",None]*12
    data["private_aux"] = [1.]*23+[None]
    data["g"] = ["01","1"]*12
    data.loc[0,"u"] = np.nan
    data.loc[2,"g"] = " "
    data.loc[5,"z"] = 999
    data.loc[3,"v"] = data.loc[3,"u"]
    cols = {"mann_whitney":["u"],"wilcoxon":["u","v"],"friedman":["u","v","z"]}[kind]
    plan = AnalysisPlan(kind,cols,["g"] if kind=="mann_whitney" else [],
                        item_ranges={"z":[-5,10]},missing_strategy=policy)
    check_files(tmp_path,monkeypatch,data,plan,True)


def test_wilcoxon_text_near_ties_are_not_lost_to_csv_float_conversion(tmp_path,monkeypatch):
    frame = pd.DataFrame({"x":["1.000000000000000001","1.000000000000000002","3","4","0.4","0.3"],
                          "y":["1","1","2","5","0.3","0.2"]})
    plan = AnalysisPlan("wilcoxon",["x","y"],missing_strategy="pairwise")
    check_files(tmp_path,monkeypatch,frame,plan,True)


def test_analysis_not_later_plan_controls_dunn():
    frame = pd.DataFrame({"x":range(30),"g":np.repeat(["A","B","C"],10)})
    plan = AnalysisPlan("kruskal_wallis",["x"],["g"],mc_method="bonferroni")
    out = run_analysis(frame,plan)
    plan.mc_method = "fdr"
    for scripts in (downloaded(out),generate_reproducible_code(plan,out)):
        assert 'adjust="bonferroni"' in scripts["r"]
        assert "'mc_method': 'bonferroni'" in scripts["python"]


@pytest.mark.parametrize("order", [[1,1,2],[2,3,4],[1,True,3],"abc"])
def test_unsafe_or_ambiguous_order_is_rejected(order):
    from types import SimpleNamespace
    plan = SimpleNamespace(test_type="kruskal_wallis",dependent_vars=["x"],independent_vars=["g"],
                           rank_sample={"sizes":[10,10,10],"n":30,"order":order})
    with pytest.raises(ValueError, match="分组顺序"):
        generate_reproducible_code(plan)


def test_new_csv_with_changed_group_counts_must_stop(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({"x":range(30),"g":np.repeat(["A","B","C"],10)})
    plan = AnalysisPlan("kruskal_wallis",["x"],["g"])
    code = downloaded(run_analysis(frame,plan))["python"]
    frame.loc[4,"g"]="B"
    frame.to_csv("data.csv",index=False)
    with pytest.raises(ValueError,match="组内样本数"):
        exec(code,{})
