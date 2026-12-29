"""Exercise actual scale results, the defense text and both reproduction downloads."""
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
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def downloaded(out):
    card = build_card_from_output(out)
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    bundle = ResearchDeliverableBundle(project_id="p_scale", title="demo",
                                        paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        return {lang: zf.read("reproduce/analysis." + ext).decode()
                for lang, ext in [("python", "py"), ("r", "R")]}


def example(method, policy="listwise", confidence=.90):
    rng = np.random.default_rng(823)
    cols = ["q1", "q2", "q3", "q4", "q5"]
    data = pd.DataFrame(rng.normal(size=(32,1)) + rng.normal(size=(32,5)), columns=cols)
    data.loc[0, "q3"] = np.nan
    data["private_unused"] = [2.] * 31 + [None]
    data["private_text"] = [None, "001"] * 16
    if policy == "mean_imputation":
        data.loc[1, "q4"] = 999.
    order = ["q3", "q2", "q1", "q5", "q4"]
    plan = AnalysisPlan(method, order, missing_strategy=policy, confidence_level=confidence,
                        item_ranges={"q4": [-20,20], "private_unused": [-2,2]})
    return data, plan, run_analysis(data, plan)


def render(plan, out):
    return render_qa_as_markdown(generate_defense_qa(plan, out, {}))


@pytest.mark.parametrize("method", ["cronbach_alpha", "split_half"])
def test_qa_matches_fitted_record_without_generic_probability(method):
    _, plan, out = example(method)
    fit = out["result"]
    assert fit.n_items == 5 and fit.n_cases == 30
    md = render(plan, out)
    assert "N = 30" in md and "5 个题项" in md
    assert "90%" in md and f"{fit.ci_lower:.4f}" in md and f"{fit.ci_upper:.4f}" in md
    assert "单项 p" not in md and "本次检验有效样本量" not in md
    if method == "split_half":
        assert f"r = {fit.split_half_r:.4f}" in md and f"Spearman-Brown = {fit.estimate:.4f}" in md
        assert "3 题" in md and "2 题" in md and "近似" in md
    else:
        assert f"α = {fit.estimate:.4f}" in md and "Feldt" in md


@pytest.mark.parametrize("method", ["cronbach_alpha", "split_half"])
@pytest.mark.parametrize("policy,zipped,level", [("listwise", False, .9), ("listwise", True, .9),
                                                ("pairwise", True, .99), ("mean_imputation", True, .99)])
def test_scripts_match_level_sample_and_interval(tmp_path, monkeypatch, method, policy, zipped, level):
    monkeypatch.chdir(tmp_path)
    data, plan, out = example(method, policy, level)
    res = out["result"]
    assert res.n_cases == {"listwise":30, "pairwise":31, "mean_imputation":32}[policy]
    code = downloaded(out) if zipped else generate_reproducible_code(plan, out)
    assert all("private_unused" not in s and "private_text" not in s for s in code.values())
    data.to_csv("data.csv", index=False)
    ns = {}
    exec(compile(code["python"], "download.py", "exec"), ns)
    assert len(ns["x"]) == res.n_cases and ns["level"] == level
    target = [res.estimate, res.ci_lower, res.ci_upper]
    actual = [ns["alpha"], *ns["ci"]] if method=="cronbach_alpha" else ns["corrected"]
    np.testing.assert_allclose(actual, target, rtol=1e-8, atol=1e-10)
    r = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not r:
        r = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not r:
        pytest.skip("R missing")
    tail = [f"stopifnot(n=={res.n_cases},level=={level})",
            f"stopifnot(max(abs(c(answer$estimate,answer$conf.int)-c({','.join(map(str,target))})))<1e-8)"]
    Path("check.R").write_text("\n".join([code["r"], *tail]), encoding="utf-8")
    proc = subprocess.run([r,"--vanilla","check.R"], capture_output=True, timeout=20)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-540:]


def test_no_rounding_across_interpretation_cutoff():
    out = dict(test_type="cronbach_alpha", result=dict(alpha=.8,raw_estimate=.79999,n_cases=14,n_items=4),
               effect_size=.99)
    md = render(None, out)
    assert "0.79999" in md and "可接受" in md and "良好" not in md
    assert "未记录" in md and "95%" not in md


def test_absent_and_mismatched_metrics_do_not_invent_a_coefficient():
    for data in ({}, {"test_type":"icc", "alpha":.98}, {"alpha":float("nan")},
                 {"raw_estimate":True}, {"effect_size":.96,"effect_size_name":"Cohen's d"}):
        md = render(None, {"test_type":"split_half","result":data})
        assert "未记录" in md and "Spearman-Brown =" not in md and "nan" not in md
        assert "本研究采用" not in md


@pytest.mark.parametrize("value,grade", [(.9001,"优秀"),(.80001,"良好"),(.79999,"可接受"),
                                         (.69999,"探索性边界"),(.59999,"偏低"),(-.1,"偏低")])
def test_card_and_defense_use_same_unrounded_bands(value, grade):
    from src.analysis.reliability import ReliabilityResult
    fitted = ReliabilityResult("cronbach_alpha", round(value,3), None, None, 5, 42,
                               raw_estimate=value)
    out = dict(test_type="cronbach_alpha",result=fitted)
    card = build_card_from_output(out)
    assert "内部一致性"+grade in card.apa_text
    assert "分档为"+grade in render(None, out)


def test_all_measured_bounds_but_no_other_names_in_card():
    _, _, out = example("cronbach_alpha", "mean_imputation", .99)
    cfg = build_card_from_output(out).provenance["scale_settings"]
    assert cfg["item_ranges"] == {"q4": [-20,20]}
    assert cfg["missing_strategy"] == "mean_imputation" and cfg["confidence_level"] == .99
    assert cfg["scale_sample"] == {"recorded": True, "n":32}
