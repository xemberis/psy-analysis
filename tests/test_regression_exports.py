"""Small real fits and both script downloads. All CSVs are generated inside tmp_path."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.regression import hierarchical_regression, linear_regression, multiple_regression
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


Y, X, Z, W = "得分", "x, 1", 'z "2"', "预测量 3"


def example():
    rng = np.random.default_rng(187)
    x, z, w, e = rng.normal(size=(4, 23))
    df = pd.DataFrame({X: x, Z: z, W: w, Y: 2*x-.5*z+.3*w+e, "private_aux": x/2})
    df.loc[0, W] = np.nan
    df.loc[1, "private_aux"] = np.nan
    return df


def zip_code(out):
    card = build_card_from_output(out)
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    bundle = ResearchDeliverableBundle(project_id="p_ols", title="demo",
                                        paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        return {lang: zf.read("reproduce/analysis." + ext).decode()
                for lang, ext in [("python", "py"), ("r", "R")]}


def r_check(scripts, r, tmp_path):
    command = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not command:
        command = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not command:
        pytest.skip("R missing")
    lines = [scripts["r"], f"stopifnot(answer$n=={r.n_used})"]
    if r.block_tests is not None:
        for name, field in [("r2", "R²"), ("change", "ΔR²"), ("f_change", "ΔF"), ("p_change", "ΔF p")]:
            values = ",".join(str(v) if np.isfinite(v) else "NA_real_" for v in r.block_tests[field])
            lines.append(f"stopifnot(isTRUE(all.equal(answer$steps${name},c({values}), tolerance=1e-7)))")
    else:
        lines.append(f"stopifnot(abs(tail(answer$steps$r2,1)-{r.r_squared})<.000051)")
    path = tmp_path / "check.R"
    path.write_text("\n".join(lines), encoding="utf8")
    result = subprocess.run([command, "--vanilla", str(path)], cwd=tmp_path, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-480:]


@pytest.mark.parametrize("policy,zipped", [("listwise", False), ("listwise", True),
                                            ("pairwise", False), ("mean_imputation", True)])
def test_three_steps_share_runner_sample_and_block_order(tmp_path, monkeypatch, policy, zipped):
    monkeypatch.chdir(tmp_path)
    plan = AnalysisPlan("hierarchical_regression", [Y], blocks=[[X], [Z], [W]], missing_strategy=policy)
    data = example()
    if policy == "mean_imputation":
        plan.item_ranges = {Z: [-5, 5]}
        data.loc[2, Z] = 999
    out = run_analysis(data, plan)
    r = out["result"]
    assert r.n_used == {"listwise": 21, "pairwise": 22, "mean_imputation": 23}[policy]
    scripts = zip_code(out) if zipped else generate_reproducible_code(plan, out)
    assert all("private_aux" not in code for code in scripts.values())
    data.to_csv("data.csv", index=False)
    ns = {}
    exec(compile(scripts["python"], "download.py", "exec"), ns)
    steps = ns["answer"]["steps"]
    assert ns["answer"]["n"] == r.n_used and len(steps) == 3
    assert ns["blocks"] == [[X], [Z], [W]]
    for key, name in (("r2","R²"), ("change","ΔR²"), ("f_change","ΔF"), ("p_change","ΔF p")):
        np.testing.assert_allclose([s[key] for s in steps], r.block_tests[name], rtol=1e-8, atol=1e-10)
    r_check(scripts, r, tmp_path)
    md = render_qa_as_markdown(generate_defense_qa(plan, out, {}))
    assert f"N = {r.n_used}" in md
    for i, row in r.block_tests.iterrows():
        assert f"第 {i+1} 层" in md and row["进入变量"] in md and f"ΔR² = {row['ΔR²']:.4f}" in md


@pytest.mark.parametrize("kind", ["linear_regression","multiple_regression"])
def test_one_step_finite_rows_and_actual_fit(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    data = example()
    data.loc[2, X] = np.inf
    preds = [X] if kind == "linear_regression" else [X, Z, W]
    r = linear_regression(data, Y, X) if len(preds)==1 else multiple_regression(data, Y, preds)
    plan = AnalysisPlan(kind, [Y], preds, missing_strategy="pairwise")
    out = {"result": r, "test_type": kind}
    scripts = generate_reproducible_code(plan, out)
    data.to_csv("data.csv", index=False)
    ns = {}
    exec(compile(scripts["python"], "download.py", "exec"), ns)
    assert ns["answer"]["n"] == r.n_used
    assert ns["answer"]["steps"][0]["p_change"] == pytest.approx(r.f_p)
    r_check(scripts, r, tmp_path)
    md = render_qa_as_markdown(generate_defense_qa(plan, out, {}))
    assert f"N = {r.n_used}" in md and f"R² = {r.r_squared:.4f}" in md and X in md


def test_perfect_fit_no_spurious_f_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = example()
    data[Y] = data[X] + data[Z]
    plan = AnalysisPlan("hierarchical_regression", [Y], blocks=[[X], [Z]], missing_strategy="pairwise")
    fit = hierarchical_regression(data, Y, plan.blocks)
    out = dict(test_type=plan.test_type, result=fit)
    data.to_csv("data.csv", index=False)
    scripts = generate_reproducible_code(plan, out)
    ns = {}
    exec(scripts["python"], ns)
    assert np.isnan(ns["answer"]["steps"][1]["p_change"])
    r_check(scripts, fit, tmp_path)
    md = render_qa_as_markdown(generate_defense_qa(plan, out, {}))
    assert "未提供有效的增量检验" in md and "nan" not in md


@pytest.mark.parametrize("blocks", [[], [[X]], [[X], []], [[X], [X]], [[Y], [X]]])
def test_incomplete_or_ambiguous_blocks_cannot_become_one_model(blocks):
    with pytest.raises(ValueError, match="层|块|重复"):
        generate_reproducible_code(SimpleNamespace(test_type="hierarchical_regression",
                                                   dependent_vars=[Y], independent_vars=[X,Z], blocks=blocks))


def test_generated_linear_combination_has_no_residual_test(tmp_path, monkeypatch):
    # Generated as Y = Xb with no noise. Recovering b and multiplying back
    # used to report a spurious F > 1e30 on this small full-rank design.
    monkeypatch.chdir(tmp_path)
    data = pd.DataFrame([
        [0.7777846313059749, -0.3873713027915401, 0.5507907595033734, 0.27954221649273137],
        [-0.49310525123274984, 0.24044076291757757, 1.2039992480641801, -0.9829971988949581],
        [0.292028683203917, 0.4104914768438105, -0.5619356893688066, 0.2890891948074493],
        [0.14225613195107775, -1.0387112891490522, 1.4201543067400373, -0.2595951497745182],
        [0.06515225171991991, -0.8613178231220254, -1.158740860664002, 0.971580989864983],
        [0.2758940126078144, -1.1415632931988515, 0.8948627096066994, 0.12492044589332713],
        [0.5354323508780897, 0.19166199169393286, 2.071954123675826, -0.8657280830750288],
        [1.333040772339198, 1.6266444834958755, -0.02364302395578625, 0.09376600127196744],
        [-0.3972451537578875, 0.4104624863626952, -0.7381224401755384, 0.012319894185549268],
        [0.8643351842003276, -0.10855662030721935, 2.043884162961197, -0.5588702735795558],
        [-0.6336672332550154, -0.3556475719081901, 1.3734906143406482, -0.915031908372638],
        [-0.23541652031579471, -1.962603419021503, 0.7149137524950908, 0.26372345305359557],
        [0.7214320605276755, -0.4756148809732299, 0.952199954849216, 0.07489425772892444],
        [0.05260925156278311, -0.6702062628158741, 1.74902150734745, -0.6214989185395905],
        [2.64286317045937, 2.113583620647851, -0.7521525363444421, 0.9838290238834843],
    ], columns=["a", "b", "c", "y"])
    plan = AnalysisPlan("hierarchical_regression", ["y"], blocks=[["a"], ["b"], ["c"]])
    out = run_analysis(data, plan)
    res = out["result"]
    assert res.f_p is None and res.f_stat is None
    assert res.coef_table["p"].isna().all()
    assert np.isnan(res.block_tests.iloc[-1]["ΔF p"])
    assert np.isfinite(res.block_tests.iloc[1]["ΔF p"])
    scripts = generate_reproducible_code(plan, out)
    data.to_csv("data.csv", index=False)
    ns = {}
    exec(scripts["python"], ns)
    assert np.isnan(ns["answer"]["steps"][-1]["p_change"])
    r_check(scripts, res, tmp_path)


def test_changed_plan_cannot_silently_regroup_fitted_blocks():
    plan = AnalysisPlan("hierarchical_regression", [Y], blocks=[[X], [Z], [W]])
    out = run_analysis(example(), plan)
    plan.blocks = [[X, Z], [W]]
    with pytest.raises(ValueError, match="分层计划"):
        generate_reproducible_code(plan, out)
    assert any("分层计划" in warning for warning in build_card_from_output(out).warnings)


def test_missing_evidence_does_not_assume_significance_or_an_effect():
    plan = AnalysisPlan("linear_regression", [Y], [X])
    md = render_qa_as_markdown(generate_defense_qa(plan, {"test_type": plan.test_type}, {}))
    assert "没有记录可核实的斜率" in md and "未记录有效样本量" in md
    assert "R² =" not in md and "B =" not in md
