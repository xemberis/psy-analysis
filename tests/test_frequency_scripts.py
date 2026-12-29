"""Execute the two actual downloads using tiny generated categorical CSVs."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import pandas as pd
import pytest

from src.analysis.chi_square import chi_square_gof, chi_square_independence
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def downloaded(output):
    card = build_card_from_output(output)
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    bundle = ResearchDeliverableBundle(project_id="p_counts", title="demo",
                                        paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        return {lang: zf.read("reproduce/analysis." + ext).decode()
                for lang, ext in [("python", "py"), ("r", "R")]}


def run_files(tmp_path, monkeypatch, data, scripts, fit, name="data.csv", *, expected_n=None):
    monkeypatch.chdir(tmp_path)
    data.to_csv(name, index=False, encoding="utf-8-sig")
    scope = {}
    exec(compile(scripts["python"], "download.py", "exec"), scope)
    expected = [fit.chi_sq, fit.df, fit.p_value, fit.effect_size]
    assert [scope[k] for k in ("chi2", "dof", "p")] == pytest.approx(expected[:3])
    assert scope["effect"] == pytest.approx(fit.effect_size)
    if expected_n is None:
        expected_n = len(data.dropna(subset=list(data.columns[:-1])))
    assert scope["n"] == expected_n
    for field, endpoint in (("lower", fit.effect_size_ci_lower), ("upper", fit.effect_size_ci_upper)):
        if endpoint is None:
            assert scope[field] is None
        else:
            assert scope[field] == pytest.approx(endpoint)
    r = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not r:
        r = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not r:
        pytest.skip("R missing")
    checks = [
        "v <- c(fit$statistic, fit$parameter, fit$p.value, answer$effect)",
        f"stopifnot(max(abs(v-c({','.join(map(str, expected))})))<1e-8)",
        f"stopifnot(answer$n=={scope['n']}, answer$small=={scope['below_5']})",
    ]
    if fit.effect_size_ci_lower is not None:
        checks += [f"stopifnot(abs(answer$lower-{fit.effect_size_ci_lower})<1e-7)",
                   f"stopifnot(abs(answer$upper-{fit.effect_size_ci_upper})<1e-7)"]
    Path("check.R").write_text(scripts["r"] + "\n" + "\n".join(checks), encoding="utf-8")
    done = subprocess.run([r, "--vanilla", "check.R"], capture_output=True, timeout=20)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-650:]


@pytest.mark.parametrize("zipped", [False, True])
def test_nonuniform_gof_with_unobserved_planned_category(tmp_path, monkeypatch, zipped):
    col = '题 "A"'
    label = "private-text-category"
    x = pd.Categorical(["02"]*7 + ["2"]*8 + [label]*5 + [None], categories=[label,"2","02","absent"])
    df = pd.DataFrame({col: x, "unused": None})
    plan = AnalysisPlan("chi_square_gof", [col])
    fit = chi_square_gof(df, col, [.1,.2,.3,.4])
    out = {"test_type": plan.test_type, "plan": plan, "result": fit}
    scripts = downloaded(out) if zipped else generate_reproducible_code(plan, out)
    assert all(label not in code and "absent" not in code and "unused" not in code for code in scripts.values())
    run_files(tmp_path, monkeypatch, df, scripts, fit)


def test_one_column_uniform_without_fitted_result(tmp_path, monkeypatch):
    data = pd.DataFrame({"G": ["01"]*6+["1"]*4+["NA"]*3+[None], "noise": None})
    plan = AnalysisPlan("chi_square_gof", ["G"])
    scripts = generate_reproducible_code(plan, file_name="check file.csv")
    run_files(tmp_path, monkeypatch, data, scripts, chi_square_gof(data, "G"), "check file.csv")


@pytest.mark.parametrize("kind,ivs,dvs", [
    ("chi_square_independence", ["组","选项"], []), ("chi_square_test", ["组"], ["选项"])])
def test_independence_both_plan_shapes(tmp_path, monkeypatch, kind, ivs, dvs):
    df = pd.DataFrame({"组": ["A"]*10+["B"]*10+[None,"A"],
                       "选项": ["2"]*8+["10"]*2+["2"]*3+["10"]*7+["2",None], "extra": None})
    plan = AnalysisPlan(kind, dvs, ivs)
    fit = chi_square_independence(df, "组", "选项")
    scripts = generate_reproducible_code(plan, {"result": fit})
    run_files(tmp_path, monkeypatch, df, scripts, fit)


@pytest.mark.parametrize("kind", ["chi_square", "chi_square_gof"])
def test_no_fabricated_columns_when_variables_missing(kind):
    with pytest.raises(ValueError, match="变量"):
        generate_reproducible_code(AnalysisPlan(kind))


def test_numeric_sort_and_unused_missing_cells(tmp_path, monkeypatch):
    data = pd.DataFrame({"id": [2]*6+[10]*4+[30]*3+[None], "unused": None})
    plan = AnalysisPlan("chi_square_gof", ["id"])
    fit = chi_square_gof(data, "id", [.1, .5, .4])
    scripts = generate_reproducible_code(plan, {"result": fit}, file_name="数据.csv")
    run_files(tmp_path, monkeypatch, data, scripts, fit, "数据.csv")


def masked_input(kind, policy="listwise"):
    data = pd.DataFrame({
        "g": ["A","A","B","B"] * 12 + ["A"] * 48,
        "hidden_aux": [1.] * 48 + [None] * 36 + [1.] * 12,
        "y": ["NA","01","NA","01"] * 12 + ["NA"] * 48,
        "hidden_aux_2": [1.] * 60 + [None] * 36,
        "numeric_looking_text": ["007",None] * 48,
    })
    plan = AnalysisPlan(kind, ["y"], [] if kind == "chi_square_gof" else ["g"], missing_strategy=policy)
    return data, plan, run_analysis(data, plan)


@pytest.mark.parametrize("kind", ["chi_square_gof", "chi_square_independence"])
@pytest.mark.parametrize("zipped", [False, True])
def test_original_numeric_screen_survives_csv_and_zip(tmp_path, monkeypatch, kind, zipped):
    data, plan, out = masked_input(kind)
    assert out["missing_meta"]["rows_removed"] == 48
    fit = out["result"]
    assert fit.p_value == 1
    code = downloaded(out) if zipped else generate_reproducible_code(plan, out)
    assert all("hidden_aux" not in script and "numeric_looking_text" not in script for script in code.values())
    run_files(tmp_path, monkeypatch, data, code, fit, expected_n=48)


def test_pairwise_does_not_apply_whole_table_screen(tmp_path, monkeypatch):
    data, plan, out = masked_input("chi_square_independence", "pairwise")
    assert out["result"].p_value < .05
    run_files(tmp_path, monkeypatch, data, downloaded(out), out["result"], expected_n=96)


@pytest.mark.parametrize("change", ["order", "count", "width", "category"])
def test_changed_csv_cannot_silently_use_old_row_filter(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    data, plan, out = masked_input("chi_square_gof")
    code = downloaded(out)
    if change == "order":
        data = data.iloc[:, [1,0,2,3,4]]
    if change == "count":
        data.loc[72, "hidden_aux"] = 1.
    if change == "width":
        data["extra"] = 1
    if change == "category":
        data.loc[0, "y"] = None
    data.to_csv("data.csv", index=False)
    with pytest.raises(ValueError, match="缺失|列数|样本|观测"):
        exec(code["python"], {})


def test_legacy_settings_are_checked_before_generating_script():
    from types import SimpleNamespace
    plan = SimpleNamespace(test_type="chi_square_gof", dependent_vars=["id"],
                           frequency_settings=dict(proportions=[.3,.7], positions=[1,1], mode="text"))
    with pytest.raises(ValueError, match="位置"):
        generate_reproducible_code(plan)
    plan.frequency_settings["positions"] = [1,2]
    plan.frequency_settings["proportions"] = [0.6, "bad"]
    with pytest.raises(ValueError, match="比例"):
        generate_reproducible_code(plan)


@pytest.mark.parametrize("bad", [{"positions": [2, 2]}, {"positions": [2, True]},
                                {"missing": [12, 20]}, {"removed": -1}, {"n": True}])
def test_invalid_saved_sample_is_rejected(bad):
    from types import SimpleNamespace
    _, _, out = masked_input("chi_square_independence")
    sample = build_card_from_output(out).provenance["frequency_sample"]
    assert sample == dict(positions=[2, 4], width=5, removed=48, missing=[36, 36], n=48, recorded=True)
    plan = SimpleNamespace(test_type="chi_square_independence", independent_vars=["g", "y"],
                           frequency_sample=dict(sample, **bad))
    with pytest.raises(ValueError):
        generate_reproducible_code(plan)


def test_incomplete_screen_keeps_results_and_omits_unverifiable_scripts():
    _, plan, out = masked_input("chi_square_gof")
    del out["missing_meta"]["listwise_audit"]
    with pytest.raises(ValueError, match="原始列号"):
        generate_reproducible_code(plan, out)
    card = build_card_from_output(out)
    assert card.apa_text and any("原始列号" in w for w in card.warnings)
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    bundle = ResearchDeliverableBundle(project_id="broken", title="demo", paper_bundle=paper,
                                        analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        assert not any(n.startswith("reproduce/analysis.") for n in zf.namelist())
        assert any("脚本未生成" in w for w in json.loads(zf.read("manifest.json"))["warnings"])


def test_changed_input_categories_do_not_silently_reassign_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"group": list("ABABAB")})
    plan = AnalysisPlan("chi_square_gof", ["group"])
    result = chi_square_gof(df, "group", [.4,.6])
    code = generate_reproducible_code(plan, {"result": result})["python"]
    pd.DataFrame({"group": list("ABCD")}).to_csv("data.csv", index=False)
    with pytest.raises(ValueError, match="观测类别"):
        exec(compile(code, "download.py", "exec"), {})


def test_generic_export_handles_more_than_100_levels(tmp_path, monkeypatch):
    data = pd.DataFrame({"g": ["x"+str(i) for i in range(101)] + ["x0"]*12, "unused": None})
    plan = AnalysisPlan("chi_square_gof", ["g"])
    fit = chi_square_gof(data, "g")
    scripts = generate_reproducible_code(plan, {"result": fit})
    run_files(tmp_path, monkeypatch, data, scripts, fit)


def test_old_card_declares_proportion_fallback():
    paper = PaperDraftBundle(title="demo", source="test", sections={
        "results": PaperSection(name="结果", markdown="demo", source="test")})
    card = {"method_id": "chi_square_gof", "variables": {"dependent": ["g"]}, "apa_text": "demo"}
    bundle = ResearchDeliverableBundle(project_id="legacy", title="demo",
                                        paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        assert any("等比例" in note for note in json.loads(zf.read("manifest.json"))["warnings"])
        assert "等比例" in zf.read("reproduce/analysis.R").decode()
        assert "等比例" in zf.read("reproduce/analysis.py").decode()
