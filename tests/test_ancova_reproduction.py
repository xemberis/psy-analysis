"""Execute the two ANCOVA downloads, including scripts rebuilt from a saved card."""
from pathlib import Path
import io
import os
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
    bundle = ResearchDeliverableBundle(project_id="p_demo", title="test",
                                       paper_bundle=paper, analysis_cards=[card])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as z:
        return {key: z.read("reproduce/analysis."+ext).decode()
                for key, ext in [("r", "R"), ("python", "py")]}


def example(strategy, many=True):
    x, z, e = np.random.default_rng(7802).normal(size=(3, 54))
    y = x*.81 - z*.29 + np.repeat([0., -.4, .3], 18) + e
    g = np.repeat(["NA", "01", "1"], 18).astype(object)
    g[0] = None
    df = pd.DataFrame({"结 果'": y, "组别": g, "C": x, "前测 + 1": z,
                       "private_text": ["001", None, "003"]*18,
                       "private_aux": np.where(np.arange(54)%5==2, np.nan, 1.)})
    df.loc[5, "C"] = np.nan
    df.loc[6, "结 果'"] = np.nan
    if strategy == "mean_imputation":
        df.loc[0, "C"] = 3000
        df.loc[8, "C"] = 888
        df["结 果'"] = df["结 果'"].astype(object)
        df.loc[9, "结 果'"] = "bad"
    plan = AnalysisPlan("ancova", ["结 果'"], ["组别"], covariates=["C", "前测 + 1"] if many else ["C"],
                        confidence_level=.99 if many else .90, missing_strategy=strategy,
                        item_ranges={"C": [-5, 5]})
    return df, plan


def check_r(s, expected, sizes, level):
    exe = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not exe:
        exe = next((Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob("R-*/bin/Rscript.exe"), None)
    if not exe:
        pytest.skip("R absent")
    code = [s, f"stopifnot(answer$confidence=={level})",
            'stopifnot(identical(as.character(answer$means$label),c("NA","01","1")))',
            f"stopifnot(all(answer$means$n==c({','.join(map(str,sizes))})))",
            "values <- c(answer$test, answer$means$adjusted, answer$means$se, answer$means$lower, answer$means$upper)",
            f"stopifnot(max(abs(values-c({','.join(map(str,expected))})))<1e-8)"]
    Path("check.R").write_text("\n".join(code),encoding="utf8")
    result = subprocess.run([exe,"--vanilla","check.R"],capture_output=True,timeout=20)
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-480:]


@pytest.mark.parametrize("zipped", [False,True])
@pytest.mark.parametrize("many", [False,True])
@pytest.mark.parametrize("policy", ["listwise","pairwise","mean_imputation","drop_column"])
def test_reproduction(tmp_path, monkeypatch, zipped, many, policy):
    monkeypatch.chdir(tmp_path)
    df, plan = example(policy, many)
    out = run_analysis(df,plan)
    fit = out["result"]
    assert fit is not None
    if policy == "mean_imputation":
        assert fit.n_used == 53 and out["missing_meta"]["imputed_cells"] == {"C": 2, "结 果'": 2}
        assert "未计入" in fit.missing_warning
    scripts = downloaded(out) if zipped else generate_reproducible_code(plan,out)
    df.to_csv("data.csv",index=False)
    assert all("private_text" not in s and "private_aux" not in s for s in scripts.values())
    ns = {}
    exec(compile(scripts["python"],"download.py","exec"),ns)
    answer = ns["answer"]
    assert answer["confidence_level"] == plan.confidence_level
    pd.testing.assert_frame_equal(answer["coef_table"],fit.coef_table,rtol=1e-8,atol=1e-10)
    trio = [fit.f_statistic,fit.p_value,fit.effect_size]
    np.testing.assert_allclose([answer[k] for k in ("f_statistic","p_value","effect_size")],trio)
    check_r(scripts["r"], [*trio, *fit.coef_table[["调整后均值","SE","CI下限","CI上限"]].to_numpy().T.flatten()],
            fit.coef_table["N"],plan.confidence_level)


def test_changed_group_sizes_rejected_even_with_equal_case_total(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df,plan = example("pairwise")
    scripts=downloaded(run_analysis(df,plan))
    df.loc[3,"组别"]="1"
    df.to_csv("data.csv",index=False)
    with pytest.raises(ValueError, match="组.*人数"):
        exec(scripts["python"],{})


def test_only_save_required_settings_and_never_output_raw_labels():
    df,plan = example("mean_imputation")
    df["组别"] = df["组别"].replace("NA","private_label")
    out = run_analysis(df,plan)
    card=build_card_from_output(out)
    saved=card.provenance["ancova_settings"]
    assert "private_" not in repr(saved)
    assert all("private_label" not in text for text in downloaded(out).values())
    assert saved["confidence_level"] == .99 and saved["missing_strategy"] == "mean_imputation"
    plan.ancova_sample = {"sizes":[True,1]}
    with pytest.raises(ValueError):
        generate_reproducible_code(plan)
