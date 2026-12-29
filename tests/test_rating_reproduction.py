"""Replay complete-case nominal and weighted agreement in both script formats."""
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


def exported_card(card):
    paper = PaperDraftBundle(title="sample", source="test", sections={
        "results": PaperSection(name="results", markdown="sample", source="test")})
    bundle = ResearchDeliverableBundle(project_id="sample", title="sample", paper_bundle=paper,
                                       analysis_cards=[json.loads(json.dumps(asdict(card), default=str))])
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as z:
        return {lang: z.read("reproduce/analysis."+ext).decode()
                for lang, ext in [("r", "R"), ("python", "py")]}


def example(method, typ):
    values = {"number": [2, 10, 1], "string": ["01", "NA", "1"], "zh": ["低", "高", "一般"]}[typ]
    gap = 4 if typ == "number" else "empty"
    columns = ["评定 A", "评定 B", "C"]
    df = pd.DataFrame(np.array(values)[np.random.default_rng(170).integers(0, 3, (96, 3))], columns=columns)
    df.loc[3, columns[0]] = None
    df.loc[6, columns[2]] = None
    if typ != "number":
        df.loc[3, columns[1]] = "只在无效行"
        df.loc[8, columns[1]] = "\u3000"
    df["unused"] = np.nan
    if method == "cohens_kappa":
        p = AnalysisPlan(method, [], rater1_col=columns[0], rater2_col=columns[1],
                         kappa_weights="quadratic", confidence_level=.99,
                         category_order=[values[2], values[0], gap, values[1]])
    else:
        p = AnalysisPlan(method, [], rater_cols=columns)
    out = run_analysis(df, p)
    assert out["result"] is not None, out["errors"]
    return df, p, out


@pytest.mark.parametrize("method", ["cohens_kappa", "fleiss_kappa"])
@pytest.mark.parametrize("typ", ["number", "string", "zh"])
@pytest.mark.parametrize("lang", ["python", "r"])
def test_agreement_scripts(method, typ, lang, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, p, out = example(method, typ)
    original = out["result"]
    assert original.n_cases == 96 - 1 - (typ != "number") - (method == "fleiss_kappa")
    df.to_csv("data.csv", index=False)
    code = exported_card(build_card_from_output(out))[lang]
    assert code == generate_reproducible_code(p, out)[lang]
    if lang == "python":
        ns = {}
        exec(code, ns)
        res = ns["result"]
        assert res.estimate == pytest.approx(original.estimate, abs=1e-12)
        assert res.n_cases == original.n_cases
        assert (res.ci_lower, res.ci_upper) == (original.ci_lower, original.ci_upper)
    else:
        r = shutil.which("Rscript")
        if not r:
            pytest.skip("Rscript unavailable")
        path = tmp_path / "check.R"
        path.write_text(code + '\nwrite.csv(data.frame(kappa=kappa,n=nrow(x),low=ci[1],hi=ci[2]),'
                        '"stats.csv",row.names=FALSE)\n', encoding="utf8")
        subprocess.run([r, "--vanilla", str(path)], check=True, timeout=20)
        row = pd.read_csv("stats.csv").iloc[0]
        assert row.kappa == pytest.approx(original.estimate, abs=1e-12)
        assert row.n == original.n_cases
        if original.has_interval:
            assert [round(row.low, 3), round(row.hi, 3)] == [original.ci_lower, original.ci_upper]
        else:
            assert np.isnan(row.low) and np.isnan(row.hi)


def test_agreement_does_not_accept_changed_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, p, out = example("cohens_kappa", "string")
    df.iloc[:-1].to_csv("data.csv", index=False)
    with pytest.raises(ValueError, match="评分|人数|样本"):
        exec(generate_reproducible_code(p, out)["python"], {})


def test_fitted_levels_and_columns_do_not_follow_edits():
    _, plan, out = example("cohens_kappa", "string")
    direct = generate_reproducible_code(plan, out)
    plan.kappa_weights = "linear"
    plan.confidence_level = .9
    plan.rater1_col = "C"
    plan.category_order.clear()
    card = build_card_from_output(out)
    assert exported_card(card) == direct
    cfg = card.provenance["rating_settings"]["rating_settings"]
    assert cfg["slots"] == [2, 1, 4] and cfg["width"] == 4
    assert "empty" not in json.dumps(cfg) and "只在无效行" not in str(cfg)
    assert card.variables["dependent"] == ["评定 A", "评定 B"]


def test_invalid_slots_rejected_and_old_settings_flagged():
    _, plan, out = example("cohens_kappa", "string")
    card = build_card_from_output(out)
    cfg = card.provenance["rating_settings"]["rating_settings"]
    plan.dependent_vars = card.variables["dependent"]
    plan.rating_settings = dict(cfg, slots=[1, 2, 2])
    with pytest.raises(ValueError, match="等级间距"):
        generate_reproducible_code(plan, {})
    card.provenance.clear()
    assert all("缺少原评分依据" in script for script in exported_card(card).values())


def test_perfect_pair_does_not_create_interval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"r1": [0, 1, 2] * 8, "r2": [0, 1, 2] * 8})
    df.to_csv("data.csv", index=False)
    out = run_analysis(df, AnalysisPlan("cohens_kappa", ["r1", "r2"]))
    ns = {}
    exec(exported_card(build_card_from_output(out))["python"], ns)
    assert ns["result"].estimate == 1 and not ns["result"].has_interval
