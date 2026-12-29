"""Compare the two standalone scripts to the app and independent numeric targets."""
import shutil
import subprocess
from dataclasses import asdict
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.anova import _eta_sq_ci, one_way_anova
from src.analysis.eta_interval import eta_limits
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def frame(shift=7):
    return pd.DataFrame({
        "category": ["B"]*6 + ["A"]*6 + ["C"]*6 + [None, " "],
        "score": [0, 1, 0, 1, 2, 1] + [x+shift for x in (-3, 1, 2, 3, 0, 2)] +
                 [x+2*shift for x in (0, 1, 2, 0, 1, 2)] + [99, 111],
        "extra": [None] + [1] * 19,
    })


def extract(script, language, folder):
    if language == "python":
        context = {}
        exec(compile(script, "<export>", "exec"), context)
        return context["answer"], context["post_hoc"]
    exe = shutil.which("Rscript")
    if not exe:
        pytest.skip("Rscript unavailable")
    path = folder / "check.R"
    path.write_text(script + '\nwrite.csv(answer,"main.csv",row.names=FALSE)\n'
                    'if(nrow(post_hoc)) write.csv(post_hoc,"pairs.csv",row.names=FALSE)\n',
                    encoding="utf8")
    subprocess.run([exe, "--vanilla", str(path)], check=True, cwd=folder, timeout=30)
    post = folder / "pairs.csv"
    return pd.read_csv(folder / "main.csv").iloc[0], pd.read_csv(post) if post.exists() else pd.DataFrame()


@pytest.mark.parametrize("language", ["python", "r"])
@pytest.mark.parametrize("method,policy,shift", [
    ("one_way_anova", "listwise", 7), ("welch_anova", "pairwise", 10),
    ("one_way_anova", "pairwise", 0), ("welch_anova", "drop_column", 0),
    ("one_way_anova", "mean_imputation", 9), ("welch_anova", "mean_imputation", 9),
])
def test_real_exports(method, policy, shift, language, tmp_path):
    df = frame(shift)
    if policy == "mean_imputation":
        df.loc[5, "score"] = 999
    plan = AnalysisPlan(method, ["score"], ["category"], missing_strategy=policy,
                        confidence_level=.975, item_ranges={"score": (-10, 50)})
    out = run_analysis(df, plan)
    r = out["result"]
    path = tmp_path / "sample.csv"
    df.to_csv(path, index=False)
    script = generate_reproducible_code(plan, out, file_name=str(path))[language]
    assert "src.analysis" not in script and "src.output" not in script
    a, pairs = extract(script, language, tmp_path)
    assert bool(a["welch"]) == r.is_welch
    assert a["n"] == (17 if policy == "listwise" else 18)
    assert a["confidence"] == .975
    assert a["F"] == pytest.approx(r.table.iloc[0]["F"], abs=.00051)
    assert a["p"] == pytest.approx(r.table.iloc[0]["p"], abs=1e-10)
    assert a["df1"] == r.table.iloc[0]["df"]
    assert a["df2"] == pytest.approx(r.table.iloc[1]["df"], abs=.00501)
    assert a["eta2"] == pytest.approx(r.effect_size, abs=.000051)
    if r.is_welch:
        assert pd.isna(a["eta_low"]) and pd.isna(a["eta_high"]) and not r.effect_size_ci
    elif r.effect_size_ci:
        import json
        assert [a["eta_low"], a["eta_high"]] == pytest.approx(json.loads(r.effect_size_ci), abs=.000501)
    if not shift:
        assert pairs.empty and r.post_hoc is None
        return
    target = "Games-Howell" if r.is_welch else "Tukey HSD"
    assert len(pairs) == len(r.post_hoc) == 3 and set(pairs.method) == {target}
    assert list(pairs["first"] + " vs " + pairs["second"]) == list(r.post_hoc["比较"])
    for k, field in (("se", "SE"), ("difference", "均值差"), ("p_adj", f"p ({target})")):
        np.testing.assert_allclose(pairs[k], r.post_hoc[field], rtol=1e-8, atol=1e-9)


def test_tukey_column_is_se_of_difference_not_the_range_denominator():
    df = frame().iloc[:17]
    res = one_way_anova(df, "score", "category")
    mse = sum(group.score.var()*(len(group)-1) for _, group in df.groupby("category")) / 14
    for (_, row), (n1,n2) in zip(res.post_hoc.iterrows(), [(6,6), (6,5), (6,5)]):
        se = np.sqrt(mse * (1/n1+1/n2))
        assert row["SE"] == pytest.approx(se)
        expected = stats.studentized_range.sf(np.sqrt(2)*abs(row["均值差"])/se, 3, 14)
        assert row["p (Tukey HSD)"] == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("f,v2,level,ref", [
    (65.7183976564863, 112, .95, (.598275655015179, .755264557857773)),
    (49.710359645048, 113, .99, (.479992133819918, .722701398222865)),
])
def test_interval_matches_independent_beta_mixture(f, v2, level, ref, monkeypatch):
    assert eta_limits(f, 4, v2, level) == pytest.approx(ref, abs=1e-9)
    assert _eta_sq_ci(f, 4, v2, .7, level) != ""
    monkeypatch.setattr(stats.ncf, "cdf", lambda *args: np.nan)
    assert eta_limits(f, 4, v2, level) == pytest.approx(ref, abs=1e-8)


def test_welch_zip_keeps_settings_and_method(tmp_path, monkeypatch):
    plan = AnalysisPlan("welch_anova", ["score"], ["category"], missing_strategy="pairwise",
                        confidence_level=.975)
    df = frame()
    card = build_card_from_output(run_analysis(df, plan))
    assert card.provenance["oneway_settings"] == {"missing_strategy": "pairwise", "confidence_level": .975}
    paper = PaperDraftBundle(title="Study", source="test",
                            sections={"results": PaperSection(name="results", markdown="results", source="test")})
    bundle = ResearchDeliverableBundle(project_id="test", title="Study", paper_bundle=paper,
                                       analysis_cards=[asdict(card)])
    monkeypatch.chdir(tmp_path)
    df.to_csv("data.csv", index=False)
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        r = zf.read("reproduce/analysis.R").decode()
        py = zf.read("reproduce/analysis.py").decode()
    assert "welch=TRUE" in r and "level=0.975" in r
    a, pairs = extract(py, "python", tmp_path)
    assert a["welch"] and a["confidence"] == .975 and a["n"] == 18
    assert set(pairs.method) == {"Games-Howell"}
