"""Run the downloaded code on fresh inputs and compare with the recorded analysis."""
import io
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import pandas as pd
import pytest

from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.analysis.ttest import _standardized_interval
from src.output.code_exporter import generate_reproducible_code
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan


def _sample():
    return pd.DataFrame({
        "arm": ["Z", "A", "Z", "A", "Z", "Z", "A", "A", "A", "A", "Z", "Z", "  ", None],
        "value": [None, -4, 5, 7, 6, 5, -5, 12, 11, -8, 6, 7, 8, 99],
        "later": [1., -7, 0, 3, 4, 5, 1, 3, -4, 5, None, 1, 2, 0],
        "other": [1.] * 8 + [None] + [2.] * 5,
    })


def _check(values, result):
    assert values["n_input"] == result.n_input
    assert values["n_used"] == result.n_used
    assert values["confidence"] == result.confidence_level
    assert bool(values["welch"]) == result.is_welch
    assert values["measure"] == ("dz" if result.test_type == "paired" else "d")
    if result.test_type != "one_sample":
        assert values["comparison"] == result.comparison
    assert values["t"] == pytest.approx(result.t_statistic, abs=.000501)
    assert values["df"] == pytest.approx(result.df, abs=.00501)
    assert values["p"] == pytest.approx(result.p_value, abs=1e-10)
    assert values["effect"] == pytest.approx(result.effect_size, abs=.000501)
    for key, attr in (("difference", "mean_diff"), ("low", "ci_lower"), ("high", "ci_upper")):
        assert values[key] == pytest.approx(getattr(result, attr), abs=1e-8)
    for key, attr in (("effect_low", "effect_size_ci_lower"), ("effect_high", "effect_size_ci_upper")):
        if result.is_welch:
            assert pd.isna(values[key]) and getattr(result, attr) is None
        else:
            assert values[key] == pytest.approx(getattr(result, attr), abs=.000501)


def _run(script, path):
    if path == "python":
        context = {}
        exec(compile(script, "<downloaded>", "exec"), context)
        return context["answer"]
    rscript = shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript not on PATH")
    src = path / "reproduce.R"
    src.write_text(script + '\nwrite.csv(answer, "answer.csv", row.names=FALSE)\n', encoding="utf-8")
    subprocess.run([rscript, "--vanilla", str(src)], cwd=path, check=True, timeout=30)
    return pd.read_csv(path / "answer.csv").iloc[0]


@pytest.mark.parametrize("method,columns,policy", [
    ("independent_ttest", ["value"], "pairwise"),
    ("independent_t_test", ["value"], "listwise"),
    ("independent_ttest", ["value"], "mean_imputation"),
    ("paired_t_test", ["later", "value"], "pairwise"),
    ("paired_ttest", ["value", "later"], "mean_imputation"),
    ("one_sample_ttest", ["value"], "drop_column"),
    ("one_sample_ttest", ["value"], "listwise"),
])
@pytest.mark.parametrize("language", ["python", "r"])
def test_downloaded_contrast(method, columns, policy, language, tmp_path):
    df = _sample()
    p = AnalysisPlan(method, columns, ["arm"] if method.startswith("independent") else [],
                     confidence_level=.975, test_value=7.25, missing_strategy=policy,
                     item_ranges={"value": (-5, 10)})
    out = run_analysis(df, p)
    r = out["result"]
    assert r is not None and p.test_type == method
    assert out["test_type"] == method.replace("_t_test", "_ttest")
    if method.startswith("independent") and policy == "pairwise":
        assert r.comparison == "Z − A" and r.is_welch
    path = tmp_path / "measures.csv"
    df.to_csv(path, index=False)
    code = generate_reproducible_code(p, out, file_name=str(path))[language]
    assert "src.analysis" not in code and "src.output" not in code
    _check(_run(code, "python" if language == "python" else tmp_path), r)


@pytest.mark.parametrize("value", [1.6, 3.2, 80.0, 1250.0])
def test_standardized_ci_reflects_without_losing_endpoints(value):
    df = 13
    scale = (df+1)**.5
    positive = _standardized_interval(value/scale, scale, df, .975)
    negative = _standardized_interval(-value/scale, scale, df, .975)
    assert None not in positive and None not in negative
    assert negative == (-positive[1], -positive[0])
    if value == 1.6:
        assert positive == (-.207, 1.048)


@pytest.mark.parametrize("as_dict", [False, True])
def test_zip_keeps_nondefault_null_and_confidence(as_dict, tmp_path, monkeypatch):
    df = _sample()
    p = AnalysisPlan("one_sample_ttest", ["value"], confidence_level=.975,
                     test_value=7.25, missing_strategy="mean_imputation",
                     item_ranges={"value": (-5, 10)})
    out = run_analysis(df, p)
    card = build_card_from_output(out)
    assert card.provenance["t_settings"]["test_value"] == 7.25
    paper = PaperDraftBundle(title="Example", source="test",
                            sections={"results": PaperSection(name="results", markdown="results", source="test")})
    bundle = ResearchDeliverableBundle(project_id="contrast", title="Example", paper_bundle=paper,
                                       analysis_cards=[asdict(card) if as_dict else card])
    monkeypatch.chdir(tmp_path)
    df.to_csv("data.csv", index=False)
    with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as zf:
        script = zf.read("reproduce/analysis.py").decode("utf-8")
        assert "mu=7.25" in zf.read("reproduce/analysis.R").decode("utf-8")
    _check(_run(script, "python"), out["result"])
