"""Reproduce single/average ICC and retest from the actual rating and wave columns."""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.analysis.reliability import intraclass_correlation
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.code_exporter import generate_reproducible_code
from src.parser.intent_resolver import AnalysisPlan
from tests.test_rating_reproduction import exported_card

KINDS = ["ICC1", "ICC2", "ICC3", "ICC1k", "ICC(A,k)", "ICC(C,k)", "retest"]
COLS = ["评定 A", "评定 B", "C"]


def panel(kind, policy):
    rng = np.random.default_rng(227)
    scores = rng.normal(size=(60, 1)) + rng.normal(scale=.6, size=(60, 3)) + [0, 1, -1]
    df = pd.DataFrame(scores, columns=COLS)
    df["text"] = [None, "001"] * 30
    df["outside"] = [3., np.nan, 4.] * 20
    df.loc[0, COLS[0]] = np.nan
    if policy == "mean_imputation":
        df.loc[4, COLS[1]] = 1000.
    opts = dict(missing_strategy=policy, confidence_level=.99, item_ranges={COLS[1]: (-4., 4.)})
    if kind == "retest":
        plan = AnalysisPlan("test_retest", [], time1_col=COLS[1], time2_col=COLS[0], **opts)
    else:
        plan = AnalysisPlan("icc", [], rater_cols=COLS, icc_type=kind, **opts)
    out = run_analysis(df, plan)
    assert out["result"] is not None, out["errors"]
    return df, plan, out


@pytest.mark.parametrize("lang", ["python", "r"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("policy", ["listwise", "mean_imputation"])
def test_fitted_agreement_archive(kind, policy, lang, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    df, plan, out = panel(kind, policy)
    fit = out["result"]
    assert fit.n_cases == (39 if policy == "listwise" else 60)
    df.to_csv("data.csv", index=False)
    scripts = exported_card(build_card_from_output(out))
    assert scripts[lang] == generate_reproducible_code(plan, out)[lang]
    if lang == "python":
        ns = {}
        exec(scripts[lang], ns)
        assert len(ns["x"]) == fit.n_cases
        if kind == "retest":
            actual = ns["values"]
        else:
            result = ns["result"]
            assert result.icc_type == fit.icc_type
            actual = [result.estimate, result.ci_lower, result.ci_upper]
    else:
        exe = shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path = tmp_path / "check.R"
        path.write_text(scripts[lang]+'\nwrite.csv(data.frame(v=c(n,values)),"check.csv",row.names=FALSE)\n',
                        encoding="utf8")
        subprocess.run([exe, "--vanilla", str(path)], check=True, timeout=25)
        n, *actual = pd.read_csv("check.csv").v
        assert n == fit.n_cases
    np.testing.assert_allclose(actual, [fit.estimate, fit.ci_lower, fit.ci_upper], rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("kind", KINDS[:-1])
def test_common_unit_and_baseline_leave_icc_unchanged(kind):
    frame = pd.DataFrame(np.random.default_rng(83).integers(-8, 9, (50, 3))
                         + 2*np.arange(50)[:, None], columns=COLS)
    ref = intraclass_correlation(frame, COLS, kind)
    extreme = intraclass_correlation((1 + frame / 1024) * 1e307, COLS, kind)
    assert (extreme.estimate, extreme.ci_lower, extreme.ci_upper) == pytest.approx(
        (ref.estimate, ref.ci_lower, ref.ci_upper), abs=1e-10)


def test_changed_input_detected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df, plan, out = panel("ICC1k", "listwise")
    df.loc[10, "outside"] = 4.
    df.to_csv("data.csv", index=False)
    with pytest.raises(ValueError, match="样本|缺失"):
        exec(generate_reproducible_code(plan, out)["python"], {})


@pytest.mark.parametrize("kind", ["retest", "ICC(A,k)"])
def test_archive_reflects_original_fit_even_after_plan_changes(kind):
    _, plan, out = panel(kind, "mean_imputation")
    direct = generate_reproducible_code(plan, out)
    plan.icc_type = "ICC1"
    plan.missing_strategy = "listwise"
    plan.rating_columns = ["X", "Y"]
    plan.rater_cols = ["R1", "R2"]
    plan.time1_col = "M1"
    plan.item_ranges.clear()
    assert generate_reproducible_code(plan, out) == direct
    assert exported_card(build_card_from_output(out)) == direct


def test_perfect_agreement_r_reports_no_unjustified_limits(tmp_path, monkeypatch):
    exe = shutil.which("Rscript")
    if not exe:
        pytest.skip("Rscript unavailable")
    monkeypatch.chdir(tmp_path)
    scores = pd.DataFrame({"x": np.arange(16), "y": np.arange(16)})
    scores.to_csv("data.csv", index=False)
    out = run_analysis(scores, AnalysisPlan("icc", ["x", "y"], icc_type="ICC3k"))
    code = exported_card(build_card_from_output(out))["r"]
    script = tmp_path / "equal.R"
    script.write_text(code+'\nstopifnot(values[1]==1,all(is.na(values[2:3])))\n', encoding="utf8")
    subprocess.run([exe, "--vanilla", str(script)], check=True, timeout=25)
