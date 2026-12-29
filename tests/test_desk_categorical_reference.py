"""Verify the research desk against independently executed, synthetic CSV/R fixtures."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, generate_code, generate_run_code
from src.desk.r_reference import export_csv


def _rscript():
    cmd = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not cmd:
        path = Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R"
        cmd = next(path.glob("R-*/bin/Rscript.exe"), None)
    if not cmd:
        pytest.skip("Install R to check the downloaded script")
    return str(cmd)


def _run(tmp_path, code, data, check):
    (tmp_path / "data.csv").write_bytes(data)
    (tmp_path / "check.R").write_text(
        "near <- function(a,b) stopifnot(length(a)==1,abs(a-b)<1e-9)\n" + code + "\n" + check + "\n",
        encoding="utf8",
    )
    result = subprocess.run(
        [_rscript(), "--vanilla", "check.R"], cwd=tmp_path,
        capture_output=True, timeout=25, check=False,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-700:]


def _plan(method, **options):
    cols = ["arm"] if method == "chi_square_gof" else ["arm", "outcome"]
    return {"method": method, "variables": cols, "groups": [], "options": options}


def _data(rows=("Z", "A"), cols=("no", "yes"), values=((8, 2), (3, 7))):
    frame = pd.DataFrame(
        [(a, b) for i, a in enumerate(rows) for j, b in enumerate(cols)
         for _ in range(values[i][j])], columns=["arm", "outcome"]
    )
    frame["private"] = "not-for-r"
    return frame


def _replay(tmp_path, frame, spec, result, check):
    script = generate_run_code({"plan": spec, "result": result}, "r")
    data = export_csv(frame, spec)
    assert b"not-for-r" not in data and "not-for-r" not in script
    _run(tmp_path, script, data, check)


def test_yates_changes_decision_but_not_pearson_effect(tmp_path):
    spec = _plan("chi_square")
    frame = _data()
    result = analyze(frame, spec)
    test = result["statistics"]
    raw = 20 * 50**2 / (10 * 10 * 11 * 9)
    corrected = 20 * (50 - 20/2)**2 / (10 * 10 * 11 * 9)
    assert test["yates_corrected"] is True
    assert test["chi_sq"] == pytest.approx(corrected)
    assert test["effect_size"] == pytest.approx((raw/20)**.5)
    assert stats.chi2.sf(raw, 1) < .05 < test["p_value"]
    _replay(tmp_path, frame, spec, result,
            "stopifnot(answer$yates); near(fit$statistic,320/99); near(answer$raw,500/99); "
            "near(answer$effect,5/sqrt(99)); near(fit$p.value,.07219819770165774)")


def test_blank_groups_do_not_invent_levels_and_rows_are_first_variable(tmp_path):
    frame = _data(cols=("no", "yes", "other"), values=((1, 1, 1), (1, 1, 1)))
    frame.loc[6] = ["   ", "no", "not-for-r"]
    frame.loc[7] = ["A", "\u3000", "not-for-r"]
    frame.loc[8] = [None, "yes", "not-for-r"]
    pristine = frame.copy(deep=True)
    spec = _plan("chi_square")
    result = analyze(frame, spec)
    meta = result["preprocessing"]
    assert (result["n"], meta["n_after"], meta["rows_removed"]) == (6, 6, 3)
    tab = next(t for t in result["tables"] if t["title"] == "列联表")
    assert tab["columns"] == ["arm", "no", "other", "yes"]
    assert tab["rows"] == [["A", 1, 1, 1], ["Z", 1, 1, 1]]
    assert result["statistics"]["df"] == 2 and not result["statistics"]["yates_corrected"]
    _replay(tmp_path, frame, spec, result,
            "stopifnot(identical(dim(tab),c(2L,3L)),!answer$yates,answer$n==6); "
            "near(fit$statistic,0);near(fit$p.value,1)")
    pd.testing.assert_frame_equal(frame, pristine)


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_explicit_order_fisher_matches_sample_or_and_exact_tail(tmp_path, alternative):
    spec = _plan("fisher_exact", row_order=["Z","A"], column_order=["yes","no"],
                 alternative=alternative)
    frame = _data()
    result = analyze(frame, spec)
    target = stats.fisher_exact([[2, 8], [7, 3]], alternative=alternative)
    assert result["statistics"]["p"] == pytest.approx(target.pvalue)
    assert result["statistics"]["odds_ratio"] == pytest.approx(3/28)
    _replay(tmp_path, frame, spec, result, "stopifnot(tab[1,1]==2,tab[2,2]==3); "
            "near(answer$sample_OR,3/28); stopifnot(abs(answer$conditional_OR-3/28)>.01); "
            f"near(fit$p.value,{target.pvalue})")


@pytest.mark.parametrize("levels,first", [((2, 10), "2"), (("2", "10"), "10")])
def test_stored_category_type_preserves_lexical_or_numeric_order(tmp_path, levels, first):
    frame = _data(rows=levels, cols=("01", "NA"))
    spec = _plan("fisher_exact", alternative="greater")
    result = analyze(frame, spec)
    _replay(tmp_path, frame, spec, result,
            f'stopifnot(rownames(tab)[1]=="{first}",identical(colnames(tab),c("01","NA")));'
            f'near(fit$p.value,{result["statistics"]["p"]})')


def test_zero_cell_infinite_odds(tmp_path):
    frame = _data(values=((0, 5), (3, 7)))
    spec = _plan("fisher_exact")
    result = analyze(frame, spec)
    assert result["statistics"]["odds_ratio"] is None
    _replay(tmp_path, frame, spec, result, "stopifnot(is.infinite(answer$sample_OR))")


def test_goodness_of_fit_keeps_planned_zero_count_and_nonuniform_expectation(tmp_path):
    spec = _plan("chi_square_gof", category_order=["Z","A","unobserved"],
                 expected_props=[.3,.4,.3])
    frame = _data()
    result = analyze(frame, spec)
    assert result["statistics"]["chi_square"] == pytest.approx(55/6)
    assert result["statistics"]["cohen_w"] == pytest.approx((55/120)**.5)
    _replay(tmp_path, frame, spec, result,
            'stopifnot(identical(names(tab),c("Z","A","unobserved")),tab[3]==0);'
            'near(fit$statistic,55/6);near(answer$effect,sqrt(55/120));'
            'near(answer$lower,.164047001409192);near(answer$upper,1.086020336968044)')


def test_frequency_boundary_survives_r_export(tmp_path):
    frame = pd.DataFrame({"arm": np.repeat(list("abcd"), [6, 34, 13, 9])})
    spec = _plan("chi_square_gof", category_order=list("abcd"), expected_props=[5/62, 35/62, 13/62, 9/62])
    result = analyze(frame, spec)
    _replay(tmp_path, frame, spec, result,
            'near(answer$small,0);near(fit$statistic,1/5+1/35);'
            'near(small_expected(c(5,5-4*.Machine$double.eps,5-1e-11)),1)')


def test_order_metadata_does_not_include_observed_category_values():
    spec = _plan("fisher_exact")
    frame = _data(rows=("classification-A", "classification-B"))
    result = analyze(frame, spec)
    code = generate_run_code({"plan":spec,"result":result}, "r")
    assert "classification-" not in code
    with pytest.raises(ValueError, match="备择"):
        generate_code(_plan("fisher_exact",alternative='greater");stop("x"'), "r")


def test_nonfinite_numeric_codes_excluded_but_negative_numeric_codes_permitted(tmp_path):
    spec = _plan("chi_square")
    frame = _data(rows=(-2., 10.))
    frame.loc[20] = [np.inf, "yes", "not-for-r"]
    result = analyze(frame, spec)
    assert result["n"] == 20
    _replay(tmp_path, frame, spec, result, "stopifnot(sum(tab)==20, nrow(tab)==2)")


def test_numeric_independence_table_keeps_2_before_10(tmp_path):
    frame = _data(rows=(2, 10), cols=(3, 11))
    spec = _plan("chi_square")
    result = analyze(frame, spec)
    assert result["category_modes"] == ["number", "number"]
    _replay(tmp_path, frame, spec, result,
            'stopifnot(rownames(tab)[1]=="2",colnames(tab)[1]=="3",tab[1,1]==8)')
