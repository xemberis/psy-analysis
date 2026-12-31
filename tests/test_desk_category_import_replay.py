"""Check category identities and count tests on the workdesk CSV path."""

import io
import math
import os
import subprocess

import pandas as pd
import pytest

from src.desk.engine import analyze, catalog, generate_run_code
from src.desk.r_reference import export_csv
from src.desk.tables import parse_upload


GOF = {"method": "chi_square_gof", "variables": ["arm"], "options": {
    "category_order": ["NA", "00", "01"], "expected_props": ["0.5", "0.1", "0.4"],
}}
CHI = {"method": "chi_square", "variables": ["arm", "outcome"], "options": {}}
FISHER = {"method": "fisher_exact", "variables": ["arm", "outcome"], "options": {
    "row_order": [True, False], "column_order": ["NA", "01"], "alternative": "greater",
}}


def _one_column():
    return parse_upload(b'arm\n01\nNA\n01\n"   "\nNA\n01\n', "fit.csv", {"text_columns": ["arm"]})[0]


def _two_columns():
    data = (["False,01"] * 8 + ["False,NA"] * 2 + ["True,01"] * 3 + ["True,NA"] * 7
            + [",01", 'False,"\u3000"'])
    return parse_upload(("arm,outcome\n" + "\n".join(data)).encode(), "association.csv",
                        {"text_columns": ["outcome"]})[0]


def test_imported_planned_zero_frequency_and_numeric_text_probabilities_replay():
    frame = _one_column()
    result = analyze(frame, GOF)
    table = next(t["rows"] for t in result["tables"] if t["title"] == "类别与期望分布")
    assert result["n"] == 5
    assert [row[0] for row in table] == ["NA", "00", "01"]
    assert [row[1] for row in table] == [2, 0, 3]
    assert [row[2] for row in table] == pytest.approx([2.5, 0.5, 2])
    chi = (2-2.5)**2/2.5 + (0-.5)**2/.5 + (3-2)**2/2
    assert result["statistics"]["chi_square"] == pytest.approx(chi)
    assert result["statistics"]["cohen_w"] == pytest.approx(math.sqrt(chi/5))
    assert 'c("NA","00","01"), NULL, c(0.5,0.1,0.4)' in generate_run_code({"plan": GOF, "result": result}, "r")


@pytest.mark.parametrize("blank", ["", " \u3000\t"])
def test_planned_zero_frequency_category_cannot_be_blank(blank):
    frame = _one_column()
    plan = dict(GOF, options={"category_order": ["NA", blank, "01"], "expected_props": [.5, .1, .4]})
    with pytest.raises(ValueError, match="空白"):
        analyze(frame, plan)


def test_boolean_categories_do_not_become_numeric_labels_in_a_custom_order():
    frame = _two_columns()
    assert frame["outcome"].iloc[0] == "01"
    with pytest.raises(ValueError, match="全部观测类别|类型"):
        analyze(frame, dict(FISHER, options=dict(FISHER["options"], row_order=[1, 0])))
    result = analyze(frame, FISHER)
    assert result["n"] == 20
    assert result["tables"][0]["rows"] == [[True, 7, 3], [False, 2, 8]]
    assert result["statistics"]["odds_ratio"] == pytest.approx(28/3)
    csv = pd.read_csv(io.BytesIO(export_csv(frame, FISHER)), keep_default_na=False, dtype=str)
    assert set(csv["outcome"]) == {"01", "NA", ""}


def test_nonblank_padded_text_categories_keep_their_original_labels():
    frame, _ = parse_upload(b'arm\n" A "\nA\nA\n', "fit.csv", {"text_columns": ["arm"]})
    result = analyze(frame, dict(GOF, options={"category_order": [" A ", "A"]}))
    assert [r[:2] for r in result["tables"][0]["rows"]] == [[" A ", 1], ["A", 2]]


def test_legacy_independence_missing_setting_is_complete_case_in_analysis_and_replay():
    frame = _two_columns()
    legacy = dict(CHI, options={"missing_strategy": "mean_imputation"})
    result = analyze(frame, legacy)
    expected = analyze(frame, CHI)
    settings = next(method for method in catalog() if method["id"] == "chi_square")["fields"][0]
    assert [option["value"] for option in settings["choices"]] == ["listwise"]
    assert result["statistics"] == expected["statistics"]
    assert result["settings"]["missing_strategy"] == "listwise"
    assert result["n"] == 20 and result["preprocessing"]["rows_removed"] == 2
    product = 10 * 10 * 11 * 9
    raw_stat, corrected = 20 * 50**2 / product, 20 * (50 - 10)**2 / product
    assert result["statistics"]["chi_sq"] == pytest.approx(corrected)
    assert result["statistics"]["effect_size"] == pytest.approx(math.sqrt(raw_stat/20))
    assert "按完整分类行" in generate_run_code({"plan": legacy, "result": result}, "r")


def test_classification_replays_in_one_independent_r_process(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT")
    if not rscript:
        pytest.skip("set PSY_RSCRIPT for the independent classifier checks")
    legacy = dict(CHI, options={"missing_strategy": "mean_imputation"})
    cases = [(_one_column(), GOF), (_two_columns(), legacy), (_two_columns(), FISHER)]
    for i, (frame, plan) in enumerate(cases, start=1):
        folder = tmp_path / str(i)
        folder.mkdir()
        result = analyze(frame, plan)
        (folder / "data.csv").write_bytes(export_csv(frame, plan))
        (folder / "analysis.R").write_text(generate_run_code({"plan": plan, "result": result}, "r"), encoding="utf-8")
    driver = '''
read_fit <- function(dir) {
  here <- getwd(); on.exit(setwd(here)); setwd(dir); e <- new.env()
  invisible(capture.output(suppressWarnings(sys.source("analysis.R", envir=e)))); e$answer
}
g <- read_fit("1")
stopifnot(identical(names(g$tab),c("NA","00","01")), all(g$tab==c(2,0,3)),
          abs(g$test$statistic-1.1)<1e-12, abs(g$effect-sqrt(1.1/5))<1e-12)
c <- read_fit("2")
stopifnot(c$n==20, c$yates, identical(rownames(c$tab),c("False","True")),
          identical(colnames(c$tab),c("01","NA")), abs(c$test$statistic-320/99)<1e-12,
          abs(c$raw-500/99)<1e-12, abs(c$effect-5/sqrt(99))<1e-12)
f <- read_fit("3")
stopifnot(f$n==20, identical(rownames(f$tab),c("True","False")),
          identical(colnames(f$tab),c("NA","01")), abs(f$sample_OR-28/3)<1e-12)
cat(sprintf("gof N=%d chi2=%.12g w=%.12g\\n",g$n,g$test$statistic,g$effect))
cat(sprintf("independence N=%d corrected=%.12g Pearson=%.12g V=%.12g p=%.12g\\n",
            c$n,c$test$statistic,c$raw,c$effect,c$test$p.value))
cat(sprintf("fisher N=%d sample_OR=%.12g p=%.12g\\n",f$n,f$sample_OR,f$test$p.value))
'''
    (tmp_path / "verify.R").write_text(driver, encoding="utf-8")
    check = subprocess.run([rscript, "--vanilla", "verify.R"], cwd=tmp_path,
                           capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    assert check.returncode == 0, check.stdout + check.stderr
    print(check.stdout, end="")
