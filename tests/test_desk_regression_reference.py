"""Regression sample, export, and independent complete-case estimates."""

import io
import os
import subprocess
from statistics import mean, stdev

import pandas as pd
import pytest

from src.desk.engine import analyze, generate_run_code
from src.desk.r_reference import export_csv


MULTIPLE = {"method": "regression", "variables": ["y", "x", "z"]}
SIMPLE = {"method": "regression", "variables": ["y", "x"]}


def _observations():
    return pd.DataFrame({
        "y": [4, 1, 9, 6, 12, 13, 15, 35, 23, 5],
        "x": ["-2.5", "-1", "0", "+1.5", "2", "3", "4", None, "Inf", "5"],
        "z": [0, 1, 0, 2, 1, 3, 0, 1, 0, None],
        "unselected": [None, "=not_for_export"] * 5,
    })


def _independent_coefficients():
    y = [4, 1, 9, 6, 12, 13, 15]
    x = [-2.5, -1, 0, 1.5, 2, 3, 4]
    z = [0, 1, 0, 2, 1, 3, 0]

    def centered_cross(left, right):
        return sum((a - mean(left)) * (b - mean(right)) for a, b in zip(left, right, strict=True))

    xx, zz, xz = centered_cross(x, x), centered_cross(z, z), centered_cross(x, z)
    xy, zy = centered_cross(x, y), centered_cross(z, y)
    determinant = xx * zz - xz * xz
    b_x, b_z = (xy * zz - zy * xz) / determinant, (zy * xx - xy * xz) / determinant
    raw = [mean(y) - b_x * mean(x) - b_z * mean(z), b_x, b_z]
    return raw, [b_x * stdev(x) / stdev(y), b_z * stdev(z) / stdev(y)]


def test_multiple_regression_exports_the_same_complete_sample():
    df = _observations()
    result = analyze(df, MULTIPLE)
    assert result["n"] == result["preprocessing"]["n_after"] == 7
    table = next(t for t in result["tables"] if t["title"] == "回归系数")
    assert [row[0] for row in table["rows"]][1:] == ["x", "z"]
    raw, standardized = _independent_coefficients()
    b, beta = table["columns"].index("B"), table["columns"].index("β")
    assert [float(row[b]) for row in table["rows"]] == pytest.approx(raw, abs=0.00051)
    assert [float(row[beta]) for row in table["rows"][1:]] == pytest.approx(standardized, abs=0.00051)

    payload = export_csv(df, MULTIPLE)
    table = pd.read_csv(io.BytesIO(payload))
    assert list(table.columns) == MULTIPLE["variables"]
    assert len(table) == 10 and len(table.dropna()) == result["n"]
    assert table["x"].iloc[0] == -2.5 and table["x"].iloc[3] == 1.5
    assert pd.isna(table["x"].iloc[8])


@pytest.mark.parametrize("bad", ["=2+3", "-2+3", "1\n", "@formula"])
def test_regression_csv_does_not_consume_formula_or_control_text(bad):
    frame = _observations().assign(x=[bad, *([1] * 9)])
    with pytest.raises(ValueError, match="非数值|控制字符|公式"):
        export_csv(frame, MULTIPLE)


def test_perfect_fit_and_unidentifiable_workdesk_models():
    x = list(range(1, 9))
    exact = pd.DataFrame({"y": [3 + 2 * a for a in x], "x": x})
    result = analyze(exact, SIMPLE)
    assert result["n"] == 8 and "f_p" not in result["statistics"]
    assert "无法进行整体 F 检验" in result["summary"]
    with pytest.raises(ValueError, match="常量"):
        analyze(exact.assign(x=1), SIMPLE)
    with pytest.raises(ValueError, match="共线性|秩不足"):
        analyze(exact.assign(z=exact.x * 2), MULTIPLE)


@pytest.mark.parametrize("policy", ["listwise", "mean_imputation"])
def test_regression_preprocessing_reports_the_final_sample_with_nullable_flags(policy):
    frame = pd.DataFrame({
        "y": [3, 1, 6, 4, 99, 7, 3],
        "x": pd.Series([True, False, True, False, pd.NA, True, False], dtype="boolean"),
    })
    result = analyze(frame, dict(SIMPLE, options={"missing_strategy": policy}))
    assert result["n"] == result["preprocessing"]["n_after"] == 6
    assert result["preprocessing"]["rows_removed"] == 1
    assert "有效 N=6" in result["preprocessing"]["description_zh"]
    if policy == "listwise":
        csv = pd.read_csv(io.BytesIO(export_csv(frame, SIMPLE)))
        assert len(csv.dropna()) == 6 and csv["x"].dropna().isin([0, 1]).all()


def test_base_r_uses_the_workdesk_sample_and_hides_perfect_fit_inference(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT")
    if not rscript:
        pytest.skip("set PSY_RSCRIPT to run the independent R comparison")
    raw, standardized = _independent_coefficients()
    x = list(range(1, 9))
    perfect = pd.DataFrame({"y": [3 + 2 * a for a in x], "x": x})
    collinear = perfect.assign(z=perfect.x * 2)
    constant = perfect.assign(x=1)
    for name, frame, plan in (
        ("multiple", _observations(), MULTIPLE), ("exact", perfect, SIMPLE),
        ("rank_failure", collinear, MULTIPLE), ("constant_failure", constant, SIMPLE),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "data.csv").write_bytes(export_csv(frame, plan))
        (tmp_path / name / "fit.R").write_text(generate_run_code({"plan": plan}, "r"), encoding="utf-8")

    driver = f'''
fit <- function(folder) {{
  here <- getwd()
  on.exit(setwd(here))
  setwd(folder)
  env <- new.env()
  invisible(capture.output(sys.source("fit.R", envir=env)))
  env$answer
}}
m <- fit("multiple")
stopifnot(m$n == 7, identical(rownames(m$coefficients), c("(Intercept)", "x", "z")))
stopifnot(max(abs(m$coefficients[, "B"] - c({','.join(map(str, raw))}))) < 1e-10)
stopifnot(max(abs(m$standardized - c({','.join(map(str, standardized))}))) < 1e-10)
e <- fit("exact")
stopifnot(e$n == 8, all(is.na(e$coefficients[, c("SE", "t", "p")])), is.na(e$model$F), is.na(e$model$p))
stopifnot(max(abs(e$coefficients[, "B"] - c(3, 2))) < 1e-12)
stopifnot(inherits(try(fit("rank_failure"), silent=TRUE), "try-error"))
stopifnot(inherits(try(fit("constant_failure"), silent=TRUE), "try-error"))
# The previous workdesk script passed exact fits straight to summary(lm(...)).
legacy <- suppressWarnings(summary(lm(y ~ x, data=read.csv("exact/data.csv"))))
old_f <- unname(legacy$fstatistic)
old_p <- pf(old_f[1], old_f[2], old_f[3], lower.tail=FALSE)
stopifnot(old_p < 0.001)
cat(sprintf("multiple N=%d; B=%s; beta=%s; F=%.12g; p=%.12g\\n", m$n,
    paste(format(m$coefficients[,"B"],digits=12), collapse=","),
    paste(format(m$standardized,digits=12), collapse=","), m$model$F, m$model$p))
cat(sprintf("exact N=%d; F and p withheld; previous lm p=%.12g; invalid designs rejected\\n", e$n, old_p))
'''
    (tmp_path / "driver.R").write_text(driver, encoding="utf-8")
    r = subprocess.run([rscript, "--vanilla", "driver.R"], cwd=tmp_path,
                       capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    print(r.stdout, end="")
