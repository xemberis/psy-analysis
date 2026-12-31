"""Keep CSV-inferred logical measurements consistent across analysis and replay."""

import os
import subprocess
from statistics import correlation

import pandas as pd
import pytest

from src.desk.engine import analyze, generate_run_code
from src.desk.r_reference import export_csv
from src.desk.tables import parse_upload
from tests.test_desk_correlation_replay import _pairs, _plan


CSV = b"x,y,flag\n-2,10,True\n-1,11,False\n0,13,True\n1,12,False\n2,-80,\n3,18,True\n4,19,False\n"


def _import(payload=CSV, **options):
    return parse_upload(payload, "scores.csv", options)[0]


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize(("policy", "counts"), [
    ("listwise", [6, 6, 6]), ("pairwise", [7, 6, 6]), ("mean_imputation", [7, 6, 6]),
])
def test_imported_object_booleans_match_nullable_booleans(method, policy, counts):
    df = _import()
    before = df.copy(deep=True)
    assert df["flag"].dtype.kind == "O" and df["flag"].isna().sum() == 1
    assert all(isinstance(value, bool) for value in df["flag"].dropna())
    nullable = df.astype({"flag": "boolean"})
    plan = _plan(method, policy)

    actual = _pairs(analyze(df, plan))
    expected = _pairs(analyze(nullable, plan))
    assert [row["使用 N"] for row in actual] == counts
    assert actual == expected
    if method == "pearson" and policy == "listwise":
        valid = df.dropna()
        assert actual[0]["相关系数"] == pytest.approx(correlation(valid.x, valid.y))

    payload = export_csv(df, plan)
    assert payload == export_csv(nullable, plan)
    assert b'"True"' in payload and b'"False"' in payload
    pd.testing.assert_frame_equal(df, before)


def test_numeric_and_mixed_columns_keep_numeric_treatment():
    numeric = _import(CSV.replace(b"True", b"1").replace(b"False", b"0"))
    mixed = _import()
    mixed.loc[0, "flag"] = 1
    assert mixed.flag.dtype.kind == "O" and type(mixed.flag.iloc[0]) is int
    plan = _plan(policy="mean_imputation")
    for frame in (numeric, mixed):
        payload = export_csv(frame, plan)
        assert b'"1.0"' in payload and b'"True"' not in payload
        assert [row["使用 N"] for row in _pairs(analyze(frame, plan))] == [7, 7, 7]


def test_explicit_text_is_not_reinterpreted_as_logical():
    text = _import(text_columns=["flag"])
    assert text.flag.iloc[0] == "True"
    plan = _plan(policy="mean_imputation")
    with pytest.raises(ValueError, match="非数值"):
        analyze(text, plan)
    with pytest.raises(ValueError, match="非数值"):
        export_csv(text, plan)


def test_imported_csv_replays_in_one_independent_r_process(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT")
    if not rscript:
        pytest.skip("set PSY_RSCRIPT to run the independent R comparison")
    imported = _import()
    numeric = _import(CSV.replace(b"True", b"1").replace(b"False", b"0"))
    cases = [(imported, _plan(method, policy), 0) for method in ("pearson", "spearman")
             for policy in ("listwise", "pairwise", "mean_imputation")]
    cases.append((numeric, _plan(policy="mean_imputation"), 1))
    driver = [
        'read_fit <- function(dir) {',
        '  here <- getwd(); on.exit(setwd(here)); setwd(dir); e <- new.env()',
        '  invisible(capture.output(sys.source("analysis.R", envir=e))); e$answer',
        '}',
    ]
    for i, (frame, plan, expected_imputed) in enumerate(cases, start=1):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "data.csv").write_bytes(export_csv(frame, plan))
        (folder / "analysis.R").write_text(generate_run_code({"plan": plan}, "r"), encoding="utf-8")
        rows = _pairs(analyze(frame, plan))
        counts = ",".join(str(row["使用 N"]) for row in rows)
        estimates = ",".join(str(row["相关系数"]) for row in rows)
        driver.extend([
            f'a <- read_fit("{i}")',
            f'stopifnot(all(a$pairs$N == c({counts})), a$imputed["flag"] == {expected_imputed})',
            f'stopifnot(max(abs(a$pairs$r-c({estimates}))) < 1e-12)',
            f'cat("case {i} {plan["method"]} {plan["options"]["missing_strategy"]} '
            f'N={counts}, imputed_flag={expected_imputed}, r=", '
            'paste(format(a$pairs$r,digits=10),collapse=","), "\n", sep="")',
        ])
    (tmp_path / "verify.R").write_text("\n".join(driver), encoding="utf-8")
    completed = subprocess.run([rscript, "--vanilla", "verify.R"], cwd=tmp_path,
                               capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    print(completed.stdout, end="")
