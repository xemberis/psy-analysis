"""Workdesk sample policies and CSV replay for selected correlations."""

import io
import math
import os
from statistics import correlation, mean
import subprocess

import pandas as pd
import pytest

from src.desk.engine import analyze, generate_run_code
from src.desk.publication import correlation_result_text, sample_description
from src.desk.r_reference import export_csv
from src.desk.tables import parse_upload


def _plan(method="pearson", policy="listwise", variables=("x", "y", "flag")):
    return {"method": method, "variables": list(variables),
            "options": {"missing_strategy": policy}}


def _flags():
    return pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7], "y": [7, 9, 6, 8, 12, 11, 0],
                         "flag": pd.Series([True, False, False, True, True, False, pd.NA], dtype="boolean"),
                         "not_selected": [None, "private", None, "private", None, "private", None]})


def _pairs(result):
    table = next(t for t in result["tables"] if t["title"] == "逐对相关结果")
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def _midranks(values):
    ordered = sorted(values)
    return [mean(i for i, item in enumerate(ordered, start=1) if item == value) for value in values]


def _manual(left, right, method):
    if method == "spearman":
        left, right = _midranks(left), _midranks(right)
    return correlation(left, right)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_listwise_checks_all_selected_fields_including_nullable_flags(method):
    df = _flags()
    complete = analyze(df, _plan(method))
    pairwise = analyze(df, _plan(method, "pairwise"))
    assert complete["n_range"] == [6, 6]
    assert sample_description(complete) == "6 个有效观测"
    assert complete["preprocessing"]["rows_removed"] == 1
    assert pairwise["n_range"] == [6, 7]
    assert [row["使用 N"] for row in _pairs(complete)] == [6, 6, 6]
    assert [row["使用 N"] for row in _pairs(pairwise)] == [7, 6, 6]
    x, y, flag = df.x.tolist()[:6], df.y.tolist()[:6], [1, 0, 0, 1, 1, 0]
    expected = [_manual(a, b, method) for a, b in [(x, y), (x, flag), (y, flag)]]
    assert [row["相关系数"] for row in _pairs(complete)] == pytest.approx(expected)
    assert _pairs(pairwise)[0]["相关系数"] == pytest.approx(_manual(df.x, df.y, method))


def test_mean_imputation_does_not_interpolate_a_logical_flag():
    df = _flags()
    df.loc[0, "x"] = None
    result = analyze(df, _plan(policy="mean_imputation"))
    rows = _pairs(result)
    assert [row["使用 N"] for row in rows] == [7, 6, 6]
    expected = [4.5, 2, 3, 4, 5, 6]
    assert rows[1]["相关系数"] == pytest.approx(correlation(expected, [1, 0, 0, 1, 1, 0]))
    assert "1 个单元格" in result["preprocessing"]["description_zh"]


def test_r_download_has_numeric_scores_and_distinguishes_logical_predictors():
    raw = b"x,y,label\n-1,1,omitted\n+2,9,omitted\n3,12,omitted\n4,15,omitted\nInf,16,omitted\n"
    source, _ = parse_upload(raw, "scores.csv", {"text_columns": ["x"]})
    plan = _plan("spearman", "pairwise", ("x", "y"))
    assert analyze(source, plan)["n"] == 4
    csv = export_csv(source, plan)
    replay = pd.read_csv(io.BytesIO(csv))
    assert list(replay.columns) == ["x", "y"] and b"omitted" not in csv
    assert replay.x.iloc[:4].tolist() == [-1, 2, 3, 4] and pd.isna(replay.x.iloc[-1])

    flag_csv = export_csv(_flags(), _plan())
    assert b'"True"' in flag_csv and b'"False"' in flag_csv
    assert b"private" not in flag_csv


@pytest.mark.parametrize("bad", ["=2+3", "-2+3", "1\n", "@formula"])
def test_r_download_still_rejects_formula_and_control_text(bad):
    df = _flags().assign(x=[bad] + list(range(6)))
    with pytest.raises(ValueError, match="非数值|控制字符|公式"):
        export_csv(df, _plan())


def test_constant_and_near_perfect_pairs_keep_their_inference_boundaries():
    x = list(range(1, 13))
    y = [a + .001 * math.sin(a) for a in x]
    df = pd.DataFrame({"x": x, "y": y, "constant": 4})
    result = analyze(df, _plan(variables=df.columns))
    valid, *constant = _pairs(result)
    assert all(row["使用 N"] == 12 and row["相关系数"] is None for row in constant)
    assert correlation(x, y) == pytest.approx(valid["相关系数"], abs=1e-14)
    assert 0.999999 < valid["相关系数"] < valid["95% CI 上限"] < 1
    two = _plan(variables=("x", "y"))
    assert "[1, 1]" not in correlation_result_text(analyze(df, two), two)


def test_replay_warns_when_a_saved_listwise_result_has_unequal_pair_counts():
    for language in ("python", "r"):
        stale = {"plan": _plan(), "result": {"n_range": [6, 7]}}
        assert "请重新分析后核对结果" in generate_run_code(stale, language)
        stale["plan"] = _plan(policy="pairwise")
        assert "请重新分析后核对结果" not in generate_run_code(stale, language)


def test_base_r_replays_the_workdesk_policies_in_one_process(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT")
    if not rscript:
        pytest.skip("set PSY_RSCRIPT to run the independent R comparison")
    cases = [(_flags(), _plan(method, policy)) for method in ("pearson", "spearman")
             for policy in ("listwise", "pairwise", "mean_imputation")]
    numeric_binary = _flags().assign(flag=_flags().flag.astype(float))
    cases.append((numeric_binary, _plan(policy="mean_imputation")))
    scores = pd.DataFrame({"x": ["-1", "+2", "3", "4", "Inf"], "y": [1, 9, 12, 15, 16]})
    cases.append((scores, _plan("spearman", "pairwise", ("x", "y"))))

    driver = ['read_fit <- function(dir) {', '  here <- getwd(); on.exit(setwd(here))',
              '  setwd(dir); e <- new.env()', '  invisible(capture.output(sys.source("analysis.R", envir=e)))',
              '  e$answer', '}']
    for i, (frame, plan) in enumerate(cases, start=1):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "data.csv").write_bytes(export_csv(frame, plan))
        (folder / "analysis.R").write_text(generate_run_code({"plan": plan}, "r"), encoding="utf-8")
        rows = _pairs(analyze(frame, plan))
        n = ",".join(str(row["使用 N"]) for row in rows)
        r = ",".join(str(row["相关系数"]) for row in rows)
        driver += [f'a <- read_fit("{i}")', f'stopifnot(all(a$pairs$N == c({n})))',
                   f'stopifnot(max(abs(a$pairs$r-c({r}))) < 1e-12)',
                   f'cat("case {i} {plan["method"]} {plan["options"]["missing_strategy"]} N={n}\\n")']
        if "flag" in plan["variables"]:
            count = int(frame is numeric_binary)
            driver.append(f'stopifnot(a$imputed["flag"] == {count})')
    (tmp_path / "verify.R").write_text("\n".join(driver), encoding="utf-8")
    check = subprocess.run([rscript, "--vanilla", "verify.R"], cwd=tmp_path,
                           capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
    assert check.returncode == 0, check.stdout + check.stderr
    print(check.stdout, end="")
