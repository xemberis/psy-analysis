"""Keep the original decimal reading, including exact ties after imputation."""

import math

import numpy as np
import pandas as pd
import pytest

from src.desk.engine import analyze, generate_run_code
from src.desk.r_reference import export_csv
from src.output.numeric_reference import DECIMAL_SCORE_R
from src.output.rank_reference import ROUNDTRIP_FORMAT_R
from tests.test_desk_categorical_reference import _run


def test_reference_decoder_preserves_small_numbers_and_adjacent_doubles(tmp_path):
    text = [
        "4.91e-6", "-4.91e-6", "+000.000004910", "491e-8", "-.00000491",
        " .491E-05 ", "0.2", "0.20000000000000004", "9007199254740991e-21",
        "-9007199254740991E+22", "1.000", "-0.0",
    ]
    data = pd.DataFrame({"score": text}).to_csv(index=False).encode()
    _run(tmp_path, DECIMAL_SCORE_R + "\n" + ROUNDTRIP_FORMAT_R, data, r"""
v <- read.csv("data.csv",colClasses="character")$score
x <- decimal_score(v)
stopifnot(length(x)==12,all(x[c(1,3,4,6)]==491/1e8),all(x[c(2,5)]== -491/1e8),
          x[7]!=x[8],x[9]==(2^53-1)/1e21,x[10]== -(2^53-1)*1e22,
          all(is.na(decimal_score(c("bad","1/3","",NA_character_)))),
          identical(decimal_score(numeric()),numeric()),
          identical(decimal_score(c(1.,NA_real_)),c(1.,NA_real_)),
          all(decimal_score(roundtrip_text(x))==x))
writeLines(sprintf("%.17g",x),"decoded.txt")
""")
    actual = (tmp_path / "decoded.txt").read_text().splitlines()
    assert [float(s).hex() for s in actual] == [float(s).hex() for s in text]


@pytest.mark.parametrize("method,variables,groups,check", [
    ("mann_whitney", ["x"], ["g"], "stopifnot(answer$test[1]==1.5,answer$imputed==1)"),
    ("wilcoxon", ["x", "y"], [], "stopifnot(answer$zero==3,answer$nonzero==1,answer$test[2]==1)"),
    ("friedman", ["x", "y", "z"], [], "near(answer$test[1],2); near(answer$test[3],.25)"),
    ("spearman", ["x", "t"], [], "near(pair_table$r,-1/sqrt(10)); stopifnot(pair_table$N==4)"),
])
def test_replay_keeps_an_imputed_value_tied_to_the_measured_value(
    tmp_path, method, variables, groups, check,
):
    # 491 - 489 + 1 = 3. In units of 1e-8 the mean is exactly the observed 1.
    data = pd.DataFrame({
        "x": [4.91e-6, -4.89e-6, 1e-8, np.nan],
        "y": [4.91e-6, -4.89e-6, 0., 1e-8],
        "z": [4.91e-6, -4.89e-6, 1e-8, 1e-8],
        "g": ["Z", "Z", "Z", "A"], "t": [1, 2, 3, 4], "unused": "omit-me",
    })
    plan = {"method": method, "variables": variables, "groups": groups,
            "options": {"missing_strategy": "mean_imputation"}}
    fit = analyze(data, plan)
    info = fit["statistics"]
    if method == "mann_whitney":
        assert info["statistic"] == 1.5
    elif method == "wilcoxon":
        assert info["n_effective"] == 1 and info["zero_differences"] == 3
        assert info["p_value"] == 1
    elif method == "friedman":
        assert info["statistic"] == pytest.approx(2)
        assert info["p_value"] == pytest.approx(math.exp(-1))
    else:
        table = next(t for t in fit["tables"] if t["title"] == "逐对相关结果")
        row = dict(zip(table["columns"], table["rows"][0], strict=True))
        assert row["相关系数"] == pytest.approx(-1 / math.sqrt(10))
    script = generate_run_code({"plan": plan, "result": fit}, "r")
    csv = export_csv(data, plan)
    assert b"omit-me" not in csv
    _run(tmp_path, script, csv, check)
