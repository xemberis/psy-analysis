"""Cross-check the actual CSV download and generated R, including direction."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, generate_code
from src.desk.r_reference import export_csv


def _rscript():
    r = os.environ.get("PSY_RSCRIPT") or shutil.which("Rscript")
    if not r:
        paths = Path(os.environ.get("LOCALAPPDATA", ".")) / "Programs" / "R"
        r = next(paths.glob("R-*/bin/Rscript.exe"), None)
    if not r:
        pytest.skip("R is required to run the independent exported reference")
    return str(r)


def _compare(tmp_path, frame, spec, expected, direction, delta, effect, welch, n):
    observed = analyze(frame, spec)
    st = observed["statistics"]
    assert observed["n"] == n
    assert st["t_statistic"] == pytest.approx(expected.statistic, abs=.00051)
    assert st["p_value"] == pytest.approx(expected.pvalue, rel=1e-8, abs=1e-13)
    assert st["effect_size"] == pytest.approx(effect, abs=.00051)
    assert st["is_welch"] is welch
    payload = export_csv(frame, spec)
    assert b"should-not-leave" not in payload
    (tmp_path / "data.csv").write_bytes(payload)
    code = generate_code(spec, "r")
    assert "should-not-leave" not in code
    (tmp_path / "replay.R").write_text(
        "start_locale <- Sys.getlocale('LC_CTYPE')\n" + code
        + '\nshow_t_result(contrast,"values.csv")\n'
        + 'stopifnot(identical(start_locale,Sys.getlocale("LC_CTYPE")))\n',
        encoding="utf8",
    )
    proc = subprocess.run(
        [_rscript(), "--vanilla", "replay.R"], cwd=tmp_path, capture_output=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-550:]
    assert b"Welch Two Sample t-test" not in proc.stdout
    answer = pd.read_csv(tmp_path / "values.csv").iloc[0]
    assert answer["comparison"] == direction
    assert answer.n_used == n
    assert bool(answer.welch) is welch
    assert answer["t"] == pytest.approx(expected.statistic, rel=1e-8)
    assert answer.df == pytest.approx(expected.df, rel=1e-8)
    assert answer.p == pytest.approx(expected.pvalue, rel=1e-8, abs=1e-13)
    assert answer.difference == pytest.approx(delta)
    assert answer.low == pytest.approx(st["ci_lower"])
    assert answer.high == pytest.approx(st["ci_upper"])
    assert answer.confidence == pytest.approx(spec["options"]["confidence"])
    assert answer.effect == pytest.approx(effect)
    if welch:
        assert pd.isna(answer.effect_low) and pd.isna(answer.effect_high)
    else:
        assert answer.effect_low < effect < answer.effect_high
    return answer


@pytest.mark.parametrize("labels", [("Z", "A"), ("1", "01"), ("NA", "B")])
def test_independent_retains_first_valid_order_and_omits_blank_groups(tmp_path, labels):
    a, b = labels
    x, y = np.array([9., 8, 12, 8, 11]), np.array([4., 5, 2, 4, 3])
    df = pd.DataFrame({
        "score": [np.nan, 111., *x, *y, 222., 333.],
        "arm": [b, "\u3000", *([a] * 5), *([b] * 5), None, "   "],
        "private": "should-not-leave",
    })
    spec = dict(method="ttest", variables=["score"], groups=["arm"], options={"confidence": .99})
    delta = x.mean() - y.mean()
    effect = delta / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    _compare(tmp_path, df, spec, stats.ttest_ind(x, y), f"{a} − {b}", delta, effect, False, 10)


def test_independent_uses_selected_welch_and_ignores_ungrouped_for_imputation(tmp_path):
    x = np.array([5., 6, 5, 6, 7, 5, 6])
    y = np.array([-4., 7, -5, 12, 11, -8, 6, -6])
    df = pd.DataFrame({
        "score": [*x, 999., *y, np.nan, 100000.],
        "arm": ["Z"] * 8 + ["A"] * 9 + [" "],
    })
    spec = dict(method="ttest", variables=["score"], groups=["arm"], options={
        "confidence": .975, "missing_strategy": "mean_imputation",
        "item_ranges": {"score": [-30, 30]},
    })
    mu = np.mean(np.r_[x, y])
    x, y = np.r_[x, mu], np.r_[y, mu]
    delta = x.mean() - y.mean()
    spread = np.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2))
    assert stats.levene(x, y).pvalue < .05
    _compare(tmp_path, df, spec, stats.ttest_ind(x, y, equal_var=False), "Z − A",
             delta, delta/spread, True, 17)


def test_paired_complete_difference_and_dz(tmp_path):
    df = pd.DataFrame({"pre": [1., 2, np.nan, 4, 7, 8], "post": [1., 5, 12, 6, 8, 7]})
    spec = dict(method="paired_ttest", variables=["pre", "post"], groups=[],
                options={"confidence": .90})
    diff = np.array([0., -3, -2, -1, 1])
    answer = _compare(tmp_path, df, spec, stats.ttest_1samp(diff, 0), "pre − post",
                      diff.mean(), diff.mean()/diff.std(ddof=1), False, 5)
    assert answer.measure == "dz"


def test_paired_csv_replays_signed_text_measurements_without_allowing_formulas(tmp_path):
    frame = pd.DataFrame({
        "pre": ["-3", "-4", "-6", None, "-8"],
        "post": ["-2", "-7", "-5", "8", "-6"],
    })
    spec = dict(method="paired_ttest", variables=["pre", "post"], groups=[],
                options={"confidence": .95})
    diff = np.array([-1, 3, -1, -2])
    _compare(tmp_path, frame, spec, stats.ttest_1samp(diff, 0), "pre − post",
             diff.mean(), diff.mean()/diff.std(ddof=1), False, 4)


@pytest.mark.parametrize("value", ["-SUM(1,2)", "-2+1", "\t-3", "-3\n", "=3"])
def test_paired_csv_rejects_formula_arithmetic_and_control_text(value):
    frame = pd.DataFrame({"pre": [value, "-2"], "post": ["-1", "-3"]})
    spec = dict(method="paired_ttest", variables=["pre", "post"], groups=[], options={})
    with pytest.raises(ValueError, match="公式文本|控制字符"):
        export_csv(frame, spec)


def test_one_sample_interval_is_for_the_difference(tmp_path):
    x = np.array([4., 5, 6, 4, 3, 4])
    df = pd.DataFrame({"x": x})
    spec = dict(method="one_sample_ttest", variables=["x"], groups=[],
                options={"confidence": .98, "test_value": 10})
    answer = _compare(tmp_path, df, spec, stats.ttest_1samp(x, 10), "x − 10",
                      x.mean()-10, (x.mean()-10)/x.std(ddof=1), False, 6)
    assert answer.high < 0


def test_csv_omits_infinite_numeric_group_ids_and_guards_mixed_types():
    spec = dict(method="ttest", variables=["x"], groups=["g"])
    df = pd.DataFrame({"x": [3., 6, 5, 4, 7], "g": [2., 2, 1, 1, np.inf]})
    assert b"inf" not in export_csv(df, spec)
    df["g"] = [1, 1, "1", "1", None]
    with pytest.raises(ValueError, match="分组"):
        export_csv(df, spec)
