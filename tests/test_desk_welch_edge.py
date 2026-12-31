"""Check the workbench and exported R on small, fully synthetic Welch examples."""

from statistics import mean, variance

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, generate_run_code
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run


def _sample():
    u = np.r_[0., np.linspace(-1, 1, 7)]
    return pd.DataFrame({
        "pre": np.r_[u * 2e-15, 1 + u * 3e-15],
        "post": np.r_[.44 + .04*u, .39 + .07*u],
        "constant": .25,
        "arm": ["01"] * 8 + ["1"] * 8,
    })


def _independent(left, right):
    """Compute from the raw observations, using the standard library's sample variance."""
    vx, vy = variance(left), variance(right)
    u, v = vx / len(left), vy / len(right)
    fraction = u / (u + v)
    df = 1 / (fraction**2 / (len(left) - 1) + (1 - fraction)**2 / (len(right) - 1))
    difference = mean(left) - mean(right)
    statistic = difference / np.sqrt(u + v)
    return [difference, statistic, df, 2 * stats.t.sf(abs(statistic), df)]


def _run_plan(path, frame, plan, result, check):
    code = generate_run_code({"plan": plan, "result": result}, "r")
    _run(path, code, export_csv(frame, plan), check)


@pytest.mark.parametrize("method", ["mixed_anova", "two_way_anova"])
def test_welch_followup_r_keeps_measurable_variation_and_skips_exact_constants(tmp_path, method):
    wide = _sample()
    if method == "mixed_anova":
        data = wide
        plan = dict(method=method, variables=["pre", "post", "constant"], groups=["arm"])
        write = 'write.csv(answer$pairs, "pairs.csv", row.names=FALSE)'
        post_table = "交互作用后的组间比较"
        probability_column = "bonf"
    else:
        data = wide.melt(id_vars="arm", var_name="wave", value_name="score")
        plan = dict(method=method, variables=["score"], groups=["arm", "wave"])
        write = 'write.csv(pairs, "pairs.csv", row.names=FALSE)'
        post_table = "分层比较"
        probability_column = "holm"
    fit = analyze(data, plan)
    _run_plan(tmp_path, data, plan, fit, write)
    pairs = pd.read_csv(tmp_path / "pairs.csv")
    python_rows = next(t["rows"] for t in fit["tables"] if t["title"].startswith(post_table))
    assert len(pairs) == len(python_rows) == 2  # exactly constant third comparison is unavailable
    for wave in ("pre", "post"):
        expected = _independent(wide[wave].iloc[:8].tolist(), wide[wave].iloc[8:].tolist())
        assert 0 < expected[3] < 1
        if method == "mixed_anova":
            row = next(row for row in python_rows if row[0] == wave)
            replay = pairs.loc[pairs["wave"] == (1 if wave == "pre" else 2)].iloc[0]
            python_stats, adjusted, multiplier = row[3:7], row[7], 3
        else:
            row = next(row for row in python_rows if row[0] == f"wave={wave}")
            replay = pairs.loc[pairs["fixed"] == wave].iloc[0]
            python_stats, adjusted, multiplier = row[2:6], row[6], 1
        np.testing.assert_allclose(python_stats, expected, rtol=1e-11, atol=0)
        np.testing.assert_allclose(replay[["diff", "t", "df", "p"]].tolist(),
                                   expected, rtol=1e-11, atol=0)
        adjusted_ref = min(1, multiplier * expected[3])
        assert adjusted == pytest.approx(adjusted_ref, rel=1e-11, abs=0)
        assert replay[probability_column] == pytest.approx(adjusted_ref, rel=1e-11, abs=0)


def test_factorial_welch_and_holm_do_not_underflow_with_small_measurement_units(tmp_path):
    frame = _sample().melt(id_vars="arm", var_name="wave", value_name="score")
    frame["score"] *= 1e-100
    plan = dict(method="two_way_anova", variables=["score"], groups=["arm", "wave"])
    fit = analyze(frame, plan)
    rows = next(t["rows"] for t in fit["tables"] if t["title"].startswith("分层比较"))
    expected = _independent(frame.loc[(frame.wave == "post") & (frame.arm == "01"), "score"].tolist(),
                            frame.loc[(frame.wave == "post") & (frame.arm == "1"), "score"].tolist())
    row = next(row for row in rows if row[0] == "wave=post")
    assert row[4] is not None and 0 < row[5] < 1
    np.testing.assert_allclose(row[2:6], expected, rtol=1e-11, atol=0)
    assert row[6] == pytest.approx(expected[3], rel=1e-11)
    _run_plan(tmp_path, frame, plan, fit, '''
stopifnot(res$planned==3, res$skipped==1, all(pairs$p>0), all(is.finite(pairs$df)))
write.csv(pairs, "pairs.csv", row.names=FALSE)
''')
    replay = pd.read_csv(tmp_path / "pairs.csv").query("fixed == 'post'").iloc[0]
    np.testing.assert_allclose(replay[["diff", "t", "df", "p"]].tolist(), expected, rtol=1e-11, atol=0)


def test_welch_anova_r_preserves_order_of_distinct_long_numeric_group_labels(tmp_path):
    keys = [9007199254740995, 9007199254740992, 9007199254740993]
    scores = [[10., 11., 13., 12.], [1., 2., 4., 2.], [5., 8., 7., 9.]]
    data = pd.DataFrame({
        "score": [value for group in scores for value in group] + [900.],
        "arm": pd.array([key for key in keys for _ in range(4)] + [None], dtype="Int64"),
    })
    plan = dict(method="welch_anova", variables=["score"], groups=["arm"])
    fit = analyze(data, plan)
    independent = stats.f_oneway(*scores, equal_var=False)
    assert fit["n"] == 12
    assert fit["statistics"]["f_stat"] == pytest.approx(independent.statistic)
    assert fit["statistics"]["p_value"] == pytest.approx(independent.pvalue)
    _run_plan(tmp_path, data, plan, fit, """
stopifnot(identical(levels(g), c("9007199254740992","9007199254740993","9007199254740995")))
stopifnot(answer$n==12, nrow(post_hoc)==3)
near(post_hoc$difference[1], -5)
near(answer$F, 47.434086658411616)
""")
