"""The criterion estimate, interval, and plot must refer to the same score pairs."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.runner import chart_frame, run_analysis
from src.analysis.validity import criterion_validity
from src.desk.measurement_methods import analyze
from src.output.interpretation import _interpret_validity
from src.parser.intent_resolver import AnalysisPlan
from src.visualization.charts import build_result_charts


def desk(df, **options):
    out = analyze(df, dict(method="criterion_validity", variables=["first", "other", "outcome"],
                           groups=[], options=options))
    json.dumps(out, allow_nan=False)
    return out


def data():
    x = np.arange(16, dtype=float)
    return pd.DataFrame({"first": -x, "other": 2*x, "outcome": x + (x % 3) * 2})


@pytest.mark.parametrize("criterion", ["outcome", "量表总分"])
def test_actual_plot_uses_all_items_and_only_complete_rows(criterion):
    df = data().rename(columns={"outcome": criterion})
    df["无关"] = np.nan
    df.loc[3, "other"] = np.nan
    df.loc[7, criterion] = np.inf
    original = df.copy(deep=True)
    plan = AnalysisPlan(test_type="criterion_validity", dependent_vars=["first", "other"],
                        criterion_col=criterion, criterion_kind="predictive", confidence_level=0.90)
    out = run_analysis(df, plan)
    assert out["result"] is not None, out["errors"]
    assert out["result"].n_cases == out["missing_meta"]["n_after"] == 14
    assert "90% CI" in out["result"].detail.columns
    frame = chart_frame(df, out)
    assert frame is not None
    charts, skipped = build_result_charts(out["charts_data"], frame)
    assert not skipped and len(charts) == 1
    figure, _, cols = charts[0]
    assert "总分" in cols[0] and cols[1] == criterion and cols[0] != criterion
    x, y = figure.data[0].x, figure.data[0].y
    np.testing.assert_allclose(x, df.index.drop([3, 7]))
    np.testing.assert_allclose(y, df[criterion].drop([3, 7]))
    assert stats.pearsonr(x, y).statistic == pytest.approx(out["result"].criterion_r)
    assert not any(isinstance(v, pd.DataFrame) for v in out["charts_data"].values())
    pd.testing.assert_frame_equal(df, original)
    df.loc[1, "first"] += 9
    assert chart_frame(df, out) is None


def test_negative_first_item_does_not_turn_positive_total_plot_negative():
    df = data()
    plan = AnalysisPlan(test_type="criterion_validity", dependent_vars=["first", "other"],
                        independent_vars=["outcome"])
    out = run_analysis(df, plan)
    figures, _ = build_result_charts(out["charts_data"], chart_frame(df, out))
    dots = figures[0][0].data[0]
    assert stats.pearsonr(dots.x, dots.y).statistic > 0.8
    assert out["result"].criterion_r > 0.8


@pytest.mark.parametrize("level", [0.8, 0.9, 0.95, 0.99])
def test_same_full_precision_numbers_and_predictive_label(level):
    df = data()
    result = criterion_validity(df, ["first", "other"], "outcome", "predictive", confidence=level)
    report = desk(df, confidence=level, criterion_kind="predictive")
    ref = stats.pearsonr(df["first"] + df["other"], df["outcome"])
    ci = ref.confidence_interval(level)
    expect = (ref.statistic, ref.pvalue, ci.low, ci.high)
    assert (result.criterion_r, result.criterion_p, result.criterion_ci_lower,
            result.criterion_ci_upper) == pytest.approx(expect, abs=2e-13)
    assert "预测效度" in report["summary"]
    t = report["tables"][0]
    row = dict(zip(t["columns"], t["rows"][0]))
    assert row["置信水平"] == level
    assert tuple(row[c] for c in ["r", "p", "区间下限", "区间上限"]) == pytest.approx(expect, abs=2e-13)
    text = _interpret_validity(result)
    assert f"{level*100:g}%" in text and "预测效度" in text
    assert "效度良好" not in text


def test_constant_item_keeps_valid_total_and_nonfinite_rows_are_not_observations():
    df = data()
    df["first"] = 1
    df.loc[0, "other"] = np.inf
    assert desk(df)["n"] == 15
    result = criterion_validity(df, ["first", "other"], "outcome")
    assert result.n_cases == 15 and np.isfinite(result.criterion_r)
    with pytest.raises(ValueError):
        desk(df, missing="error")


@pytest.mark.parametrize("constant", ["total", "outcome"])
def test_constant_pair_rejected_even_if_each_item_varies(constant):
    df = data()
    if constant == "total":
        df["other"] = -df["first"]
    else:
        df["outcome"] = 0
    with pytest.raises(ValueError):
        criterion_validity(df, ["first", "other"], "outcome")
    with pytest.raises(ValueError):
        desk(df)


def test_uint64_sums_are_not_taken_modulo_two_to_the_64():
    df = data()
    df["first"] = np.arange(16, dtype="uint64") * np.uint64(10**18)
    df["other"] = df["first"]
    result = criterion_validity(df, ["first", "other"], "outcome")
    assert result.criterion_r == pytest.approx(stats.pearsonr(np.arange(16), df["outcome"]).statistic)


@pytest.mark.parametrize("policy", ["mean_imputation", "pairwise"])
def test_plot_replays_the_selected_policy(policy):
    df = data()
    df.loc[3, "other"] = np.nan
    df["outcome"] = df["outcome"].astype(str)
    df.loc[7, "outcome"] = "?"
    plan = AnalysisPlan(test_type="criterion_validity", dependent_vars=["first", "other"],
                        criterion_col="outcome", missing_strategy=policy)
    out = run_analysis(df, plan)
    frame = chart_frame(df, out)
    assert frame is not None, out["errors"]
    assert len(frame) == out["result"].n_cases == (16 if policy == "mean_imputation" else 14)
    x, y = frame.to_numpy().T
    assert out["result"].criterion_r == pytest.approx(stats.pearsonr(x, y).statistic)
    if policy == "mean_imputation":
        assert x[3] == pytest.approx(df["other"].mean() - 3)
    else:
        assert out["missing_strategy"] == "listwise"


@pytest.mark.parametrize("unit", [1e-260, 1e240])
def test_inference_is_stable_across_units_with_opposite_direction(unit):
    df = data()
    expected = stats.pearsonr(np.arange(16), -df["outcome"])
    df["outcome"] *= -unit
    df[["first","other"]] *= unit
    out = desk(df)
    assert out["statistics"]["r"] == pytest.approx(expected.statistic, abs=1e-13)
    assert out["statistics"]["p"] == pytest.approx(expected.pvalue, abs=1e-13)
    assert out["statistics"]["ci_upper"] < 0


def test_comparing_a_scale_to_itself_or_repeating_an_item_is_rejected():
    for items in [["first", "first"], ["outcome", "first"]]:
        with pytest.raises(ValueError):
            criterion_validity(data(), items, "outcome")


def test_validity_text_does_not_treat_underflowed_p_as_missing():
    from src.analysis.validity import known_groups_validity
    df = pd.DataFrame({"x": [1., 2., 3.] * 50 + [1001., 1002., 1003.] * 50,
                       "g": ["a"] * 150 + ["b"] * 150})
    result = known_groups_validity(df, ["x"], "g")
    assert result.known_groups_p == 0.0
    text = _interpret_validity(result)
    assert "p < .0001" in text and "不显著" not in text
