"""Known-group validity should depend on scores and groups, not row labels or units."""
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.validity import known_groups_validity
from src.desk.measurement_methods import analyze


def desk(df, items=("score",), policy="listwise"):
    out = analyze(df, {"method": "known_groups_validity", "variables": list(items),
                       "groups": ["g"], "options": {"missing": policy}})
    json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize("blank", [" ", "\t", None, np.inf])
def test_strict_missing_group_and_joint_exclusion_count(blank):
    df = pd.DataFrame({"score": [1, 2, 3, 4, 5, 6, 8, np.nan],
                       "g": ["A"] * 3 + ["B"] * 3 + [blank, blank]}, index=[42] * 8)
    saved = df.copy(deep=True)
    with pytest.raises(ValueError, match="分组|组别"):
        desk(df.iloc[:-1], policy="error")
    report = desk(df)
    assert report["n"] == 6 and report["preprocessing"]["excluded_n"] == 2
    assert known_groups_validity(df, ["score"], "g").n_cases == 6
    pd.testing.assert_frame_equal(df, saved)


@pytest.mark.parametrize("scale", [1.0, 1e154, 1e-180])
def test_two_groups_keep_signed_direction_and_unequal_variance_df(scale):
    x, y = np.array([1., 2., 4.]), np.array([7., 9., 10., 11.])
    df = pd.DataFrame({"score": np.r_[y, x] * scale, "g": ["B"] * len(y) + ["A"] * len(x)})
    report = desk(df)
    ref = stats.ttest_ind(x, y, equal_var=False)
    result = report["statistics"]
    assert result["statistic"] == pytest.approx(ref.statistic)
    assert result["p"] == pytest.approx(ref.pvalue)
    assert result["df"] == pytest.approx(ref.df)
    assert result["effect_size"] < 0
    assert report["settings"]["group_order"] == ["A", "B"]
    legacy = known_groups_validity(df, ["score"], "g")
    assert legacy.known_groups_stat == pytest.approx(-ref.statistic, abs=0.00051)
    assert legacy.known_groups_effect_size == pytest.approx(-result["effect_size"], abs=0.00051)


@pytest.mark.parametrize("scale", [1.0, 1e154, 1e-180])
def test_three_groups_preserve_anova_and_descriptives(scale):
    arrays = [[1., 2., 3.], [2., 3., 5., 6.], [4., 5., 7.]]
    df = pd.DataFrame({"score": np.concatenate(arrays) * scale, "g": list("AAABBBBCCC")})
    report = desk(df)
    result = report["statistics"]
    ref = stats.f_oneway(*arrays)
    assert result["statistic"] == pytest.approx(ref.statistic)
    assert result["p"] == pytest.approx(ref.pvalue)
    assert result["effect_size"] == pytest.approx(ref.statistic * 2 / (ref.statistic * 2 + 7))
    assert [result["df1"], result["df2"]] == [2, 7]
    detail = report["tables"][1]
    assert detail["rows"][0][detail["columns"].index("总分标准差")] / scale == pytest.approx(1)
    assert known_groups_validity(df, ["score"], "g").known_groups_stat == pytest.approx(ref.statistic, abs=0.00051)


def test_distinct_group_labels_must_be_distinguishable_in_the_report():
    df = pd.DataFrame({"score": range(6), "g": [1] * 3 + ["1"] * 3})
    for call in (lambda: desk(df), lambda: known_groups_validity(df, ["score"], "g")):
        with pytest.raises(ValueError, match="显示|标签|同名"):
            call()


def test_constant_item_does_not_make_complete_totals_constant():
    df = pd.DataFrame({"score": range(6), "fixed": [2] * 6, "g": ["A"] * 3 + ["B"] * 3})
    assert desk(df, ["score", "fixed"])["statistics"]["effect_size"] == pytest.approx(-3.)
    df["fixed"] = -df["score"]
    for call in (lambda: desk(df, ["score", "fixed"]),
                 lambda: known_groups_validity(df, ["score", "fixed"], "g")):
        with pytest.raises(ValueError, match="变异|方差"):
            call()


def test_unsigned_scores_and_nonfinite_rows_are_consistent():
    df = pd.DataFrame({"score": [1, 2, 3, 4, 5, 6, 7], "g": ["A"] * 3 + ["B"] * 4,
                       "item": [2, 3, 4, 5, 6, 7, -np.inf]})
    df["score"] = df["score"].astype("uint64")
    assert known_groups_validity(df, ["score","item"], "g").n_cases == 6
    assert desk(df, ["score","item"])["n"] == 6
    assert math.isfinite(desk(df, ["score","item"])["statistics"]["p"])


def test_group_with_zero_spread_is_allowed_if_welch_denominator_is_positive():
    df = pd.DataFrame({"score": [0.3] * 3 + [3.0, 1.0, 2.0], "g": ["B"] * 3 + ["A"] * 3})
    out = desk(df)["statistics"]
    assert out["statistic"] == pytest.approx(1.7 * math.sqrt(3))
    assert out["df"] == pytest.approx(2)
    df["score"] = [0.3] * 3 + [0.7] * 3
    with pytest.raises(ValueError, match="变异"):
        desk(df)


def test_permuting_complete_rows_preserves_sorted_comparison():
    df = pd.DataFrame({"score": [7, 9, 8, 1, 2, 4],
                       "g": pd.Categorical(list("BBBAAA"), categories=list("ZBA"))})
    assert desk(df)["statistics"] == pytest.approx(desk(df.iloc[::-1])["statistics"])
    with pytest.raises(ValueError, match="至少"):
        desk(df.iloc[1:])
