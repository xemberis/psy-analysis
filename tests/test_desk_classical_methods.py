"""Independent small-sample checks and input-contract tests for seven adapters."""

import json
from fractions import Fraction
from math import comb, exp, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.classical_methods import analyze, catalog


def plan(method, variables, groups=None, **options):
    return {
        "method": method,
        "variables": variables,
        "groups": groups or [],
        "options": options,
    }


def report(frame, settings):
    original = frame.copy(deep=True)
    output = analyze(frame, settings)
    pd.testing.assert_frame_equal(frame, original)
    assert isinstance(output["n"], int) and output["n"] > 0
    assert (
        output["tables"] and output["summary"] and isinstance(output["warnings"], list)
    )
    json.dumps(output, allow_nan=False)
    for table in output["tables"]:
        assert all(len(row) == len(table["columns"]) for row in table["rows"])
    return output


def test_catalog_exposes_all_seven_methods_with_editable_fields():
    methods = catalog()
    assert {v["id"] for v in methods} == {
        "chi_square_gof",
        "fisher_exact",
        "point_biserial",
        "normality_test",
        "levene_test",
        "manova",
        "mixed_anova",
        "two_way_rm_anova",
    }
    assert all(isinstance(v["fields"], list) and v["description"] for v in methods)
    assert all(
        {"key", "label", "type", "default"} <= f.keys()
        for v in methods
        for f in v["fields"]
    )


def test_gof_hand_calculation_and_explicit_zero_frequency_category():
    frame = pd.DataFrame({"answer": ["A"] * 20 + ["B"] * 30 + ["C"] * 50 + [None]})
    out = report(frame, plan("chi_square_gof", ["answer"]))
    assert out["n"] == 100
    assert out["statistics"]["chi_square"] == pytest.approx(14)
    assert out["statistics"]["p"] == pytest.approx(exp(-7))  # chi-square df=2.
    assert out["statistics"]["cohen_w"] == pytest.approx(sqrt(0.14))
    zero = report(
        pd.DataFrame({"answer": ["A", "A", "B", "B", "B", "B"]}),
        plan("chi_square_gof", ["answer"], category_order=["A", "B", "C"]),
    )
    assert zero["statistics"]["chi_square"] == pytest.approx(4)
    assert zero["statistics"]["p"] == pytest.approx(exp(-2))
    exact = report(
        frame, plan("chi_square_gof", ["answer"], expected_props=[0.2, 0.3, 0.5])
    )
    assert exact["statistics"]["chi_square"] == 0


def test_fisher_exact_against_enumerated_hypergeometric_probabilities():
    frame = pd.DataFrame(
        [("A", "yes")] * 6 + [("A", "no")] * 2 + [("B", "yes")] + [("B", "no")] * 4,
        columns=["row", "column"],
    )
    options = {"row_order": ["A", "B"], "column_order": ["yes", "no"]}
    out = report(frame, plan("fisher_exact", ["row", "column"], **options))
    probabilities = {
        a: Fraction(comb(7, a) * comb(6, 8 - a), comb(13, 8)) for a in range(2, 8)
    }
    expected = sum(p for p in probabilities.values() if p <= probabilities[6])
    assert out["statistics"]["p"] == pytest.approx(float(expected))
    assert out["statistics"]["odds_ratio"] == 12
    one_sided = report(
        frame, plan("fisher_exact", ["row", "column"], alternative="greater", **options)
    )
    assert one_sided["statistics"]["p"] == pytest.approx(
        float(sum(p for a, p in probabilities.items() if a >= 6))
    )


def test_fisher_zero_cell_is_serializable_and_keeps_exact_p():
    frame = pd.DataFrame({"a": ["A"] * 3 + ["B"] * 3, "b": ["yes"] * 3 + ["no"] * 3})
    out = report(frame, plan("fisher_exact", ["a", "b"], column_order=["yes", "no"]))
    assert out["statistics"]["odds_ratio"] is None and out["warnings"]
    assert out["statistics"]["p"] == pytest.approx(0.1)


def test_point_biserial_hand_pearson_value_and_coding_are_stable():
    frame = pd.DataFrame(
        {"value": [1.0, 2, 3, 4, 5, 6, np.inf], "group": ["A"] * 3 + ["B"] * 4}
    )
    out = report(frame, plan("point_biserial", ["value"], ["group"]))
    expected = 9 / sqrt(105)
    assert out["n"] == 6
    assert out["statistics"]["r"] == pytest.approx(expected)
    delta = 1.959963984540054 / sqrt(3)
    assert out["statistics"]["ci_low"] == pytest.approx(
        np.tanh(np.arctanh(expected) - delta)
    )
    assert out["settings"]["binary_order"] == ["A", "B"]
    reversed_rows = report(
        frame.iloc[::-1], plan("point_biserial", ["value"], ["group"])
    )
    assert reversed_rows["statistics"]["r"] == pytest.approx(expected)


def test_point_biserial_displays_exact_large_integer_category_labels():
    frame = pd.DataFrame({"value": range(1, 7), "group": [2**53] * 3 + [2**53 + 1] * 3})
    answer = report(frame, plan("point_biserial", ["value"], ["group"]))
    labels = [str(2**53), str(2**53 + 1)]
    assert answer["statistics"]["r"] == pytest.approx(9 / sqrt(105))
    assert answer["settings"]["binary_order"] == labels
    coded = next(table for table in answer["tables"] if table["title"] == "编码与组内描述")
    assert [row[:3] for row in coded["rows"]] == [[labels[0], 0, 3], [labels[1], 1, 3]]
    safe = frame.assign(group=[0] * 3 + [1] * 3)
    regular = report(safe, plan("point_biserial", ["value"], ["group"]))
    assert [type(label) for label in regular["settings"]["binary_order"]] == [int, int]


def test_normality_uses_joint_complete_records_and_unrounded_scipy_p():
    frame = pd.DataFrame(
        {"x": [1.0, 2, 3, 4, 6, 8, np.nan], "y": [1.0, 3, 2, 4, 7, np.nan, 8]}
    )
    out = report(frame, plan("normality_test", ["x", "y"]))
    assert out["n"] == 5
    reference = stats.shapiro([1.0, 2, 3, 4, 6])
    assert out["statistics"]["x"]["p"] == pytest.approx(reference.pvalue)
    assert out["settings"]["test"] == "shapiro"
    assert "不证明正态" in out["summary"]


def test_levene_against_one_way_anova_of_hand_absolute_deviations():
    frame = pd.DataFrame(
        {"value": [1, 2, 3, 4, 5, 2, 4, 6, 8, 10], "group": ["A"] * 5 + ["B"] * 5}
    )
    out = report(frame, plan("levene_test", ["value"], ["group"]))
    # Median-centred absolute deviations are [2,1,0,1,2] and [4,2,0,2,4].
    # Between SS=3.6; within SS=14; df=(1,8).
    expected = Fraction(18, 5) / Fraction(14, 8)
    assert out["statistics"]["F"] == pytest.approx(float(expected))
    assert out["statistics"]["p"] == pytest.approx(stats.f.sf(float(expected), 1, 8))
    assert out["n"] == 10 and out["settings"]["center"] == "median"


def test_large_normality_sample_uses_calibrated_omnibus_not_estimated_parameter_ks():
    sample = np.random.default_rng(801).normal(size=5001)
    out = report(pd.DataFrame({"score": sample}), plan("normality_test", ["score"]))
    reference = stats.normaltest(sample)
    assert out["settings"]["test"] == "dagostino" and out["n"] == 5001
    assert out["statistics"]["score"]["p"] == pytest.approx(reference.pvalue)


def multivariate_sample():
    a = np.array([[1, 3], [2, 1], [3, 4], [4, 2], [5, 6], [6, 5]], dtype=float)
    b = np.array([[3, 5], [4, 4], [6, 8], [5, 6], [8, 9], [9, 7]], dtype=float)
    frame = pd.DataFrame(np.vstack([a, b]), columns=["因变量 一", "x + y"])
    frame["组别 ~ 1"] = ["A"] * 6 + ["B"] * 6
    return frame, a, b


def test_manova_against_independent_hotelling_two_group_formula():
    frame, a, b = multivariate_sample()
    out = report(frame, plan("manova", ["因变量 一", "x + y"], ["组别 ~ 1"]))
    residual = np.vstack([a - a.mean(0), b - b.mean(0)])
    error = residual.T @ residual
    difference = b.mean(0) - a.mean(0)
    t2 = 3 * difference @ np.linalg.solve(error / 10, difference)
    f = 9 / (2 * 10) * t2
    expected_p = stats.f.sf(f, 2, 9)
    assert out["n"] == 12
    assert out["statistics"]["Pillai's trace"]["value"] == pytest.approx(t2 / (t2 + 10))
    assert out["statistics"]["Wilks' lambda"]["F"] == pytest.approx(f)
    assert out["statistics"]["Pillai's trace"]["p"] == pytest.approx(expected_p)
    assert all("dv_" not in str(row) for t in out["tables"][1:] for row in t["rows"])


def test_manova_exactly_equal_group_centers_have_a_defined_null_pillai_test():
    _, a, _ = multivariate_sample()
    frame = pd.DataFrame(np.vstack([a, a]), columns=["x", "y"])
    frame["group"] = ["A"] * 6 + ["B"] * 6
    output = report(frame, plan("manova", ["x", "y"], ["group"]))
    assert output["statistics"]["Pillai's trace"] == {"value": 0.0, "F": 0.0, "p": 1.0}
    assert output["tables"][0]["rows"][0] == ["Pillai's trace", 0.0, 0.0, 2, 9, 1.0]


def mixed_sample():
    pre_a, post_a = [5, 7, 4, 6, 8, 9], [6, 9, 7, 8, 11, 10]
    pre_b, post_b = [4, 6, 5, 8, 7, 9], [8, 9, 9, 12, 12, 13]
    rows = []
    for group, pre, post in [("A", pre_a, post_a), ("B", pre_b, post_b)]:
        for i, (x, y) in enumerate(zip(pre, post)):
            rows.extend(
                [(f"{group}-{i}", group, "pre", x), (f"{group}-{i}", group, "post", y)]
            )
    return pd.DataFrame(rows, columns=["id", "group", "time", "score"])


def test_mixed_anova_n_and_interaction_match_t_test_of_change_scores():
    frame = mixed_sample()
    frame = pd.concat(
        [
            frame,
            pd.DataFrame(
                [("incomplete", "A", "pre", 10), ("incomplete", "A", "post", np.nan)],
                columns=frame.columns,
            ),
        ],
        ignore_index=True,
    )
    out = report(frame, plan("mixed_anova", ["score"], ["time", "group"], subject="id"))
    change_a = np.array([1, 2, 3, 2, 3, 1], float)
    change_b = np.array([4, 3, 4, 4, 5, 4], float)
    pooled = (
        (change_a - change_a.mean()) @ (change_a - change_a.mean())
        + (change_b - change_b.mean()) @ (change_b - change_b.mean())
    ) / 10
    f = (change_b.mean() - change_a.mean()) ** 2 / (pooled * (1 / 6 + 1 / 6))
    assert out["n"] == 12 and out["unit"] == "被试"
    assert (
        out["preprocessing"]["n_before"] == 13
        and out["preprocessing"]["rows_after"] == 24
    )
    assert out["statistics"]["time × group"]["F"] == pytest.approx(f)
    assert out["statistics"]["time × group"]["p"] == pytest.approx(stats.f.sf(f, 1, 10))
    assert "A-0" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize("change", ["duplicate", "group_crossing", "missing_subject"])
def test_mixed_ambiguous_design_fails_explicitly(change):
    frame = mixed_sample()
    if change == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    if change == "group_crossing":
        frame.loc[1, "group"] = "B"
    subject = "not_a_column" if change == "missing_subject" else "id"
    with pytest.raises(ValueError):
        analyze(
            frame, plan("mixed_anova", ["score"], ["time", "group"], subject=subject)
        )


def test_three_level_mixed_anova_reports_correction_and_subject_count():
    rng = np.random.default_rng(809)
    rows = []
    for i in range(16):
        subject_effect = rng.normal()
        for time in range(3):
            rows.append(
                (
                    f"anon-{i}",
                    "A" if i < 8 else "B",
                    time,
                    3 + subject_effect + time * 0.3 + rng.normal(),
                )
            )
    frame = pd.DataFrame(rows, columns=["id", "group", "time", "score"])
    out = report(frame, plan("mixed_anova", ["score"], ["time", "group"], subject="id"))
    assert out["n"] == 16 and out["preprocessing"]["rows_after"] == 48
    assert out["preprocessing"]["sphericity"]["eps_gg"] > 0
    table = out["tables"][0]
    within = next(row for row in table["rows"] if row[0] == "time")
    assert 0 <= within[table["columns"].index("GG 校正 p")] <= 1


@pytest.mark.parametrize(
    "settings",
    [
        plan("chi_square_gof", ["category"], expected_props=[True, False]),
        plan("chi_square_gof", ["category"], expected_props=[0.1, 0.2]),
        plan("chi_square_gof", ["category"], category_order=["A"]),
        plan("fisher_exact", ["category", "value"]),
        plan("point_biserial", ["value"], ["category"], confidence=True),
        plan("normality_test", ["value"], alpha=float("nan")),
        plan("normality_test", ["value"], test="KS-estimated"),
        plan("levene_test", ["value"], ["category"], center="unknown"),
        plan("manova", ["value"], ["category"]),
        plan("normality_test", ["value"], missing_strategy="mean_imputation"),
        {"method": "normality_test", "variables": ["value"], "options": []},
    ],
)
def test_invalid_settings_cannot_silently_produce_a_result(settings):
    frame = pd.DataFrame(
        {"category": ["A"] * 3 + ["B"] * 3, "value": [1, 2, 3, 4, 5, 6]}
    )
    with pytest.raises(ValueError):
        analyze(frame, settings)


def test_constant_and_rank_deficient_data_fail_explicitly():
    with pytest.raises(ValueError):
        analyze(pd.DataFrame({"v": [1.0, 1, 1]}), plan("normality_test", ["v"]))
    frame, _, _ = multivariate_sample()
    frame["x + y"] = frame["因变量 一"] * 2
    with pytest.raises(ValueError):
        analyze(frame, plan("manova", ["因变量 一", "x + y"], ["组别 ~ 1"]))


def test_all_seven_methods_dispatch_through_the_real_public_engine(monkeypatch):
    from src.desk import engine

    grouped = pd.DataFrame(
        {"score": [1, 2, 3, 4, 5, 2, 4, 6, 8, 10], "group": ["A"] * 5 + ["B"] * 5}
    )
    categorical = pd.DataFrame(
        {
            "a": ["A", "A", "A", "B", "B", "B"],
            "b": ["yes", "no", "no", "yes", "yes", "no"],
        }
    )
    multi, _, _ = multivariate_sample()
    cases = [
        (categorical, plan("chi_square_gof", ["a"])),
        (categorical, plan("fisher_exact", ["a", "b"])),
        (grouped, plan("point_biserial", ["score"], ["group"])),
        (grouped, plan("normality_test", ["score"])),
        (grouped, plan("levene_test", ["score"], ["group"])),
        (multi, plan("manova", ["因变量 一", "x + y"], ["组别 ~ 1"])),
        (
            mixed_sample(),
            plan("mixed_anova", ["score"], ["time", "group"], subject="id"),
        ),
    ]
    # Other adapters are developed independently; isolate registration only,
    # retaining the actual catalog, input checks, dispatch and calculations.
    monkeypatch.setattr(engine, "_PLUGINS", ("classical_methods",))
    engine._adapters.cache_clear()
    try:
        entries = {item["id"] for item in engine.catalog()}
        assert {settings["method"] for _, settings in cases} <= entries
        for frame, settings in cases:
            output = engine.analyze(frame, settings)
            assert output["settings"]["method"] == settings["method"]
            assert output["n"] > 0 and output["tables"]
            json.dumps(output, allow_nan=False)
    finally:
        engine._adapters.cache_clear()
