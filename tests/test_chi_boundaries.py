"""Chi-square inference, effect sizes, and the summaries consumed by the UI."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.chi_square import chi_square_gof, chi_square_independence
from src.analysis.effect_size_ci import chi_square_v_ci, chi_square_w_ci
from src.output import formatter, interpretation
from src.output.apa_tables import chi_square_result_table


def _sample(observed):
    return pd.DataFrame({"class": np.repeat(list("ABCDE")[:len(observed)], observed)})


def _cells(cells):
    return pd.DataFrame([(i, j) for i, row in enumerate(cells) for j, count in enumerate(row)
                         for _ in range(count)], columns=["A", "B"])


def test_cohen_w_not_restricted_to_cramers_v_scale():
    result = chi_square_gof(_sample([84, 4, 4, 4, 4]), "class")
    assert result.effect_size == pytest.approx(1.6)
    assert 1 < result.effect_size_ci_lower < 1.6 < result.effect_size_ci_upper
    lo, hi = chi_square_w_ci(256, 4, 100)
    for x, tail in [(lo, .975), (hi, .025)]:
        assert stats.ncx2.cdf(256, 4, 100 * x**2) == pytest.approx(tail, abs=1e-9)
    assert chi_square_v_ci(100, 1, 100, 1)[1] == 1


@pytest.mark.parametrize("confidence", [0, 1, -1, 1.02, float("nan")])
def test_invalid_confidence(confidence):
    assert chi_square_w_ci(25, 1, 10, confidence) == (None, None)
    assert chi_square_v_ci(25, 1, 10, 1, confidence) == (None, None)


def test_no_invented_zero_width_interval_when_upper_root_absent():
    r = chi_square_gof(_sample([25, 25]), "class")
    assert r.p_value == 1 and r.effect_size == 0
    assert r.effect_size_ci_lower is None and r.effect_size_ci_upper is None
    assert "区间" in r.warning


@pytest.mark.parametrize("p", [[1, 0], [-.1, 1.1], [.4, .5], [.9], [float("inf"), .1],
                                [.5, float("nan")], ["x", .3], [[.5], [.5]]])
def test_invalid_probability_vector_is_rejected(p):
    with pytest.raises(ValueError, match="期望比例"):
        chi_square_gof(_sample([7, 3]), "class", p)


@pytest.mark.parametrize("observations", [[], [np.nan, np.nan], ["only"]*5])
def test_no_effect_inference_without_categories(observations):
    with pytest.raises(ValueError, match="类别|有效"):
        chi_square_gof(pd.DataFrame({"x": observations}), "x")


def test_declared_zero_count_category_and_small_frequency():
    data = pd.DataFrame({"x": pd.Categorical(["yes"] * 12, categories=["yes", "no"])})
    result = chi_square_gof(data, "x", [.9, .1])
    assert result.df == 1
    assert result.contingency_table["观测频数"].tolist() == [12, 0]
    assert "期望频数" in result.warning
    assert "Fisher" not in result.warning


@pytest.mark.parametrize("cells", [[[10, 0], [0, 10]], [[9, 2], [3, 8]], [[7, 8, 4], [9, 2, 8]]])
def test_independence_retains_test_but_uses_uncorrected_association(cells):
    result = chi_square_independence(_cells(cells), "A", "B")
    assert result.p_value == pytest.approx(stats.chi2_contingency(cells).pvalue, abs=1e-14)
    assert result.effect_size == pytest.approx(stats.contingency.association(cells), abs=1e-13)
    assert result.yates_corrected == (len(cells[0]) == 2)
    expected = stats.chi2_contingency(cells, correction=False)
    bounds = chi_square_v_ci(expected.statistic, result.df, sum(map(sum, cells)), 1)
    assert (result.effect_size_ci_lower, result.effect_size_ci_upper) == pytest.approx(bounds)
    if result.yates_corrected:
        for note in (formatter.format_result_summary({"result": result}),
                     interpretation.generate_interpretation({"result": result}),
                     chi_square_result_table(result).note):
            assert "Yates" in note


def test_degenerate_table_has_no_degrees_of_freedom():
    with pytest.raises(ValueError, match="类别"):
        chi_square_independence(_cells([[1, 2]]), "A", "B")


def test_near_threshold_p_is_not_rounded_before_decision(monkeypatch):
    # With [50,50] and probabilities .5 +/- t, X^2=100*t^2/(.25-t^2).
    x = stats.chi2.isf(.04998, 1)
    t = .5 * np.sqrt(x/(100 + x))
    result = chi_square_gof(_sample([50, 50]), "class", [.5-t, .5+t])
    assert result.p_value == pytest.approx(.04998, abs=1e-12)
    for lang, expected in [("en", "goodness-of-fit"), ("zh", "拟合优度")]:
        monkeypatch.setattr(formatter, "_lang", lambda: lang)
        text = formatter.format_result_summary({"result": result})
        assert expected in text and "04998" in text and "association" not in text
    tip = interpretation.generate_interpretation({"result": result})
    assert "拟合优度" in tip and "显著" in tip and "关联" not in tip
    assert "04998" in chi_square_result_table(result).rows[-1]["p"]


def test_apa_noninteger_expectations_and_text_labels_are_not_lost():
    r = chi_square_gof(_sample([8, 5]), "class", [.35, .65])
    table = chi_square_result_table(r)
    assert "A" in table.rows[0].values()
    assert float(table.rows[0]["期望频数"]) == pytest.approx(4.55)
    assert float(table.rows[0]["期望比例"]) == pytest.approx(.35)
    assert float(table.rows[0]["残差"]) == pytest.approx(3.45)
    assert {"χ²", "df", "p", "Cohen's w", "95% CI"} <= set(table.columns)
    assert all(set(row) == set(table.columns) for row in table.rows)


def test_apa_label_collision_and_very_small_p():
    data = _cells([[22, 0], [0, 21]])
    data["B"] = data["B"].map({0: "p", 1: "df"})
    result = chi_square_independence(data, "A", "B")
    table = chi_square_result_table(result)
    assert "22" in table.rows[0].values() and table.rows[-1]["p"] == "< .001"
    assert all(len(row) == len(set(table.columns)) for row in table.rows)
    assert "p < .001" in formatter.format_result_summary({"result": result})
    assert "p < .001" in interpretation.generate_interpretation({"result": result})
