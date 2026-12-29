"""Integer recruitment boundaries and consistency of the displayed planning results."""
import json
import math
from fractions import Fraction

import pytest
from scipy.stats import nct, t

from src.desk.power import calculate


@pytest.mark.parametrize("loss", [0, 0.2, 0.36, 0.68, 0.744, 0.799999, 0.8])
def test_recruitment_is_the_smallest_sufficient_integer(loss):
    result = calculate({"effect": 0.5, "loss_rate": loss})
    required, recruit = result["required_n"], result["recruit_n"]
    assert required == 128
    keep = 1 - Fraction(str(loss))
    assert (recruit - 1) * keep < required <= recruit * keep
    assert f"拟招募 {recruit} 人" in result["basis"]


@pytest.mark.parametrize("method,n,groups,used", [
    ("oneway_anova", 8, 3, 6),
    ("mixed_anova", 19, 5, 15),
    ("factorial", 43, 3, 42),
])
@pytest.mark.parametrize("mode", ["achieved", "sensitivity"])
def test_balanced_design_reports_effective_sample_and_unique_curve(method, n, groups, used, mode):
    result = calculate({"method": method, "mode": mode, "n": n, "design": "2x3",
                        "groups": groups, "power": 0.8})
    point = result["point"]
    assert point["requested_n"] == n
    assert point["n"] == sum(point["group_sizes"]) == used
    assert f"计划人数 {n}" in result["basis"]
    assert f"按等组使用 {used} 人" in result["basis"]
    curve = result["power_curve"]
    assert [p["x"] for p in curve] == sorted({p["x"] for p in curve})
    assert dict((p["x"], p["y"]) for p in curve)[used] == pytest.approx(
        result["primary"] if mode == "achieved" else 0.8, abs=1e-10
    )


def test_fixed_n_result_never_claims_an_unrelated_optimization_failed():
    result = calculate({"method": "independent_t", "mode": "achieved", "n": 35, "effect": 0})
    assert result["solved"] and not result.get("failure_reason")
    assert result["primary"] == result["actual_power"] == result["point"]["power"] == 0.05
    assert result["group_sizes"] == result["point"]["group_sizes"] == [17, 18]
    assert result["required_n"] is None and result["recruit_n"] is None


def test_report_retains_the_loss_rate_used_for_rounding():
    result = calculate({"effect": 0.5, "loss_rate": 0.2001})
    assert "20.01%" in result["basis"] and result["recruit_n"] == 161


def test_sensitivity_curve_uses_the_solved_effect_not_the_arbitrary_input():
    settings = {"method": "paired_t", "mode": "sensitivity", "power": 0.9, "n": 34}
    result = calculate({**settings, "effect": 0.01})
    other = calculate({**settings, "effect": 1.2})
    assert result["primary"] == other["primary"] and result["solved"]
    assert not result.get("failure_reason")
    assert result["power_curve"] == other["power_curve"]
    assert result["actual_power"] == pytest.approx(0.9, abs=1e-11)
    for row in result["power_curve"]:
        n = row["x"]
        critical = t.isf(0.025, n - 1)
        delta = result["primary"] * math.sqrt(n)
        expected = nct.sf(critical, n - 1, delta) + nct.cdf(-critical, n - 1, delta)
        assert row["y"] == pytest.approx(expected, abs=1e-10)
    json.dumps(result, allow_nan=False)


def test_out_of_range_threshold_has_no_substitute_power_or_curve():
    result = calculate({"method": "paired_t", "mode": "sensitivity", "alpha": 0.000001,
                        "power": 0.9999, "n": 2, "effect": 1})
    assert not result["solved"] and result["primary"] is None
    assert result["power_curve"] == [] and result["actual_power"] is None
    assert result["failure_reason"]
    json.dumps(result, allow_nan=False)
