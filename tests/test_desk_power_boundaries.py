"""Workdesk power boundaries with deterministic textbook calculations."""

import math
from fractions import Fraction

import pytest
from scipy.stats import f, ncf, nct, t

from src.desk.store import Store
from tests.test_desk_integration import change, desk, project


def _preview(client, route, spec):
    response = client.post(route + "/power/preview", json={"settings": spec})
    assert response.is_success, response.text
    return response.json()


def _independent_t_power(a, b, d, alpha):
    degrees = a + b - 2
    cutoff = t.isf(alpha / 2, degrees)
    delta = d / math.sqrt(1 / a + 1 / b)
    return nct.sf(cutoff, degrees, delta) + nct.cdf(-cutoff, degrees, delta)


def test_regression_minimum_includes_the_first_legal_detection_model(desk):
    _, _, route = project(desk)
    spec = {"method": "multiple_regression", "effect": 4, "predictors": 1, "power": .2, "alpha": .05}
    fixed = dict(spec, mode="achieved")
    unsupported = desk.post(route + "/power/preview", json={"settings": dict(fixed, n=2)})
    assert unsupported.status_code == 422

    selected = _preview(desk, route, dict(fixed, n=3))
    expected = ncf.sf(f.isf(.05, 1, 1), 1, 1, 3 * 4)
    assert selected["point"]["n"] == 3 and selected["actual_power"] == pytest.approx(expected)
    assert expected > spec["power"]
    needed = _preview(desk, route, spec)
    assert needed["required_n"] == needed["primary"] == needed["recruit_n"] == 3
    assert needed["actual_power"] == pytest.approx(expected)
    assert next(point["y"] for point in needed["power_curve"] if point["x"] == 3) == pytest.approx(expected)


def test_unequal_groups_result_and_saved_protocol_basis_share_the_exact_input(desk):
    store = desk.app.state.service.store
    p, base, route = project(desk)
    spec = {"method": "independent_t", "effect": .345, "ratio": 1.2,
            "loss_rate": .2, "effect_source": "仅供合成验证的设定"}
    result = _preview(desk, route, spec)
    first, second = result["group_sizes"]
    assert (first, second) == (122, 147)
    assert second == math.ceil(first * Fraction("1.2"))
    assert result["required_n"] == first + second == 269
    assert result["actual_power"] == pytest.approx(_independent_t_power(first, second, .345, .05))
    assert result["recruit_n"] == math.ceil(Fraction(269) / Fraction(".8")) == 337
    assert "d=0.345" in result["basis"] and "d=0.34，" not in result["basis"]
    assert "理论功效 0.801" in result["basis"]

    previous = _preview(desk, route, dict(spec, mode="achieved", n=268))
    assert previous["point"]["group_sizes"] == [121, 147]
    assert previous["actual_power"] == pytest.approx(_independent_t_power(121, 147, .345, .05))
    assert previous["actual_power"] < .8 < result["actual_power"]
    same = _preview(desk, route, dict(spec, mode="achieved", n=269))
    assert same["actual_power"] == pytest.approx(result["actual_power"])

    saved = change(desk, route + "/power", p, settings=spec)
    entry = saved["studies"][0]["power_plans"][0]
    assert entry["settings"] == result["settings"] and entry["result"] == result
    reopened = desk.get(base).json()
    assert reopened["studies"][0]["power_plans"][0] == entry
    assert Store(store.root).get(p["id"])["studies"][0]["power_plans"][0] == entry
    assert _preview(desk, route, entry["settings"]) == entry["result"]


def test_balanced_designs_use_total_n_and_the_final_integer_allocation(desk):
    _, _, route = project(desk)
    spec = {"method": "oneway_anova", "effect": .25, "groups": 3, "mode": "achieved"}
    with_remainder = _preview(desk, route, dict(spec, n=8))
    exact = _preview(desk, route, dict(spec, n=6))
    model = with_remainder["point"]
    assert model["requested_n"] == 8 and model["n"] == 6 and model["group_sizes"] == [2, 2, 2]
    expected = ncf.sf(f.isf(.05, 2, 3), 2, 3, 6 * .25**2)
    assert with_remainder["primary"] == pytest.approx(expected)
    assert with_remainder["actual_power"] == exact["actual_power"] == model["power"]
    assert "按等组使用 6 人" in with_remainder["basis"]
    for invalid in (5, 6.5, True):
        response = desk.post(route + "/power/preview", json={"settings": dict(spec, n=invalid)})
        assert response.status_code == 422
