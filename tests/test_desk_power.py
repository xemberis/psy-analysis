"""Integer planning, independent power references and research-scoped persistence."""

import copy
import json
import math

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from scipy.stats import nct, norm, t

from src.desk.power import calculate, catalog, router, settings, theoretical_power
from src.desk.store import ConflictError, Store, new_study


@pytest.mark.parametrize(
    "method,effect,expected",
    [
        ("independent_t", 0.5, 128),
        ("paired_t", 0.5, 34),
        ("oneway_anova", 0.25, 159),
        ("multiple_regression", 0.15, 77),
        ("correlation", 0.3, 85),
        ("chisq", 0.3, 88),
    ],
)
def test_known_integer_reference_sizes(method, effect, expected):
    result = calculate(
        {"method": method, "effect": effect, "power": 0.8, "alpha": 0.05}
    )
    assert result["solved"] and result["required_n"] == expected
    assert result["actual_power"] >= 0.8
    assert result["primary"] == expected
    assert result["power_curve"] and result["sample_curve"]
    json.dumps(result, allow_nan=False)


def test_t_power_matches_independent_noncentral_t_and_integer_groups():
    for ratio in [1.0, 1.2, 0.5]:
        params = settings(
            {
                "method": "independent_t",
                "mode": "achieved",
                "effect": 0.5,
                "n": 100,
                "ratio": ratio,
            }
        )
        point = theoretical_power(params, 100)
        n1, n2 = point["group_sizes"]
        critical = t.isf(0.025, n1 + n2 - 2)
        nc = 0.5 / math.sqrt(1 / n1 + 1 / n2)
        expected = nct.sf(critical, n1 + n2 - 2, nc) + nct.cdf(
            -critical, n1 + n2 - 2, nc
        )
        assert point["power"] == pytest.approx(expected, abs=1e-12)
        assert n1 + n2 == 100


def test_mixed_interaction_matches_published_gpower_tutorial():
    # G*Power tutorial, pp. 34–35: N=20, a=2, b=4, f=.25, rho=.75,
    # df=(3,54), lambda=20, reported power .9646.
    # https://www.statpower.net/Content/312/Handout/gpower-tutorial.pdf
    result = calculate(
        {
            "method": "mixed_anova",
            "mode": "achieved",
            "effect": 0.25,
            "groups": 2,
            "measurements": 4,
            "correlation": 0.75,
            "n": 20,
        }
    )
    assert result["primary"] == pytest.approx(0.9646, abs=0.00005)
    assert result["point"]["group_sizes"] == [10, 10]
    assert any("ε=1" in warning for warning in result["notes"])
    planned = calculate(
        {
            "method": "mixed_anova",
            "effect": 0.25,
            "groups": 2,
            "measurements": 4,
            "correlation": 0.75,
        }
    )
    n = planned["required_n"]
    assert n % 2 == 0
    assert theoretical_power(planned["settings"], n)["power"] >= 0.8
    assert theoretical_power(planned["settings"], n - 2)["power"] < 0.8


def test_correlation_power_uses_stated_fisher_z_approximation():
    value = calculate(
        {"method": "correlation", "mode": "achieved", "effect": -0.3, "n": 100}
    )
    z = math.log((1 + 0.3) / (1 - 0.3)) / 2 * math.sqrt(97)
    critical = norm.ppf(0.975)
    expected = norm.sf(critical - z) + norm.cdf(-critical - z)
    assert value["primary"] == pytest.approx(expected, abs=1e-12)
    assert "Fisher" in value["label"]


def test_sensitivity_and_loss_are_planning_not_observations():
    result = calculate(
        {
            "method": "independent_t",
            "mode": "sensitivity",
            "n": 128,
            "effect_source": "预实验假设",
        }
    )
    es = result["primary"]
    assert es == pytest.approx(0.5, abs=0.001)
    critical = t.isf(0.025, 126)
    expected = nct.sf(critical, 126, es * math.sqrt(32)) + nct.cdf(
        -critical, 126, es * math.sqrt(32)
    )
    assert expected == pytest.approx(0.8, abs=1e-10)
    sample = calculate({"method": "independent_t", "effect": 0.5, "loss_rate": 0.2})
    assert sample["required_n"] == 128 and sample["recruit_n"] == 160
    assert "不是实测观察" in sample["basis"]
    assert any("不是实际纳入人数" in note for note in sample["notes"])


def test_zero_effect_and_search_limit_do_not_invent_numbers():
    for method in [
        "independent_t",
        "paired_t",
        "oneway_anova",
        "rm_anova",
        "correlation",
        "factorial",
        "multiple_regression",
        "chisq",
        "mixed_anova",
    ]:
        result = calculate({"method": method, "effect": 0})
        assert result["solved"] is False and result["primary"] is None
        assert result["required_n"] is None and result["recruit_n"] is None
        assert "未获得" in result["basis"]
        json.dumps(result, allow_nan=False)


def test_mediation_uses_exact_existing_table_and_never_simulates(monkeypatch):
    from src.experiment_design import mediation_power

    monkeypatch.setattr(
        mediation_power,
        "estimate_mediation_power_mc",
        lambda *a, **k: pytest.fail("no interactive simulations"),
    )
    result = calculate({"method": "mediation_mc", "a": 0.3, "b": 0.3, "n": 150})
    assert result["solved"] and result["required_n"] == 120
    assert result["point"]["n_sims"] == 10000 and result["point"]["n_boot"] == 20001
    assert result["threshold"]["mc_lower"] >= 0.8
    assert all(0 <= p["low"] <= p["y"] <= p["high"] <= 1 for p in result["power_curve"])
    absent = calculate({"method": "mediation_mc", "a": 0.301, "b": 0.3, "n": 151})
    assert (
        not absent["solved"]
        and absent["primary"] is None
        and absent["power_curve"] == []
    )


@pytest.mark.parametrize(
    "change",
    [
        {"n": True},
        {"effect": float("inf")},
        {"alpha": 0},
        {"loss_rate": 1},
        {"method": "unknown"},
        {"mode": "unknown"},
        {"method": "correlation", "effect": 1},
        {"method": "rm_anova", "measurements": 3, "correlation": -0.5},
        {"method": "multiple_regression", "predictors": 1.5},
        {"design": "2x0"},
    ],
)
def test_invalid_inputs_are_explicit(change):
    with pytest.raises(ValueError):
        calculate(change)


def test_repeat_factorial_and_all_catalog_paths_are_finite():
    assert len(catalog()) == 10
    for method in [
        "rm_anova",
        "factorial",
        "oneway_anova",
        "multiple_regression",
        "chisq",
        "mixed_anova",
    ]:
        for mode in ["sample_size", "achieved", "sensitivity"]:
            result = calculate(
                {"method": method, "mode": mode, "effect": 0.25, "n": 200}
            )
            assert result["solved"]
            assert result["primary"] is not None
            json.dumps(result, allow_nan=False)


def test_routes_persist_immutable_plans_and_notebook_is_only_a_download(tmp_path):
    store = Store(tmp_path)
    p = store.create_project("样本规划")
    p["studies"].append(new_study("其他研究"))
    p = store.save(p)
    original = copy.deepcopy(p)

    class Service:
        def get(self, pid):
            return store.get(pid)

        def mutate(self, pid, revision, fn):
            value = store.get(pid)
            if value["revision"] != revision:
                raise ConflictError("版本冲突")
            fn(value)
            return store.save(value)

    app = FastAPI()
    app.state.service = Service()
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(_, exc):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def conflict(_, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    client = TestClient(app)
    base = f"/projects/{p['id']}/studies/{p['studies'][0]['id']}/power"
    request = {
        "settings": {"method": "independent_t", "effect": 0.5},
        "revision": p["revision"],
    }
    assert len(client.get(base + "/catalog").json()) == 10
    assert client.post(base + "/preview", json=request).json()["required_n"] == 128
    assert store.get(p["id"])["revision"] == p["revision"]
    p = client.post(base, json={**request, "result": {"required_n": 1}}).json()
    first = copy.deepcopy(p["studies"][0]["power_plans"][0])
    assert first["result"]["required_n"] == 128
    assert client.post(base, json=request).status_code == 409
    request["revision"] = p["revision"]
    request["settings"]["effect"] = 0.8
    p = client.post(base, json=request).json()
    assert p["studies"][0]["power_plans"][0] == first
    assert len(p["studies"][0]["power_plans"]) == 2
    assert p["studies"][1] == original["studies"][1]
    notebook = client.post(
        base + "/notebook",
        json={"settings": {"method": "mediation_mc", "a": 0.27, "b": 0.41, "n": 137}},
    )
    assert notebook.status_code == 200
    data = notebook.json()
    code = "".join(data["cells"][-1]["source"])
    compile(code, "mediation-planning.ipynb", "exec")
    assert "0.27, 0.41, 137" in code and "src." not in code
    assert store.get(p["id"])["revision"] == p["revision"]
