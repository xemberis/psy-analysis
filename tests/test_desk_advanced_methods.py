import json
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def load_estimators_before_optimizer_failure_injection():
    # semopy imports scipy.minimize by value. Load it before patching the shared
    # scipy module so a failure probe cannot poison later real estimator tests.
    import_module("src.analysis.runner")


def invariance_data():
    rng = np.random.default_rng(1027)
    latent = rng.normal(size=100)
    frame = pd.DataFrame(
        {
            f"q{i + 1}": (0.8 + i * 0.1) * latent + rng.normal(scale=0.6, size=100)
            for i in range(4)
        }
    )
    frame["group"] = ["A"] * 50 + ["B"] * 50
    return frame


def test_invariance_rejects_two_failed_optimizers(monkeypatch):
    from src.analysis import invariance

    def failed(fun, x0, **kwargs):
        return SimpleNamespace(
            success=False,
            x=np.asarray(x0),
            fun=1.0,
            message="forced failure",
            status=2,
            nit=1,
        )

    monkeypatch.setattr(invariance.optimize, "minimize", failed)
    with pytest.raises(ValueError, match="未收敛"):
        invariance.measurement_invariance(
            invariance_data(), {"F": ["q1", "q2", "q3", "q4"]}, "group"
        )


def test_invariance_failure_cannot_cross_new_adapter_as_a_success(monkeypatch):
    from src.analysis import invariance
    from src.desk.advanced_methods import analyze

    def failed(fun, x0, **kwargs):
        return SimpleNamespace(
            success=False,
            x=np.asarray(x0),
            fun=float(fun(x0)),
            message="failed",
            status=2,
            nit=0,
        )

    monkeypatch.setattr(invariance.optimize, "minimize", failed)
    with pytest.raises(ValueError, match="未收敛"):
        analyze(
            invariance_data(),
            spec(
                "measurement_invariance",
                ["q1", "q2", "q3", "q4"],
                ["group"],
                factor_structure={"F": ["q1", "q2", "q3", "q4"]},
            ),
        )


def test_invariance_stops_if_joint_model_fails_after_successful_single_group_fits(
    monkeypatch,
):
    from src.analysis import invariance

    real = invariance.optimize.minimize

    def fail_joint(fun, x0, **kwargs):
        if kwargs["options"]["maxiter"] == 800:
            return SimpleNamespace(
                success=False,
                x=np.asarray(x0),
                fun=float(fun(x0)),
                message="joint forced failure",
                status=2,
                nit=0,
            )
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(invariance.optimize, "minimize", fail_joint)
    with pytest.raises(invariance.InvarianceConvergenceError, match="metric") as error:
        invariance.measurement_invariance(
            invariance_data(), {"F": ["q1", "q2", "q3", "q4"]}, "group"
        )
    records = error.value.optimization_diagnostics
    assert [record["converged"] for record in records] == [True, True, False]
    assert len(records[-1]["attempts"]) == 2


def spec(method, variables, groups=None, **options):
    return {
        "method": method,
        "variables": variables,
        "groups": groups or [],
        "options": options,
    }


def get_table(result, title):
    table = next(t for t in result["tables"] if t["title"] == title)
    return pd.DataFrame(table["rows"], columns=table["columns"])


def mechanism_data():
    rng = np.random.default_rng(712)
    x = rng.normal(size=90)
    w = rng.normal(size=90)
    m = 0.5 * x + 0.2 * x * w + rng.normal(size=90)
    m2 = 0.35 * m + 0.15 * x + rng.normal(size=90)
    y = 0.25 * x + 0.55 * m2 + 0.2 * m * w + rng.normal(size=90)
    return pd.DataFrame({"x": x, "w": w, "m": m, "m2": m2, "y": y})


def test_all_advanced_catalog_entries_are_configurable():
    from src.desk.advanced_methods import catalog

    entries = catalog()
    assert {m["id"] for m in entries} == {
        "measurement_invariance",
        "serial_mediation",
        "moderated_mediation",
        "hierarchical_regression",
        "ordinal_logistic",
        "multinomial_logistic",
    }
    assert all("fields" in m and isinstance(m["fields"], list) for m in entries)
    json.dumps(entries, allow_nan=False)


def test_real_invariance_fit_has_finite_nested_models_and_solver_evidence():
    from src.desk.advanced_methods import analyze

    df = invariance_data()
    before = df.copy(deep=True)
    result = analyze(
        df,
        spec(
            "measurement_invariance",
            ["q1", "q2", "q3", "q4"],
            ["group"],
            factor_structure={"F": ["q1", "q2", "q3", "q4"]},
        ),
    )
    comparison = get_table(result, "多组模型比较")
    assert list(comparison["df"]) == [4, 7, 10]
    assert np.all(np.isfinite(comparison["χ²"].astype(float)))
    assert np.all(np.diff(comparison["χ²"].astype(float)) >= 0)
    diagnostics = result["statistics"]["optimization_diagnostics"]
    assert [d["stage"] for d in diagnostics] == [
        "configural:1",
        "configural:2",
        "metric",
        "scalar",
    ]
    assert all(d["converged"] and d["attempts"][-1]["valid"] for d in diagnostics)
    assert result["n"] == 100
    assert not result["requires_review"]
    assert "优化器收敛记录" in [t["title"] for t in result["tables"]]
    pd.testing.assert_frame_equal(df, before)
    json.dumps(result, allow_nan=False)


def test_invariance_rejects_singular_covariance_before_regularization():
    from src.desk.advanced_methods import analyze

    df = invariance_data()
    df["q2"] = df["q1"] * 2
    with pytest.raises(ValueError, match="奇异"):
        analyze(
            df,
            spec(
                "measurement_invariance",
                ["q1", "q2", "q3", "q4"],
                ["group"],
                factor_structure={"F": ["q1", "q2", "q3", "q4"]},
            ),
        )


def test_successful_second_optimizer_is_used_even_if_failed_first_has_lower_objective(
    monkeypatch,
):
    from src.analysis.invariance import _optimize_checked

    calls = []

    def fit(fun, x0, method, **kwargs):
        calls.append(method)
        x = np.asarray([0.1 if method == "BFGS" else 0.2])
        return SimpleNamespace(
            success=method != "BFGS",
            x=x,
            fun=float(fun(x)),
            status=2 if method == "BFGS" else 0,
            nit=1,
            message="test",
        )

    from src.analysis import invariance

    monkeypatch.setattr(invariance.optimize, "minimize", fit)
    evidence = []
    result = _optimize_checked(
        lambda v: float(v @ v), np.array([0.0]), "model", 5, evidence
    )
    assert result.success
    assert result.x.tolist() == [0.2]
    assert calls == ["BFGS", "L-BFGS-B"]
    assert evidence[0]["selected"] == "L-BFGS-B"


def test_solver_success_with_nonfinite_or_inconsistent_parameters_is_rejected(
    monkeypatch,
):
    from src.analysis import invariance

    def invalid(fun, x0, **kwargs):
        return SimpleNamespace(
            success=True,
            x=np.full_like(x0, np.nan),
            fun=0.0,
            status=0,
            nit=1,
            message="invalid success",
        )

    monkeypatch.setattr(invariance.optimize, "minimize", invalid)
    with pytest.raises(ValueError, match="未收敛"):
        invariance.measurement_invariance(
            invariance_data(), {"F": ["q1", "q2", "q3", "q4"]}, "group"
        )


def test_hierarchical_regression_compares_models_on_same_actual_complete_sample():
    from src.desk.advanced_methods import analyze

    df = mechanism_data()
    df.loc[0, "m"] = np.nan
    out = analyze(
        df, spec("hierarchical_regression", ["y", "x", "m"], blocks=[["x"], ["m"]])
    )
    comparison = get_table(out, "分层检验")
    clean = df[["y", "x", "m"]].dropna()
    y = clean.y.to_numpy()
    x = np.column_stack([np.ones(len(clean)), clean.x, clean.m])
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    expected = 1 - residual @ residual / np.sum((y - y.mean()) ** 2)
    assert out["n"] == 89
    assert list(comparison["N"]) == [89, 89]
    assert float(comparison.iloc[-1]["R²"]) == pytest.approx(expected, rel=1e-10)
    assert out["preprocessing"]["rows_removed"] == 1
    assert "diagnostics" not in out


@pytest.mark.parametrize(
    "method,variables,options",
    [
        ("serial_mediation", ["x", "m", "m2", "y"], {}),
        ("moderated_mediation", ["x", "m", "w", "y"], {"process_model": "model7"}),
        ("moderated_mediation", ["x", "m", "w", "y"], {"process_model": "model14"}),
    ],
)
def test_actual_bootstrap_mechanisms_report_estimated_intervals(
    method, variables, options
):
    from src.desk.advanced_methods import analyze

    out = analyze(
        mechanism_data(),
        spec(
            method,
            variables,
            n_bootstrap=100,
            seed=0,
            bootstrap_method="percentile",
            **options,
        ),
    )
    assert out["n"] == 90
    assert out["settings"]["bootstrap_seed"] == 0
    assert out["settings"]["n_bootstrap"] == 100
    assert out["settings"]["bootstrap_method"] == "percentile"
    titles = [t["title"] for t in out["tables"]]
    assert "重抽样区间" in titles
    if method == "moderated_mediation":
        assert "有调节中介指数" in titles
    json.dumps(out, allow_nan=False)


def test_serial_indirect_product_matches_independent_standardized_ols():
    from src.desk.advanced_methods import analyze

    df = mechanism_data()[["x", "m", "m2", "y"]]
    z = (df - df.mean()) / df.std(ddof=1)
    a1 = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z.x]), z.m, rcond=None)[0][1]
    d21 = np.linalg.lstsq(
        np.column_stack([np.ones(len(z)), z.x, z.m]), z.m2, rcond=None
    )[0][2]
    b2 = np.linalg.lstsq(
        np.column_stack([np.ones(len(z)), z.x, z.m, z.m2]), z.y, rcond=None
    )[0][3]
    out = analyze(df, spec("serial_mediation", list(df), n_bootstrap=100, seed=0))
    intervals = get_table(out, "重抽样区间")
    chain = intervals.loc[intervals["效应"].str.contains("链式")].iloc[0]
    assert float(chain["β"]) == pytest.approx(a1 * d21 * b2, rel=1e-10)
    assert int(chain["Bootstrap n"]) == 100
    assert np.isfinite([float(chain["CI下限"]), float(chain["CI上限"])]).all()


def categorical_data():
    rng = np.random.default_rng(499)
    x = rng.normal(size=130)
    latent = 0.5 * x + rng.logistic(size=130)
    outcome = np.where(latent < -0.7, "低", np.where(latent < 0.6, "中", "高"))
    return pd.DataFrame({"outcome": outcome, "x": x})


@pytest.mark.parametrize(
    "method,options",
    [
        ("ordinal_logistic", {"category_order": ["低", "中", "高"]}),
        ("multinomial_logistic", {"reference_category": "中"}),
    ],
)
def test_categorical_models_preserve_labels_and_only_return_aggregates(method, options):
    from src.desk.advanced_methods import analyze

    df = categorical_data()
    df["private_id"] = [f"person-{i}" for i in range(130)]
    out = analyze(df, spec(method, ["outcome", "x"], confidence=0.9, **options))
    assert out["n"] == 130
    assert "90%" in out["summary"]
    labels = get_table(out, "结局类别")
    assert set(labels["类别"]) == {"低", "中", "高"}
    assert int(pd.to_numeric(labels["样本数"]).sum()) == 130
    assert "person-" not in json.dumps(out, ensure_ascii=False, allow_nan=False)
    if method == "multinomial_logistic":
        assert "参照类别为 中" in out["summary"]


@pytest.mark.parametrize(
    "settings,match",
    [
        (
            spec(
                "hierarchical_regression", ["y", "x", "m"], blocks=[["x"], ["x", "m"]]
            ),
            "每个变量",
        ),
        (spec("serial_mediation", ["x", "m", "m2", "y"], n_bootstrap=2), "100"),
        (
            spec("moderated_mediation", ["x", "m", "w", "y"], process_model="model99"),
            "模型编号",
        ),
        (spec("ordinal_logistic", ["y", "x"], category_order=[]), "类别"),
        (
            spec(
                "hierarchical_regression",
                ["y", "x", "m"],
                blocks=[["x"], ["m"]],
                confidence=0.9,
            ),
            "95%",
        ),
        (
            spec(
                "serial_mediation",
                ["x", "m", "m2", "y"],
                missing_strategy="mean_imputation",
            ),
            "完整观测",
        ),
    ],
)
def test_invalid_advanced_configuration_has_explicit_failure(settings, match):
    from src.desk.advanced_methods import analyze

    with pytest.raises(ValueError, match=match):
        analyze(mechanism_data(), settings)
