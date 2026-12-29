"""Real legacy/new estimator checks using bounded synthetic samples.

These compare the migration path against the existing fitted estimator. They
do not claim independent cross-software validation of the statistical method.
"""

import json

import numpy as np
import pandas as pd
import pytest


def latent_sample():
    rng = np.random.default_rng(498)
    x = rng.normal(size=140)
    y = 0.6 * x + rng.normal(size=140)
    return pd.DataFrame(
        {
            **{
                f"x{i}": (0.8 + 0.1 * i) * x + rng.normal(scale=0.5, size=140)
                for i in range(3)
            },
            **{
                f"y{i}": (0.8 + 0.1 * i) * y + rng.normal(scale=0.5, size=140)
                for i in range(3)
            },
        }
    )


def result_table(result, title):
    block = next(t for t in result["tables"] if t["title"] == title)
    return pd.DataFrame(block["rows"], columns=block["columns"])


@pytest.mark.parametrize("method", ["cfa", "sem"])
def test_real_cfa_sem_estimation_survives_new_aggregate_boundary(method):
    from src.analysis.runner import run_analysis
    from src.desk.engine import analyze
    from src.output.result_tables import saved_details
    from src.parser.intent_resolver import AnalysisPlan

    frame = latent_sample()
    frame.loc[0, "x0"] = np.nan
    factors = {"X": ["x0", "x1", "x2"], "Y": ["y0", "y1", "y2"]}
    paths = ["Y ~ X"]
    legacy_plan = AnalysisPlan(
        test_type=method,
        dependent_vars=list(frame),
        factor_structure=factors,
        structural_paths=paths if method == "sem" else None,
        n_bootstrap=100,
        bootstrap_seed=0,
    )
    legacy = run_analysis(frame, legacy_plan)
    fitted = legacy["result"]
    assert fitted is not None and fitted.converged is True
    if method == "cfa":
        assert fitted.is_fallback is False
    assert fitted.n_obs == 139
    assert fitted.fit_indices["DoF"] > 0
    assert np.isfinite(float(fitted.fit_indices["chi2"]))
    options = {"factor_structure": factors}
    if method == "sem":
        options.update(structural_paths=paths, n_bootstrap=100, seed=0)
    current = analyze(
        frame, {"method": method, "variables": list(frame), "options": options}
    )
    assert current["n"] == 139
    assert current["method"] == method
    # Exact table forwarding is a migration assertion. Estimation ran above.
    from src.desk.engine import _table

    for title, table in saved_details(legacy, matrices=True).items():
        expected = _table(title, table)
        actual = next(t for t in current["tables"] if t["title"] == title)
        assert actual == expected
    assert "is_fallback" not in json.dumps(current, allow_nan=False)
    if method == "sem":
        coefficients = fitted.path_coefficients
        assert len(coefficients) == 1
        assert 0.3 < float(coefficients.iloc[0]["B"]) < 1
    else:
        assert fitted.n_items == 6


def panel_sample():
    rng = np.random.default_rng(862)
    n = 150
    intercept = rng.normal(size=(n, 2))
    state = rng.normal(size=(n, 2))
    data = {}
    for time in range(3):
        data[f"x{time + 1}"], data[f"y{time + 1}"] = (intercept + state).T
        state = state @ np.array([[0.35, 0.12], [0.18, 0.4]]) + rng.normal(size=(n, 2))
    return pd.DataFrame(data)


def test_real_ri_clpm_preserves_individual_within_person_interpretation():
    from src.analysis.runner import run_analysis
    from src.desk.engine import analyze
    from src.parser.intent_resolver import AnalysisPlan

    frame = panel_sample()
    x = ["x1", "x2", "x3"]
    y = ["y1", "y2", "y3"]
    frame.loc[0, "y3"] = np.nan
    old = run_analysis(
        frame,
        AnalysisPlan(
            test_type="clpm",
            dependent_vars=y,
            independent_vars=x,
            confidence_level=0.9,
            longitudinal_waves=[{"x_waves": x, "y_waves": y, "random_intercept": True}],
        ),
    )
    result = old["result"]
    assert result is not None
    assert result.subtype == "RI-CLPM"
    assert result.n_obs == 149
    assert result.fit_indices["DoF"] == 1
    assert len(result.path_table) == 8
    current = analyze(
        frame,
        {
            "method": "clpm",
            "variables": list(frame),
            "options": {
                "x_waves": x,
                "y_waves": y,
                "random_intercept": "true",
                "confidence": 0.9,
            },
        },
    )
    assert current["n"] == 149
    assert "RI-CLPM" in current["summary"]
    paths = result_table(current, "纵向路径")
    pd.testing.assert_frame_equal(paths, result.path_table, check_dtype=False)
    assert any("个体内" in text for text in current["warnings"])
    assert "random_effects" not in json.dumps(current, allow_nan=False)
