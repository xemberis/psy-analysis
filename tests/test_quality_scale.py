"""Unit invariance and JSON-safe distribution diagnostics on synthetic columns."""
import json
import warnings
from dataclasses import asdict
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.data_quality import data_quality_check


def checked(df):
    original = df.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        report = data_quality_check(df, numeric_cols=list(df), check_normality=True)
    pd.testing.assert_frame_equal(df, original)
    json.dumps(asdict(report), allow_nan=False)
    return report


@pytest.mark.parametrize("scale", [1., 1e-245, 1e220, -1e205])
def test_outlier_and_shape_are_invariant_to_unit(scale):
    values = np.array([1., 2., 3., 4., 5., 6., 7., 90.])
    report = checked(pd.DataFrame({"x": values * scale}))
    assert report.outlier_cols == ["x"]
    assert "x" not in report.zero_var_cols
    test = report.normality_checks["x"]
    oracle = stats.shapiro(values)
    assert test["statistic"] == pytest.approx(oracle.statistic, abs=5.01e-5)
    assert test["p_value"] == pytest.approx(oracle.pvalue, abs=5.01e-5)
    assert test["passed"] is False
    assert not any("nan" in msg.lower() or "inf" in msg.lower() for msg in report.warnings)
    if scale == 1.:
        assert any("[-2.50, 11.50]" in msg for msg in report.warnings)


@pytest.mark.parametrize("offset", [2**63, -(2**63), 2**53 + 10])
def test_nearby_64_bit_codes_preserve_integer_gaps(offset):
    raw = [1,2,3,4,5,6,7,90]
    dtype = "uint64" if offset >= 2**63 else "int64"
    df = pd.DataFrame({"x": pd.Series([offset + i for i in raw], dtype=dtype)})
    report = checked(df)
    assert report.zero_var_cols == ["x"]
    assert report.outlier_cols == ["x"]
    assert report.normality_checks["x"]["statistic"] == pytest.approx(stats.shapiro(raw).statistic, abs=5.01e-5)
    assert f"{Decimal(offset) + Decimal('11.5'):.2f}" in " ".join(report.warnings)


def test_nullable_boolean_does_not_block_other_columns():
    df = pd.DataFrame({"binary": pd.array([True, False, True, False, None, True], dtype="boolean"),
                       "other": [1, 2, 3, 4, 5, 100]})
    report = checked(df)
    assert report.n_complete == 5 and report.missing_cols == ["binary"]
    assert "binary" not in report.normality_checks
    assert report.outlier_cols == ["other"]
    assert report.normality_checks["other"]["passed"] is False


def test_actual_constants_and_nonfinite_cases_do_not_generate_nan_tests():
    report = checked(pd.DataFrame({"empty": [None] * 6, "flat": [1e-210] * 6,
                                   "infinite": [np.inf, -np.inf] * 3, "ok": [1, 2, 5, 8, 20, np.inf]}))
    assert report.constant_cols == ["empty"]
    assert report.zero_var_cols == ["flat"]
    assert list(report.normality_checks) == ["ok"]
    assert report.n_complete == 0 and report.missing_pct == 25


def test_tiny_but_nonzero_spread_is_still_checked():
    values = 42 + np.array([0, 1, 2, 3, 4, 5, 6, 99]) * 1e-9
    report = checked(pd.DataFrame({"x": values}))
    assert report.zero_var_cols == ["x"]
    assert "x" in report.normality_checks and "x" in report.outlier_cols


def test_symmetric_extremes_are_safe_for_boxplot_fences_and_normality():
    report = checked(pd.DataFrame({"x": [-1.7e308, -1e308, -1., 0., 1., 1e308, 1.7e308]}))
    assert report.normality_checks["x"]["statistic"] > 0
    assert report.outlier_cols == []


def test_fitted_normal_uses_corrected_ks_after_5000_rows():
    z = stats.norm.ppf((np.arange(5001) + 0.5) / 5001)
    values = z + 0.04 * z**2
    plain = stats.kstest((values - values.mean()) / values.std(ddof=1), "norm")
    assert plain.pvalue > 0.05
    record = checked(pd.DataFrame({"x": values})).normality_checks["x"]
    assert record["statistic"] == pytest.approx(plain.statistic, abs=5.01e-5)
    assert record["passed"] is False and record["p_value"] < 0.05
    assert "Lilliefors" in record["message"]


def test_corrected_ks_reports_table_bounds_for_extremes():
    z = stats.norm.ppf((np.arange(5001) + 0.5) / 5001)
    report = checked(pd.DataFrame({"straight": z, "skew": np.exp(z)}))
    assert "≥" in report.normality_checks["straight"]["message"]
    assert "≤" in report.normality_checks["skew"]["message"]
    assert report.normality_checks["straight"]["passed"] is True
    assert report.normality_checks["skew"]["passed"] is False
    uncertain = data_quality_check(pd.DataFrame({"skew": np.exp(z)}),
                                   check_normality=True, normality_alpha=.0001)
    assert uncertain.normality_checks["skew"]["passed"] is None
    assert uncertain.normality_checks["skew"]["p_bound"] == "≤"


@pytest.mark.parametrize("n,curvature", [(5001, .0317), (10000, .0225)])
def test_fitted_normal_large_n_borderline_is_not_rejected_by_extrapolation(n, curvature):
    z = stats.norm.ppf((np.arange(n) + .5) / n)
    x = z + curvature * z**2
    record = checked(pd.DataFrame({"x": x})).normality_checks["x"]
    # sqrt(n)*D ~= .900-.902, just below the simulated large-sample 5% point.
    assert record["passed"] is True
    assert .05 < record["p_value"] < .06
    assert "近似" in record["message"]
