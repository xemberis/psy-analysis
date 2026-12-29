"""Independent two-factor covariance fixture, with no random sampling error."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis import cfa, validity, runner


FACTORS = {"L": list("abc"), "R": list("def")}


def exact(rho=.8, lam=.7):
    z = np.random.default_rng(63).normal(size=(128, 6))
    orthogonal = np.linalg.qr(z - z.mean(axis=0))[0]
    cov = np.full((6, 6), lam ** 2)
    cov[3:, :3] = cov[:3, 3:] = lam ** 2 * rho
    np.fill_diagonal(cov, 1.)
    return pd.DataFrame(orthogonal @ np.linalg.cholesky(cov).T * np.sqrt(127), columns=list("abcdef"))


@pytest.mark.parametrize("rho,passed", [(.8, False), (-.8, False), (.45, True)])
def test_latent_not_sum_score(rho, passed):
    data = exact(rho)
    result = cfa.confirmatory_factor_analysis(data, FACTORS)
    assert result.converged and not result.is_fallback
    # Total-score correlation is attenuated by random measurement error.
    score_r = data[list("abc")].sum(axis=1).corr(data[list("def")].sum(axis=1))
    assert abs(score_r) < .7
    assert result.discriminant_fl_pass == passed
    assert float(result.fl_matrix.iloc[1, 1].split()[0]) == pytest.approx(rho, abs=.002)
    assert result.factor_cov.iloc[0]["因子相关"] == pytest.approx(rho, abs=.002)
    assert result.factor_cov.iloc[0]["协方差"] != pytest.approx(rho, abs=.1)
    loads = result.loadings.query("潜在变量 == 'L'")["标准载荷"].to_numpy()
    assert result.ave_per_factor["L"] == pytest.approx(np.mean(loads**2), abs=1e-14)
    assert np.max(abs(loads - np.round(loads, 3))) > 1e-8


def test_missing_standardization_cannot_be_replaced_with_raw_estimates(monkeypatch):
    original = cfa.semopy.Model.inspect

    def plain(model, *args, **kw):
        out = original(model, *args, **kw)
        return out.drop(columns=["Est. Std"], errors="ignore") if isinstance(out, pd.DataFrame) else out

    monkeypatch.setattr(cfa.semopy.Model, "inspect", plain)
    fit = cfa.confirmatory_factor_analysis(exact(), FACTORS)
    assert fit.converged and not fit.is_fallback
    assert fit.loadings is None and not fit.ave_per_factor and fit.fl_matrix is None
    assert any("标准化" in w for w in fit.warnings)


def test_lost_covariance_does_not_turn_into_pass(monkeypatch):
    original = cfa.semopy.Model.inspect

    def missing(model, *args, **kw):
        out = original(model, *args, **kw)
        if isinstance(out, pd.DataFrame) and "op" in out:
            return out.loc[~((out.op=="~~") & (out.lval!=out.rval))]
        return out

    monkeypatch.setattr(cfa.semopy.Model, "inspect", missing)
    fit = cfa.confirmatory_factor_analysis(exact(), FACTORS)
    assert fit.ave_per_factor and fit.htmt_matrix is not None
    assert fit.fl_matrix is None and fit.discriminant_fl_pass is None
    assert any("因子相关" in w for w in fit.warnings)


def test_ave_threshold_uses_unrounded_loadings():
    result = validity.average_variance_extracted(pd.DataFrame({
        "factor": ["X"]*3, "item": list("abc"), "loading": [np.sqrt(.49996)]*3,
    }))
    assert result.main_value == pytest.approx(.49996, abs=1e-12)
    assert result.warning and result.detail.iloc[0]["评估"] == "不达标"
    assert result.detail.iloc[0]["√AVE"] == pytest.approx(np.sqrt(.49996), abs=1e-12)


@pytest.mark.parametrize("bad", [None, "bad", 1.2, -1.05, np.inf, True, 1j])
def test_invalid_items_are_not_silently_discarded_or_squared(bad):
    with pytest.raises(ValueError):
        validity.average_variance_extracted(pd.DataFrame({
            "factor": ["X"]*3, "item": list("abc"), "loading": [.9,.9,bad],
        }))


@pytest.mark.parametrize("route", [runner._run_ave, runner._run_discriminant_fl])
def test_cannot_promote_exploratory_or_nonconverged_results(monkeypatch, route):
    for fallback, converged in ((True, None), (False, False)):
        result = cfa.CFAResult(is_fallback=fallback, converged=converged,
                               loadings=pd.DataFrame({"L":[.6]*6, "R":[.6]*6}, index=list("abcdef")),
                               fl_matrix=pd.DataFrame({"x":[1]}), discriminant_fl_pass=True)
        monkeypatch.setattr(cfa, "confirmatory_factor_analysis", lambda *a: result)
        out = {"errors": []}
        route(exact(), SimpleNamespace(factor_structure=FACTORS), out)
        assert out["errors"] and not out.get("result")


def test_real_analysis_entry_uses_signed_latent_correlation():
    out = {"errors": []}
    runner._run_discriminant_fl(exact(-.8), SimpleNamespace(factor_structure=FACTORS), out)
    assert not out["errors"] and out["result"].fornell_larcker_pass == False
    assert "绝对值" in out["result"].interpretation
    assert "⚠" in out["result"].detail.iloc[1, 1]


def test_factor_pairs_must_be_complete_once_each():
    pairs = pd.DataFrame({"因子1": ["C", "A", "B"], "因子2": ["B", "C", "A"],
                          "因子相关": [.21, -.63, .28]})
    order = ["B", "A", "C"]
    assert cfa._latent_correlations(pairs, order).to_numpy() == pytest.approx(
        np.array([[1., .28, .21], [.28, 1., -.63], [.21, -.63, 1.]])
    )
    for bad in (pairs.iloc[:2], pd.concat([pairs, pairs.iloc[[0]]])):
        with pytest.raises(ValueError, match="相关"):
            cfa._latent_correlations(bad, order)


def test_cross_loading_does_not_use_simple_structure_formula():
    groups = {"L": list("abc"), "R": list("cdef")}
    fit = cfa.CFAResult(converged=True, loadings=pd.DataFrame({
        "潜在变量": list("LLLRRRR"), "观测变量": list("abccdef"), "标准载荷": [.7]*7,
    }))
    cfa._attach_validity_metrics(fit, exact(), groups)
    assert fit.ave_per_factor is None and fit.fl_matrix is None
    assert any("交叉载荷" in w for w in fit.warnings)
