"""Real rotations should reproduce the same diagonal of the common covariance."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import factor_analysis as efa
from src.output.interpretation import _interpret_efa


def sample():
    rng = np.random.default_rng(64)
    u, v = rng.normal(size=(2, 160))
    v = .56*u + np.sqrt(1 - .56**2)*v
    block = np.array([u, .9*u, .9*u+.26*v, .8*u+.45*v, v, .94*v, .91*v, .35*u+.7*v]).T
    return pd.DataFrame(block + rng.normal(size=block.shape)*.53, columns=list("abcdefgh"))


@pytest.mark.parametrize("rotation", [None, "varimax", "promax", "oblimin"])
def test_common_covariance_is_rotation_invariant(rotation):
    from factor_analyzer import FactorAnalyzer
    data = sample()
    result = efa.exploratory_factor_analysis(data, list(data), 2, rotation=rotation)
    unrotated = FactorAnalyzer(n_factors=2, rotation=None, method="minres").fit(data)
    expected = np.diag(unrotated.loadings_ @ unrotated.loadings_.T)
    actual = result.communalities["共同度"].to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    table = result.variance_explained
    total = table.iloc[-1]
    assert total["累计比例"] == pytest.approx(expected.mean(), abs=1e-9)
    assert total["解释方差比例"] == pytest.approx(total["累计比例"])
    assert total["SS载荷"] == pytest.approx(expected.sum())
    assert table.iloc[-2]["累计比例"] == total["累计比例"]
    assert table.iloc[:-1]["解释方差比例"].sum() == pytest.approx(total["累计比例"])
    report = _interpret_efa(result)
    assert f"{expected.mean():.1%}" in report
    if rotation in ("promax", "oblimin"):
        assert "独立" in report and "斜交" in report


def test_three_factors_with_permutation_keep_pattern_and_structure_aligned():
    from factor_analyzer import FactorAnalyzer
    data = sample()
    rng = np.random.default_rng(164)
    for col in "ij":
        data[col] = data["b"] * .26 + rng.normal(size=len(data))
    data["k"] = data.i + data.j + rng.normal(size=len(data))*.4
    fit = efa.exploratory_factor_analysis(data, list(data), 3, rotation="promax")
    ref = FactorAnalyzer(n_factors=3, rotation="promax", method="minres").fit(data)
    diagonal = np.diag(ref.loadings_ @ ref.structure_.T)
    assert fit.communalities["共同度"].tolist() == pytest.approx(diagonal)
    assert fit.variance_explained.iloc[:-1]["SS载荷"].to_numpy() == pytest.approx(
        np.diag(ref.structure_.T @ ref.loadings_)
    )


def test_small_crossing_is_classified_before_display_rounding(monkeypatch):
    from factor_analyzer import FactorAnalyzer
    orig = FactorAnalyzer.fit
    def chosen(model, *args, **kwargs):
        orig(model, *args, **kwargs)
        model.loadings_[:3] = [[.40002, .40001], [.39999, .2], [np.sqrt(.29999), 0]]
        return model
    monkeypatch.setattr(FactorAnalyzer, "fit", chosen)
    data = sample()
    result = efa.exploratory_factor_analysis(data, list(data), 2)
    assert "「a」" in result.cross_loading_warning and "「b」" in result.cross_loading_warning
    assert "c" in result.communality_warning
    assert result.loadings.iloc[0, 0] > .4


def test_damaged_oblique_rotation_cannot_silently_become_orthogonal(monkeypatch):
    from factor_analyzer import FactorAnalyzer
    original = FactorAnalyzer.fit
    def damaged(model, *args, **kwargs):
        original(model, *args, **kwargs)
        model.structure_ = None
        return model
    monkeypatch.setattr(FactorAnalyzer, "fit", damaged)
    data = sample()
    with pytest.raises(ValueError, match="结构矩阵"):
        efa.exploratory_factor_analysis(data, list(data), 2, rotation="promax")
