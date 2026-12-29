import numpy as np
import pandas as pd
import pytest

from src.analysis import factor_analysis as efa


def fixed_frame(eigenvalues):
    # Hadamard basis gives a unit-diagonal matrix with the requested eigenvalues.
    h = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]], dtype=float) / 2
    q, _ = np.linalg.qr(np.eye(120,4)-1/120)
    x = np.sqrt(119) * q @ np.diag(np.sqrt(eigenvalues)) @ h.T
    return pd.DataFrame(x, columns=list("abcd"))


def isolate_fits(monkeypatch):
    # The legacy implementation fits before reading the original correlation
    # spectrum. Bypass that optimizer in this probe, leaving the ranking intact.
    from factor_analyzer import FactorAnalyzer
    calls = []
    def fit(self, x):
        calls.append(x.shape)
        self.original = np.linalg.eigvalsh(np.corrcoef(np.asarray(x).T))[::-1]
        return self
    monkeypatch.setattr(FactorAnalyzer, "fit", fit)
    monkeypatch.setattr(FactorAnalyzer, "get_eigenvalues", lambda self: (self.original, None))
    return calls


def test_real_crossing_and_no_wasted_fits(monkeypatch):
    calls = isolate_fits(monkeypatch)
    x = fixed_frame([1.7, .99, .97, .34])
    assert efa._parallel_analysis(x, 4, seed=42) == 1
    assert not calls


def test_global_stream_is_unchanged(monkeypatch):
    isolate_fits(monkeypatch)
    state = np.random.get_state()
    try:
        expected = np.random.RandomState()
        expected.set_state(state)
        efa._parallel_analysis(fixed_frame([1.9, .9, .7, .5]), 4, seed=79)
        np.testing.assert_array_equal(np.random.uniform(size=5), expected.uniform(size=5))
    finally:
        np.random.set_state(state)


def test_identity_does_not_force_an_automatic_factor():
    df = fixed_frame([1.,1.,1.,1.])
    assert efa._parallel_analysis(df, 4) == 0
    with pytest.raises(ValueError, match="平行分析"):
        efa.exploratory_factor_analysis(df, list(df))


@pytest.mark.parametrize("values, expected", [
    ([1.4, 1.1, 1., .5], 1),
    ([1.2, 1.15, .95, .7], 0),
    ([1.4, 1.2, .9, .5], 2),
])
def test_stop_at_first_not_above(values, expected):
    assert efa._retained_prefix(np.array(values), np.array([1.2, 1.1, .95, .75])) == expected


def test_failed_random_spectrum_is_not_replaced_by_ones(monkeypatch):
    actual = np.linalg.eigvalsh
    calls = 0
    def broken(a, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise np.linalg.LinAlgError("no convergence")
        return actual(a,*args,**kwargs)
    monkeypatch.setattr(np.linalg, "eigvalsh", broken)
    with pytest.raises(ValueError, match="平行分析"):
        efa._parallel_analysis(fixed_frame([1.7, .99, .97, .34]), 4)


def test_manual_count_does_not_use_random_reference(monkeypatch):
    df = fixed_frame([1.7, .99, .97, .34])
    monkeypatch.setattr(efa, "_parallel_analysis", lambda *a, **k: pytest.fail("unneeded simulation"))
    result = efa.exploratory_factor_analysis(df, list(df), n_factors=2)
    assert result.n_factors == 2


def test_unusable_data_rejected_before_simulation():
    with pytest.raises(ValueError, match="常数列"):
        efa._parallel_analysis(pd.DataFrame(np.ones((120, 4))), 4)
    with pytest.raises(ValueError, match="特征值"):
        efa._retained_prefix(np.array([1.8, np.nan]), np.array([1.1, .9]))
