"""用合成评分核验信度不可估计状态和区间。"""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from src.analysis.reliability import (
    ReliabilityResult, cohens_kappa, composite_reliability, fleiss_kappa,
    intraclass_correlation, mcdonald_omega, split_half_reliability, test_retest_reliability as retest,
)
from src.analysis.result_card import build_card_from_output
from src.output.apa_tables import reliability_table
from src.output.interpretation import generate_interpretation
from src.ui import renderers


def _text(result):
    return generate_interpretation({"test_type": result.test_type, "result": result})


def _scores():
    rng = np.random.default_rng(300)
    return pd.DataFrame(rng.normal(size=(100, 4)) + rng.normal(size=(100, 1)), columns=list("abcd"))


@pytest.mark.parametrize("index", [pd.Index(np.repeat(np.arange(50), 2)),
                                   pd.Index(np.arange(100), name="participant")])
def test_icc_uses_independent_rows_regardless_of_index(index):
    frame = _scores()
    expected = intraclass_correlation(frame, list(frame))
    frame.index = index
    original = frame.copy()
    actual = intraclass_correlation(frame, list(frame))
    assert actual == expected and actual.n_cases == 100
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("n_bootstrap", [0, 1, 20])
def test_omega_card_reads_actual_coefficient_without_alpha_comparison(n_bootstrap):
    frame = _scores()
    result = mcdonald_omega(frame, list(frame), n_bootstrap=n_bootstrap)
    card = build_card_from_output({"test_type": result.test_type, "result": result})
    assert f"ω = {result.omega_value:.3f}" in card.apa_text
    assert "Cronbach" not in card.apa_text
    assert card.effect_sizes[0]["value"] == result.omega_value
    if n_bootstrap < 2:
        assert result.ci_lower is result.ci_upper is None
        assert "95% CI" not in _text(result) and "95% CI" not in card.to_markdown()
        assert reliability_table(result).rows[0]["95% CI"] == "-"
    else:
        assert result.has_interval and result.ci_lower < result.ci_upper
        assert card.effect_sizes[0]["ci_low"] == result.ci_lower
        assert card.effect_sizes[0]["ci_high"] == result.ci_upper


def _render(result, monkeypatch):
    view = Mock()
    view.columns.side_effect = lambda n: [view] * n
    monkeypatch.setattr(renderers, "st", view)
    renderers._render_reliability(result)
    return view


def test_split_half_and_retest_exclude_nonfinite_measurements():
    frame = pd.DataFrame({c: np.arange(12, dtype=float) for c in "abcd"})
    frame.loc[0, "d"] = np.inf
    frame.loc[1, "a"] = -np.inf
    for result in [split_half_reliability(frame, list(frame)), retest(frame, "a", "d")]:
        assert result.n_cases == 10 and result.alpha == 1 and result.has_interval
        assert "nan" not in _text(result)


def test_constant_retest_is_not_low_reliability():
    with pytest.raises(ValueError, match="没有变异"):
        retest(pd.DataFrame({"a": range(12), "b": 0}), "a", "b")


@pytest.mark.parametrize("method", ["split_half", "test_retest"])
def test_undefined_historical_estimate_is_not_graded(method, monkeypatch):
    result = ReliabilityResult(method, np.nan, np.nan, np.nan, 4, 10, warning="不可接受")
    text = _text(result)
    assert "无法估计" in text and "不可接受" not in text and "nan" not in text
    view = _render(result, monkeypatch)
    view.warning.assert_called_once()
    view.metric.assert_not_called()


def test_negative_cohen_kappa_has_asymptotic_interval(monkeypatch):
    data = pd.DataFrame({"x": [0]*5 + [1]*5, "y": [0]*2 + [1]*3 + [0]*3 + [1]*2})
    result = cohens_kappa(data, "x", "y")
    assert (result.alpha, result.ci_lower, result.ci_upper) == (-.2, -.807, .407)
    assert "渐近" in _text(result) and "[-0.807, 0.407]" in _text(result)
    assert _render(result, monkeypatch).metric.call_count == 4


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_preserves_original_category_order_and_weights(weights):
    x = ["a", "c", "b", "c", "b", "a"] * 5
    y = ["a", "b", "b", "c", "c", "b"] * 5
    result = cohens_kappa(pd.DataFrame({"x": x, "y": y}), "x", "y", weights)
    assert result.alpha == round(cohen_kappa_score(x, y, weights=weights), 3)
    assert result.ci_lower < result.alpha < result.ci_upper


def test_constant_ratings_do_not_produce_kappa():
    data = pd.DataFrame(np.ones((12, 3)), columns=list("abc"))
    with pytest.raises(ValueError, match="一个类别"):
        cohens_kappa(data, "a", "b")
    with pytest.raises(ValueError, match="一个类别"):
        fleiss_kappa(data, list(data))


def test_unavailable_intervals_are_omitted_in_text_and_metrics(monkeypatch):
    rng = np.random.default_rng(300)
    items = pd.DataFrame(rng.normal(size=(100, 4)) + rng.normal(size=(100, 1)), columns=list("abcd"))
    cr = composite_reliability(items, {"F": list(items)})
    assert "各因子 CR 均值" in _text(cr)
    data = pd.DataFrame({"a": [0, 1]*5, "b": [1, 0]*5, "c": [0, 1]*5})
    fleiss = fleiss_kappa(data, list(data))
    assert fleiss.alpha == -.333
    perfect = cohens_kappa(data, "a", "c")
    assert perfect.alpha == 1
    for result in (cr, fleiss, perfect):
        assert result.ci_lower is result.ci_upper is None
        assert "未估计置信区间" in _text(result)
        assert _render(result, monkeypatch).metric.call_count == 2
        result.ci_lower = result.ci_upper = result.alpha
        assert "95% CI" not in _text(result)
        assert _render(result, monkeypatch).metric.call_count == 2
