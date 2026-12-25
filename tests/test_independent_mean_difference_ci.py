"""An unbalanced design distinguishes pooled Student and Welch intervals."""

import pandas as pd
import pytest
from scipy import stats

from src.analysis.ttest import independent_ttest


# Synthetic scores. Reference endpoints: SciPy 1.18 ttest_ind(...,
# equal_var=not welch).confidence_interval(confidence), rounded for display.
@pytest.mark.parametrize(
    "second,welch,confidence,bounds",
    [
        (range(1, 9), False, 0.95, (-0.208, 5.708)),
        (range(1, 9), False, 0.90, (0.344, 5.156)),
        (range(0, 40, 5), True, 0.95, (-20.515, 0.015)),
        (range(0, 40, 5), True, 0.90, (-18.492, -2.008)),
    ],
)
def test_interval_matches_selected_independent_test(second, welch, confidence, bounds):
    first = [5.75, 6.75, 7.75, 8.75]
    frame = pd.DataFrame({
        "score": first + list(second),
        "group": ["A"] * len(first) + ["B"] * len(second),
    })
    result = independent_ttest(frame, "score", "group", confidence=confidence)

    assert result.is_welch is welch
    expected = stats.ttest_ind(first, list(second), equal_var=not welch).confidence_interval(confidence)
    assert (result.ci_lower, result.ci_upper) == pytest.approx(expected, abs=1e-10)
    assert (round(result.ci_lower, 3), round(result.ci_upper, 3)) == bounds
    excludes_zero = result.ci_lower > 0 or result.ci_upper < 0
    assert excludes_zero == (result.p_value < 1 - confidence)
