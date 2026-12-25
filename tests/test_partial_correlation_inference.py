"""Partial-correlation inference with a real control and complete synthetic rows."""

import numpy as np
import pandas as pd
import pingouin
import pytest
from scipy import stats

from src.analysis.correlation import partial_correlation


@pytest.mark.parametrize("p_column", ["p_val", "p-val"])
def test_controlled_pair_reports_p_and_adjusted_ci(monkeypatch, p_column):
    rng = np.random.default_rng(943)
    control = rng.normal(size=12)
    x = 0.8 * control + rng.normal(size=12)
    y = 0.8 * control + 0.45 * x + rng.normal(size=12)
    frame = pd.DataFrame({"x": x, "y": y, "control": control})
    original = pingouin.partial_corr

    def with_p_column(*args, **kwargs):
        return original(*args, **kwargs).rename(columns={"p_val": p_column, "p-val": p_column})

    monkeypatch.setattr(pingouin, "partial_corr", with_p_column)
    result = partial_correlation(frame, list(frame.columns))

    # Independent oracle: correlate the residuals from regressing each score
    # on the control, then use residual degrees of freedom for the t test.
    design = np.column_stack([np.ones(len(frame)), control])
    residuals = frame[["x", "y"]].to_numpy()
    residuals = residuals - design @ np.linalg.lstsq(design, residuals, rcond=None)[0]
    r = stats.pearsonr(residuals[:, 0], residuals[:, 1]).statistic
    dof = len(frame) - 1 - 2
    t = r * np.sqrt(dof / (1 - r**2))
    p = 2 * stats.t.sf(abs(t), dof)

    assert result.corr_matrix.loc["x", "y"] == round(r, 3)
    assert result.p_matrix.loc["x", "y"] == round(p, 4)
    assert result.n_matrix.loc["x", "y"] == 12
    assert (result.ci_low_matrix.loc["x", "y"], result.ci_high_matrix.loc["x", "y"]) == (
        0.280,
        0.932,
    )
