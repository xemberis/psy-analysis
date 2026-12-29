"""Small, stand-alone numerical routines for two-sided correlation inference."""
from numbers import Real

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def check_confidence(level):
    if not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("置信水平必须在 0 到 1 之间。")
    return float(level)


def fisher_limits(r, n, confidence=.95):
    """For partial r, n is the number of complete rows minus controls."""
    level = check_confidence(confidence)
    if not np.isfinite(r) or abs(r) > 1 or not np.isfinite(n) or n < 4:
        return None, None
    if abs(r) == 1:
        return float(r), float(r)
    delta = stats.norm.isf((1 - level) / 2) / np.sqrt(n - 3)
    center = np.arctanh(r)
    return float(np.tanh(center - delta)), float(np.tanh(center + delta))


def holm_pairs(raw):
    """Correct each estimable off-diagonal pair once, then mirror."""
    adj = np.array(raw, dtype=float, copy=True)
    i, j = np.triu_indices(len(adj), 1)
    valid = np.isfinite(adj[i, j])
    i, j = i[valid], j[valid]
    if len(i):
        adj[i, j] = multipletests(adj[i, j], method="holm")[1]
        adj[j, i] = adj[i, j]
    return adj


def binary_order(levels):
    """Give 0/1 their usual meaning and use a row-order independent contrast."""
    if len(levels) != 2:
        raise ValueError("需要两个有效组别。")
    try:
        return tuple(sorted(levels))
    except TypeError:
        return tuple(sorted(levels, key=lambda x: (type(x).__name__, str(x))))


def standardized_scores(scores):
    """Remove offsets before centering and changing units, preserving constants."""
    values = np.asarray(scores, dtype=float)
    shifted = values - values[0]
    centered = shifted - shifted.mean(axis=0)
    largest = np.abs(centered).max(axis=0)
    centered /= np.where(largest > 0, largest, 1)
    scale = np.linalg.norm(centered, axis=0)
    return centered / np.where(scale > 0, scale, 1)


def residual_pair(values, i, j):
    """Residual correlation and t test for centered, scaled columns."""
    if len(values) <= values.shape[1]:
        return np.nan, np.nan
    controls = np.delete(values, [i, j], axis=1)
    targets = values[:, [i, j]]
    coefficients, _, rank, _ = np.linalg.lstsq(controls, targets, rcond=None)
    if rank < controls.shape[1]:
        return np.nan, np.nan
    residuals = targets - controls @ coefficients
    tolerance = np.finfo(float).eps * max(values.shape) * np.linalg.norm(values)
    if (np.linalg.norm(residuals, axis=0) <= tolerance).any():
        return np.nan, np.nan
    r = stats.pearsonr(*residuals.T).statistic
    if abs(r) == 1:
        return r, 0.0
    df = len(values) - rank - 2
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(df / ((1 - r) * (1 + r))), df)
