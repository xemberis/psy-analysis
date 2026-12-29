"""Stable Pearson correlations, including the Pearson correlation of midranks."""

import numpy as np
from scipy import stats


def _remove_offset(values):
    """Normalize differences after removing a shared origin, without squaring raw units."""
    x = np.asarray(values, dtype=float)
    with np.errstate(over="ignore"):
        delta = x - x[0]
    if not np.isfinite(delta).all():
        # Finite inputs at opposite ends of the representable range.
        delta = x * .5 - x[0] * .5
    return delta / np.max(np.abs(delta))


def matrix_pair(left, right, method):
    """Inputs are paired finite measurements. Rank after selecting the pair's rows."""
    if len(left) < 3 or np.min(left) == np.max(left) or np.min(right) == np.max(right):
        return np.nan, np.nan
    if method == "spearman":
        estimate, probability = stats.spearmanr(left, right)
        if abs(estimate) > 1. - 1.e-14:
            # Treat exact equal/reversed midranks as perfect, including with ties.
            left_rank, right_rank = stats.rankdata(left), stats.rankdata(right)
            if np.array_equal(left_rank, right_rank):
                return 1., 0.
            if np.array_equal(left_rank, len(left) + 1 - right_rank):
                return -1., 0.
        return float(estimate), float(probability)
    if method != "pearson":
        raise ValueError("Expected a Pearson or Spearman correlation")
    x, y = _remove_offset(left), _remove_offset(right)
    if np.array_equal(x, y):
        return 1., 0.
    if np.array_equal(x, -y):
        return -1., 0.
    estimate, probability = stats.pearsonr(x, y)
    return float(estimate), float(probability)


def matrix_mean(values):
    """Use exact decimal ticks when the input round-trips, otherwise add centered deltas."""
    data = np.asarray(values, dtype=float)
    ordered = np.sort(data[np.isfinite(data)])
    size = len(ordered)
    if size == 0:
        return np.nan
    # Bound the absolute sum and denominator by 2**52. Both are then exact
    # binary integers. Never round a measurement to make it fit a scale.
    scale = 1
    largest = max(abs(ordered[0]), abs(ordered[-1]))
    while scale * size <= 2**52 and largest <= 2**52 / (scale * size):
        ticks = np.rint(ordered * scale)
        if np.array_equal(ticks / scale, ordered):
            return float(np.sum(ticks)) / (scale * size)
        scale *= 10
    pivot = float(ordered[size // 2])
    large = max(abs(ordered[0]), abs(ordered[-1])) >= np.finfo(float).max / (4 * size)
    scale = float(max(abs(ordered[0]), abs(ordered[-1]))) if large else 1.
    total, correction = 0., 0.
    for value in ordered.tolist():
        term = (value / scale - pivot / scale) - correction
        updated = total + term
        correction = (updated - total) - term
        total = updated
    return (pivot / scale + total / size) * scale
