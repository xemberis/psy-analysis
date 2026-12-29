"""Raw alpha, Feldt limits and corrected item-total diagnostics."""

from math import fsum

import numpy as np
from scipy.stats import f as f_dist


def _item_deltas(x):
    # Common units preserve differences in item variance. Normalizing
    # each item separately would silently change raw to standardized alpha.
    largest = float(np.max(np.abs(x)))
    width = x.shape[1]
    scale = 1
    while scale * width <= 2**51 and largest <= 2**51 / (width * scale):
        ticks = np.rint(x * scale)
        if np.array_equal(ticks / scale, x):
            return ticks - ticks[0], 1. / scale
        scale *= 10
    exponent = int(np.frexp(largest)[1]) - 1 if largest else 0
    unit = float(np.ldexp(1., exponent))
    relative = x / unit
    return relative - relative[0], unit


def _ss(a):
    delta = a - fsum(a) / len(a)
    return delta, fsum(delta * delta)


def _total(x):
    return np.fromiter((fsum(row) for row in x), float, len(x))


def _coefficient(k, numerator, denominator):
    if k < 2 or denominator <= 0:
        return np.nan
    value = k / (k - 1) * (1. - numerator / denominator)
    return min(1., value) if np.isfinite(value) else np.nan


def alpha_values(x, level):
    """Use the same complete observations for all leave-one-out estimates."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all() or not 0 < level < 1:
        raise ValueError("请核对题数、完整作答和置信水平。")
    n, k = x.shape
    z, unit = _item_deltas(x)
    total = _total(z)
    _, denom = _ss(total)
    if denom <= 0:
        raise ValueError("题目总分没有变异，无法估计 Cronbach's α，请核对计分。")
    centered, ss = zip(*(_ss(col) for col in z.T))
    trace = fsum(ss)
    alpha = _coefficient(k, trace, denom)
    dfs = (n - 1, (n - 1) * (k - 1))
    q = (1. - level) / 2.
    limits = 1. - (1. - alpha) * f_dist.isf([q, 1. - q], *dfs)
    if not np.isfinite([alpha, *limits]).all():
        raise ValueError("无法估计 Cronbach's α 或其置信区间，请核对题项取值。")
    rows = []
    for j, col in enumerate(z.T):
        rest = total - col
        # Recompute after cancellation instead of subtracting two almost
        # equal, already rounded sums. Constant remaining scores stay invalid.
        if np.max(np.abs(rest)) <= 1e-5 * max(np.max(np.abs(col)), np.max(np.abs(total))):
            rest = _total(np.delete(z, j, axis=1))
        u, variance = _ss(rest)
        others = fsum(ss[:j] + ss[j + 1:])
        deleted = _coefficient(k - 1, others, variance)
        citc = np.nan
        if ss[j] > 0 and variance > 0:
            v = centered[j] / np.sqrt(ss[j])
            w = u / np.sqrt(variance)
            citc = float(np.clip(fsum(v * w), -1., 1.))
            if np.array_equal(v, w) or np.array_equal(v, -w):
                citc = 1. if np.array_equal(v, w) else -1.
        with np.errstate(over="ignore"):
            sd = np.sqrt(ss[j] / (n - 1)) * unit
        rows.append((float(sd) if np.isfinite(sd) else np.nan, citc, deleted))
    return {"estimate": alpha, "limits": limits, "items": np.asarray(rows), "deltas": z,
            "well_conditioned": denom > 1e-5 * trace}
