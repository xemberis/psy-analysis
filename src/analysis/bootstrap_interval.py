"""Two-sided empirical percentile intervals, optionally with BC adjustment (not BCa)."""
import math
from numbers import Real

import numpy as np
from scipy.special import ndtr, ndtri


def interval(draws, point, confidence=.95, method="bc"):
    """Use linear empirical quantiles. For BC split ties and adjust finite endpoints."""
    values = np.asarray(draws, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("At least two finite resamples required")
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not 0 < confidence < 1 or not math.isfinite(point)):
        raise ValueError("Invalid confidence or estimate")
    tail = (1. - confidence) / 2
    if method == "bc":
        size = len(values)
        fraction = (np.count_nonzero(values < point) + .5*np.count_nonzero(values == point)) / size
        boundary = .5 / size
        z0 = ndtri(min(1.-boundary, max(boundary, fraction)))
        z = ndtri(tail)
        q = ndtr([2*z0 + z, 2*z0 - z])
    elif method == "percentile":
        q = [tail, 1.-tail]
    else:
        raise ValueError("Unknown interval method")
    lo, hi = np.quantile(values, q, method="linear")
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ArithmeticError("Invalid bootstrap limits")
    return float(lo), float(hi)


def excludes_zero(lo, hi):
    return (math.isfinite(lo) and math.isfinite(hi) and lo <= hi
            and (lo > 0. or hi < 0.))
