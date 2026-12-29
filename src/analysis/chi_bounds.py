"""Noncentral chi-square inversion and independent Pearson effect sizes."""
from math import isfinite, sqrt
from numbers import Integral

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2


def pearson_effect(observed, expected, divisor=1):
    """Return Pearson X² and sqrt(X² / (N * divisor)) without continuity correction."""
    obs = np.asarray(observed, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)
    if (obs.shape != exp.shape or not np.isfinite(obs).all() or not np.isfinite(exp).all()
            or (obs < 0).any() or (exp <= 0).any() or divisor <= 0 or obs.sum() <= 0):
        raise ValueError("Expected positive finite frequencies, compatible shapes and positive sample size")
    with np.errstate(over="ignore", invalid="ignore"):
        statistic = float(np.sum((obs - exp)**2 / exp))
    if not isfinite(statistic):
        raise ValueError("Non-finite Pearson statistic")
    return statistic, sqrt(statistic / (float(obs.sum()) * divisor))


def effect_interval(statistic, dof, n, confidence=.95, *, dimension=None):
    """Equal-tail inversion. dimension=None for Cohen w, or min(r-1,c-1) for Cramer V."""
    if (not isfinite(statistic) or statistic < 0 or not 0 < confidence < 1
            or any(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
                   for v in (dof, n, dimension if dimension is not None else 1))):
        return None, None
    scale = float(n) * (dimension if dimension is not None else 1)
    tail = (1.0 - confidence) * .5

    def residual(nc, lower):
        # Increasing in nc on each side. Avoid subtracting a CDF close to 1.
        if lower:
            return ncx2.sf(statistic, dof, nc) - tail
        return tail - ncx2.cdf(statistic, dof, nc)

    def endpoint(lower):
        if residual(0., lower) >= 0:
            return 0.0 if lower else None
        hi = max(float(statistic), 1.0)
        for _ in range(32):
            if residual(hi, lower) >= 0:
                nc = brentq(residual, 0., hi, args=(lower,), xtol=1e-12, maxiter=150)
                estimate = sqrt(nc / scale)
                return estimate if dimension is None else min(1., estimate)
            hi *= 2
        return None

    try:
        upper = endpoint(False)
        if upper is None:
            return None, None
        lower = endpoint(True)
    except (ValueError, ArithmeticError, RuntimeError):
        return None, None
    if lower is None or not 0 <= lower <= upper:
        return None, None
    return lower, upper
