"""Numerical utilities for continuous latent-variable models."""
from math import isfinite, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2


def fit_measures(x, df, n, base_x, base_df, level=.90):
    """Bounded Bentler CFI, non-normed TLI and N-1 scaled RMSEA."""
    if not (0 < level < 1 and df > 0 and n > 1 and isfinite(x) and x >= 0):
        return {}
    scale = (n - 1) * df
    delta = max(0., x - df)
    indices = {"RMSEA": sqrt(delta / scale)}
    if base_df > 0 and isfinite(base_x) and base_x >= 0:
        bound = max(delta, base_x - base_df)
        indices["CFI"] = 1 - delta / bound if bound else 1.
        if base_x != base_df:
            indices["TLI"] = 1 - (x - df) * base_df / (df * (base_x - base_df))

    def limit(p):
        def error(lam):
            return ncx2.cdf(x, df, lam) - p
        if error(0.) <= 0:
            return 0.
        right = max(1., x) + 12 * sqrt(x + df)
        for _ in range(30):
            if error(right) <= 0:
                return sqrt(brentq(error, 0., right) / scale)
            right *= 2
        raise ArithmeticError("Noncentrality bound not found")

    tail = (1 - level) / 2
    try:
        low, high = limit(1 - tail), limit(tail)
    except (ArithmeticError, ValueError, RuntimeError):
        return indices
    if isfinite(low) and isfinite(high) and low <= high:
        indices.update(low=low, high=high)
    return indices


def estimate(model, frame, objective="MLW"):
    """Reject solver failures even if parameter matrices are populated."""
    opts = {"ftol": 1e-12, "maxiter": 2000}
    fit = model.fit(frame, obj=objective, options=opts)
    if not fit.success or not isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise ArithmeticError("Fit did not converge")
    return fit


def path_products(model, paths):
    """Compute raw two-edge effects using the actual order of the latent variables."""
    rows, cols = model.names_beta
    def weight(target, source):
        return float(model.mx_beta[rows.index(target), cols.index(source)])
    return [weight(m, x) * weight(y, m) for x, m, y in paths]


def percentile_summary(values, level):
    if not 0 < level < 1:
        raise ValueError("Invalid confidence level")
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Not enough finite draws")
    p = (1 - level) / 2
    low, high = np.quantile(values, [p, 1 - p])
    return float(np.std(values, ddof=1)), float(low), float(high), bool(low > 0 or high < 0)
