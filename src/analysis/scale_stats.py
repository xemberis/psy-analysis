"""Numerical estimators for complete, finite, real-valued item matrices."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import f as f_dist, norm


def tail_area(level):
    if isinstance(level, (bool, np.bool_)) or not np.isscalar(level):
        raise ValueError("confidence_level must be between 0 and 1")
    if not 0 < float(level) < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    return (1.0 - float(level)) * 0.5


def alpha_feldt(values, level):
    n, k = values.shape
    q = tail_area(level)
    total = np.var(np.sum(values, axis=1), ddof=1)
    if not np.isfinite(total) or total <= 0 or k < 2:
        raise ValueError("non-positive total variance or insufficient items")
    a = k / (k - 1) * (1 - np.var(values, axis=0, ddof=1).sum() / total)
    a = min(1.0, float(a)) if np.isfinite(a) else np.nan
    df = (n - 1, (n - 1) * (k - 1))
    return a, 1 - (1 - a) * f_dist.isf(q, *df), 1 - (1 - a) * f_dist.ppf(q, *df)


def correlation_limits(r, n, level, split=False):
    q = tail_area(level)
    if n < 4 or not np.isfinite(r) or abs(r) > 1 or (split and 1 + r <= np.finfo(float).eps):
        raise ValueError("undefined correlation interval")
    if abs(r) == 1:
        return (float(r),) * 3
    margin = norm.isf(q) / np.sqrt(n - 3)
    z = np.arctanh(r) + np.array([-margin, margin])
    if split:
        return 2 * r / (1 + r), *(-np.expm1(-2 * z))
    return r, *np.tanh(z)


def omega_fit(values):
    """One-factor normal ML with bounded uniquenesses on the correlation matrix."""
    if not np.isfinite(values).all() or np.any(np.ptp(values, axis=0) == 0):
        raise ValueError("constant or invalid item")
    R = np.corrcoef(values, rowvar=False)
    k = len(R)
    if k < 3 or not np.isfinite(R).all() or np.linalg.eigvalsh(R)[0] <= k * np.finfo(float).eps:
        raise ValueError("singular correlation matrix")
    def profile(u):
        s = np.sqrt(u)
        w, v = np.linalg.eigh(R / np.outer(s, s))
        if w[0] <= 0:
            raise ValueError("non-positive eigenvalue")
        loading = v[:, -1] * s * np.sqrt(max(0.0, w[-1] - 1.0))
        loss = np.sum(w[:-1] - 1.0 - np.log(w[:-1]))
        return loss, (u + loading ** 2 - 1.0) / u ** 2, loading
    initial = (1 - 0.5 / k) / np.diag(np.linalg.inv(R))
    fit = minimize(lambda u: profile(u)[:2], initial, method="L-BFGS-B", jac=True,
                   bounds=[(0.005, 1.0)] * k, options={"ftol": 1e-13, "gtol": 1e-8, "maxls": 60})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("one-factor ML did not converge")
    loadings = profile(fit.x)[2]
    residuals = 1 - loadings ** 2
    common = loadings.sum() ** 2
    denom = common + residuals.sum()
    if np.any(residuals < 0) or not np.isfinite(denom) or denom <= 0:
        raise ValueError("invalid one-factor solution")
    return float(common / denom), bool(fit.x.min() <= 0.0050001)


def omega_limits(estimates, requested, level):
    q = tail_area(level)
    if len(estimates) < max(2, int(np.ceil(0.9 * requested))):
        return None, None
    lo, hi = np.quantile(estimates, [q, 1 - q])
    return (float(lo), float(hi)) if np.isfinite([lo, hi]).all() and lo < hi else (None, None)
