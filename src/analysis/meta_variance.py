"""Restricted likelihood for a diagonal sampling covariance plus a common variance."""
import numpy as np
from scipy.optimize import brentq


def sampling_data(y, v, X=None):
    y, v = np.asarray(y, dtype=float), np.asarray(v, dtype=float)
    if (y.ndim != 1 or v.shape != y.shape or len(y) < 2 or not np.isfinite(y).all()
            or not np.isfinite(v).all() or np.any(v <= 0)):
        raise ValueError("Expected aligned finite effects and strictly positive variances")
    x = np.ones((len(y), 1)) if X is None else np.asarray(X, dtype=float)
    if (x.ndim != 2 or x.shape[0] != len(y) or not 0 < x.shape[1] < len(y)
            or not np.isfinite(x).all() or np.linalg.matrix_rank(x) != x.shape[1]):
        raise ValueError("Expected a finite full-rank design and positive residual degrees of freedom")
    return y, v, x


def estimate_variance(y, v, X=None):
    """Compare the zero boundary and interior minima of the restricted profile."""
    y, v, x = sampling_data(y, v, X)
    k, p = x.shape
    # Residualize first. A constant shift of all effects must not alter the estimate.
    q = np.linalg.qr(x, mode="reduced")[0]
    z = y - y[0] if np.all(x[:, 0] == 1) else y
    z = z - q @ (q.T @ z)
    ss = float(z @ z)
    if not np.isfinite(ss):
        raise ValueError("Residual sum of squares exceeds the numerical range")
    if ss == 0.0:
        return 0.0
    if np.all(v == v[0]):
        return max(0., ss / (k - p) - float(v[0]))

    # Work in units of the largest variance. Above the residual sum of squares
    # each orthogonal residual contrast has a nonnegative profile derivative.
    scale = max(float(v.max()), ss / (k - p))
    z = z / np.sqrt(scale)
    v = v / scale
    if v.min() <= 0:
        raise ValueError("Variance ratio exceeds the numerical range")
    stop = ss / scale
    if stop <= v.min():
        return 0.0
    intercept = p == 1 and np.all(x[:, 0] == 1)

    def profile(t):
        var = v + t
        w = 1. / var
        if intercept:
            total = w.sum()
            resid = z - w @ z / total
            hat = w / total
            logdet = np.log(total)
        else:
            root = np.sqrt(w)
            basis, r = np.linalg.qr(q * root[:, None], mode="reduced")
            zw = root * z
            resid = (zw - basis @ (basis.T @ zw)) / root
            hat = np.einsum("ij,ij->i", basis, basis)
            logdet = 2 * np.log(np.abs(np.diag(r))).sum()
        score = w @ (1. - hat) - (w * resid) @ (w * resid)
        dev = np.log(var).sum() + logdet + w @ (resid * resid)
        if not np.isfinite([score, dev]).all():
            raise ArithmeticError("Non-finite restricted likelihood")
        return float(dev), float(score)

    # A one-shot bounded minimization can miss zero or select a local minimum.
    # Search sign changes over the observed variance scales, then compare values.
    first = float(v.min()) / 32.
    if first == 0.:
        raise ArithmeticError("Variance grid underflow")
    steps = int(np.clip(np.ceil(6 * (np.log(stop)-np.log(first))), 48, 1024))
    best, prev = profile(0.)
    estimate, left = 0., 0.
    for right in np.geomspace(first, stop, steps):
        _, score = profile(right)
        if prev < 0 <= score:
            root = brentq(lambda t: profile(t)[1], left, right, xtol=max(np.nextafter(0., 1.), 1e-15 * first), rtol=1e-13)
            value, _ = profile(root)
            if value < best:
                estimate, best = root, value
        left, prev = right, score
    return float(estimate * scale)


def weighted_fit(y, v, X, method):
    """Inverse-variance GLS with known sampling variances and Wald standard errors."""
    y, v, x = sampling_data(y, v, X)
    if method == "reml":
        tau = estimate_variance(y, v, x)
    elif method == "fixed":
        tau = 0.
    elif method == "random":
        w = 1. / v
        root = np.sqrt(w)
        basis, _ = np.linalg.qr(x * root[:, None], mode="reduced")
        yw = y * root
        residual = yw - basis @ (basis.T @ yw)
        c = float(w @ (1. - np.einsum("ij,ij->i", basis, basis)))
        if c <= 0:
            raise ArithmeticError("Cannot identify the DL moment denominator")
        tau = max(0., float(residual @ residual - (len(y) - x.shape[1])) / c)
    else:
        raise ValueError("Unknown model")
    w = 1. / (v + tau)
    root = np.sqrt(w)
    basis, r = np.linalg.qr(x * root[:, None], mode="reduced")
    beta = np.linalg.solve(r, basis.T @ (root * y))
    ri = np.linalg.solve(r, np.eye(r.shape[0]))
    se = np.linalg.norm(ri, axis=1)
    return beta, se, tau
