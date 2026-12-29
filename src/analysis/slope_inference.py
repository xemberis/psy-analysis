"""Pointwise Student-t limits for a linear contrast u + v*z."""
from numbers import Real
import math

import numpy as np
from scipy.stats import t


def critical_t(confidence, df):
    if (not isinstance(confidence, Real) or isinstance(confidence, bool)
            or not 0 < confidence < 1 or not math.isfinite(df) or df <= 0):
        raise ValueError("A valid interval and positive residual degrees of freedom are required")
    critical = float(t.isf((1. - confidence) / 2., df))
    if not 0 < critical < math.inf:
        raise ValueError("Invalid Student-t critical value")
    return critical


def _parameters(coefficients, covariance):
    b = np.asarray(coefficients, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if (b.shape != (2,) or cov.shape != (2, 2) or not np.isfinite(b).all()
            or not np.isfinite(cov).all() or not np.allclose(cov, cov.T, rtol=1e-10, atol=0.)):
        raise ValueError("Invalid two-parameter contrast")
    try:
        return b, np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as err:
        raise ValueError("The estimated covariance must be positive definite") from err


def pointwise(z, coefficients, covariance, critical):
    b, lower = _parameters(coefficients, covariance)
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all() or not 0 < critical < math.inf:
        raise ValueError("Invalid evaluation point or critical value")
    estimate = b[0] + z * b[1]
    # ||[1,z]L|| avoids subtracting almost equal variance components.
    se = np.hypot(lower[0, 0] + z * lower[1, 0], z * lower[1, 1])
    left, right = estimate - critical * se, estimate + critical * se
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.all(se > 0)):
        raise ValueError("The requested contrast is outside the numerical range")
    return estimate, se, left, right


def crossings(coefficients, covariance, critical):
    """Finite real zeros of the squared t comparison, in standardized coordinates."""
    b, _ = _parameters(coefficients, covariance)
    if not 0 < critical < math.inf:
        raise ValueError("Invalid critical value")
    cov = np.asarray(covariance, dtype=np.longdouble)
    u, v = b.astype(np.longdouble)
    t2 = np.longdouble(critical) ** 2
    A, B, C = v*v - t2*cov[1, 1], 2*(u*v - t2*cov[0, 1]), u*u - t2*cov[0, 0]
    scale = max(abs(A), abs(B), abs(C))
    if scale == 0:
        return []
    A, B, C = A / scale, B / scale, C / scale
    if A == 0:
        roots = [-C / B] if B != 0 else []
    else:
        disc = B*B - 4*A*C
        tol = 16*np.finfo(np.longdouble).eps * (B*B + abs(4*A*C))
        if disc < -tol:
            return []
        if abs(disc) <= tol:
            roots = [-B / (2*A)]
        else:
            q = -(B + np.copysign(np.sqrt(disc), B)) / 2
            roots = [q/A, C/q]
    return sorted({float(root) for root in roots if abs(root) <= np.finfo(float).max})
