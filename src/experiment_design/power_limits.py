"""Power for integer designs. Parameters refer to the analysis sample."""
import math
from numbers import Integral

from scipy.stats import chi2, f, ncf, ncx2, norm


def _minimum(probability, target, start, upper):
    def evaluate(n):
        p = float(probability(n))
        if not 0 <= p <= 1:
            raise ArithmeticError("invalid probability")
        return p

    if start > upper:
        raise OverflowError(upper)
    lo = hi = start
    while evaluate(hi) < target:
        if hi == upper:
            raise OverflowError(upper)
        lo, hi = hi + 1, min(upper, hi * 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if evaluate(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo, evaluate(lo)


def solve(kind, effect, k, target, alpha, *, rho=0.5, df1=1):
    """Return (subjects or subjects per cell, achieved power)."""
    if not 0 < target < 1 or not 0 < alpha < 1 or not math.isfinite(effect):
        raise ValueError("invalid inputs")
    if not isinstance(k, Integral) or isinstance(k, bool) or k < 1:
        raise ValueError("invalid count")
    k = int(k)
    if kind == "correlation":
        if not -1 < effect < 1:
            raise ValueError("invalid correlation")
        z, c = math.atanh(abs(effect)), norm.isf(alpha / 2)

        def fisher(n):
            mu = z * math.sqrt(n - 3)
            return norm.sf(c - mu) + norm.cdf(-c - mu)

        return _minimum(fisher, target, 5, 3000)

    if effect <= 0:
        raise ValueError("positive effect required")
    if kind == "chisq":
        c = chi2.isf(alpha, k)
        return _minimum(lambda n: ncx2.sf(c, k, n * effect**2), target, k + 2, 5000)

    if kind == "repeated":
        if k < 2 or not -1 / (k - 1) < rho < 1:
            raise ValueError("invalid compound symmetry")
        df1 = k - 1
        scale = k * effect**2 / (1 - rho)
        start, upper = 2, 2000
    elif kind == "factorial":
        if not isinstance(df1, Integral) or not 1 <= df1 < k:
            raise ValueError("invalid interaction")
        scale = k * effect**2
        start, upper = 2, 2000
    elif kind == "regression":
        df1 = k
        scale = effect
        # Match fixed-N power: the residual degrees of freedom must be positive.
        start, upper = k + 2, 5000
    else:
        raise ValueError("unsupported design")

    def power(n):
        if kind == "regression":
            df2 = n - k - 1
        else:
            df2 = (n - 1) * (k - 1 if kind == "repeated" else k)
        nc = n * scale
        if not math.isfinite(nc):
            raise ArithmeticError("invalid noncentrality")
        return ncf.sf(f.isf(alpha, df1, df2), df1, df2, nc)

    return _minimum(power, target, start, upper)
