import math
from numbers import Integral

from scipy.stats import f, ncf


def solve_oneway(effect, groups, target, alpha):
    """Return (total, per_group, power) for balanced independent groups."""
    if not isinstance(groups, Integral) or groups < 2:
        raise ValueError("Expected at least two independent groups")
    if not math.isfinite(effect) or effect < 0:
        raise ValueError("Expected a finite nonnegative effect")
    if not 0 < target < 1 or not 0 < alpha < 1:
        raise ValueError("Expected target and alpha in (0, 1)")
    k = int(groups)

    def evaluate(n):
        total = k * n
        df1, df2 = k - 1, total - k
        nc = total * effect * effect
        if not math.isfinite(nc):
            raise ArithmeticError("Invalid noncentrality")
        p = alpha if nc == 0 else float(ncf.sf(f.isf(alpha, df1, df2), df1, df2, nc))
        if not 0 <= p <= 1:
            raise ArithmeticError("Invalid F probability")
        return total, n, p

    # Only probe as far as needed, avoiding unstable far-tail evaluations.
    low = high = 2
    while evaluate(high)[2] < target:
        if high == 2000:
            raise OverflowError("More than 2000 observations per group")
        low, high = high + 1, min(2000, high * 2)
    while low < high:
        mid = (low + high) // 2
        if evaluate(mid)[2] < target:
            low = mid + 1
        else:
            high = mid
    return evaluate(low)
