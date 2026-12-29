import math
from fractions import Fraction

from scipy.stats import f, ncf


def solve_t(d: float, target: float, alpha: float, paired: bool = False,
            ratio: float = 1.0) -> tuple[int, int, float]:
    """Return the first feasible (n1, n2, power) for a two-sided t test."""
    if not all(map(math.isfinite, (d, target, alpha))) or not 0 < alpha < 1 or not 0 < target < 1:
        raise ValueError("效应量须为有限数，显著性水平和目标效力须在 0 与 1 之间")
    if not paired and (not math.isfinite(ratio) or ratio <= 0):
        raise ValueError("分组比须为有限正数")
    # Round n2 upward once, using the decimal ratio entered by the user.
    r = Fraction(0) if paired else Fraction(str(ratio))
    cap = 2000 if paired else 4000
    limit = cap // (1 + r)
    first = 2 if paired else max(2, 1 // r + 1)

    def evaluate(a):
        b = math.ceil(a * r)
        df = a - 1 if paired else a + b - 2
        weight = a if paired else a * b / (a + b)
        # The square of a noncentral t is a noncentral F with numerator df=1.
        nc = d * d * weight
        if not math.isfinite(nc):
            raise ValueError("非中心参数超出可计算范围")
        p = alpha if nc == 0 else float(ncf.sf(f.isf(alpha, 1, df), 1, df, nc))
        if not 0 <= p <= 1:
            raise ValueError("非中心 F 分布返回 NaN 或无效功效，无法求解")
        return a, b, p

    if first > limit:
        raise ValueError(f"分组比在搜索区间上界 {cap} 内无法满足每组至少 2 人")
    low = high = first
    while evaluate(high)[2] < target:
        if high == limit:
            raise ValueError(f"目标样本量超出搜索区间上界 {cap}（欠配）")
        low, high = high + 1, min(limit, high * 2)
    while low < high:
        mid = (low + high) // 2
        if evaluate(mid)[2] >= target:
            high = mid
        else:
            low = mid + 1
    return evaluate(low)
