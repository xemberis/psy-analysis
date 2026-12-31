"""组间比较共用的测量、分组与方差齐性检查。"""

from numbers import Real

import numpy as np
import pandas as pd
from scipy import stats


def group_number(value, decimals=3):
    """按常规小数位显示；小量级保留有效数字，避免非零观测被写成零。"""
    if not isinstance(value, Real) or not np.isfinite(value):
        return "-"
    if 0 < abs(value) < 10 ** (1 - decimals):
        return f"{value:.6g}"
    return f"{value:.{decimals}f}"


def group_interval(low, high):
    lower, upper = group_number(low), group_number(high)
    if lower == upper and lower != "-" and low != high:
        lower, upper = str(float(low)), str(float(high))
    return f"[{lower}, {upper}]"


def group_p_text(p, decimals=3):
    """检验按原始 p 判断。接近 .05 时增加显示位数，避免把显著值写成等于阈值。"""
    if not np.isfinite(p):
        return "p 未计算"
    if p < 10 ** (-decimals):
        return "p < " + f"{10 ** (-decimals):.{decimals}f}".lstrip("0")
    value = f"{p:.{decimals}f}"
    if float(value) == 0.05 and p != 0.05:
        value = f"{p:.8g}"
        if float(value) == 0.05:
            return "p < .05" if p < 0.05 else "p > .05"
    return f"p = {value}"


def finite_measurement(series: pd.Series) -> pd.Series:
    """先转为浮点，避免无符号整型做配对相减时回绕。"""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def missing_group_mask(labels):
    """分组缺失、空白和非有限编号都不能确定组别。"""
    return labels.isna() | labels.map(
        lambda v: (isinstance(v, str) and not v.strip())
        or (isinstance(v, Real) and not np.isfinite(v)),
        na_action="ignore",
    ).fillna(True).astype(bool)


def grouped_sample(df, dv, iv):
    """仅保留有分组、测量有限的行，并单独记录缺分组数。"""
    if dv == iv:
        raise ValueError("分组变量与因变量不能是同一列。")
    missing = missing_group_mask(df[iv])
    clean = df.loc[~missing, [dv, iv]].copy()
    clean[dv] = finite_measurement(clean[dv])
    # 按原始分组出现顺序比较，首行测量缺失时也不改变均值差方向。
    order = pd.Index(clean[iv].unique())
    clean = clean.dropna(subset=[dv])
    if isinstance(clean[iv].dtype, pd.CategoricalDtype):
        clean[iv] = clean[iv].cat.remove_unused_categories()
    return clean, order[order.isin(clean[iv])], int(missing.sum())


def welch_pair(left, right):
    """Two-sided comparison of groups with a positive, finite standard error."""
    import numpy as np
    from scipy import stats

    n, m = len(left), len(right)
    if min(n, m) < 2:
        return None
    # Center each group separately before estimating small within-group differences.
    left_dev = left - left[0]
    right_dev = right - right[0]
    vx, vy = left_dev.var(ddof=1), right_dev.var(ddof=1)
    u, v = vx / n, vy / m
    se2 = u + v
    if not np.isfinite(se2) or se2 <= 0:
        return None
    # Normalized weights avoid squaring absolute variances at extreme unit scales.
    df = 1 / ((u / se2)**2 / (n - 1) + (v / se2)**2 / (m - 1))
    difference = (left[0] - right[0]) + (left_dev.mean() - right_dev.mean())
    statistic = difference / np.sqrt(se2)
    p = float(2 * stats.t.sf(abs(statistic), df))
    return difference, statistic, df, p, vx, vy


def levene_result(groups):
    """组内绝对离差恒定时，Levene 无法判断方差齐性。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        statistic, p_value = stats.levene(*groups)
    if not np.isfinite([statistic, p_value]).all():
        return None
    return {
        "passed": bool(p_value > 0.05),
        "statistic": round(float(statistic), 3),
        "p_value": round(float(p_value), 4),
    }
