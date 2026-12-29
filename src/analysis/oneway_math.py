"""Numerical core shared by the one-way ANOVA engine and its Python export."""

from itertools import combinations

import numpy as np
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

from .eta_interval import eta_limits


def ordered_group_positions(valid_labels, keys):
    """Indices of the analysis groups in order of first valid record, starting at one."""
    position = {v: i+1 for i, v in enumerate(dict.fromkeys(valid_labels))}
    if len(position) != len(keys) or set(position) != set(keys):
        raise ValueError("有效分组和待比较的组别不一致。")
    return [position[v] for v in keys]


def oneway_statistics(samples, names, welch, level):
    """Analyze finite groups in display order. Return unrounded aggregates only."""
    n = sum(map(len, samples))
    k = len(samples)
    if k < 2 or len(names) != k or n <= k or min(map(len, samples)) < 1:
        raise ValueError("至少需要两个有效组，且组内自由度必须为正。")
    joined = np.concatenate(samples).astype(float)
    if not np.isfinite(joined).all() or not 0 < level < 1:
        raise ValueError("请核对有效测量与置信水平。")
    # Shift all groups by a common observed value when they share a large origin.
    origin = max(0., joined.min()) + min(0., joined.max())
    groups = tuple(np.asarray(x, dtype=float) - origin for x in samples)
    sizes = np.array(list(map(len, groups)))
    means = np.array([x.mean() for x in groups])
    grand = np.average(means, weights=sizes)
    between = float(np.dot(sizes, (means-grand)**2))
    residual = float(sum(np.square(x-m).sum() for x, m in zip(groups, means)))
    total = between + residual
    if all(np.ptp(x) == 0 for x in groups) or not 0 < residual <= total < np.inf:
        raise ValueError("组内方差为零或平方和超出计算范围，无法进行方差分析。")
    if welch:
        if min(sizes) < 2 or any(np.ptp(x) == 0 for x in groups):
            raise ValueError("Welch 方差分析每组至少需要 2 个有效测量，且各组样本方差必须为正且有限。")
        variances = np.array([x.var(ddof=1) for x in groups])
        if not np.isfinite(variances).all() or np.any(variances <= 0):
            raise ValueError("Welch 方差分析要求正的有限样本方差。")
        fit = anova_oneway(groups, use_var="unequal", welch_correction=True)
        f, p, df1, df2 = map(float, (fit.statistic, fit.pvalue, *fit.df))
        low, high = None, None
    else:
        df1, df2 = k-1, n-k
        f = between / df1 / (residual / df2)
        p = float(stats.f.sf(f, df1, df2))
        low, high = eta_limits(f, df1, df2, level)
    if not np.isfinite([f, p, df1, df2]).all():
        raise ValueError("方差分析超出计算范围，请调整测量单位。")
    main = {
        "n": n, "k": k, "welch": welch, "df1": df1, "df2": df2, "F": f, "p": p,
        "eta2": between / total, "confidence": level, "eta_low": low, "eta_high": high,
        "ssb": between, "sst": total, "ssw": residual,
    }
    rows = []
    if p < .05 and k > 2:
        for i, j in combinations(range(k), 2):
            diff = means[i] - means[j]
            if welch:
                a, b = variances[i] / sizes[i], variances[j] / sizes[j]
                se = np.sqrt(a+b)
                fraction = a / (a+b)
                df = 1 / (fraction**2 / (sizes[i]-1) + (1-fraction)**2 / (sizes[j]-1))
            else:
                se = np.sqrt(residual / (n-k) * (1/sizes[i] + 1/sizes[j]))
                df = n-k
            prob = stats.studentized_range.sf(np.sqrt(2) * abs(diff) / se, k, df)
            if not np.isfinite([diff, se, df, prob]).all() or se <= 0 or not 0 <= prob <= 1:
                raise ValueError("事后比较超出计算范围，请核对组内方差和测量单位。")
            rows.append({
                "first": names[i], "second": names[j], "difference": float(diff),
                "se": float(se), "df": float(df), "p_adj": float(prob),
                "method": "Games-Howell" if welch else "Tukey HSD",
            })
    return main, rows
