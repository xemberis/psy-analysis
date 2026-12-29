"""Common complete-case and total-score comparison for known-group validity."""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .group_sample import finite_measurement, missing_group_mask


@dataclass(frozen=True)
class GroupComparison:
    detail: pd.DataFrame
    statistic: float
    probability: float
    effect: float
    degrees: tuple[float, ...]
    n: int


def compare_groups(df, items, group, *, strict=False, sorted_labels=False):
    cols = list(items)
    if (not cols or not df.columns.is_unique or group in cols or len(set(cols)) != len(cols)
            or any(name not in df for name in [*cols, group])):
        raise ValueError("请提供不重复的题项和独立的分组列。")
    labels = df[group].reset_index(drop=True)
    scores = df[cols].reset_index(drop=True).apply(finite_measurement)
    missing = missing_group_mask(labels)
    invalid = missing | scores.isna().any(axis=1)
    if strict and invalid.any():
        raise ValueError("存在缺失、空白分组或非有限测量，请先核对或选择整行排除。")
    labels = labels[~invalid]
    scores = scores[~invalid]
    codes, unique = pd.factorize(labels, sort=False)
    levels = list(unique)
    if len(levels) < 2:
        raise ValueError("已知组别效度至少需要两个有效分组。")
    if len({str(x).strip() for x in levels}) != len(levels):
        raise ValueError("分组标签显示后有重复，请统一分组列的数据类型。")
    sizes = np.bincount(codes)
    if sizes.min() < 3:
        raise ValueError("已知组别效度每组至少需要 3 个完整有效观测。")
    order = list(range(len(levels)))
    if sorted_labels:
        order.sort(key=lambda i: (type(levels[i]).__name__, levels[i]))
        levels = [levels[i] for i in order]

    try:
        totals = np.array([math.fsum(row) for row in scores.to_numpy(dtype=float)])
    except OverflowError as exc:
        raise ValueError("题项总分超出可计算范围。") from exc
    # Power-of-two scaling avoids both overflow in squared scores and loss
    # of very small variances. Retain original units in descriptive output.
    exponent = math.frexp(float(np.max(np.abs(totals))))[1]
    scaled = np.ldexp(totals, -exponent)
    origin = max(0.0, float(scaled.min())) + min(0.0, float(scaled.max()))
    centered = scaled - origin
    chunks = np.split(centered[np.argsort(codes, kind="stable")], np.cumsum(sizes)[:-1])
    samples = [chunks[i] for i in order]
    n, k = len(totals), len(levels)
    sizes = sizes[order]
    means = np.array([x.mean() for x in samples])
    def sum_squares(x):
        local = x - x[0]
        local -= local.mean()
        return np.dot(local, local)

    residuals = np.array([sum_squares(x) for x in samples])
    within = float(residuals.sum())
    if not within > 0:
        raise ValueError("总分组内变异不足，无法估计组别差异。")
    if k == 2:
        terms = residuals / (sizes - 1) / sizes
        variance = float(terms.sum())
        if not variance > 0:
            raise ValueError("组内方差超出计算范围。")
        difference = float(means[0] - means[1])
        statistic = difference / math.sqrt(variance)
        df = 1 / float(np.sum((terms / variance) ** 2 / (sizes - 1)))
        probability = float(2 * stats.t.sf(abs(statistic), df))
        effect = difference / math.sqrt(within / (n - 2))
        degrees = (df,)
    else:
        grand = np.average(means, weights=sizes)
        between = float(np.dot(sizes, (means - grand) ** 2))
        if within / (n - k) == 0:
            raise ValueError("组内方差超出计算范围。")
        statistic = (between / (k - 1)) / (within / (n - k))
        probability = float(stats.f.sf(statistic, k - 1, n - k))
        effect = between / (between + within)
        degrees = (k - 1, n - k)
    with np.errstate(over="ignore"):
        averages = np.ldexp(means + origin, exponent)
        deviations = np.ldexp(np.sqrt(residuals / (sizes - 1)), exponent)
    if not np.isfinite([statistic, probability, effect, *degrees, *averages, *deviations]).all():
        raise ValueError("总分或组间比较超出可计算范围。")
    detail = pd.DataFrame({"组": levels, "n": sizes, "M": averages, "SD": deviations})
    return GroupComparison(detail, statistic, probability, effect, degrees, n)
