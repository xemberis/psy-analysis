"""Stable odd / even split scores and Spearman-Brown intervals."""

from math import fsum

import numpy as np
from scipy.stats import norm


def _half_vector(a):
    # Exact decimal scores that fit into a binary64 integer accumulator.
    largest = float(np.max(np.abs(a)))
    width = a.shape[1]
    scale = 1
    while scale * width <= 2**52 and largest <= 2**52 / (width * scale):
        ticks = np.rint(a * scale)
        if np.array_equal(ticks / scale, a):
            totals = ticks.sum(axis=1)
            delta = totals - totals[0]
            break
        scale *= 10
    else:
        # Sum each difference as a whole. Forming two rounded sums first
        # can erase all variation on top of a large common baseline.
        if largest > np.finfo(float).max / (4 * width):
            a = a / 256
        negative = (-a[0]).tolist()
        delta = np.fromiter((fsum(row.tolist() + negative) for row in a), float, len(a))
    peak = np.max(np.abs(delta))
    if peak == 0:
        raise ValueError("至少有一半的总分没有变异，无法估计分半信度。")
    relative = delta / peak
    u = relative - fsum(relative) / len(a)
    return u / np.sqrt(fsum(u * u))


def split_estimates(x, level):
    """Return raw r, corrected r, lower and upper limits, and raw limits."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 4 or not np.isfinite(x).all() or not 0 < level < 1:
        raise ValueError("请核对题数、完整作答和置信水平。")
    u, v = _half_vector(x[:, ::2]), _half_vector(x[:, 1::2])
    minus, plus = fsum((u - v)**2), fsum((u + v)**2)
    if plus <= (16 * np.finfo(float).eps)**2:
        raise ValueError("两半总分完全反向相关或精度不足以区分，Spearman-Brown 校正无定义，请核对反向计分。")
    if minus == 0:
        return (1.,) * 6
    # ||u-v||² / ||u+v||² = (1-r)/(1+r). This avoids the loss of
    # significance when a nearly reversed pair rounds to r = -1.
    r = (plus - minus) / (plus + minus)
    ratio = minus / plus
    half_width = norm.isf((1 - level) / 2) / np.sqrt(len(x) - 3)
    z = -0.5 * np.log(ratio) + np.array([-half_width, half_width])
    lo, hi = -np.expm1(-2 * z)
    return (r, 1 - ratio, float(lo), float(hi), *map(float, np.tanh(z)))
