"""Signal detection on exact trial counts with a stable normal-quantile contrast."""

import re
from decimal import Decimal, InvalidOperation
from math import exp, isfinite, pi, sqrt

import numpy as np
from scipy.special import ndtri

MAX_TRIALS = 10**12
_COUNT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INVALID = "信号检测频数必须为完整、非负的整数，请先核对计数口径。"


def trial_count(value):
    """Reject fractional text before any binary64 conversion can round it away."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(_INVALID)  # noqa: TRY004 -- invalid frequency in the desk input contract.
    if isinstance(value, (int, np.integer)):
        result = int(value)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value != np.floor(value):
            raise ValueError(_INVALID)
        result = int(value)
    else:
        text = str(value).strip()
        if not _COUNT.fullmatch(text):
            raise ValueError(_INVALID)
        try:
            exact = Decimal(text)
            if exact < 0 or exact != exact.to_integral_value():
                raise ValueError(_INVALID)
            if exact > MAX_TRIALS:
                raise ValueError("频数规模过大，请核对计量单位。")
            result = int(exact)
        except InvalidOperation as exc:
            raise ValueError(_INVALID) from exc
    if result < 0:
        raise ValueError(_INVALID)
    if result > MAX_TRIALS:
        raise ValueError("频数规模过大，请核对计量单位。")
    return result


def _probability(yes, no, rule):
    if rule == "loglinear":
        numerator, denominator = 2 * yes + 1, 2 * (yes + no + 1)
    else:
        denominator = 2 * (yes + no)
        numerator = max(1, min(2 * yes, denominator - 1))
    tail = min(numerator, denominator - numerator) / denominator
    z = float(ndtri(tail))
    return numerator, denominator, z if 2 * numerator <= denominator else -z


def _z_gap(z1, z2, width):
    # For nearly coincident quantiles integrate around their midpoint.
    # width is the exact rational probability difference rounded only once.
    if width == 0:
        return 0.
    if abs(z1 - z2) >= 1e-4:
        return z1 - z2
    mid = (z1 + z2) / 2
    first = width * sqrt(2 * pi) * exp(mid * mid / 2)
    return first * (1 + (1 - mid * mid) * first * first / 24)


def signal_values(hits, misses, false_alarms, correct_rejections, correction="loglinear"):
    """Return H, F, d-prime, c, beta, A-prime and the correction name."""
    h, m, fa, cr = map(trial_count, (hits, misses, false_alarms, correct_rejections))
    if h + m + fa + cr > MAX_TRIALS:
        raise ValueError("频数规模过大，请核对计量单位。")
    if not h + m or not fa + cr:
        raise ValueError("信号试次总数与噪音试次总数均必须大于 0。")
    method = str(correction or "loglinear").lower().strip()
    if method in ("log-linear", "log_linear"):
        method = "loglinear"
    if method not in ("loglinear", "half", "half_trial", "half-trial", "clip"):
        raise ValueError("未知的信号检测校正方法，请选择 loglinear 或 half_trial。")
    a, b, zh = _probability(h, m, method)
    u, v, zf = _probability(fa, cr, method)
    diff = a * v - u * b
    gap = diff / (b * v)
    mirror = (a * v - (v - u) * b) / (b * v)
    sensitivity = _z_gap(zh, zf, gap)
    criterion = -.5 * _z_gap(zh, -zf, mirror) if mirror else 0.
    likelihood = exp(criterion * sensitivity)
    divisor = a * (v - u) if diff >= 0 else u * (b - a)
    if abs(gap) > .5:
        # Use the small area directly when classification is nearly
        # completely reversed. Its numerator equals H(1-H) + F(1-F).
        small = (a * (b - a) * v**2 + u * (v - u) * b**2) / (4 * divisor * b * v)
        area = 1. - small if diff > 0 else small
    else:
        area = .5 + diff * (1 + abs(gap)) / (4 * divisor)
    result = a / b, u / v, sensitivity, criterion, likelihood, area
    if not all(map(isfinite, result)):
        raise ValueError("无法估计信号检测指标，请核对试次。")
    return (*result, method)
