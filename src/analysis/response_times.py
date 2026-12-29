"""Shared validation and participant-by-condition reaction-time trimming."""

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from statistics import median

import numpy as np
import pandas as pd

_NUMERIC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def flag_value(value):
    """Return 0, 1 or None. Never treat other nonzero values as true."""
    if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
        return int(value) if value in (0, 1) else None
    if isinstance(value, (str, Decimal)):
        token = str(value).strip().lower()
        if token in ("true", "false"):
            return int(token == "true")
        if _NUMERIC.fullmatch(token):
            try:
                code = Decimal(token)
                return int(code) if code in (0, 1) else None
            except InvalidOperation:
                return None
    return None


def trial_flags(series):
    values = (flag_value(v) for v in series.array)
    return pd.Series(pd.array(list(values), dtype="Int8"), index=series.index)


def observed_key(series):
    def valid(value):
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (float, np.floating, Decimal)):
            return math.isfinite(value)
        if isinstance(value, (list, tuple, dict, np.ndarray)):
            return False
        return not pd.isna(value)

    return series.astype(object).map(valid).astype(bool)


def finite_times(series):
    if series.dtype.kind in "Mm":
        raise ValueError("反应时应为时长数值，不能直接使用日期或时间戳。")
    if series.dtype.kind not in "iuf":
        series = series.astype(object).mask(
            series.astype(object).map(lambda v: isinstance(v, (bool, np.bool_)))
        )
    x = pd.to_numeric(series, errors="coerce").astype(float)
    return x.where(np.isfinite(x))


def numeric_setting(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label}应为有限数字。")  # noqa: TRY004 -- validation is a ValueError in both APIs.
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}应为有限数字。") from exc
    if not math.isfinite(n):
        raise ValueError(f"{label}应为有限数字。")
    return n


def _boundary_mask(values, method, threshold):
    # A point exactly on the limit stays. Resolve comparisons near the
    # floating-point boundary using the round-trippable decimal measurements.
    x = [Fraction(str(float(v))) for v in values]
    t = Fraction(str(float(threshold)))
    n = len(x)
    if method == "mad":
        mid = median(x)
        dist = [abs(v - mid) for v in x]
        limit = t * Fraction(14826, 10000) * median(dist)
        return [not limit or d <= limit for d in dist]
    total = sum(x)
    bound = t * t * n * (n * sum(v * v for v in x) - total * total)
    return [(n - 1) * (v * n - total)**2 <= bound for v in x]


def trim_trials(frame, keys, measure, method, threshold):
    """One pass within each observed group. Index labels may repeat."""
    if method not in ("none", "sd", "mad"):
        raise ValueError("极端值规则应为 none、sd 或 mad。")
    keep = np.ones(len(frame), dtype=bool)
    if method == "none":
        return pd.Series(keep, index=frame.index)
    threshold = numeric_setting(threshold, "截尾系数")
    if threshold <= 0:
        raise ValueError("截尾系数应大于零。")
    rt = frame[measure].to_numpy(dtype=float)
    if not np.isfinite(rt).all():
        raise ValueError("截尾前必须排除非有限反应时。")
    groups = frame.groupby(keys, observed=True, sort=False, dropna=False).indices
    for pos in groups.values():
        if len(pos) < 3:
            continue
        values = rt[pos]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            v = values - values[0]
            center = np.mean(v) if method == "sd" else np.median(v)
            dist = np.abs(v - center)
            spread = np.std(v, ddof=1) if method == "sd" else 1.4826 * np.median(dist)
            limit = threshold * spread
        if spread == 0 and (method == "mad" or np.all(values == values[0])):
            continue
        if (not np.isfinite(limit) or spread == 0
                or np.any(np.abs(dist - limit) <= 1e-12 * max(abs(limit), np.max(np.abs(values))))):
            keep[pos] = _boundary_mask(values, method, threshold)
        else:
            keep[pos] = dist <= limit
    return pd.Series(keep, index=frame.index)
