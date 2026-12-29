"""One partial Pearson correlation with an explicitly selected pair of targets."""

import numpy as np

from .correlation_math import (
    check_confidence,
    fisher_limits,
    residual_pair,
    standardized_scores,
)


def selected_partial(values, confidence=0.95):
    """Use one joint sample and return scalar, unrounded results for the first two columns."""
    level = check_confidence(confidence)
    block = np.asarray(values, dtype=float)
    if block.ndim != 2 or block.shape[1] < 3:
        raise ValueError("偏相关需要两个目标变量和至少一个控制变量。")
    block = block[np.isfinite(block).all(axis=1)]
    n, columns = block.shape
    count = columns - 2
    df = n - count - 2
    if df <= 0:
        raise ValueError(f"共同有效样本不足，需要至少 {count + 3} 行。")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = standardized_scores(block)
    if not np.isfinite(scaled).all():
        raise ValueError("变量取值过大，请检查量纲与异常编码。")
    r, p = residual_pair(scaled, 0, 1)
    if not np.isfinite([r, p]).all():
        raise ValueError("控制变量共线或为常量，或目标在控制后没有剩余变异。")
    lower, upper = fisher_limits(float(r), n - count, level)
    return {
        "n": n,
        "controls": count,
        "df": df,
        "r": float(r),
        "p_value": float(p),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": level,
    }
