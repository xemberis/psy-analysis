"""效应量置信区间计算。

补 chi_square / correlation 矩阵的 CI 缺口（ttest / anova 已在各自模块算 CI）。

方法选择（Phase 1.3 仲裁）：
- Pearson r / Spearman ρ：Fisher z 变换 → CI 反变换。Spearman 用 Fisher-z 是
  常见近似（Bishara & Hittner 2017）。
- Cramer's V / Cohen's w：非中心 χ² 分布 + brentq 求 NCP CI → 反推 V/w。
  不用 bootstrap：Streamlit UI 阻塞风险。
"""

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
from .chi_bounds import effect_interval
from .correlation_math import fisher_limits, check_confidence


def fisher_z_ci(
    r: float, n: int, confidence: float = 0.95
) -> Tuple[Optional[float], Optional[float]]:
    """Fisher z 变换计算相关系数置信区间。

    Args:
        r: 相关系数（-1 ≤ r ≤ 1）。
        n: 样本量（必须 >= 4 才有意义）。
        confidence: 置信水平（默认 0.95）。

    Returns:
        (ci_low, ci_high)，r 不可计算时返回 (None, None)。
    """
    return fisher_limits(r, n, confidence)


def chi_square_v_ci(
    chi_sq: float,
    df: int,
    n: int,
    k_min: int,
    confidence: float = 0.95,
) -> Tuple[Optional[float], Optional[float]]:
    """Cramer's V 的非中心 χ² CI。

    思路：对 NCP λ 求 confidence 区间 → V = sqrt(λ / (n * k_min))。
    若 χ² 接近 0（无效应），CI 下界截断到 0。

    Args:
        chi_sq: 观测到的 χ² 值。
        df: χ² 检验自由度。
        n: 样本量。
        k_min: min(行数, 列数) - 1（V 公式中的分母维度）。
        confidence: 置信水平。

    Returns:
        (ci_low, ci_high)，无法计算时返回 (None, None)。
    """
    return effect_interval(chi_sq, df, n, confidence, dimension=k_min)


def chi_square_w_ci(
    chi_sq: float,
    df: int,
    n: int,
    confidence: float = 0.95,
) -> Tuple[Optional[float], Optional[float]]:
    """拟合优度的 Cohen's w 按 sqrt(λ/n) 计算，无统一上限。"""
    return effect_interval(chi_sq, df, n, confidence)


def correlation_matrix_ci(
    corr_matrix,
    n_matrix,
    confidence: float = 0.95,
    *,
    digits: int | None = 3,
):
    """对相关矩阵中的每一格计算 Fisher-z CI。

    Args:
        corr_matrix: pd.DataFrame，相关系数矩阵。
        n_matrix: pd.DataFrame，每格样本量。
        digits: 显示精度，传入 None 时保留原始区间端点。
        confidence: 置信水平。

    Returns:
        (ci_low_df, ci_high_df) 两个 pd.DataFrame，与 corr_matrix 同形。
        对角线为 1，无法计算的非对角线格子为 NaN。
    """
    import pandas as pd

    check_confidence(confidence)
    n_rows, n_cols = corr_matrix.shape
    low = np.full((n_rows, n_cols), np.nan)
    high = np.full((n_rows, n_cols), np.nan)

    arr_corr = corr_matrix.to_numpy(dtype=float, copy=True)
    arr_n = n_matrix.to_numpy(dtype=float, copy=True)

    for i in range(n_rows):
        for j in range(n_cols):
            if i == j:
                low[i, j] = 1.0
                high[i, j] = 1.0
                continue
            r = arr_corr[i, j]
            n = arr_n[i, j]
            if not np.isfinite(r) or not np.isfinite(n):
                continue
            n_int = int(n)
            ci = fisher_z_ci(r, n_int, confidence)
            if ci[0] is not None:
                low[i, j] = ci[0] if digits is None else round(ci[0], digits)
                high[i, j] = ci[1] if digits is None else round(ci[1], digits)

    low_df = pd.DataFrame(low, index=corr_matrix.index, columns=corr_matrix.columns)
    high_df = pd.DataFrame(high, index=corr_matrix.index, columns=corr_matrix.columns)
    return low_df, high_df
