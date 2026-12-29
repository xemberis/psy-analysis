"""相关分析：Pearson / Spearman"""

import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import List, Optional
from .group_sample import finite_measurement, grouped_sample
from .matrix_pair import matrix_pair
from .correlation_math import (
    binary_order, check_confidence, holm_pairs, residual_pair as _residual_partial,
    standardized_scores,
)

logger = logging.getLogger(__name__)


@dataclass
class CorrResult:
    test_type: str  # "pearson", "spearman"
    corr_matrix: pd.DataFrame
    p_matrix: pd.DataFrame
    n_matrix: pd.DataFrame
    sig_mask: pd.DataFrame  # 显著标记
    ci_low_matrix: Optional[pd.DataFrame] = None  # Fisher-z CI 下限矩阵
    ci_high_matrix: Optional[pd.DataFrame] = None  # Fisher-z CI 上限矩阵

    confidence_level: float = .95
    raw_p_matrix: Optional[pd.DataFrame] = None
    adjusted_p_matrix: Optional[pd.DataFrame] = None
    binary_levels: Optional[tuple] = None
    raw_corr_matrix: pd.DataFrame | None = None

    def full_precision(self):
        """Preserve legacy display tables while giving the research desk unrounded values."""
        from dataclasses import replace

        from .effect_size_ci import correlation_matrix_ci

        if self.test_type not in ("pearson", "spearman") or self.raw_corr_matrix is None:
            return self
        lower, upper = correlation_matrix_ci(
            self.raw_corr_matrix, self.n_matrix, self.confidence_level, digits=None
        )
        return replace(
            self, corr_matrix=self.raw_corr_matrix, p_matrix=self.observed_p,
            ci_low_matrix=lower, ci_high_matrix=upper,
        )

    @property
    def confidence_label(self):
        return f"{100*self.confidence_level:g}%"

    @property
    def observed_p(self):
        return self.raw_p_matrix if self.raw_p_matrix is not None else self.p_matrix

    @property
    def coding_label(self):
        if self.binary_levels is None:
            return ""
        zero, one = self.binary_levels
        return f"{self.corr_matrix.columns[1]}（0 = {zero}，1 = {one}）"

    @property
    def uses_holm(self) -> bool:
        return self.test_type in {"pearson", "spearman", "partial_pearson", "partial_spearman"}

    def method_label(self, lang="zh") -> str:
        labels = {
            "pearson": ("Pearson 相关", "Pearson correlation"),
            "spearman": ("Spearman 等级相关", "Spearman rank correlation"),
            "partial_pearson": ("Pearson 偏相关", "Partial Pearson correlation"),
            "partial_spearman": ("Spearman 偏相关", "Partial Spearman correlation"),
            "point_biserial": ("点二列相关", "Point-biserial correlation"),
        }
        zh, en = labels.get(self.test_type, ("相关", "Correlation"))
        return en if lang == "en" else zh


def _stars(p: float) -> str:
    """相关显著性星号（s1007-19 S1 单源化）：阈值 0.001/0.01/0.05 三处同源。

    历史：:83/:164/:219 三处逐字同构 lambda 各写一份 ⇒ 改阈值必漏（s1004-55 钉桩）。
    s1008-01/S2 起：矩阵面（correlation_matrix/partial_correlation）传入本函数前
    已做族内 Holm 校正（见 _stars_matrix_holm）；本函数阈值语义零改动。
    """
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


def _stars_matrix_holm(p_df: pd.DataFrame) -> pd.DataFrame:
    """相关矩阵星号（s1008-01/S2 校正化）：矩阵内 k(k−1)/2 族 Holm 校正后再打星。

    材料：docs/insights/gh-label-corr-stars-20261004.md s1004-55 §三 S2 案
    （用户 2026-10-08 拍板三件全落）。族＝上三角非 NaN p（行主序定序）；
    对角线（p=0 自身相关）与 NaN 元不入族，各按原值打星/空串（零阈值改动，
    星号阈值仍 0.001/0.01/0.05）。Holm 选型对齐全仓 mc_method 缺省
    （runner.py:735，44a0:45）。点二列（族大小=1，Holm 恒等）不走本函数，
    维持单 p 单星（材料 s1004-55 §一明示无校正问题）。
    """
    return _marks(_adjusted(p_df))


def _adjusted(raw):
    return pd.DataFrame(holm_pairs(raw), index=raw.index, columns=raw.columns)


def _marks(p):
    return p.apply(lambda col: col.map(_stars))


def _matrix_result(kind, corr, p, n, confidence, controls=0, levels=None):
    # Preserve full-precision probabilities internally. Older clients read rounded tables.
    from .effect_size_ci import correlation_matrix_ci
    level = check_confidence(confidence)
    low, high = correlation_matrix_ci(corr, n - controls, confidence=level)
    adjusted = _adjusted(p) if levels is None else None
    stars = _marks(adjusted if adjusted is not None else p)
    if levels is not None:
        stars.iat[0, 0] = stars.iat[1, 1] = ""
    return CorrResult(
        test_type=kind, corr_matrix=corr.round(3), p_matrix=p.round(4),
        n_matrix=n, sig_mask=stars, ci_low_matrix=low, ci_high_matrix=high,
        confidence_level=level, raw_p_matrix=p, adjusted_p_matrix=adjusted,
        binary_levels=levels, raw_corr_matrix=corr,
    )


def correlation_matrix(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "pearson",
    confidence: float = .95,
) -> CorrResult:
    """
    计算相关矩阵。
    method: "pearson" 或 "spearman"
    """
    if method not in ("pearson", "spearman"):
        raise ValueError("相关方法必须是 pearson 或 spearman。")
    if len(set(columns)) != len(columns):
        raise ValueError("相关分析的变量不可重复。")
    # 只保留数值列
    valid_cols = []
    for col in columns:
        if col in df.columns:
            try:
                pd.to_numeric(df[col], errors="raise")
                valid_cols.append(col)
            except (ValueError, TypeError):
                continue

    if len(valid_cols) < 2:
        raise ValueError("至少需要2个数值型变量进行相关分析。")

    data = df[valid_cols].apply(finite_measurement)
    n = len(valid_cols)

    corr_arr = np.zeros((n, n))
    p_arr = np.ones((n, n))
    n_arr = np.zeros((n, n))

    # 每个变量对只计算一次，保留成对删除时各自的有效 N。
    for i in range(n):
        for j in range(i, n):
            if i == j:
                corr_arr[i, j] = 1.0
                p_arr[i, j] = 0.0
                n_arr[i, j] = data[valid_cols[i]].notna().sum()
            else:
                x = data[valid_cols[i]]
                y = data[valid_cols[j]]
                mask = x.notna() & y.notna()
                x_clean, y_clean = x[mask], y[mask]
                n_arr[i, j] = len(x_clean)

                corr_arr[i, j], p_arr[i, j] = matrix_pair(
                    x_clean.to_numpy(dtype=float), y_clean.to_numpy(dtype=float), method
                )
                corr_arr[j, i] = corr_arr[i, j]
                p_arr[j, i] = p_arr[i, j]
                n_arr[j, i] = n_arr[i, j]

    corr_df = pd.DataFrame(corr_arr, index=valid_cols, columns=valid_cols)
    p_df = pd.DataFrame(p_arr, index=valid_cols, columns=valid_cols)
    n_df = pd.DataFrame(n_arr, index=valid_cols, columns=valid_cols)

    return _matrix_result(method, corr_df, p_df, n_df, confidence)


def partial_correlation(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "pearson",
    confidence: float = .95,
) -> CorrResult:
    """
    偏相关矩阵（控制其他变量的影响后，两两之间的净相关）。

    method: "pearson" 或 "spearman"
    """
    import pingouin as pg

    if method not in ("pearson", "spearman"):
        raise ValueError("偏相关方法必须是 pearson 或 spearman。")
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ValueError("偏相关需要至少两个不重复的变量。")
    data = df[columns].apply(finite_measurement).dropna()
    n_vars = len(columns)
    # 每对均控制其余列，检验自由度统一为 n - (k - 2) - 2。
    testable = len(data) > n_vars
    residual_input = None
    if testable and n_vars > 2:
        scores = data.rank() if method == "spearman" else data
        standardized = standardized_scores(scores)
        # Covariance inversion depends on units. Use scale-free columns for Pearson.
        if method == "pearson":
            data = pd.DataFrame(standardized, index=data.index, columns=columns)
        if len(data) == n_vars + 1 or np.linalg.cond(standardized) > 1e6:
            residual_input = standardized

    corr_arr = np.zeros((n_vars, n_vars))
    p_arr = np.ones((n_vars, n_vars))
    n_arr = np.full((n_vars, n_vars), len(data))

    for i in range(n_vars):
        for j in range(i, n_vars):
            if i == j:
                corr_arr[i, j] = 1.0
                p_arr[i, j] = 0.0
            else:
                # 控制变量 = 除 i, j 外的所有变量
                covars = [columns[k] for k in range(n_vars) if k != i and k != j]
                try:
                    if not testable:
                        r, p = np.nan, np.nan
                    elif residual_input is not None:
                        r, p = _residual_partial(residual_input, i, j)
                    elif not covars:
                        r, p = stats.pearsonr(data[columns[i]], data[columns[j]]) if method == "pearson" else stats.spearmanr(data[columns[i]], data[columns[j]])
                    else:
                        pc = pg.partial_corr(
                            data=data,
                            x=columns[i],
                            y=columns[j],
                            covar=covars,
                            method=method,
                        )
                        r = pc["r"].values[0]
                        # Pingouin 0.6 uses p_val; releases in the 0.5 line use p-val.
                        p = pc["p_val" if "p_val" in pc else "p-val"].values[0]
                    corr_arr[i, j] = r
                    p_arr[i, j] = p
                except Exception as exc:
                    logger.debug("pairwise 相关计算失败，置 NaN: %s", exc)
                    corr_arr[i, j] = np.nan
                    p_arr[i, j] = np.nan
                corr_arr[j, i] = corr_arr[i, j]
                p_arr[j, i] = p_arr[i, j]

    corr_df = pd.DataFrame(corr_arr, index=columns, columns=columns)
    p_df = pd.DataFrame(p_arr, index=columns, columns=columns)
    n_df = pd.DataFrame(n_arr, index=columns, columns=columns)

    return _matrix_result(f"partial_{method}", corr_df, p_df, n_df, confidence,
                          controls=n_vars - 2)


def point_biserial_corr(
    df: pd.DataFrame,
    continuous_col: str,
    binary_col: str,
    confidence: float = .95,
) -> CorrResult:
    """
    点二列相关（一个连续变量 × 一个真正的二分类变量）。

    返回格式与 CorrResult 兼容。
    """
    data, _, _ = grouped_sample(df, continuous_col, binary_col)

    unique_vals = data[binary_col].dropna().unique()
    if len(unique_vals) != 2:
        raise ValueError(f"点二列相关需要二分类变量，但'{binary_col}'有{len(unique_vals)}个水平。")

    # 编码不随数据行顺序变化，0/1 列保留原有含义。
    levels = binary_order(unique_vals)
    mapping = {levels[0]: 0, levels[1]: 1}
    binary = data[binary_col].map(mapping).to_numpy(dtype=float)
    if len(data) < 3 or data[continuous_col].nunique() < 2:
        r, p = np.nan, np.nan
    else:
        r, p = stats.pointbiserialr(binary, data[continuous_col])

    cols = [continuous_col, binary_col]
    corr_arr = np.array([[1.0, r], [r, 1.0]])
    p_arr = np.array([[0.0, p], [p, 0.0]])
    n = len(data)
    n_arr = np.array([[n, n], [n, n]])

    def frame(arr):
        return pd.DataFrame(arr, index=cols, columns=cols)

    return _matrix_result("point_biserial", frame(corr_arr), frame(p_arr), frame(n_arr),
                          confidence, levels=levels)
