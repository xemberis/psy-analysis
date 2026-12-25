"""相关分析：Pearson / Spearman"""

import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import List, Optional
from .group_sample import finite_measurement, grouped_sample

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
    from statsmodels.stats.multitest import multipletests

    n = len(p_df)
    idx = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if pd.notna(p_df.iloc[i, j])
    ]
    adj = p_df.astype(float).copy()
    if idx:
        pvals = [float(p_df.iloc[i, j]) for i, j in idx]
        _, p_holm, _, _ = multipletests(pvals, method="holm")
        for (i, j), pa in zip(idx, p_holm):
            adj.iloc[i, j] = pa
            adj.iloc[j, i] = pa
    sig = adj.copy()
    for c in sig.columns:
        sig[c] = sig[c].apply(_stars)
    return sig

def correlation_matrix(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "pearson",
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

                if len(x_clean) < 3 or x_clean.nunique() < 2 or y_clean.nunique() < 2:
                    corr_arr[i, j] = np.nan
                    p_arr[i, j] = np.nan
                elif method == "pearson":
                    r, p = stats.pearsonr(x_clean, y_clean)
                    corr_arr[i, j] = r
                    p_arr[i, j] = p
                else:
                    r, p = stats.spearmanr(x_clean, y_clean)
                    corr_arr[i, j] = r
                    p_arr[i, j] = p
                corr_arr[j, i] = corr_arr[i, j]
                p_arr[j, i] = p_arr[i, j]
                n_arr[j, i] = n_arr[i, j]

    corr_df = pd.DataFrame(corr_arr, index=valid_cols, columns=valid_cols)
    p_df = pd.DataFrame(p_arr, index=valid_cols, columns=valid_cols)
    n_df = pd.DataFrame(n_arr, index=valid_cols, columns=valid_cols)

    # 显著性标记（s1008-01/S2：k(k−1)/2 族 Holm 校正后再打星，阈值零改动）
    sig_mask = _stars_matrix_holm(p_df)

    # Round numeric matrices (avoid DataFrame.map which changed across pandas versions)
    corr_vals = corr_df.to_numpy(dtype=float, copy=True)
    p_vals = p_df.to_numpy(dtype=float, copy=True)
    corr_vals[~np.isnan(corr_vals)] = np.round(corr_vals[~np.isnan(corr_vals)], 3)
    p_vals[~np.isnan(p_vals)] = np.round(p_vals[~np.isnan(p_vals)], 4)
    corr_matrix_rounded = pd.DataFrame(corr_vals, index=corr_df.index, columns=corr_df.columns)
    p_matrix_rounded = pd.DataFrame(p_vals, index=p_df.index, columns=p_df.columns)

    # Fisher-z CI for each cell（Phase 1.3 补缺口）
    from .effect_size_ci import correlation_matrix_ci
    ci_low_df, ci_high_df = correlation_matrix_ci(
        corr_df, n_df, confidence=0.95
    )

    return CorrResult(
        test_type=method,
        corr_matrix=corr_matrix_rounded,
        p_matrix=p_matrix_rounded,
        n_matrix=n_df,
        sig_mask=sig_mask,
        ci_low_matrix=ci_low_df,
        ci_high_matrix=ci_high_df,
    )


def _residual_partial(values, i, j):
    """用中心化后的残差计算偏相关，避免伪逆把完全相关的符号反转。"""
    controls = np.delete(values, [i, j], axis=1)
    targets = values[:, [i, j]]
    coefficients, _, rank, _ = np.linalg.lstsq(controls, targets, rcond=None)
    if rank < controls.shape[1]:
        return np.nan, np.nan
    residuals = targets - controls @ coefficients
    tolerance = np.finfo(float).eps * max(values.shape) * np.linalg.norm(values)
    if (np.linalg.norm(residuals, axis=0) <= tolerance).any():
        return np.nan, np.nan
    r = stats.pearsonr(*residuals.T).statistic
    if abs(r) == 1:
        return r, 0.0
    df = len(values) - rank - 2
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r**2)), df)


def partial_correlation(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "pearson",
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
        # 先移除基准值，避免浮点常数列减均值后残留舍入误差。
        shifted = scores - scores.iloc[0]
        centered = (shifted - shifted.mean()).to_numpy()
        scale = np.linalg.norm(centered, axis=0)
        standardized = centered / np.where(scale > 0, scale, 1)
        # df=1 时检验仍有效，但 Pingouin 同时计算的 Fisher 区间会除以零。
        if len(data) == n_vars + 1 or np.linalg.matrix_rank(standardized.T @ standardized) < n_vars:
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

    sig_mask = _stars_matrix_holm(p_df)  # s1008-01/S2：族内 Holm 校正后再打星

    corr_vals = corr_df.to_numpy(dtype=float, copy=True)
    p_vals = p_df.to_numpy(dtype=float, copy=True)
    corr_vals[~np.isnan(corr_vals)] = np.round(corr_vals[~np.isnan(corr_vals)], 3)
    p_vals[~np.isnan(p_vals)] = np.round(p_vals[~np.isnan(p_vals)], 4)
    corr_rounded = pd.DataFrame(corr_vals, index=columns, columns=columns)
    p_rounded = pd.DataFrame(p_vals, index=columns, columns=columns)

    # Fisher-z standard error is 1/sqrt(n - controls - 3).
    # Keep the observed sample size unchanged in the result.
    from .effect_size_ci import correlation_matrix_ci
    ci_n = n_df - max(n_vars - 2, 0)
    ci_low_df, ci_high_df = correlation_matrix_ci(corr_df, ci_n, confidence=0.95)

    return CorrResult(
        test_type=f"partial_{method}",
        corr_matrix=corr_rounded,
        p_matrix=p_rounded,
        n_matrix=n_df,
        sig_mask=sig_mask,
        ci_low_matrix=ci_low_df,
        ci_high_matrix=ci_high_df,
    )


def point_biserial_corr(
    df: pd.DataFrame,
    continuous_col: str,
    binary_col: str,
) -> CorrResult:
    """
    点二列相关（一个连续变量 × 一个真正的二分类变量）。

    返回格式与 CorrResult 兼容。
    """
    data, _, _ = grouped_sample(df, continuous_col, binary_col)

    unique_vals = data[binary_col].dropna().unique()
    if len(unique_vals) != 2:
        raise ValueError(f"点二列相关需要二分类变量，但'{binary_col}'有{len(unique_vals)}个水平。")

    # 将分类变量编码为 0/1
    mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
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

    sig = _stars(p)
    sig_mask_arr = np.array([["", sig], [sig, ""]])

    # Fisher-z CI for point-biserial r
    from .effect_size_ci import fisher_z_ci
    ci = fisher_z_ci(float(r), int(n), confidence=0.95)
    ci_lo, ci_hi = (ci[0] if ci[0] is not None else np.nan,
                    ci[1] if ci[1] is not None else np.nan)
    ci_low_arr = np.array([[1.0, ci_lo], [ci_lo, 1.0]])
    ci_high_arr = np.array([[1.0, ci_hi], [ci_hi, 1.0]])

    return CorrResult(
        test_type="point_biserial",
        corr_matrix=pd.DataFrame(np.round(corr_arr, 3), index=cols, columns=cols),
        p_matrix=pd.DataFrame(np.round(p_arr, 4), index=cols, columns=cols),
        n_matrix=pd.DataFrame(n_arr, index=cols, columns=cols),
        sig_mask=pd.DataFrame(sig_mask_arr, index=cols, columns=cols),
        ci_low_matrix=pd.DataFrame(np.round(ci_low_arr, 3), index=cols, columns=cols),
        ci_high_matrix=pd.DataFrame(np.round(ci_high_arr, 3), index=cols, columns=cols),
    )
