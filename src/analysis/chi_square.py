"""卡方检验：独立性检验 / 拟合优度"""

import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional

from .chi_bounds import pearson_effect


def small_expected_mask(values):
    """只在告警时容忍归一化和相乘带来的末位误差，保留检验原值。"""
    return np.asarray(values, dtype=float) < 5.0 - 4 * np.spacing(5.0)


@dataclass
class ChiSquareResult:
    test_type: str  # "independence", "gof"
    chi_sq: float
    df: int
    p_value: float
    effect_size: float
    effect_size_name: str  # "Cramer's V", "Cohen's w"
    contingency_table: pd.DataFrame
    expected_table: pd.DataFrame = None
    warning: str = ""
    effect_size_ci_lower: Optional[float] = None  # 非中心 χ² 近似 CI 下限
    effect_size_ci_upper: Optional[float] = None  # 非中心 χ² 近似 CI 上限
    yates_corrected: bool = False


def chi_square_independence(
    df: pd.DataFrame,
    col1: str,
    col2: str,
) -> ChiSquareResult:
    """
    卡方独立性检验（列联表分析）。
    自动检测小期望频数并提示。
    """
    # 构建列联表
    if col1 == col2:
        raise ValueError("卡方独立性检验需要两个不同的分类变量。")
    clean = df[[col1, col2]].dropna()
    contingency = pd.crosstab(clean[col1], clean[col2])

    if min(contingency.shape) < 2:
        raise ValueError("成对去除缺失值后，两个变量都须至少有两个有效类别。")
    chi2, p, dof, expected = stats.chi2_contingency(contingency, correction=True)

    # Cramer's V
    n = contingency.sum().sum()
    min_dim = min(contingency.shape) - 1
    # 独立性检验保留 2×2 的 Yates 校正。关联强度及其区间使用原始 Pearson 统计量。
    pearson, cramers_v = pearson_effect(contingency, expected, min_dim)

    # 小期望频数警告
    warning = ""
    small = small_expected_mask(expected)
    if small.any():
        pct = small.mean() * 100
        warning = (
            f"有 {pct:.0f}% 的单元格期望频数小于5。"
            + ("对于2×2表建议使用Fisher精确检验。" if dof == 1 else "请谨慎解读渐近检验。")
        )

    expected_df = pd.DataFrame(
        expected,
        index=contingency.index,
        columns=contingency.columns,
    )

    # 非中心 χ² 近似 CI（Phase 1.3 补缺口）
    from .effect_size_ci import chi_square_v_ci
    ci_low, ci_high = chi_square_v_ci(
        chi_sq=pearson,
        df=int(dof),
        n=int(n),
        k_min=max(min_dim, 1),
        confidence=0.95,
    )

    if ci_high is None:
        warning += "非中心卡方反演未得到可报告的效应量区间。"
    return ChiSquareResult(
        test_type="independence", yates_corrected=(dof == 1),
        chi_sq=float(chi2),
        df=dof,
        p_value=float(p),
        effect_size=cramers_v,
        effect_size_name="Cramer's V",
        contingency_table=contingency,
        expected_table=expected_df,
        warning=warning,
        effect_size_ci_lower=ci_low,
        effect_size_ci_upper=ci_high,
    )


def chi_square_gof(
    df: pd.DataFrame,
    col: str,
    expected_props: Optional[list] = None,
) -> ChiSquareResult:
    """
    卡方拟合优度检验。
    检验观察频数是否与期望分布一致。

    参数：
        col: 分类变量列名
        expected_props: 期望比例列表（None则假设均匀分布）
    """
    clean = df[col].dropna()
    observed = clean.value_counts().sort_index()

    total = int(observed.sum())
    if not total or len(observed) < 2:
        raise ValueError("拟合优度检验需要有效观测及至少两个类别。")
    if expected_props is None:
        probs = np.full(len(observed), 1. / len(observed))
    else:
        try:
            probs = np.asarray(expected_props, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("期望比例须是数值列表。") from exc
        if probs.shape != (len(observed),):
            raise ValueError(f"期望比例须按类别顺序填写，共 {len(observed)} 项。")
        if (not np.all(np.isfinite(probs)) or np.any(probs <= 0)
                or np.any(probs >= 1) or not np.isclose(probs.sum(), 1., rtol=0., atol=1e-12)):
            raise ValueError("期望比例须为有限正数，且之和为 1。")
        probs = probs / probs.sum()

    expected_freq = total * probs
    counts = observed.to_numpy(dtype=float)
    chi2, w = pearson_effect(counts, expected_freq)
    dof = len(observed) - 1
    p = stats.chi2.sf(chi2, dof)
    contingency = pd.DataFrame({
        "类别": observed.index.tolist(),
        "观测频数": observed.values,
        "期望频数": expected_freq,
        "期望比例": probs,
        "残差": counts - expected_freq,
    })

    from .effect_size_ci import chi_square_w_ci
    ci_low, ci_high = chi_square_w_ci(chi2, dof, total)
    warning = ""
    if small_expected_mask(expected_freq).any():
        warning = "有类别的期望频数小于5，请谨慎解读渐近卡方检验及效应量区间。"
    if ci_high is None:
        warning += "非中心卡方反演未得到可报告的效应量区间。"
    return ChiSquareResult(
        test_type="gof", chi_sq=chi2, df=dof, p_value=float(p),
        effect_size=w, effect_size_name="Cohen's w", warning=warning,
        contingency_table=contingency,
        effect_size_ci_lower=ci_low, effect_size_ci_upper=ci_high,
    )
