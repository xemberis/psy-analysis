"""t 检验：独立样本 / 配对样本 / 单样本"""

import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Tuple

from .group_sample import finite_measurement, grouped_sample, levene_result

logger = logging.getLogger(__name__)


@dataclass
class TTestResult:
    test_type: str  # "independent", "paired", "one_sample"
    t_statistic: float
    df: float
    p_value: float
    mean_diff: float
    ci_lower: float
    ci_upper: float
    effect_size: float
    effect_size_name: str  # "Cohen's d", "Cohen's dz"
    effect_size_ci_lower: Optional[float] = None
    effect_size_ci_upper: Optional[float] = None
    group_stats: Optional[pd.DataFrame] = None
    assumption_normality: Optional[dict] = None
    assumption_equal_var: Optional[dict] = None
    is_welch: bool = False
    confidence_level: float = 0.95
    comparison: str = ""
    test_value: Optional[float] = None
    n_input: Optional[int] = None
    n_used: Optional[int] = None
    n_missing_group: int = 0

    @property
    def confidence_label(self):
        return f"{100 * self.confidence_level:.10g}%"

    def sample_record(self):
        """按行计数。先扣除缺分组的行，再扣除无法形成有效测量或配对的行。"""
        if self.n_input is None or self.n_used is None:
            return None
        return {
            "进入检验": self.n_input, "缺少分组": self.n_missing_group,
            "测量缺失或非数值": self.n_input - self.n_used - self.n_missing_group,
            "实际使用": self.n_used,
            "单位": "完整配对" if self.test_type == "paired" else "行",
        }


def _check_confidence(confidence):
    if not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("t 检验置信水平必须大于 0 且小于 1。")


def _require_finite(*statistics):
    if not np.isfinite(statistics).all():
        raise ValueError("t 检验结果超出计算范围，请检查测量值及单位。")


def independent_ttest(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    confidence: float = 0.95,
) -> TTestResult:
    """
    独立样本t检验。
    自动检测方差异质并使用Welch校正。
    """
    _check_confidence(confidence)
    clean, groups, n_missing_group = grouped_sample(df, dv, iv)
    if len(groups) != 2:
        raise ValueError(
            f"独立样本t检验需要恰好2个分组，但'{iv}'有{len(groups)}个有效水平。"
            f"如需比较多组，请使用单因素方差分析。"
        )

    g1, g2 = (clean.loc[clean[iv] == group, dv] for group in groups)
    if min(len(g1), len(g2)) < 2:
        raise ValueError("独立样本 t 检验每组至少需要 2 个有效测量。")
    if g1.nunique() == g2.nunique() == 1:
        raise ValueError("两组的组内方差均为零，无法计算独立样本 t 检验。")

    # Subtract a common observed origin before averaging. E.g. large timestamp
    # means can round to the same representable number before subtraction.
    origin = max(0., min(g1.min(), g2.min())) + min(0., max(g1.max(), g2.max()))
    g1, g2 = g1 - origin, g2 - origin
    homogeneity = levene_result([g1, g2])
    equal_var = homogeneity is not None and homogeneity["passed"]

    # 选择t检验方式
    if equal_var:
        t_stat, p_val = stats.ttest_ind(g1, g2)
        df_t = len(g1) + len(g2) - 2
        pooled_var = ((len(g1) - 1) * g1.var() + (len(g2) - 1) * g2.var()) / df_t
        se_diff = np.sqrt(pooled_var * (1 / len(g1) + 1 / len(g2)))
        is_welch = False
    else:
        t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
        df_t = _welch_df(g1, g2)
        se_diff = np.sqrt(g1.var() / len(g1) + g2.var() / len(g2))
        is_welch = True

    # 效应量 Cohen's d
    d = _cohens_d(g1, g2)

    # 均值差置信区间
    mean_diff = g1.mean() - g2.mean()
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, df_t)
    ci_lower = mean_diff - t_crit * se_diff
    ci_upper = mean_diff + t_crit * se_diff

    _require_finite(t_stat, df_t, p_val, d, ci_lower, ci_upper)

    # 分组描述
    group_stats = pd.DataFrame({
        "组别": [str(groups[0]), str(groups[1])],
        "N": [len(g1), len(g2)],
        "M": [float(g1.mean() + origin), float(g2.mean() + origin)],
        "SD": [float(g1.std()), float(g2.std())],
    })

    # 合并标准差 d 的非中心 t 区间依赖等方差模型。Welch 只报告 d 点估计。
    d_ci_low, d_ci_high = (None, None) if is_welch else _cohens_d_ci(d, len(g1), len(g2), confidence)

    return TTestResult(
        test_type="independent",
        confidence_level=confidence, comparison=f"{groups[0]} − {groups[1]}",
        n_input=len(df), n_used=len(g1) + len(g2), n_missing_group=n_missing_group,
        t_statistic=round(float(t_stat), 3),
        df=round(float(df_t), 2),
        p_value=float(p_val),
        mean_diff=float(mean_diff),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        effect_size=round(float(d), 3),
        effect_size_name="Cohen's d",
        effect_size_ci_lower=round(float(d_ci_low), 3) if d_ci_low is not None else None,
        effect_size_ci_upper=round(float(d_ci_high), 3) if d_ci_high is not None else None,
        group_stats=group_stats,
        assumption_equal_var=homogeneity,
        is_welch=is_welch,
    )


def paired_ttest(
    df: pd.DataFrame,
    col1: str,
    col2: str,
    confidence: float = 0.95,
) -> TTestResult:
    """配对样本t检验"""
    _check_confidence(confidence)
    x = finite_measurement(df[col1])
    y = finite_measurement(df[col2])

    # 成对删除
    mask = x.notna() & y.notna()
    x, y = x[mask], y[mask]

    diff = x - y
    n = len(diff)
    if n < 2:
        raise ValueError("配对 t 检验至少需要 2 对完整测量。")
    if diff.nunique() == 1 or not 0 < diff.std() < np.inf:
        raise ValueError("配对差值的标准差为零或非有限值，无法计算配对 t 检验。")
    t_stat, p_val = stats.ttest_rel(x, y)

    # Cohen's dz（配对设计效应量）
    # CI计算：基于非中心t分布，与独立样本d相同原理
    # 参考：Hedges & Olkin (1985)
    d_z = float(diff.mean() / diff.std())

    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, n - 1)
    se = diff.std() / np.sqrt(n)
    ci_lower = diff.mean() - t_crit * se
    ci_upper = diff.mean() + t_crit * se

    _require_finite(t_stat, p_val, d_z, ci_lower, ci_upper)

    # Cohen's dz 的区间（基于非中心t分布）
    # 配对设计的ncp = dz * sqrt(n)，与单样本设计相同
    dz_ci_low, dz_ci_high = _cohens_d_ci_one_sample(d_z, n, confidence)

    group_stats = pd.DataFrame({
        "测量": [col1, col2, "差值"],
        "N": [n, n, n],
        "M": [float(x.mean()), float(y.mean()), float(diff.mean())],
        "SD": [float((x-x.iloc[0]).std()), float((y-y.iloc[0]).std()), float(diff.std())],
    })

    return TTestResult(
        test_type="paired",
        confidence_level=confidence, comparison=f"{col1} − {col2}",
        n_input=len(df), n_used=n,
        t_statistic=round(float(t_stat), 3),
        df=n - 1,
        p_value=float(p_val),
        mean_diff=float(diff.mean()),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        effect_size=round(float(d_z), 3),
        effect_size_name="Cohen's dz",
        effect_size_ci_lower=round(float(dz_ci_low), 3) if dz_ci_low is not None else None,
        effect_size_ci_upper=round(float(dz_ci_high), 3) if dz_ci_high is not None else None,
        group_stats=group_stats,
    )


def one_sample_ttest(
    df: pd.DataFrame,
    dv: str,
    test_value: float,
    confidence: float = 0.95,
) -> TTestResult:
    """单样本t检验"""
    _check_confidence(confidence)
    if isinstance(test_value, bool) or not isinstance(test_value, Real) or not np.isfinite(test_value):
        raise ValueError("单样本 t 检验的检验值必须为有限数值。")
    x = finite_measurement(df[dv]).dropna()
    if len(x) < 2:
        raise ValueError("单样本 t 检验至少需要 2 个有效测量。")
    origin = max(0., x.min()) + min(0., x.max())
    x = x - origin
    null = test_value - origin
    if x.nunique() == 1 or not 0 < x.std() < np.inf:
        raise ValueError("样本标准差为零或非有限值，无法计算单样本 t 检验。")

    t_stat, p_val = stats.ttest_1samp(x, null)
    n = len(x)

    # Cohen's d (单样本设计)
    # 基于非中心t分布计算CI，参考 Hedges & Olkin (1985)
    d = (x.mean() - null) / x.std()
    # 单样本设计：ncp = d * sqrt(n), df = n - 1
    d_ci_low, d_ci_high = _cohens_d_ci_one_sample(d, n, confidence)

    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, n - 1)
    se = x.std() / np.sqrt(n)
    mean_diff = x.mean() - null
    ci_lower = mean_diff - t_crit * se
    ci_upper = mean_diff + t_crit * se
    _require_finite(t_stat, p_val, d, ci_lower, ci_upper)

    group_stats = pd.DataFrame({
        "": ["样本", "检验值"],
        "N": [n, "-"],
        "M": [float(x.mean() + origin), test_value],
        "SD": [float(x.std()), "-"],
    })

    return TTestResult(
        test_type="one_sample",
        confidence_level=confidence, comparison=f"{dv} − {test_value}", test_value=test_value,
        n_input=len(df), n_used=n,
        t_statistic=round(float(t_stat), 3),
        df=n - 1,
        p_value=float(p_val),
        mean_diff=float(mean_diff),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        effect_size=round(float(d), 3),
        effect_size_name="Cohen's d",
        effect_size_ci_lower=round(float(d_ci_low), 3) if d_ci_low is not None else None,
        effect_size_ci_upper=round(float(d_ci_high), 3) if d_ci_high is not None else None,
        group_stats=group_stats,
    )


def _cohens_d(x: pd.Series, y: pd.Series) -> float:
    """
    计算 Cohen's d（独立样本）。

    CI计算方法：基于非中心t分布的迭代搜索（brentq），
    参考文献：Hedges, L. V., & Olkin, I. (1985). Statistical Methods for Meta-Analysis.
    """
    n1, n2 = len(x), len(y)
    s1, s2 = x.var(), y.var()

    # 合并方差
    pooled_std = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if not 0 < pooled_std < np.inf:
        raise ValueError("合并标准差为零或非有限值，无法计算独立样本效应量。")
    return (x.mean() - y.mean()) / pooled_std


def _welch_df(x: pd.Series, y: pd.Series) -> float:
    """Welch-Satterthwaite 自由度"""
    n1, n2 = len(x), len(y)
    v1, v2 = x.var(), y.var()
    se1 = v1 / n1
    se2 = v2 / n2
    total = se1 + se2
    if not 0 < total < np.inf:
        raise ValueError("标准误为零或非有限值，无法计算 Welch 自由度。")
    # 先标准化再平方，避免大数量级数据的方差平方溢出。
    return 1 / ((se1 / total) ** 2 / (n1 - 1) + (se2 / total) ** 2 / (n2 - 1))


def _cohens_d_ci(d: float, n1: int, n2: int, confidence: float = 0.95) -> Tuple[Optional[float], Optional[float]]:
    """合并标准差 d 的非中心 t 区间，与 MBESS::ci.smd 使用相同的尺度。"""
    if min(n1, n2) < 2:
        return None, None
    scale = np.sqrt(n1 * n2 / (n1 + n2))
    return _standardized_interval(d, scale, n1 + n2 - 2, confidence)


def _standardized_interval(d, scale, df, confidence):
    from .t_interval import standardized_ci

    try:
        low, high = standardized_ci(d * scale, df, scale, confidence)
        return round(low, 3), round(high, 3)
    except (ValueError, RuntimeError, OverflowError) as exc:
        logger.debug("效应量 CI 计算失败，返回 None: %s", exc)
        return None, None


def _cohens_d_ci_one_sample(d: float, n: int, confidence: float = 0.95):
    """单样本 d 和配对 dz 使用完整观测数的平方根。"""
    if n < 2:
        return None, None
    return _standardized_interval(d, np.sqrt(n), n - 1, confidence)
