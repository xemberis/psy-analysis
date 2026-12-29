"""信度分析：Cronbach's α / 分半信度 / McDonald's ω / 组合信度 CR / ICC / 重测 / κ"""
import logging
from math import isfinite
from numbers import Real, Integral
from . import ensure_sklearn_compat
import pandas as pd

from src.analysis import thresholds, scale_stats, agreement_stats
from src.analysis.group_sample import finite_measurement
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)


@dataclass
class ReliabilityResult:
    test_type: str  # "cronbach_alpha"/"split_half"/"mcdonald_omega"/"composite_reliability"/"icc"/"test_retest"/"cohens_kappa"/"fleiss_kappa"
    alpha: float    # 通用主指标（α/ω/CR/r/κ 等都填这里方便统一渲染）
    ci_lower: Optional[float]
    ci_upper: Optional[float]
    n_items: int
    n_cases: int
    item_stats: Optional[pd.DataFrame] = None
    split_half_r: Optional[float] = None
    icc_value: Optional[float] = None
    icc_type: str = ""                    # ICC1/ICC2/ICC3 + 单/多 rater
    omega_value: Optional[float] = None
    cr_per_factor: Optional[Dict[str, float]] = None
    test_retest_r: Optional[float] = None
    kappa_value: Optional[float] = None
    kappa_method: str = ""                # "cohen"/"fleiss"
    warning: str = ""
    ci_method: str = ""
    confidence_level: float = .95
    raw_estimate: Optional[float] = None
    bootstrap_requested: int = 0
    bootstrap_valid: int = 0
    bootstrap_seed: Optional[int] = None
    kappa_weights: Optional[str] = None
    category_order: Optional[list] = None
    agreement_design: str = ""
    raw_item_stats: pd.DataFrame | None = None
    rating_columns: Optional[list] = None
    rating_totals: Optional[list] = None

    @property
    def confidence_label(self) -> str:
        return f"{100 * self.confidence_level:g}%"

    @property
    def estimate(self) -> float:
        return self.alpha if self.raw_estimate is None else self.raw_estimate

    @property
    def metric_label(self) -> str:
        return {"cronbach_alpha": "Cronbach's α", "split_half": "Spearman-Brown",
                "mcdonald_omega": "McDonald's ω", "test_retest": "Test-retest r",
                "icc": self.icc_type or "ICC", "cohens_kappa": "Cohen's κ",
                "fleiss_kappa": "Fleiss' κ", "composite_reliability": "CR"}.get(
                    self.test_type, self.test_type)

    @property
    def is_estimable(self) -> bool:
        return isinstance(self.alpha, Real) and isfinite(self.alpha)

    @property
    def has_interval(self) -> bool:
        # 旧结果将 CR 点估计或 κ 的二项比例近似误存为区间。
        if self.test_type in ("composite_reliability", "fleiss_kappa"):
            return False
        if self.test_type == "cohens_kappa" and not self.ci_method:
            return False
        if self.test_type == "mcdonald_omega" and self.ci_lower == self.ci_upper:
            return False
        return (self.ci_lower is not None and self.ci_upper is not None
                and np.isfinite([self.ci_lower, self.ci_upper]).all()
                and self.ci_lower <= self.ci_upper)


def retest_text(value, digits=3):
    """Do not round a non-perfect correlation to ±1, or across a reported cut-off."""
    if not isinstance(value, Real) or not isfinite(value):
        return "-"
    rendered = f"{value:.{digits}f}"
    if abs(float(rendered)) in (0., .6, .7, .8, .9, 1.) and float(rendered) != value:
        return repr(float(value))
    return rendered


class AlphaInputError(ValueError):
    """可直接展示给用户、不含原始作答的信度分析错误。"""


def prepare_alpha_input(df: pd.DataFrame, items: list) -> pd.DataFrame:
    """在缺失处理前统一题项数值口径，不改变源表和其他列。"""
    if not pd.Index(items).is_unique or df.columns[df.columns.isin(items)].has_duplicates:
        raise AlphaInputError("Cronbach's α 题目不能重复，请核对所选题项及列名。")
    frame = df.copy(deep=False)
    for item in items:
        if item not in df:
            raise AlphaInputError("Cronbach's α 的所选题项不完整，请核对列名和缺失处理策略。")
        if df[item].dtype != np.dtype("float64") or np.isinf(df[item]).any():
            frame[item] = finite_measurement(df[item])
    return frame


def prepare_scale_input(df, items):
    if not pd.Index(items).is_unique or df.columns[df.columns.isin(items)].has_duplicates:
        raise AlphaInputError("所选题项或测量列不能重复。")
    if any(it not in df for it in items):
        raise AlphaInputError("所选测量列不完整，请核对列名与缺失处理。")
    frame = df.copy(deep=False)
    for it in items:
        frame[it] = finite_measurement(df[it])
    return frame


def _confidence(value):
    try:
        scale_stats.tail_area(value)
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AlphaInputError("置信水平必须在 0 和 1 之间。") from exc


def cronbach_alpha(df: pd.DataFrame, items: list, confidence: float = .95,
                   *, full_precision: bool = False) -> ReliabilityResult:
    """
    Cronbach's α 内部一致性信度。
    同一份完整作答用于原始 α、Feldt 区间、更正题总相关及删项后 α。
    """
    import pingouin as pg

    data = prepare_alpha_input(df, items)[items].dropna()
    n_cases, n_items = data.shape

    if n_items < 2:
        raise AlphaInputError("Cronbach's α 至少需要2道题目。")
    if n_cases < 2:
        raise AlphaInputError(f"Cronbach's α 至少需要2份完整作答，当前只有 {n_cases} 份。")
    from .alpha_scores import alpha_values
    from .matrix_pair import matrix_mean

    confidence = _confidence(confidence)
    try:
        fit = alpha_values(data, confidence)
    except ValueError as exc:
        raise AlphaInputError(str(exc)) from exc
    alpha, ci = fit["estimate"], fit["limits"]
    # The legacy API reports Pingouin's three-place interval. Use the same
    # centered units for that independent check. Summing covariances is
    # unreliable when the items nearly cancel, so use the score variance there.
    if fit["well_conditioned"]:
        relative = pd.DataFrame(fit["deltas"])
        check, interval = (pg.cronbach_alpha(relative) if confidence == .95 else
                           pg.cronbach_alpha(relative, ci=confidence))
        if not np.isfinite(check) or not np.isfinite(interval).all():
            raise AlphaInputError("无法估计 Cronbach's α 或其置信区间，请核对题项取值。")
        if not full_precision:
            alpha, ci = min(1., float(check)), interval
        elif not np.isclose(alpha, check, rtol=1e-8, atol=1e-10):
            raise AlphaInputError("两种计算的 α 不一致，请检查题目总分和计分精度。")
    detail = pd.DataFrame({
        "题目": list(data.columns),
        "M": [matrix_mean(data[col]) for col in data],
        "SD": fit["items"][:, 0],
        "题总相关(CITC)": fit["items"][:, 1],
        "删除后α": fit["items"][:, 2],
    })
    # Keep the original, rounded table for compatibility with saved reports.
    item_stats_df = detail.copy()
    for field, places in (("M", 2), ("SD", 2), ("题总相关(CITC)", 3), ("删除后α", 3)):
        rounded = [round(float(v), places) for v in detail[field]]
        if places == 3:
            rounded = [v if abs(r) in (.3, .6, .7, .8, .9, 1.) and r != v else r
                       for r, v in zip(rounded, detail[field])]
        item_stats_df[field] = rounded

    # 质量警告
    warning = ""
    if item_stats_df["题总相关(CITC)"].isna().any():
        warning += "⚠ 题项或其余题目总分没有变异时，题总相关无法估计。"
    if item_stats_df["删除后α"].isna().any():
        warning += "删项后不足两题或剩余总分没有变异时，无法估计删除后α。"
    low_citc = detail[detail["题总相关(CITC)"] < 0.30]
    if len(low_citc) > 0:
        warning += f"⚠ {', '.join(map(str, low_citc['题目']))} 的题总相关<0.30，请结合反向计分和题意核查。"
    if alpha < 0.60:
        warning += f"⚠ α={retest_text(alpha, 4)} 低于可接受水平（0.60）。"
    elif alpha < 0.70:
        warning += f"α={retest_text(alpha, 4)} 处于探索性研究的可接受边界（0.60-0.70）。"

    return ReliabilityResult(
        test_type="cronbach_alpha",
        alpha=round(alpha, 3), raw_estimate=alpha,
        confidence_level=confidence, ci_method="Feldt ",
        ci_lower=float(ci[0]) if full_precision else round(float(ci[0]), 3),
        ci_upper=float(ci[1]) if full_precision else round(float(ci[1]), 3),
        n_items=n_items,
        n_cases=n_cases,
        item_stats=item_stats_df,
        raw_item_stats=detail,
        warning=warning,
    )


def split_half_reliability(df: pd.DataFrame, items: list, confidence: float = .95,
                           *, full_precision: bool = False) -> ReliabilityResult:
    """
    分半信度（奇偶分半 + Spearman-Brown 校正）。
    近似置信区间由分半总分相关的 Fisher-z 区间经 Spearman-Brown 变换。
    """
    confidence = _confidence(confidence)
    if len(items) < 4:
        raise ValueError("分半信度至少需要 4 道题目。")
    data = prepare_scale_input(df, items)[items].dropna()
    n_cases, n_items = data.shape
    if n_cases < 4:
        raise ValueError("分半信度的置信区间至少需要4份完整作答。")

    from .split_scores import split_estimates

    r_half, sb_r, ci_lower, ci_upper, *_ = split_estimates(data, confidence)
    if not full_precision:  # Preserve the rounded direct-call interval.
        ci_lower, ci_upper = round(ci_lower, 3), round(ci_upper, 3)
    warning = "" if sb_r >= thresholds.SPLIT_HALF.good else (
        f"⚠ 分半信度={sb_r:.4f}，低于可接受水平（{thresholds.SPLIT_HALF.good}）。")
    if n_items % 2:
        warning += "奇偶两半题数不等，Spearman-Brown 等长校正仅为近似。"

    return ReliabilityResult(
        test_type="split_half", alpha=round(sb_r, 3), raw_estimate=float(sb_r),
        ci_lower=ci_lower, ci_upper=ci_upper,
        n_items=n_items, n_cases=n_cases, split_half_r=r_half,
        warning=warning, confidence_level=confidence, ci_method="Fisher z / Spearman-Brown",
    )


def mcdonald_omega(df: pd.DataFrame, items: list, n_bootstrap: int = 500,
                   random_state: int = 42, confidence: float = .95) -> ReliabilityResult:
    """标准化单因子 ML 载荷的 ω，按被试整行重抽并重新拟合。"""
    confidence = _confidence(confidence)
    for number, name in ((n_bootstrap, "重抽次数"), (random_state, "随机种子")):
        if not isinstance(number, Integral) or isinstance(number, bool) or number < 0:
            raise ValueError(f"{name}必须是非负整数。")
    data = prepare_scale_input(df, items)[items].dropna()
    n_cases, n_items = data.shape
    if n_items < 3:
        raise ValueError("McDonald's ω 至少需要 3 道题目。")
    if n_cases < 50:
        raise ValueError(f"样本量过小（n={n_cases}），ω 估计不稳定。建议 n ≥ 100。")
    x = data.to_numpy(dtype=float)
    try:
        omega, boundary = scale_stats.omega_fit(x)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError("无法估计 McDonald's ω，请检查常量题、完全共线和单因子模型收敛情况。") from exc
    rng = np.random.default_rng(random_state)
    samples = []
    for _ in range(n_bootstrap):
        try:
            draw = x[rng.integers(0, n_cases, size=n_cases)]
            samples.append(scale_stats.omega_fit(draw)[0])
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    lo, hi = scale_stats.omega_limits(samples, n_bootstrap, confidence)
    warning = ""
    if omega < thresholds.OMEGA.acceptable:
        warning = f"⚠ ω={retest_text(omega,4)} 低于可接受水平（{thresholds.OMEGA.acceptable}）。"
    elif omega < thresholds.OMEGA.good:
        warning = f"ω={retest_text(omega,4)} 处于探索性研究的可接受边界。"
    if boundary:
        warning += "单因子模型的独特性达到下界，请检查模型是否适用。"
    if len(samples) < n_bootstrap or (n_bootstrap and lo is None):
        warning += f"有效重抽 {len(samples)}/{n_bootstrap} 次。"
    if n_bootstrap and lo is None:
        warning += "有效次数不足或分位数重合，未报告区间。"
    elif lo is not None and len(samples) * (1 - confidence) / 2 < 10:
        warning += "每侧尾部的预期重抽次数不足 10 次，区间端点可能不稳定。"
    return ReliabilityResult(
        test_type="mcdonald_omega", alpha=round(omega, 3), omega_value=omega,
        raw_estimate=omega, ci_lower=lo, ci_upper=hi, n_items=n_items, n_cases=n_cases,
        confidence_level=confidence, ci_method="Bootstrap 百分位法 ", warning=warning,
        rating_columns=list(items),
        bootstrap_requested=int(n_bootstrap), bootstrap_valid=len(samples), bootstrap_seed=int(random_state),
    )


# ===========================================================================
# v3.7 新增：组合信度 CR (Composite Reliability)
# ===========================================================================
def composite_reliability(df: pd.DataFrame, factors: Dict[str, List[str]]) -> ReliabilityResult:
    """
    组合信度 CR（基于多因子模型的标准化载荷）。

    公式：CR_f = (Σλ)² / [(Σλ)² + Σ(1 - λ²)]，按因子分别计算。

    输入 factors: {"因子名1": ["item1", "item2"], "因子名2": ["item3", ...]}

    适用于结构方程模型（SEM）的测量模型评估。
    返回 ReliabilityResult.cr_per_factor = {因子: CR}，alpha 字段填均值。
    """
    ensure_sklearn_compat()
    from factor_analyzer import FactorAnalyzer

    all_items = [it for items in factors.values() for it in items]
    data = df[all_items].apply(finite_measurement).dropna()
    n_cases = len(data)

    if n_cases < 50:
        raise ValueError(f"样本量过小（n={n_cases}），CR 估计不稳定。建议 n ≥ 100。")

    cr_per_factor: Dict[str, float] = {}
    item_rows = []
    for fname, items in factors.items():
        if len(items) < 2:
            continue
        sub = data[items]
        # 单因子 ML 提取
        fa = FactorAnalyzer(n_factors=1, rotation=None, method="ml")
        fa.fit(sub)
        loadings = fa.loadings_.flatten()
        sum_l = float(np.sum(loadings))
        sum_uniq = float(np.sum(1 - loadings ** 2))
        denom = sum_l ** 2 + sum_uniq
        if not np.isfinite(denom) or denom <= 0:
            raise ValueError("组合信度无法估计，请核对因子载荷。")
        cr = (sum_l ** 2) / denom
        cr_per_factor[fname] = round(cr, 3)
        for it, lam in zip(items, loadings):
            item_rows.append({
                "因子": fname,
                "题目": it,
                "标准化载荷": round(float(lam), 3),
                "误差方差": round(1 - float(lam) ** 2, 3),
            })

    if not cr_per_factor:
        raise ValueError("组合信度至少需要一个包含两道或更多题目的因子。")
    mean_cr = round(float(np.mean(list(cr_per_factor.values()))), 3)

    warnings = []
    for f, cr in cr_per_factor.items():
        if cr < 0.70:
            warnings.append(f"⚠ 因子「{f}」的 CR={cr} 低于推荐阈值 0.70。")

    return ReliabilityResult(
        test_type="composite_reliability",
        alpha=mean_cr,                # 显示均值作为主指标
        ci_lower=None,
        ci_upper=None,
        n_items=len(all_items),
        n_cases=n_cases,
        cr_per_factor=cr_per_factor,
        item_stats=pd.DataFrame(item_rows) if item_rows else None,
        warning=" ".join(warnings),
    )


# ===========================================================================
# v3.7 新增：ICC 组内相关系数（评分者一致性 / 重测）
# ===========================================================================
def intraclass_correlation(df: pd.DataFrame, raters: list,
                            icc_type: str = "ICC2", confidence: float = .95) -> ReliabilityResult:
    """
    组内相关系数（Intraclass Correlation Coefficient）。

    输入 raters: 列名列表，每列代表一个评分者对所有 target 的评分（wide format）。
    输出包含 6 种 ICC 中指定类型的估计：
      - ICC1: 单评分者绝对一致性（随机效应）
      - ICC2: 单评分者绝对一致性（双向随机）
      - ICC3: 单评分者一致性（不含 rater 主效应）
      - ICC1k/ICC2k/ICC3k: 对应的多评分者均值版本

    icc_type 接受 "ICC1"/"ICC2"/"ICC3"/"ICC1k"/"ICC2k"/"ICC3k"。
    """
    if len(raters) < 2:
        raise ValueError("ICC 至少需要 2 个评分者列。")
    confidence = _confidence(confidence)
    aliases = {"ICC(1,1)": "ICC1", "ICC(A,1)": "ICC2", "ICC(C,1)": "ICC3",
               "ICC(1,k)": "ICC1k", "ICC(A,k)": "ICC2k", "ICC(C,k)": "ICC3k"}
    kind = aliases.get(icc_type, icc_type)
    if kind not in aliases.values():
        raise ValueError("请选择 ICC1、ICC2、ICC3 及其均值形式 ICC1k、ICC2k 或 ICC3k。")
    data = prepare_scale_input(df, raters)[raters].dropna()
    if len(data) < 2:
        raise ValueError("ICC 至少需要 2 个完整评分对象。")
    try:
        value, lo, hi = agreement_stats.icc_interval(data.to_numpy(dtype=float), kind, confidence)
    except ValueError as exc:
        raise ValueError("无法估计 ICC，请核对评分的变异及评分者均值的方差。") from exc
    design = {"ICC1": "单向随机效应，绝对一致", "ICC2": "双向随机效应，绝对一致",
              "ICC3": "双向混合效应，相对一致"}[kind.rstrip("k")]
    design += f"，{len(raters)} 人均分" if kind.endswith("k") else "，单次评分"
    warning = ""
    if lo is None:
        warning = "方差处于边界或区间变换无定义，未估计置信区间。"
    if value < .50:
        warning += "评分一致性偏低，请核对评分规则与个体差异。"
    return ReliabilityResult(
        test_type="icc", alpha=round(value, 3), raw_estimate=value,
        ci_lower=lo, ci_upper=hi, ci_method="F 分布法 " if lo is not None else "",
        confidence_level=confidence, n_items=len(raters), n_cases=len(data),
        icc_value=round(value, 3), icc_type=kind, warning=warning, agreement_design=design,
        rating_columns=list(raters),
    )


# ===========================================================================
# v3.7 新增：重测信度 test-retest
# ===========================================================================
def test_retest_reliability(df: pd.DataFrame, time1_col: str, time2_col: str, confidence: float = .95) -> ReliabilityResult:
    """
    重测信度：两次测量的 Pearson r + Fisher z 区间。

    输入：单个量表总分（或单题）的两次测量列。
    """
    if time1_col == time2_col:
        raise ValueError("重测信度需要两个不同的测量列。")
    confidence = _confidence(confidence)
    cols = [time1_col, time2_col]
    data = prepare_scale_input(df, cols)[cols].dropna()
    n_cases = len(data)

    if n_cases < 10:
        raise ValueError(f"样本量过小（n={n_cases}），重测信度不可靠。")

    if (data.nunique() < 2).any():
        raise ValueError("至少一次测量没有变异，无法估计重测信度。")
    from .matrix_pair import matrix_pair

    r, _ = matrix_pair(data[time1_col], data[time2_col], "pearson")
    if not np.isfinite(r):
        raise ValueError("两次测量的相关无法估计，请核对测量取值。")
    r = float(r)

    _, ci_lower, ci_upper = scale_stats.correlation_limits(r, n_cases, confidence)
    if r >= 0.80:
        warning = ""
    elif r >= 0.70:
        warning = f"r={retest_text(r, 4)}：可接受的重测信度（0.70-0.80）。"
    else:
        warning = f"⚠ 重测 r={retest_text(r, 4)} 偏低，时间稳定性不足。"

    return ReliabilityResult(
        test_type="test_retest", alpha=round(r, 3), raw_estimate=r,
        confidence_level=confidence, ci_method="Fisher z ",
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n_items=2,
        n_cases=n_cases,
        test_retest_r=r,
        rating_columns=cols,
        warning=warning,
    )


# ===========================================================================
# v3.7 新增：Cohen's κ 评分者一致性（两评分者）
# ===========================================================================
def prepare_ratings(df, raters):
    """Keep labels intact. Empty cells and non-finite numeric codes are missing."""
    if (not pd.Index(raters).is_unique or df.columns[df.columns.isin(raters)].has_duplicates
            or any(c not in df for c in raters)):
        raise AlphaInputError("评分者列必须存在且不能重复。")
    frame = df.copy(deep=False)
    for name in raters:
        series = df[name]
        invalid = series.astype(object).map(
            lambda x: (isinstance(x, str) and not x.strip()) or
                      (isinstance(x, Real) and not isfinite(x)))
        frame[name] = series.mask(invalid)
    return frame


def _rating_codes(data, order=None):
    observed = pd.unique(data.to_numpy(dtype=object).ravel()).tolist()
    if len(observed) < 2:
        raise ValueError("所有评分只有一个类别，无法估计 κ。")
    if order is not None and len(order):
        levels = list(order)
        if not pd.Index(levels).is_unique or not set(observed).issubset(levels):
            raise ValueError("类别顺序不得重复，必须包含全部有效类别。")
    else:
        ordered = [list(c.cat.categories) for _, c in data.items()
                   if isinstance(c.dtype, pd.CategoricalDtype) and c.cat.ordered]
        if ordered:
            levels = ordered[0]
            if any(other != levels for other in ordered) or not set(observed).issubset(levels):
                raise ValueError("评分列的类别顺序不一致，请明确指定统一的类别顺序。")
        else:
            try:
                levels = sorted(observed)
            except TypeError as exc:
                raise ValueError("类别编码混用了不同类型，请统一后再分析。") from exc
    if any(pd.isna(v) or (isinstance(v, str) and not v.strip()) for v in levels):
        raise ValueError("类别顺序中不能包含空值。")
    codes = np.column_stack([pd.Categorical(col, categories=levels).codes for _, col in data.items()])
    if (codes < 0).any():
        raise ValueError("存在未编码的评分。")
    return codes.astype(np.int64), levels


def cohens_kappa(df: pd.DataFrame, rater1: str, rater2: str,
                 weights: Optional[str] = None, confidence: float = .95,
                 category_order=None) -> ReliabilityResult:
    """两位评分者的 Cohen κ。加权时以指定的等级先后确定距离。"""
    if weights not in (None, "linear", "quadratic"):
        raise ValueError("Cohen's κ 仅支持无权、linear 或 quadratic 权重。")
    if rater1 == rater2:
        raise ValueError("Cohen's κ 需要两个不同的评分者列。")
    confidence = _confidence(confidence)
    raters = [rater1, rater2]
    data = prepare_ratings(df, raters)[raters].dropna()
    if len(data) < 10:
        raise ValueError(f"样本量过小（n={len(data)}），κ 估计不稳定。")
    codes, levels = _rating_codes(data, category_order)
    k = len(levels)
    if k > 1024:
        raise ValueError("评分类别过多，请核对是否误选了个体编号或连续分数。")
    table = np.bincount(codes[:, 0]*k + codes[:, 1], minlength=k*k).reshape(k, k)
    value, lo, hi = agreement_stats.pair_kappa(table, weights, confidence)
    design = {None: "无权", "linear": "线性加权", "quadratic": "二次加权"}[weights]
    warning = ""
    if weights and (category_order is None or len(category_order) == 0) and not any(
            isinstance(col.dtype, pd.CategoricalDtype) and col.cat.ordered for _, col in data.items()):
        warning = "使用类别自然排序计算权重，请核对是否符合实际等级顺序。"
    if value < .4:
        warning += "请核对评分标准与类别分布。"
    if lo is None:
        warning += "渐近标准误为零或不可估计，未报告区间。"
    elif lo < -1 or hi > 1:
        warning += "渐近区间超出 κ 的理论范围，保留原端点并谨慎解释。"
    return ReliabilityResult(
        test_type="cohens_kappa", alpha=round(value, 3), raw_estimate=value,
        ci_lower=None if lo is None else round(lo, 3), ci_upper=None if hi is None else round(hi, 3),
        ci_method="渐近正态近似 " if lo is not None else "", confidence_level=confidence,
        n_items=2, n_cases=len(data), kappa_value=round(value, 3), kappa_method="cohen",
        kappa_weights=weights, category_order=levels, agreement_design=design, warning=warning,
        rating_columns=raters, rating_totals=(table.sum(0) + table.sum(1)).tolist(),
    )


def fleiss_kappa(df: pd.DataFrame, raters: list) -> ReliabilityResult:
    """Fleiss κ 使用同一批完整分类评分，仅提供点估计。"""
    if len(raters) < 3:
        raise ValueError("Fleiss' κ 需要至少 3 个评分者。建议两人一致用 Cohen's κ。")
    data = prepare_ratings(df, raters)[raters].dropna()
    if len(data) < 10:
        raise ValueError(f"样本量过小（n={len(data)}），Fleiss' κ 估计不稳定。")
    codes, levels = _rating_codes(data)
    value = agreement_stats.multi_kappa(codes)
    return ReliabilityResult(
        test_type="fleiss_kappa", alpha=round(value, 3), raw_estimate=value,
        ci_lower=None, ci_upper=None, n_items=len(raters), n_cases=len(data),
        kappa_value=round(value, 3), kappa_method="fleiss", category_order=levels,
        agreement_design="多评分者无权一致性",
        rating_columns=list(raters), rating_totals=np.bincount(codes.ravel(), minlength=len(levels)).tolist(),
        warning="评分者之间分歧较大，请核对评分标准。" if value < .40 else "",
    )


# ===========================================================================
def item_discrimination_cr(
    df: pd.DataFrame,
    items: list,
    ratio: float = 0.27,
) -> pd.DataFrame:
    """计算量表各题项的决断值（Critical Ratio, CR，高低 27% 极端分组 Welch t 检验）。

    参考：吴明隆 (2010)《问卷统计分析实务》，常规以 |CR| >= 3.0 且 p < .05 视为区分度良好。
    """
    if not items or len(items) < 2:
        raise ValueError("项目区分度分析至少需要 2 道题项。")
    if not (0.05 <= ratio <= 0.45):
        raise ValueError("分组比例 ratio 需在 [0.05, 0.45] 之间（常规为 0.27）。")

    clean = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(clean)
    k_grp = max(2, int(round(n * ratio)))
    if n < 2 * k_grp:
        raise ValueError(f"有效样本量不足（n={n}），无法按 {ratio:.0%} 划分高低分组。")

    total = clean.sum(axis=1)
    order = np.argsort(total.to_numpy(dtype=float))
    low_idx = order[:k_grp]
    high_idx = order[-k_grp:]

    rows = []
    for col in items:
        vals = clean[col].to_numpy(dtype=float)
        low_vals = vals[low_idx]
        high_vals = vals[high_idx]
        m_low = float(np.mean(low_vals))
        m_high = float(np.mean(high_vals))
        diff = m_high - m_low
        t_stat, p_val = stats.ttest_ind(high_vals, low_vals, equal_var=False)
        if not np.isfinite(t_stat):
            t_stat, p_val = 0.0, 1.0
        good = (abs(float(t_stat)) >= 3.0) and (float(p_val) < 0.05)
        rows.append({
            "题项": col,
            "低分组均值": round(m_low, 3),
            "高分组均值": round(m_high, 3),
            "差值": round(diff, 3),
            "CR (t值)": round(float(t_stat), 3),
            "p值": round(float(p_val), 4),
            "区分度判定": "✅ 良好" if good else "⚠ 偏弱",
        })
    return pd.DataFrame(rows)
