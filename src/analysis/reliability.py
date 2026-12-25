"""信度分析：Cronbach's α / 分半信度 / McDonald's ω / 组合信度 CR / ICC / 重测 / κ"""
import logging
from math import isfinite
from numbers import Real
import pandas as pd

from src.analysis import thresholds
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


def cronbach_alpha(df: pd.DataFrame, items: list) -> ReliabilityResult:
    """
    Cronbach's α 内部一致性信度。
    使用 pingouin 计算，同时提供 α-if-item-deleted 和题总相关。
    """
    import pingouin as pg

    data = prepare_alpha_input(df, items)[items].dropna()
    n_cases, n_items = data.shape

    if n_items < 2:
        raise AlphaInputError("Cronbach's α 至少需要2道题目。")
    if n_cases < 2:
        raise AlphaInputError(f"Cronbach's α 至少需要2份完整作答，当前只有 {n_cases} 份。")
    if data.sum(axis=1).nunique() < 2:
        raise AlphaInputError("题目总分没有变异，无法估计 Cronbach's α，请核对计分。")

    # 计算 α
    alpha, ci = pg.cronbach_alpha(data)
    if not np.isfinite(alpha) or not np.isfinite(ci).all():
        raise AlphaInputError("无法估计 Cronbach's α 或其置信区间，请核对题项取值。")
    alpha = round(float(alpha), 3)

    # α-if-item-deleted 和 题总相关
    item_stats_rows = []
    for col in data.columns:
        # α 删除该项后
        remaining = data.drop(columns=col)
        total_without = remaining.sum(axis=1)
        has_variation = total_without.nunique() > 1
        alpha_without = pg.cronbach_alpha(remaining)[0] if n_items > 2 and has_variation else np.nan
        item_total_r = data[col].corr(total_without) if has_variation and data[col].nunique() > 1 else np.nan

        item_stats_rows.append({
            "题目": col,
            "M": round(data[col].mean(), 2),
            "SD": round(data[col].std(), 2),
            "题总相关(CITC)": round(item_total_r, 3),
            "删除后α": round(alpha_without, 3) if np.isfinite(alpha_without) else np.nan,
        })

    item_stats_df = pd.DataFrame(item_stats_rows)

    # 质量警告
    warning = ""
    if item_stats_df["题总相关(CITC)"].isna().any():
        warning += "⚠ 题项或其余题目总分没有变异时，题总相关无法估计。"
    if item_stats_df["删除后α"].isna().any():
        warning += "删项后不足两题或剩余总分没有变异时，无法估计删除后α。"
    low_citc = item_stats_df[item_stats_df["题总相关(CITC)"] < 0.30]
    if len(low_citc) > 0:
        warning += f"⚠ {', '.join(map(str, low_citc['题目']))} 的题总相关<0.30，建议考虑删除。"
    if alpha < 0.60:
        warning += f"⚠ α={alpha} 低于可接受水平（0.60）。"
    elif alpha < 0.70:
        warning += f"α={alpha} 处于探索性研究的可接受边界（0.60-0.70）。"

    return ReliabilityResult(
        test_type="cronbach_alpha",
        alpha=alpha,
        ci_lower=round(float(ci[0]), 3),
        ci_upper=round(float(ci[1]), 3),
        n_items=n_items,
        n_cases=n_cases,
        item_stats=item_stats_df,
        warning=warning,
    )


def split_half_reliability(df: pd.DataFrame, items: list) -> ReliabilityResult:
    """
    分半信度（奇偶分半 + Spearman-Brown 校正）。
    近似 95% CI：分半总分相关的 Fisher-z 区间经 Spearman-Brown 变换。
    """
    data = df[items].apply(finite_measurement).dropna()
    n_cases, n_items = data.shape
    if n_cases < 4:
        raise ValueError("分半信度的置信区间至少需要4份完整作答。")

    # 奇偶分半
    odd_items = [items[i] for i in range(0, len(items), 2)]
    even_items = [items[i] for i in range(1, len(items), 2)]

    odd_sum = data[odd_items].sum(axis=1)
    even_sum = data[even_items].sum(axis=1)

    # 两半之间的 Pearson 相关
    if odd_sum.nunique() < 2 or even_sum.nunique() < 2:
        raise ValueError("至少有一半的总分没有变异，无法估计分半信度。")
    r_half, _ = stats.pearsonr(odd_sum, even_sum)
    if not np.isfinite(r_half):
        raise ValueError("两半总分的相关无法估计，请核对题项取值。")

    # Spearman-Brown 校正
    if 1 + r_half <= np.finfo(float).eps:
        raise ValueError("两半总分完全反向相关，Spearman-Brown 校正无定义；请核对反向计分。")
    sb_r = 2 * r_half / (1 + r_half)
    if r_half == 1:
        ci_lower = ci_upper = 1.0
    else:
        z = np.arctanh(r_half)
        margin = stats.norm.ppf(0.975) / np.sqrt(n_cases - 3)
        # 对 Fisher z 端点做 2*tanh(z)/(1+tanh(z))；指数形式避免近 -1 时舍入为零分母。
        ci_lower, ci_upper = -np.expm1(-2 * np.array([z - margin, z + margin]))

    return ReliabilityResult(
        test_type="split_half",
        alpha=round(sb_r, 3),
        ci_lower=round(float(ci_lower), 3),
        ci_upper=round(float(ci_upper), 3),
        n_items=n_items,
        n_cases=n_cases,
        split_half_r=round(r_half, 3),
        warning="" if sb_r >= thresholds.SPLIT_HALF.good else (
            f"⚠ 分半信度={sb_r:.3f}，低于可接受水平（{thresholds.SPLIT_HALF.good}）。"),
    )


# ===========================================================================
# v3.7 新增：McDonald's ω 综合信度
# ===========================================================================
def mcdonald_omega(df: pd.DataFrame, items: list,
                   n_bootstrap: int = 500, random_state: int = 42) -> ReliabilityResult:
    """
    McDonald's ω 综合信度（基于单因子模型的标准化载荷）。

    公式：ω = (Σλᵢ)² / [(Σλᵢ)² + Σ(1 - λᵢ²)]

    比 Cronbach's α 更稳健，不要求 tau-equivalence。
    用 bootstrap 估计 95% CI。
    """
    from factor_analyzer import FactorAnalyzer

    data = df[items].apply(finite_measurement).dropna()
    n_cases, n_items = data.shape

    if n_items < 3:
        raise ValueError("McDonald's ω 至少需要 3 道题目。")
    if n_cases < 50:
        raise ValueError(f"样本量过小（n={n_cases}），ω 估计不稳定。建议 n ≥ 100。")

    def _compute_omega(d):
        fa = FactorAnalyzer(n_factors=1, rotation=None, method="ml")
        fa.fit(d)
        loadings = fa.loadings_.flatten()
        sum_lambda = float(np.sum(loadings))
        sum_uniqueness = float(np.sum(1 - loadings ** 2))
        denom = sum_lambda ** 2 + sum_uniqueness
        if not np.isfinite(denom) or denom <= 0:
            raise ValueError("无法估计 McDonald's ω，请核对因子载荷。")
        return (sum_lambda ** 2) / denom

    omega = _compute_omega(data)

    # bootstrap CI
    rng = np.random.default_rng(random_state)
    boot_omegas = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n_cases, size=n_cases, replace=True)
        try:
            boot_omegas.append(_compute_omega(data.iloc[idx]))
        except Exception as exc:
            logger.debug("bootstrap omega 计算失败，跳过该次: %s", exc)
            continue
    ci_lower = ci_upper = None
    if len(boot_omegas) >= 2:
        lo, hi = np.percentile(boot_omegas, [2.5, 97.5])
        if lo < hi:
            ci_lower, ci_upper = round(float(lo), 3), round(float(hi), 3)
            if ci_lower == ci_upper:
                ci_lower, ci_upper = float(lo), float(hi)

    omega = round(omega, 3)

    warning = ""
    if omega < thresholds.OMEGA.acceptable:
        warning = f"⚠ ω={omega} 低于可接受水平（{thresholds.OMEGA.acceptable}）。"
    elif omega < thresholds.OMEGA.good:
        warning = f"ω={omega} 处于探索性研究的可接受边界（{thresholds.OMEGA.acceptable}-{thresholds.OMEGA.good}）。"

    return ReliabilityResult(
        test_type="mcdonald_omega",
        alpha=omega,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        n_items=n_items,
        n_cases=n_cases,
        omega_value=omega,
        warning=warning,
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
                            icc_type: str = "ICC2") -> ReliabilityResult:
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
    import pingouin as pg

    if len(raters) < 2:
        raise ValueError("ICC 至少需要 2 个评分者列。")

    data = df[raters].apply(finite_measurement).dropna()
    n_cases = len(data)

    # 每行都是独立受试，不让重复的索引值合并不同受试，或与评分者列名冲突。
    long_df = pd.DataFrame({
        "target": np.repeat(np.arange(n_cases), len(raters)),
        "rater": np.tile(np.arange(len(raters)), n_cases),
        "rating": data.to_numpy().ravel(),
    })
    icc_df = pg.intraclass_corr(data=long_df, targets="target",
                                 raters="rater", ratings="rating", nan_policy="omit")

    # pingouin 返回 6 行，Type 列实际格式为 ICC(1,1)/ICC(A,1)/ICC(C,1)/ICC(1,k)/ICC(A,k)/ICC(C,k)
    # 映射到常用命名 ICC1/ICC2/ICC3/ICC1k/ICC2k/ICC3k
    icc_alias = {
        "ICC1": "ICC(1,1)", "ICC2": "ICC(A,1)", "ICC3": "ICC(C,1)",
        "ICC1k": "ICC(1,k)", "ICC2k": "ICC(A,k)", "ICC3k": "ICC(C,k)",
    }
    target_type = icc_alias.get(icc_type, icc_type)
    sel = icc_df[icc_df["Type"] == target_type]
    if sel.empty:
        raise ValueError(f"未找到 ICC 类型 {icc_type}。可选: ICC1/ICC2/ICC3/ICC1k/ICC2k/ICC3k")

    row = sel.iloc[0]
    icc = round(float(row["ICC"]), 3)
    if not np.isfinite(icc):
        raise ValueError("无法估计 ICC，请核对评分的变异。")
    # pingouin 不同版本可能用 'CI95' 或 'CI95%'
    ci = row.get("CI95", row.get("CI95%", None))
    if ci is not None and hasattr(ci, "__len__") and len(ci) >= 2:
        ci_lower = round(float(ci[0]), 3)
        ci_upper = round(float(ci[1]), 3)
    else:
        ci_lower = ci_upper = None

    if icc >= 0.90:
        warning = ""
    elif icc >= 0.75:
        warning = f"ICC={icc}：良好的评分者一致性（0.75-0.90）。"
    elif icc >= 0.50:
        warning = f"⚠ ICC={icc}：中等一致性（0.50-0.75），建议加强评分员训练。"
    else:
        warning = f"⚠ ICC={icc}：一致性较差（<0.50），结果不可靠。"

    return ReliabilityResult(
        test_type="icc",
        alpha=icc,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        n_items=len(raters),
        n_cases=n_cases,
        icc_value=icc,
        icc_type=icc_type,
        warning=warning,
    )


# ===========================================================================
# v3.7 新增：重测信度 test-retest
# ===========================================================================
def test_retest_reliability(df: pd.DataFrame, time1_col: str, time2_col: str) -> ReliabilityResult:
    """
    重测信度：两次测量的 Pearson r + Fisher Z 95% CI。

    输入：单个量表总分（或单题）的两次测量列。
    """
    if time1_col == time2_col:
        raise ValueError("重测信度需要两个不同的测量列。")
    data = df[[time1_col, time2_col]].apply(finite_measurement).dropna()
    n_cases = len(data)

    if n_cases < 10:
        raise ValueError(f"样本量过小（n={n_cases}），重测信度不可靠。")

    if (data.nunique() < 2).any():
        raise ValueError("至少一次测量没有变异，无法估计重测信度。")
    r, _ = stats.pearsonr(data[time1_col], data[time2_col])
    if not np.isfinite(r):
        raise ValueError("两次测量的相关无法估计，请核对测量取值。")
    r = float(r)

    # Fisher Z 转换 95% CI
    if abs(r) < 1.0:
        z = 0.5 * np.log((1 + r) / (1 - r))
        se = 1.0 / np.sqrt(n_cases - 3) if n_cases > 3 else 0.0
        z_lower = z - 1.96 * se
        z_upper = z + 1.96 * se
        ci_lower = (np.exp(2 * z_lower) - 1) / (np.exp(2 * z_lower) + 1)
        ci_upper = (np.exp(2 * z_upper) - 1) / (np.exp(2 * z_upper) + 1)
    else:
        ci_lower = ci_upper = r

    r = round(r, 3)
    if r >= 0.80:
        warning = ""
    elif r >= 0.70:
        warning = f"r={r}：可接受的重测信度（0.70-0.80）。"
    else:
        warning = f"⚠ 重测 r={r} 偏低，时间稳定性不足。"

    return ReliabilityResult(
        test_type="test_retest",
        alpha=r,
        ci_lower=round(float(ci_lower), 3),
        ci_upper=round(float(ci_upper), 3),
        n_items=2,
        n_cases=n_cases,
        test_retest_r=r,
        warning=warning,
    )


# ===========================================================================
# v3.7 新增：Cohen's κ 评分者一致性（两评分者）
# ===========================================================================
def cohens_kappa(df: pd.DataFrame, rater1: str, rater2: str,
                  weights: Optional[str] = None) -> ReliabilityResult:
    """
    Cohen's κ：两个评分者对相同 N 个目标的分类一致性。

    weights: None（无权 κ）/ "linear" / "quadratic"（有序分类用加权 κ）
    """
    from sklearn.metrics import confusion_matrix
    from statsmodels.stats.inter_rater import cohens_kappa as estimate_kappa

    if weights not in (None, "linear", "quadratic"):
        raise ValueError("Cohen's κ 仅支持无权、linear 或 quadratic 权重。")
    if rater1 == rater2:
        raise ValueError("Cohen's κ 需要两个不同的评分者列。")

    data = df[[rater1, rater2]].dropna()
    n_cases = len(data)

    if n_cases < 10:
        raise ValueError(f"样本量过小（n={n_cases}），κ 估计不稳定。")

    # 沿用 sklearn 的类别排序，按同一张列联表估计 κ 和渐近方差。
    if pd.concat([data[rater1], data[rater2]]).nunique() < 2:
        raise ValueError("所有评分只有一个类别，无法估计 Cohen's κ。")
    table = confusion_matrix(data[rater1], data[rater2])
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = estimate_kappa(table, wt=weights)
    kappa = float(estimate.kappa)
    if not np.isfinite(kappa):
        raise ValueError("无法估计 Cohen's κ，请核对评分分布。")
    ci_lower = ci_upper = None
    if np.isfinite([estimate.kappa_low, estimate.kappa_upp]).all() and estimate.std_kappa > 0:
        ci_lower = round(float(estimate.kappa_low), 3)
        ci_upper = round(float(estimate.kappa_upp), 3)

    kappa = round(kappa, 3)
    # Landis & Koch (1977) 解读
    if kappa >= 0.81:
        level = "几乎完美"
    elif kappa >= 0.61:
        level = "高度一致"
    elif kappa >= 0.41:
        level = "中等一致"
    elif kappa >= 0.21:
        level = "尚可"
    elif kappa >= 0.0:
        level = "微弱一致"
    else:
        level = "比偶然还差"

    warning = f"κ={kappa}：{level}（Landis & Koch 1977）。"
    if kappa < 0.40:
        warning = "⚠ " + warning + " 请核对评分标准与类别分布。"

    return ReliabilityResult(
        test_type="cohens_kappa",
        alpha=kappa,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        ci_method="渐近正态近似" if ci_lower is not None else "",
        n_items=2,
        n_cases=n_cases,
        kappa_value=kappa,
        kappa_method="cohen",
        warning=warning,
    )


# ===========================================================================
# v3.7 新增：Fleiss' κ 多评分者一致性
# ===========================================================================
def fleiss_kappa(df: pd.DataFrame, raters: list) -> ReliabilityResult:
    """
    Fleiss' κ：3 个或更多评分者对相同 N 个目标的分类一致性。

    输入 wide format：每行=1 个目标，每列=1 个评分者的分类标签。
    内部转 (n_targets, n_categories) 矩阵后调用 statsmodels.stats.inter_rater.fleiss_kappa。
    """
    from statsmodels.stats.inter_rater import fleiss_kappa as _fleiss_kappa, aggregate_raters

    if len(raters) < 3:
        raise ValueError("Fleiss' κ 需要至少 3 个评分者。建议两人一致用 Cohen's κ。")
    if len(set(raters)) != len(raters):
        raise ValueError("Fleiss' κ 评分者列不能重复。")

    data = df[raters].dropna()
    n_cases = len(data)

    if n_cases < 10:
        raise ValueError(f"样本量过小（n={n_cases}），Fleiss' κ 估计不稳定。")

    # aggregate_raters → (table, categories)
    table, _categories = aggregate_raters(data.values)
    if table.shape[1] < 2:
        raise ValueError("所有评分只有一个类别，无法估计 Fleiss' κ。")
    kappa = float(_fleiss_kappa(table, method="fleiss"))
    if not np.isfinite(kappa):
        raise ValueError("无法估计 Fleiss' κ，请核对评分分布。")

    kappa = round(kappa, 3)
    if kappa >= 0.81:
        level = "几乎完美"
    elif kappa >= 0.61:
        level = "高度一致"
    elif kappa >= 0.41:
        level = "中等一致"
    elif kappa >= 0.21:
        level = "尚可"
    elif kappa >= 0:
        level = "微弱"
    else:
        level = "比偶然还差"

    warning = f"Fleiss' κ={kappa}：{level}（Landis & Koch 1977）。"
    if kappa < 0.40:
        warning = "⚠ " + warning + " 评分员之间分歧较大。"

    return ReliabilityResult(
        test_type="fleiss_kappa",
        alpha=kappa,
        ci_lower=None,  # 当前 statsmodels 只提供点估计
        ci_upper=None,
        n_items=len(raters),
        n_cases=n_cases,
        kappa_value=kappa,
        kappa_method="fleiss",
        warning=warning,
    )


# ===========================================================================
# v6.0 新增：决断值（CR / 极端分组法项目区分度分析）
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
