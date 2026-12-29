"""效度分析：CVI / AVE / Fornell-Larcker / HTMT / 效标 / 已知组别

v3.7 新增模块。EFA 仍在 factor_analysis.py，CFA 仍在 cfa.py（CFA 内部已整合 AVE/CR/HTMT）。
"""
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional, Dict, List


@dataclass
class ValidityResult:
    """效度分析结果"""
    test_type: str           # cvi / ave / discriminant_fl / discriminant_htmt / criterion_validity / known_groups_validity
    main_value: float = 0.0  # 主指标（CVI / AVE 均值 / HTMT 最大值 / r / 检验统计量）
    detail: Optional[pd.DataFrame] = None
    interpretation: str = ""
    warning: str = ""
    # 类型专属字段
    fornell_larcker_pass: Optional[bool] = None
    criterion_r: Optional[float] = None
    criterion_p: Optional[float] = None
    criterion_ci_lower: Optional[float] = None
    criterion_ci_upper: Optional[float] = None
    known_groups_stat: Optional[float] = None     # t 或 F
    known_groups_p: Optional[float] = None
    known_groups_test: str = ""                    # "ttest" / "anova"
    known_groups_effect_size: Optional[float] = None
    known_groups_effect_name: str = ""             # "Cohen's d" / "η²"
    n_cases: int = 0
    criterion_confidence: float = .95
    htmt_threshold: float = .85


# ===========================================================================
# 1. 内容效度指数 CVI
# ===========================================================================
def content_validity_index(ratings_df: pd.DataFrame) -> ValidityResult:
    """
    内容效度指数（Content Validity Index）。

    输入：题目 × 专家评分矩阵，每个评分为 1-4 的 Likert（1=不相关，4=非常相关）。
    - 行：题目（index 为题目名）
    - 列：专家（每列一个专家）

    输出：
    - I-CVI 每题：≥3 分的专家比例（推荐 ≥ 0.78，n_experts ≥ 6 时）
    - S-CVI/Ave：所有 I-CVI 的均值（推荐 ≥ 0.90）
    - 修正版 κ*（Polit & Beck 2007）：扣除偶然一致性
    """
    if ratings_df.empty:
        raise ValueError("评分矩阵为空。")

    n_experts = ratings_df.shape[1]
    if n_experts < 3:
        raise ValueError(f"CVI 至少需要 3 位专家，当前 {n_experts}。建议 ≥ 6。")

    from decimal import Decimal, InvalidOperation
    from math import comb
    from .thresholds import ICVI, SCVI

    if not ratings_df.columns.is_unique:
        raise ValueError("专家列名重复，请确保每位专家只有一列。")

    # Count votes by row position. Item labels need not be strings or unique.
    def rating(value):
        if isinstance(value, str) and "_" not in value:
            try:
                value = Decimal(value.strip())
            except InvalidOperation:
                value = None
        if (isinstance(value, (bool, np.bool_, np.timedelta64))
                or not isinstance(value, (int, float, np.integer, np.floating, Decimal))
                or (isinstance(value, Decimal) and not value.is_finite())
                or value not in (1, 2, 3, 4)):
            raise ValueError("CVI 评分必须为 1 至 4 的整数，不能有缺失、布尔值或其他无效评分。")
        return int(value)

    high_relevance = np.zeros(len(ratings_df), dtype=np.int64)
    for _, column in ratings_df.items():
        high_relevance += np.fromiter(
            (rating(value) >= 3 for value in column), dtype=bool, count=len(column)
        )
    i_cvi = high_relevance / n_experts
    # Divide integers before conversion to float. C(n, a) alone can overflow.
    denominator = 1 << n_experts
    chance = {int(a): comb(n_experts, int(a)) / denominator for a in np.unique(high_relevance)}
    pc = np.array([chance[a] for a in high_relevance])
    kappa_star = (i_cvi - pc) / (1 - pc)
    s_cvi_ave = int(high_relevance.sum()) / ratings_df.size

    detail = pd.DataFrame({
        "题目": ratings_df.index.to_list(),
        "高相关专家数": high_relevance,
        "I-CVI": i_cvi,
        "Pc": pc,
        "修正κ*": kappa_star,
        "评估": [
            "优秀" if v >= ICVI.good else ("可接受" if v >= 0.70 else "需修订")
            for v in i_cvi
        ],
    })

    low = np.flatnonzero(i_cvi < ICVI.good)
    warning = ""
    if len(low):
        repeated = ratings_df.index.duplicated(keep=False)
        names = [
            f"{ratings_df.index[i]}（第 {i+1} 行）" if repeated[i] else str(ratings_df.index[i])
            for i in low[:5]
        ]
        suffix = f" 等 {len(low)} 项" if len(low) > 5 else ""
        warning = f"⚠ 以下题目 I-CVI<{ICVI.good:.2f}，建议复核：" + "、".join(names) + suffix + "。"
    if s_cvi_ave < SCVI.good:
        warning += f"⚠ S-CVI/Ave 未达到 {SCVI.good:.2f}，建议结合专家意见复核。"

    interpretation = f"S-CVI/Ave = {s_cvi_ave:.9g}，{n_experts} 位专家评估。"
    if s_cvi_ave >= SCVI.good:
        interpretation += "达到整体内容效度参考线。"

    return ValidityResult(
        test_type="cvi",
        main_value=s_cvi_ave,
        detail=detail,
        interpretation=interpretation,
        warning=warning,
        n_cases=n_experts,
    )


# ===========================================================================
# 2. 平均方差抽取量 AVE
# ===========================================================================
def average_variance_extracted(loadings_df: pd.DataFrame) -> ValidityResult:
    """
    AVE（聚合效度）：每个因子下题目标准化载荷平方的均值。

    输入 loadings_df: 含列 ["因子", "题目", "标准化载荷"]（与 CFAResult.loadings 一致）。
    若 CFA 使用不同列名（如英文），自动尝试映射。

    AVE_f = mean(λᵢ²)，推荐 ≥ 0.50（Fornell & Larcker 1981）。
    """
    df = loadings_df.copy()
    # 列名兼容
    rename_map = {}
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("factor", "因子"):
            rename_map[c] = "因子"
        elif cl in ("item", "题目", "indicator"):
            rename_map[c] = "题目"
        elif cl in ("loading", "stdloading", "标准化载荷", "std_loading"):
            rename_map[c] = "标准化载荷"
    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"因子", "题目", "标准化载荷"}
    if not required.issubset(df.columns):
        raise ValueError(f"loadings_df 需含列 {required}，实际：{list(df.columns)}")

    if (df.empty or not df.columns.is_unique or df[["因子", "题目"]].isna().any().any()
            or df["题目"].duplicated().any()):
        raise ValueError("因子与题目不能为空，每个指标只能归属一个因子并出现一次。")
    if any(isinstance(x, (bool, np.bool_, complex, np.complexfloating)) for x in df["标准化载荷"]):
        raise ValueError("标准化载荷应为实数。")
    loads = pd.to_numeric(df["标准化载荷"], errors="coerce").astype(float)
    if not np.isfinite(loads).all() or (loads.abs() >= 1).any():
        raise ValueError("标准化载荷必须有限且绝对值小于 1，请检查模型边界或异常解。")
    groups = loads.pow(2).groupby(df["因子"], sort=False, observed=True)
    if (groups.size() < 2).any():
        raise ValueError("每个因子至少需要两个题项。")
    ave_per_factor = groups.mean()

    detail = pd.DataFrame({
        "因子": ave_per_factor.index,
        "AVE": ave_per_factor.values,
        "√AVE": np.sqrt(ave_per_factor.values),
        "评估": ["合格" if v >= 0.50 else "不达标" for v in ave_per_factor.values],
    })

    mean_ave = float(ave_per_factor.mean())
    low_factors = detail[detail["AVE"] < 0.50]["因子"].tolist()
    warning = ""
    if low_factors:
        warning = f"⚠ 因子 {', '.join(map(str, low_factors))} 的 AVE<0.50，聚合效度不足。"

    return ValidityResult(
        test_type="ave",
        main_value=mean_ave,
        detail=detail,
        interpretation=f"AVE 均值={mean_ave:.9g}，{len(ave_per_factor)} 个因子。",
        warning=warning,
        n_cases=len(df),
    )


# ===========================================================================
# 3. 区分效度（Fornell-Larcker）
# ===========================================================================
def discriminant_fornell_larcker(ave_dict: Dict[str, float],
                                  factor_corr_df: pd.DataFrame) -> ValidityResult:
    """
    Fornell-Larcker 准则：每个因子 √AVE 应大于该因子与所有其他因子的相关绝对值。

    输入：
    - ave_dict: {因子: AVE}
    - factor_corr_df: 因子相关矩阵（DataFrame，行列均为因子名）

    输出 detail：对角线填 √AVE，非对角填因子相关，违例位置标记。
    """
    if not isinstance(ave_dict, dict) or len(ave_dict) < 2:
        raise ValueError("Fornell-Larcker 至少需要两个因子。")
    factors = list(ave_dict)
    if not all(isinstance(name, str) and name.strip() for name in factors):
        raise ValueError("因子名称须为非空字符串。")
    if (not isinstance(factor_corr_df, pd.DataFrame)
            or not factor_corr_df.index.is_unique or not factor_corr_df.columns.is_unique
            or set(factor_corr_df.index) != set(factors)
            or set(factor_corr_df.columns) != set(factors)):
        raise ValueError("因子相关矩阵的行列须与 AVE 因子一一对应。")

    def real(value):
        if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
            raise ValueError("AVE 与相关系数须为有限实数。")
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("AVE 与相关系数须为有限实数。") from exc
        if not np.isfinite(number):
            raise ValueError("AVE 与相关系数须为有限实数。")
        return number

    ave = np.array([real(ave_dict[name]) for name in factors])
    if (ave < 0).any() or (ave > 1).any():
        raise ValueError("AVE 应在 0 到 1 之间。")
    roots = np.sqrt(ave)
    data = factor_corr_df.loc[factors, factors].to_numpy(dtype=object)
    matrix = np.array([[real(x) for x in row] for row in data])
    if ((np.abs(matrix) > 1).any()
            or not np.allclose(matrix, matrix.T, atol=1e-9, rtol=0)
            or not np.allclose(np.diag(matrix), 1, atol=1e-9, rtol=0)):
        raise ValueError("因子相关矩阵须对称、对角为 1 且系数绝对值不超过 1。")
    # Remove numerical asymmetry only after validating both triangles.
    matrix = (matrix + matrix.T) * .5
    if np.linalg.eigvalsh(matrix).min() < -1e-9:
        raise ValueError("因子相关矩阵须半正定。")
    fl_matrix = pd.DataFrame("", index=factors, columns=factors, dtype=object)
    violations = []
    for i, left in enumerate(factors):
        fl_matrix.iat[i, i] = f"{roots[i]:.9g}"
        for j in range(i):
            r = matrix[i, j]
            failed = abs(r) >= min(roots[i], roots[j])
            if failed:
                violations.append((left, factors[j], r))
            fl_matrix.iat[i, j] = f"{r:.9g}" + (" ⚠" if failed else "")

    passed = not violations
    warning = ""
    if violations:
        a, b, r = max(violations, key=lambda pair: abs(pair[2]))
        warning = (f"⚠ 共 {len(violations)} 对因子未通过，{a} 与 {b} 的 |r|={abs(r):.9g}"
                   " 不小于至少一方的 √AVE。")
    fl_matrix.insert(0, _factor_label(factors), factors)
    return ValidityResult(
        test_type="discriminant_fl",
        main_value=float(passed),
        detail=fl_matrix.reset_index(drop=True),
        interpretation="对角线为 √AVE，下三角为因子相关。每个因子的 √AVE 应大于其与其他因子的 |r|。",
        warning=warning,
        fornell_larcker_pass=passed,
        n_cases=len(factors),
    )


def _factor_label(factors):
    label = "因子"
    while label in factors:
        label += "名"
    return label


# ===========================================================================
# 4. 区分效度（HTMT）
# ===========================================================================
def discriminant_htmt(df: pd.DataFrame, factors: Dict[str, List[str]],
                       threshold: float = 0.85) -> ValidityResult:
    """
    Heterotrait-Monotrait Ratio (HTMT, Henseler et al. 2015)。

    HTMT_AB = mean(异质相关) / sqrt(mean(单质相关_A) × mean(单质相关_B))
    - 异质：因子A的题目和因子B的题目之间相关
    - 单质：因子内题目两两相关（不含对角）

    阈值：≤ 0.85（严格）或 ≤ 0.90（宽松）。超过提示区分效度不足。
    """
    from .data_quality import _distribution_values

    if (isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, float, np.integer, np.floating))
            or not 0 < threshold <= 1):
        raise ValueError("HTMT 阈值须大于 0 且不超过 1。")
    threshold = float(threshold)
    if not isinstance(factors, dict) or len(factors) < 2:
        raise ValueError("HTMT 至少需要 2 个因子。")
    names = list(factors)
    if any(not isinstance(name, str) or not name.strip()
           or not isinstance(items, (list, tuple)) or len(items) < 2
           for name, items in factors.items()):
        raise ValueError("每个因子均需名称和至少 2 个题项。")
    items = [item for group in factors.values() for item in group]
    if (not df.columns.is_unique or not all(isinstance(x, str) and x in df for x in items)
            or len(set(items)) != len(items)):
        raise ValueError("HTMT 题项须存在且不可重复分配。")
    data = df[items].apply(pd.to_numeric, errors="coerce")
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in data.dtypes):
        raise ValueError("HTMT 题项须为实数。")
    data = data.where(np.isfinite(data)).dropna()
    if len(data) < 3 or (data.nunique() < 2).any():
        raise ValueError("HTMT 至少需要 3 个共同有效样本，每个题项均须有变异。")

    # All item pairs must use the same rows. Scaling before centering and
    # forming cross-products keeps Pearson correlations independent of units.
    scaled = np.column_stack([_distribution_values(data[item])[0] for item in items])
    scaled -= scaled.mean(axis=0)
    norms = np.linalg.norm(scaled, axis=0)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("HTMT 题项变异无法可靠估计。")
    scaled /= norms
    corr = np.minimum(np.abs(scaled.T @ scaled), 1.)
    groups = []
    mono = []
    start = 0
    for name in names:
        stop = start + len(factors[name])
        group = slice(start, stop)
        block = corr[group, group]
        within = float(block[np.triu_indices(len(block), k=1)].mean())
        if not np.isfinite(within) or within <= np.finfo(float).eps:
            raise ValueError(f"因子「{name}」内题项关联不足，HTMT 分母无法估计。")
        groups.append(group)
        mono.append(within)
        start = stop

    matrix = pd.DataFrame(np.nan, index=names, columns=names)
    values = []
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            cross = corr[groups[i], groups[j]].mean()
            ratio = float(cross / np.sqrt(mono[i] * mono[j]))
            if not np.isfinite(ratio):
                raise ValueError("HTMT 无法可靠估计。")
            matrix.iat[i, j] = matrix.iat[j, i] = ratio
            values.append((left, names[j], ratio))
    a, b, maximum = max(values, key=lambda x: x[2])
    violations = sum(ratio > threshold for _, _, ratio in values)
    warnings = []
    if len(data) < len(df):
        warnings.append(f"共同排除 {len(df)-len(data)} 行缺失或非有限测量，使用 {len(data)} 行。")
    if violations:
        warnings.append(f"⚠ {violations} 对因子超过 HTMT 阈值 {threshold:g}，"
                        f"其中 {a} 与 {b} 最高（{maximum:.9g}）。")
    matrix.insert(0, _factor_label(names), names)
    return ValidityResult(
        test_type="discriminant_htmt",
        main_value=maximum,
        detail=matrix.reset_index(drop=True),
        interpretation=f"最大 HTMT={maximum:.9g}（阈值 {threshold:g}）。",
        warning=" ".join(warnings),
        fornell_larcker_pass=not violations,
        n_cases=len(data),
        htmt_threshold=threshold,
    )


# ===========================================================================
# 5. 效标效度（同时 / 预测）
# ===========================================================================
def criterion_score_label(criterion):
    return "量表总分" if criterion != "量表总分" else "量表总分（题项合计）"


def criterion_pairs(df, scale_items, criterion_col):
    """Reconstruct exactly the complete score pairs used in the scatter plot."""
    import math
    from .group_sample import finite_measurement

    items = list(scale_items)
    cols = [*items, criterion_col]
    if (not items or len(set(cols)) != len(cols) or not df.columns.is_unique
            or any(name not in df for name in cols)):
        raise ValueError("需要不重复的量表题项和单独的外部效标列。")
    data = df[cols].apply(finite_measurement).dropna()
    if len(data) < 10:
        raise ValueError(f"样本量过小（n={len(data)}），效标效度估计不稳定。")
    try:
        totals = [math.fsum(row) for row in data[items].to_numpy(dtype=float)]
    except OverflowError as exc:
        raise ValueError("题项总分超出数值范围。") from exc
    pairs = pd.DataFrame({
        criterion_score_label(criterion_col): totals,
        criterion_col: data[criterion_col].to_numpy(dtype=float),
    }, index=data.index)
    if (pairs.nunique() < 2).any():
        raise ValueError("题项总分或效标无变异，不能计算效标相关。")
    return pairs


def criterion_validity(df: pd.DataFrame, scale_items: list, criterion_col: str,
                        kind: str = "concurrent", *, confidence: float = .95) -> ValidityResult:
    """Pearson correlation and Fisher interval for complete item totals."""
    from .correlation_math import check_confidence, fisher_limits, standardized_scores
    from .group_sample import group_p_text

    if kind not in ("concurrent", "predictive"):
        raise ValueError("kind 须为 'concurrent' 或 'predictive'。")
    level = check_confidence(confidence)
    pairs = criterion_pairs(df, scale_items, criterion_col)
    n_cases = len(pairs)
    values = pairs.to_numpy(dtype=float)
    # Scale before translation so that subtracting opposite extremes cannot overflow.
    _, exponents = np.frexp(np.max(np.abs(values), axis=0))
    x, y = standardized_scores(np.ldexp(values, -exponents)).T
    r, p = map(float, stats.pearsonr(x, y))
    if not np.isfinite([r, p]).all():
        raise ValueError("总分与效标的相关超出数值范围。")
    lower, upper = fisher_limits(r, n_cases, level)
    label = "同时效度" if kind == "concurrent" else "预测效度"
    text = f"{level * 100:g}% CI"
    detail = pd.DataFrame([{
        "效标": criterion_col, "类型": label, "r": r,
        text: f"[{lower:.6g}, {upper:.6g}]", "p": p, "n": n_cases,
    }])
    return ValidityResult(
        test_type="criterion_validity", main_value=r, detail=detail,
        interpretation=f"{label}，量表总分与{criterion_col}的相关 r={r:.6g}，"
                       f"{text} [{lower:.6g}, {upper:.6g}]，{group_p_text(p, 4)}，n={n_cases}。",
        warning="请结合效标测量时间、预期方向和用途解释，相关本身不足以证明因果或独立样本预测能力。",
        criterion_r=r, criterion_p=p, criterion_ci_lower=lower, criterion_ci_upper=upper,
        criterion_confidence=level, n_cases=n_cases,
    )


# ===========================================================================
# 6. 已知组别效度（Known-groups）
# ===========================================================================
def known_groups_validity(df: pd.DataFrame, scale_items: list,
                           group_col: str) -> ValidityResult:
    """
    已知组别效度：量表是否能区分预先已知差异的群体。

    自动选择检验：
    - 2 组 → 独立样本 t 检验，效应量 Cohen's d
    - ≥3 组 → 单因素 ANOVA，效应量 η²

    返回 t/F + p + 效应量。
    """
    from .known_groups import compare_groups

    result = compare_groups(df, scale_items, group_col)
    detail = result.detail.copy()
    n_cases = result.n
    test_method = "ttest" if len(result.degrees) == 1 else "anova"
    effect_name = "Cohen's d" if test_method == "ttest" else "η²"
    # Keep the legacy API's unsigned magnitude and order of first appearance.
    effect_size = abs(result.effect)
    stat_value, p = result.statistic, result.probability

    # 效应量解读
    if test_method == "ttest":
        if effect_size >= 0.80:
            ef_level = "大"
        elif effect_size >= 0.50:
            ef_level = "中"
        elif effect_size >= 0.20:
            ef_level = "小"
        else:
            ef_level = "极小"
    else:
        if effect_size >= 0.14:
            ef_level = "大"
        elif effect_size >= 0.06:
            ef_level = "中"
        elif effect_size >= 0.01:
            ef_level = "小"
        else:
            ef_level = "极小"

    warning = ""
    if p >= 0.05:
        warning = f"⚠ 组间差异不显著（p={p:.4f}），已知组别效度证据不足。"
    elif effect_size < (0.20 if test_method == "ttest" else 0.01):
        warning = f"⚠ 效应量{effect_name}={effect_size:.6g}（{ef_level}），实际意义有限。"

    interp_test = "Welch 独立样本 t 检验" if test_method == "ttest" else "单因素 ANOVA"
    interp = (f"{interp_test}，{'t' if test_method == 'ttest' else 'F'}={stat_value:.6g}, "
              f"p={p:.6g}, {effect_name}={effect_size:.6g}（{ef_level}）。")

    return ValidityResult(
        test_type="known_groups_validity",
        main_value=effect_size,
        detail=detail,
        interpretation=interp,
        warning=warning,
        known_groups_stat=stat_value,
        known_groups_p=p,
        known_groups_test=test_method,
        known_groups_effect_size=effect_size,
        known_groups_effect_name=effect_name,
        n_cases=n_cases,
    )
