"""因素分析：探索性因素分析（EFA）"""
import logging
from . import ensure_sklearn_compat
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, List

logger = logging.getLogger(__name__)


@dataclass
class EFAResult:
    test_type: str = "efa"
    kmo: Optional[float] = None
    bartlett_chi2: Optional[float] = None
    bartlett_df: int = 0
    bartlett_p: Optional[float] = None
    n_factors: int = 0
    loadings: Optional[pd.DataFrame] = None
    eigenvalues: Optional[pd.DataFrame] = None
    variance_explained: Optional[pd.DataFrame] = None
    communalities: Optional[pd.DataFrame] = None
    rotation: str = "varimax"
    n_cases: int = 0
    n_items: int = 0
    min_loading_threshold: float = 0.40
    cross_loading_warning: str = ""
    heywood_warning: str = ""
    communality_warning: str = ""
    warning: str = ""
    extraction_method: str = "minres"
    parallel_seed: Optional[int] = None
    parallel_reference: Optional[List[float]] = None


def _variance_components(pattern, structure):
    """Allocate the trace of the common covariance without double counting."""
    pattern = np.asarray(pattern, dtype=float)
    structure = np.asarray(structure, dtype=float)
    if (pattern.ndim != 2 or not pattern.size or pattern.shape != structure.shape
            or not np.isfinite(pattern).all() or not np.isfinite(structure).all()):
        raise ValueError("模式矩阵和结构矩阵应形状相同且包含有效载荷。")
    parts = pattern * structure
    contributions = parts.sum(axis=0)
    proportions = contributions / len(pattern)
    cumulative = np.cumsum(proportions)
    table = pd.DataFrame({
        "因素": [f"因素{i+1}" for i in range(pattern.shape[1])] + ["合计"],
        "SS载荷": np.append(contributions, contributions.sum()),
        "解释方差比例": np.append(proportions, cumulative[-1]),
        "累计比例": np.append(cumulative, cumulative[-1]),
    })
    return parts.sum(axis=1), table


def exploratory_factor_analysis(
    df: pd.DataFrame,
    items: List[str],
    n_factors: Optional[int] = None,
    rotation: str = "varimax",
    method: str = "minres",
    min_loading_threshold: float = 0.40,
    seed: int = 42,
) -> EFAResult:
    """
    探索性因素分析（EFA）。

    参数：
        df: 数据框
        items: 题目列名列表
        n_factors: 因素数量（None则通过平行分析自动确定）
        rotation: "varimax" | "promax"
        method: "minres" | "ml" | "principal"
        min_loading_threshold: 最小因子载荷阈值（默认0.40）
        seed: 平行分析随机种子（默认42，确保可复现）
    """
    ensure_sklearn_compat()
    from factor_analyzer import FactorAnalyzer
    from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

    from .reliability import prepare_scale_input
    data = prepare_scale_input(df, items)[items].dropna()
    n_cases, n_items = data.shape

    if n_items < 3:
        raise ValueError("EFA至少需要3道题目。")
    if n_cases < max(5 * n_items, 100):
        raise ValueError(f"样本量不足。建议至少为题目数的5倍（{5*n_items}），当前N={n_cases}。")

    from .efa_evidence import display_kmo, number, unit
    from .group_sample import group_p_text

    try:
        _, kmo_model = calculate_kmo(data)
        kmo_val = unit(kmo_model)
    except Exception as exc:
        logger.debug("KMO unavailable: %s", exc)
        kmo_val = None

    bartlett_df = n_items * (n_items - 1) // 2
    try:
        chi2, bart_p = calculate_bartlett_sphericity(data)
        bartlett_chi2 = number(chi2)
        bartlett_p = unit(bart_p)
        if bartlett_chi2 is None or bartlett_chi2 < 0 or bartlett_p is None:
            bartlett_chi2 = bartlett_p = None
    except Exception as exc:
        logger.debug("Bartlett unavailable: %s", exc)
        bartlett_chi2 = bartlett_p = None

    warning = ""
    if kmo_val is None:
        warning += "⚠ 未取得有效的 KMO 值。"
    elif kmo_val < 0.5:
        warning += f"⚠ KMO={display_kmo(kmo_val)} < 0.50，数据不适合因素分析。"
    elif kmo_val < 0.6:
        warning += f"⚠ KMO={display_kmo(kmo_val)} 偏低（< 0.60），因素分析结果可能不稳定。"
    if bartlett_p is None:
        warning += "⚠ 未取得有效的 Bartlett 检验结果。"
    elif bartlett_p >= 0.05:
        warning += f"⚠ Bartlett 检验 {group_p_text(bartlett_p)}，尚不足以拒绝单位相关矩阵假设。"

    # 确定因素数量（传入seed）
    reference = None
    if n_factors is None:
        if seed is None:
            raise ValueError("自动提取因素需要可复现的随机种子。")
        reference = []
        n_factors = _parallel_analysis(data, n_items, seed=seed, record=reference)
        if n_factors == 0:
            raise ValueError("平行分析的首个特征值未超过随机参照，当前数据不支持自动提取因素。")

    n_factors = max(1, min(n_factors, n_items))

    # 执行 EFA
    try:
        fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method=method)
        fa.fit(data)
    except TypeError as e:
        if "force_all_finite" in str(e):
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*force_all_finite.*")
                fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method=method)
                try:
                    fa.fit(data)
                except Exception as exc:
                    logger.debug("exploratory_factor_analysis: 统计回退 %s", exc)
                    fa.fit(data.values)
        else:
            raise

    # 载荷矩阵
    loadings_arr = fa.loadings_
    loadings_df = pd.DataFrame(
        loadings_arr,
        index=items,
        columns=[f"因素{i+1}" for i in range(n_factors)],
    )

    # 特征值
    ev, ev_var = fa.get_eigenvalues()
    cum_var = np.cumsum(ev) / np.sum(ev)
    eigenvalues_df = pd.DataFrame({
        "因素": [f"因素{i+1}" for i in range(n_items)],
        "特征值": np.round(ev, 3),
        "解释方差比例": np.round(ev / np.sum(ev), 3),
        "累计解释方差比例": np.round(cum_var, 3),
    })

    # Pattern and structure are already in the same post-rotation column
    # order. Oblique factors share variance, so squared pattern coefficients
    # alone cannot recover the diagonal of the common covariance.
    from factor_analyzer.rotator import OBLIQUE_ROTATIONS
    oblique = n_factors > 1 and rotation in OBLIQUE_ROTATIONS
    if oblique and fa.structure_ is None:
        raise ValueError("斜交旋转未提供结构矩阵，无法计算共同度。")
    structure = fa.structure_ if oblique else loadings_arr
    communalities_arr, variance_df = _variance_components(loadings_arr, structure)
    if oblique:
        warning += " 斜交旋转允许因素相关，表中按模式载荷与结构载荷的乘积分摊共同方差，各列不能解释为独立贡献。"
    communalities_df = pd.DataFrame({
        "题目": items,
        "共同度": communalities_arr,
    })

    # ========== 新增质量检查 ==========

    # 1. 共同度过低警告（< 0.3）
    communality_warning = ""
    low_comm = communalities_df[communalities_df["共同度"] < 0.3]
    if len(low_comm) > 0:
        low_items = ", ".join(map(str, low_comm["题目"]))
        communality_warning = (
            f"⚠ {len(low_comm)}道题目的共同度低于0.30（{low_items}），"
            f"这些题目与提取因素的关联较弱，建议考虑删除。"
        )
        warning += communality_warning

    # 2. Heywood情况检测（共同度 > 1.0）
    heywood_warning = ""
    heywood_items = communalities_df[communalities_df["共同度"] > 1.0]
    if len(heywood_items) > 0:
        hw_items = ", ".join(map(str, heywood_items["题目"]))
        heywood_warning = (
            f"❌ 检测到Heywood情况：{len(heywood_items)}道题目的共同度超过1.0"
            f"（{hw_items}），共同度={heywood_items['共同度'].tolist()}。"
            f"这是不合理的结果，通常意味着因素数量过多、模型识别问题或数据矩阵非正定。"
            f"建议减少因素数量、检查变量之间的复共线性，或使用主轴因子法（principal axis）替代。"
        )
        warning += " " + heywood_warning if warning else heywood_warning

    # 3. 交叉载荷检测和高亮（使用可配置阈值）
    cross_load_warning, cross_loading_warning = _check_loadings_with_threshold(
        loadings_df, min_loading_threshold
    )
    if cross_loading_warning:
        warning += " " + cross_loading_warning if warning else cross_loading_warning

    return EFAResult(
        test_type="efa",
        kmo=kmo_val,
        bartlett_chi2=bartlett_chi2,
        bartlett_df=bartlett_df,
        bartlett_p=bartlett_p,
        n_factors=n_factors,
        loadings=loadings_df,
        eigenvalues=eigenvalues_df,
        variance_explained=variance_df,
        communalities=communalities_df,
        rotation=rotation,
        n_cases=n_cases,
        n_items=n_items,
        min_loading_threshold=min_loading_threshold,
        extraction_method=method,
        parallel_seed=int(seed) if reference is not None else None,
        parallel_reference=reference,
        cross_loading_warning=cross_loading_warning,
        heywood_warning=heywood_warning,
        communality_warning=communality_warning,
        warning=warning.strip(),
    )


def _retained_prefix(observed: np.ndarray, reference: np.ndarray) -> int:
    """Only consecutive leading roots above their own reference qualify."""
    if (observed.ndim != 1 or observed.shape != reference.shape or not observed.size
            or not np.isfinite(observed).all() or not np.isfinite(reference).all()):
        raise ValueError("平行分析未取得完整的特征值。")
    below = np.flatnonzero(observed <= reference)
    return int(below[0]) if below.size else len(observed)


def _correlation_roots(values: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        corr = np.corrcoef(values, rowvar=False)
    if not np.isfinite(corr).all():
        raise ValueError("平行分析无法计算相关矩阵，请核对常数列和非有限值。")
    try:
        roots = np.linalg.eigvalsh(corr)[::-1]
    except np.linalg.LinAlgError as exc:
        raise ValueError("平行分析特征值计算未收敛。") from exc
    if not np.isfinite(roots).all():
        raise ValueError("平行分析未取得有效的特征值。")
    return roots


def _parallel_analysis(data: pd.DataFrame, n_items: int, seed: int = 42, *, record=None) -> int:
    """沿用原始相关矩阵和 50 次正态模拟的逐位均值，首次未超过时停止。"""
    if data.shape[1] != n_items or n_items < 2 or len(data) < 2:
        raise ValueError("平行分析的题目数或样本量不符。")
    actual = _correlation_roots(data.to_numpy(dtype=float))
    # Match the historical seeded normal sequence without reseeding other analyses.
    rng = np.random.RandomState(seed)
    reference = np.empty((50, n_items))
    for i in range(len(reference)):
        reference[i] = _correlation_roots(rng.normal(size=data.shape))
    mean = reference.mean(axis=0)
    retained = _retained_prefix(actual, mean)
    if record is not None:
        record.extend(mean.tolist())
    return retained


def _check_loadings_with_threshold(
    loadings_df: pd.DataFrame,
    threshold: float = 0.40,
) -> tuple:
    """
    检查载荷质量（使用可配置阈值）。

    返回: (旧格式warning用于兼容, 详细交叉载荷描述)
    """
    # 找出每个题目的最大绝对载荷和归属因素
    cross_load_items = []
    low_load_items = []

    for item in loadings_df.index:
        row = loadings_df.loc[item]
        abs_row = row.abs()
        max_load = abs_row.max()
        assigned_factor = abs_row.idxmax()
        max_val = row[assigned_factor]

        # 计数大于阈值的载荷
        high_loads = [col for col in loadings_df.columns if abs(row[col]) > threshold]
        n_high = len(high_loads)

        if n_high > 1:
            cross_load_items.append(
                f"「{item}」在{', '.join(high_loads)}上的载荷绝对值均>{threshold}（{', '.join(f'{row[c]:.8g}' for c in high_loads)}）"
            )
        if max_load < threshold:
            low_load_items.append(f"「{item}」（载荷绝对值最大的一项为 {max_val:.8g}）")

    messages = []
    detailed = ""

    if cross_load_items:
        msg = "⚠ 交叉载荷检测：" + "；".join(cross_load_items) + "。建议考虑删除或修改这些题目以提高因素结构的简洁性。"
        messages.append(msg)
        detailed += msg
    if low_load_items:
        msg = "⚠ 低载荷检测：" + "；".join(low_load_items) + f"（阈值={threshold}）。建议考虑删除这些题目。"
        messages.append(msg)
        if detailed:
            detailed += " "
        detailed += msg

    return " ".join(messages), detailed
