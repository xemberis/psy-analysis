"""验证性因素分析（CFA）

基于 semopy 实现单阶 CFA 模型，提供模型拟合、标准载荷和显著性检验。
若 semopy 不可用，降级为基于 factor_analyzer 的简化固定载荷分析。
"""

import math
from . import ensure_sklearn_compat
import pandas as pd
import numpy as np
from scipy.stats import chi2 as chi2_distribution
from .latent_stats import estimate, fit_measures
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from ._lazy_imports import deferred_module, module_available

SEMOPY_AVAILABLE = module_available("semopy")
semopy = deferred_module("semopy") if SEMOPY_AVAILABLE else None


@dataclass
class CFAResult:
    """CFA分析结果"""
    test_type: str = "cfa"
    n_factors: int = 0
    n_items: int = 0
    n_obs: int = 0
    estimator: str = "MLW"
    # 评审意见 #4：调用方要的估计量与最终实际用的目标函数分开留痕，避免"改名"被误读成等价
    requested_estimator: str = ""
    # v8.7 修复（P16 取证，2026-09-25）：收敛状态此前只在局部变量里算完就丢，
    # 结果对象里没有任何字段承载它，下游无法判定"是否真的拟合过"。
    converged: Optional[bool] = None

    # 模型拟合指标
    chi2: float = 0.0
    chi2_df: int = 0
    chi2_p: float = 0.0
    cfi: float = 0.0
    tli: float = 0.0
    rmsea: float = 0.0
    rmsea_ci_lower: float = 0.0
    rmsea_ci_upper: float = 0.0
    srmr: float = 0.0
    aic: float = 0.0
    bic: float = 0.0

    # 因子载荷
    loadings: Optional[pd.DataFrame] = None           # 标准载荷 + SE + z + p
    # 因子协方差/相关
    factor_cov: Optional[pd.DataFrame] = None

    # 拟合评判
    fit_acceptable: bool = False
    fit_good: bool = False
    fit_summary_zh: str = ""

    # v3.7 整合效度：AVE / CR / HTMT / Fornell-Larcker
    ave_per_factor: Optional[Dict[str, float]] = None
    cr_per_factor: Optional[Dict[str, float]] = None
    htmt_matrix: Optional[pd.DataFrame] = None
    discriminant_fl_pass: Optional[bool] = None
    discriminant_htmt_pass: Optional[bool] = None
    fl_matrix: Optional[pd.DataFrame] = None  # Fornell-Larcker 矩阵（对角线√AVE，下三角因子相关）

    # 降级信息
    is_fallback: bool = False
    fallback_note: str = ""
    fit_indices: Optional[Dict[str, float]] = None
    warnings: List[str] = field(default_factory=list)


# CFA 模型拟合阈值
# 评审意见 #3（GPT，2026-09-25）：CFI 因浮点误差轻微超 1（如 1.0000001）不应直接判不通过，
# 超出该容差才算"数值越界"。
FIT_RANGE_TOLERANCE = 1e-3

# 统一四键以 thresholds.py 单源为准（Hu & Bentler 1999: SRMR ≤ .08）。
from src.analysis.thresholds import (  # noqa: E402
    CFA as _TH_CFA,
    RMSEA as _TH_RMSEA,
    SRMR as _TH_SRMR,
    TLI as _TH_TLI,
)

FIT_THRESHOLDS = {
    "cfi": {"good": _TH_CFA.good, "acceptable": _TH_CFA.acceptable},
    "tli": {"good": _TH_TLI.good, "acceptable": _TH_TLI.acceptable},
    "rmsea": {"good": _TH_RMSEA.good, "acceptable": _TH_RMSEA.acceptable},
    "srmr": {"good": _TH_SRMR.good, "acceptable": _TH_SRMR.acceptable},
}

# fit_measure 名称映射到 semopy 返回的字段
SEMOPY_FIT_MAP = {
    "chi2": "chi2",
    "chi2_df": "DoF",
    "chi2_p": "chi2 p-value",
    "cfi": "CFI",
    "tli": "TLI",
    "rmsea": "RMSEA",
    "aic": "AIC",
    "bic": "BIC",
}


def compute_srmr(model) -> Optional[float]:
    """基于已拟合 semopy.Model 的样本协方差 S 与模型隐含协方差 Σ̂ 精确计算 Bentler SRMR。

    公式：SRMR = sqrt(mean(((S_ij - Σ̂_ij) / sqrt(S_ii * S_jj))^2))，取含对角线的下三角。
    与 R lavaan ``srmr_bentler`` 定义一致。异常或非法矩阵返回 None，绝不伪造 0.0。
    """
    try:
        mx_cov = getattr(model, "mx_cov", None)
        if mx_cov is None:
            return None
        s_mat = np.asarray(mx_cov, dtype=float)
        sigma_out = model.calc_sigma()
        sigma = np.asarray(sigma_out[0] if isinstance(sigma_out, tuple) else sigma_out, dtype=float)
        if s_mat.ndim != 2 or sigma.shape != s_mat.shape or s_mat.shape[0] == 0:
            return None
        diag = np.diag(s_mat)
        if not (np.all(np.isfinite(s_mat)) and np.all(np.isfinite(sigma)) and np.all(diag > 0)):
            return None
        d_inv = 1.0 / np.sqrt(diag)
        std_resid = (s_mat - sigma) * np.outer(d_inv, d_inv)
        tril_idx = np.tril_indices(s_mat.shape[0])
        val = float(np.sqrt(np.mean(std_resid[tril_idx] ** 2)))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def compute_rmsea_ci(
    chi2: float,
    dof: int,
    n_obs: int,
    confidence: float = 0.90,
) -> Tuple[float, float]:
    """基于非中心卡方分布精确反求 RMSEA 置信区间（默认 90% CI，Browne & Cudeck 1993）。

    分母采用 ``dof * (n_obs - 1)``，与 semopy ``calc_rmsea`` 保持同一口径。
    """
    if dof is None or n_obs is None or chi2 is None:
        return (0., 0.)
    values = fit_measures(chi2, dof, n_obs, float("nan"), 0, confidence)
    return values.get("low", 0.), values.get("high", 0.)


def fitted_statistics(model, n_obs, warnings_list):
    """Extract unrounded statistics for inference. Exclude undefined global tests."""
    with np.errstate(invalid="ignore", divide="ignore"):
        series = semopy.calc_stats(model).iloc[0]
    df = int(series["DoF"])
    x = float(series["chi2"])
    if not math.isfinite(x) or x < -1e-6:
        raise ValueError("未获得可用的模型卡方统计量")
    x = max(0., x)
    fit = {"DoF": df, "chi2": x}
    for key in ("AIC", "BIC"):
        if key in series and math.isfinite(series[key]):
            fit[key] = float(series[key])
    if df > 0:
        derived = fit_measures(x, df, n_obs, series.get("chi2 Baseline", np.nan),
                               series.get("DoF Baseline", 0))
        fit.update({"chi2/df": x / df, "chi2 p-value": float(chi2_distribution.sf(x, df))})
        for key in ("CFI", "TLI", "RMSEA"):
            if key in derived and math.isfinite(derived[key]):
                fit[key] = float(derived[key])
        if "low" in derived:
            fit["RMSEA 90% CI (LB)"] = derived["low"]
            fit["RMSEA 90% CI (UB)"] = derived["high"]
        else:
            warnings_list.append("未能求出 RMSEA 区间，已省略。")
        for key in ("GFI", "AGFI"):
            if key in series and math.isfinite(series[key]):
                fit[key] = float(series[key])
        srmr = compute_srmr(model)
        if srmr is not None:
            fit["SRMR"] = srmr
        else:
            warnings_list.append("样本或估计协方差无效，未报告 SRMR。")
    return fit


def assess_statistics(fit):
    from types import SimpleNamespace
    if fit["DoF"] <= 0:
        return False, False, ("模型自由度为 0，无法用整体拟合检验判断模型好坏。"
                              if fit["DoF"] == 0 else "模型自由度为负，无法识别，请检查模型设定。")
    if not all(k in fit for k in ("CFI", "TLI", "RMSEA")):
        return False, False, "拟合指标不完整，暂不判断模型优度。"
    return _assess_fit(SimpleNamespace(**fit), srmr_value=fit.get("SRMR"))


def model_data(df, factors, minimum):
    """Retain each measured variable once, including valid cross-loadings."""
    if not factors or any(len(set(cols)) < minimum for cols in factors.values()):
        raise ValueError(f"每个因子至少需要{minimum}个不同的题目指标。")
    if any(len(cols) != len(set(cols)) for cols in factors.values()):
        raise ValueError("同一因子的题目指标不能重复。")
    items = list(dict.fromkeys(col for cols in factors.values() for col in cols))
    missing = [col for col in items if col not in df]
    if missing:
        raise ValueError("题目在数据中不存在 " + "、".join(missing))
    if set(items).intersection(factors) or df.columns[df.columns.isin(items)].duplicated().any():
        raise ValueError("观测变量名重复或与潜变量重名，请调整名称。")
    d = df[items].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) <= len(items) or d.nunique().min() < 2:
        raise ValueError("完整样本不足或题目恒定，无法可靠估计模型协方差。")
    if np.linalg.matrix_rank(d.to_numpy(dtype=float) - d.mean().to_numpy(dtype=float)) < len(items):
        raise ValueError("观测变量完全共线，请检查重复题目。")
    return d.astype(float)


def _build_model_syntax(items: List[str], factors: Dict[str, List[str]]) -> str:
    """根据因子-题目映射构建 semopy 模型语法。

    factors: {"因子1名称": ["item1", "item2", "item3"], "因子2名称": [...]}
    """
    lines = []
    for factor_name, item_list in factors.items():
        # 定义潜在变量
        item_str = " + ".join(item_list)
        lines.append(f"{factor_name} =~ {item_str}")

    # 添加因子间协方差（semopy默认会自动添加，但显式写出更清晰）
    factor_names = list(factors.keys())
    for i in range(len(factor_names)):
        for j in range(i + 1, len(factor_names)):
            lines.append(f"{factor_names[i]} ~~ {factor_names[j]}")

    return "\n".join(lines)


def _assess_fit(result_cfa, *, srmr_value: Optional[float] = None) -> Tuple[bool, bool, str]:
    """评估模型拟合优劣

    统一取标量，对越界指标（CFI>1 等）显式告警；当 SRMR 缺失或为 NaN 时，
    绝不将其当成 0.0 判为良好（消除假达标）。
    """
    cfi = _stat_scalar(getattr(result_cfa, 'CFI', 0), 0.0)
    tli = _stat_scalar(getattr(result_cfa, 'TLI', 0), 0.0)
    rmsea = _stat_scalar(getattr(result_cfa, 'RMSEA', 0), 0.0)

    if srmr_value is not None:
        srmr_available = math.isfinite(float(srmr_value))
        srmr = float(srmr_value) if srmr_available else float("nan")
    else:
        raw_srmr = getattr(result_cfa, 'SRMR', None)
        if raw_srmr is None:
            srmr_available = False
            srmr = float("nan")
        else:
            srmr = _stat_scalar(raw_srmr, float("nan"))
            srmr_available = math.isfinite(srmr)

    srmr_good_cut = FIT_THRESHOLDS["srmr"]["good"]
    srmr_acc_cut = FIT_THRESHOLDS["srmr"]["acceptable"]

    good_cfi = cfi >= FIT_THRESHOLDS["cfi"]["good"]
    good_tli = tli >= FIT_THRESHOLDS["tli"]["good"]
    good_rmsea = rmsea <= FIT_THRESHOLDS["rmsea"]["good"]
    good_srmr = (srmr <= srmr_good_cut) if srmr_available else False

    acc_cfi = cfi >= FIT_THRESHOLDS["cfi"]["acceptable"]
    acc_tli = tli >= FIT_THRESHOLDS["tli"]["acceptable"]
    acc_rmsea = rmsea <= FIT_THRESHOLDS["rmsea"]["acceptable"]
    acc_srmr = (srmr <= srmr_acc_cut) if srmr_available else True

    is_good = all([good_cfi, good_tli, good_rmsea, good_srmr])
    is_acceptable = all([acc_cfi, acc_tli, acc_rmsea, acc_srmr])

    srmr_good_label = f"{srmr_good_cut:.2f}".lstrip("0")
    srmr_acc_label = f"{srmr_acc_cut:.2f}".lstrip("0")

    if is_good:
        summary = f"模型拟合良好（CFI ≥ .95, TLI ≥ .95, RMSEA ≤ .05, SRMR ≤ {srmr_good_label}）。"
    elif is_acceptable:
        if srmr_available:
            summary = f"模型拟合可接受（CFI ≥ .90, TLI ≥ .90, RMSEA ≤ .08, SRMR ≤ {srmr_acc_label}）。"
        else:
            summary = "模型拟合可接受（CFI ≥ .90, TLI ≥ .90, RMSEA ≤ .08；注：SRMR 不可用，拟合判读基于 CFI/TLI/RMSEA）。"
    else:
        summary = "模型拟合不理想。"
        issues = []
        if not acc_cfi:
            issues.append(f"CFI={cfi:.3f}低于.90")
        if not acc_tli:
            issues.append(f"TLI={tli:.3f}低于.90")
        if not acc_rmsea:
            issues.append(f"RMSEA={rmsea:.3f}高于.08")
        if srmr_available and not acc_srmr:
            issues.append(f"SRMR={srmr:.3f}高于{srmr_acc_label}")
        summary += " 问题指标：" + "；".join(issues) + "。建议检查模型设定或考虑修正指数（MI）调整模型。"
        if not srmr_available:
            summary += "（注：SRMR 不可用，未纳入拟合判读）"

    # v8.7（P16）：越界指标显式提示——CFI 超出 [0,1] 或 RMSEA 为负时，
    # "拟合良好"的字面结论不可采信（多与估计量、样本量或模型识别有关）。
    out_of_range = []
    clamp_notes = []
    if cfi > 1.0 + FIT_RANGE_TOLERANCE:
        out_of_range.append(f"CFI={cfi:.3f}>1")
    elif cfi > 1.0:
        clamp_notes.append(f"CFI={cfi:.4f}")
        cfi = 1.0
    if tli > 1.0:
        summary += "（TLI 是非规范拟合指数，可大于 1，按原值报告。）"
    if rmsea < -FIT_RANGE_TOLERANCE:
        out_of_range.append(f"RMSEA={rmsea:.3f}<0")
    # 评审意见 #3：多项取值（pandas 3.x 下 stats 可能返回 Series）不得静默取首项
    multi_valued = [
        name for name, raw in (
            ("CFI", getattr(result_cfa, 'CFI', None)),
            ("TLI", getattr(result_cfa, 'TLI', None)),
            ("RMSEA", getattr(result_cfa, 'RMSEA', None)),
            ("SRMR", getattr(result_cfa, 'SRMR', None)),
        ) if hasattr(raw, 'iloc') and getattr(raw, 'size', 0) > 1
    ]
    if out_of_range:
        # 越界（CFI>1、RMSEA<0）说明数值本身不可信 —— 不允许判"良好/可接受"，
        # 也不允许静默通过（P16 取证点：CFI=1.0404 超界仍被判"拟合良好"）。
        summary = ("⚠ 拟合指标越界（" + "；".join(out_of_range) +
                   "），已按「未通过」处理：数值不可信，请核对估计量/样本量/模型识别。")
        is_good = False
        is_acceptable = False
    if clamp_notes:
        summary += f"（注：{'；'.join(clamp_notes)} 属浮点误差级别越界，已按边界值 1.0 处理）"
    if multi_valued:
        summary += f"（注：{'、'.join(multi_valued)} 在 semopy 输出中并非单值，已取首个值，结论需谨慎）"

    return is_acceptable, is_good, summary


# ═══════════════════════════════════════════════════════════════
# 主分析函数（semopy 路径）
# ═══════════════════════════════════════════════════════════════

# semopy 实际支持的目标函数（semopy/model.py 的 self.objectives）。
# v8.7 修复（P16 取证，2026-09-25）：历史默认值 "ML" 不在表内 —— model.fit(obj="ML")
# 直接抛 KeyError('ML is unknown objective function.')，被下面的 except 捕获后
# is_fallback=True、全部拟合指标落 0：任何 "CFI/RMSEA = 0" 的产出实际都是**未拟合**。
SEMOPY_OBJECTIVES = ("MLW", "ULS", "GLS", "WLS", "DWLS", "FIML")
# 只保留历史代码真实用过的 'ML'（本仓 cfa.py 的旧默认值）——评审意见 #4（GPT，2026-09-25）：
# 别名不是普遍语义等价（MLW 是 semopy 的 Wishart 形式 ML），遂不再臆测 MLE/MLM 等写法。
_SEMOPY_OBJECTIVE_ALIASES = {"ML": "MLW"}


def _resolve_objective(name: str) -> Tuple[str, str]:
    """把估计量名映射到 semopy 真实支持的目标函数，并返回（目标函数名, 告警文本）。"""
    if name in SEMOPY_OBJECTIVES:
        return name, ""
    if name in _SEMOPY_OBJECTIVE_ALIASES:
        mapped = _SEMOPY_OBJECTIVE_ALIASES[name]
        return mapped, f'estimator "{name}" 不是 semopy 目标函数名，已按其 ML 语义映射为 "{mapped}"'
    return "MLW", f'estimator "{name}" 不是 semopy 支持的目标函数（{"/".join(SEMOPY_OBJECTIVES)}），已回退 "MLW"'


def _round_or_nan(value, digits: int) -> float:
    """数值化并四舍五入；占位符（'-' / None / 非数值）返回 NaN。

    v8.7 修复（P16 取证）：semopy 载荷表里首指标的 SE/z/p 是字符串占位 "-"，
    原先 float("-") 抛 ValueError 被外层 except 吞掉 ⇒ 整张载荷表永远是 None。
    """
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return float("nan")


def _stat_scalar(value, default: float = 0.0) -> float:
    """把 semopy.calc_stats 的取值归一化成标量 float。

    v8.7 修复（P16 取证）：pandas 3.x 下 stats.get(col) 可能返回 Series，
    float(Series) 抛 TypeError，此前被 except 静默吞成 0.0（指标看着"有值"实为失值）。
    """
    if value is None:
        return default
    try:
        if hasattr(value, "iloc"):
            if getattr(value, "size", 0) == 0:
                return default
            value = value.iloc[0]
        return float(value)
    except (TypeError, ValueError):
        return default


def confirmatory_factor_analysis(
    df: pd.DataFrame,
    factors: Dict[str, List[str]],
    estimator: str = "MLW",
) -> CFAResult:
    """
    执行验证性因素分析。

    参数：
        df: 数据框，包含所有题目列
        factors: 因子-题目映射
            {"认知焦虑": ["CA1", "CA2", "CA3"], "躯体焦虑": ["SA1", "SA2"]}
        estimator: 估计方法，默认 "MLW"（semopy 的极大似然目标函数；
           传 "ML" 等别名会自动映射并记入 warnings）

    返回：CFAResult 包含拟合指标、载荷表、因子协方差
    """
    if not SEMOPY_AVAILABLE:
        return _cfa_fallback_factor_analyzer(df, factors)

    result = CFAResult()
    if len({v for cols in factors.values() for v in cols if v in df}) < 3:
        result.fit_summary_zh = "❌ 可用题目不足3个，无法进行CFA。"
        result.warnings.append(result.fit_summary_zh)
        return result
    try:
        clean_df = model_data(df, factors, 3)
    except ValueError as exc:
        result.warnings.append(str(exc))
        result.fit_summary_zh = str(exc)
        return result
    factors_clean = factors
    available_items = list(clean_df.columns)
    result.n_obs = len(clean_df)
    result.n_items = len(available_items)
    result.n_factors = len(factors_clean)
    result.estimator = estimator  # 后面 _resolve_objective() 会覆盖成 semopy 真名

    if result.n_obs < 50:
        result.warnings.append(
            f"⚠ 有效样本量仅{result.n_obs}，CFA通常需要至少200个观测。结果解释需谨慎。"
        )

    try:
        # 构建模型语法
        model_syntax = _build_model_syntax(available_items, factors_clean)

        # 设定模型（v8.7 修复：目标函数名先映射到 semopy 真支持的名字，
        # 否则 model.fit 直接抛 KeyError → 整条拟合链被 except 吞成"全 0 占位"）
        obj_name, obj_warn = _resolve_objective(estimator)
        if obj_warn:
            result.warnings.append(f"⚠ {obj_warn}")
            print(f"[CFA] {obj_warn}")
        result.estimator = obj_name
        result.requested_estimator = estimator
        model = semopy.Model(model_syntax)
        try:
            estimate(model, clean_df, obj_name)
        except ArithmeticError as exc:
            result.converged = False
            raise ValueError("模型未收敛，无法报告拟合指标") from exc
        result.converged = True
        fit = fitted_statistics(model, result.n_obs, result.warnings)
        result.fit_indices = fit
        for attr, key in SEMOPY_FIT_MAP.items():
            val = fit.get(key, float("nan"))
            setattr(result, attr, val if key == "DoF" else round(val, 3))
        result.srmr = round(fit.get("SRMR", float("nan")), 3)
        result.rmsea_ci_lower = round(fit.get("RMSEA 90% CI (LB)", float("nan")), 3)
        result.rmsea_ci_upper = round(fit.get("RMSEA 90% CI (UB)", float("nan")), 3)
        result.fit_acceptable, result.fit_good, result.fit_summary_zh = assess_statistics(fit)
        if fit["DoF"] < 0:
            result.warnings.append(result.fit_summary_zh)
            return result

        # Raw covariances and standardized estimates have different meanings.
        # Use one inspection so that the values refer to exactly the same fit.
        try:
            estimates = model.inspect(mode="list", std_est=True)
            if estimates is None or "Est. Std" not in estimates:
                raise ValueError("模型未提供标准化估计，不能用原始系数代替。")
            raw = estimates.loc[estimates["op"].isin(["~", "=~"])]
            if raw.empty:
                raise ValueError("模型未返回标准化载荷行。")
            direct = raw["op"] == "=~"
            result.loadings = pd.DataFrame({
                "潜在变量": np.where(direct, raw["lval"], raw["rval"]),
                "观测变量": np.where(direct, raw["rval"], raw["lval"]),
                "标准载荷": raw["Est. Std"].to_numpy(dtype=float),
                "SE": [_round_or_nan(x, 3) for x in raw["Std. Err"]],
                "z值": [_round_or_nan(x, 3) for x in raw["z-value"]],
                "p值": [_round_or_nan(x, 4) for x in raw["p-value"]],
            })
            cov = estimates.loc[
                (estimates["op"] == "~~") & estimates["lval"].isin(factors_clean)
                & estimates["rval"].isin(factors_clean) & (estimates["lval"] != estimates["rval"])
            ]
            if not cov.empty:
                result.factor_cov = pd.DataFrame({
                    "因子1": cov["lval"].values,
                    "因子2": cov["rval"].values,
                    "协方差": cov["Estimate"].to_numpy(dtype=float),
                    "因子相关": cov["Est. Std"].to_numpy(dtype=float),
                })
        except Exception as exc:
            result.warnings.append(f"标准化参数提取失败，部分指标不可用。{exc}")

    except Exception as e:
        # 案 B（s923-08 设计稿 §5，零数值变化）：拟合链抛异常时把"降级"明说出来。
        # 只置哨兵位与说明文本，不改任何拟合指标/载荷/效度数值——下游 renderers.py
        # 与 interpretation.py 早已消费 is_fallback，此前因这里没置位而始终显示成
        # "看着像结果"的全 0 对象。
        result.is_fallback = True
        result.fallback_note = (
            f"⚠ 非严格CFA，拟合指标不可用于判断模型优度：semopy 拟合链抛出 "
            f"{type(e).__name__}: {e}，下方 chi2/CFI/TLI/RMSEA/SRMR/AIC/BIC "
            "均为未拟合的占位 0。AVE/CR 与 HTMT 仅供探索，无法据此判断 Fornell-Larcker。"
        )
        result.warnings.append(f"⚠ semopy模型拟合失败：{e}")
        result.fit_summary_zh = f"模型拟合出错：{e}。请检查数据质量和因子-题目映射。"

    # v3.7 顺手算 AVE / CR / HTMT / Fornell-Larcker
    _attach_validity_metrics(result, clean_df, factors_clean)

    return result


# ═══════════════════════════════════════════════════════════════
# 降级路径（semopy 不可用时）
# ═══════════════════════════════════════════════════════════════

def _cfa_fallback_factor_analyzer(
    df: pd.DataFrame,
    factors: Dict[str, List[str]],
) -> CFAResult:
    """
    使用 factor_analyzer 进行简化版固定载荷验证性分析。
    不是严格CFA，输出仅供探索性参考。
    """
    ensure_sklearn_compat()
    from factor_analyzer import FactorAnalyzer

    result = CFAResult(is_fallback=True)
    all_items = [item for items in factors.values() for item in items]
    available_items = [c for c in all_items if c in df.columns]
    clean_df = df[available_items].apply(pd.to_numeric, errors="coerce").dropna()

    result.n_obs = len(clean_df)
    result.n_items = len(available_items)
    result.n_factors = len(factors)
    result.fallback_note = (
        "⚠ 非严格CFA，仅供探索：当前环境未安装 semopy 库，使用 factor_analyzer "
        "进行探索性因素分析作为替代。要获得完整CFA（χ², CFI, TLI, RMSEA, SRMR），"
        "请安装 semopy：pip install semopy"
    )
    result.warnings.append(result.fallback_note)

    try:
        n_factors = len(factors)
        fa = FactorAnalyzer(n_factors=n_factors, rotation=None)
        fa.fit(clean_df)

        loadings = fa.loadings_
        result.loadings = pd.DataFrame(
            loadings,
            index=available_items,
            columns=list(factors.keys()),
        ).round(3)

        # 简单拟合评估
        if hasattr(fa, 'get_communalities'):
            communalities = fa.get_communalities()
            avg_communality = np.mean(communalities) if len(communalities) > 0 else 0
            if avg_communality > 0.5:
                result.fit_summary_zh = f"平均公共度 = {avg_communality:.3f}（可接受）。注意：这不是严格CFA的拟合评价。"
            else:
                result.fit_summary_zh = f"平均公共度 = {avg_communality:.3f}（偏低）。注意：这不是严格CFA的拟合评价。"

        result.fit_acceptable = False
        result.fit_good = False

    except Exception as e:
        result.warnings.append(f"⚠ 降级EFA分析也失败：{e}")

    # 降级路径同样尝试附加效度指标（基于近似载荷）
    _attach_validity_metrics(result, clean_df, factors)

    return result


# ═══════════════════════════════════════════════════════════════
# v3.7 整合效度指标：AVE / CR / HTMT / Fornell-Larcker
# ═══════════════════════════════════════════════════════════════

def _attach_validity_metrics(result: CFAResult,
                              clean_df: pd.DataFrame,
                              factors: Dict[str, List[str]]) -> None:
    """在 CFA 主结果上附加 AVE / CR / HTMT / Fornell-Larcker。
    任何子计算异常均不影响主结果，记入 warnings。"""
    if clean_df.empty or not factors:
        return

    from .validity import average_variance_extracted, discriminant_fornell_larcker, discriminant_htmt

    if len(factors) > 1:
        try:
            htmt = discriminant_htmt(clean_df, factors)
            result.htmt_matrix = htmt.detail
            result.discriminant_htmt_pass = htmt.fornell_larcker_pass
        except Exception as exc:
            result.warnings.append(f"HTMT 计算失败。{exc}")

    strict = result.converged is True and not result.is_fallback
    if strict and result.loadings is None:
        result.warnings.append("缺少标准化载荷，无法计算模型 AVE、CR 与 Fornell-Larcker。")
        return
    if not strict:
        result.warnings.append("载荷与 AVE/CR 仅供探索，未报告模型因子相关和 Fornell-Larcker。")
    try:
        long = (_extract_loadings_long(result.loadings, factors) if result.loadings is not None
                else _fallback_loadings_per_factor(clean_df, factors, result.warnings))
        expected = [(name, item) for name, items in factors.items() for item in items]
        if long.empty or len(long) != len(expected) or set(zip(long["因子"], long["题目"])) != set(expected):
            raise ValueError("标准化载荷与因子结构不完整或不一致。")
        if long["题目"].duplicated().any():
            raise ValueError("含交叉载荷，简单结构的 AVE/CR 公式不适用。")
        table = average_variance_extracted(long).detail
        ave = dict(zip(table["因子"], table["AVE"]))
        cr = {}
        for name, group in long.groupby("因子", sort=False):
            weights = group["标准化载荷"].to_numpy(dtype=float)
            signal = float(weights.sum()) ** 2
            noise = float(np.sum(1.0 - weights ** 2))
            cr[name] = signal / (signal + noise)
        result.ave_per_factor = ave
        result.cr_per_factor = cr
    except Exception as exc:
        result.warnings.append(f"未报告 AVE/CR 与 Fornell-Larcker。{exc}")
        return

    if strict and len(factors) > 1:
        try:
            correlation = _latent_correlations(result.factor_cov, list(factors))
            fl = discriminant_fornell_larcker(ave, correlation)
            result.fl_matrix = fl.detail
            result.discriminant_fl_pass = fl.fornell_larcker_pass
        except Exception as exc:
            result.warnings.append(f"模型因子相关不可用，未报告 Fornell-Larcker。{exc}")


def _latent_correlations(pairs, names):
    """Build a complete symmetric matrix from standardized latent covariances."""
    if pairs is None or "因子相关" not in pairs:
        raise ValueError("缺少标准化因子相关。")
    corr = pd.DataFrame(np.nan, index=names, columns=names)
    for name in names:
        corr.at[name, name] = 1.0
    for a, b, value in pairs[["因子1", "因子2", "因子相关"]].itertuples(index=False, name=None):
        if a not in names or b not in names or not pd.isna(corr.at[a, b]) or not np.isfinite(value):
            raise ValueError("因子相关存在未知因子、重复项或无效值。")
        corr.at[a, b] = corr.at[b, a] = value
    if corr.isna().any().any():
        raise ValueError("模型未返回所有因子之间的相关。")
    return corr


def _fallback_loadings_per_factor(clean_df: pd.DataFrame,
                                    factors: Dict[str, List[str]],
                                    warnings_list: List[str]) -> pd.DataFrame:
    """semopy 拟合失败时的兜底：每个因子用 factor_analyzer 跑单因子提取标准化载荷。"""
    try:
        ensure_sklearn_compat()
        from factor_analyzer import FactorAnalyzer
    except Exception as e:
        warnings_list.append(f"无法回退计算载荷（factor_analyzer 不可用）：{e}")
        return pd.DataFrame()

    rows = []
    for fname, items in factors.items():
        items_avail = [it for it in items if it in clean_df.columns]
        if len(items_avail) < 2:
            continue
        sub = clean_df[items_avail]
        try:
            fa = FactorAnalyzer(n_factors=1, rotation=None, method="ml")
            fa.fit(sub)
            lambdas = fa.loadings_.flatten()
        except Exception:
            try:
                fa = FactorAnalyzer(n_factors=1, rotation=None, method="principal")
                fa.fit(sub)
                lambdas = fa.loadings_.flatten()
            except Exception as e2:
                warnings_list.append(f"因子「{fname}」载荷回退失败：{e2}")
                continue
        for it, lam in zip(items_avail, lambdas):
            rows.append({"因子": fname, "题目": it, "标准化载荷": float(lam)})
    return pd.DataFrame(rows)


def _extract_loadings_long(loadings_df: pd.DataFrame,
                            factors: Dict[str, List[str]]) -> pd.DataFrame:
    """把 CFA loadings 表统一成 long format ['因子', '题目', '标准化载荷']。

    支持两种输入：
    1. semopy 路径：列含 ['潜在变量', '观测变量', '标准载荷', ...] 的 long 表
    2. fallback 路径：行=题目、列=因子的 wide 表
    """
    if "潜在变量" in loadings_df.columns and "观测变量" in loadings_df.columns:
        out = loadings_df[["潜在变量", "观测变量", "标准载荷"]].copy()
        out.columns = ["因子", "题目", "标准化载荷"]
        return out

    # fallback wide 格式：每行一道题，每列一个因子
    rows = []
    for fname, items in factors.items():
        if fname not in loadings_df.columns:
            continue
        for it in items:
            if it in loadings_df.index:
                lam = loadings_df.loc[it, fname]
                if pd.notna(lam):
                    rows.append({"因子": fname, "题目": it, "标准化载荷": float(lam)})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# 便捷函数：单因子CFA
# ═══════════════════════════════════════════════════════════════

def single_factor_cfa(df: pd.DataFrame, items: List[str],
                      factor_name: str = "因子1") -> CFAResult:
    """对一组题目进行单因子CFA"""
    factors = {factor_name: items}
    return confirmatory_factor_analysis(df, factors)


def multi_factor_cfa_compare(
    df: pd.DataFrame,
    items: List[str],
    factor_models: List[Dict[str, List[str]]],
) -> pd.DataFrame:
    """
    比较多因子模型拟合。

    参数：
        items: 所有题目的列表
        factor_models: 多个因子模型
            [{"单因子": {"因子1": ["item1",...,"item6"]}},
             {"双因子": {"因子A": ["item1","item2","item3"],
                       "因子B": ["item4","item5","item6"]}}]

    返回：模型比较表
    """
    rows = []
    for model_dict in factor_models:
        for model_name, factors in model_dict.items():
            cfa_result = confirmatory_factor_analysis(df, factors)
            rows.append({
                "模型": model_name,
                "因子数": cfa_result.n_factors,
                "χ²": cfa_result.chi2,
                "df": cfa_result.chi2_df,
                "CFI": cfa_result.cfi,
                "TLI": cfa_result.tli,
                "RMSEA": cfa_result.rmsea,
                "SRMR": cfa_result.srmr,
                "AIC": cfa_result.aic,
                "BIC": cfa_result.bic,
                "拟合判断": cfa_result.fit_summary_zh[:60],
            })

    return pd.DataFrame(rows).sort_values("AIC")
