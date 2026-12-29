"""元分析：固定效应 / 随机效应模型 + 森林图

基于 numpy/scipy 实现 DerSimonian–Laird 随机效应模型。
生成森林图（matplotlib）和 APA7 格式报告。

输入格式：CSV 包含各研究的效应量（d/r/z）和标准误或 CI 边界。
"""

import numpy as np
import pandas as pd
from scipy import stats
from .meta_variance import estimate_variance as _estimate_tau2_reml, weighted_fit
from .group_sample import group_interval, group_number, group_p_text
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple
import io


@dataclass
class MetaResult:
    """元分析结果"""
    model: str               # "fixed", "random" (DL), or "reml"
    effect_type: str         # "d", "r", "z", "g", "log_or"
    k: int                   # 研究数
    pooled_effect: float
    pooled_se: float
    ci_lower: float
    ci_upper: float
    z_value: float
    p_value: float
    q_statistic: float       # 异质性 Q
    q_df: int
    q_p_value: float
    i_squared: float         # I² (%)
    tau_squared: float       # τ²（随机效应模型）
    study_weights: List[float]
    study_effects: List[float]
    study_cis: List[Tuple[float, float]]
    study_labels: List[str]
    forest_fig: Optional[object] = None  # matplotlib Figure
    # v6.0 新增可选字段（默认向后兼容）
    tau_method: str = "DL"
    egger_test: Optional[Dict[str, Any]] = None
    trim_and_fill: Optional[Dict[str, Any]] = None
    failsafe_n: Optional[Dict[str, Any]] = None
    subgroup_table: Optional[pd.DataFrame] = None
    meta_reg_table: Optional[pd.DataFrame] = None
    prisma_summary: Optional[Dict[str, Any]] = None
    study_ses: List[float] = field(default_factory=list)
    confidence: float = .95
    _raw: dict = field(default_factory=dict, repr=False, compare=False)
    diagnostics: List[str] = field(default_factory=list)
    source_columns: Dict[str, str] = field(default_factory=dict)
    input_confidence: Optional[float] = None

    def full_precision(self):
        """旧接口保留原先的输出小数位。计算、绘图和导出使用原始值。"""
        return replace(self, **self._raw, _raw={}) if self._raw else self

    @property
    def ci_label(self):
        return f"{100*self.confidence:g}% CI"

    @property
    def effect_label(self):
        return {"d": "Cohen's d", "g": "Hedges' g", "r": "r", "z": "Fisher's z",
                "log_or": "log(OR)"}.get(self.effect_type, self.effect_type)


def _model_name(model):
    model = str(model).strip().lower()
    if model == "dl":
        return "random"
    if model not in {"fixed", "random", "reml"}:
        raise ValueError("元分析模型须为 fixed、random（DL）或 reml。")
    return model


def _check_studies(effects, ses):
    if (effects.ndim != 1 or effects.shape != ses.shape or not np.isfinite(effects).all()
            or not np.isfinite(ses).all() or np.any(ses <= 0)):
        raise ValueError("效应量和标准误须为有限数，且每一项研究的标准误必须大于 0。")
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        if np.any(ses**2 == 0) or not np.isfinite(ses**2).all() or not np.isfinite(1. / ses**2).all():
            raise ValueError("标准误超出可测数值范围，请调整计量单位。")


def run_meta_analysis(
    df: pd.DataFrame,
    effect_col: str = "effect_size",
    se_col: Optional[str] = None,
    ci_lower_col: Optional[str] = None,
    ci_upper_col: Optional[str] = None,
    label_col: Optional[str] = None,
    effect_type: str = "d",
    model: str = "random",
    confidence: float = 0.95,
    generate_plot: bool = True,
    input_confidence: Optional[float] = None,
) -> MetaResult:
    """
    运行元分析。

    参数：
        df: 包含效应量及变异性指标的 DataFrame
        effect_col: 效应量列名
        se_col: 标准误列名（优先使用，如有）
        ci_lower_col / ci_upper_col: 置信区间边界（se_col 为空时使用）
        label_col: 研究标签列名
        effect_type: 效应量类型 "d" | "r" | "z"
        model: "fixed"、"random"（DL）或 "reml"
        confidence: 汇总结果的置信水平（默认 0.95）
        input_confidence: 根据原研究区间换算标准误时使用的置信水平，省略则沿用 confidence
        generate_plot: 是否生成森林图

    返回：
        MetaResult 包含汇总效应量、异质性指标和森林图
    """
    model = _model_name(model)
    if not 0. < confidence < 1.:
        raise ValueError("置信水平须在 0 和 1 之间。")
    effects = df[effect_col].to_numpy(dtype=float, na_value=np.nan)
    k = len(effects)
    if k < 2:
        raise ValueError(f"元分析至少需要2项研究，当前仅有 {k} 项。")

    z_crit = stats.norm.isf((1 - confidence) / 2)
    source = {"effect_col": effect_col}
    source_level = None
    if se_col and se_col in df.columns:
        if se_col == effect_col:
            raise ValueError("请为效应量和标准误选择不同的列。")
        ses = df[se_col].to_numpy(dtype=float, na_value=np.nan)
        source["se_col"] = se_col
    elif ci_lower_col and ci_upper_col:
        if len({effect_col, ci_lower_col, ci_upper_col}) != 3:
            raise ValueError("效应量与区间上下限必须选择不同的列。")
        source_level = confidence if input_confidence is None else input_confidence
        if isinstance(source_level, bool) or not 0. < source_level < 1.:
            raise ValueError("原研究区间置信水平须在 0 和 1 之间。")
        source.update(ci_lower_col=ci_lower_col, ci_upper_col=ci_upper_col)
        lo = df[ci_lower_col].to_numpy(dtype=float, na_value=np.nan)
        hi = df[ci_upper_col].to_numpy(dtype=float, na_value=np.nan)
        if (not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(hi <= lo)
                or np.any(effects < lo) or np.any(effects > hi)):
            raise ValueError("每项研究的区间边界须有限、递增，且包含其效应量。")
        ses = (hi - lo) / (2 * stats.norm.isf((1 - source_level) / 2))
    else:
        raise ValueError("必须提供 se_col 或 (ci_lower_col + ci_upper_col)。")
    _check_studies(effects, ses)
    labels = (df[label_col].tolist() if label_col and label_col in df.columns
              else [f"研究{i+1}" for i in range(k)])
    study_cis = [(float(e - z_crit * s), float(e + z_crit * s)) for e, s in zip(effects, ses)]
    result = _pool_studies(effects, ses, labels, study_cis, z_crit, effect_type, model, confidence)
    if label_col and label_col in df.columns:
        source["label_col"] = label_col
    result.source_columns = source
    result.input_confidence = None if source_level is None else float(source_level)
    # 自动附带发表偏倚诊断（k >= 3 时运行 Egger 与 Trim-and-Fill）
    if k >= 3:
        try:
            result.egger_test = egger_regression_test(effects, ses)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, ImportError) as exc:
            result.diagnostics.append(f"Egger 检验未计算，{exc}")
        try:
            result.trim_and_fill = trim_and_fill(effects, ses, model=model, confidence=confidence)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, ImportError) as exc:
            result.diagnostics.append(f"剪补法未计算，{exc}")
    try:
        result.failsafe_n = rosenthal_failsafe_n(effects, ses)
    except (ValueError, ArithmeticError) as exc:
        result.diagnostics.append(f"失安全数未计算，{exc}")

    if generate_plot:
        result.forest_fig = _generate_forest_plot(result)

    return result


def _pool_studies(effects, ses, labels, study_cis, z_crit, effect_type, model, confidence):
    """同一组未舍入的逆方差计算同时服务于汇总、二次分析和显示。"""
    k = len(effects)
    v = ses**2
    beta, se, tau = weighted_fit(effects, v, np.ones((k, 1)), model)
    pooled, pooled_se = float(beta[0]), float(se[0])
    weights = 1. / (v + tau)
    fixed = np.average(effects, weights=1. / v)
    q = float(np.sum((effects - fixed)**2 / v))
    df = k - 1
    z = pooled / pooled_se
    raw = dict(
        pooled_effect=pooled, pooled_se=pooled_se,
        ci_lower=float(pooled - z_crit*pooled_se), ci_upper=float(pooled + z_crit*pooled_se),
        z_value=z, p_value=float(2*stats.norm.sf(abs(z))),
        q_statistic=q, q_p_value=float(stats.chi2.sf(q, df)),
        i_squared=max(0., (q - df)/q * 100) if q else 0., tau_squared=tau,
        study_weights=(100 * weights / weights.sum()).tolist(),
        study_effects=effects.tolist(), study_ses=ses.tolist(),
    )
    precision = {"q_statistic": 3, "z_value": 3, "i_squared": 1, "study_weights": 1}
    display = {}
    for key, value in raw.items():
        digits = precision.get(key, 4)
        display[key] = [round(v, digits) for v in value] if isinstance(value, list) else round(value, digits)
    return MetaResult(
        model=model, effect_type=effect_type, k=k, q_df=df, study_cis=study_cis, study_labels=labels,
        tau_method={"fixed": "fixed", "random": "DL", "reml": "REML"}[model],
        confidence=float(confidence), _raw=raw, **display,
    )


def _generate_forest_plot(result: MetaResult):
    """生成森林图（matplotlib）"""
    result = result.full_precision()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, max(5, result.k * 0.5 + 2)))

    y_positions = list(range(result.k, 0, -1))

    # 各研究
    for i, (y, effect, (ci_l, ci_u), weight) in enumerate(
        zip(y_positions, result.study_effects, result.study_cis, result.study_weights)
    ):
        marker_size = max(20, weight * 2)
        ax.plot(effect, y, "o", markersize=np.sqrt(marker_size), color="black")
        ax.plot([ci_l, ci_u], [y, y], "k-", linewidth=1.5)

    # 汇总效应量（菱形）
    y_summary = 0
    summ = result.pooled_effect
    ci_l = result.ci_lower
    ci_u = result.ci_upper
    diamond_x = [ci_l, summ, ci_u, summ, ci_l]
    diamond_y = [y_summary, y_summary + 0.4, y_summary, y_summary - 0.4, y_summary]
    ax.fill(diamond_x, diamond_y, "black", alpha=0.8)

    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)

    all_y = y_positions + [y_summary]
    all_labels = result.study_labels + [
        f"汇总 ({result.model.upper()}) {group_interval(result.ci_lower, result.ci_upper)}"
    ]
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_labels, fontsize=9)

    ax.set_xlabel(f"{result.effect_label} ({result.ci_label})")
    ax.set_title(
        f"森林图 ({result.model.upper()}模型, k={result.k}, "
        f"I²={result.i_squared:.1f}%, Q({result.q_df})={result.q_statistic:.2f}, {group_p_text(result.q_p_value)})",
        fontsize=11,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig


def format_meta_report(result: MetaResult) -> str:
    """生成 APA7 格式元分析报告"""
    result = result.full_precision()
    ename = result.effect_label
    method = {"fixed": "固定效应", "random": "随机效应，DerSimonian–Laird 法",
              "reml": "随机效应，限制性最大似然法"}[result.model]
    lines = [
        "## 元分析结果", "",
        f"采用 {result.model.upper()} 模型（{method}），效应量指标为 {ename}，纳入 {result.k} 项研究。",
        "", "### 汇总效应量", "",
        f"{ename} = {group_number(result.pooled_effect)}, "
        f"{result.ci_label} {group_interval(result.ci_lower, result.ci_upper)}, "
        f"z = {result.z_value:.3f}, {group_p_text(result.p_value)}",
        "", "### 异质性检验", "",
        f"Q({result.q_df}) = {result.q_statistic:.3f}, {group_p_text(result.q_p_value)}",
        f"I² = {result.i_squared:.1f}%",
    ]
    if result.input_confidence is not None:
        lines.insert(3, f"标准误由原研究 {100 * result.input_confidence:g}% 双侧正态区间的宽度换算。")
    # I² 解释
    if result.i_squared < 25:
        lines.append("异质性低（I² < 25%），各研究间效应量变异较小。")
    elif result.i_squared < 50:
        lines.append("异质性中等（25% ≤ I² < 50%），存在一定程度的效应量变异。")
    elif result.i_squared < 75:
        lines.append("异质性较高（50% ≤ I² < 75%），效应量存在较大变异，建议探索调节变量。")
    else:
        lines.append("异质性很高（I² ≥ 75%），各研究间效应量变异极大，应谨慎解释汇总结果。")

    if result.model != "fixed":
        lines.append(f"研究间方差估计 τ² = {group_number(result.tau_squared, 4)}。")
    lines.extend(result.diagnostics)

    lines.extend([
        "",
        "### 各研究权重与效应量",
        "",
        f"| 研究 | 效应量 | {result.ci_label} | 权重(%) |",
        "|------|--------|--------|---------|",
    ])

    for i in range(result.k):
        lines.append(
            f"| {result.study_labels[i]} | {group_number(result.study_effects[i])} | "
            f"{group_interval(*result.study_cis[i])} | "
            f"{result.study_weights[i]:.1f} |"
        )

    lines.extend([
        "",
        f"| **汇总** | **{group_number(result.pooled_effect)}** | "
        f"**{group_interval(result.ci_lower, result.ci_upper)}** | **100.0** |",
        "",
        "*统计分析基于 APA 第7版报告规范。*",
    ])

    return "\n".join(lines)


# ===========================================================================
# v6.0 完整元分析工作台：效应量换算、REML、发表偏倚、亚组分析、元回归、PRISMA
# ===========================================================================

def convert_to_effect_size(kind: str, **kwargs) -> Tuple[float, float]:
    """将常见原始统计量换算为统一效应量及标准误 (effect, se)。

    支持 kind:
    - "means_sd": m1, sd1, n1, m2, sd2, n2 -> Hedges' g 与 SE
    - "r_n": r, n -> Fisher's z 与 SE = 1 / sqrt(n - 3)
    - "t_n": t, n1, n2 -> Hedges' g 与 SE
    - "or_ci": odds_ratio, ci_lower, ci_upper -> log(OR) 与 SE
    """
    k = (kind or "").lower().strip()
    def number(key):
        try:
            value = float(kwargs[key])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"请为 {key} 提供有效的数值。") from exc
        if not np.isfinite(value) or isinstance(kwargs[key], (bool, np.bool_)):
            raise ValueError(f"{key} 须为有限数值。")
        return value

    def count(key):
        value = number(key)
        if value < 2 or not value.is_integer():
            raise ValueError("每组样本量须为至少 2 的整数。")
        return value

    if k == "means_sd":
        m1, sd1, n1 = number("m1"), number("sd1"), count("n1")
        m2, sd2, n2 = number("m2"), number("sd2"), count("n2")
        df = n1 + n2 - 2.0
        if df <= 0:
            raise ValueError("样本量不足以计算 Hedges' g。")
        if sd1 < 0 or sd2 < 0:
            raise ValueError("标准差不能为负。")
        sd_pool = np.sqrt(((n1 - 1.0) * sd1 ** 2 + (n2 - 1.0) * sd2 ** 2) / df)
        if sd_pool <= 0:
            raise ValueError("合并标准差必须大于 0。")
        d = (m1 - m2) / sd_pool
        j = 1.0 - 3.0 / (4.0 * df - 1.0)
        g = d * j
        var_g = ((n1 + n2) / (n1 * n2) + (g ** 2) / (2.0 * (n1 + n2)))
        return float(g), float(np.sqrt(var_g))

    if k == "r_n":
        r = number("r")
        n = count("n")
        if not (-1.0 < r < 1.0) or n <= 3:
            raise ValueError("r 须在 (-1, 1) 内且 n > 3。")
        z = float(np.arctanh(r))
        se = float(1.0 / np.sqrt(n - 3.0))
        return z, se

    if k == "t_n":
        t_val = number("t")
        n1, n2 = count("n1"), count("n2")
        df = n1 + n2 - 2.0
        if df <= 0:
            raise ValueError("样本量不足。")
        d = t_val * np.sqrt((n1 + n2) / (n1 * n2))
        j = 1.0 - 3.0 / (4.0 * df - 1.0)
        g = d * j
        var_g = (n1 + n2) / (n1 * n2) + (g ** 2) / (2.0 * (n1 + n2))
        return float(g), float(np.sqrt(var_g))

    if k == "or_ci":
        or_v = number("odds_ratio")
        lo, hi = number("ci_lower"), number("ci_upper")
        if not 0 < lo <= or_v <= hi or lo == hi:
            raise ValueError("OR 和区间端点应为正值，区间必须递增且包含 OR。")
        log_or = float(np.log(or_v))
        se = float((np.log(hi) - np.log(lo)) / (2.0 * 1.959963984540054))
        return log_or, se

    raise ValueError(f"不支持的效应量换算类型：{kind}")


def egger_regression_test(effects: np.ndarray, ses: np.ndarray) -> Dict[str, Any]:
    """Egger 漏斗图不对称回归检验（SND = b0 + b1 * precision）。"""
    import statsmodels.api as sm

    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    if len(y) < 3 or np.any(s <= 0):
        raise ValueError("Egger 检验至少需要 3 项研究且 SE > 0。")
    _check_studies(y, s)
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(s)), 1./s))) < 2:
        raise ValueError("标准误无有效差异，无法识别 Egger 截距。")
    snd = y / s
    prec = 1.0 / s
    fit = sm.OLS(snd, sm.add_constant(prec)).fit()
    b0 = float(fit.params[0])
    se0 = float(fit.bse[0])
    t0 = float(fit.tvalues[0])
    p0 = float(fit.pvalues[0])
    if not np.isfinite([b0, se0, t0, p0]).all() or se0 <= 0:
        raise ValueError("Egger 回归缺少可估计的残差变异。")
    return {
        "intercept": round(b0, 4),
        "se": round(se0, 4),
        "t": round(t0, 3),
        "df": int(fit.df_resid),
        "p": p0,
        "bias_detected": bool(p0 < 0.05),
    }


def trim_and_fill(
    effects: np.ndarray,
    ses: np.ndarray,
    *,
    model: str = "random",
    max_iter: int = 20,
    confidence: float = .95,
) -> Dict[str, Any]:
    """Duval & Tweedie (2000) Trim-and-Fill 剪补法（L0 估计器）。"""
    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    k = len(y)
    if k < 3:
        raise ValueError("剪补法至少需要 3 项研究。")

    model = _model_name(model)
    _check_studies(y, s)
    if not 0. < confidence < 1.:
        raise ValueError("置信水平须在 0 和 1 之间。")

    def _pool(eff_arr: np.ndarray, se_arr: np.ndarray) -> Tuple[float, float]:
        beta, errors, _ = weighted_fit(eff_arr, se_arr**2, np.ones((len(eff_arr), 1)), model)
        return float(beta[0]), float(errors[0])

    mu_hat, _ = _pool(y, s)
    # 判断缺失侧（若偏正，则左尾缺失；否则右尾缺失）
    side = "left" if np.mean(y - mu_hat) >= 0 else "right"
    sign = 1.0 if side == "left" else -1.0

    k0 = 0
    for _ in range(max_iter):
        centered = sign * (y - mu_hat)
        ranks = stats.rankdata(np.abs(centered))
        signed_ranks = ranks * np.sign(centered)
        t_n = float(np.sum(signed_ranks[signed_ranks > 0]))
        k0_new = int(max(0, round((4.0 * t_n - k * (k + 1.0)) / (2.0 * k - 1.0))))
        k0_new = min(k0_new, k - 2)
        if k0_new == k0:
            break
        k0 = k0_new
        if k0 > 0:
            order = np.argsort(centered)
            keep_idx = order[: k - k0]
            mu_hat, _ = _pool(y[keep_idx], s[keep_idx])

    if k0 > 0:
        order = np.argsort(sign * (y - mu_hat))
        mirror_idx = order[k - k0 :]
        imp_y = 2.0 * mu_hat - y[mirror_idx]
        imp_s = s[mirror_idx]
        all_y = np.concatenate([y, imp_y])
        all_s = np.concatenate([s, imp_s])
    else:
        imp_y, imp_s = np.array([]), np.array([])
        all_y, all_s = y, s

    adj_mu, adj_se = _pool(all_y, all_s)
    z_c = float(stats.norm.isf((1.-confidence)/2))
    return {
        "k0": int(k0),
        "side": side,
        "adjusted_effect": adj_mu,
        "adjusted_se": adj_se,
        "ci_lower": adj_mu - z_c * adj_se,
        "ci_upper": adj_mu + z_c * adj_se,
        "imputed_effects": [round(float(v), 4) for v in imp_y],
        "imputed_ses": [round(float(v), 4) for v in imp_s],
    }


def rosenthal_failsafe_n(effects: np.ndarray, ses: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Rosenthal (1979) 失安全数 N_fs 及 5k+10 稳健性基准。"""
    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    k = len(y)
    z_sum = float(np.sum(y / s))
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    n_fs = max(0, int(np.ceil((z_sum / z_alpha) ** 2 - k)))
    threshold = 5 * k + 10
    return {
        "failsafe_n": n_fs,
        "threshold_5k_plus_10": threshold,
        "robust": bool(n_fs > threshold),
    }


def subgroup_meta_analysis(
    df: pd.DataFrame,
    effect_col: str,
    se_col: str,
    moderator_col: str,
    *,
    model: str = "random",
) -> Dict[str, Any]:
    """分类调节变量亚组元分析（各亚组汇总效应 + 组间异质性 Q_between）。"""
    model = _model_name(model)
    sub = df[[effect_col, se_col, moderator_col]].dropna().copy()
    sub[effect_col] = pd.to_numeric(sub[effect_col], errors="coerce")
    sub[se_col] = pd.to_numeric(sub[se_col], errors="coerce")
    sub = sub.dropna()

    rows = []
    sub_effs, sub_vars = [], []
    _check_studies(sub[effect_col].to_numpy(float), sub[se_col].to_numpy(float))
    if sub[moderator_col].nunique() < 2:
        raise ValueError("亚组比较至少需要两个有数据的组。")
    for grp, gdf in sub.groupby(moderator_col, observed=True):
        if len(gdf) < 2:
            e = float(gdf[effect_col].iloc[0])
            s = float(gdf[se_col].iloc[0])
            rows.append({
                "亚组": str(grp), "k": 1, "汇总效应": e, "SE": s,
                "95% CI": group_interval(e - 1.959963984540054*s, e + 1.959963984540054*s), "I² (%)": 0.0,
            })
            sub_effs.append(e)
            sub_vars.append(s ** 2)
        else:
            r = run_meta_analysis(gdf, effect_col=effect_col, se_col=se_col, model=model, generate_plot=False).full_precision()
            rows.append({
                "亚组": str(grp), "k": r.k, "汇总效应": r.pooled_effect, "SE": r.pooled_se,
                "95% CI": group_interval(r.ci_lower, r.ci_upper), "I² (%)": r.i_squared,
            })
            sub_effs.append(r.pooled_effect)
            sub_vars.append(r.pooled_se ** 2)

    se_arr = np.asarray(sub_effs, dtype=float)
    w_arr = 1.0 / np.asarray(sub_vars, dtype=float)
    mu_all = float(np.sum(w_arr * se_arr) / np.sum(w_arr))
    q_between = float(np.sum(w_arr * (se_arr - mu_all) ** 2))
    df_b = max(1, len(rows) - 1)
    p_b = float(stats.chi2.sf(q_between, df_b))
    return {
        "subgroup_table": pd.DataFrame(rows),
        "q_between": round(q_between, 3),
        "df_between": df_b,
        "p_between": p_b,
    }


def meta_regression(
    df: pd.DataFrame,
    effect_col: str,
    se_col: str,
    moderators: List[str],
    *,
    model: str = "random",
) -> Dict[str, Any]:
    """混合效应加权最小二乘（WLS）元回归，输出调节变量斜率、残余 τ² 与 R²_analog。"""
    model = _model_name(model)
    cols = [effect_col, se_col] + list(moderators)
    if not moderators or len(set(cols)) != len(cols):
        raise ValueError("请选择至少一个调节变量，且各列不得重复。")
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < len(moderators) + 2:
        raise ValueError("元回归研究数量不足以估计所选调节变量。")
    y = sub[effect_col].to_numpy(dtype=float)
    s = sub[se_col].to_numpy(dtype=float)
    _check_studies(y, s)
    v = s**2
    x = np.column_stack((np.ones(len(y)), sub[moderators].to_numpy(dtype=float)))
    if not np.isfinite(x).all() or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("调节变量必须有限，且不可为常量或完全共线。")
    _, _, tau2_null = weighted_fit(y, v, x[:, :1], model)
    coef, errors, tau2_res = weighted_fit(y, v, x, model)
    names = ["截距"] + list(moderators)
    rows = []
    for i, nm in enumerate(names):
        b = float(coef[i])
        se = float(errors[i])
        z = b / se if se > 0 else 0.0
        p = float(2.0 * stats.norm.sf(abs(z)))
        rows.append({"调节变量": nm, "B": b, "SE": se, "z": z, "p": p})

    r2_analog = max(0.0, min(1.0, 1.0 - (tau2_res / tau2_null))) if tau2_null > 0 else 0.0
    return {
        "coef_table": pd.DataFrame(rows),
        "tau2_residual": tau2_res,
        "r2_analog": round(r2_analog, 4),
        "k": len(y),
    }


def build_prisma_diagram(
    identified: int,
    duplicates: int,
    screened: int,
    excluded_screen: int,
    full_text: int,
    excluded_full: int,
    included: int,
) -> Dict[str, Any]:
    """生成 PRISMA 2020 文献筛选流程图（结构化统计 + Mermaid 流程图 + APA 摘要）。"""
    mermaid = "\n".join([
        "flowchart TD",
        f'    A["数据库检索识别 (n = {identified})"] --> B["去重后进入初筛 (n = {screened})"]',
        f'    A -.-> A1["剔除重复记录 (n = {duplicates})"]',
        f'    B --> C["全文评估 (n = {full_text})"]',
        f'    B -.-> B1["标题/摘要排除 (n = {excluded_screen})"]',
        f'    C --> D["最终纳入定量元分析 (n = {included})"]',
        f'    C -.-> C1["全文排除 (n = {excluded_full})"]',
    ])
    apa = (
        f"按照 PRISMA 2020 规范，共检索识别文献 {identified} 篇，剔除重复 {duplicates} 篇后对 {screened} 篇进行标题与摘要初筛；"
        f"排除不符文献 {excluded_screen} 篇后对 {full_text} 篇进行全文评估，进一步排除 {excluded_full} 篇，最终纳入 {included} 项研究进入定量元分析。"
    )
    return {
        "counts": {
            "identified": identified, "duplicates": duplicates, "screened": screened,
            "excluded_screen": excluded_screen, "full_text": full_text,
            "excluded_full": excluded_full, "included": included,
        },
        "mermaid": mermaid,
        "apa_text_zh": apa,
    }
