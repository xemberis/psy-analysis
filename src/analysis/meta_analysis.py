"""元分析：固定效应 / 随机效应模型 + 森林图

基于 numpy/scipy 实现 DerSimonian–Laird 随机效应模型。
生成森林图（matplotlib）和 APA7 格式报告。

输入格式：CSV 包含各研究的效应量（d/r/z）和标准误或 CI 边界。
"""

import numpy as np
import pandas as pd
from scipy import optimize, stats
from dataclasses import dataclass, field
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
        model: "fixed" 或 "random"
        confidence: 置信水平（默认 0.95）
        generate_plot: 是否生成森林图

    返回：
        MetaResult 包含汇总效应量、异质性指标和森林图
    """
    effects = df[effect_col].values.astype(float)
    k = len(effects)
    if k < 2:
        raise ValueError(f"元分析至少需要2项研究，当前仅有 {k} 项。")

    # 确定标准误
    if se_col and se_col in df.columns:
        ses = df[se_col].values.astype(float)
    elif ci_lower_col and ci_upper_col:
        z_crit = stats.norm.ppf(1 - (1 - confidence) / 2)
        ses = (df[ci_upper_col].values.astype(float) - df[ci_lower_col].values.astype(float)) / (2 * z_crit)
    else:
        raise ValueError("必须提供 se_col 或 (ci_lower_col + ci_upper_col)。")

    # 研究标签
    if label_col and label_col in df.columns:
        labels = df[label_col].tolist()
    else:
        labels = [f"研究{i+1}" for i in range(k)]

    # 计算 CI
    z_crit = stats.norm.ppf(1 - (1 - confidence) / 2)
    study_cis = [(e - z_crit * s, e + z_crit * s) for e, s in zip(effects, ses)]

    if model == "fixed":
        result = _fixed_effect_meta(effects, ses, labels, study_cis, z_crit, effect_type, k)
    elif model == "reml":
        result = _reml_effect_meta(effects, ses, labels, study_cis, z_crit, effect_type, k)
    else:
        result = _random_effect_meta(effects, ses, labels, study_cis, z_crit, effect_type, k)

    result.study_ses = [round(float(s), 4) for s in ses]
    # 自动附带发表偏倚诊断（k >= 3 时运行 Egger 与 Trim-and-Fill）
    if k >= 3:
        try:
            result.egger_test = egger_regression_test(effects, ses)
        except Exception:
            pass
        try:
            result.trim_and_fill = trim_and_fill(effects, ses, model=model)
        except Exception:
            pass
    try:
        result.failsafe_n = rosenthal_failsafe_n(effects, ses)
    except Exception:
        pass

    if generate_plot:
        result.forest_fig = _generate_forest_plot(result)

    return result


def _fixed_effect_meta(
    effects: np.ndarray, ses: np.ndarray,
    labels: List[str], study_cis: List[Tuple[float, float]],
    z_crit: float, effect_type: str, k: int,
) -> MetaResult:
    """固定效应模型（逆方差加权）"""
    # 权重 = 1/方差
    variances = ses ** 2
    weights = 1.0 / variances
    sum_w = np.sum(weights)

    # 汇总效应量
    pooled = np.sum(weights * effects) / sum_w
    pooled_se = np.sqrt(1.0 / sum_w)

    ci_lower = pooled - z_crit * pooled_se
    ci_upper = pooled + z_crit * pooled_se

    z_val = pooled / pooled_se
    p_val = 2 * (1 - stats.norm.cdf(abs(z_val)))

    # 异质性 Q
    q_stat = np.sum(weights * (effects - pooled) ** 2)
    q_df = k - 1
    q_p = 1 - stats.chi2.cdf(q_stat, q_df) if q_df > 0 else 1.0

    # I²
    i_sq = max(0, (q_stat - q_df) / q_stat * 100) if q_stat > 0 else 0.0

    return MetaResult(
        model="fixed",
        effect_type=effect_type,
        k=k,
        pooled_effect=round(float(pooled), 4),
        pooled_se=round(float(pooled_se), 4),
        ci_lower=round(float(ci_lower), 4),
        ci_upper=round(float(ci_upper), 4),
        z_value=round(float(z_val), 3),
        p_value=round(float(p_val), 4),
        q_statistic=round(float(q_stat), 3),
        q_df=q_df,
        q_p_value=round(float(q_p), 4),
        i_squared=round(float(i_sq), 1),
        tau_squared=0.0,
        study_weights=[round(float(w / sum_w * 100), 1) for w in weights],
        study_effects=[round(float(e), 4) for e in effects],
        study_cis=study_cis,
        study_labels=labels,
    )


def _random_effect_meta(
    effects: np.ndarray, ses: np.ndarray,
    labels: List[str], study_cis: List[Tuple[float, float]],
    z_crit: float, effect_type: str, k: int,
) -> MetaResult:
    """随机效应模型（DerSimonian–Laird 方法）"""
    variances = ses ** 2
    weights_fe = 1.0 / variances

    # 固定效应汇总（用于 Q 计算）
    pooled_fe = np.sum(weights_fe * effects) / np.sum(weights_fe)
    q_stat = np.sum(weights_fe * (effects - pooled_fe) ** 2)
    q_df = k - 1

    # 计算 τ² (DerSimonian–Laird)
    c = np.sum(weights_fe) - np.sum(weights_fe ** 2) / np.sum(weights_fe)
    tau_sq = max(0, (q_stat - q_df) / c) if c > 0 and q_stat > q_df else 0.0

    # 随机效应权重
    weights_re = 1.0 / (variances + tau_sq)
    sum_w_re = np.sum(weights_re)

    pooled_re = np.sum(weights_re * effects) / sum_w_re
    pooled_se_re = np.sqrt(1.0 / sum_w_re)

    ci_lower = pooled_re - z_crit * pooled_se_re
    ci_upper = pooled_re + z_crit * pooled_se_re

    z_val = pooled_re / pooled_se_re
    p_val = 2 * (1 - stats.norm.cdf(abs(z_val)))

    # I²
    i_sq = max(0, (q_stat - q_df) / q_stat * 100) if q_stat > 0 else 0.0

    q_p = 1 - stats.chi2.cdf(q_stat, q_df) if q_df > 0 else 1.0

    return MetaResult(
        model="random",
        effect_type=effect_type,
        k=k,
        pooled_effect=round(float(pooled_re), 4),
        pooled_se=round(float(pooled_se_re), 4),
        ci_lower=round(float(ci_lower), 4),
        ci_upper=round(float(ci_upper), 4),
        z_value=round(float(z_val), 3),
        p_value=round(float(p_val), 4),
        q_statistic=round(float(q_stat), 3),
        q_df=q_df,
        q_p_value=round(float(q_p), 4),
        i_squared=round(float(i_sq), 1),
        tau_squared=round(float(tau_sq), 4),
        study_weights=[round(float(w / sum_w_re * 100), 1) for w in weights_re],
        study_effects=[round(float(e), 4) for e in effects],
        study_cis=study_cis,
        study_labels=labels,
    )


def _generate_forest_plot(result: MetaResult):
    """生成森林图（matplotlib）"""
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
        f"汇总 ({result.model.upper()}) [{result.ci_lower:.3f}, {result.ci_upper:.3f}]"
    ]
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_labels, fontsize=9)

    if result.effect_type == "d":
        xlabel = "Cohen's d"
    elif result.effect_type == "z":
        xlabel = "Fisher's z"
    else:
        xlabel = "r"
    ax.set_xlabel(f"{xlabel} (95% CI)")
    ax.set_title(
        f"森林图 ({result.model.upper()}模型, k={result.k}, "
        f"I²={result.i_squared:.1f}%, Q({result.q_df})={result.q_statistic:.2f}, p={result.q_p_value:.4f})",
        fontsize=11,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    return fig


def format_meta_report(result: MetaResult) -> str:
    """生成 APA7 格式元分析报告"""
    effect_names = {"d": "Cohen's d", "r": "r", "z": "Fisher's z"}
    ename = effect_names.get(result.effect_type, result.effect_type)

    lines = [
        "## 元分析结果",
        "",
        f"模型：{result.model.upper()}（{'固定效应' if result.model == 'fixed' else '随机效应，DerSimonian–Laird法'}）",
        f"效应量指标：{ename}",
        f"纳入研究数：k = {result.k}",
        "",
        "### 汇总效应量",
        "",
        f"{ename} = {result.pooled_effect:.3f}, "
        f"95% CI [{result.ci_lower:.3f}, {result.ci_upper:.3f}], "
        f"z = {result.z_value:.3f}, p = {result.p_value:.4f}",
        "",
        "### 异质性检验",
        "",
        f"Q({result.q_df}) = {result.q_statistic:.3f}, p = {result.q_p_value:.4f}",
        f"I² = {result.i_squared:.1f}%",
    ]

    # I² 解释
    if result.i_squared < 25:
        lines.append("异质性低（I² < 25%），各研究间效应量变异较小。")
    elif result.i_squared < 50:
        lines.append("异质性中等（25% ≤ I² < 50%），存在一定程度的效应量变异。")
    elif result.i_squared < 75:
        lines.append("异质性较高（50% ≤ I² < 75%），效应量存在较大变异，建议探索调节变量。")
    else:
        lines.append("异质性很高（I² ≥ 75%），各研究间效应量变异极大，应谨慎解释汇总结果。")

    if result.model == "random" and result.tau_squared > 0:
        lines.append(
            f"\nτ² = {result.tau_squared:.4f}（组间变异估计），"
            f"表明真实效应量在研究间存在差异。"
        )

    lines.extend([
        "",
        "### 各研究权重与效应量",
        "",
        "| 研究 | 效应量 | 95% CI | 权重(%) |",
        "|------|--------|--------|---------|",
    ])

    for i in range(result.k):
        lines.append(
            f"| {result.study_labels[i]} | {result.study_effects[i]:.3f} | "
            f"[{result.study_cis[i][0]:.3f}, {result.study_cis[i][1]:.3f}] | "
            f"{result.study_weights[i]:.1f} |"
        )

    lines.extend([
        "",
        f"| **汇总** | **{result.pooled_effect:.3f}** | "
        f"**[{result.ci_lower:.3f}, {result.ci_upper:.3f}]** | **100.0** |",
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
    if k == "means_sd":
        m1, sd1, n1 = float(kwargs["m1"]), float(kwargs["sd1"]), float(kwargs["n1"])
        m2, sd2, n2 = float(kwargs["m2"]), float(kwargs["sd2"]), float(kwargs["n2"])
        df = n1 + n2 - 2.0
        if df <= 0:
            raise ValueError("样本量不足以计算 Hedges' g。")
        sd_pool = np.sqrt(((n1 - 1.0) * sd1 ** 2 + (n2 - 1.0) * sd2 ** 2) / df)
        if sd_pool <= 0:
            raise ValueError("合并标准差必须大于 0。")
        d = (m1 - m2) / sd_pool
        j = 1.0 - 3.0 / (4.0 * df - 1.0)
        g = d * j
        var_g = ((n1 + n2) / (n1 * n2) + (g ** 2) / (2.0 * (n1 + n2)))
        return round(float(g), 4), round(float(np.sqrt(var_g)), 4)

    if k == "r_n":
        r = float(kwargs["r"])
        n = float(kwargs["n"])
        if not (-1.0 < r < 1.0) or n <= 3:
            raise ValueError("r 须在 (-1, 1) 内且 n > 3。")
        z = float(np.arctanh(r))
        se = float(1.0 / np.sqrt(n - 3.0))
        return round(z, 4), round(se, 4)

    if k == "t_n":
        t_val = float(kwargs["t"])
        n1, n2 = float(kwargs["n1"]), float(kwargs["n2"])
        df = n1 + n2 - 2.0
        if df <= 0:
            raise ValueError("样本量不足。")
        d = t_val * np.sqrt((n1 + n2) / (n1 * n2))
        j = 1.0 - 3.0 / (4.0 * df - 1.0)
        g = d * j
        var_g = (n1 + n2) / (n1 * n2) + (g ** 2) / (2.0 * (n1 + n2))
        return round(float(g), 4), round(float(np.sqrt(var_g)), 4)

    if k == "or_ci":
        or_v = float(kwargs["odds_ratio"])
        lo, hi = float(kwargs["ci_lower"]), float(kwargs["ci_upper"])
        if or_v <= 0 or lo <= 0 or hi <= 0 or hi <= lo:
            raise ValueError("OR 与置信区间必须为正且上限大于下限。")
        log_or = float(np.log(or_v))
        se = float((np.log(hi) - np.log(lo)) / (2.0 * 1.959963984540054))
        return round(log_or, 4), round(se, 4)

    raise ValueError(f"不支持的效应量换算类型：{kind}")


def _estimate_tau2_reml(effects: np.ndarray, variances: np.ndarray) -> float:
    """精确极大化限制极大似然（REML）剖面函数估计组间方差 τ²。"""
    def _neg_reml(tau2: float) -> float:
        vi = variances + max(0.0, tau2)
        w = 1.0 / vi
        sw = float(np.sum(w))
        mu = float(np.sum(w * effects) / sw)
        return 0.5 * (
            float(np.sum(np.log(vi)))
            + float(np.log(sw))
            + float(np.sum(w * (effects - mu) ** 2))
        )

    upper = max(1.0, float(np.var(effects, ddof=1)) * 10.0)
    res = optimize.minimize_scalar(_neg_reml, bounds=(0.0, upper), method="bounded")
    return float(max(0.0, res.x)) if res.success else 0.0


def _reml_effect_meta(
    effects: np.ndarray, ses: np.ndarray,
    labels: List[str], study_cis: List[Tuple[float, float]],
    z_crit: float, effect_type: str, k: int,
) -> MetaResult:
    """随机效应模型（REML 估计 τ²）。"""
    variances = ses ** 2
    weights_fe = 1.0 / variances
    pooled_fe = float(np.sum(weights_fe * effects) / np.sum(weights_fe))
    q_stat = float(np.sum(weights_fe * (effects - pooled_fe) ** 2))
    q_df = k - 1
    q_p = float(1.0 - stats.chi2.cdf(q_stat, q_df)) if q_df > 0 else 1.0
    i_sq = max(0.0, (q_stat - q_df) / q_stat * 100.0) if q_stat > 0 else 0.0

    tau_sq = _estimate_tau2_reml(effects, variances)
    weights_re = 1.0 / (variances + tau_sq)
    sum_w = float(np.sum(weights_re))
    pooled = float(np.sum(weights_re * effects) / sum_w)
    pooled_se = float(np.sqrt(1.0 / sum_w))
    ci_lo = pooled - z_crit * pooled_se
    ci_hi = pooled + z_crit * pooled_se
    z_val = pooled / pooled_se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_val))))

    return MetaResult(
        model="reml",
        effect_type=effect_type,
        k=k,
        pooled_effect=round(pooled, 4),
        pooled_se=round(pooled_se, 4),
        ci_lower=round(ci_lo, 4),
        ci_upper=round(ci_hi, 4),
        z_value=round(z_val, 3),
        p_value=round(p_val, 4),
        q_statistic=round(q_stat, 3),
        q_df=q_df,
        q_p_value=round(q_p, 4),
        i_squared=round(i_sq, 1),
        tau_squared=round(tau_sq, 4),
        study_weights=[round(float(w / sum_w * 100), 1) for w in weights_re],
        study_effects=[round(float(e), 4) for e in effects],
        study_cis=study_cis,
        study_labels=labels,
        tau_method="REML",
    )


def egger_regression_test(effects: np.ndarray, ses: np.ndarray) -> Dict[str, Any]:
    """Egger 漏斗图不对称回归检验（SND = b0 + b1 * precision）。"""
    import statsmodels.api as sm

    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    if len(y) < 3 or np.any(s <= 0):
        raise ValueError("Egger 检验至少需要 3 项研究且 SE > 0。")
    snd = y / s
    prec = 1.0 / s
    fit = sm.OLS(snd, sm.add_constant(prec)).fit()
    b0 = float(fit.params[0])
    se0 = float(fit.bse[0])
    t0 = float(fit.tvalues[0])
    p0 = float(fit.pvalues[0])
    return {
        "intercept": round(b0, 4),
        "se": round(se0, 4),
        "t": round(t0, 3),
        "df": int(fit.df_resid),
        "p": round(p0, 4),
        "bias_detected": bool(p0 < 0.05),
    }


def trim_and_fill(
    effects: np.ndarray,
    ses: np.ndarray,
    *,
    model: str = "random",
    max_iter: int = 20,
) -> Dict[str, Any]:
    """Duval & Tweedie (2000) Trim-and-Fill 剪补法（L0 估计器）。"""
    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    k = len(y)
    if k < 3:
        raise ValueError("剪补法至少需要 3 项研究。")

    def _pool(eff_arr: np.ndarray, se_arr: np.ndarray) -> Tuple[float, float]:
        v = se_arr ** 2
        if model == "fixed":
            tau2 = 0.0
        elif model == "reml":
            tau2 = _estimate_tau2_reml(eff_arr, v)
        else:
            w0 = 1.0 / v
            mu0 = float(np.sum(w0 * eff_arr) / np.sum(w0))
            q = float(np.sum(w0 * (eff_arr - mu0) ** 2))
            c = float(np.sum(w0) - np.sum(w0 ** 2) / np.sum(w0))
            tau2 = max(0.0, (q - (len(eff_arr) - 1)) / c) if c > 0 else 0.0
        w = 1.0 / (v + tau2)
        mu = float(np.sum(w * eff_arr) / np.sum(w))
        return mu, float(np.sqrt(1.0 / np.sum(w)))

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
    z_c = 1.959963984540054
    return {
        "k0": int(k0),
        "side": side,
        "adjusted_effect": round(adj_mu, 4),
        "adjusted_se": round(adj_se, 4),
        "ci_lower": round(adj_mu - z_c * adj_se, 4),
        "ci_upper": round(adj_mu + z_c * adj_se, 4),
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
    sub = df[[effect_col, se_col, moderator_col]].dropna().copy()
    sub[effect_col] = pd.to_numeric(sub[effect_col], errors="coerce")
    sub[se_col] = pd.to_numeric(sub[se_col], errors="coerce")
    sub = sub.dropna()

    rows = []
    sub_effs, sub_vars = [], []
    for grp, gdf in sub.groupby(moderator_col):
        if len(gdf) < 2:
            e = float(gdf[effect_col].iloc[0])
            s = float(gdf[se_col].iloc[0])
            rows.append({
                "亚组": str(grp), "k": 1, "汇总效应": round(e, 4), "SE": round(s, 4),
                "95% CI": f"[{e - 1.96 * s:.3f}, {e + 1.96 * s:.3f}]", "I² (%)": 0.0,
            })
            sub_effs.append(e)
            sub_vars.append(s ** 2)
        else:
            r = run_meta_analysis(gdf, effect_col=effect_col, se_col=se_col, model=model, generate_plot=False)
            rows.append({
                "亚组": str(grp), "k": r.k, "汇总效应": r.pooled_effect, "SE": r.pooled_se,
                "95% CI": f"[{r.ci_lower:.3f}, {r.ci_upper:.3f}]", "I² (%)": r.i_squared,
            })
            sub_effs.append(r.pooled_effect)
            sub_vars.append(r.pooled_se ** 2)

    se_arr = np.asarray(sub_effs, dtype=float)
    w_arr = 1.0 / np.maximum(np.asarray(sub_vars, dtype=float), 1e-12)
    mu_all = float(np.sum(w_arr * se_arr) / np.sum(w_arr))
    q_between = float(np.sum(w_arr * (se_arr - mu_all) ** 2))
    df_b = max(1, len(rows) - 1)
    p_b = float(stats.chi2.sf(q_between, df_b))
    return {
        "subgroup_table": pd.DataFrame(rows),
        "q_between": round(q_between, 3),
        "df_between": df_b,
        "p_between": round(p_b, 4),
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
    import statsmodels.api as sm

    cols = [effect_col, se_col] + list(moderators)
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < len(moderators) + 2:
        raise ValueError("元回归研究数量不足以估计所选调节变量。")

    y = sub[effect_col].to_numpy(dtype=float)
    v = sub[se_col].to_numpy(dtype=float) ** 2
    X = sm.add_constant(sub[moderators].to_numpy(dtype=float))

    # 空模型 τ²
    base = run_meta_analysis(sub, effect_col=effect_col, se_col=se_col, model=model, generate_plot=False)
    tau2_null = base.tau_squared

    # 第一步固定效应 WLS 求残差 Q_E，估算残余 τ²_resid
    w_fe = 1.0 / v
    fit_fe = sm.WLS(y, X, weights=w_fe).fit()
    qe = float(np.sum(w_fe * (y - fit_fe.fittedvalues) ** 2))
    df_e = max(1, len(y) - X.shape[1])
    if model == "fixed":
        tau2_res = 0.0
    else:
        W = np.diag(w_fe)
        H_mat = X @ np.linalg.pinv(X.T @ W @ X) @ X.T @ W
        c_val = float(np.sum(w_fe) - np.trace(W @ H_mat))
        tau2_res = max(0.0, (qe - df_e) / c_val) if c_val > 0 else 0.0

    w_mix = 1.0 / (v + tau2_res)
    fit = sm.WLS(y, X, weights=w_mix).fit()
    names = ["截距"] + list(moderators)
    rows = []
    for i, nm in enumerate(names):
        b = float(fit.params[i])
        se = float(fit.bse[i])
        z = b / se if se > 0 else 0.0
        p = float(2.0 * stats.norm.sf(abs(z)))
        rows.append({"调节变量": nm, "B": round(b, 4), "SE": round(se, 4), "z": round(z, 3), "p": round(p, 4)})

    r2_analog = max(0.0, min(1.0, 1.0 - (tau2_res / tau2_null))) if tau2_null > 0 else 0.0
    return {
        "coef_table": pd.DataFrame(rows),
        "tau2_residual": round(tau2_res, 4),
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
