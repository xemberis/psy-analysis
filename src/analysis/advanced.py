"""高级分析：ANCOVA / 中介效应 / 调节效应"""
import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Optional, List, Callable

logger = logging.getLogger(__name__)


@dataclass
class AdvancedResult:
    test_type: str  # "ancova", "mediation", "serial_mediation", "moderation", "moderated_mediation"
    model_summary: pd.DataFrame
    coef_table: pd.DataFrame
    effect_size: float = 0.0
    effect_size_name: str = ""
    bootstrap_ci: Optional[pd.DataFrame] = None
    simple_slopes: Optional[pd.DataFrame] = None
    std_coef_table: Optional[pd.DataFrame] = None  # 完全标准化系数
    jn_result: Optional[dict] = None               # Johnson-Neyman 显著域解析结果
    contrasts: Optional[pd.DataFrame] = None       # 链式/并列中介路径差值对比
    imm_table: Optional[pd.DataFrame] = None       # Index of Moderated Mediation
    conditional_indirect: Optional[pd.DataFrame] = None  # 条件间接效应表
    missing_warning: str = ""
    warning: str = ""


def ancova(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    covs: List[str],
) -> AdvancedResult:
    """
    协方差分析（ANCOVA）。
    在控制协变量的影响下，比较分组之间的因变量均值差异。

    参数：
        dv: 因变量
        iv: 自变量（分组变量，分类）
        covs: 协变量列表（连续变量）
    """
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    cols = [dv, iv] + covs
    clean = df[cols].copy()
    clean[dv] = pd.to_numeric(clean[dv], errors="coerce")
    for c in covs:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna()
    clean[iv] = clean[iv].astype(str)

    cov_str = " + ".join(covs)
    formula = f"Q('{dv}') ~ C(Q('{iv}')) + {cov_str}"

    model = ols(formula, data=clean).fit()
    anova_table = sm.stats.anova_lm(model, typ=3)

    rows = []
    for source in anova_table.index:
        row_data = anova_table.loc[source]
        rows.append({
            "来源": source,
            "平方和(SS)": round(float(row_data["sum_sq"]), 3),
            "df": int(row_data["df"]),
            "均方(MS)": round(float(row_data["sum_sq"] / row_data["df"]), 3) if row_data["df"] > 0 else 0,
            "F": round(float(row_data["F"]), 3) if not np.isnan(row_data["F"]) else "-",
            "p": round(float(row_data["PR(>F)"]), 4) if not np.isnan(row_data["PR(>F)"]) else "-",
        })

    ss_resid = model.ssr
    ss_iv = 0
    for source in anova_table.index:
        if source == f"C(Q('{iv}'))":
            ss_iv = anova_table.loc[source, "sum_sq"]
    eta_sq_p = ss_iv / (ss_iv + ss_resid) if (ss_iv + ss_resid) > 0 else 0.0

    # 调整后均值
    adj_means = _adjusted_means(clean, dv, iv, covs)

    return AdvancedResult(
        test_type="ancova",
        model_summary=pd.DataFrame(rows),
        coef_table=adj_means,
        effect_size=round(eta_sq_p, 3),
        effect_size_name="η²p (偏eta²)",
    )


def _adjusted_means(clean, dv, iv, covs):
    """计算调整后均值"""
    import statsmodels.api as sm

    groups = clean[iv].unique()
    rows = []
    for g in groups:
        g_data = clean[clean[iv] == g]
        X = sm.add_constant(g_data[covs])
        y = g_data[dv]
        try:
            model = sm.OLS(y, X).fit()
            X_mean = sm.add_constant(pd.DataFrame([clean[covs].mean()], columns=covs))
            adj_mean = model.predict(X_mean).iloc[0]
        except Exception as exc:
            logger.debug("OLS 调整均值失败，回退组均值: %s", exc)
            adj_mean = g_data[dv].mean()

        rows.append({
            "组别": str(g),
            "N": len(g_data),
            "原始均值": round(g_data[dv].mean(), 2),
            "调整后均值": round(adj_mean, 2),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 中介效应分析（Bootstrap法，仅用偏差校正Bootstrap CI判断）
# ===========================================================================

class MediationInputError(ValueError):
    """中介计算无法完成，消息可直接显示给操作人。"""


def _bootstrap_paths(values, n_bootstrap, seed, progress_callback):
    """每轮仍按原顺序抽取 n 行，用相同的标准化和带截距 OLS 求各条路径。

    列顺序为 X、一个或多个 M、Y。复用固定形状的设计矩阵，避免每轮重建
    DataFrame 和列索引。任意路径不可用时整轮排除，保持各路径和总量配对。
    """
    import statsmodels.api as sm

    n, width = values.shape
    rng = np.random.default_rng(seed)
    design = np.ones((n, width), order="F")
    samples = []
    for b in range(1, n_bootstrap + 1):
        # 进度指尝试次数。回调异常应照常向上传递，不能算作某一轮拟合失败。
        idx = rng.integers(0, n, size=n)
        sample = np.asfortranarray(values[idx])
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                if np.any(np.ptp(sample, axis=0) == 0):
                    continue
                sample -= sample.mean(axis=0)
                sample /= np.sqrt(np.sum(sample * sample, axis=0) / (n - 1))
                design[:, 1:] = sample[:, :-1]
                a = [
                    sm.OLS(sample[:, j], design[:, :2], hasconst=True).fit().params[1]
                    for j in range(1, width - 1)
                ]
                coefficients = sm.OLS(sample[:, -1], design, hasconst=True).fit().params[2:]
                effects = np.multiply(a, coefficients)
                if np.isfinite(effects).all() and np.isfinite(sum(effects)):
                    samples.append(effects)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
            logger.debug("Bootstrap 拟合失败，排除第 %s 次重采样（%s）", b, type(exc).__name__)
        finally:
            if progress_callback is not None and b % 500 == 0:
                progress_callback(b, n_bootstrap)
    if not samples:
        raise MediationInputError("无法计算中介效应区间，所有重采样均无有效结果。请检查各变量的取值和缺失。")
    return np.array(samples)


def mediation_analysis(
    df: pd.DataFrame,
    x: str,
    m,  # str or List[str] — 支持单个或多个并列中介
    y: str,
    n_bootstrap: int = 5000,
    seed: int = 42,
    progress_callback: Optional[Callable] = None,
    covariates: Optional[List[str]] = None,
) -> AdvancedResult:
    """
    中介效应分析（Bias-Corrected Bootstrap）。

    仅用Bootstrap直接检验间接效应a*b的95%偏差校正置信区间，
    不再报告Baron & Kenny逐步法或Sobel Z检验。

    参数：
        x: 自变量
        m: 中介变量（str）或多个并列中介变量（List[str]）
        y: 因变量
        n_bootstrap: Bootstrap次数（默认5000）
        seed: 随机种子
        progress_callback: 进度回调函数 callback(current, total)，若为None则静默运行
    """
    import statsmodels.api as sm

    # 标准化 m 为列表
    if isinstance(m, str):
        mediators = [m]
    else:
        mediators = list(m)

    cov_list = [c for c in (covariates or []) if c and c not in ([x] + mediators + [y])]
    all_vars = [x] + mediators + [y] + cov_list
    if not mediators or len(set(all_vars)) != len(all_vars):
        raise MediationInputError("中介分析需要分别指定不同的自变量、中介变量和因变量。")
    if any(c not in df.columns or not isinstance(df[c], pd.Series) for c in all_vars):
        raise MediationInputError("中介分析所选列缺失或列名重复。请核对当前数据和变量。")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise MediationInputError("Bootstrap 次数需为正整数。")
    clean = df[all_vars].apply(pd.to_numeric, errors="coerce").astype(float)

    n_before = len(clean)
    clean = clean.dropna()
    n_after = len(clean)

    missing_warning = ""
    if n_before > n_after:
        pct = (n_before - n_after) / n_before * 100
        missing_warning = (
            f"⚠ 数据存在缺失值：原始{n_before}条记录，列表删除后保留{n_after}条"
            f"（删除{n_before - n_after}条，占{pct:.1f}%）。"
        )

    n = len(clean)
    values = clean.to_numpy()
    if n < 2 or not np.isfinite(values).all() or (clean.nunique() < 2).any():
        raise MediationInputError("无法计算中介效应。请检查完整行数、无穷值以及取值恒定的列。")
    if n < 30:
        missing_warning += f" 样本量较小（N={n}），Bootstrap结果可能不稳定。"

    # ========== 路径系数估计（OLS） ==========
    # 标准化所有变量
    z_clean = clean.copy()
    for col in all_vars:
        z_clean[col] = (clean[col] - clean[col].mean()) / clean[col].std()
    if not np.isfinite(z_clean.to_numpy()).all():
        raise MediationInputError("中介分析标准化失败。请检查变量的取值范围。")

    # 总效应 c: Y ~ X (+ covariates)
    model_c = sm.OLS(z_clean[y], sm.add_constant(z_clean[[x] + cov_list])).fit()
    c_total = model_c.params[x]

    # 对每个中介变量：路径a (M_i ~ X + covariates), 路径b (Y ~ X + M_1 + ... + M_k + covariates)
    path_a = {}
    for i, med in enumerate(mediators):
        model_a = sm.OLS(z_clean[med], sm.add_constant(z_clean[[x] + cov_list])).fit()
        path_a[med] = {
            "b": model_a.params[x],
            "se": model_a.bse[x],
            "p": model_a.pvalues[x],
        }

    # 完整模型: Y ~ X + M_1 + ... + M_k (+ covariates)
    X_b = sm.add_constant(z_clean[[x] + mediators + cov_list])
    model_b = sm.OLS(z_clean[y], X_b).fit()

    path_b = {}
    direct_effect = model_b.params[x]
    for med in mediators:
        path_b[med] = {
            "b": model_b.params[med],
            "se": model_b.bse[med],
            "p": model_b.pvalues[med],
        }

    # 间接效应
    indirect_effects = {}
    total_indirect = 0.0
    for med in mediators:
        ie = path_a[med]["b"] * path_b[med]["b"]
        indirect_effects[med] = ie
        total_indirect += ie

    # ========== Bootstrap（偏差校正） ==========
    if not cov_list:
        paths = _bootstrap_paths(values, n_bootstrap, seed, progress_callback)
    else:
        paths = _bootstrap_paths_with_covs(values, len(mediators), len(cov_list), n_bootstrap, seed, progress_callback)
    boot_indirect_per_med = dict(zip(mediators, paths.T))
    boot_indirect = sum(paths.T)
    n_valid = len(paths)
    if n_valid < n_bootstrap:
        missing_warning += (
            f" Bootstrap 尝试 {n_bootstrap} 次，排除 {n_bootstrap - n_valid} 次无效重采样。"
            f"区间基于 {n_valid} 次有效结果，请核对数据。"
        )

    # 偏差校正 95% CI
    def bc_ci(boot_array, point_est):
        """Bias-corrected percentile CI"""
        boot_sorted = np.sort(boot_array)
        # 偏差校正因子 z0
        p_less = np.mean(boot_array < point_est)
        z0 = stats.norm.ppf(max(0.001, min(0.999, p_less)))
        # 校正后的百分位
        z_alpha_2 = stats.norm.ppf(0.025)
        p_lower = stats.norm.cdf(2 * z0 + z_alpha_2)
        p_upper = stats.norm.cdf(2 * z0 - z_alpha_2)
        idx_lower = int(np.clip(p_lower * len(boot_sorted), 0, len(boot_sorted) - 1))
        idx_upper = int(np.clip(p_upper * len(boot_sorted), 0, len(boot_sorted) - 1))
        return boot_sorted[idx_lower], boot_sorted[idx_upper], z0

    total_ci_low, total_ci_high, _ = bc_ci(boot_indirect, total_indirect)
    intervals = {med: bc_ci(boot_indirect_per_med[med], indirect_effects[med])[:2] for med in mediators}

    def bound(value):
        # 非零端点接近零时保留有效位，避免表格显成 0 而判断基于非零值。
        rounded = round(float(value), 3)
        return float(f"{value:.3g}") if rounded == 0 and value else rounded

    # 构建系数表（标准化 β）
    coef_rows = []
    # 总效应
    coef_rows.append({
        "路径": "c (总效应 X→Y)",
        "β": round(c_total, 3),
        "SE": round(float(model_c.bse[x]), 3),
        "t": round(float(model_c.tvalues[x]), 3),
        "p": round(float(model_c.pvalues[x]), 4),
    })
    # 直接效应
    coef_rows.append({
        "路径": "c' (直接效应 X→Y)",
        "β": round(direct_effect, 3),
        "SE": round(float(model_b.bse[x]), 3),
        "t": round(float(model_b.tvalues[x]), 3),
        "p": round(float(model_b.pvalues[x]), 4),
    })
    for med in mediators:
        coef_rows.append({
            "路径": f"a (X→{med})",
            "β": round(path_a[med]["b"], 3),
            "SE": round(path_a[med]["se"], 3),
            "t": round(path_a[med]["b"] / path_a[med]["se"], 3) if path_a[med]["se"] > 0 else 0,
            "p": round(path_a[med]["p"], 4),
        })
    for med in mediators:
        coef_rows.append({
            "路径": f"b ({med}→Y)",
            "β": round(path_b[med]["b"], 3),
            "SE": round(path_b[med]["se"], 3),
            "t": round(path_b[med]["b"] / path_b[med]["se"], 3) if path_b[med]["se"] > 0 else 0,
            "p": round(path_b[med]["p"], 4),
        })

    # 间接效应汇总
    for med in mediators:
        ie_val = indirect_effects[med]
        ci_l, ci_h = intervals[med]
        coef_rows.append({
            "路径": f"间接效应 (X→{med}→Y)",
            "β": round(ie_val, 3),
            "SE": "-",
            "t": "-",
            "p": "-",
            "CI95": f"[{bound(ci_l)}, {bound(ci_h)}]",
        })

    if len(mediators) > 1:
        coef_rows.append({
            "路径": "总间接效应 (Σ a*b)",
            "β": round(total_indirect, 3),
            "SE": "-",
            "t": "-",
            "p": "-",
            "CI95": f"[{bound(total_ci_low)}, {bound(total_ci_high)}]",
        })

    # Bootstrap CI 表
    ci_rows = []
    for med in mediators:
        ie_val = indirect_effects[med]
        ci_l, ci_h = intervals[med]
        sig = "✅ 显著" if ci_l * ci_h > 0 else "⚠ 不显著"
        ci_rows.append({
            "效应": f"X→{med}→Y",
            "β": round(ie_val, 3),
            "CI下限": bound(ci_l),
            "CI上限": bound(ci_h),
            "Bootstrap n": n_valid,
            "尝试次数": n_bootstrap,
            "判断": sig,
        })

    if len(mediators) > 1:
        ci_rows.append({
            "效应": "总间接效应",
            "β": round(total_indirect, 3),
            "CI下限": bound(total_ci_low),
            "CI上限": bound(total_ci_high),
            "Bootstrap n": n_valid,
            "尝试次数": n_bootstrap,
            "判断": "✅ 显著" if total_ci_low * total_ci_high > 0 else "⚠ 不显著",
        })
    bootstrap_ci = pd.DataFrame(ci_rows)

    # 模型拟合摘要
    effect_proportion = total_indirect / c_total if c_total != 0 else 0.0
    model_summary = pd.DataFrame([
        {"指标": "R²_Y~X+M", "值": round(model_b.rsquared, 3)},
        {"指标": "总效应 (c)", "值": round(c_total, 3)},
        {"指标": "直接效应 (c')", "值": round(direct_effect, 3)},
        {"指标": "总间接效应", "值": round(total_indirect, 3)},
        {"指标": "中介效应占比", "值": f"{round(effect_proportion * 100, 1)}%"},
        {"指标": "Bootstrap", "值": f"有效 {n_valid} / 尝试 {n_bootstrap} 次（偏差校正）"},
    ])

    # 判断
    if total_ci_low * total_ci_high > 0:
        warning = "✅ Bootstrap偏差校正CI不包含0，中介效应显著。"
    else:
        warning = "⚠ Bootstrap偏差校正CI包含0，中介效应不显著。"

    return AdvancedResult(
        test_type="mediation",
        model_summary=model_summary,
        coef_table=pd.DataFrame(coef_rows),
        effect_size=round(effect_proportion, 3),
        effect_size_name="中介效应占比",
        bootstrap_ci=bootstrap_ci,
        missing_warning=missing_warning,
        warning=warning,
    )


# ===========================================================================
# 调节效应分析（交互项检验 + 简单斜率分析）
# ===========================================================================

def moderation_analysis(
    df: pd.DataFrame,
    x: str,
    m: str,
    y: str,
    covariates: Optional[List[str]] = None,
) -> AdvancedResult:
    """
    调节效应分析（交互项检验 + 简单斜率分析 + Johnson-Neyman 显著域解析）。

    参数：
        x: 自变量
        m: 调节变量（支持连续变量或二分类变量）
        y: 因变量
        covariates: 可选控制变量列表
    """
    import statsmodels.api as sm

    cov_list = [c for c in (covariates or []) if c and c not in (x, m, y) and c in df.columns]
    cols = [x, m, y] + cov_list
    clean = df[cols].copy()
    # 若调节变量为二分类文本（如 "男"/"女"），自动编码为 0/1
    if not pd.api.types.is_numeric_dtype(clean[m]):
        uniq = sorted(clean[m].dropna().astype(str).unique().tolist())
        if len(uniq) == 2:
            clean[m] = clean[m].astype(str).map({uniq[0]: 0.0, uniq[1]: 1.0})
    for c in cols:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna()

    x_mean = clean[x].mean()
    m_mean = clean[m].mean()
    clean["X_c"] = clean[x] - x_mean
    clean["M_c"] = clean[m] - m_mean
    clean["XM"] = clean["X_c"] * clean["M_c"]

    pred_cols = ["X_c", "M_c", "XM"] + cov_list
    X_mat = sm.add_constant(clean[pred_cols])
    model = sm.OLS(clean[y], X_mat).fit()

    coef_rows = [
        {"变量": "截距", "B": round(float(model.params["const"]), 3),
         "SE": round(float(model.bse["const"]), 3),
         "t": round(float(model.tvalues["const"]), 3),
         "p": round(float(model.pvalues["const"]), 4)},
        {"变量": f"{x} (中心化)", "B": round(float(model.params["X_c"]), 3),
         "SE": round(float(model.bse["X_c"]), 3),
         "t": round(float(model.tvalues["X_c"]), 3),
         "p": round(float(model.pvalues["X_c"]), 4)},
        {"变量": f"{m} (中心化)", "B": round(float(model.params["M_c"]), 3),
         "SE": round(float(model.bse["M_c"]), 3),
         "t": round(float(model.tvalues["M_c"]), 3),
         "p": round(float(model.pvalues["M_c"]), 4)},
        {"变量": f"{x} × {m}", "B": round(float(model.params["XM"]), 3),
         "SE": round(float(model.bse["XM"]), 3),
         "t": round(float(model.tvalues["XM"]), 3),
         "p": round(float(model.pvalues["XM"]), 4)},
    ]
    for cov in cov_list:
        coef_rows.append({
            "变量": f"{cov} (控制变量)",
            "B": round(float(model.params[cov]), 3),
            "SE": round(float(model.bse[cov]), 3),
            "t": round(float(model.tvalues[cov]), 3),
            "p": round(float(model.pvalues[cov]), 4),
        })
    coef_table = pd.DataFrame(coef_rows)

    simple_slopes = _simple_slopes(clean, x, m, y, x_mean, m_mean, cov_list=cov_list)
    jn_result = compute_johnson_neyman(model, clean[m], m_mean=float(m_mean), alpha=0.05)

    interact_p = float(model.pvalues["XM"])
    # Cohen's f² for the interaction term
    X_no_interact = sm.add_constant(clean[["X_c", "M_c"] + cov_list])
    model_no_interact = sm.OLS(clean[y], X_no_interact).fit()
    f2_interact = (model.rsquared - model_no_interact.rsquared) / (1 - model.rsquared) if model.rsquared < 1 else 0.0

    warning = ""
    if interact_p < 0.05:
        warning = f"✅ 交互项显著（p={interact_p:.4f}），{m}对{x}→{y}的路径存在调节效应。Cohen's f²={f2_interact:.3f}（交互效应量：0.02小/0.15中/0.35大）。"
    else:
        warning = f"⚠ 交互项不显著（p={interact_p:.4f}），调节效应不成立。"

    model_summary = pd.DataFrame([
        {"指标": "R²", "值": round(model.rsquared, 3)},
        {"指标": "调整R²", "值": round(model.rsquared_adj, 3)},
        {"指标": "F", "值": round(float(model.fvalue), 3)},
        {"指标": "p", "值": round(float(model.f_pvalue), 4)},
        {"指标": "Cohen's f² (交互项)", "值": round(f2_interact, 3)},
    ])

    return AdvancedResult(
        test_type="moderation",
        model_summary=model_summary,
        coef_table=coef_table,
        effect_size=round(model.rsquared, 3),
        effect_size_name="R²",
        simple_slopes=simple_slopes,
        jn_result=jn_result,
        warning=warning,
    )


def _simple_slopes(clean, x_name, m_name, y_name, x_mean, m_mean, cov_list=None):
    """简单斜率分析：在调节变量的低(-1SD)、均值和高(+1SD)水平上检验X→Y的简单斜率"""
    import statsmodels.api as sm

    cov_list = list(cov_list or [])
    m_sd = clean["M_c"].std()
    levels = {
        "低 (-1SD)": -m_sd,
        "均值": 0,
        "高 (+1SD)": m_sd,
    }

    rows = []
    df_resid = max(1, len(clean) - 4 - len(cov_list))
    for label, m_level in levels.items():
        clean_temp = clean.copy()
        clean_temp["M_shifted"] = clean_temp["M_c"] - m_level
        clean_temp["XM_shifted"] = clean_temp["X_c"] * clean_temp["M_shifted"]
        X_s = sm.add_constant(clean_temp[["X_c", "M_shifted", "XM_shifted"] + cov_list])
        model_s = sm.OLS(clean_temp[y_name], X_s).fit()

        b_x = float(model_s.params["X_c"])
        se_x = float(model_s.bse["X_c"])
        t_x = b_x / se_x if se_x > 0 else 0
        p_x = 2 * stats.t.sf(abs(t_x), df_resid)

        rows.append({
            f"{m_name}的水平": label,
            f"{m_name}实际值": round(m_mean + m_level, 2),
            "简单斜率": round(b_x, 3),
            "SE": round(se_x, 3),
            "t": round(t_x, 3),
            "p": round(p_x, 4),
        })

    return pd.DataFrame(rows)


def compute_johnson_neyman(
    ols_model,
    m_series: pd.Series,
    *,
    m_mean: float,
    alpha: float = 0.05,
    n_grid: int = 41,
) -> dict:
    """精确求解调节效应 Johnson-Neyman 显著域（中心化参数空间转回原尺度）。"""
    b1 = float(ols_model.params["X_c"])
    b3 = float(ols_model.params["XM"])
    cov = ols_model.cov_params()
    v11 = float(cov.loc["X_c", "X_c"])
    v33 = float(cov.loc["XM", "XM"])
    v13 = float(cov.loc["X_c", "XM"])
    df_resid = max(1, int(ols_model.df_resid))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_resid))
    t2 = t_crit ** 2

    # 解 (b1 + b3*w)^2 = t^2 * (v11 + 2*v13*w + v33*w^2)
    a_coef = b3 ** 2 - t2 * v33
    b_coef = 2.0 * (b1 * b3 - t2 * v13)
    c_coef = b1 ** 2 - t2 * v11

    roots_orig: List[float] = []
    if abs(a_coef) > 1e-12:
        disc = b_coef ** 2 - 4.0 * a_coef * c_coef
        if disc >= 0.0:
            sq = float(np.sqrt(disc))
            for r_c in sorted([(-b_coef - sq) / (2.0 * a_coef), (-b_coef + sq) / (2.0 * a_coef)]):
                roots_orig.append(round(float(r_c + m_mean), 4))
    elif abs(b_coef) > 1e-12:
        roots_orig.append(round(float(-c_coef / b_coef + m_mean), 4))

    m_min, m_max = float(m_series.min()), float(m_series.max())
    in_range_roots = [r for r in roots_orig if m_min <= r <= m_max]

    grid_orig = np.linspace(m_min, m_max, n_grid)
    grid_rows = []
    for w_orig in grid_orig:
        w_c = float(w_orig - m_mean)
        slope = b1 + b3 * w_c
        se = float(np.sqrt(max(0.0, v11 + 2.0 * v13 * w_c + v33 * (w_c ** 2))))
        ci_lo = slope - t_crit * se
        ci_hi = slope + t_crit * se
        grid_rows.append({
            "W": round(float(w_orig), 4),
            "slope": round(float(slope), 4),
            "se": round(se, 4),
            "ci_lower": round(float(ci_lo), 4),
            "ci_upper": round(float(ci_hi), 4),
            "significant": bool(ci_lo * ci_hi > 0),
        })

    # 样本中落入显著区的比例
    w_c_obs = m_series.to_numpy(dtype=float) - m_mean
    slopes_obs = b1 + b3 * w_c_obs
    se_obs = np.sqrt(np.maximum(0.0, v11 + 2.0 * v13 * w_c_obs + v33 * (w_c_obs ** 2)))
    sig_obs = np.abs(slopes_obs) > (t_crit * se_obs)
    pct_sig = round(float(np.mean(sig_obs) * 100.0), 1) if len(sig_obs) else 0.0

    return {
        "bounds_in_range": in_range_roots,
        "all_roots": roots_orig,
        "m_range": (round(m_min, 4), round(m_max, 4)),
        "pct_significant": pct_sig,
        "jn_table": pd.DataFrame(grid_rows),
    }


def _bootstrap_paths_with_covs(values, n_med, n_cov, n_bootstrap, seed, progress_callback):
    """含协变量的向量化快速 Bootstrap（列序：X, M1..Mk, Y, C1..Cp）。"""
    n, width = values.shape
    rng = np.random.default_rng(seed)
    samples = []
    y_col = 1 + n_med
    cov_slice = slice(y_col + 1, width)
    for b in range(1, n_bootstrap + 1):
        idx = rng.integers(0, n, size=n)
        s = values[idx].astype(float, copy=True)
        try:
            if np.any(np.ptp(s, axis=0) == 0):
                continue
            s -= s.mean(axis=0)
            s /= np.sqrt(np.sum(s * s, axis=0) / (n - 1))
            ones = np.ones((n, 1))
            xa = np.hstack([ones, s[:, [0]], s[:, cov_slice]])
            a_vals = []
            for j in range(1, 1 + n_med):
                beta_a, *_ = np.linalg.lstsq(xa, s[:, j], rcond=None)
                a_vals.append(beta_a[1])
            xb = np.hstack([ones, s[:, :1 + n_med], s[:, cov_slice]])
            beta_b, *_ = np.linalg.lstsq(xb, s[:, y_col], rcond=None)
            b_vals = beta_b[2:2 + n_med]
            eff = np.multiply(a_vals, b_vals)
            if np.isfinite(eff).all():
                samples.append(eff)
        except Exception:
            continue
        finally:
            if progress_callback is not None and b % 500 == 0:
                progress_callback(b, n_bootstrap)
    if not samples:
        raise MediationInputError("无法计算含协变量的中介效应区间，请检查变量共线性与取值。")
    return np.asarray(samples, dtype=float)


def _bc_ci(boot_array: np.ndarray, point_est: float) -> tuple[float, float]:
    boot_sorted = np.sort(boot_array)
    p_less = float(np.mean(boot_array < point_est))
    z0 = stats.norm.ppf(max(0.001, min(0.999, p_less)))
    z_a = stats.norm.ppf(0.025)
    lo_i = int(np.clip(stats.norm.cdf(2 * z0 + z_a) * len(boot_sorted), 0, len(boot_sorted) - 1))
    hi_i = int(np.clip(stats.norm.cdf(2 * z0 - z_a) * len(boot_sorted), 0, len(boot_sorted) - 1))
    return float(boot_sorted[lo_i]), float(boot_sorted[hi_i])


# ===========================================================================
# 链式中介分析（PROCESS Model 6: X → M1 → M2 → Y）
# ===========================================================================

def serial_mediation_analysis(
    df: pd.DataFrame,
    x: str,
    mediators: List[str],
    y: str,
    covariates: Optional[List[str]] = None,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> AdvancedResult:
    """PROCESS Model 6 链式中介（X → M1 → M2 → Y），含 3 条具体间接路径、总间接效应与路径差值对比。"""
    import statsmodels.api as sm

    if not isinstance(mediators, (list, tuple)) or len(mediators) != 2:
        raise MediationInputError("链式中介（Model 6）需要按顺序指定 2 个中介变量 [M1, M2]。")
    m1, m2 = mediators[0], mediators[1]
    cov_list = [c for c in (covariates or []) if c and c not in (x, m1, m2, y) and c in df.columns]
    cols = [x, m1, m2, y] + cov_list
    if len(set(cols)) != len(cols) or any(c not in df.columns for c in cols):
        raise MediationInputError("链式中介所选变量存在重复或缺失，请核对列名。")

    clean = df[cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
    n = len(clean)
    if n < 10 or (clean.nunique() < 2).any():
        raise MediationInputError("有效样本不足或存在恒定列，无法执行链式中介分析。")

    z = (clean - clean.mean()) / clean.std(ddof=1)
    m_a1 = sm.OLS(z[m1], sm.add_constant(z[[x] + cov_list])).fit()
    m_a2 = sm.OLS(z[m2], sm.add_constant(z[[x, m1] + cov_list])).fit()
    m_y = sm.OLS(z[y], sm.add_constant(z[[x, m1, m2] + cov_list])).fit()
    m_tot = sm.OLS(z[y], sm.add_constant(z[[x] + cov_list])).fit()

    a1, a2, d21 = float(m_a1.params[x]), float(m_a2.params[x]), float(m_a2.params[m1])
    b1, b2, c_prime = float(m_y.params[m1]), float(m_y.params[m2]), float(m_y.params[x])
    c_total = float(m_tot.params[x])

    ind1 = a1 * b1
    ind2 = a2 * b2
    ind3 = a1 * d21 * b2
    total_ind = ind1 + ind2 + ind3

    # 向量化快速 Bootstrap
    vals = clean.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boot_rows = []
    ones = np.ones((n, 1))
    cov_sl = slice(4, vals.shape[1])
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        s = vals[idx].copy()
        if np.any(np.ptp(s, axis=0) == 0):
            continue
        s -= s.mean(axis=0)
        s /= np.sqrt(np.sum(s * s, axis=0) / (n - 1))
        try:
            ba1 = np.linalg.lstsq(np.hstack([ones, s[:, [0]], s[:, cov_sl]]), s[:, 1], rcond=None)[0][1]
            ba2_full = np.linalg.lstsq(np.hstack([ones, s[:, [0, 1]], s[:, cov_sl]]), s[:, 2], rcond=None)[0]
            ba2, bd21 = ba2_full[1], ba2_full[2]
            by_full = np.linalg.lstsq(np.hstack([ones, s[:, [0, 1, 2]], s[:, cov_sl]]), s[:, 3], rcond=None)[0]
            bb1, bb2 = by_full[2], by_full[3]
            i1, i2, i3 = ba1 * bb1, ba2 * bb2, ba1 * bd21 * bb2
            row = (i1, i2, i3, i1 + i2 + i3, i1 - i2, i1 - i3, i2 - i3)
            if np.isfinite(row).all():
                boot_rows.append(row)
        except Exception:
            continue
    if not boot_rows:
        raise MediationInputError("链式中介 Bootstrap 未获得有效重采样。")
    boot_arr = np.asarray(boot_rows, dtype=float)
    n_valid = len(boot_arr)

    def _ci_row(label: str, pt: float, col_i: int) -> dict:
        lo, hi = _bc_ci(boot_arr[:, col_i], pt)
        return {
            "效应": label,
            "β": round(pt, 3),
            "Bootstrap SE": round(float(np.std(boot_arr[:, col_i], ddof=1)), 3),
            "CI下限": round(lo, 3),
            "CI上限": round(hi, 3),
            "Bootstrap n": n_valid,
            "判断": "✅ 显著" if lo * hi > 0 else "⚠ 不显著",
        }

    bootstrap_ci = pd.DataFrame([
        _ci_row(f"Ind1: {x}→{m1}→{y}", ind1, 0),
        _ci_row(f"Ind2: {x}→{m2}→{y}", ind2, 1),
        _ci_row(f"Ind3 (链式): {x}→{m1}→{m2}→{y}", ind3, 2),
        _ci_row("总间接效应", total_ind, 3),
    ])
    contrasts = pd.DataFrame([
        _ci_row("对比 C1: Ind1 - Ind2", ind1 - ind2, 4),
        _ci_row("对比 C2: Ind1 - Ind3", ind1 - ind3, 5),
        _ci_row("对比 C3: Ind2 - Ind3", ind2 - ind3, 6),
    ])

    coef_table = pd.DataFrame([
        {"路径": f"a1 ({x}→{m1})", "β": round(a1, 3), "SE": round(float(m_a1.bse[x]), 3), "t": round(float(m_a1.tvalues[x]), 3), "p": round(float(m_a1.pvalues[x]), 4)},
        {"路径": f"a2 ({x}→{m2})", "β": round(a2, 3), "SE": round(float(m_a2.bse[x]), 3), "t": round(float(m_a2.tvalues[x]), 3), "p": round(float(m_a2.pvalues[x]), 4)},
        {"路径": f"d21 ({m1}→{m2})", "β": round(d21, 3), "SE": round(float(m_a2.bse[m1]), 3), "t": round(float(m_a2.tvalues[m1]), 3), "p": round(float(m_a2.pvalues[m1]), 4)},
        {"路径": f"b1 ({m1}→{y})", "β": round(b1, 3), "SE": round(float(m_y.bse[m1]), 3), "t": round(float(m_y.tvalues[m1]), 3), "p": round(float(m_y.pvalues[m1]), 4)},
        {"路径": f"b2 ({m2}→{y})", "β": round(b2, 3), "SE": round(float(m_y.bse[m2]), 3), "t": round(float(m_y.tvalues[m2]), 3), "p": round(float(m_y.pvalues[m2]), 4)},
        {"路径": f"c' (直接效应 {x}→{y})", "β": round(c_prime, 3), "SE": round(float(m_y.bse[x]), 3), "t": round(float(m_y.tvalues[x]), 3), "p": round(float(m_y.pvalues[x]), 4)},
    ])

    prop = total_ind / c_total if c_total != 0 else 0.0
    model_summary = pd.DataFrame([
        {"指标": "模型", "值": "PROCESS Model 6（链式中介）"},
        {"指标": "有效样本 N", "值": n},
        {"指标": "R² (Y)", "值": round(float(m_y.rsquared), 3)},
        {"指标": "总效应 (c)", "值": round(c_total, 3)},
        {"指标": "直接效应 (c')", "值": round(c_prime, 3)},
        {"指标": "总间接效应", "值": round(total_ind, 3)},
        {"指标": "链式路径 Ind3", "值": round(ind3, 3)},
    ])

    chain_sig = bootstrap_ci.iloc[2]["判断"] == "✅ 显著"
    return AdvancedResult(
        test_type="serial_mediation",
        model_summary=model_summary,
        coef_table=coef_table,
        effect_size=round(prop, 3),
        effect_size_name="总中介占比",
        bootstrap_ci=bootstrap_ci,
        contrasts=contrasts,
        warning="✅ 链式中介路径 Ind3 95% Bootstrap CI 不包含 0，链式中介显著。" if chain_sig else "⚠ 链式中介路径 Ind3 95% Bootstrap CI 包含 0。",
    )


# ===========================================================================
# 有调节的中介（PROCESS Model 7 / 8 / 14 / 15 / 58 / 59）
# ===========================================================================

def moderated_mediation_analysis(
    df: pd.DataFrame,
    x: str,
    m: str,
    y: str,
    w: str,
    model_type: str = "model7",
    covariates: Optional[List[str]] = None,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> AdvancedResult:
    """PROCESS 有调节的中介分析（Model 7/8/14/15/58/59），输出 IMM 指数与条件间接效应 95% Bootstrap CI。"""
    import statsmodels.api as sm

    mt = str(model_type or "model7").lower().strip()
    if mt not in ("model7", "model8", "model14", "model15", "model58", "model59"):
        raise MediationInputError(f"不支持的有调节中介模型：{model_type}（支持 model7/8/14/15/58/59）。")

    mod_a = mt in ("model7", "model8", "model58", "model59")
    mod_b = mt in ("model14", "model15", "model58", "model59")
    mod_c = mt in ("model8", "model15", "model59")

    cov_list = [c for c in (covariates or []) if c and c not in (x, m, y, w) and c in df.columns]
    cols = [x, m, y, w] + cov_list
    if len(set(cols)) != len(cols) or any(c not in df.columns for c in cols):
        raise MediationInputError("有调节的中介所选变量存在重复或缺失，请核对列名。")

    clean = df[cols].copy()
    # 若调节变量为二分类文本（如 "男"/"女"），自动编码为 0/1
    if not pd.api.types.is_numeric_dtype(clean[w]):
        uniq = clean[w].dropna().unique()
        if len(uniq) == 2:
            clean[w] = (clean[w] == uniq[1]).astype(float)
    clean = clean.apply(pd.to_numeric, errors="coerce").dropna().astype(float)
    n = len(clean)
    if n < 15 or (clean.nunique() < 2).any():
        raise MediationInputError("有效样本不足或存在恒定列，无法执行有调节的中介分析。")

    # 标准化连续变量以稳定交互项并输出标准口径
    z = (clean - clean.mean()) / clean.std(ddof=1)
    z["XW"] = z[x] * z[w]
    z["MW"] = z[m] * z[w]

    m_preds = [x] + ([w, "XW"] if mod_a else []) + cov_list
    y_preds = [x, m] + ([w] if (mod_b or mod_c) else []) + (["MW"] if mod_b else []) + (["XW"] if mod_c else []) + cov_list

    fit_m = sm.OLS(z[m], sm.add_constant(z[m_preds])).fit()
    fit_y = sm.OLS(z[y], sm.add_constant(z[y_preds])).fit()

    a1 = float(fit_m.params[x])
    a3 = float(fit_m.params["XW"]) if mod_a else 0.0
    b1 = float(fit_y.params[m])
    b2 = float(fit_y.params["MW"]) if mod_b else 0.0

    def _cond_ind(w_val: float, pa1: float, pa3: float, pb1: float, pb2: float) -> float:
        return (pa1 + pa3 * w_val) * (pb1 + pb2 * w_val)

    w_levels = [("低 (-1SD)", -1.0), ("均值 (M)", 0.0), ("高 (+1SD)", 1.0)]
    pt_cond = [_cond_ind(wv, a1, a3, b1, b2) for _, wv in w_levels]
    # IMM（Model 7/8: a3 * b1；Model 14/15: a1 * b2；Model 58/59 为二次函数，另报高低差）
    has_linear_imm = mt in ("model7", "model8", "model14", "model15")
    pt_imm = (a3 * b1) if mt in ("model7", "model8") else ((a1 * b2) if mt in ("model14", "model15") else (pt_cond[2] - pt_cond[0]))

    # 向量化 Bootstrap
    vals = clean.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    ones = np.ones((n, 1))
    cov_sl = slice(4, vals.shape[1])
    boot_cond = []
    boot_imm = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        s = vals[idx].copy()
        if np.any(np.ptp(s, axis=0) == 0):
            continue
        s -= s.mean(axis=0)
        s /= np.sqrt(np.sum(s * s, axis=0) / (n - 1))
        sx, sm_v, sy, sw = s[:, 0:1], s[:, 1:2], s[:, 2], s[:, 3:4]
        sxw = sx * sw
        smw = sm_v * sw
        scov = s[:, cov_sl]
        try:
            Xm = np.hstack([ones, sx] + ([sw, sxw] if mod_a else []) + ([scov] if cov_list else []))
            bm = np.linalg.lstsq(Xm, s[:, 1], rcond=None)[0]
            ba1 = float(bm[1])
            ba3 = float(bm[3]) if mod_a else 0.0

            y_parts = [ones, sx, sm_v]
            if mod_b or mod_c:
                y_parts.append(sw)
            if mod_b:
                y_parts.append(smw)
            if mod_c:
                y_parts.append(sxw)
            if cov_list:
                y_parts.append(scov)
            Xy = np.hstack(y_parts)
            by = np.linalg.lstsq(Xy, sy, rcond=None)[0]
            bb1 = float(by[2])
            bb2 = float(by[4]) if mod_b else 0.0

            c_vals = [_cond_ind(wv, ba1, ba3, bb1, bb2) for _, wv in w_levels]
            imm_v = (ba3 * bb1) if mt in ("model7", "model8") else ((ba1 * bb2) if mt in ("model14", "model15") else (c_vals[2] - c_vals[0]))
            if np.isfinite(c_vals).all() and np.isfinite(imm_v):
                boot_cond.append(c_vals)
                boot_imm.append(imm_v)
        except Exception:
            continue

    if not boot_imm:
        raise MediationInputError("有调节的中介 Bootstrap 未获得有效重采样。")
    bc_arr = np.asarray(boot_cond, dtype=float)
    bi_arr = np.asarray(boot_imm, dtype=float)
    n_valid = len(bi_arr)

    cond_rows = []
    for i, (lbl, wv) in enumerate(w_levels):
        lo, hi = _bc_ci(bc_arr[:, i], pt_cond[i])
        cond_rows.append({
            f"{w} 水平": lbl,
            "条件间接效应 (β)": round(pt_cond[i], 3),
            "Bootstrap SE": round(float(np.std(bc_arr[:, i], ddof=1)), 3),
            "CI下限": round(lo, 3),
            "CI上限": round(hi, 3),
            "判断": "✅ 显著" if lo * hi > 0 else "⚠ 不显著",
        })
    conditional_indirect = pd.DataFrame(cond_rows)

    imm_lo, imm_hi = _bc_ci(bi_arr, pt_imm)
    imm_sig = imm_lo * imm_hi > 0
    imm_label = "IMM (有调节中介指数)" if has_linear_imm else "条件间接效应差 (+1SD - -1SD)"
    imm_table = pd.DataFrame([{
        "指标": imm_label,
        "估计值": round(pt_imm, 3),
        "Bootstrap SE": round(float(np.std(bi_arr, ddof=1)), 3),
        "CI下限": round(imm_lo, 3),
        "CI上限": round(imm_hi, 3),
        "Bootstrap n": n_valid,
        "判断": "✅ 有调节中介成立" if imm_sig else "⚠ 不显著",
    }])

    coef_rows = []
    for pname in m_preds:
        coef_rows.append({"方程": f"M ({m})", "变量": pname, "β": round(float(fit_m.params[pname]), 3), "SE": round(float(fit_m.bse[pname]), 3), "t": round(float(fit_m.tvalues[pname]), 3), "p": round(float(fit_m.pvalues[pname]), 4)})
    for pname in y_preds:
        coef_rows.append({"方程": f"Y ({y})", "变量": pname, "β": round(float(fit_y.params[pname]), 3), "SE": round(float(fit_y.bse[pname]), 3), "t": round(float(fit_y.tvalues[pname]), 3), "p": round(float(fit_y.pvalues[pname]), 4)})

    model_summary = pd.DataFrame([
        {"指标": "PROCESS 模型", "值": mt.upper()},
        {"指标": "有效样本 N", "值": n},
        {"指标": f"R² ({m})", "值": round(float(fit_m.rsquared), 3)},
        {"指标": f"R² ({y})", "值": round(float(fit_y.rsquared), 3)},
        {"指标": imm_label, "值": f"{pt_imm:.3f}, 95% CI [{imm_lo:.3f}, {imm_hi:.3f}]"},
    ])

    return AdvancedResult(
        test_type="moderated_mediation",
        model_summary=model_summary,
        coef_table=pd.DataFrame(coef_rows),
        effect_size=round(pt_imm, 3),
        effect_size_name=imm_label,
        bootstrap_ci=conditional_indirect,
        imm_table=imm_table,
        conditional_indirect=conditional_indirect,
        warning=f"✅ {imm_label} 的 95% Bootstrap CI 不包含 0，有调节的中介效应显著。" if imm_sig else f"⚠ {imm_label} 的 95% Bootstrap CI 包含 0，有调节的中介效应不显著。",
    )
