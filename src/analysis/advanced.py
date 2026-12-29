"""高级分析：ANCOVA / 中介效应 / 调节效应"""
import logging
import pandas as pd
import numpy as np
from scipy import stats
from .bootstrap_interval import interval, excludes_zero
from .group_sample import group_number, group_interval
from .moderation import compute_johnson_neyman as compute_johnson_neyman, fit_moderation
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
    confidence_level: float = .95
    bootstrap_method: str = "bc"
    bootstrap_seed: int = 42
    interaction_b: Optional[float] = None
    interaction_p: Optional[float] = None
    interaction_ci: Optional[tuple[float, float]] = None
    r2_change: Optional[float] = None
    f_change: Optional[float] = None
    moderator_name: Optional[str] = None
    mediated_proportion: Optional[float] = None
    proportion_reason: str = ""
    mediation_n: Optional[int] = None
    mediation_columns: tuple = ()
    moderator_text: bool = False


@dataclass(kw_only=True)
class AncovaResult(AdvancedResult):
    f_statistic: float
    p_value: float
    df_between: int
    df_within: int
    n_used: int
    covariate_means: dict
    descriptive: pd.DataFrame

    @property
    def partial_eta2(self):
        return self.effect_size

    @property
    def adjusted_means(self):
        return self.coef_table


def ancova(df: pd.DataFrame, dv: str, iv: str, covs: List[str], *, confidence=.95) -> AncovaResult:
    """One-factor ANCOVA with slopes shared across all observed groups."""
    from .ancova import fit_ancova

    return AncovaResult(test_type="ancova", **fit_ancova(df, dv, iv, covs, confidence))


# ===========================================================================
# 中介效应分析（对每条路径及总效应分别估计 Bootstrap 区间）
# ===========================================================================

class MediationInputError(ValueError):
    """中介计算无法完成，消息可直接显示给操作人。"""


def _bootstrap_options(n_bootstrap, seed, confidence, method):
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise MediationInputError("Bootstrap 次数须为至少 2 的整数。")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise MediationInputError("随机种子须为非负整数。")
    if not isinstance(confidence, (float, np.floating)) or not 0 < confidence < 1:
        raise MediationInputError("置信水平须在 0 和 1 之间。")
    if method not in ("bc", "percentile"):
        raise MediationInputError("请选择偏差校正法或百分位法。")
    return f"{100*confidence:g}%", "偏差校正" if method == "bc" else "百分位"


def _interval_details(frame, level, label, valid, attempted):
    frame["Bootstrap n"] = valid
    frame["尝试次数"] = attempted
    frame["置信水平"] = level
    frame["区间方法"] = label


def _resampling_note(valid, attempts, confidence):
    if valid < 2:
        raise MediationInputError("有效重抽样不足两次，无法估计区间。")
    note = f"已排除 {attempts-valid} 次无效重抽样。" if valid < attempts else ""
    if valid * (1-confidence) / 2 < 5 - 1e-12:
        note += "当前每侧名义尾部预期不足 5 次重抽样，区间端点可能不稳定。"
    return note


def _check_path_design(design):
    matrix = np.asarray(design, dtype=float)
    if (not np.isfinite(matrix).all() or matrix.shape[0] <= matrix.shape[1]
            or np.linalg.matrix_rank(matrix) < matrix.shape[1]):
        raise MediationInputError("路径回归缺少残差自由度或存在完全共线性。")


def _identified_ols(design, outcome):
    """A minimum-norm solution cannot identify separate paths in a singular draw."""
    coefficients, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
    if rank < design.shape[1]:
        raise np.linalg.LinAlgError("重抽样中的预测变量完全共线。")
    return coefficients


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
                joint = sm.OLS(sample[:, -1], design, hasconst=True).fit()
                if joint.model.rank < design.shape[1]:
                    continue
                coefficients = joint.params[2:]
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
    *, confidence: float = .95, method: str = "bc",
) -> AdvancedResult:
    """
    中介效应分析（Bias-Corrected Bootstrap）。

    用 Bootstrap 估计间接效应 a*b 的双侧区间，默认 95% 偏差校正法，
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

    level, label = _bootstrap_options(n_bootstrap, seed, confidence, method)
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
    _check_path_design(X_b)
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
    missing_warning += _resampling_note(n_valid, n_bootstrap, confidence)
    total_ci_low, total_ci_high = interval(boot_indirect, total_indirect, confidence, method)
    intervals = {med: interval(boot_indirect_per_med[med], indirect_effects[med], confidence, method)
                 for med in mediators}

    # 构建系数表（标准化 β）
    coef_rows = []
    # 总效应
    coef_rows.append({
        "路径": "c (总效应 X→Y)",
        "β": float(c_total),
        "SE": round(float(model_c.bse[x]), 3),
        "t": round(float(model_c.tvalues[x]), 3),
        "p": round(float(model_c.pvalues[x]), 4),
    })
    # 直接效应
    coef_rows.append({
        "路径": "c' (直接效应 X→Y)",
        "β": float(direct_effect),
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
            "β": float(ie_val),
            "SE": "-",
            "t": "-",
            "p": "-",
            f"CI{level[:-1]}": group_interval(ci_l, ci_h),
        })

    if len(mediators) > 1:
        coef_rows.append({
            "路径": "总间接效应 (Σ a*b)",
            "β": float(total_indirect),
            "SE": "-",
            "t": "-",
            "p": "-",
            f"CI{level[:-1]}": group_interval(total_ci_low, total_ci_high),
        })

    # Bootstrap CI 表
    ci_rows = []
    for med in mediators:
        ie_val = indirect_effects[med]
        ci_l, ci_h = intervals[med]
        sig = "✅ 显著" if excludes_zero(ci_l, ci_h) else "⚠ 不显著"
        ci_rows.append({
            "效应": f"X→{med}→Y",
            "β": float(ie_val),
            "CI下限": ci_l,
            "CI上限": ci_h,
            "Bootstrap n": n_valid,
            "尝试次数": n_bootstrap,
            "判断": sig,
        })

    if len(mediators) > 1:
        ci_rows.append({
            "效应": "总间接效应",
            "β": float(total_indirect),
            "CI下限": total_ci_low,
            "CI上限": total_ci_high,
            "Bootstrap n": n_valid,
            "尝试次数": n_bootstrap,
            "判断": "✅ 显著" if excludes_zero(total_ci_low, total_ci_high) else "⚠ 不显著",
        })
    bootstrap_ci = pd.DataFrame(ci_rows)
    _interval_details(bootstrap_ci, level, label, n_valid, n_bootstrap)

    # 模型拟合摘要
    from .mediation_share import mediation_share, share_note
    effect_proportion, reason = mediation_share(
        total_indirect, c_total, direct=direct_effect,
        paths=list(indirect_effects.values()), standardized=True,
    )
    share_display = "不适用" if effect_proportion is None else f"{effect_proportion:.1%}"
    if reason:
        share_display += "。" + share_note(reason)
    model_summary = pd.DataFrame([
        {"指标": "R²_Y~X+M", "值": round(model_b.rsquared, 3)},
        {"指标": "总效应 (c)", "值": float(c_total)},
        {"指标": "直接效应 (c')", "值": float(direct_effect)},
        {"指标": "总间接效应", "值": float(total_indirect)},
        {"指标": "中介效应占比", "值": share_display},
        {"指标": "Bootstrap", "值": f"有效 {n_valid} / 尝试 {n_bootstrap} 次（{level} {label}法）"},
    ])

    # 判断
    if excludes_zero(total_ci_low, total_ci_high):
        warning = f"✅ {level} Bootstrap {label}区间不包含0，中介效应显著。"
    else:
        warning = f"⚠ {level} Bootstrap {label}区间包含0，中介效应不显著。"

    return AdvancedResult(
        test_type="mediation", confidence_level=confidence, bootstrap_method=method, bootstrap_seed=seed,
        mediation_n=n, mediation_columns=tuple(all_vars),
        model_summary=model_summary,
        coef_table=pd.DataFrame(coef_rows),
        effect_size=float(total_indirect) if effect_proportion is None else effect_proportion,
        effect_size_name="总间接效应" if effect_proportion is None else "中介效应占比",
        mediated_proportion=effect_proportion, proportion_reason=reason,
        bootstrap_ci=bootstrap_ci,
        missing_warning=missing_warning,
        warning=warning,
    )


# ===========================================================================
# 调节效应分析（交互项检验 + 简单斜率分析）
# ===========================================================================

def moderation_analysis(
    df: pd.DataFrame, x: str, m: str, y: str, covariates: Optional[List[str]] = None,
    *, confidence: float = .95,
) -> AdvancedResult:
    """调节效应分析。二分类变量给出两组斜率，连续变量另给出逐点显著域。"""
    return AdvancedResult(test_type="moderation", **fit_moderation(df, x, m, y, covariates, confidence))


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
                beta_a = _identified_ols(xa, s[:, j])
                a_vals.append(beta_a[1])
            xb = np.hstack([ones, s[:, :1 + n_med], s[:, cov_slice]])
            beta_b = _identified_ols(xb, s[:, y_col])
            b_vals = beta_b[2:2 + n_med]
            eff = np.multiply(a_vals, b_vals)
            if np.isfinite(eff).all():
                samples.append(eff)
        except (np.linalg.LinAlgError, FloatingPointError):
            continue
        finally:
            if progress_callback is not None and b % 500 == 0:
                progress_callback(b, n_bootstrap)
    if not samples:
        raise MediationInputError("无法计算含协变量的中介效应区间，请检查变量共线性与取值。")
    return np.asarray(samples, dtype=float)


def _bc_ci(boot_array: np.ndarray, point_est: float) -> tuple[float, float]:
    """兼容旧调用。"""
    return interval(boot_array, point_est)


def serial_mediation_analysis(
    df: pd.DataFrame,
    x: str,
    mediators: List[str],
    y: str,
    covariates: Optional[List[str]] = None,
    n_bootstrap: int = 5000,
    seed: int = 42,
    *, confidence: float = .95, method: str = "bc",
) -> AdvancedResult:
    """PROCESS Model 6 链式中介（X → M1 → M2 → Y），含 3 条具体间接路径、总间接效应与路径差值对比。"""
    import statsmodels.api as sm

    level, label = _bootstrap_options(n_bootstrap, seed, confidence, method)

    if not isinstance(mediators, (list, tuple)) or len(mediators) != 2:
        raise MediationInputError("链式中介（Model 6）需要按顺序指定 2 个中介变量 [M1, M2]。")
    m1, m2 = mediators[0], mediators[1]
    cov_list = [c for c in (covariates or []) if c and c not in (x, m1, m2, y)]
    cols = [x, m1, m2, y] + cov_list
    if len(set(cols)) != len(cols) or any(c not in df.columns or not isinstance(df[c], pd.Series) for c in cols):
        raise MediationInputError("链式中介所选变量存在重复或缺失，请核对列名。")

    clean = df[cols].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
    n = len(clean)
    if n < 10 or not np.isfinite(clean.to_numpy()).all() or (clean.nunique() < 2).any():
        raise MediationInputError("有效样本不足或存在恒定列，无法执行链式中介分析。")

    z = (clean - clean.mean()) / clean.std(ddof=1)
    _check_path_design(sm.add_constant(z[[x, m1, m2] + cov_list]))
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
            ba1 = _identified_ols(np.hstack([ones, s[:, [0]], s[:, cov_sl]]), s[:, 1])[1]
            ba2_full = _identified_ols(np.hstack([ones, s[:, [0, 1]], s[:, cov_sl]]), s[:, 2])
            ba2, bd21 = ba2_full[1], ba2_full[2]
            by_full = _identified_ols(np.hstack([ones, s[:, [0, 1, 2]], s[:, cov_sl]]), s[:, 3])
            bb1, bb2 = by_full[2], by_full[3]
            i1, i2, i3 = ba1 * bb1, ba2 * bb2, ba1 * bd21 * bb2
            row = (i1, i2, i3, i1 + i2 + i3, i1 - i2, i1 - i3, i2 - i3)
            if np.isfinite(row).all():
                boot_rows.append(row)
        except (np.linalg.LinAlgError, FloatingPointError):
            continue
    if not boot_rows:
        raise MediationInputError("链式中介 Bootstrap 未获得有效重采样。")
    boot_arr = np.asarray(boot_rows, dtype=float)
    n_valid = len(boot_arr)
    note = _resampling_note(n_valid, n_bootstrap, confidence)
    if n < len(df):
        note += f"删除缺失行 {len(df)-n} 条，保留 {n} 条。"


    def _ci_row(label: str, pt: float, col_i: int) -> dict:
        lo, hi = interval(boot_arr[:, col_i], pt, confidence, method)
        return {
            "效应": label,
            "β": float(pt),
            "Bootstrap SE": round(float(np.std(boot_arr[:, col_i], ddof=1)), 3),
            "CI下限": lo,
            "CI上限": hi,
            "Bootstrap n": n_valid,
            "判断": "✅ 显著" if excludes_zero(lo, hi) else "⚠ 不显著",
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

    from .mediation_share import mediation_share, share_note
    prop, reason = mediation_share(total_ind, c_total, direct=c_prime,
                                   paths=[ind1, ind2, ind3], standardized=True)
    share = "不适用" if prop is None else f"{prop:.1%}"
    model_summary = pd.DataFrame([
        {"指标": "模型", "值": "PROCESS Model 6（链式中介）"},
        {"指标": "有效样本 N", "值": n},
        {"指标": "R² (Y)", "值": round(float(m_y.rsquared), 3)},
        {"指标": "总效应 (c)", "值": c_total},
        {"指标": "直接效应 (c')", "值": c_prime},
        {"指标": "总间接效应", "值": total_ind},
        {"指标": "链式路径 Ind3", "值": ind3},
        {"指标": "总中介占比", "值": share if not reason else share + "。" + share_note(reason)},
    ])

    for frame in (bootstrap_ci, contrasts):
        _interval_details(frame, level, label, n_valid, n_bootstrap)
    chain_sig = bootstrap_ci.iloc[2]["判断"] == "✅ 显著"
    verdict = "不包含 0，链式中介显著。" if chain_sig else "包含 0，链式中介未达显著。"
    return AdvancedResult(
        test_type="serial_mediation", confidence_level=confidence, bootstrap_method=method,
        mediation_n=n, mediation_columns=tuple(cols),
        bootstrap_seed=seed, missing_warning=note,
        model_summary=model_summary,
        coef_table=coef_table,
        effect_size=total_ind if prop is None else prop,
        effect_size_name="总间接效应" if prop is None else "总中介占比",
        mediated_proportion=prop, proportion_reason=reason,
        bootstrap_ci=bootstrap_ci,
        contrasts=contrasts,
        warning=("✅ " if chain_sig else "⚠ ") + f"链式中介路径 Ind3 {level} Bootstrap {label}区间 "
                + verdict + share_note(reason),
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
    *, confidence: float = .95, method: str = "bc",
) -> AdvancedResult:
    """PROCESS 有调节的中介分析（Model 7/8/14/15/58/59），输出 IMM 指数与条件间接效应 Bootstrap CI。"""
    import statsmodels.api as sm

    level, label = _bootstrap_options(n_bootstrap, seed, confidence, method)

    mt = str(model_type or "model7").lower().strip()
    if mt not in ("model7", "model8", "model14", "model15", "model58", "model59"):
        raise MediationInputError(f"不支持的有调节中介模型：{model_type}（支持 model7/8/14/15/58/59）。")

    mod_a = mt in ("model7", "model8", "model58", "model59")
    mod_b = mt in ("model14", "model15", "model58", "model59")
    mod_c = mt in ("model8", "model15", "model59")

    cov_list = [c for c in (covariates or []) if c and c not in (x, m, y, w)]
    cols = [x, m, y, w] + cov_list
    if len(set(cols)) != len(cols) or any(c not in df.columns or not isinstance(df[c], pd.Series) for c in cols):
        raise MediationInputError("有调节的中介所选变量存在重复或缺失，请核对列名。")

    clean = df[cols].copy()
    binary_labels = None
    # 若调节变量为二分类文本（如 "男"/"女"），自动编码为 0/1
    if not pd.api.types.is_numeric_dtype(clean[w]):
        raw = clean[w].astype(object)
        clean[w] = raw.mask(raw.map(lambda v: isinstance(v, str) and not v.strip()))
        uniq = sorted(clean[w].dropna().unique(), key=str)
        if len(uniq) == 2:
            binary_labels = [str(item) for item in uniq]
            if len(set(binary_labels)) != 2:
                raise MediationInputError("调节变量的两个标签无法区分，请先统一编码。")
            clean[w] = clean[w].map({uniq[0]: 0., uniq[1]: 1.})
        elif len(uniq) > 2:
            numeric = pd.to_numeric(clean[w], errors="coerce")
            if (numeric.isna() & clean[w].notna()).any() or numeric.nunique() < len(uniq):
                raise MediationInputError("调节变量包含多个文本组或混合编码，请先选择明确的对比。")
    clean = clean.apply(pd.to_numeric, errors="coerce").dropna().astype(float)
    n = len(clean)
    if n < 15 or not np.isfinite(clean.to_numpy()).all() or (clean.nunique() < 2).any():
        raise MediationInputError("有效样本不足或存在恒定列，无法执行有调节的中介分析。")

    # 标准化连续变量以稳定交互项并输出标准口径
    z = (clean - clean.mean()) / clean.std(ddof=1)
    xw, mw = "XW", "MW"
    while xw in z.columns:
        xw = "_" + xw
    while mw in z.columns:
        mw = "_" + mw
    z[xw] = z[x] * z[w]
    z[mw] = z[m] * z[w]

    m_preds = [x] + ([w, xw] if mod_a else []) + cov_list
    y_preds = [x, m] + ([w] if (mod_b or mod_c) else []) + ([mw] if mod_b else []) + ([xw] if mod_c else []) + cov_list

    _check_path_design(sm.add_constant(z[m_preds]))
    _check_path_design(sm.add_constant(z[y_preds]))
    fit_m = sm.OLS(z[m], sm.add_constant(z[m_preds])).fit()
    fit_y = sm.OLS(z[y], sm.add_constant(z[y_preds])).fit()

    a1 = float(fit_m.params[x])
    a3 = float(fit_m.params[xw]) if mod_a else 0.0
    b1 = float(fit_y.params[m])
    b2 = float(fit_y.params[mw]) if mod_b else 0.0

    def _cond_ind(w_val: float, pa1: float, pa3: float, pb1: float, pb2: float) -> float:
        return (pa1 + pa3 * w_val) * (pb1 + pb2 * w_val)

    w_levels = [("低 (-1SD)", -1.0), ("均值 (M)", 0.0), ("高 (+1SD)", 1.0)]
    binary = clean[w].nunique() == 2
    if binary:
        low_w, high_w = float(z[w].min()), float(z[w].max())
        pair = binary_labels or [str(clean[w].min()), str(clean[w].max())]
        w_levels = [(pair[0], low_w), (pair[1], high_w)]
    pt_cond = [_cond_ind(wv, a1, a3, b1, b2) for _, wv in w_levels]
    # IMM（Model 7/8: a3 * b1；Model 14/15: a1 * b2；Model 58/59 为二次函数，另报高低差）
    has_linear_imm = not binary and mt in ("model7", "model8", "model14", "model15")
    def index_or_contrast(pa1, pa3, pb1, pb2, conditional):
        # Binary W uses the actual contrast, not a change of one sample SD.
        if not has_linear_imm:
            return conditional[-1] - conditional[0]
        return pa3 * pb1 if mod_a else pa1 * pb2

    pt_imm = index_or_contrast(a1, a3, b1, b2, pt_cond)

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
            bm = _identified_ols(Xm, s[:, 1])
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
            by = _identified_ols(Xy, sy)
            bb1 = float(by[2])
            bb2 = float(by[4]) if mod_b else 0.0

            levels = (float(sw.min()), float(sw.max())) if binary else (-1., 0., 1.)
            c_vals = [_cond_ind(wv, ba1, ba3, bb1, bb2) for wv in levels]
            imm_v = index_or_contrast(ba1, ba3, bb1, bb2, c_vals)
            if np.isfinite(c_vals).all() and np.isfinite(imm_v):
                boot_cond.append(c_vals)
                boot_imm.append(imm_v)
        except (np.linalg.LinAlgError, FloatingPointError):
            continue

    if not boot_imm:
        raise MediationInputError("有调节的中介 Bootstrap 未获得有效重采样。")
    bc_arr = np.asarray(boot_cond, dtype=float)
    bi_arr = np.asarray(boot_imm, dtype=float)
    n_valid = len(bi_arr)
    note = _resampling_note(n_valid, n_bootstrap, confidence)
    if n < len(df):
        note += f"删除缺失行 {len(df)-n} 条，保留 {n} 条。"

    cond_rows = []
    for i, (lbl, wv) in enumerate(w_levels):
        lo, hi = interval(bc_arr[:, i], pt_cond[i], confidence, method)
        cond_rows.append({
            f"{w} 水平": lbl,
            "条件间接效应 (β)": float(pt_cond[i]),
            "Bootstrap SE": round(float(np.std(bc_arr[:, i], ddof=1)), 3),
            "CI下限": lo,
            "CI上限": hi,
            "判断": "✅ 显著" if excludes_zero(lo, hi) else "⚠ 不显著",
        })
    conditional_indirect = pd.DataFrame(cond_rows)

    imm_lo, imm_hi = interval(bi_arr, pt_imm, confidence, method)
    imm_sig = excludes_zero(imm_lo, imm_hi)
    imm_label = "IMM (有调节中介指数)" if has_linear_imm else "条件间接效应差 (+1SD - -1SD)"
    if binary:
        imm_label = f"条件间接效应差 ({pair[1]} - {pair[0]})"
    finding = "显著" if imm_sig else "未达显著"
    what = "有调节中介指数" if has_linear_imm else "条件间接效应差"
    detail = f"{imm_label} 的 {level} Bootstrap {label}区间" + ("不含 0。" if imm_sig else "含 0。")
    if not has_linear_imm and not binary:
        detail += "本对比仅检验正负一个标准差两点之差，不能据此判断整条二次曲线的整体调节效应。"
    imm_table = pd.DataFrame([{
        "指标": imm_label,
        "估计值": float(pt_imm),
        "Bootstrap SE": round(float(np.std(bi_arr, ddof=1)), 3),
        "CI下限": imm_lo,
        "CI上限": imm_hi,
        "Bootstrap n": n_valid,
        "判断": f"{what}{finding}",
    }])

    for frame in (conditional_indirect, imm_table):
        _interval_details(frame, level, label, n_valid, n_bootstrap)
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
        {"指标": imm_label, "值": f"{group_number(pt_imm)}, {level} CI {group_interval(imm_lo, imm_hi)}"},
    ])

    return AdvancedResult(
        test_type="moderated_mediation", confidence_level=confidence, bootstrap_method=method,
        mediation_n=n, mediation_columns=tuple(cols), moderator_text=binary_labels is not None,
        bootstrap_seed=seed, missing_warning=note, moderator_name=w,
        model_summary=model_summary,
        coef_table=pd.DataFrame(coef_rows),
        effect_size=float(pt_imm),
        effect_size_name=imm_label,
        bootstrap_ci=conditional_indirect,
        imm_table=imm_table,
        conditional_indirect=conditional_indirect,
        warning=("✅ " if imm_sig else "⚠ ") + detail,
    )
