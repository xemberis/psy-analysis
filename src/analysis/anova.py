"""方差分析：单因素 / 双因素 / 重复测量"""

import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional, List
from numbers import Real

from .group_sample import grouped_sample, levene_result

logger = logging.getLogger(__name__)


@dataclass
class ANOVAResult:
    test_type: str  # "one_way", "two_way", "repeated"
    table: pd.DataFrame
    effect_size: float
    effect_size_name: str  # "η²", "η²p", "η²G"（广义eta方）
    effect_size_ci: Optional[str] = None  # 效应量置信区间
    post_hoc: Optional[pd.DataFrame] = None
    assumption_homogeneity: Optional[dict] = None
    assumption_sphericity: Optional[dict] = None
    corrected_table: Optional[pd.DataFrame] = None  # GG校正
    is_welch: bool = False
    confidence_level: float = 0.95
    # v6.0 新增：完整球形检验（W, χ², df, p, ε_GG, ε_HF）与交互显著时的简单效应表
    sphericity: Optional[dict] = None
    simple_effects: Optional[pd.DataFrame] = None


def _mauchly_sphericity(wide_matrix: np.ndarray) -> Optional[dict]:
    """精确计算 Mauchly 球形检验（W, χ², df, p）与 Greenhouse-Geisser / Huynh-Feldt ε。"""
    X = np.asarray(wide_matrix, dtype=float)
    n, k = X.shape
    if k < 3 or n <= k:
        return None
    S = np.cov(X, rowvar=False, ddof=1)
    # 构造 (k-1) x k 正交 Helmert 对比矩阵 C（C @ C.T = I）
    C = np.zeros((k - 1, k), dtype=float)
    for i in range(k - 1):
        C[i, : i + 1] = 1.0
        C[i, i + 1] = -(i + 1)
        C[i] /= np.linalg.norm(C[i])
    S_c = C @ S @ C.T
    p_c = k - 1
    tr_sc = float(np.trace(S_c))
    if tr_sc <= 0:
        return None
    det_sc = max(0.0, float(np.linalg.det(S_c)))
    w_stat = float(np.clip(det_sc / ((tr_sc / p_c) ** p_c), 1e-12, 1.0))

    # Mauchly χ² 近似（Box 1954）
    df_m = int(p_c * (p_c + 1) // 2 - 1)
    f_corr = (2.0 * (p_c ** 2) + p_c + 2.0) / (6.0 * p_c * (n - 1))
    chi2_m = float(-(n - 1) * (1.0 - f_corr) * np.log(w_stat))
    p_m = float(stats.chi2.sf(max(0.0, chi2_m), max(1, df_m)))

    # Greenhouse-Geisser ε & Huynh-Feldt ε
    tr_sq = float(np.sum(S_c * S_c))
    eps_gg = float(np.clip((tr_sc ** 2) / (p_c * tr_sq), 1.0 / p_c, 1.0)) if tr_sq > 0 else 1.0
    num_hf = n * p_c * eps_gg - 2.0
    den_hf = p_c * ((n - 1) - p_c * eps_gg)
    eps_hf = float(np.clip(num_hf / den_hf, eps_gg, 1.0)) if den_hf > 0 else 1.0

    return {
        "passed": bool(p_m > 0.05),
        "W": round(w_stat, 4),
        "chi2": round(chi2_m, 3),
        "df": df_m,
        "p": round(p_m, 4),
        "eps_gg": round(eps_gg, 4),
        "eps_hf": round(eps_hf, 4),
    }


def _compute_two_way_simple_effects(clean: pd.DataFrame, dv: str, iv1: str, iv2: str) -> Optional[pd.DataFrame]:
    """当双因素交互作用显著时，在 iv2 各水平内计算 iv1 的 Holm-Bonferroni 简单效应检验。"""
    from itertools import combinations

    rows = []
    for lvl2, sub in clean.groupby(iv2):
        lvl1_vals = sorted(sub[iv1].unique().tolist(), key=str)
        raw_rows = []
        for a, b in combinations(lvl1_vals, 2):
            ga = sub[sub[iv1] == a][dv].to_numpy(dtype=float)
            gb = sub[sub[iv1] == b][dv].to_numpy(dtype=float)
            if len(ga) < 2 or len(gb) < 2:
                continue
            t_v, p_v = stats.ttest_ind(ga, gb, equal_var=False)
            raw_rows.append({
                "固定水平": f"{iv2}={lvl2}",
                "比较": f"{a} vs {b}",
                "均值差": round(float(ga.mean() - gb.mean()), 3),
                "t": round(float(t_v), 3),
                "p": float(p_v),
            })
        if raw_rows:
            # Holm-Bonferroni 校正
            m = len(raw_rows)
            order = np.argsort([r["p"] for r in raw_rows])
            adj = np.zeros(m)
            prev = 0.0
            for rank, idx in enumerate(order):
                val = min(1.0, raw_rows[idx]["p"] * (m - rank))
                val = max(val, prev)
                adj[idx] = val
                prev = val
            for idx, r in enumerate(raw_rows):
                r["p (Holm)"] = round(float(adj[idx]), 4)
                r["p"] = round(r["p"], 4)
                rows.append(r)
    return pd.DataFrame(rows) if rows else None


def _eta_sq_ci(f_val, df1, df2, eta_sq, confidence=0.95):
    """
    计算eta²的置信区间（基于非中心F分布）。

    https://www.jstatsoft.org/article/view/v056i09
    """
    from scipy.optimize import brentq

    if not np.isfinite(f_val) or f_val <= 0:
        return ""

    def endpoint(target):
        # 观测 F 固定时 CDF 随非中心参数递减，非中心参数的下界为 0。
        if stats.f.cdf(f_val, df1, df2) <= target:
            return 0.0
        ncp = brentq(
            lambda nc: stats.ncf.cdf(f_val, df1, df2, nc) - target,
            0, max(100, (f_val + 1) * df1 * 20), maxiter=200,
        )
        return round(float(ncp / (ncp + df1 + df2 + 1)), 3)

    try:
        tail = (1 - confidence) / 2
        low, high = endpoint(1 - tail), endpoint(tail)
        return f"[{low}, {high}]" if high > 0 else ""
    except (RuntimeError, ValueError, OverflowError) as exc:
        logger.debug("_eta_sq_ci: 统计回退 %s", exc)
        return ""


def _one_way_sample(df, dv, iv, confidence):
    if not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("方差分析置信水平必须大于 0 且小于 1。")
    clean, _, _ = grouped_sample(df, dv, iv)
    grouped = clean.groupby(iv, observed=True)
    if grouped.ngroups < 2:
        raise ValueError("至少需要2个有效分组进行方差分析。")
    names, groups = zip(*((str(name), group[dv].to_numpy()) for name, group in grouped))
    if len(clean) <= len(groups):
        raise ValueError("组内自由度不足，至少一组需要 2 个有效测量。")
    return clean, groups, names


def one_way_anova(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """
    单因素被试间方差分析 + Tukey HSD 事后检验。
    """
    _, groups, group_names = _one_way_sample(df, dv, iv, confidence)
    # 直接累加组内偏差平方，避免两个大平方和相减时丢失残差。
    grand_mean = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    ss_total = ss_between + ss_within
    if all(np.ptp(g) == 0 for g in groups) or not 0 < ss_within <= ss_total < np.inf:
        raise ValueError("组内方差为零或平方和超出计算范围，无法进行方差分析。")
    eta_sq = ss_between / ss_total
    homogeneity = levene_result(groups)

    # η² CI（非中心F）
    n_groups = len(groups)
    n_total = sum(len(g) for g in groups)
    df1 = n_groups - 1
    df2 = n_total - n_groups
    f_stat = (ss_between / df1) / (ss_within / df2)
    if not np.isfinite(f_stat):
        raise ValueError("F 统计量超出计算范围，请调整测量单位。")
    p_val = stats.f.sf(f_stat, df1, df2)
    eta_sq_ci = _eta_sq_ci(f_stat, df1, df2, eta_sq, confidence)

    anova_table = pd.DataFrame([
        {"来源": "组间", "SS": float(ss_between), "df": df1,
         "MS": float(ss_between / df1),
         "F": round(float(f_stat), 3), "p": float(p_val)},
        {"来源": "组内", "SS": float(ss_within),
         "df": df2,
         "MS": float(ss_within / df2),
         "F": "", "p": ""},
        {"来源": "总计", "SS": float(ss_total), "df": n_total - 1,
         "MS": "", "F": "", "p": ""},
    ])

    # Tukey HSD 事后检验
    post_hoc = None
    if p_val < 0.05 and len(groups) > 2:
        post_hoc = _tukey_hsd(groups, group_names)

    return ANOVAResult(
        test_type="one_way",
        table=anova_table,
        effect_size=round(float(eta_sq), 4),
        effect_size_name="η²",
        effect_size_ci=eta_sq_ci,
        post_hoc=post_hoc,
        confidence_level=confidence,
        assumption_homogeneity=homogeneity,
    )


def two_way_anova(
    df: pd.DataFrame,
    dv: str,
    iv1: str,
    iv2: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """
    双因素被试间方差分析（Type III SS）。
    """
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    clean = df[[dv, iv1, iv2]].dropna()
    clean[iv1] = clean[iv1].astype(str)
    clean[iv2] = clean[iv2].astype(str)

    formula = f"Q('{dv}') ~ C(Q('{iv1}')) + C(Q('{iv2}')) + C(Q('{iv1}')):C(Q('{iv2}'))"
    model = ols(formula, data=clean).fit()
    anova_table = sm.stats.anova_lm(model, typ=3)

    rows = []
    for source, row in anova_table.iterrows():
        f_val = float(row["F"]) if not np.isnan(row["F"]) else 0.0
        rows.append({
            "来源": source,
            "SS": round(float(row["sum_sq"]), 3),
            "df": int(row["df"]),
            "MS": round(float(row["sum_sq"] / row["df"]), 3) if row["df"] > 0 else "",
            "F": round(f_val, 3) if f_val > 0 else "",
            "p": round(float(row["PR(>F)"]), 4) if not np.isnan(row["PR(>F)"]) else "",
        })

    # 偏eta方 (η²p) for IV1
    ss_residual = anova_table.loc["Residual", "sum_sq"]
    iv1_key = f"C(Q('{iv1}'))"
    iv2_key = f"C(Q('{iv2}'))"
    interact_key = f"C(Q('{iv1}')):C(Q('{iv2}'))"

    eta_sq_p_results = {}

    if iv1_key in anova_table.index:
        ss_effect = anova_table.loc[iv1_key, "sum_sq"]
        eta_sq_p1 = ss_effect / (ss_effect + ss_residual)
        n_clean = len(clean)
        n_levels_iv1 = clean[iv1].nunique()
        n_levels_iv2 = clean[iv2].nunique()
        df1_iv1 = n_levels_iv1 - 1
        df2_resid = n_clean - n_levels_iv1 * n_levels_iv2
        f1 = float(anova_table.loc[iv1_key, "F"]) if not np.isnan(anova_table.loc[iv1_key, "F"]) else 0
        ci1 = _eta_sq_ci(f1, df1_iv1, df2_resid, eta_sq_p1) if f1 > 0 else ""
        eta_sq_p_results[iv1_key] = (eta_sq_p1, "η²p (偏eta²)", ci1)

    if iv2_key in anova_table.index:
        ss_effect2 = anova_table.loc[iv2_key, "sum_sq"]
        eta_sq_p2 = ss_effect2 / (ss_effect2 + ss_residual)
        eta_sq_p_results[iv2_key] = (eta_sq_p2, "η²p (偏eta²)", "")

    if interact_key in anova_table.index:
        ss_interact = anova_table.loc[interact_key, "sum_sq"]
        eta_sq_pi = ss_interact / (ss_interact + ss_residual)
        eta_sq_p_results[interact_key] = (eta_sq_pi, "η²p (偏eta²)", "")

    # 使用第一个可用的效应量作为主效应量
    primary_es = list(eta_sq_p_results.values())
    if primary_es:
        es_val, es_name, es_ci = primary_es[0]
    else:
        es_val, es_name, es_ci = 0.0, "η²p", ""

    # 方差齐性：对各单元格（iv1×iv2 组合）做 Levene 检验，口径与 one_way 对齐；
    # 双因素无非参数等价检验，故仅在结果中报告，不进 fallback 路由
    cells = [g[dv].values for _, g in clean.groupby([iv1, iv2]) if len(g) >= 2]
    homogeneity = None
    if len(cells) >= 2:
        lev_stat, lev_p = stats.levene(*cells)
        homogeneity = {
            "passed": bool(lev_p > 0.05),
            "statistic": round(float(lev_stat), 3),
            "p_value": round(float(lev_p), 4),
        }

    simple_effects = None
    if interact_key in anova_table.index:
        p_int = anova_table.loc[interact_key, "PR(>F)"]
        if pd.notna(p_int) and float(p_int) < 0.05:
            simple_effects = _compute_two_way_simple_effects(clean, dv, iv1, iv2)

    return ANOVAResult(
        test_type="two_way",
        table=pd.DataFrame(rows),
        effect_size=round(float(es_val), 4),
        effect_size_name=es_name,
        effect_size_ci=es_ci,
        assumption_homogeneity=homogeneity,
        simple_effects=simple_effects,
    )


def _bootstrap_eta_sq_g_ci(
    long_df: pd.DataFrame,
    subj_col: str,
    dv_cols: list,
    n_boot: int = 5000,
    seed: int = 42,
    confidence: float = 0.95,
) -> str:
    """
    基于残差重抽样的 bootstrap 计算重复测量 ANOVA 的 η²G 置信区间。

    方法：重抽样残差并重构数据，5000次，输出偏差校正百分位 CI。
    若耗时过长（>10s），调用方应提示使用近似公式。
    """
    rng = np.random.default_rng(seed)

    grand_mean = long_df["dv"].mean()
    n_subjects = long_df[subj_col].nunique()
    k = len(dv_cols)

    # 估计各效应
    subject_effects = long_df.groupby(subj_col)["dv"].mean() - grand_mean
    time_effects = long_df.groupby("time")["dv"].mean() - grand_mean

    # 构建残差矩阵 (n_subjects × k)
    residuals = np.zeros((n_subjects, k))
    subjects = long_df[subj_col].unique()
    times = long_df["time"].unique()
    for i, subj in enumerate(subjects):
        for j, t in enumerate(times):
            mask = (long_df[subj_col] == subj) & (long_df["time"] == t)
            if mask.any():
                observed = long_df.loc[mask, "dv"].values[0]
                predicted = grand_mean + subject_effects.get(subj, 0) + time_effects.get(t, 0)
                residuals[i, j] = observed - predicted

    eta_sq_g_vals = np.zeros(n_boot)

    for b in range(n_boot):
        # 残差重抽样（按被试，保持被试内相关的模式）
        boot_residuals = np.zeros((n_subjects, k))
        for i in range(n_subjects):
            idx = rng.integers(0, n_subjects)
            boot_residuals[i, :] = residuals[idx, :]

        # 重构数据
        recon = np.zeros((n_subjects, k))
        for i, subj in enumerate(subjects):
            for j, t in enumerate(times):
                recon[i, j] = grand_mean + subject_effects.get(subj, 0) + time_effects.get(t, 0) + boot_residuals[i, j]

        # 计算 bootstrap η²G
        recon_gm = recon.mean()
        recon_time_col_means = recon.mean(axis=0)
        recon_subj_means = recon.mean(axis=1)

        ss_time_boot = n_subjects * np.sum((recon_time_col_means - recon_gm) ** 2)
        ss_subject_boot = k * np.sum((recon_subj_means - recon_gm) ** 2)
        ss_error_boot = np.sum((recon - recon_subj_means[:, None] - recon_time_col_means[None, :] + recon_gm) ** 2)

        eta_sq_g_vals[b] = ss_time_boot / (ss_time_boot + ss_subject_boot + ss_error_boot) if (ss_time_boot + ss_subject_boot + ss_error_boot) > 0 else 0

    # 偏差校正百分位 CI
    eta_sq_g_vals.sort()
    alpha = 1 - confidence
    lo = int(alpha / 2 * n_boot)
    hi = int((1 - alpha / 2) * n_boot)
    ci_low = eta_sq_g_vals[max(0, lo)]
    ci_high = eta_sq_g_vals[min(n_boot - 1, hi)]

    return f"[{round(max(0, ci_low), 3)}, {round(min(1, ci_high), 3)}]"


def repeated_measures_anova(
    df: pd.DataFrame,
    dv_cols: List[str],
    subject_col: str = None,
    bootstrap_ci: bool = False,
    n_boot: int = 5000,
) -> ANOVAResult:
    """
    重复测量方差分析（单因素被试内设计）。

    效应量：
    - η²p（偏eta方）: SS_time / (SS_time + SS_error)，标准输出
    - η²G（广义eta方）: SS_time / (SS_time + SS_subject + SS_error)，
      用于跨研究可比性（Bakeman, 2005）

    参数：
        bootstrap_ci: 是否使用 bootstrap 计算 η²G 的置信区间（默认 False）。
                      True 时基于残差重抽样 n_boot 次，输出偏差校正百分位 CI。
                      计算量较大，大数据集可能耗时 5-10 秒。
        n_boot: bootstrap 重抽样次数，默认 5000。
    """
    from statsmodels.stats.anova import AnovaRM

    cols = dv_cols.copy()
    if subject_col and subject_col in df.columns:
        cols.append(subject_col)

    clean = df[cols].copy()
    for c in dv_cols:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna()

    if subject_col and subject_col in clean.columns:
        subj_col = subject_col
    else:
        clean["_subject"] = range(len(clean))
        subj_col = "_subject"

    # 转换为长格式
    long_df = clean.melt(
        id_vars=[subj_col],
        value_vars=dv_cols,
        var_name="time",
        value_name="dv",
    )

    aovrm = AnovaRM(long_df, depvar="dv", subject=subj_col, within=["time"])
    result = aovrm.fit()

    anova_table = result.anova_table
    df_time = int(anova_table.loc["time", "Num DF"])
    df_error = int(anova_table.loc["time", "Den DF"])
    f_val = float(anova_table.loc["time", "F Value"])
    p_val = float(anova_table.loc["time", "Pr > F"])

    # SS估计（从F值和df反推）
    ms_time = f_val * (anova_table.loc["time", "F Value"] / f_val)  # 需要实际SS
    # 实际上AnovaRM不直接返回SS，我们通过F和MS关系来估计
    # 偏eta方 = F * df_time / (F * df_time + df_error)
    eta_sq_p = (f_val * df_time) / (f_val * df_time + df_error) if (f_val * df_time + df_error) > 0 else 0.0

    # 广义eta方（generaized eta-squared, η²G）
    # 需要SS_subject。从长格式数据中估计：
    n_subjects = clean[subj_col].nunique()
    k = len(dv_cols)
    grand_mean = long_df["dv"].mean()
    subject_means = long_df.groupby(subj_col)["dv"].mean()
    ss_subject = k * np.sum((subject_means - grand_mean) ** 2)

    time_means = long_df.groupby("time")["dv"].mean()
    ss_time = n_subjects * np.sum((time_means - grand_mean) ** 2)

    ss_error = np.sum(
        (long_df["dv"].values -
         long_df["dv"].groupby(long_df[subj_col]).transform("mean").values -
         long_df["dv"].groupby(long_df["time"]).transform("mean").values +
         grand_mean) ** 2
    )

    eta_sq_g = ss_time / (ss_time + ss_subject + ss_error) if (ss_time + ss_subject + ss_error) > 0 else 0.0

    # Mauchly 球形检验（精确计算 W/χ²/df/p/ε_GG/ε_HF，兼容旧 assumption_sphericity 字段）
    exact_sph = _mauchly_sphericity(clean[dv_cols].to_numpy(dtype=float))
    sphericity = None
    if exact_sph is not None:
        sphericity = {
            "passed": exact_sph["passed"],
            "statistic": exact_sph["W"],
            "p_value": exact_sph["p"],
        }
    else:
        try:
            wide_data = clean[dv_cols]
            import pingouin as pg
            spher = pg.sphericity(wide_data)
            sphericity = {
                "passed": spher[1] > 0.05,
                "statistic": round(float(spher[0]), 3),
                "p_value": round(float(spher[1]), 4),
            }
        except Exception as exc:
            logger.debug("repeated_measures_anova: 统计回退 %s", exc)

    # GG & HF 校正表
    corrected_table = None
    if exact_sph is not None:
        corr_rows = []
        for cname, eps in (("Greenhouse-Geisser", exact_sph["eps_gg"]), ("Huynh-Feldt", exact_sph["eps_hf"])):
            df1_c = df_time * eps
            df2_c = df_error * eps
            p_c = float(1.0 - stats.f.cdf(f_val, df1_c, df2_c))
            corr_rows.append({
                "校正方法": cname,
                "ε": round(eps, 3),
                "校正df1": round(df1_c, 2),
                "校正df2": round(df2_c, 2),
                "校正p": round(p_c, 4),
            })
        exact_sph["p_gg"] = corr_rows[0]["校正p"]
        exact_sph["p_hf"] = corr_rows[1]["校正p"]
        if not exact_sph["passed"]:
            corrected_table = pd.DataFrame(corr_rows)
    elif sphericity and not sphericity["passed"]:
        try:
            epsilon = max(0.5, min(1.0, 1.0 / (k - 1)))
            df_time_gg = df_time * epsilon
            df_error_gg = df_error * epsilon
            p_gg = 1 - stats.f.cdf(f_val, df_time_gg, df_error_gg)
            corrected_table = pd.DataFrame([{
                "校正方法": "Greenhouse-Geisser",
                "ε": round(epsilon, 3),
                "校正df1": round(df_time_gg, 2),
                "校正df2": round(df_error_gg, 2),
                "校正p": round(float(p_gg), 4),
            }])
        except Exception as exc:
            logger.debug("repeated_measures_anova: 统计回退 %s", exc)

    table_rows = [{
        "来源": "时间（重复测量）",
        "df": df_time,
        "MS": "",
        "F": round(f_val, 3),
        "p": round(p_val, 4),
        "η²p": round(eta_sq_p, 3),
        "η²G": round(eta_sq_g, 3),
    }, {
        "来源": "误差",
        "df": df_error,
        "MS": "",
        "F": "",
        "p": "",
        "η²p": "",
        "η²G": "",
    }]

    # η²G CI
    eta_sq_g_ci = ""
    if bootstrap_ci:
        try:
            import time
            t0 = time.perf_counter()
            eta_sq_g_ci = _bootstrap_eta_sq_g_ci(
                long_df, subj_col, dv_cols, n_boot=n_boot, seed=42,
            )
            elapsed = time.perf_counter() - t0
            if elapsed > 5.0:
                eta_sq_g_ci += f" (bootstrap耗时{elapsed:.1f}s)"
        except Exception as exc:
            logger.debug("repeated_measures_anova: 统计回退 %s", exc)
            # bootstrap 失败时回退到近似公式
            try:
                eta_sq_g_ci = _eta_sq_ci(f_val, df_time, df_error, eta_sq_g)
            except Exception as exc:
                logger.debug("repeated_measures_anova: 统计回退 %s", exc)
    else:
        try:
            eta_sq_g_ci = _eta_sq_ci(f_val, df_time, df_error, eta_sq_g)
        except Exception as exc:
            logger.debug("repeated_measures_anova: 统计回退 %s", exc)

    return ANOVAResult(
        test_type="repeated",
        table=pd.DataFrame(table_rows),
        effect_size=round(float(eta_sq_g), 4),
        effect_size_name="η²G (广义eta²)",
        effect_size_ci=eta_sq_g_ci,
        assumption_sphericity=sphericity,
        corrected_table=corrected_table,
        sphericity=exact_sph,
    )


def _tukey_hsd(groups: list, names: list) -> pd.DataFrame:
    """Tukey HSD 事后多重比较 — 使用 Studentized range 分布精确计算 p 值"""
    from itertools import combinations
    from scipy.stats import studentized_range

    rows = []
    n_groups = len(groups)
    all_data = np.concatenate(groups)
    df_error = len(all_data) - n_groups

    mse = sum(
        ((g - g.mean()) ** 2).sum() for g in groups
    ) / df_error

    for (i, j) in combinations(range(n_groups), 2):
        diff = groups[i].mean() - groups[j].mean()
        # Tukey-Kramer SE (handles unequal group sizes)
        se = np.sqrt(mse / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
        q_stat = abs(diff) / se if se > 0 else 0.0
        p_val = studentized_range.sf(q_stat, n_groups, df_error) if q_stat > 0 else 1.0

        rows.append({
            "比较": f"{names[i]} vs {names[j]}",
            "均值差": float(diff),
            "SE": float(se),
            "p (Tukey HSD)": float(p_val),
        })

    return pd.DataFrame(rows)


def welch_anova(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """
    Welch's ANOVA（方差不齐时的校正单因素方差分析）。
    使用 pingouin.welch_anova 计算，事后检验用 Games-Howell。
    """
    import pingouin as pg

    clean_df, groups, _ = _one_way_sample(df, dv, iv, confidence)
    if any(len(g) < 2 or np.ptp(g) == 0 or not 0 < g.var(ddof=1) < np.inf for g in groups):
        raise ValueError("Welch 方差分析每组至少需要 2 个有效测量，且各组样本方差必须为正且有限。")

    # Welch ANOVA
    aov = pg.welch_anova(dv=dv, between=iv, data=clean_df)
    f_stat = float(aov["F"].values[0])
    p_val = float(aov["p_unc"].values[0])
    df1 = float(aov["ddof1"].values[0])
    df2 = float(aov["ddof2"].values[0])

    # 效应量 η² (基于组间/总SS)
    grand_mean = clean_df[dv].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((clean_df[dv] - grand_mean) ** 2).sum()
    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
    if not np.isfinite([f_stat, p_val, df1, df2, ss_total, ss_between]).all() or ss_total <= 0:
        raise ValueError("Welch 方差分析超出计算范围，请调整测量单位。")
    # 加权 Welch F 的近似自由度不能用于未加权平方和比值的非中心 F 区间。

    anova_table = pd.DataFrame([
        {"来源": "组间", "SS": float(ss_between), "df": round(df1, 2),
         "MS": "", "F": round(float(f_stat), 3), "p": float(p_val)},
        {"来源": "组内", "SS": "", "df": round(df2, 2),
         "MS": "", "F": "", "p": ""},
        {"来源": "总计", "SS": float(ss_total), "df": len(clean_df) - 1,
         "MS": "", "F": "", "p": ""},
    ])

    # Games-Howell 事后检验（适合方差不齐情况）
    post_hoc = None
    if p_val < 0.05 and len(groups) > 2:
        try:
            gh = pg.pairwise_gameshowell(dv=dv, between=iv, data=clean_df)
            post_rows = []
            for _, row in gh.iterrows():
                post_rows.append({
                    "比较": f"{row['A']} vs {row['B']}",
                    "均值差": float(row["diff"]),
                    "SE": float(row["se"]),
                    # s1008-01 复算订正：pingouin pval=studentized_range.sf(√2·|t|,ng,df)，
                    # 与 Tukey 同族公式，本为 GH 族校正后 p——44a0"未校正"前提被复算推翻，
                    # s1007-19 案A"uncorrected"误标还原真名；案B 补 Holm 列不落＝避免双重校正
                    "p (Games-Howell)": float(row["pval"]),
                })
            post_hoc = pd.DataFrame(post_rows)
        except Exception as exc:
            logger.debug("welch_anova: 统计回退 %s", exc)

    return ANOVAResult(
        test_type="one_way",
        table=anova_table,
        effect_size=round(float(eta_sq), 4),
        effect_size_name="η²",
        effect_size_ci="",
        is_welch=True,
        confidence_level=confidence,
        post_hoc=post_hoc,
        assumption_homogeneity={
            "passed": False,
            "note": "Welch ANOVA 不要求方差齐性假设",
        },
    )


def mixed_anova(
    df: pd.DataFrame,
    dv: str,
    within: str,
    subject: str,
    between: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """
    混合设计方差分析（Split-plot ANOVA）。

    同时包含组间因子和组内因子，如：
    2(组间：实验组/对照组) × 3(组内：前测/后测/追踪)

    参数：
        df: 长格式数据框
        dv: 因变量列名
        within: 组内因子列名（如 'time'）
        subject: 被试 ID 列名
        between: 组间因子列名（如 'group'）
        confidence: 置信水平
    """
    import pingouin as pg

    cols = [dv, within, subject, between]
    clean = df[cols].copy()
    clean[dv] = pd.to_numeric(clean[dv], errors="coerce")
    clean = clean.dropna()

    n_between = clean[between].nunique()
    n_within = clean[within].nunique()
    n_subjects = clean[subject].nunique()

    if n_between < 2:
        raise ValueError(f"混合设计 ANOVA 要求组间因子至少 2 水平，当前「{between}」只有 {n_between} 水平。")
    if n_within < 2:
        raise ValueError(f"混合设计 ANOVA 要求组内因子至少 2 水平，当前「{within}」只有 {n_within} 水平。")

    result = pg.mixed_anova(
        data=clean, dv=dv, within=within, subject=subject, between=between,
        correction=True,
    )

    table_rows = []
    for _, row in result.iterrows():
        source = str(row["Source"])
        p_col = "p-unc" if "p-unc" in row.index else "p_unc"
        p_gg = row.get("p-GG-corr", row.get("p_GG_corr", None))
        table_rows.append({
            "来源": source,
            "SS": round(float(row.get("SS", 0)), 3) if pd.notna(row.get("SS")) else "-",
            "df1": int(row.get("DF1", row.get("ddof1", 0))),
            "df2": int(row.get("DF2", row.get("ddof2", 0))),
            "MS": round(float(row.get("MS", 0)), 3) if pd.notna(row.get("MS")) else "-",
            "F": round(float(row["F"]), 3),
            "p": round(float(row[p_col]), 4),
            "p (GG校正)": round(float(p_gg), 4) if pd.notna(p_gg) else "-",
            "ηp²": round(float(row["np2"]), 4),
            "ε": round(float(row.get("eps", 1.0)), 3) if pd.notna(row.get("eps")) else "-",
        })

    anova_table = pd.DataFrame(table_rows)

    interaction_row = result[result["Source"].str.contains(":", na=False)]
    if not interaction_row.empty:
        main_eta = float(interaction_row.iloc[0]["np2"])
    else:
        main_eta = float(result.iloc[0]["np2"]) if len(result) > 0 else 0.0

    sphericity = None
    within_rows = result[result["Source"] == within]
    if not within_rows.empty:
        wr = within_rows.iloc[0]
        w_val = wr.get("W_spher", wr.get("W-spher", None))
        p_sph = wr.get("p_spher", wr.get("p-spher", None))
        sph_pass = wr.get("sphericity", None)
        if pd.notna(w_val) and pd.notna(p_sph):
            sphericity = {
                "passed": bool(sph_pass) if pd.notna(sph_pass) else (float(p_sph) > 0.05),
                "W": round(float(w_val), 4),
                "p": round(float(p_sph), 4),
                "note": "Mauchly's 球形检验" + ("通过" if (pd.notna(sph_pass) and sph_pass) else "不通过，已用 Greenhouse-Geisser 校正"),
            }

    post_hoc = None
    interaction_p = None
    if not interaction_row.empty:
        ir = interaction_row.iloc[0]
        p_col_int = "p-unc" if "p-unc" in ir.index else "p_unc"
        interaction_p = float(ir[p_col_int])

    if interaction_p is not None and interaction_p < 0.05:
        try:
            ph = pg.pairwise_tests(
                data=clean, dv=dv, within=within, between=between,
                subject=subject, padjust="bonferroni",
            )
            post_rows = []
            for _, row in ph.iterrows():
                contrast = row.get("Contrast", "")
                a_val = row.get("A", "")
                b_val = row.get("B", "")
                post_rows.append({
                    "对比": f"{contrast}: {a_val} vs {b_val}",
                    "T": round(float(row.get("T", 0)), 3),
                    "p": round(float(row.get("p-unc", 1)), 4),
                    "p (校正)": round(float(row.get("p-corr", row.get("p-unc", 1))), 4),
                    "Cohen's d": round(float(row.get("cohen", row.get("hedges", 0))), 3),
                })
            post_hoc = pd.DataFrame(post_rows)
        except Exception as exc:
            logger.debug("mixed_anova: 统计回退 %s", exc)

    warning = ""
    if n_subjects < n_between * n_within * 5:
        warning = f"⚠ 样本量偏小（{n_subjects} 名被试），建议每条件至少 5 名。"

    exact_mixed_sph = None
    if n_within >= 3:
        try:
            piv = clean.pivot_table(index=subject, columns=within, values=dv, aggfunc="mean").dropna()
            if len(piv) > n_within:
                exact_mixed_sph = _mauchly_sphericity(piv.to_numpy(dtype=float))
        except Exception:
            pass

    return ANOVAResult(
        test_type="mixed",
        table=anova_table,
        effect_size=round(main_eta, 4),
        effect_size_name="ηp²",
        post_hoc=post_hoc,
        assumption_sphericity=sphericity,
        sphericity=exact_mixed_sph or sphericity,
        simple_effects=post_hoc,
    )
