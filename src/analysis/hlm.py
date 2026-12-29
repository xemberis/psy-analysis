"""分层线性模型（HLM）：两水平随机截距模型

基于 statsmodels MixedLM 实现，支持学生嵌套于班级等场景。
输出 APA7 格式表格和组内相关系数（ICC）。

若 MixedLM 不可用，提供基于组均值的近似方法。
"""

import logging
import numpy as np
import pandas as pd
from .group_sample import finite_measurement, group_p_text, missing_group_mask
from scipy import stats as sp_stats
from typing import List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

try:
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    _HAS_MIXEDLM = True
except ImportError:
    _HAS_MIXEDLM = False


@dataclass
class HLMResult:
    """HLM 分析结果"""
    model_type: str = "two_level_random_intercept"
    converged: bool = True
    log_likelihood: float = 0.0
    icc: float = 0.0          # 组内相关系数
    design_effect: float = 1.0  # 设计效应
    fixed_effects: pd.DataFrame = field(default_factory=pd.DataFrame)
    random_effects: pd.DataFrame = field(default_factory=pd.DataFrame)
    random_effect_var: float = 0.0
    residual_var: float = 0.0
    n_groups: int = 0
    n_total: int = 0
    avg_cluster_size: float = 0.0
    formula: str = ""
    group_var: str = ""
    aic: Optional[float] = None
    bic: Optional[float] = None
    warning: str = ""
    is_mixedlm: bool = True  # True=MixedLM, False=近似方法
    # v6.0 新增：中心化、随机斜率、Nakagawa R² 与 ML LRT
    centering: str = "none"
    random_slopes: List[str] = field(default_factory=list)
    r2_marginal: Optional[float] = None
    r2_conditional: Optional[float] = None
    lrt_chi2: Optional[float] = None
    lrt_df: Optional[int] = None
    lrt_p: Optional[float] = None
    response: str = ""
    predictors: List[str] = field(default_factory=list)
    cluster_sizes: List[int] = field(default_factory=list)
    numeric_group: bool = False
    has_interactions: bool = False


def _patsy_col(name: str) -> str:
    """将列名安全包裹为 patsy Q(...) 引用，兼容中文、空格与特殊符号。"""
    return f"Q({name!r})"


def _clean_param_name(raw: str) -> str:
    """将 patsy Q('col') 参数名还原为可读列名。"""
    text = str(raw)
    if text.startswith("Q(") and text.endswith(")"):
        inner = text[2:-1].strip()
        if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in ("'", '"'):
            return inner[1:-1]
    return text


def run_hlm(
    df: pd.DataFrame,
    dv: str,
    group_col: str,
    fixed_effects: List[str],
    use_mixedlm: bool = True,
    centering: str = "none",
    random_slopes: Optional[List[str]] = None,
    cross_level_interactions: Optional[List[Tuple[str, str]]] = None,
) -> HLMResult:
    """
    运行两水平线性混合模型（支持随机截距、随机斜率、组内/总均值中心化、跨层交互、Nakagawa R² 与 ML LRT）。

    参数：
        df: 数据框，包含因变量、分组变量和固定效应预测变量
        dv: 因变量列名
        group_col: 分组列名（如"班级"、"学校"）
        fixed_effects: 固定效应预测变量列表
        use_mixedlm: 是否使用 MixedLM（False 则使用近似方法）
        centering: 预测变量中心化方式 "none" | "cwc" (组均值中心化) | "cgm" (总均值中心化)
        random_slopes: 允许斜率跨组随机变化的 Level-1 预测变量列表
        cross_level_interactions: 跨层交互对列表 [(level1_var, level2_var), ...]

    返回：
        HLMResult 对象，包含固定效应估计、随机效应方差、ICC、Nakagawa R²m/R²c 与 LRT 等
    """
    extra_cols = []
    for a, b in (cross_level_interactions or []):
        for c in (a, b):
            if c not in fixed_effects and c not in extra_cols:
                extra_cols.append(c)
    all_pred_cols = list(dict.fromkeys(list(fixed_effects) + extra_cols))

    # 数据清洗
    df_clean = df.loc[~missing_group_mask(df[group_col]), [dv, group_col] + all_pred_cols].copy()
    for col in [dv] + all_pred_cols:
        df_clean[col] = finite_measurement(df_clean[col])
    df_clean = df_clean.dropna()
    if isinstance(df_clean[group_col].dtype, pd.CategoricalDtype):
        df_clean[group_col] = df_clean[group_col].cat.remove_unused_categories()

    # 中心化处理
    cent = (centering or "none").lower().strip()
    if cent not in ("none", "cwc", "cgm"):
        raise ValueError("多层模型的中心化选项无效。")
    if cent == "cwc":
        for col in all_pred_cols:
            # 仅对存在组内变异的 Level-1 变量做组均值中心化，Level-2 组常数变量改做总均值中心化
            within_sd = float(df_clean.groupby(group_col)[col].std().fillna(0).mean())
            if within_sd > 1e-8:
                df_clean[col] = df_clean[col] - df_clean.groupby(group_col)[col].transform("mean")
            else:
                df_clean[col] = df_clean[col] - df_clean[col].mean()
    elif cent == "cgm":
        for col in all_pred_cols:
            df_clean[col] = df_clean[col] - df_clean[col].mean()

    n_total = len(df_clean)
    groups = df_clean[group_col].unique()
    n_groups = len(groups)
    group_sizes = df_clean.groupby(group_col).size()
    if n_groups < 2 or n_total <= n_groups:
        raise ValueError("多层模型至少需要两个有效分组，并有组内重复观测。")
    avg_cluster_size = group_sizes.mean()

    # 预计算 ICC（空模型）
    icc = _compute_icc(df_clean, dv, group_col)
    design_effect = 1 + (avg_cluster_size - 1) * icc

    rs_list = [c for c in (random_slopes or []) if c in all_pred_cols]

    if _HAS_MIXEDLM and use_mixedlm:
        res = _run_mixedlm(
            df_clean, dv, group_col, all_pred_cols,
            n_groups, n_total, avg_cluster_size, icc, design_effect,
            centering=cent,
            random_slopes=rs_list,
            cross_level_interactions=cross_level_interactions,
        )
    else:
        res = _run_ols_approximation(df_clean, dv, group_col, all_pred_cols,
                                     n_groups, n_total, avg_cluster_size, icc, design_effect)
    res.centering = cent
    res.response = dv
    res.has_interactions = bool(cross_level_interactions)
    res.predictors = all_pred_cols
    res.numeric_group = pd.api.types.is_numeric_dtype(df_clean[group_col])
    res.cluster_sizes = sorted(int(size) for size in group_sizes if size)
    return res


def _run_mixedlm(
    df: pd.DataFrame, dv: str, group_col: str,
    fixed_effects: List[str], n_groups: int, n_total: int,
    avg_cluster_size: float, icc: float, design_effect: float,
    centering: str = "none",
    random_slopes: Optional[List[str]] = None,
    cross_level_interactions: Optional[List[Tuple[str, str]]] = None,
) -> HLMResult:
    """使用 statsmodels MixedLM 拟合两水平随机截距/随机斜率模型"""
    import warnings

    rs_list = list(random_slopes or [])
    inter_terms = [f"{a}:{b}" for a, b in (cross_level_interactions or [])]
    patsy_terms = [_patsy_col(c) for c in fixed_effects] + [
        f"{_patsy_col(a)}:{_patsy_col(b)}" for a, b in (cross_level_interactions or [])
    ]
    display_formula = f"{dv} ~ {' + '.join(fixed_effects + inter_terms)}"
    patsy_formula = f"{_patsy_col(dv)} ~ {' + '.join(patsy_terms)}"
    re_formula = "1 + " + " + ".join(_patsy_col(c) for c in rs_list) if rs_list else "1"
    warning = ""
    actual_rs = list(rs_list)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", FutureWarning)

            model = MixedLM.from_formula(
                patsy_formula, groups=group_col, data=df,
                re_formula=re_formula,
            )
            try:
                result = model.fit(method=["lbfgs", "powell"], maxiter=200)
            except Exception:
                if rs_list:
                    warning = "随机斜率模型未收敛或协方差奇异，已自动退回随机截距模型。"
                    actual_rs = []
                    re_formula = "1"
                    model = MixedLM.from_formula(
                        patsy_formula, groups=group_col, data=df, re_formula="1",
                    )
                    result = model.fit(method=["lbfgs", "powell"], maxiter=200)
                else:
                    raise

        # 固定效应（按 fe_params 索引对齐，排除 pvalues 末尾的随机效应方差项）
        fe_index = result.fe_params.index
        fe_vals = result.fe_params.values
        bse_vals = result.bse_fe.reindex(fe_index).values
        p_vals = result.pvalues.reindex(fe_index).values
        z_vals = np.divide(
            fe_vals, bse_vals,
            out=np.full_like(fe_vals, np.nan, dtype=float),
            where=bse_vals > 0,
        )
        fe_table = pd.DataFrame({
            "参数": [_clean_param_name(k) for k in fe_index],
            "系数": np.round(fe_vals, 4),
            "标准误": np.round(bse_vals, 4),
            "z值": np.round(z_vals, 3),
            "p值": p_vals,
        }).reset_index(drop=True)

        # 随机效应方差
        cov_re_arr = np.asarray(result.cov_re, dtype=float)
        random_effect_var = float(cov_re_arr.flat[0]) if cov_re_arr.size else 0.0
        resid_var = float(result.scale)

        # Nakagawa & Schielzeth (2013) R²_marginal & R²_conditional
        r2_m: Optional[float] = None
        r2_c: Optional[float] = None
        try:
            X_fixed = np.asarray(model.exog, dtype=float)
            var_f = float(np.var(X_fixed @ fe_vals, ddof=1))
            if actual_rs and cov_re_arr.shape[0] > 1:
                Z_mat = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(dtype=float) for c in actual_rs])
                sigma_z = (Z_mat.T @ Z_mat) / len(df)
                var_re = float(max(0.0, np.trace(cov_re_arr @ sigma_z)))
            else:
                var_re = max(0.0, random_effect_var)
            denom = var_f + var_re + max(0.0, resid_var)
            if denom > 0:
                r2_m = round(var_f / denom, 4)
                r2_c = round((var_f + var_re) / denom, 4)
        except Exception as exc:
            logger.debug("HLM Nakagawa R2 skipped: %s", exc)

        # 精确 ML 似然比检验（Null vs Full，reml=False）
        lrt_chi2: Optional[float] = None
        lrt_df: Optional[int] = None
        lrt_p: Optional[float] = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Test the fixed terms only. Removing random slopes as well would
                # change the covariance model and invalidate the fixed-effect df.
                null_m = MixedLM.from_formula(f"{_patsy_col(dv)} ~ 1", groups=group_col, data=df, re_formula=re_formula)
                null_fit = null_m.fit(reml=False, method=["lbfgs", "powell"], maxiter=150)
                full_ml = MixedLM.from_formula(patsy_formula, groups=group_col, data=df, re_formula=re_formula).fit(
                    reml=False, method=["lbfgs", "powell"], maxiter=150
                )
                d_ll = 2.0 * (float(full_ml.llf) - float(null_fit.llf))
                d_df = len(full_ml.fe_params) - len(null_fit.fe_params)
                if (not full_ml.converged or not null_fit.converged or not np.isfinite(d_ll)
                        or d_ll < -1e-7 or d_df < 1):
                    raise ValueError("固定效应比较的拟合结果无效")
                lrt_chi2 = max(0., d_ll)
                lrt_df = d_df
                lrt_p = float(sp_stats.chi2.sf(lrt_chi2, d_df))
        except Exception as exc:
            logger.debug("HLM ML LRT skipped: %s", exc)

        # 随机截距明细：statsmodels MixedLMResults.random_effects 是 dict[group_key, pd.Series]
        re_rows = []
        re_map = result.random_effects if isinstance(result.random_effects, dict) else {}
        for grp_key, grp_val in list(re_map.items())[:20]:
            if hasattr(grp_val, "iloc"):
                intercept_val = float(grp_val.iloc[0])
            elif isinstance(grp_val, np.ndarray):
                intercept_val = float(grp_val.flat[0])
            else:
                intercept_val = float(grp_val)
            re_rows.append({"组别": grp_key, "随机截距": round(intercept_val, 3)})
        re_df = pd.DataFrame(re_rows)

        raw_aic = getattr(result, "aic", np.nan)
        raw_bic = getattr(result, "bic", np.nan)
        aic_val = round(float(raw_aic), 2) if raw_aic is not None and np.isfinite(raw_aic) else None
        bic_val = round(float(raw_bic), 2) if raw_bic is not None and np.isfinite(raw_bic) else None

        return HLMResult(
            model_type="two_level_random_slope" if actual_rs else "two_level_random_intercept",
            converged=bool(result.converged),
            log_likelihood=round(float(result.llf), 2),
            icc=round(icc, 3),
            design_effect=round(design_effect, 3),
            fixed_effects=fe_table,
            random_effects=re_df,
            random_effect_var=round(float(random_effect_var), 4),
            residual_var=round(float(resid_var), 4),
            n_groups=n_groups,
            n_total=n_total,
            avg_cluster_size=round(avg_cluster_size, 2),
            formula=display_formula,
            group_var=group_col,
            aic=aic_val,
            bic=bic_val,
            warning=warning,
            is_mixedlm=True,
            centering=centering,
            random_slopes=actual_rs,
            r2_marginal=r2_m,
            r2_conditional=r2_c,
            lrt_chi2=lrt_chi2,
            lrt_df=lrt_df,
            lrt_p=lrt_p,
        )
    except Exception as e:
        warning = f"MixedLM 拟合失败（{str(e)[:100]}），已回退到OLS近似方法。"
        return _run_ols_approximation(
            df, dv, group_col, fixed_effects,
            n_groups, n_total, avg_cluster_size, icc, design_effect,
            warning=warning,
        )


def _run_ols_approximation(
    df: pd.DataFrame, dv: str, group_col: str,
    fixed_effects: List[str], n_groups: int, n_total: int,
    avg_cluster_size: float, icc: float, design_effect: float,
    warning: str = "",
) -> HLMResult:
    """
    HLM 近似方法（基于组均值和 OLS）。

    注意：这不是严格的分层线性模型，而是使用组均值作为群体效应
    代理变量的加权最小二乘近似。仅供参考，建议在正式研究中
    使用 MixedLM 或专门的多层建模软件（如 HLM、Mplus、lme4）。
    """
    import statsmodels.api as sm

    # 添加组均值作为群体效应代理
    df_model = df.copy()
    group_means = df.groupby(group_col)[dv].transform("mean")
    df_model["_group_mean_dv"] = group_means

    # OLS with group-clustered standard errors
    predictors = fixed_effects + ["_group_mean_dv"]
    X = df_model[predictors]
    X = sm.add_constant(X)
    y = df_model[dv]

    try:
        model = sm.OLS(y, X)
        result = model.fit()

        # 聚类稳健标准误（简化版）
        # 使用组内残差相关校正
        bse = result.bse * np.sqrt(design_effect)

        fe_table = pd.DataFrame({
            "参数": result.params.index.tolist(),
            "系数": result.params.values.round(4),
            "标准误†": bse.values.round(4),
            "t值†": (result.params / bse).round(3),
            "p值†": 2 * sp_stats.t.sf(
                np.abs(result.params / bse), max(1, n_total - len(predictors) - 1)
            ),
        }).reset_index(drop=True)

        return HLMResult(
            converged=True,
            log_likelihood=float(result.llf),
            icc=round(icc, 3),
            design_effect=round(design_effect, 3),
            fixed_effects=fe_table,
            random_effects=pd.DataFrame(),
            random_effect_var=0.0,
            residual_var=round(float(result.mse_resid), 4),
            n_groups=n_groups,
            n_total=n_total,
            avg_cluster_size=round(avg_cluster_size, 2),
            formula=f"{dv} ~ {' + '.join(fixed_effects)}",
            group_var=group_col,
            warning=warning or (
                "⚠ 此为OLS近似方法（非严格HLM）。标准误使用设计效应校正。"
                "正式研究请使用 MixedLM 或专用多层建模软件。"
                f"\n† 标准误和显著性指标已使用设计效应（DEFF={design_effect:.2f}）进行校正。"
            ),
            is_mixedlm=False,
        )
    except Exception as e:
        # 完全回退：仅报告 ICC 和设计效应
        return HLMResult(
            converged=False,
            icc=round(icc, 3),
            design_effect=round(design_effect, 3),
            n_groups=n_groups,
            n_total=n_total,
            avg_cluster_size=round(avg_cluster_size, 2),
            formula=f"{dv} ~ {' + '.join(fixed_effects)}",
            group_var=group_col,
            warning=f"HLM和OLS近似均失败（{e}）。仅报告ICC={icc:.3f}和设计效应={design_effect:.3f}作为参考。",
            is_mixedlm=False,
        )


def _compute_icc(df: pd.DataFrame, dv: str, group_col: str) -> float:
    """
    计算组内相关系数 ICC(1) = 组间方差 / (组间方差 + 组内方差)

    使用 statsmodels MixedLM 空模型（如可用）或 ANOVA 方法。
    """
    if not _HAS_MIXEDLM:
        return _compute_icc_anova(df, dv, group_col)

    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = MixedLM.from_formula(
                f"{_patsy_col(dv)} ~ 1", groups=group_col, data=df,
                re_formula="1",
            )
            result = model.fit(method=["lbfgs", "powell"], maxiter=200)
        var_between = float(result.cov_re.iloc[0, 0]) if hasattr(result.cov_re, "iloc") else float(np.asarray(result.cov_re).flat[0])
        var_within = float(result.scale)
        return var_between / (var_between + var_within) if (var_between + var_within) > 0 else 0.0
    except Exception as exc:
        logger.debug("MixedLM ICC 失败，回退 ANOVA 法: %s", exc)
        return _compute_icc_anova(df, dv, group_col)


def _compute_icc_anova(df: pd.DataFrame, dv: str, group_col: str) -> float:
    """基于 ANOVA 表的手动 ICC(1) 计算"""
    grand_mean = df[dv].mean()
    group_means = df.groupby(group_col)[dv].mean()
    group_sizes = df.groupby(group_col).size()

    ssb = sum(group_sizes * (group_means - grand_mean) ** 2)
    df_b = len(group_means) - 1
    msb = ssb / df_b if df_b > 0 else 0

    ssw = sum((df[dv] - df[group_col].map(group_means)) ** 2)
    df_w = len(df) - len(group_means)
    msw = ssw / df_w if df_w > 0 else 0

    k = group_sizes.mean()
    var_between = max(0, (msb - msw) / k) if k > 1 else 0
    var_within = msw

    return var_between / (var_between + var_within) if (var_between + var_within) > 0 else 0.0


def format_hlm_report(result: HLMResult) -> str:
    """生成 HLM 结果的 APA7 格式中文报告"""
    kind = "两水平随机截距模型"
    if not result.is_mixedlm:
        kind = "OLS 近似" if result.converged else "仅报告空模型组内相关和设计效应"
    elif result.random_slopes:
        kind = "两水平随机截距与随机斜率模型，随机斜率为 " + "、".join(result.random_slopes)
    center = {"none": "未中心化", "cgm": "总均值中心化",
              "cwc": "组均值中心化，组内常量按总均值中心化"}.get(result.centering, "未记录")
    lines = [
        "## 分层线性模型（HLM）分析结果", "",
        kind, center, result.formula,
        f"分组变量为 {result.group_var}，共 {result.n_groups} 组，N = {result.n_total}。",
        f"平均每组 {result.avg_cluster_size} 条观测。",
        "拟合已收敛。" if result.converged else "拟合未收敛，请勿据此作推断。",
        f"空模型 ICC(1) = {result.icc:.3f}，设计效应 = {result.design_effect:.3f}。",
    ]
    if result.converged:
        lines.append(f"对数似然 = {result.log_likelihood:g}")
    fe = result.fixed_effects
    if not fe.empty:
        se_col = next(c for c in fe if "标准误" in c)
        stat_col = next(c for c in fe if c.lower().startswith(("z", "t")))
        p_col = next(c for c in fe if "p值" in c)
        lines.extend(["", "### 固定效应", "",
                      f"| 参数 | 系数 | {se_col} | {stat_col} | {p_col} |",
                      "|------|------|-------|------|------|"])
        for _, row in fe.iterrows():
            p_str = group_p_text(float(row[p_col])).removeprefix("p = ").removeprefix("p ")
            lines.append(f"| {row['参数']} | {row['系数']:.4f} | {row[se_col]:.4f} | "
                         f"{row[stat_col]:.3f} | {p_str} |")
    if result.is_mixedlm:
        lines.extend(["", "### 随机效应", "",
                      f"随机截距方差 τ₀₀ = {result.random_effect_var:.4f}",
                      f"残差方差 σ² = {result.residual_var:.4f}"])
        if result.lrt_chi2 is not None and result.lrt_df is not None and result.lrt_p is not None:
            lines.append(f"固定效应似然比检验 Δχ²({result.lrt_df}) = {result.lrt_chi2:.3f}，"
                         f"{group_p_text(result.lrt_p)}。")

    if result.warning:
        lines.append(f"\n{result.warning}")

    return "\n".join(lines)


def compute_aggregation_indices(
    df: pd.DataFrame,
    items: List[str],
    group_col: str,
    *,
    scale_points: int = 5,
) -> dict:
    """计算多层数据聚合合理性指标：r_wg(j)（组内一致性）、ICC(1) 与 ICC(2)。

    参考文献：
    - James, Demaree, & Wolf (1984). Estimating within-group interrater reliability with and without response bias. JAP.
    - Bliese (2000). Within-group agreement, non-independence, and reliability.
    """
    if group_col not in df.columns:
        raise ValueError(f"分组变量「{group_col}」不在数据表中。")
    avail = [c for c in items if c in df.columns]
    if not avail:
        raise ValueError("请提供至少 1 个量表题项列。")
    if scale_points < 2:
        raise ValueError("量表等级数 scale_points 必须 ≥ 2。")

    sub = df[[group_col, *avail]].copy()
    for c in avail:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()
    if len(sub) < 4:
        raise ValueError("有效样本量不足，无法计算聚合指标。")

    # 均匀分布期望误差方差 σ²_EU = (A² - 1) / 12
    sigma_eu = (scale_points ** 2 - 1.0) / 12.0
    j_items = len(avail)

    rwg_per_group = {}
    for g_name, g_df in sub.groupby(group_col):
        if len(g_df) < 2:
            continue
        item_vars = g_df[avail].var(ddof=1).to_numpy(dtype=float)
        mean_sx2 = float(np.mean(item_vars))
        if j_items == 1:
            rwg = max(0.0, min(1.0, 1.0 - mean_sx2 / sigma_eu))
        else:
            ratio = mean_sx2 / sigma_eu
            denom = j_items * (1.0 - ratio) + ratio
            rwg = (j_items * (1.0 - ratio)) / denom if denom > 0 else 0.0
            rwg = float(np.clip(rwg, 0.0, 1.0))
        rwg_per_group[str(g_name)] = round(rwg, 4)

    rwg_vals = list(rwg_per_group.values())
    rwg_mean = round(float(np.mean(rwg_vals)), 4) if rwg_vals else 0.0
    rwg_median = round(float(np.median(rwg_vals)), 4) if rwg_vals else 0.0

    # 合成总分后用单因素随机效应 ANOVA 精确计算 ICC(1) 与 ICC(2)
    score = sub[avail].mean(axis=1)
    grp_series = sub[group_col]
    groups = [score[grp_series == g].to_numpy(dtype=float) for g in grp_series.unique() if (grp_series == g).sum() >= 2]
    k_g = len(groups)
    n_tot = sum(len(g) for g in groups)
    if k_g < 2 or n_tot <= k_g:
        raise ValueError("至少需要 2 个组（每组 ≥2 人）以计算 ICC(1)/ICC(2)。")

    grand_mean = float(np.concatenate(groups).mean())
    ssb = sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for g in groups)
    ssw = sum(float(np.sum((g - g.mean()) ** 2)) for g in groups)
    msb = ssb / (k_g - 1)
    msw = ssw / (n_tot - k_g)
    # 调和组大小 k0（Bliese, 2000）
    k0 = (n_tot - sum(len(g) ** 2 for g in groups) / n_tot) / (k_g - 1)
    icc1 = (msb - msw) / (msb + (k0 - 1.0) * msw) if (msb + (k0 - 1.0) * msw) > 0 else 0.0
    icc2 = (msb - msw) / msb if msb > 0 else 0.0
    icc1 = round(float(np.clip(icc1, 0.0, 1.0)), 4)
    icc2 = round(float(np.clip(icc2, 0.0, 1.0)), 4)

    ok = (rwg_mean >= 0.70) and (icc1 >= 0.05) and (icc2 >= 0.50)
    apa_text = (
        f"跨「{group_col}」（{k_g} 组，N = {n_tot}）聚合检验结果显示，"
        f"r_wg(j) 均值 = {rwg_mean:.3f}（中位数 = {rwg_median:.3f}），"
        f"ICC(1) = {icc1:.3f}，ICC(2) = {icc2:.3f}，"
        + ("满足将个体数据聚合至群体层面的统计标准（r_wg ≥ .70, ICC(1) ≥ .05, ICC(2) ≥ .50）。"
           if ok else "部分聚合指标未达常规经验阈值，建议结合理论审慎评估是否聚合。")
    )
    return {
        "rwg_mean": rwg_mean,
        "rwg_median": rwg_median,
        "rwg_per_group": rwg_per_group,
        "icc1": icc1,
        "icc2": icc2,
        "n_groups": k_g,
        "n_total": n_tot,
        "aggregation_justified": ok,
        "apa_text_zh": apa_text,
    }
