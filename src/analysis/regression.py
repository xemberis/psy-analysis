"""回归分析：简单线性 / 多元回归 / 层次回归"""
import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger(__name__)


@dataclass
class RegressionResult:
    test_type: str  # "linear", "multiple", "hierarchical"
    model_summary: pd.DataFrame
    coef_table: pd.DataFrame
    r_squared: float = 0.0
    adj_r_squared: float = 0.0
    f_stat: Optional[float] = None
    f_p: Optional[float] = None
    vif_table: Optional[pd.DataFrame] = None
    block_tests: Optional[pd.DataFrame] = None
    diagnostics: Optional[pd.DataFrame] = None  # 影响点诊断
    f2_effect_sizes: Optional[pd.DataFrame] = None  # Cohen's f²
    high_influence_cases: List[int] = field(default_factory=list)
    warning: str = ""
    n_used: Optional[int] = None
    dependent_var: Optional[str] = None


class RegressionInputError(ValueError):
    """可直接呈现给用户的回归输入错误。"""


def regression_sample(df: pd.DataFrame, dv: str, ivs: List[str]) -> pd.DataFrame:
    """所有回归步骤、描述统计和散点图共用同一组完整、有限的数值观测。"""
    cols = [dv, *ivs]
    if not ivs or len(set(cols)) != len(cols):
        raise RegressionInputError("请指定自变量，因变量和各块自变量不能重复。")
    if any(name in ("const", "常量", "截距") for name in ivs):
        raise RegressionInputError("自变量名与模型截距标签重名，请先重命名 const、常量或截距。")
    selected = df[cols]
    if not selected.columns.is_unique:
        raise RegressionInputError("回归所选列存在重名，请先重命名。")
    clean = selected.apply(pd.to_numeric, errors="coerce").astype(float)
    return clean.loc[np.isfinite(clean.to_numpy()).all(axis=1)]


def _prepare_regression(df, dv, ivs):
    clean = regression_sample(df, dv, ivs)
    if len(clean) <= len(ivs) + 1:
        raise RegressionInputError(
            f"有效样本量不足（N={len(clean)}），含截距的回归至少需要 {len(ivs) + 2} 个完整数值观测。"
        )
    constants = clean.columns[clean.nunique() <= 1]
    if len(constants):
        raise RegressionInputError(f"有效样本中存在常量列（{'、'.join(map(str, constants))}），无法进行回归。")
    design = np.column_stack((np.ones(len(clean)), clean[ivs]))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise RegressionInputError("回归设计矩阵秩不足，请检查自变量的完全共线性或数值尺度。")
    return clean


def _model_test(model):
    # R² 可能舍入为 1。用去掉偏移的设计重算残差，避免把截距引起的舍入误差当作噪声。
    x = model.model.exog[:, 1:]
    y = model.model.endog
    x = x - x[0]
    y = y - y[0]
    x -= x.mean(axis=0)
    y -= y.mean()
    # 设计矩阵已检查满秩。直接投影到列空间，避免反解系数后再乘回
    # 设计矩阵放大舍入误差，导致完全拟合也产生极大的 F 统计量。
    q, _ = np.linalg.qr(x, mode="reduced")
    tolerance = np.finfo(float).eps * max(x.shape) * np.linalg.norm(y)
    if np.linalg.norm(y - q @ (q.T @ y)) <= tolerance:
        return None, None
    if not np.isfinite([model.rsquared, model.rsquared_adj, model.fvalue, model.f_pvalue]).all():
        raise RegressionInputError("回归统计量无法计算，请检查数据的数值尺度。")
    return float(model.fvalue), float(model.f_pvalue)


def linear_regression(df: pd.DataFrame, dv: str, iv: str) -> RegressionResult:
    """
    简单线性回归：一个因变量 ~ 一个自变量。
    """
    import statsmodels.api as sm

    clean = _prepare_regression(df, dv, [iv])
    X = sm.add_constant(clean[iv])
    model = sm.OLS(clean[dv], X).fit()
    f_stat, f_p = _model_test(model)
    r2 = model.rsquared
    n = len(clean)

    # Cohen's f² overall
    f2 = model.ess / model.ssr if f_p is not None else np.nan

    # 诊断
    diagnostics, high_cases, diag_warning = _compute_diagnostics(model, f_p)

    return RegressionResult(
        test_type="linear",
        model_summary=pd.DataFrame({
            "指标": ["R", "R²", "调整R²", "F", "p", "Cohen's f²", "N"],
            "值": [
                round(np.sqrt(max(r2, 0)), 3),
                round(r2, 4),
                round(model.rsquared_adj, 4),
                f_stat,
                f_p,
                f2,
                n,
            ],
        }),
        coef_table=_coefficient_table(model, f_p, simple=True),
        r_squared=round(r2, 4),
        adj_r_squared=round(model.rsquared_adj, 4),
        f_stat=f_stat,
        f_p=f_p,
        n_used=n,
        dependent_var=dv,
        diagnostics=diagnostics,
        high_influence_cases=high_cases,
        f2_effect_sizes=pd.DataFrame({"变量": [iv], "Cohen's f²": [f2]}),
        warning=diag_warning,
    )


def multiple_regression(
    df: pd.DataFrame,
    dv: str,
    ivs: List[str],
    method: str = "enter",
) -> RegressionResult:
    """
    多元回归（同时进入法）。
    """
    import statsmodels.api as sm

    clean = _prepare_regression(df, dv, ivs)

    n = len(clean)
    k = len(ivs)

    X = sm.add_constant(clean[ivs])
    y = clean[dv]
    model = sm.OLS(y, X).fit()

    f_stat, f_p = _model_test(model)

    # VIF 共线性诊断
    vif_warning = ""
    vif = None
    try:
        vif = _calc_vif(clean[ivs])
        high_vif = vif[vif["VIF"] > 10]
        if len(high_vif) > 0:
            vif_warning = f"⚠ {', '.join(high_vif['变量'])} 的VIF>10，可能存在严重共线性问题。"
    except Exception as exc:
        logger.debug("multiple_regression: 统计回退 %s", exc)

    # Cohen's f²
    r2 = model.rsquared
    f2_rows = _effect_sizes(model, ivs, f_p)
    f2_overall = f2_rows[-1]["Cohen's f²"]

    # 诊断
    diagnostics, high_cases, diag_warning = _compute_diagnostics(model, f_p)

    all_warnings = vif_warning
    if diag_warning:
        all_warnings += (" " if all_warnings else "") + diag_warning
    if n < (k + 1) * 10:
        all_warnings += f" ⚠ 样本量（N={n}）相对于自变量数量（k={k}）偏小，建议N ≥ 10×k={10*k}。"

    return RegressionResult(
        test_type="multiple",
        model_summary=pd.DataFrame({
            "指标": ["R", "R²", "调整R²", "F", "p", "Cohen's f²", "N"],
            "值": [
                round(np.sqrt(max(r2, 0)), 3),
                round(r2, 4),
                round(model.rsquared_adj, 4),
                f_stat,
                f_p,
                f2_overall,
                n,
            ],
        }),
        coef_table=_coefficient_table(model, f_p),
        r_squared=round(r2, 4),
        adj_r_squared=round(model.rsquared_adj, 4),
        f_stat=f_stat,
        f_p=f_p,
        vif_table=vif,
        n_used=n,
        dependent_var=dv,
        diagnostics=diagnostics,
        high_influence_cases=high_cases,
        f2_effect_sizes=pd.DataFrame(f2_rows),
        warning=all_warnings.strip(),
    )


def hierarchical_regression(
    df: pd.DataFrame,
    dv: str,
    blocks: List[List[str]],
) -> RegressionResult:
    """
    层次回归（分块进入法）。
    """
    import statsmodels.api as sm

    if not blocks or not all(blocks):
        raise RegressionInputError("层次回归的每个变量块都需要自变量。")
    all_ivs = [v for block in blocks for v in block]
    clean = _prepare_regression(df, dv, all_ivs)

    n = len(clean)
    block_results = []
    cumulative_vars = []
    previous_ssr = None

    for i, block in enumerate(blocks):
        cumulative_vars.extend(block)
        X = sm.add_constant(clean[cumulative_vars])
        y = clean[dv]
        model = sm.OLS(y, X).fit()

        f_stat, f_p = _model_test(model)
        # 直接比较嵌套模型的残差平方和，避免 1-R² 和相近 R² 相减损失精度。
        reduced_ssr = model.centered_tss if previous_ssr is None else previous_ssr
        improvement = max(0.0, reduced_ssr - model.ssr)
        previous_ssr = model.ssr
        delta_r2 = improvement / model.centered_tss
        if f_p is not None:
            f2_delta = improvement / model.ssr
            f_change = f2_delta * model.df_resid / len(block)
            p_change = stats.f.sf(f_change, len(block), model.df_resid)
        else:
            f2_delta = f_change = p_change = np.nan

        block_results.append({
            "模型": f"模型{i+1}",
            "N": n,
            "进入变量": ", ".join(block),
            "R²": model.rsquared,
            "ΔR²": delta_r2,
            "ΔF": f_change,
            "ΔF p": p_change,
            "Cohen's f² (ΔR²)": f2_delta,
        })

    # 最终模型
    diagnostics, high_cases, diag_warning = _compute_diagnostics(model, f_p)
    f2_rows = _effect_sizes(model, all_ivs, f_p)

    return RegressionResult(
        test_type="hierarchical",
        model_summary=pd.DataFrame(block_results),
        coef_table=_coefficient_table(model, f_p),
        r_squared=round(model.rsquared, 4),
        adj_r_squared=round(model.rsquared_adj, 4),
        f_stat=f_stat,
        f_p=f_p,
        block_tests=pd.DataFrame(block_results),
        n_used=n,
        dependent_var=dv,
        diagnostics=diagnostics,
        high_influence_cases=high_cases,
        f2_effect_sizes=pd.DataFrame(f2_rows),
        warning=diag_warning,
    )


# ===========================================================================
# 辅助函数
# ===========================================================================

def _coefficient_table(model, f_p, *, simple=False):
    """保留估计值原始精度，显示时再格式化。"""
    table = pd.DataFrame({
        "变量": ["截距" if simple else "常量", *model.params.index[1:]],
        "B": model.params.to_numpy(),
        "SE": model.bse.to_numpy() if f_p is not None else np.nan,
        "t": model.tvalues.to_numpy() if f_p is not None else np.nan,
        "p": model.pvalues.to_numpy() if f_p is not None else np.nan,
    })
    if not simple:
        scales = model.model.exog.std(axis=0) / model.model.endog.std()
        table.insert(3, "β", model.params.to_numpy() * scales)
    return table


def _effect_sizes(model, ivs, f_p):
    """带截距的嵌套模型使用同一批观测，f² = (SSR_reduced - SSR_full) / SSR_full。"""
    import statsmodels.api as sm

    rows = []
    for i, name in enumerate(ivs, start=1):
        value = np.nan
        if f_p is not None:
            reduced = np.delete(model.model.exog, i, axis=1)
            reduced_ssr = sm.OLS(model.model.endog, reduced).fit().ssr
            value = max(0., reduced_ssr - model.ssr) / model.ssr
        rows.append({"变量": name, "Cohen's f²": value})
    overall = model.ess / model.ssr if f_p is not None else np.nan
    rows.append({"变量": "整体模型", "Cohen's f²": overall})
    return rows


def _calc_vif(df: pd.DataFrame) -> pd.DataFrame:
    """计算方差膨胀因子"""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    vif_data = []
    design = np.column_stack((np.ones(len(df)), df.to_numpy()))
    for i, col in enumerate(df.columns, start=1):
        try:
            vif = variance_inflation_factor(design, i)
            vif_data.append({"变量": col, "VIF": float(vif)})
        except Exception as exc:
            logger.debug("_calc_vif: 统计回退 %s", exc)
            vif_data.append({"变量": col, "VIF": float("nan")})

    return pd.DataFrame(vif_data)


def _compute_diagnostics(model, f_p) -> tuple:
    """
    计算回归诊断指标：Cook's D, 学生化删除残差, 杠杆值。
    标记高影响点。

    返回: (diagnostics_df, high_influence_indices, warning_text)
    """
    try:
        influence = model.get_influence()
        n_actual = int(model.nobs)
        if f_p is None:
            diagnostics = pd.DataFrame({
                "观测序号": range(1, n_actual + 1),
                "Cook's D": np.nan,
                "学生化删除残差": np.nan,
                "杠杆值": influence.hat_matrix_diag,
                "高影响点": "无法判断",
            })
            return diagnostics, [], "模型完全拟合，无法估计残差方差，显著性检验和残差影响诊断不可用。"
        cooks_d = influence.cooks_distance[0]
        # 学生化删除残差
        try:
            studentized_resid = influence.resid_studentized_external
        except Exception as exc:
            logger.debug("_compute_diagnostics: 统计回退 %s", exc)
            studentized_resid = influence.resid_studentized_internal
        leverage = influence.hat_matrix_diag

        p = len(model.params)

        # Cook's D 阈值：4/n（常用经验阈值）
        cook_threshold = 4.0 / n_actual
        # 杠杆阈值：2p/n
        leverage_threshold = 2 * p / n_actual

        high_cook = np.where(cooks_d > cook_threshold)[0]
        # 学生化残差异常：|t| > 2
        high_studentized = np.where(np.abs(studentized_resid) > 2)[0]
        high_leverage = np.where(leverage > leverage_threshold)[0]

        high_influence = sorted(set(
            list(high_cook) + list(high_studentized) + list(high_leverage)
        ))

        # 构建诊断表（仅对可能有问题的个案）
        warnings = ""
        if len(high_influence) > 0:
            warnings = (
                f"⚠ 检测到{len(high_influence)}个可能的高影响个案（索引：{high_influence[:10]}"
                f"{'...' if len(high_influence) > 10 else ''}）。"
                f" Cook's D 阈值={cook_threshold:.4f}（4/n），这些个案可能过度影响回归结果，建议逐一检查原始数据和数据录入。"
            )

        # 构建完整诊断表
        diagnostics = pd.DataFrame({
            "观测序号": range(1, n_actual + 1),
            "Cook's D": np.round(cooks_d, 4),
            "学生化删除残差": np.round(studentized_resid, 3),
            "杠杆值": np.round(leverage, 3),
            "高影响点": ["是" if i in high_influence else "否" for i in range(n_actual)],
        })

        return diagnostics, high_influence, warnings

    except Exception as exc:
        logger.debug("_compute_diagnostics: 统计回退 %s", exc)
        return None, [], ""
