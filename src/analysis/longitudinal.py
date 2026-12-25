"""纵向追踪心理统计模型：交叉滞后面板模型（CLPM / RI-CLPM）与潜增长曲线模型（LGCM）。

基于 semopy 实现，配合精确 Bentler SRMR 与非中心卡方 RMSEA 90% CI。
参考文献：
- Hamaker, E. L., Kuiper, R. M., & Grasman, R. P. P. P. (2015). Psychological Methods, 20(1), 102–116.
- Bollen, K. A., & Curran, P. J. (2006). Latent Curve Models: A Structural Equation Perspective.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.cfa import compute_rmsea_ci, compute_srmr

try:
    import semopy
    SEMOPY_AVAILABLE = True
except ImportError:
    SEMOPY_AVAILABLE = False


@dataclass
class LongitudinalResult:
    """纵向模型（CLPM / RI-CLPM / LGCM）分析结果。"""
    test_type: str = "clpm"  # "clpm" | "lgcm"
    subtype: str = "CLPM"    # "CLPM" | "RI-CLPM" | "LGCM"
    n_obs: int = 0
    n_waves: int = 0
    fit_indices: Dict[str, float] = field(default_factory=dict)
    path_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    growth_params: Optional[pd.DataFrame] = None
    model_syntax: str = ""
    apa_text_zh: str = ""
    warnings: List[str] = field(default_factory=list)


def _extract_fit_dict(model, n_obs: int) -> Dict[str, float]:
    from scipy import stats as sp_stats

    fit: Dict[str, float] = {}
    try:
        stats_df = semopy.calc_stats(model)
        for key in ("chi2", "DoF", "chi2 p-value", "CFI", "TLI", "RMSEA", "AIC", "BIC"):
            if key in stats_df.columns:
                val = float(stats_df[key].iloc[0])
                if np.isfinite(val):
                    fit[key] = round(val, 4) if key == "chi2 p-value" else round(val, 3)
    except Exception:
        # RI-CLPM 将观测题项残差固定为 0 时，semopy 内部基线模型无自由参数会触发 bounds=[] 错误；
        # 直接基于 model.calc_sigma() 与 model.mx_cov 计算精确 ML 拟合指标。
        try:
            sigma, _ = model.calc_sigma()
            S = np.asarray(model.mx_cov, dtype=float)
            sigma = np.asarray(sigma, dtype=float)
            p = S.shape[0]
            _, ld_s = np.linalg.slogdet(S)
            _, ld_sig = np.linalg.slogdet(sigma)
            f_ml = max(0.0, float(ld_sig - ld_s + np.trace(np.linalg.solve(sigma, S)) - p))
            chi2 = float(n_obs * f_ml)
            n_free = len(getattr(model, "param_vals", []))
            dof = max(1, (p * (p + 1) // 2) - n_free)
            p_val = float(sp_stats.chi2.sf(chi2, dof))

            chi2_null = float(n_obs * max(0.0, float(np.sum(np.log(np.maximum(np.diag(S), 1e-12)))) - ld_s))
            dof_null = max(1, p * (p - 1) // 2)
            cfi = float(np.clip(1.0 - max(0.0, chi2 - dof) / max(1e-12, chi2_null - dof_null), 0.0, 1.0))
            tli = float(((chi2_null / dof_null) - (chi2 / dof)) / max(1e-12, (chi2_null / dof_null) - 1.0))
            rmsea = float(np.sqrt(max(0.0, chi2 - dof) / max(1.0, dof * (n_obs - 1))))
            fit.update({
                "chi2": round(chi2, 3),
                "DoF": float(dof),
                "chi2 p-value": round(p_val, 4),
                "CFI": round(cfi, 3),
                "TLI": round(float(np.clip(tli, 0.0, 1.05)), 3),
                "RMSEA": round(rmsea, 3),
            })
        except Exception:
            pass

    if "chi2" in fit and "DoF" in fit and fit["DoF"] > 0:
        fit["chi2/df"] = round(fit["chi2"] / fit["DoF"], 3)
        ci_lo, ci_hi = compute_rmsea_ci(fit["chi2"], int(round(fit["DoF"])), n_obs)
        if np.isfinite(ci_lo) and np.isfinite(ci_hi):
            fit["RMSEA 90% CI (LB)"] = round(float(ci_lo), 3)
            fit["RMSEA 90% CI (UB)"] = round(float(ci_hi), 3)
    srmr = compute_srmr(model)
    if srmr is not None and np.isfinite(srmr):
        fit["SRMR"] = round(float(srmr), 3)
    return fit


def cross_lagged_panel_model(
    df: pd.DataFrame,
    x_waves: List[str],
    y_waves: List[str],
    *,
    random_intercept: bool = False,
) -> LongitudinalResult:
    """估计交叉滞后面板模型（CLPM）或随机截距交叉滞后模型（RI-CLPM）。

    参数：
        df: 宽表数据框
        x_waves: 变量 X 按时间顺序排列的各波次列名，如 ['X1', 'X2', 'X3']
        y_waves: 变量 Y 按时间顺序排列的各波次列名，如 ['Y1', 'Y2', 'Y3']
        random_intercept: False 为经典 CLPM（≥2 波）；True 为 Hamaker (2015) RI-CLPM（≥3 波）
    """
    if not SEMOPY_AVAILABLE:
        raise ImportError("纵向模型需要 semopy，请先安装 semopy。")
    if len(x_waves) != len(y_waves) or len(x_waves) < 2:
        raise ValueError("x_waves 与 y_waves 必须等长且至少包含 2 个波次。")
    if random_intercept and len(x_waves) < 3:
        raise ValueError("随机截距交叉滞后模型（RI-CLPM）至少需要 3 个测量波次。")

    all_cols = list(x_waves) + list(y_waves)
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise ValueError(f"以下波次列不在数据表中：{', '.join(missing)}")

    clean = df[all_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = len(clean)
    k = len(x_waves)
    if n_obs < 30:
        raise ValueError(f"有效完整样本过少（N={n_obs}），纵向模型至少建议 30 个完整追踪被试。")

    warns: List[str] = []
    if not random_intercept:
        lines = []
        for t in range(1, k):
            lines.append(f"{x_waves[t]} ~ {x_waves[t - 1]} + {y_waves[t - 1]}")
            lines.append(f"{y_waves[t]} ~ {y_waves[t - 1]} + {x_waves[t - 1]}")
        for t in range(k):
            lines.append(f"{x_waves[t]} ~~ {y_waves[t]}")
        syntax = "\n".join(lines)
        subtype = "CLPM"
    else:
        # Hamaker et al. (2015) RI-CLPM
        lines = [
            f"RI_X =~ {' + '.join(f'1*{c}' for c in x_waves)}",
            f"RI_Y =~ {' + '.join(f'1*{c}' for c in y_waves)}",
            "RI_X ~~ RI_Y",
        ]
        for t in range(k):
            lines.append(f"wX{t + 1} =~ 1*{x_waves[t]}")
            lines.append(f"wY{t + 1} =~ 1*{y_waves[t]}")
            lines.append(f"{x_waves[t]} ~~ 0*{x_waves[t]}")
            lines.append(f"{y_waves[t]} ~~ 0*{y_waves[t]}")
        # 随机截距与第 1 波个体内状态正交
        lines.extend([
            "RI_X ~~ 0*wX1", "RI_X ~~ 0*wY1",
            "RI_Y ~~ 0*wX1", "RI_Y ~~ 0*wY1",
            "wX1 ~~ wY1",
        ])
        for t in range(1, k):
            lines.append(f"wX{t + 1} ~ wX{t} + wY{t}")
            lines.append(f"wY{t + 1} ~ wY{t} + wX{t}")
            lines.append(f"wX{t + 1} ~~ wY{t + 1}")
        syntax = "\n".join(lines)
        subtype = "RI-CLPM"

    model = semopy.Model(syntax)
    model.fit(clean, obj="MLW")
    fit_indices = _extract_fit_dict(model, n_obs)

    insp = model.inspect(std_est=True)
    reg_df = insp[insp["op"] == "~"].copy()
    path_rows = []
    for _, r in reg_df.iterrows():
        lval, rval = str(r["lval"]), str(r["rval"])
        # 区分自回归与交叉滞后
        is_ar = (lval[0] == rval[0]) if not random_intercept else (lval[:2] == rval[:2])
        kind = "自回归 (AR)" if is_ar else "交叉滞后 (CL)"
        est = float(r["Estimate"])
        std_v = pd.to_numeric(r.get("Est. Std"), errors="coerce")
        se_v = pd.to_numeric(r.get("Std. Err"), errors="coerce")
        p_v = pd.to_numeric(r.get("p-value"), errors="coerce")
        path_rows.append({
            "路径": f"{rval} → {lval}",
            "类型": kind,
            "B": round(est, 3),
            "β": round(float(std_v), 3) if pd.notna(std_v) else "-",
            "SE": round(float(se_v), 3) if pd.notna(se_v) else "-",
            "p": round(float(p_v), 4) if pd.notna(p_v) else "-",
        })
    path_table = pd.DataFrame(path_rows)

    cfi = fit_indices.get("CFI")
    rmsea = fit_indices.get("RMSEA")
    srmr = fit_indices.get("SRMR")
    fit_str = ", ".join(
        part for part in (
            f"χ²({int(fit_indices['DoF'])}) = {fit_indices['chi2']:.3f}" if "chi2" in fit_indices and "DoF" in fit_indices else "",
            f"CFI = {cfi:.3f}" if cfi is not None else "",
            f"RMSEA = {rmsea:.3f}" if rmsea is not None else "",
            f"SRMR = {srmr:.3f}" if srmr is not None else "",
        ) if part
    )
    apa_text = (
        f"采用 {subtype} 对 {k} 个波次纵向数据（N = {n_obs}）检验跨时间双向预测关系。"
        + (f"模型拟合指标：{fit_str}。" if fit_str else "")
    )
    if not random_intercept:
        warns.append("方法学提示：经典 CLPM 混合了个体内与个体间变异，若拥有 ≥3 波次数据，建议对照拟合 RI-CLPM（Hamaker et al., 2015）。")

    return LongitudinalResult(
        test_type="clpm",
        subtype=subtype,
        n_obs=n_obs,
        n_waves=k,
        fit_indices=fit_indices,
        path_table=path_table,
        model_syntax=syntax,
        apa_text_zh=apa_text,
        warnings=warns,
    )


def latent_growth_curve_model(
    df: pd.DataFrame,
    waves: List[str],
    *,
    time_scores: Optional[List[float]] = None,
    predictors: Optional[List[str]] = None,
) -> LongitudinalResult:
    """估计线性潜增长曲线模型（LGCM：截距因子 I 与斜率因子 S，可选时间不变协变量）。"""
    if not SEMOPY_AVAILABLE:
        raise ImportError("潜增长曲线模型需要 semopy，请先安装 semopy。")
    if not waves or len(waves) < 3:
        raise ValueError("潜增长曲线模型（LGCM）至少需要 3 个测量波次。")

    t_scores = list(time_scores) if time_scores is not None else [float(i) for i in range(len(waves))]
    if len(t_scores) != len(waves):
        raise ValueError("time_scores 长度必须与 waves 一致。")

    pred_cols = [c for c in (predictors or []) if c in df.columns and c not in waves]
    all_cols = list(waves) + pred_cols
    missing = [c for c in waves if c not in df.columns]
    if missing:
        raise ValueError(f"以下波次列不在数据表中：{', '.join(missing)}")

    clean = df[all_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = len(clean)
    if n_obs < 30:
        raise ValueError(f"有效完整样本过少（N={n_obs}），LGCM 至少建议 30 个完整追踪被试。")

    lines = [
        f"I =~ {' + '.join(f'1*{c}' for c in waves)}",
        f"S =~ {' + '.join(f'{t:g}*{c}' for t, c in zip(t_scores, waves))}",
        "I ~~ S",
    ]
    if pred_cols:
        rhs = " + ".join(pred_cols)
        lines.append(f"I ~ {rhs}")
        lines.append(f"S ~ {rhs}")
    syntax = "\n".join(lines)

    model = semopy.Model(syntax)
    model.fit(clean, obj="MLW")
    fit_indices = _extract_fit_dict(model, n_obs)

    # 通过观测各波次均值与时间负荷做 GLS/OLS 估计潜截距均值与潜斜率均值
    obs_means = clean[waves].mean().to_numpy(dtype=float)
    T_mat = np.column_stack([np.ones(len(waves)), np.asarray(t_scores, dtype=float)])
    mean_i, mean_s = np.linalg.lstsq(T_mat, obs_means, rcond=None)[0]

    # 从 semopy.inspect 提取 I/S 方差与协方差，以及协变量路径
    insp = model.inspect(std_est=True)
    var_i = var_s = cov_is = np.nan
    for _, r in insp[insp["op"] == "~~"].iterrows():
        lv, rv = str(r["lval"]), str(r["rval"])
        if lv == "I" and rv == "I":
            var_i = float(r["Estimate"])
        elif lv == "S" and rv == "S":
            var_s = float(r["Estimate"])
        elif {lv, rv} == {"I", "S"}:
            cov_is = float(r["Estimate"])

    growth_rows = [
        {"参数": "初始水平均值 (Mean I)", "估计值": round(float(mean_i), 3), "说明": "T1 时刻平均起点"},
        {"参数": "线性变化率均值 (Mean S)", "估计值": round(float(mean_s), 3), "说明": "每单位时间的平均变化量"},
        {"参数": "初始水平方差 (Var I)", "估计值": round(float(var_i), 3) if np.isfinite(var_i) else "-", "说明": "起点个体差异"},
        {"参数": "变化率方差 (Var S)", "估计值": round(float(var_s), 3) if np.isfinite(var_s) else "-", "说明": "变化速度个体差异"},
        {"参数": "起点-斜率协方差 (Cov I,S)", "估计值": round(float(cov_is), 3) if np.isfinite(cov_is) else "-", "说明": "起点高低与变化速度关系"},
    ]
    growth_df = pd.DataFrame(growth_rows)

    path_rows = []
    for _, r in insp[insp["op"] == "~"].iterrows():
        std_v = pd.to_numeric(r.get("Est. Std"), errors="coerce")
        se_v = pd.to_numeric(r.get("Std. Err"), errors="coerce")
        p_v = pd.to_numeric(r.get("p-value"), errors="coerce")
        path_rows.append({
            "路径": f"{r['rval']} → {r['lval']}",
            "B": round(float(r["Estimate"]), 3),
            "β": round(float(std_v), 3) if pd.notna(std_v) else "-",
            "SE": round(float(se_v), 3) if pd.notna(se_v) else "-",
            "p": round(float(p_v), 4) if pd.notna(p_v) else "-",
        })
    path_table = pd.DataFrame(path_rows) if path_rows else growth_df

    cfi = fit_indices.get("CFI")
    rmsea = fit_indices.get("RMSEA")
    srmr = fit_indices.get("SRMR")
    fit_str = ", ".join(
        part for part in (
            f"CFI = {cfi:.3f}" if cfi is not None else "",
            f"RMSEA = {rmsea:.3f}" if rmsea is not None else "",
            f"SRMR = {srmr:.3f}" if srmr is not None else "",
        ) if part
    )
    apa_text = (
        f"线性潜增长曲线模型（LGCM，{len(waves)} 波次，N = {n_obs}）显示，"
        f"初始水平均值 I = {mean_i:.3f}，线性增长斜率均值 S = {mean_s:.3f}"
        + (f"（拟合指标：{fit_str}）" if fit_str else "")
        + "。"
    )

    return LongitudinalResult(
        test_type="lgcm",
        subtype="LGCM",
        n_obs=n_obs,
        n_waves=len(waves),
        fit_indices=fit_indices,
        path_table=path_table,
        growth_params=growth_df,
        model_syntax=syntax,
        apa_text_zh=apa_text,
    )
