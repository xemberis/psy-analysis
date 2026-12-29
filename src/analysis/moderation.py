"""OLS interaction model with inference in the original predictor units."""
from decimal import Decimal
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import stats

from .group_sample import group_number, group_p_text
from .slope_inference import critical_t, crossings, pointwise


def interaction_alpha(confidence):
    """Use the requested decimal cutoff even when 1 - .95 rounds upward."""
    return float(Decimal(1) - Decimal(str(confidence)))


def interaction_p_text(value, confidence):
    cutoff = interaction_alpha(confidence)
    if value != cutoff and round(float(value), 4) == cutoff:
        return f"p {'<' if value < cutoff else '>'} {cutoff:g}"
    return group_p_text(value, 4)


def _region(values, center, scale, b, cov, critical, confidence, n_grid=101):
    if not isinstance(n_grid, Integral) or isinstance(n_grid, bool) or n_grid < 2:
        raise ValueError("显著域网格至少需要两个点。")
    w = np.asarray(values, dtype=float)
    if (w.ndim != 1 or w.size < 2 or not np.isfinite(w).all()
            or not np.isfinite(center) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("请检查调节变量及其观测范围。")
    lo, hi = float(w.min()), float(w.max())
    roots = [float(center + scale*z) for z in crossings(b, cov, critical)]
    roots = [v for v in roots if np.isfinite(v)]
    bounded = [v for v in roots if lo <= v <= hi]
    grid = np.linspace(lo, hi, n_grid)
    slope, se, left, right = pointwise((grid-center)/scale, b, cov, critical)
    table = pd.DataFrame(dict(W=grid, slope=slope, se=se, ci_lower=left, ci_upper=right,
                              significant=(left > 0) | (right < 0)))
    _, _, obs_low, obs_high = pointwise((w-center)/scale, b, cov, critical)
    count = int(np.count_nonzero((obs_low > 0) | (obs_high < 0)))
    return {"bounds_in_range": bounded, "all_roots": roots, "m_range": (lo, hi),
            "pct_significant": 100*count/len(w), "n_significant": count,
            "n": len(w), "confidence_level": confidence, "jn_table": table}


def compute_johnson_neyman(ols_model, m_series, *, m_mean, alpha=.05, n_grid=41):
    """Compatibility entry point for centered OLS with terms named X_c and XM."""
    if not 0 < alpha < 1:
        raise ValueError("显著性水平须在 0 和 1 之间。")
    w = np.asarray(m_series, dtype=float)
    if w.ndim != 1 or w.size < 3 or len(np.unique(w)) < 3:
        raise ValueError("Johnson–Neyman 显著域要求连续调节变量。")
    scale = float(w.std(ddof=1))
    critical = critical_t(1-alpha, float(ols_model.df_resid))
    labels = ["X_c", "XM"]
    change = np.array([1., scale])
    b = ols_model.params.loc[labels].to_numpy(dtype=float) * change
    cov = ols_model.cov_params().loc[labels, labels].to_numpy(dtype=float) * np.outer(change, change)
    return _region(w, m_mean, scale, b, cov, critical, 1-alpha, n_grid)


def _prepare(df, x, m, y, controls):
    cols = [x, m, y, *controls]
    if len(set(cols)) != len(cols) or any(c not in df or not isinstance(df[c], pd.Series) for c in cols):
        raise ValueError("调节分析所选变量缺失或重复，请检查变量与控制变量。")
    clean = df[cols].copy()
    clean = clean.loc[~clean[m].astype(object).map(lambda v: isinstance(v, str) and not v.strip())].copy()
    for name in [x, y, *controls]:
        clean[name] = pd.to_numeric(clean[name], errors="coerce")
    clean = clean.dropna().copy()
    levels = None
    numeric = pd.to_numeric(clean[m], errors="coerce")
    # 两个不同的原始文本标签可能解析为同一个数，例如 01 和 1。
    if numeric.isna().any() or numeric.nunique() < clean[m].nunique():
        labels = sorted(clean[m].unique(), key=str)
        if len(labels) != 2:
            raise ValueError("文字调节变量需要两个有效组，多分类变量请先指定对比编码。")
        if len({str(v) for v in labels}) != 2:
            raise ValueError("调节变量的分组标签无法区分，请先统一编码。")
        levels = [(str(label), float(i)) for i, label in enumerate(labels)]
        clean[m] = clean[m].map({label: i for i, label in enumerate(labels)})
    else:
        clean[m] = numeric
        if clean[m].nunique() == 2:
            levels = [(str(v), float(v)) for v in sorted(clean[m].unique())]
    clean = clean.astype(float)
    if (len(clean) <= 4+len(controls) or not np.isfinite(clean.to_numpy()).all()
            or (clean.nunique() < 2).any()):
        raise ValueError("有效样本量不足，或存在恒定列、非有限数。")
    return clean, levels


def _probes(series, binary):
    if binary is not None:
        return binary
    center, sd = float(series.mean()), float(series.std())
    lo, hi = float(series.min()), float(series.max())
    lower = ("低 (-1SD)", center-sd) if center-sd >= lo else ("观测下界", lo)
    upper = ("高 (+1SD)", center+sd) if center+sd <= hi else ("观测上界", hi)
    return [lower, ("均值", center), upper]


def fit_moderation(df, x, m, y, covariates, confidence):
    """Standardize internally to avoid dependence of the rank test on measurement units."""
    import statsmodels.api as sm

    controls = list(covariates or [])
    clean, levels = _prepare(df, x, m, y, controls)
    means, scales = clean.mean(), clean.std(ddof=1)
    z = (clean-means)/scales
    sx, sw, sy = scales[x], scales[m], scales[y]
    n = len(z)
    design = np.column_stack([np.ones(n), z[x], z[m], z[x]*z[m], *[z[c] for c in controls]])
    if not np.isfinite(design).all() or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("交互项或控制变量完全共线，无法独立估计调节效应。")
    fit = sm.OLS(z[y].to_numpy(), design).fit()
    if not np.isfinite(fit.ssr) or fit.ssr <= np.finfo(float).eps**2 * n * 100:
        raise ValueError("模型残差为零，不能可靠估计标准误和置信区间。")
    crit = critical_t(confidence, fit.df_resid)
    alpha = interaction_alpha(confidence)
    title = f"{100*confidence:g}%"
    # Convert coefficients and their uncertainty back to mean-centered original units.
    unit = np.array([sy, sy/sx, sy/sw, sy/sx/sw, *[sy/scales[c] for c in controls]])
    params = fit.params*unit
    params[0] += means[y]
    errors = fit.bse*unit
    if (not np.isfinite(params).all() or not np.isfinite(errors).all()
            or not np.isfinite(crit*errors).all() or np.any(errors <= 0)):
        raise ValueError("标准误超出数值范围，请调整测量单位。")
    tvals = params/errors
    pvals = 2*stats.t.sf(abs(tvals), fit.df_resid)
    labels = ["截距", f"{x} (中心化)", f"{m} (中心化)", f"{x} × {m}"] + [
        f"{c} (控制变量)" for c in controls]
    coefs = pd.DataFrame({"变量": labels, "B": params, "SE": errors, "t": tvals, "p": pvals,
                          "CI下限": params-crit*errors, "CI上限": params+crit*errors, "置信水平": title})
    # Conditional slope per one raw X unit as a function of standardized W.
    b = fit.params[[1,3]]*(sy/sx)
    V = fit.cov_params()[np.ix_([1,3],[1,3])]*(sy/sx)**2
    rows = []
    for name, w in _probes(clean[m], levels):
        at = (w-means[m])/sw
        slope, se, low, high = pointwise(at, b, V, crit)
        t = float(slope/se)
        rows.append({f"{m}的水平": name, f"{m}实际值": w, "简单斜率": float(slope),
                     "SE": float(se), "t": t, "p": float(2*stats.t.sf(abs(t), fit.df_resid)),
                     "CI下限": float(low), "CI上限": float(high), "置信水平": title,
                     "X均值处预测值": float(params[0] + fit.params[2]*sy*at)})
    simple = pd.DataFrame(rows)
    simple.attrs.update(x_grid=[value for _, value in _probes(clean[x], None)],
                        x_mean=float(means[x]), confidence_level=confidence, binary=levels is not None)
    jn = None if levels else _region(clean[m], means[m], sw, b, V, crit, confidence)
    f_change = float(tvals[3]**2)
    f2 = f_change/fit.df_resid
    delta_r2 = f2 * (fit.ssr/fit.centered_tss)
    summary = pd.DataFrame([
        {"指标": "有效样本 N", "值": n}, {"指标": "R²", "值": fit.rsquared},
        {"指标": "调整R²", "值": fit.rsquared_adj}, {"指标": "F", "值": float(fit.fvalue)},
        {"指标": "p", "值": float(fit.f_pvalue)}, {"指标": "ΔR² (交互项)", "值": delta_r2},
        {"指标": "Cohen's f² (交互项)", "值": f2}])
    verdict = "显著" if pvals[3] < alpha else "未达显著"
    message = (f"{x} × {m} 交互项{verdict}（{title} 置信水平，{interaction_p_text(pvals[3], confidence)}）。"
               f"ΔR² = {group_number(delta_r2)}，Cohen's f² = {group_number(f2)}。")
    if levels:
        message += "二分类调节变量仅比较实际两组，不计算连续显著域。"
    return dict(model_summary=summary, coef_table=coefs, simple_slopes=simple, jn_result=jn,
                confidence_level=confidence, effect_size=float(fit.rsquared), effect_size_name="R²",
                interaction_b=float(params[3]), interaction_p=float(pvals[3]),
                interaction_ci=(float(params[3]-crit*errors[3]),float(params[3]+crit*errors[3])),
                r2_change=float(delta_r2), f_change=f_change, moderator_name=m,
                missing_warning=f"删除缺失行 {len(df)-n} 条，保留 {n} 条。" if n < len(df) else "",
                warning=("✅ " if pvals[3] < alpha else "⚠ ") + message)
