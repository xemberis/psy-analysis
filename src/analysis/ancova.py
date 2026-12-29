"""Common-slope ANCOVA. Work in the within-group subspace, without a dense dummy matrix."""
import numpy as np
import pandas as pd
from scipy import stats

from .descriptive import grouped_descriptive
from .group_sample import finite_measurement, missing_group_mask
from .slope_inference import critical_t


def ancova_sample(df, dv, iv, covs):
    names = [dv, iv, *covs]
    if not covs or len(set(names)) != len(names):
        raise ValueError("请指定至少一列协变量，各分析角色不能重复。")
    if any(name not in df or not isinstance(df[name], pd.Series) for name in names):
        raise ValueError("分析变量不存在或列名不唯一。")
    clean = df.loc[~missing_group_mask(df[iv]), names].copy()
    for name in [dv, *covs]:
        clean[name] = finite_measurement(clean[name])
    clean = clean.dropna()
    codes, labels = pd.factorize(clean[iv], sort=False)
    labels = [str(x) for x in labels]
    if len(labels) < 2 or len(clean) <= len(labels) + len(covs):
        raise ValueError("请检查有效组数和样本量，需要至少两组且残差自由度为正。")
    if len(set(labels)) != len(labels):
        raise ValueError("不同组别显示为同一标签，请统一分组列的类型。")
    clean[iv] = pd.Categorical.from_codes(codes, categories=labels, ordered=True)
    return clean, codes, labels


def fit_ancova(df, dv, iv, covs, confidence):
    covs = list(covs or [])
    clean, codes, labels = ancova_sample(df, dv, iv, covs)
    n, k = len(clean), len(labels)
    df_error = n - k - len(covs)
    critical = critical_t(confidence, df_error)
    counts = np.bincount(codes)

    # Shift before averaging to avoid subtracting two large, nearly equal means.
    values = clean[[dv, *covs]].to_numpy(dtype=float)
    origin = values[0]
    shifted = values - origin
    mean = shifted.mean(axis=0)
    centered = shifted - mean
    scales = np.max(np.abs(centered), axis=0)
    if not np.isfinite(scales).all() or np.any(scales == 0):
        raise ValueError("因变量或协变量恒定，或数值尺度超出计算范围。")
    z = centered / scales
    by_group = np.zeros((k, z.shape[1]))
    np.add.at(by_group, codes, z)
    by_group /= counts[:, None]
    within = z - by_group[codes]
    x, y = within[:, 1:], within[:, 0]
    tol = np.finfo(float).eps * max(z.shape) * np.linalg.norm(z[:, 1:], ord=2)
    if np.linalg.matrix_rank(x, tol=tol) < len(covs):
        raise ValueError("组内协变量缺少独立变化，无法区分协变量和组别效应。")
    q, r = np.linalg.qr(x, mode="reduced")
    slopes = np.linalg.solve(r, q.T @ y)
    residual = y - q @ (q.T @ y)
    if np.linalg.norm(residual) <= np.finfo(float).eps * n * np.linalg.norm(z[:, 0]):
        raise ValueError("残差为零或小到无法可靠检验，请检查完全拟合。")
    sse = residual @ residual
    mse = sse / df_error
    # All groups are evaluated at the same pooled covariate means.
    offsets = by_group[:, 0] - by_group[:, 1:] @ slopes
    adjusted = origin[0] + (mean[0] + offsets * scales[0])
    raw = origin[0] + (mean[0] + by_group[:, 0] * scales[0])
    inv_r = np.linalg.solve(r, np.eye(len(covs)))
    leverage = 1 / counts + ((by_group[:, 1:] @ inv_r)**2).sum(axis=1)
    se = np.sqrt(mse * leverage) * scales[0]
    low, high = adjusted - critical * se, adjusted + critical * se

    # Partial group sum of squares without subtracting nearly equal residual sums.
    base = np.column_stack((np.ones(n), z[:, 1:]))
    basis, _ = np.linalg.qr(base, mode="reduced")
    group_fit = offsets[codes]
    delta = group_fit - basis @ (basis.T @ group_fit)
    group_ss = delta @ delta
    if np.linalg.norm(delta) <= np.finfo(float).eps * n * np.linalg.norm(z[:, 0]):
        group_ss = 0.
    eta = group_ss / (group_ss + sse)
    unit = scales[0] ** 2
    if not (0 < unit < np.inf and 0 < sse * unit < np.inf and np.isfinite([low, high, raw]).all()):
        raise ValueError("计算结果超出数值范围，请调整测量单位。")

    def row(label, ss, degrees, *, error=False):
        f = None if error else float(ss / degrees / mse)
        prob = None if error else float(stats.f.sf(f, degrees, df_error))
        if not np.isfinite(ss * unit) or (not error and not np.isfinite([f, prob]).all()):
            raise ValueError("无法可靠估计检验统计量，请检查测量单位。")
        return {"来源": label, "平方和(SS)": ss * unit, "df": degrees,
                "均方(MS)": ss * unit / degrees, "F": f, "p": prob}

    effect = row(f"组别（{iv}）", group_ss, k-1)
    table = [effect]
    for j, name in enumerate(covs):
        table.append(row(f"协变量（{name}）", slopes[j]**2 / (inv_r[j] @ inv_r[j]), 1))
    table.append(row("Residual", sse, df_error, error=True))
    means = pd.DataFrame({"组别": labels, "N": counts, "原始均值": raw, "调整后均值": adjusted,
                          "SE": se, "CI下限": low, "CI上限": high, "置信水平": f"{100*confidence:g}%"})
    bounds = clean.groupby(iv, observed=True)[covs]
    at = pd.Series(origin[1:] + mean[1:], index=covs)
    outside = (bounds.min() > at) | (bounds.max() < at)
    extrapolation = ("部分组的协变量范围未覆盖全样本均值，调整均值涉及外推。"
                     if outside.to_numpy().any() else "")
    return dict(model_summary=pd.DataFrame(table), coef_table=means,
                n_used=n, descriptive=grouped_descriptive(clean, dv, iv), covariate_means=at.to_dict(),
                df_between=k-1, df_within=df_error, f_statistic=effect["F"], p_value=effect["p"],
                effect_size=float(eta), effect_size_name="η²p (偏eta²)", confidence_level=confidence,
                missing_warning=f"模型排除无效或缺失记录 {len(df)-n} 条，保留 {n} 条。" if n < len(df) else "",
                warning=extrapolation)
