"""Shared reporting for estimated CFA and latent structural paths."""
from numbers import Real

import pandas as pd

from src.analysis.cfa import CFAResult
from src.analysis.group_sample import group_interval, group_number, group_p_text
from src.analysis.sem import SEMResult


def latent_summary(r):
    if getattr(r, "is_fallback", False):
        return r.fallback_note
    verdict = getattr(r, "fit_summary_zh", "") or getattr(r, "fit_summary", "")
    if not r.fit_indices:
        return verdict or "未取得可用的拟合结果。"
    kind = "结构方程模型" if isinstance(r, SEMResult) else "验证性因子分析"
    f = r.fit_indices
    parts = [f"{kind}（N = {r.n_obs}）"]
    if f.get("DoF", 0) > 0:
        if "chi2" in f:
            test = f"χ²({f['DoF']}) = {group_number(f['chi2'])}"
            if "chi2 p-value" in f:
                test += ", " + group_p_text(f["chi2 p-value"])
            parts.append(test)
        parts.extend(f"{k} = {group_number(f[k])}" for k in ("CFI", "TLI", "RMSEA", "SRMR") if k in f)
        if "RMSEA 90% CI (LB)" in f and "RMSEA 90% CI (UB)" in f:
            parts.append("RMSEA 90% CI " + group_interval(f["RMSEA 90% CI (LB)"], f["RMSEA 90% CI (UB)"]))
    answer = "，".join(parts) + "。" + verdict
    if isinstance(r, CFAResult):
        return answer
    if r.path_coefficients is not None:
        paths = []
        for _, row in r.path_coefficients.iterrows():
            paths.append(f"{row['自变量']} → {row['因变量']}，B = {group_number(row['B'])}，"
                         f"β = {group_number(row['β'])}，{group_p_text(row['p'])}")
        answer += "路径系数为 " + "。".join(paths) + "。"
    if r.indirect_effects is not None:
        for _, row in r.indirect_effects.iterrows():
            path = row["路径"]
            answer += (f"{path} 的间接效应为 {group_number(row['间接效应 (a×b)'])}，"
                       f"标准化间接效应为 {group_number(row['标准化间接效应 (β)'])}。")
            if isinstance(row["CI下限"], Real):
                answer += (f"非标准化效应的 {100*r.confidence:g}% Bootstrap 百分位区间为 "
                           f"{group_interval(row['CI下限'], row['CI上限'])}，"
                           f"有效重抽 {r.bootstrap_counts.get(path, 0)}/{r.n_bootstrap} 次。")
            else:
                answer += "未取得可用的间接效应区间。"
    return answer


def latent_tables(r):
    if not r.fit_indices or getattr(r, "is_fallback", False):
        return {}
    f = r.fit_indices
    table = {"样本量": r.n_obs, "df": f["DoF"]}
    if f["DoF"] > 0:
        table.update({"χ²": f.get("chi2"), "p": f.get("chi2 p-value")})
        table.update({k: v for k, v in f.items() if k not in ("DoF", "chi2", "chi2 p-value")})
    table["说明"] = getattr(r, "fit_summary_zh", "") or getattr(r, "fit_summary", "")
    tables = {"模型拟合": pd.DataFrame([table]), "因子载荷": r.loadings}
    if isinstance(r, CFAResult):
        tables["因子协方差"] = r.factor_cov
    else:
        tables["结构路径"] = r.path_coefficients
        if r.r_squared:
            tables["解释率"] = pd.DataFrame(list(r.r_squared.items()), columns=["内生潜变量", "R²"])
        if r.indirect_effects is not None:
            effects = r.indirect_effects.copy()
            effects["非标准化效应区间"] = f"{100*r.confidence:g}% 百分位法" if r.n_bootstrap else "未启用"
            effects["有效重抽"] = effects["路径"].map(r.bootstrap_counts)
            effects["计划重抽"] = r.n_bootstrap
            effects["随机种子"] = r.bootstrap_seed
            tables["间接效应"] = effects
    return {name: frame for name, frame in tables.items()
            if isinstance(frame, pd.DataFrame) and not frame.empty}
