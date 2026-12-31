"""方差分析：单因素 / 双因素 / 重复测量"""

import logging
import pandas as pd
import numpy as np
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
    n_subjects: Optional[int] = None
    ss_subject: Optional[float] = None
    bootstrap_requested: int = 0
    bootstrap_valid: int = 0
    bootstrap_seed: int = 42
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    planned_comparisons: int = 0
    factorial_stats: list[dict] | None = None
    oneway_stats: dict | None = None
    group_order: str | list | None = None


def _eta_sq_ci(f_val, df1, df2, eta_sq, confidence=0.95):
    """
    计算eta²的置信区间（基于非中心F分布）。

    https://www.jstatsoft.org/article/view/v056i09
    """
    from .eta_interval import eta_limits

    try:
        low, high = eta_limits(f_val, df1, df2, confidence)
        if low is None or high is None:
            return ""
        return f"[{round(low, 3)}, {round(high, 3)}]"
    except (RuntimeError, ValueError, OverflowError) as exc:
        logger.debug("_eta_sq_ci: 统计回退 %s", exc)
        return ""


def _oneway_fit(df, dv, iv, confidence, *, welch):
    from .oneway_math import oneway_statistics, ordered_group_positions

    if not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("方差分析置信水平必须大于 0 且小于 1。")
    clean, _, _ = grouped_sample(df, dv, iv)
    grouped = clean.groupby(iv, observed=True, sort=True)
    if grouped.ngroups < 2:
        raise ValueError("至少需要2个有效分组进行方差分析。")
    keys, samples = zip(*((key, block[dv].to_numpy()) for key, block in grouped))
    names = tuple(map(str, keys))
    if len(set(names)) != len(names):
        raise ValueError("分组标签显示后有重复，请统一分组列的数据类型。")
    # Remember the type/order only. Generated scripts need no observed category names.
    if all(isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) for x in keys) and list(keys) == sorted(keys):
        numeric_codes = [float(key) for key in keys]
        if np.isfinite(numeric_codes).all() and len(set(numeric_codes)) == len(keys):
            order = "number"
        else:
            order = ordered_group_positions(clean[iv], keys)
    elif list(names) == sorted(names):
        order = "text"
    else:
        order = ordered_group_positions(clean[iv], keys)
    exact, rows = oneway_statistics(samples, names, welch, confidence)
    df1, df2, ssb, ssw = exact["df1"], exact["df2"], exact["ssb"], exact["ssw"]
    table = pd.DataFrame([
        {"来源": "组间", "SS": ssb, "df": df1, "MS": "" if welch else ssb / df1,
         "F": round(exact["F"], 3), "p": exact["p"]},
        {"来源": "组内", "SS": "" if welch else ssw, "df": round(df2, 2) if welch else df2,
         "MS": "" if welch else ssw / df2, "F": "", "p": ""},
        {"来源": "总计", "SS": exact["sst"], "df": exact["n"] - 1, "MS": "", "F": "", "p": ""},
    ])
    # Both p columns already use a studentized range distribution.
    post = pd.DataFrame([{
        "比较": f"{row['first']} vs {row['second']}", "均值差": row["difference"],
        "SE": row["se"], f"p ({row['method']})": row["p_adj"],
    } for row in rows]) if rows else None
    low, high = exact["eta_low"], exact["eta_high"]
    ci = "" if low is None else f"[{round(low, 3)}, {round(high, 3)}]"
    homogeneity = (
        {"passed": False, "note": "Welch ANOVA 不要求方差齐性假设"}
        if welch else levene_result(samples)
    )
    return ANOVAResult(
        test_type="one_way", table=table, effect_size=round(exact["eta2"], 4),
        effect_size_name="η²", effect_size_ci=ci, post_hoc=post,
        assumption_homogeneity=homogeneity, is_welch=welch, confidence_level=confidence,
        oneway_stats=exact, group_order=order,
    )


def one_way_anova(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """单因素被试间方差分析，按需要给出 Tukey HSD 或 Tukey–Kramer 比较。"""
    return _oneway_fit(df, dv, iv, confidence, welch=False)


def two_way_anova(
    df: pd.DataFrame,
    dv: str,
    iv1: str,
    iv2: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """双因素被试间 Type III 检验。对另一因素各水平取等权边际均值。"""
    from .eta_interval import eta_limits
    from .factorial_math import factorial_test
    from .group_sample import group_interval

    if not df.columns.is_unique or len({dv, iv1, iv2}) < 3:
        raise ValueError("因变量和两个因素应使用三个不同且列名唯一的变量。")
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        raise ValueError("置信水平必须为数值。")
    effects, pairs, cells = factorial_test(df[dv], df[iv1], df[iv2], confidence, eta_limits)
    sources = {"A": iv1, "B": iv2, "AB": f"{iv1} × {iv2}", "error": "Residual"}
    rows = []
    for item in effects:
        ci = group_interval(item["low"], item["high"]) if item.get("low") is not None else ""
        rows.append({
            "来源": sources[item["term"]], "效应": item["term"],
            "SS": item["ss"], "df": item["df"], "MS": item["ms"],
            "F": item.get("F", ""), "p": item.get("p", ""),
            "ηp²": item.get("eta", ""), "置信区间": ci,
        })
    simple = [{
        "固定水平": f"{iv2}={r['fixed']}",
        "比较": f"{r['first']} vs {r['second']}",
        "均值差": r["diff"], "t": r["t"], "df": r["df"],
        "p": r["p"], "p (Holm)": r["holm"],
    } for r in pairs]
    complete = [cell for cell in cells if len(cell) >= 2]
    homogeneity = levene_result(complete) if len(complete) >= 2 else None
    return ANOVAResult(
        test_type="two_way",
        factorial_stats=effects,
        table=pd.DataFrame(rows),
        effect_size=effects[0]["eta"],
        effect_size_name="η²p (偏eta²)",
        effect_size_ci=rows[0]["置信区间"],
        confidence_level=confidence,
        assumption_homogeneity=homogeneity,
        simple_effects=pd.DataFrame(simple) if simple else None,
    )


def repeated_measures_anova(
    df: pd.DataFrame,
    dv_cols: List[str],
    subject_col: str = None,
    bootstrap_ci: bool = False,
    n_boot: int = 5000,
    confidence: float = .95,
    seed: int = 42,
) -> ANOVAResult:
    """单因素被试内设计。每行一人，按被试整行重抽估计广义 η² 的百分位区间。"""
    from .group_sample import finite_measurement, group_interval, missing_group_mask
    from .within_subject import within_test

    cols = list(dv_cols)
    if (not df.columns.is_unique or len(cols) < 2 or len(set(cols)) != len(cols)
            or not set(cols).issubset(df.columns)):
        raise ValueError("请选择至少两个不同且存在的测量列。")
    if subject_col is not None:
        if subject_col not in df or subject_col in cols:
            raise ValueError("请选择独立的被试编号列。")
        ids = df[subject_col]
        if missing_group_mask(ids).any() or ids.duplicated().any():
            raise ValueError("被试编号缺失或重复。宽表中每名被试只能占一行。")
    wide = df[cols].apply(finite_measurement).dropna()
    if len(wide) < 2:
        raise ValueError("至少需要两名具有完整测量的被试。")
    draws = n_boot if bootstrap_ci else 0
    t = within_test(wide.to_numpy(), level=confidence, repeats=draws, seed=seed)
    table = pd.DataFrame([
        {"来源": "时间（重复测量）", "SS": t["ss"], "df": t["df1"], "MS": t["ss"]/t["df1"],
         "F": t["f"], "p": t["p"], "η²p": t["eta_p"], "η²G": t["eta_g"]},
        {"来源": "误差", "SS": t["ss_error"], "df": t["df2"], "MS": t["ss_error"]/t["df2"],
         "F": "", "p": "", "η²p": "", "η²G": ""},
    ])
    sph = t["sphericity"]
    assumption = corrections = interval = None
    if sph and sph["passed"] is not None:
        assumption = dict(passed=sph["passed"], statistic=sph["W"], p_value=sph["p"])
    if t["adjusted"]:
        corrections = pd.DataFrame([
            {"校正方法": label, "ε": sph["eps_"+key],
             "校正df1": t["df1"]*sph["eps_"+key], "校正df2": t["df2"]*sph["eps_"+key],
             "校正p": sph["p_"+key]}
            for key, label in (("gg", "Greenhouse-Geisser"), ("hf", "Huynh-Feldt"))
        ])
    if t["lower"] is not None:
        interval = group_interval(t["lower"], t["upper"])
    return ANOVAResult(
        test_type="repeated", table=table, effect_size=t["eta_g"], effect_size_name="η²G (广义eta²)",
        effect_size_ci=interval, confidence_level=float(confidence), assumption_sphericity=assumption,
        corrected_table=corrections, sphericity=sph, n_subjects=t["n"],
        bootstrap_requested=int(draws), bootstrap_valid=t["valid"], bootstrap_seed=int(seed),
        ci_lower=t["lower"], ci_upper=t["upper"], ss_subject=t["ss_subject"],
    )


def repeated_inference(result):
    """报告只使用同一套自由度与 p 值。原始值保留在未校正的方差分析表中。"""
    effect, error = result.table.iloc[0], result.table.iloc[1]
    if result.corrected_table is not None and not result.corrected_table.empty:
        row = result.corrected_table.iloc[0]
        return row["校正df1"], row["校正df2"], float(row["校正p"])
    return effect["df"], error["df"], float(effect["p"])


def repeated_report(result, english=False):
    from .group_sample import group_number, group_p_text

    df1, df2, p = repeated_inference(result)
    effect = result.table.iloc[0]
    prefix = ""
    sph = result.sphericity
    if result.corrected_table is not None and sph:
        if sph["passed"] is None:
            prefix = "Sphericity could not be tested. " if english else "无法检验球形性。"
        prefix += f"Greenhouse-Geisser (ε = {sph['eps_gg']:.4f}) " if english else (
            f"采用 Greenhouse-Geisser 校正（ε = {sph['eps_gg']:.4f}）。")
    if english:
        headline = "The within-subject effect was " + ("significant" if p < .05 else "not significant")
    else:
        headline = "重复测量方差分析显示，时间或条件的主效应" + ("显著" if p < .05 else "不显著")
    text = (f"{prefix}{headline} (N = {result.n_subjects}), "
            f"F({df1:.6g}, {df2:.6g}) = {group_number(effect['F'])}, {group_p_text(p, 4)}, "
            f"ηp² = {group_number(effect['η²p'])}, ηG² = {group_number(result.effect_size)}")
    if result.effect_size_ci:
        text += f", {100*result.confidence_level:.10g}% CI {result.effect_size_ci}"
    if result.bootstrap_requested:
        method = "subject-level percentile bootstrap" if english else "整行重抽百分位法"
        text += f" ({method}, {result.bootstrap_valid}/{result.bootstrap_requested})"
    return text + ("." if english else "。")


def welch_anova(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    confidence: float = 0.95,
) -> ANOVAResult:
    """Welch 单因素方差分析，按需要给出 Games–Howell 比较。"""
    return _oneway_fit(df, dv, iv, confidence, welch=True)


def mixed_anova(df: pd.DataFrame, dv, within: Optional[str], subject: Optional[str],
                between: str, confidence: float = .95, *, n_boot: int = 0, seed: int = 42) -> ANOVAResult:
    """一个组间和一个组内因素。长表传测量名、时点和编号，宽表传测量列列表。"""
    from .group_sample import group_interval
    from .mixed_sample import mixed_records, subject_matrix
    from .mixed_design import mixed_test

    measures = list(dv) if isinstance(dv, (list, tuple)) else [dv]
    frame, _ = mixed_records(df, measures, between, within, subject, "pairwise")
    x, group, names, times = subject_matrix(frame, measures, between, within, subject)
    main, pairs, sph = mixed_test(x, group, confidence, n_boot, seed)
    table = []
    sources = [between, within or "测量条件", "Interaction"]
    for i, row in enumerate(main.itertuples(index=False)):
        interval = group_interval(row.lower, row.upper) if np.isfinite(row.lower) else ""
        table.append({
            "来源": sources[i], "效应": ["组间", "组内", "交互"][i],
            "SS": row.ss, "误差SS": row.ss_error, "df1": row.df1, "df2": row.df2,
            "MS": row.ms, "F": row.f, "p": row.p, "ηp²": row.eta,
            "ε": row.eps_gg, "p (GG校正)": row.p_gg, "p (HF校正)": row.p_hf,
            "校正": "Greenhouse-Geisser" if row.adjusted else "无",
            "报告df1": row.report_df1, "报告df2": row.report_df2, "报告p": row.report_p,
            "置信区间": interval, "区间下限": row.lower, "区间上限": row.upper,
            "有效重抽": row.valid,
        })
    table = pd.DataFrame(table)
    assumption = corrected = post = None
    if sph and sph["passed"] is not None:
        assumption = dict(passed=sph["passed"], statistic=sph["W"], p_value=sph["p"])
    if main.iloc[2]["adjusted"]:
        corrected = table.iloc[1:][["来源", "效应", "校正", "ε", "报告df1", "报告df2", "F", "报告p"]].copy()
    if not pairs.empty:
        post = pd.DataFrame([{
            "测量条件": str(times[p.wave-1]), "组1": str(names[p.first-1]), "组2": str(names[p.second-1]),
            "均值差": p.diff, "T": p.t, "df": p.df, "p": p.p, "p (校正)": p.bonf, "Cohen's d": p.d,
        } for p in pairs.itertuples(index=False)])
    interaction = table.iloc[2]
    return ANOVAResult(
        test_type="mixed", table=table, effect_size=float(interaction["ηp²"]),
        effect_size_name="ηp²", effect_size_ci=interaction["置信区间"] or None,
        confidence_level=float(confidence), post_hoc=post, simple_effects=post,
        corrected_table=corrected, assumption_sphericity=assumption, sphericity=sph,
        n_subjects=len(x), bootstrap_requested=int(n_boot),
        bootstrap_valid=int(interaction["有效重抽"]), bootstrap_seed=int(seed),
        ci_lower=float(interaction["区间下限"]) if interaction["置信区间"] else None,
        ci_upper=float(interaction["区间上限"]) if interaction["置信区间"] else None,
        planned_comparisons=len(times)*len(names)*(len(names)-1)//2 if interaction["报告p"] < .05 else 0,
    )


def mixed_report(result, english=False):
    from .group_sample import group_number, group_p_text

    info = (f"Mixed-design ANOVA (Type II, N = {result.n_subjects})." if english else
            f"混合设计方差分析（Type II，{result.n_subjects} 名被试）。")
    if result.corrected_table is not None:
        if result.sphericity["passed"] is None:
            info += " Sphericity could not be tested." if english else "无法检验球形性。"
        eps = result.sphericity["eps_gg"]
        info += (f" Within and interaction tests use Greenhouse-Geisser (ε = {eps:.4f})." if english else
                 f"组内与交互检验使用 Greenhouse-Geisser 校正（ε = {eps:.4f}）。")
    parts = [info]
    for i, r in result.table.iterrows():
        if english:
            label = ("Between groups", "Within subjects", "Interaction")[i]
            outcome = "significant" if r["报告p"] < .05 else "not significant"
            line = f"{label} was {outcome}"
        else:
            outcome = "显著" if r["报告p"] < .05 else "不显著"
            line = f"{r['效应']}效应{outcome}"
        line += (f", F({r['报告df1']:.6g}, {r['报告df2']:.6g}) = {group_number(r['F'])}, "
                 f"{group_p_text(r['报告p'], 4)}, ηp² = {group_number(r['ηp²'])}")
        if r["置信区间"]:
            line += f", {100*result.confidence_level:.10g}% CI {r['置信区间']}"
        parts.append(line + ("." if english else "。"))
    if result.bootstrap_requested:
        parts.append("Intervals use the stratified participant bootstrap." if english else "区间按组分层，以被试为单位重抽，采用百分位法。")
    if result.planned_comparisons:
        n = 0 if result.post_hoc is None else len(result.post_hoc)
        count = f"{n}/{result.planned_comparisons}"
        parts.append(f"Estimable Welch comparisons with Bonferroni correction ({count})." if english else
                     f"交互作用显著，按时点做组间 Welch 比较，按全部计划比较作 Bonferroni 校正，可估计 {count} 项。")
    return (" " if english else "").join(parts)
