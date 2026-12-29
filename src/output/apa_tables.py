"""APA 表格生成器 v5.2。

将统计结果格式化为 APA 第7版标准表格。
支持描述统计、相关矩阵、t 检验、ANOVA、回归、信度、EFA。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import pandas as pd

from src.analysis.group_sample import group_p_text, group_number, group_interval
from src.output.mediation_summary import interval_info


@dataclass
class APATable:
    table_id: str
    method_id: str
    title: str
    note: str
    columns: list[str]
    rows: list[dict]
    apa_number: Optional[int] = None
    source_result_card_id: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def _group_p(p: float) -> str:
    return group_p_text(p).removeprefix("p ").removeprefix("= ").lstrip("0")


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}".lstrip("0")


def _fmt_num(val, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    return f"{val:.{decimals}f}"


def descriptive_stats_table(
    df: pd.DataFrame,
    variables: list[str],
    group_var: Optional[str] = None,
    table_id: str = "desc",
) -> APATable:
    """生成描述统计表（M, SD, N, Range）。"""
    rows = []

    if group_var and group_var in df.columns:
        groups = df[group_var].dropna().unique()
        for var in variables:
            for g in sorted(groups):
                subset = pd.to_numeric(df[df[group_var] == g][var], errors="coerce").dropna()
                rows.append({
                    "变量": var,
                    "组别": str(g),
                    "N": int(len(subset)),
                    "M": _fmt_num(subset.mean()),
                    "SD": _fmt_num(subset.std()),
                    "Min": _fmt_num(subset.min()),
                    "Max": _fmt_num(subset.max()),
                })
        columns = ["变量", "组别", "N", "M", "SD", "Min", "Max"]
    else:
        for var in variables:
            series = pd.to_numeric(df[var], errors="coerce").dropna()
            rows.append({
                "变量": var,
                "N": int(len(series)),
                "M": _fmt_num(series.mean()),
                "SD": _fmt_num(series.std()),
                "Min": _fmt_num(series.min()),
                "Max": _fmt_num(series.max()),
            })
        columns = ["变量", "N", "M", "SD", "Min", "Max"]

    return APATable(
        table_id=table_id,
        method_id="descriptive",
        title="Descriptive Statistics",
        note="M = mean; SD = standard deviation.",
        columns=columns,
        rows=rows,
    )


def correlation_matrix_table(
    df: Optional[pd.DataFrame],
    variables: list[str],
    table_id: str = "corr",
    *,
    result=None,
    method: str = "pearson_corr",
) -> APATable:
    """复用分析的逐对样本和校正标记，避免把秩相关或偏相关重算为 Pearson。"""
    from src.analysis.correlation import correlation_matrix, partial_correlation, point_biserial_corr
    from src.analysis.group_sample import finite_measurement

    summary = None
    if result is None:
        if df is None:
            raise ValueError("相关表需要分析结果或原始数据。")
        if method == "point_biserial":
            result = point_biserial_corr(df, *variables)
        else:
            summary = df[variables].apply(finite_measurement).dropna()
            if method in ("partial_corr", "partial_correlation"):
                result = partial_correlation(summary, variables)
            else:
                kind = "spearman" if method in ("spearman_corr", "spearman_correlation") else "pearson"
                result = correlation_matrix(summary, variables, kind)
    variables = list(result.corr_matrix.columns)
    rows, counts = [], set()
    for i, var in enumerate(variables):
        row = {"变量": f"{i+1}. {var}"}
        for j in range(len(variables)):
            if j < i:
                value = result.corr_matrix.iat[i, j]
                counts.add(int(result.n_matrix.iat[i, j]))
                cell = f"{value:.2f}{result.sig_mask.iat[i,j]}" if np.isfinite(value) else "—"
            else:
                cell = "—" if j == i else ""
            row[str(j+1)] = cell
        if summary is not None:
            row["M"] = _fmt_num(summary[var].mean())
            row["SD"] = _fmt_num(summary[var].std())
        rows.append(row)
    columns = ["变量"] + [str(k + 1) for k in range(len(variables))]
    if summary is not None:
        columns.extend(["M", "SD"])
    n_text = "–".join(str(v) for v in sorted({min(counts),max(counts)})) if counts else "—"
    basis = "Holm-adjusted" if result.uses_holm else "unadjusted"
    note = f"N = {n_text}. Stars use {basis} p values. *p < .05. **p < .01. ***p < .001."
    if result.test_type.startswith("partial_"):
        note += " Each pair controls for all other listed variables."
    if result.coding_label:
        note += " " + result.coding_label
    return APATable(table_id=table_id, method_id="correlation",
                    title=result.method_label("en") + " matrix", note=note,
                    columns=columns, rows=rows)


def ttest_result_table(
    result,
    table_id: str = "ttest",
) -> APATable:
    """从 t 检验结果生成 APA 表格。"""
    rows = []
    effect = getattr(result, "effect_size_name", None) or "Cohen's d"
    test_type = getattr(result, "test_type", "independent")
    title = {
        "paired": "Paired Samples t-test Results",
        "one_sample": "One-Sample t-test Results",
    }.get(test_type, "Independent Samples t-test Results")
    label = getattr(result, "confidence_label", "95%")
    interval = f"均值差 {label} CI"

    if hasattr(result, "group_stats") and result.group_stats is not None:
        for _, row in result.group_stats.iterrows():
            n = row.get("N", row.get("n"))
            sd = row.get("标准差", row.get("SD", row.get("Std")))
            rows.append({
                "组别": str(row.iloc[0]),
                "N": "-" if pd.isna(n) or n == "-" else int(n),
                "M": group_number(row.get("均值", row.get("M", row.get("Mean"))), 2),
                "SD": group_number(sd, 2),
            })

    stat_row = {
        "t": _fmt_num(result.t_statistic if hasattr(result, "t_statistic") else result.statistic, 3),
        "df": f"{result.df:g}" if hasattr(result, "df") else "-",
        "p": _group_p(result.p_value),
        effect: _fmt_num(result.effect_size, 2),
        interval: group_interval(getattr(result, "ci_lower", None), getattr(result, "ci_upper", None)),
    }
    rows.append(stat_row)

    columns = ["组别", "N", "M", "SD", "t", "df", "p", effect, interval]

    return APATable(
        table_id=table_id,
        method_id="ttest",
        title=title,
        note=("Welch 校正，合并标准差的 d 仅报告点估计。" if getattr(result, "is_welch", False) else "")
             + (f"均值差按 {result.comparison} 计算。" if getattr(result, "comparison", "") else ""),
        columns=columns,
        rows=rows,
    )


def anova_result_table(
    result,
    table_id: str = "anova",
) -> APATable:
    """从方差分析结果生成 APA 表格。"""
    if getattr(result, "test_type", "") == "mixed" and getattr(result, "n_subjects", None):
        rows = []
        for _, r in result.table.iterrows():
            row = {"来源": r["来源"], "效应": r["效应"], "df1": f"{r['报告df1']:.8g}",
                   "df2": f"{r['报告df2']:.8g}", "F": group_number(r["F"]),
                   "p": group_p_text(r["报告p"], 4).removeprefix("p ").removeprefix("= "),
                   "ηp²": group_number(r["ηp²"]), "校正": r["校正"]}
            if result.bootstrap_requested:
                row[f"{100*result.confidence_level:.10g}% CI"] = r["置信区间"] or "-"
                row["有效重抽"] = str(r["有效重抽"])
            rows.append(row)
        note = f"Type II 平方和，{result.n_subjects} 名被试。"
        if result.corrected_table is not None:
            if result.sphericity["passed"] is None:
                note += "无法检验球形性。"
            note += f"组内和交互的自由度及 p 已校正（ε = {result.sphericity['eps_gg']:.6g}）。"
        if result.bootstrap_requested:
            note += f"按组分层重抽被试 {result.bootstrap_requested} 次，采用百分位法，种子 {result.bootstrap_seed}。"
        return APATable(table_id=table_id, method_id="mixed", title="Mixed-Design ANOVA Results",
                        note=note, columns=list(rows[0]), rows=rows)
    if getattr(result, "test_type", "") == "repeated" and getattr(result, "n_subjects", None):
        from src.analysis.anova import repeated_inference

        v1, v2, p = repeated_inference(result)
        effect = result.table.iloc[0]
        row = {"来源": effect["来源"], "N": str(result.n_subjects), "df1": f"{v1:.8g}",
               "df2": f"{v2:.8g}", "F": group_number(effect["F"]),
               "p": group_p_text(p, 4).removeprefix("p ").removeprefix("= "),
               "ηp²": group_number(effect["η²p"]), "ηG²": group_number(result.effect_size)}
        note = "ηp² 为偏 eta 平方，ηG² 为广义 eta 平方。"
        if result.corrected_table is not None:
            if result.sphericity["passed"] is None:
                note += "无法检验球形性。"
            note += f"自由度和 p 经 Greenhouse-Geisser 校正（ε = {result.sphericity['eps_gg']:.5g}）。"
        if result.effect_size_ci:
            row[f"ηG² {100*result.confidence_level:.10g}% CI"] = result.effect_size_ci
        if result.bootstrap_requested:
            note += (f"按被试整行重抽，采用百分位法，有效 {result.bootstrap_valid}/"
                     f"{result.bootstrap_requested} 次，随机种子 {result.bootstrap_seed}。")
        return APATable(table_id=table_id, method_id="repeated", title="Repeated-Measures ANOVA Results",
                        note=note, columns=list(row), rows=[row])
    rows = []

    table = result.table
    one_way = getattr(result, "test_type", "") == "one_way"
    two_way = getattr(result, "test_type", "") == "two_way"
    ci_column = f"{100*getattr(result, 'confidence_level', .95):.10g}% CI"
    welch = getattr(result, "is_welch", False)
    if table is not None:
        source_col = "来源" if "来源" in table.columns else table.columns[0]
        for _, row in table.iterrows():
            apa_row = {"来源": str(row[source_col])}
            for col in ["SS", "df", "df1", "df2", "MS", "F", "p", "ηp²", "η²"]:
                if col in row.index:
                    val = row[col]
                    if val == "-" or val == "" or (isinstance(val, float) and np.isnan(val)):
                        apa_row[col] = "-"
                    elif (one_way or two_way) and col in ("SS", "MS"):
                        apa_row[col] = group_number(float(val))
                    elif col == "p":
                        apa_row[col] = _group_p(float(val)) if one_way or two_way else _fmt_p(float(val))
                    elif col in ("df", "df1", "df2"):
                        apa_row[col] = f"{float(val):g}" if welch else str(int(float(val)))
                    else:
                        apa_row[col] = _fmt_num(float(val), 3)
            if two_way and "置信区间" in row.index:
                apa_row[ci_column] = row["置信区间"] or "-"
            rows.append(apa_row)

    columns = [c for c in ["来源", "SS", "df", "df1", "df2", "MS", "F", "p", "ηp²", "η²", ci_column]
               if any(c in r for r in rows)]

    test_type = result.test_type if hasattr(result, "test_type") else "anova"
    title_map = {
        "one_way": "One-Way ANOVA Results",
        "two_way": "Two-Way ANOVA Results",
        "mixed": "Mixed-Design ANOVA Results",
        "repeated": "Repeated-Measures ANOVA Results",
    }

    return APATable(
        table_id=table_id,
        method_id=test_type,
        title=("Welch " if welch else "") + title_map.get(test_type, "ANOVA Results"),
        note=(f"η² = {result.effect_size:.4f}." if one_way else
              "Type III sums of squares. ηp² = partial eta-squared. CI from noncentral F." if two_way else
              "ηp² = partial eta-squared. Interpretation: small (.01), medium (.06), large (.14)."),
        columns=columns,
        rows=rows,
    )


def regression_result_table(
    result,
    table_id: str = "reg",
) -> APATable:
    """从回归结果生成 APA 表格。"""
    rows = []

    if hasattr(result, "coef_table") and result.coef_table is not None:
        for _, row in result.coef_table.iterrows():
            apa_row = {}
            for col in row.index:
                val = row[col]
                if col == "变量":
                    apa_row[col] = str(val)
                elif pd.isna(val):
                    apa_row[col] = "-"
                elif col == "p":
                    p = float(val)
                    apa_row[col] = f"{p:.5g}".lstrip("0") if 0 < abs(p - .05) < .0005 else _fmt_p(p)
                elif 0 < abs(float(val)) < .0005 or abs(float(val)) >= 1e6:
                    apa_row[col] = f"{float(val):.4g}"
                else:
                    apa_row[col] = _fmt_num(float(val), 3)
            rows.append(apa_row)

    columns = list(result.coef_table.columns) if hasattr(result, "coef_table") and result.coef_table is not None else []

    test_type = result.test_type if hasattr(result, "test_type") else "regression"
    title_map = {
        "multiple": "Multiple Regression Results",
        "hierarchical": "Hierarchical Regression Results",
    }
    note_parts = []
    if hasattr(result, "r_squared"):
        note_parts.append(f"R² = {_fmt_num(result.r_squared, 4)}")
    if hasattr(result, "adj_r_squared"):
        note_parts.append(f"Adjusted R² = {_fmt_num(result.adj_r_squared, 4)}")

    return APATable(
        table_id=table_id,
        method_id=test_type,
        title=title_map.get(test_type, "Regression Results"),
        note="; ".join(note_parts) + "." if note_parts else "",
        columns=columns,
        rows=rows,
    )


def reliability_table(
    result,
    table_id: str = "rel",
) -> APATable:
    """从信度结果生成 APA 表格。"""
    is_alpha = result.test_type == "cronbach_alpha"
    label = f"{getattr(result, 'confidence_label', '95%')} CI"
    estimable = getattr(result, "is_estimable", True)
    has_ci = estimable and getattr(result, "has_interval", None)
    if has_ci is None:
        has_ci = result.ci_lower is not None and result.ci_upper is not None and result.ci_lower < result.ci_upper
    fmt = group_number
    if result.test_type in ("test_retest", "split_half", "cronbach_alpha", "mcdonald_omega"):
        from src.analysis.reliability import retest_text

        fmt = retest_text
    method_label = getattr(result, "metric_label", result.test_type.replace("_", " ").title())
    if is_alpha:
        note = f"{label} 采用 Feldt 法。删除题项后的 α 使用同一批完整作答，- 表示无法估计。"
    elif has_ci:
        method = getattr(result, "ci_method", "").strip() or "bootstrap"
        note = f"{label} 采用 {method}。"
    else:
        note = "未估计置信区间。"
    if getattr(result, "agreement_design", ""):
        note += f" {result.agreement_design}。"
        if result.kappa_weights and result.category_order:
            note += "类别顺序按 " + " → ".join(map(str, result.category_order)) + "。"
    if getattr(result, "bootstrap_requested", 0):
        note += f"有效重抽 {result.bootstrap_valid}/{result.bootstrap_requested} 次，随机种子 {result.bootstrap_seed}。"
    rows = [{
        "指标": method_label,
        "值": fmt(result.estimate if result.test_type in ("test_retest", "split_half", "cronbach_alpha", "mcdonald_omega") else
                 result.alpha if hasattr(result, "alpha") else result.omega_value, 3) if estimable else "-",
        label: "-" if not has_ci else f"[{fmt(result.ci_lower, 3)}, {fmt(result.ci_upper, 3)}]",
        "题目数": str(result.n_items),
        "样本量": str(result.n_cases),
    }]

    if hasattr(result, "item_stats") and result.item_stats is not None:
        for _, item_row in result.item_stats.iterrows():
            rows.append({
                "指标": f"  删除 {item_row.get('题目', item_row.iloc[0])}",
                "值": fmt(item_row.get("删除后α", item_row.get("alpha_if_deleted", None if is_alpha else 0)), 3),
                label: "",
                "题目数": "",
                "样本量": "",
            })

    columns = ["指标", "值", label, "题目数", "样本量"]
    if result.test_type in ("cohens_kappa", "fleiss_kappa", "icc"):
        columns[3] = "评分者数"
        for row in rows:
            row["评分者数"] = row.pop("题目数")
    if result.test_type == "fleiss_kappa":
        columns.remove(label)
        for row in rows:
            row.pop(label, None)
    return APATable(
        table_id=table_id,
        method_id=result.test_type,
        title="Reliability Analysis Results",
        note=note,
        columns=columns,
        rows=rows,
    )


def table_to_dataframe(table: APATable) -> pd.DataFrame:
    """将 APATable 转换为 DataFrame（用于 Word/CSV 导出）。"""
    return pd.DataFrame(table.rows)


def table_to_markdown(table: APATable) -> str:
    """将 APATable 转换为 Markdown 格式。"""
    lines = []
    if table.apa_number:
        lines.append(f"**Table {table.apa_number}**")
    lines.append(f"*{table.title}*")
    lines.append("")

    df = pd.DataFrame(table.rows)
    if df.empty:
        return "\n".join(lines) + "\n(No data)\n"

    cols = [c for c in table.columns if c in df.columns]
    if not cols:
        cols = list(df.columns)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines.append(header)
    lines.append(sep)

    for _, row in df.iterrows():
        vals = [str(row.get(c, "")) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")

    lines.append("")
    lines.append(f"*Note.* {table.note}")
    return "\n".join(lines)


def table_to_csv(table: APATable) -> str:
    """将 APATable 转换为 CSV 字符串。"""
    df = pd.DataFrame(table.rows)
    return df.to_csv(index=False)


def factor_loading_table(
    loadings,
    item_labels: list[str],
    factor_labels: list[str],
    rotation: str = "varimax",
    table_id: str = "efa",
) -> APATable:
    """生成因子载荷表（EFA）。

    载荷 >= 0.40 在数值后标注 * 表示粗体高亮。
    """
    loadings_arr = np.array(loadings)
    rows = []

    for i, item in enumerate(item_labels):
        row = {"题目": item}
        for j, factor in enumerate(factor_labels):
            val = loadings_arr[i, j]
            formatted = _fmt_num(val, 3)
            if abs(val) >= 0.40:
                formatted += "*"
            row[factor] = formatted
        rows.append(row)

    columns = ["题目"] + list(factor_labels)

    return APATable(
        table_id=table_id,
        method_id="efa",
        title="Factor Loadings",
        note=f"Rotation: {rotation}. * indicates loading >= .40.",
        columns=columns,
        rows=rows,
    )


def model_fit_table(
    fit_indices: dict,
    model_name: str = "Model",
    table_id: str = "fit",
) -> APATable:
    """生成模型拟合指标表（CFA/SEM）。"""
    row = {"模型": model_name}

    index_keys = ["chi2", "df", "p", "CFI", "TLI", "RMSEA", "SRMR", "AIC", "BIC"]
    for key in index_keys:
        val = fit_indices.get(key)
        if val is None:
            continue
        if key == "p":
            row[key] = _fmt_p(float(val))
        elif key == "df":
            row[key] = str(int(val))
        elif key in ("AIC", "BIC"):
            row[key] = _fmt_num(val, 1)
        elif key == "chi2":
            row["χ²"] = _fmt_num(val, 2)
        else:
            row[key] = _fmt_num(val, 3)

    columns = ["模型"]
    col_map = {"chi2": "χ²"}
    for key in index_keys:
        if fit_indices.get(key) is not None:
            columns.append(col_map.get(key, key))

    return APATable(
        table_id=table_id,
        method_id="model_fit",
        title="Model Fit Indices",
        note=(
            "Acceptable thresholds: CFI/TLI >= .90 (good >= .95); "
            "RMSEA <= .08 (good <= .05); SRMR <= .08."
        ),
        columns=columns,
        rows=[row],
    )


def hlm_result_table(card: dict) -> List[APATable]:
    """从 HLM（多层线性模型）结果卡生成 APA 表格。

    返回两张表：
    1. 固定效应表（Term, Estimate, SE, t, p）
    2. 随机效应表（Group, Variance, SD）
    """
    tables = []

    # --- Fixed Effects Table ---
    fixed_effects = card.get("fixed_effects", {})
    fe_rows = []

    if isinstance(fixed_effects, dict):
        for term, info in fixed_effects.items():
            if isinstance(info, dict):
                fe_rows.append({
                    "Term": term,
                    "Estimate": _fmt_num(info.get("estimate", info.get("coef", info.get("b"))), 4),
                    "SE": _fmt_num(info.get("se", info.get("SE", info.get("std_err"))), 4),
                    "t": _fmt_num(info.get("t", info.get("t_value")), 3),
                    "p": _fmt_p(info["p"]) if "p" in info or "p_value" in info else "-",
                })
                # Fix p key fallback
                if fe_rows[-1]["p"] == "-" and "p_value" in info:
                    fe_rows[-1]["p"] = _fmt_p(info["p_value"])
            elif isinstance(info, (int, float)):
                fe_rows.append({
                    "Term": term,
                    "Estimate": _fmt_num(info, 4),
                    "SE": "-",
                    "t": "-",
                    "p": "-",
                })
    elif isinstance(fixed_effects, list):
        for fe in fixed_effects:
            if isinstance(fe, dict):
                term = fe.get("name", fe.get("term", "?"))
                fe_rows.append({
                    "Term": term,
                    "Estimate": _fmt_num(fe.get("estimate", fe.get("coef", fe.get("b"))), 4),
                    "SE": _fmt_num(fe.get("se", fe.get("SE")), 4),
                    "t": _fmt_num(fe.get("t", fe.get("t_value")), 3),
                    "p": _fmt_p(fe.get("p", fe.get("p_value", float("nan")))),
                })

    fe_columns = ["Term", "Estimate", "SE", "t", "p"]
    model_spec = card.get("model_spec", "")
    note_parts = []
    if model_spec:
        note_parts.append(f"Model: {model_spec}")
    icc = card.get("icc")
    if icc is not None:
        note_parts.append(f"ICC = {_fmt_num(icc, 3)}")
    aic = card.get("aic")
    bic = card.get("bic")
    if aic is not None:
        note_parts.append(f"AIC = {_fmt_num(aic, 1)}")
    if bic is not None:
        note_parts.append(f"BIC = {_fmt_num(bic, 1)}")

    fe_table = APATable(
        table_id=f"tbl_hlm_fixed",
        method_id="hlm",
        title="Fixed Effects of Multilevel Model",
        note="; ".join(note_parts) + "." if note_parts else "",
        columns=fe_columns,
        rows=fe_rows,
    )
    tables.append(fe_table)

    # --- Random Effects Table ---
    random_effects = card.get("random_effects", {})
    re_rows = []

    group_var_name = card.get("group_var", "Group")
    group_variance = random_effects.get("group_variance", random_effects.get("intercept_variance"))
    residual_variance = random_effects.get("residual_variance", random_effects.get("residual"))

    if group_variance is not None:
        re_rows.append({
            "Group": group_var_name,
            "Variance": _fmt_num(group_variance, 4),
            "SD": _fmt_num(group_variance ** 0.5, 4) if group_variance >= 0 else "-",
        })
    if residual_variance is not None:
        re_rows.append({
            "Group": "Residual",
            "Variance": _fmt_num(residual_variance, 4),
            "SD": _fmt_num(residual_variance ** 0.5, 4) if residual_variance >= 0 else "-",
        })

    # Check for random slope variance
    slope_variance = random_effects.get("slope_variance", random_effects.get("random_slope_var"))
    if slope_variance is not None:
        re_rows.append({
            "Group": "Slope",
            "Variance": _fmt_num(slope_variance, 4),
            "SD": _fmt_num(slope_variance ** 0.5, 4) if slope_variance >= 0 else "-",
        })

    re_columns = ["Group", "Variance", "SD"]
    n_groups = card.get("n_groups")
    n_obs = card.get("n")
    re_note_parts = []
    if n_groups is not None:
        re_note_parts.append(f"Number of groups = {n_groups}")
    if n_obs is not None:
        re_note_parts.append(f"N = {n_obs}")

    re_table = APATable(
        table_id=f"tbl_hlm_random",
        method_id="hlm",
        title="Random Effects of Multilevel Model",
        note="; ".join(re_note_parts) + "." if re_note_parts else "",
        columns=re_columns,
        rows=re_rows,
    )
    tables.append(re_table)

    return tables


def nonparametric_result_table(
    result,
    table_id: str = "nonparam",
) -> APATable:
    """从非参数检验结果生成 APA 表格。"""
    rows = []

    if hasattr(result, "group_stats") and result.group_stats is not None:
        for _, row in result.group_stats.iterrows():
            r = {}
            for col in result.group_stats.columns:
                val = row[col]
                if isinstance(val, float):
                    r[col] = _fmt_num(val)
                else:
                    r[col] = str(val)
            rows.append(r)

    stat_name = {"mann_whitney": "U", "wilcoxon": "W", "kruskal_wallis": "H", "friedman": "χ²"}.get(
        result.test_type, "Statistic"
    )
    stat_row = {
        stat_name: _fmt_num(result.statistic, 2),
        "p": _group_p(result.p_value),
        result.effect_size_name: _fmt_num(result.effect_size, 3),
    }
    rows.append(stat_row)

    title_map = {
        "mann_whitney": "Mann-Whitney U Test Results",
        "wilcoxon": "Wilcoxon Signed-Rank Test Results",
        "kruskal_wallis": "Kruskal-Wallis H Test Results",
        "friedman": "Friedman Test Results",
    }
    note_map = {
        "mann_whitney": "r = |Z|/√N using the tie-corrected variance of U.",
        "wilcoxon": "r = matched-pairs rank-biserial correlation, excluding zero differences.",
        "friedman": "Kendall’s W = coefficient of concordance.",
        "kruskal_wallis": "η²H = eta-squared. Interpretation: small (.01), medium (.06), large (.14).",
    }

    return APATable(
        table_id=table_id,
        method_id=result.test_type,
        title=title_map.get(result.test_type, "Nonparametric Test Results"),
        note=note_map.get(result.test_type, ""),
        columns=list(dict.fromkeys(key for row in rows for key in row)),
        rows=rows,
    )


def chi_square_result_table(
    result,
    table_id: str = "chi_sq",
) -> APATable:
    """从卡方检验结果生成 APA 表格。"""
    independence = result.test_type == "independence"
    stat = {
        "χ²": _fmt_num(result.chi_sq, 2), "df": str(result.df),
        "p": _group_p(result.p_value), result.effect_size_name: _fmt_num(result.effect_size, 3),
        "95% CI": "-",
    }
    low = getattr(result, "effect_size_ci_lower", None)
    high = getattr(result, "effect_size_ci_upper", None)
    if low is not None and high is not None:
        stat["95% CI"] = f"[{low:.3f}, {high:.3f}]"
    ct = getattr(result, "contingency_table", None)
    rows, labels = [], []
    if ct is not None:
        if independence:
            # Distinguish numeric labels, duplicated display strings and statistic names.
            labels.append("类别")
            for name in ct.columns:
                label = str(name)
                while label in labels or label in stat:
                    label = "组 " + label
                labels.append(label)
            for key, values in zip(ct.index, ct.itertuples(index=False, name=None)):
                rows.append(dict(zip(labels, [str(key)] + [str(int(x)) for x in values])))
        else:
            labels = list(ct.columns)
            for values in ct.itertuples(index=False, name=None):
                rows.append({key: (str(value) if key == "类别" or key == "观测频数"
                                   else f"{value:.8g}") for key, value in zip(labels, values)})
    rows.append(stat)
    columns = labels + list(stat)
    rows = [{key: row.get(key, "") for key in columns} for row in rows]
    title = "Chi-Square Test of Independence" if independence else "Chi-Square Goodness-of-Fit Test"
    note = f"95% CI reports the approximate interval for {result.effect_size_name}."
    if getattr(result, "yates_corrected", False):
        note += " Yates' correction applies to the test. V and its interval use uncorrected Pearson χ²."
    warning = getattr(result, "warning", "")
    return APATable(table_id=table_id, method_id="chi_square", title=title, note=note,
                    columns=columns, rows=rows, warnings=[warning] if warning else [])


def mediation_result_table(
    result,
    table_id: str = "mediation",
) -> List[APATable]:
    """从中介分析结果生成 APA 表格（路径系数表 + Bootstrap CI 表）。"""
    from src.output.mediation_summary import bootstrap_count, interval_table
    level, method_label = interval_info(result, en=True)

    tables = []

    if hasattr(result, "coef_table") and result.coef_table is not None:
        rows = []
        for _, row in result.coef_table.iterrows():
            r = {}
            for col in result.coef_table.columns:
                val = row[col]
                if col == "p" and isinstance(val, float):
                    r[col] = _fmt_p(val)
                elif isinstance(val, float):
                    r[col] = _fmt_num(val, 3)
                else:
                    r[col] = str(val)
            rows.append(r)

        tables.append(APATable(
            table_id=f"{table_id}_paths",
            method_id="mediation",
            title="Mediation Analysis: Path Coefficients",
            note="Standardized coefficients (β). Bootstrap bias-corrected CI for indirect effects.",
            columns=list(result.coef_table.columns),
            rows=rows,
        ))

    intervals = interval_table(result)
    if intervals is not None:
        ci_rows = []
        for _, row in intervals.iterrows():
            r = {}
            for col in intervals.columns:
                val = row[col]
                if pd.isna(val):
                    r[col] = "—"
                elif col in ("CI下限", "CI上限") and isinstance(val, float) and 0 < abs(val) < .0005:
                    r[col] = f"{val:.3g}"
                elif isinstance(val, float):
                    r[col] = _fmt_num(val, 3)
                else:
                    r[col] = str(val)
            ci_rows.append(r)

        count = bootstrap_count(result, en=True)
        tables.append(APATable(
            table_id=f"{table_id}_ci",
            method_id="mediation",
            title="Bootstrap Confidence Intervals for Indirect Effects",
            note=(count + ". " if count else "") + f"{method_label} bootstrap {level} confidence intervals.",
            columns=list(intervals.columns),
            rows=ci_rows,
        ))

    return tables


def moderation_result_table(
    result,
    table_id: str = "moderation",
) -> List[APATable]:
    """从调节分析结果生成 APA 表格（回归系数表 + 简单斜率表）。"""
    tables = []
    level = f"{100*getattr(result, 'confidence_level', .95):g}%"

    if hasattr(result, "coef_table") and result.coef_table is not None:
        rows = []
        for _, row in result.coef_table.iterrows():
            r = {}
            for col in result.coef_table.columns:
                val = row[col]
                if col == "p" and isinstance(val, float):
                    r[col] = _fmt_p(val)
                elif isinstance(val, float):
                    r[col] = group_number(val)
                else:
                    r[col] = str(val)
            rows.append(r)

        tables.append(APATable(
            table_id=f"{table_id}_coef",
            method_id="moderation",
            title="Moderation Analysis: Regression Coefficients",
            note=f"Mean-centered predictors. {level} confidence intervals in the original units.",
            columns=list(result.coef_table.columns),
            rows=rows,
        ))

    if hasattr(result, "simple_slopes") and result.simple_slopes is not None:
        ss_rows = []
        for _, row in result.simple_slopes.iterrows():
            r = {}
            for col in result.simple_slopes.columns:
                val = row[col]
                if col == "p" and isinstance(val, float):
                    r[col] = _fmt_p(val)
                elif isinstance(val, float):
                    r[col] = group_number(val)
                else:
                    r[col] = str(val)
            ss_rows.append(r)

        tables.append(APATable(
            table_id=f"{table_id}_slopes",
            method_id="moderation",
            title="Simple Slopes Analysis",
            note=f"{level} pointwise confidence intervals at the displayed moderator values.",
            columns=list(result.simple_slopes.columns),
            rows=ss_rows,
        ))

    return tables


def logistic_result_table(
    result,
    table_id: str = "logistic",
) -> List[APATable]:
    """从 Logistic 回归结果生成 APA 表格（系数 + OR 表）。"""
    tables = []

    from src.analysis.logistic_regression import LogisticResult
    if isinstance(result, LogisticResult) and result.counts:
        from src.output.logistic_summary import direction_text
        return [_df_to_apa_table(
            result.coef_table, table_id=f"{table_id}_coef", method_id=result.test_type+"_logistic",
            title="Logistic 回归系数",
            note=(direction_text(result) + f"区间为 {result.ci_label} Wald 区间。"
                  f"似然比 χ²({result.model_df}) = {group_number(result.model_chi2)}，"
                  f"{group_p_text(result.p_value)}。样本内正确率 {result.accuracy:.1%}。" + result.warning),
        )]
    if hasattr(result, "coef_table") and result.coef_table is not None:
        rows = []
        for _, row in result.coef_table.iterrows():
            r = {}
            for col in result.coef_table.columns:
                val = row[col]
                if col == "p" and isinstance(val, float):
                    r[col] = _fmt_p(val)
                elif isinstance(val, float):
                    r[col] = _fmt_num(val, 3)
                else:
                    r[col] = str(val)
            rows.append(r)

        note_parts = []
        if hasattr(result, "pseudo_r2") and result.pseudo_r2:
            for name, val in result.pseudo_r2.items():
                note_parts.append(f"{name} = {_fmt_num(val, 4)}")
        if hasattr(result, "accuracy"):
            note_parts.append(f"Classification accuracy = {_fmt_num(result.accuracy * 100, 1)}%")

        tables.append(APATable(
            table_id=f"{table_id}_coef",
            method_id="logistic_regression",
            title="Logistic Regression Results",
            note="; ".join(note_parts) + "." if note_parts else "OR = odds ratio.",
            columns=list(result.coef_table.columns),
            rows=rows,
        ))

    return tables


def _bootstrap_note(result):
    level, method = interval_info(result, en=True)
    return f"{method} bootstrap {level} confidence intervals."


def generate_tables_from_card(card: dict) -> list[APATable]:
    """根据结果卡的 method 字段自动生成对应的 APA 表格。"""
    from src.analysis.method_ids import resolve_method_id

    tables = []
    method = resolve_method_id(
        card.get("method", "") or card.get("method_id", "")
    )

    if method == "descriptive":
        df = card.get("df")
        variables = card.get("variables", [])
        if df is not None and variables:
            table = descriptive_stats_table(
                df, variables,
                group_var=card.get("group_var"),
                table_id=f"tbl_{method}_1",
            )
            tables.append(table)

    elif method in ("pearson_corr", "pearson_correlation", "spearman_corr", "spearman_correlation",
                    "partial_corr", "partial_correlation", "point_biserial"):
        result, df = card.get("result"), card.get("df")
        variables = card.get("variables", [])
        if getattr(result, "corr_matrix", None) is not None or (df is not None and variables):
            tables.append(correlation_matrix_table(
                df, variables, table_id=f"tbl_{method}_1", method=method,
                result=result if getattr(result, "corr_matrix", None) is not None else None,
            ))

    elif method in ("independent_ttest", "paired_ttest", "one_sample_ttest"):
        result = card.get("result")
        if result is not None:
            table = ttest_result_table(result, table_id=f"tbl_{method}_1")
            tables.append(table)

    elif method in ("mann_whitney", "wilcoxon", "kruskal_wallis", "friedman"):
        result = card.get("result")
        if result is not None:
            table = nonparametric_result_table(result, table_id=f"tbl_{method}_1")
            tables.append(table)
            post = getattr(result, "post_hoc", None)
            if method == "kruskal_wallis" and isinstance(post, pd.DataFrame) and not post.empty:
                tables.append(_df_to_apa_table(
                    post, table_id="tbl_dunn_1", method_id=method, title="Dunn pairwise comparisons",
                    note=f"Use {result.dunn_p_column} for inference."))

    elif method in ("chi_square", "chi_square_independence", "chi_square_gof"):
        result = card.get("result")
        if result is not None:
            table = chi_square_result_table(result, table_id=f"tbl_{method}_1")
            tables.append(table)

    elif method in ("one_way_anova", "welch_anova", "two_way_anova", "repeated_anova", "repeated_measures_anova", "rm_anova", "mixed_anova"):
        result = card.get("result")
        if result is not None:
            table = anova_result_table(result, table_id=f"tbl_{method}_1")
            tables.append(table)

    elif method in ("multiple_regression", "hierarchical_regression", "linear_regression"):
        result = card.get("result")
        if result is not None:
            table = regression_result_table(
                result,
                table_id=f"tbl_{method}_1",
            )
            tables.append(table)

    elif method in ("cronbach_alpha", "mcdonalds_omega", "split_half", "test_retest", "cohens_kappa", "fleiss_kappa"):
        result = card.get("result")
        if result is not None:
            table = reliability_table(
                result,
                table_id=f"tbl_{method}_1",
            )
            tables.append(table)

    elif method == "efa":
        loadings = card.get("factor_loadings")
        item_labels = card.get("item_labels", [])
        factor_labels = card.get("factor_labels", [])
        if loadings is not None and item_labels and factor_labels:
            table = factor_loading_table(
                loadings, item_labels, factor_labels,
                rotation=card.get("rotation", "varimax"),
                table_id=f"tbl_{method}_1",
            )
            tables.append(table)

    elif method in ("cfa", "sem"):
        from src.output.latent_summary import latent_tables
        if getattr(card.get("result"), "fit_indices", None):
            for idx, (name, values) in enumerate(latent_tables(card["result"]).items(), 1):
                tables.append(_df_to_apa_table(
                    values, table_id=f"tbl_{method}_{idx}", method_id=method, title=name,
                    note="Bootstrap 区间对应非标准化乘积。" if name == "间接效应" else "",
                ))
            return tables
        fit_indices = card.get("fit_indices", {})
        if fit_indices:
            table = model_fit_table(
                fit_indices,
                model_name=card.get("model_name", "Model"),
                table_id=f"tbl_{method}_1",
            )
            tables.append(table)

    elif method in ("hlm", "hierarchical_linear_model", "mixed_effects"):
        tables.extend(hlm_result_table(card))

    elif method == "mediation":
        result = card.get("result")
        if result is not None:
            tables.extend(mediation_result_table(result, table_id=f"tbl_{method}"))

    elif method == "moderation":
        result = card.get("result")
        if result is not None:
            tables.extend(moderation_result_table(result, table_id=f"tbl_{method}"))

    elif method in ("logistic_regression", "binary_logistic", "ordinal_logistic", "multinomial_logistic"):
        result = card.get("result")
        if result is not None:
            tables.extend(logistic_result_table(result, table_id=f"tbl_{method}"))

    elif method in ("manova", "mancova"):
        result = card.get("result")
        mv = getattr(result, "multivariate_tests", None) if result is not None else None
        if isinstance(mv, pd.DataFrame) and not mv.empty:
            adjusted = getattr(result, "test_type", None) == "mancova"
            tables.append(_df_to_apa_table(
                mv, table_id="tbl_manova_1", method_id="manova",
                title=("Multivariate Analysis of Covariance (MANCOVA)" if adjusted else
                       "Multivariate Analysis of Variance (MANOVA)"),
                note="Multivariate tests including Wilks' Lambda, Pillai's Trace, Hotelling-Lawley, and Roy's Greatest Root.",
            ))
            uni = getattr(result, "univariate_tests", None)
            if isinstance(uni, pd.DataFrame) and not uni.empty:
                tables.append(_df_to_apa_table(
                    uni, table_id="tbl_manova_2", method_id="manova",
                    title="Univariate ANCOVAs" if adjusted else "Univariate ANOVAs",
                    note="Exploratory tests on the same sample. The p values are unadjusted.",
                ))

    elif method == "icc":
        result = card.get("result")
        if result is not None:
            val = getattr(result, "icc_value", None)
            if val is None:
                val = getattr(result, "alpha", None)
            ci_lo = getattr(result, "ci_lower", None)
            ci_hi = getattr(result, "ci_upper", None)
            label = f"{getattr(result, 'confidence_label', '95%')} CI"
            available = getattr(result, "has_interval", ci_lo is not None and ci_hi is not None)
            rows = [{
                "ICC Type": str(getattr(result, "icc_type", "ICC2") or "ICC2"),
                "ICC": _fmt_num(val, 3) if val is not None else "-",
                label: f"[{_fmt_num(ci_lo, 3)}, {_fmt_num(ci_hi, 3)}]" if available else "-",
                "Raters": str(getattr(result, "n_items", "")),
                "N": str(getattr(result, "n_cases", "")),
            }]
            tables.append(APATable(
                table_id="tbl_icc_1", method_id="icc",
                title="Intraclass Correlation Coefficient (ICC)",
                note=(getattr(result, "agreement_design", "") + "。按所选设计解释 ICC 和区间，须考虑抽样不确定性。"
                      if getattr(result, "agreement_design", "") else "ICC = intraclass correlation coefficient."),
                columns=["ICC Type", "ICC", label, "Raters", "N"],
                rows=rows,
            ))

    elif method in ("ave_cr", "discriminant_validity"):
        result = card.get("result")
        detail = getattr(result, "detail", None) if result is not None else None
        if isinstance(detail, pd.DataFrame) and not detail.empty:
            tables.append(_df_to_apa_table(
                detail, table_id=f"tbl_{method}_1", method_id=method,
                title="Convergent Validity (AVE & CR)" if method == "ave_cr" else "Discriminant Validity Matrix",
                note="Threshold: AVE >= .50, CR >= .70; HTMT < .85 or sqrt(AVE) > inter-factor correlations.",
            ))

    elif method == "common_method_bias":
        from src.analysis.cmv import display_comparison, harman_pct
        result = card.get("result")
        if isinstance(result, dict):
            from types import SimpleNamespace
            result = SimpleNamespace(**{k: result.get(k) for k in (
                "harman_first_factor_pct", "harman_pass", "harman_first_eigenvalue",
                "harman_n_factors_gt1", "ulmc_comparison")})
        if (getattr(result, "harman_first_factor_pct", None) is not None
                and getattr(result, "harman_pass", None) is not None):
            count = getattr(result, "harman_n_factors_gt1", None)
            rows = [{
                "Test": "Harman Single-Factor",
                "First Eigenvalue": _fmt_num(getattr(result, "harman_first_eigenvalue", None), 3),
                "Variance Explained (%)": harman_pct(result.harman_first_factor_pct),
                "Factors > 1": str(count) if count is not None else "—",
                "Status": "Below 40%" if result.harman_pass else "At or above 40%",
            }]
            tables.append(APATable(
                table_id="tbl_cmv_harman", method_id="common_method_bias",
                title="Common Method Bias Test (Harman Single-Factor)",
                note="The 40% reference for the first unrotated principal component is a screening aid only.",
                columns=list(rows[0].keys()),
                rows=rows,
            ))
            ulmc = getattr(result, "ulmc_comparison", None)
            if isinstance(ulmc, pd.DataFrame) and not ulmc.empty:
                tables.append(_df_to_apa_table(
                    display_comparison(ulmc), table_id="tbl_cmv_ulmc", method_id="common_method_bias",
                    title="ULMC Model Fit Comparison",
                    note="Use |ΔCFI| < .010 and |ΔRMSEA| < .015 as guides. Consider direction and study design.",
                ))

    elif method == "serial_mediation":
        result = card.get("result")
        if result is not None:
            for suffix, attr, title in (
                ("paths", "coef_table", "Serial Mediation Path Coefficients (Model 6)"),
                ("boot", "bootstrap_ci", "Serial Mediation Bootstrap Indirect Effects"),
                ("contrasts", "contrasts", "Serial Mediation Indirect Effect Contrasts"),
            ):
                df_part = getattr(result, attr, None)
                if isinstance(df_part, pd.DataFrame) and not df_part.empty:
                    tables.append(_df_to_apa_table(
                        df_part, table_id=f"tbl_serial_mediation_{suffix}",
                        method_id="serial_mediation", title=title,
                        note=_bootstrap_note(result) if suffix != "paths" else "",
                    ))

    elif method == "moderated_mediation":
        result = card.get("result")
        if result is not None:
            for suffix, attr, title in (
                ("imm", "imm_table", "Conditional Indirect Effect Difference"
                 if "差" in str(getattr(result, "effect_size_name", "")) else "Index of Moderated Mediation (IMM)"),
                ("cond", "conditional_indirect", "Conditional Indirect Effects Across Moderator Levels"),
                ("paths", "coef_table", "Moderated Mediation Path Coefficients"),
            ):
                df_part = getattr(result, attr, None)
                if isinstance(df_part, pd.DataFrame) and not df_part.empty:
                    tables.append(_df_to_apa_table(
                        df_part, table_id=f"tbl_moderated_mediation_{suffix}",
                        method_id="moderated_mediation", title=title,
                        note=_bootstrap_note(result) if suffix != "paths" else "",
                    ))

    elif method == "measurement_invariance":
        result = card.get("result")
        comp = getattr(result, "comparison_table", None) if result is not None else None
        if isinstance(comp, pd.DataFrame) and not comp.empty:
            tables.append(_df_to_apa_table(
                comp, table_id="tbl_measurement_invariance_1",
                method_id="measurement_invariance",
                title="Multi-Group CFA Measurement Invariance Tests",
                note="Chen (2007) invariance criteria: |ΔCFI| <= .010 and |ΔRMSEA| <= .015.",
            ))

    elif method == "meta_analysis":
        result = card.get("result")
        if result is not None:
            if hasattr(result, "full_precision"):
                result = result.full_precision()
            ci_label = getattr(result, "ci_label", "95% CI")
            rows = []
            for i in range(result.k):
                rows.append({
                    "Study": str(result.study_labels[i]),
                    "Effect": group_number(result.study_effects[i]),
                    ci_label: group_interval(*result.study_cis[i]),
                    "Weight (%)": _fmt_num(result.study_weights[i], 1),
                })
            rows.append({
                "Study": f"Pooled ({result.model.upper()})",
                "Effect": group_number(result.pooled_effect),
                ci_label: group_interval(result.ci_lower, result.ci_upper),
                "Weight (%)": "100.0",
            })
            tables.append(APATable(
                table_id="tbl_meta_analysis_1", method_id="meta_analysis",
                title="Meta-Analysis Summary Table",
                note=f"Q({result.q_df}) = {result.q_statistic:.3f}, {group_p_text(result.q_p_value)}, I² = {result.i_squared:.1f}%, τ² = {group_number(result.tau_squared, 4)}.",
                columns=["Study", "Effect", ci_label, "Weight (%)"],
                rows=rows,
            ))

    elif method in ("clpm", "lgcm"):
        result = card.get("result")
        if result is not None:
            fit = getattr(result, "fit_indices", None) or {}
            if fit:
                tables.append(model_fit_table(fit, model_name=getattr(result, "subtype", method.upper()), table_id=f"tbl_{method}_fit"))
            level = f"{100*getattr(result, 'confidence_level', .95):g}%"
            growth = getattr(result, "growth_params", None)
            if isinstance(growth, pd.DataFrame) and not growth.empty:
                tables.append(_df_to_apa_table(
                    growth, table_id="tbl_lgcm_growth", method_id="lgcm",
                    title="Latent Growth Parameters",
                    note=f"{level} normal intervals for the means at centered predictors. "
                         "The intercept refers to time zero. Variance estimates are not tested here.",
                ))
            pt = getattr(result, "path_table", None)
            if isinstance(pt, pd.DataFrame) and not pt.empty:
                tables.append(_df_to_apa_table(
                    pt, table_id=f"tbl_{method}_paths", method_id=method,
                    title=f"{getattr(result, 'subtype', method.upper())} Parameter Estimates",
                    note=f"Maximum likelihood estimates and {level} normal confidence intervals for structural paths.",
                ))

    return tables


def _df_to_apa_table(
    df: pd.DataFrame,
    *,
    table_id: str,
    method_id: str,
    title: str,
    note: str = "",
) -> APATable:
    cols = [str(c) for c in df.columns]
    rows = []
    for _, r in df.iterrows():
        item = {}
        for c in df.columns:
            v = r[c]
            if method_id == "manova" and pd.isna(v):
                item[str(c)] = "—"
                continue
            if method_id == "kruskal_wallis" and str(c).startswith("p ("):
                item[str(c)] = _group_p(float(v))
                continue
            if method_id in ("lgcm","clpm","sem","cfa","binary_logistic","ordinal_logistic","multinomial_logistic") and pd.isna(v):
                item[str(c)] = "—"
            elif method_id in ("lgcm","clpm","sem","cfa","binary_logistic","ordinal_logistic","multinomial_logistic") and isinstance(v,float):
                item[str(c)] = _fmt_p(v) if c=="p" else group_number(v)
            elif c in ("CI下限", "CI上限") and method_id in ("serial_mediation","moderated_mediation"):
                item[str(c)] = group_number(v)
            elif isinstance(v, float):
                item[str(c)] = _fmt_p(v) if str(c).lower() in ("p", "p值", "Δp") else _fmt_num(v, 3)
            else:
                item[str(c)] = str(v)
        rows.append(item)
    return APATable(
        table_id=table_id, method_id=method_id, title=title,
        note=note, columns=cols, rows=rows,
    )
