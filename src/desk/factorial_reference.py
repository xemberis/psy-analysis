"""Reproduce the selected two-factor design and report all fitted terms."""

from src.output.factorial_reference import FACTORIAL_R

from .t_reference import _SHOW_T_R


def factor_labels(values):
    """Match the factorial kernel's display labels without merging different levels."""
    import numpy as np
    import pandas as pd

    def text(value):
        if pd.isna(value):
            return pd.NA
        if isinstance(value, str):
            return value if value.strip() else pd.NA
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return pd.NA
            if float(value).is_integer():
                return str(int(value))
        return str(value)

    labels = pd.Series([text(x) for x in values], index=values.index, dtype="string")
    valid = labels.notna()
    raw = values[valid].reset_index(drop=True)
    view = labels[valid].reset_index(drop=True)
    pairs = pd.DataFrame({"raw": raw, "label": view}).drop_duplicates()
    if len(pairs) != raw.nunique() or len(pairs) != view.nunique():
        raise ValueError("因素不同水平的标签会混淆，请先统一同一因素列的编码类型。")
    return labels


SELECTED_FACTORIAL_R = r'''selected_factorial <- function(raw,cols,level=.95,policy="listwise",bounds=NULL) {
  stopifnot(length(cols)==3L,!anyDuplicated(cols),!anyDuplicated(names(raw)),
            all(cols %in% names(raw)),policy %in% c("listwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  value <- d[[1]]
  num <- suppressWarnings(as.numeric(value))
  stopifnot(all(is.na(value) | !is.na(num)))
  num[!is.finite(num)] <- NA_real_
  d[[1]] <- num
  # The two factor columns come from the selected CSV as text, even for "01" and "NA".
  for (i in 2:3) d[[i]] <- as.character(d[[i]])
  res <- two_factor(d,cols[1],cols[2],cols[3],level,policy,bounds)
  tab <- res$result
  planned <- if(tab$p[3] < .05) choose(tab$df[1]+1,2)*(tab$df[2]+1) else 0
  res$planned <- planned
  res$skipped <- planned - nrow(res$pairs)
  res
}'''


def reference_factorial(plan, lines, number):
    options = plan.get("options") or {}
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("双因素方差分析仅支持列表删除或均值插补。")
    limits = (options.get("item_ranges") or {}).get(plan["variables"][0])
    bounds = "NULL" if limits is None else "c(" + ",".join(map(number, limits)) + ")"
    return "\n".join([
        *lines,
        "# A、B 按所选因素列的顺序。使用结果页下载的 data.csv，两个因素都按文本标签读取。",
        "# Type III 主效应取另一因素各水平的等权均值。偏 η² 区间通过非中心 F 反演。",
        "# 仅对有效分组的测量插补，题项范围仅在插补时使用。无法估计的区间留空。",
        "# 交互 p < .05 时固定 B 水平，比较 A 的各对水平。按文本次序以第一组减第二组，层内 Holm 校正。",
        FACTORIAL_R,
        SELECTED_FACTORIAL_R,
        f'res <- selected_factorial(raw,cols,level,"{policy}",{bounds})',
        "answer <- res$result",
        "pairs <- res$pairs",
        _SHOW_T_R,
        "show_t_result(answer)",
        "if(nrow(pairs)) show_t_result(pairs)",
        'if(res$skipped) message("Skipped non-estimable comparisons: ", res$skipped)',
        "",
    ])


def record_factorial(response, result, n_before, meta, make_table):
    effects = result.factorial_stats
    n = effects[0]["n"]
    response["n"] = n
    response["n_range"] = [n, n]
    prep = response["preprocessing"]
    if meta.get("strategy") == "mean_imputation":
        info = meta.get("description_zh", "")
        prep["imputed_cells"] = meta.get("imputed_cells", {})
        prep["oob_intercepted"] = meta.get("oob_intercepted", {})
    else:
        info = "列表删除排除测量缺失、任一因素缺失或标签为空白的记录。"
    a, b = effects[0]["df"] + 1, effects[1]["df"] + 1
    prep.update(
        n_before=n_before, n_after=n, rows_removed=n_before-n,
        description_zh=f"{info}共 {n_before} 行，{a} × {b} 个组合最终纳入 {n} 行。",
    )
    for table in response["tables"]:
        if table["title"] == "效应量":
            table["columns"] = ["来源", "效应", "偏 η²", "置信水平", "区间下限", "区间上限"]
            table["rows"] = [
                [result.table.iloc[i]["来源"], row["term"], row["eta"],
                 result.confidence_level, row["low"], row["high"]]
                for i, row in enumerate(effects[:3])
            ]
    statistics = response["statistics"]
    statistics.pop("is_welch", None)
    statistics["effect_size_name"] = "A 主效应的偏 η²"
    for row in effects[:3]:
        term = row["term"]
        statistics.update({f"{term}_{key}": row[key] for key in ("F", "df", "p", "eta", "low", "high")})
    statistics["error_df"] = effects[3]["df"]
    planned = a * (a - 1) // 2 * b if effects[2]["p"] < .05 else 0
    simple = make_table("分层比较（固定 B，层内 Holm 校正）", result.simple_effects)
    if simple:
        response["tables"].append(simple)
    done = len(simple["rows"]) if simple else 0
    statistics.update(planned_comparisons=planned, skipped_comparisons=planned-done)
    if planned:
        response["warnings"].append("交互作用显著，需结合固定第二因素后的分层比较解释主效应。")
    if planned > done:
        response["warnings"].append(
            f"计划 {planned} 对分层比较，{planned-done} 对因组内样本不足或两组均无变异而跳过。"
        )
