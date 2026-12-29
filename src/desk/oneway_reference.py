"""Selected-column, independent R replay for ordinary and Welch one-way tests."""

from src.output.oneway_reference import ONEWAY_R

from .t_reference import _SHOW_T_R

ONEWAY_TESTS = {"anova", "welch_anova"}

SELECTED_ONEWAY_R = r'''selected_oneway <- function(raw,cols,welch=FALSE,level=.95,policy="listwise",bounds=NULL,ordering=NULL) {
  stopifnot(length(cols)==2L,!anyDuplicated(cols),!anyDuplicated(names(raw)),
            all(cols %in% names(raw)),policy %in% c("listwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  value <- d[[1]]
  x <- suppressWarnings(as.numeric(value))
  stopifnot(all(is.na(value) | !is.na(x)))
  x[!is.finite(x)] <- NA_real_
  d[[1]] <- x
  g <- d[[2]]
  keep <- !is.na(g) & nzchar(trimws(g,whitespace="[\\h\\v]"))
  d <- d[keep,,drop=FALSE]
  if(is.null(ordering)) ordering <- "text"
  one_factor(d,cols[1],cols[2],welch,level,policy,bounds,group_order=ordering)
}'''


def _order_literal(order):
    if order is None:
        return "NULL"
    if order in ("text", "number"):
        return f'"{order}"'
    if (
        isinstance(order, list) and len(order) >= 2
        and all(type(v) is int for v in order)
        and sorted(order) == list(range(1, len(order)+1))
    ):
        return "c(" + ",".join(map(str, order)) + ")"
    raise ValueError("需核对分组顺序后再复算。")


def reference_oneway(plan, lines, number, order):
    options = plan.get("options") or {}
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("单因素方差分析支持列表删除或均值插补。")
    limits = (options.get("item_ranges") or {}).get(plan["variables"][0])
    bounds = "NULL" if limits is None else "c(" + ",".join(map(number, limits)) + ")"
    welch = "TRUE" if plan["method"] == "welch_anova" else "FALSE"
    mode = _order_literal(order)
    order_note = (
        "# 旧记录或仅给定计划时缺少分组类型，先按文本排序。请按原表核对组序，数字排序可把 ordering 设成 \"number\"。"
        if order is None else
        "# 分组按原记录排序。若 ordering 为位置向量，须使用导出的原始行序。"
    )
    return "\n".join([
        *lines,
        "# 仅使用所选测量和有效组别。空白或缺失组别不贡献插补均值。",
        "# 总体 p < .05 且至少三组才比较。均值差按第一组减第二组，SE 是均值差标准误。",
        "# 经典法用 Tukey HSD，样本不等时采用 Tukey-Kramer。Welch 用 Games-Howell。",
        "# Welch 的未加权 η² 不套用普通 F 的非中心区间。题项范围只用于均值插补。",
        order_note,
        ONEWAY_R, SELECTED_ONEWAY_R,
        f"ordering <- {mode}",
        f'res <- selected_oneway(raw,cols,{welch},level,"{policy}",{bounds},ordering)',
        "answer <- res$result",
        "post_hoc <- res$post_hoc",
        "g <- res$groups",
        _SHOW_T_R,
        "show_t_result(res$counts)",
        "show_t_result(answer)",
        "if(nrow(post_hoc)) show_t_result(post_hoc)",
        "invisible(res$test)",
        "",
    ])


def record_oneway(response, result, n_before, meta):
    """Report the sample that reached the test, including any excluded group labels."""
    exact = result.oneway_stats
    n = exact["n"]
    response["n"] = n
    response["n_range"] = [n, n]
    response["group_order_hint"] = result.group_order
    response["statistics"].update(
        f_stat=exact["F"], p_value=exact["p"], df1=exact["df1"], df2=exact["df2"],
        effect_size=exact["eta2"], ci_lower=exact["eta_low"], ci_upper=exact["eta_high"],
    )
    prep = response["preprocessing"]
    if meta.get("strategy") == "mean_imputation":
        info = meta.get("description_zh", "")
        prep["imputed_cells"] = meta.get("imputed_cells", {})
        prep["oob_intercepted"] = meta.get("oob_intercepted", {})
    else:
        info = "列表删除会排除测量缺失、组别缺失或组名为空白的记录。"
    prep.update(
        n_before=n_before, n_after=n, rows_removed=n_before-n,
        description_zh=f"{info}共 {n_before} 行，最终纳入 {exact['k']} 组、{n} 行。",
    )
    for table in response["tables"]:
        if table["title"] == "方差分析表":
            col = table["columns"]
            table["rows"][0][col.index("F")] = exact["F"]
            table["rows"][1][col.index("df")] = exact["df2"]
        if table["title"] == "效应量":
            table["rows"][0][table["columns"].index("效应量")] = exact["eta2"]
            if not result.is_welch:
                table["columns"].extend(["区间下限", "区间上限"])
                table["rows"][0].extend([exact["eta_low"], exact["eta_high"]])
