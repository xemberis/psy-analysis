"""Reproduce independent and paired rank tests from selected columns only."""

from src.output.correlation_reference import MATRIX_MEAN_R
from src.output.numeric_reference import DECIMAL_SCORE_R
from src.output.rank_reference import RANK_ANALYSIS_R

from .oneway_reference import _order_literal
from .t_reference import _SHOW_T_R

SELECTED_RANK_R = r'''selected_rank <- function(raw, cols, method, adjust="holm", policy="listwise", bounds=NULL, ordering=NULL) {
  stopifnot(length(cols)==2, !anyDuplicated(cols), !anyDuplicated(names(raw)),
            all(cols %in% names(raw)), method %in% c("mann_whitney","kruskal_wallis"),
            adjust %in% c("holm","fdr","bonferroni","none"),
            policy %in% c("listwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  value <- d[[1]]
  x <- decimal_score(value)
  stopifnot(all(is.na(value) | !is.na(x)))
  x[!is.finite(x)] <- NA_real_
  g <- d[[2]]
  keep <- !is.na(g) & nzchar(trimws(g, whitespace="[\\h\\v]"))
  x <- x[keep]
  g <- g[keep]
  excluded <- filled <- 0L
  if(policy=="mean_imputation") {
    if(!is.null(bounds)) {
      stopifnot(length(bounds)==2,all(is.finite(bounds)),bounds[1]<bounds[2])
      out <- !is.na(x) & (x<bounds[1] | x>bounds[2])
      excluded <- sum(out)
      x[out] <- NA_real_
    }
    stopifnot(any(!is.na(x)))
    filled <- sum(is.na(x))
    if(filled>0L) x[is.na(x)] <- matrix_mean(x)
  }
  g <- g[is.finite(x)]
  x <- x[is.finite(x)]
  labels <- unique(g)
  if(!is.null(ordering)) {
    stopifnot(is.numeric(ordering),identical(sort(as.integer(ordering)),seq_along(labels)))
    labels <- labels[ordering]
  } else if(method=="kruskal_wallis") {
    labels <- sort(labels,method="radix")
  }
  g <- factor(g,levels=labels)
  ans <- rank_analysis(method,x,g,adjust)
  counts <- as.integer(table(g))
  ans$groups <- data.frame(label=labels,N=counts,mean_rank=as.numeric(tapply(rank(x),g,mean)))
  ans$imputed <- filled
  ans$excluded <- excluded
  ans$p_method <- if(method=="kruskal_wallis") "chi_square" else if(min(counts)>=10) {
    "asymptotic"
  } else if(!anyDuplicated(x)) "exact" else if(choose(length(x),min(counts))<=10000) {
    "permutation"
  } else "asymptotic"
  list(answer=ans,group=g)
}'''


def signed_column(series, *, impute=False):
    """Keep recorded decimals for signed ranks. Return only validated numeric literals."""
    from decimal import Decimal, InvalidOperation

    import numpy as np
    import pandas as pd

    parsed = pd.to_numeric(series, errors="coerce")
    if (series.notna() & parsed.isna()).any() or pd.api.types.is_complex_dtype(parsed.dtype):
        raise ValueError(f"变量「{series.name}」含非数值内容，请先清洗。")
    if pd.api.types.is_bool_dtype(parsed.dtype):
        parsed = parsed.astype("Int64")
    if impute:
        return parsed.astype(float).replace([np.inf, -np.inf], np.nan)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return parsed.replace([np.inf, -np.inf], np.nan)
    # Do not round strings through a binary double before ordering paired differences.
    # Canonicalizing protects the CSV even for object columns with negative numbers.
    def canonical(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (bool, np.bool_)):
            return str(int(value))
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError("符号秩检验只接受数值或缺失值。") from exc
        if not number.is_finite():
            return np.nan
        return str(number)

    return series.astype(object).map(canonical)


def reference_group_rank(plan, lines, number, order):
    method = plan["method"]
    options = plan.get("options") or {}
    adjust = options.get("mc_method", "holm")
    policy = options.get("missing_strategy", "listwise")
    if method not in ("mann_whitney", "kruskal_wallis") or policy not in (
        "listwise", "mean_imputation",
    ) or adjust not in ("holm", "bonferroni", "fdr", "none"):
        raise ValueError("请核对独立样本秩检验的缺失处理与事后校正设置。")
    if order is not None and not isinstance(order, list):
        raise ValueError("需要核对分组顺序。")
    limits = (options.get("item_ranges") or {}).get(plan["variables"][0])
    bounds = "NULL" if limits is None else "c(" + ",".join(map(number, limits)) + ")"
    note = (
        "# 缺少历史组序。U 按有效行首次出现顺序，H 按文本顺序。请核对原记录。"
        if order is None else "# 使用原记录的组序位置。请勿交换导出的数据行。"
    )
    return "\n".join([
        *lines,
        note,
        "# U 属于第一组。双侧小样本无并列用精确法，有并列且分配数不超过 10000 用精确置换。",
        "# 其余 U 使用同秩和连续性校正的渐近检验。r 来自 U 的秩方差，不从 p 反推。",
        "# 三组以上且总体 H 的 p < .05 才给 Dunn。raw 是原始 p，adjusted 按指定方法处理。",
        DECIMAL_SCORE_R, MATRIX_MEAN_R, RANK_ANALYSIS_R, SELECTED_RANK_R,
        f"ordering <- {_order_literal(order)}",
        f'res <- selected_rank(raw,cols,"{method}","{adjust}","{policy}",{bounds},ordering)',
        "g <- res$group",
        "answer <- res$answer",
        _SHOW_T_R,
        "show_t_result(answer)",
        "invisible(list(statistic=answer$test[[1]],p.value=answer$test[[2]]))",
        "",
    ])


def record_group_rank(response, result, n_before, meta):
    n = int(result.group_stats["N"].sum())
    k = len(result.group_stats)
    response["group_order_hint"] = result.group_order
    response["n"] = n
    response["n_range"] = [n, n]
    info = response["statistics"]
    info.update(statistic=result.statistic, p_method=result.p_method)
    if result.test_type == "kruskal_wallis":
        info.update(df=k-1, mc_method=response["settings"]["mc_method"],
                    comparisons=len(result.post_hoc) if result.post_hoc is not None else 0)
    prep = response["preprocessing"]
    if meta.get("strategy") == "mean_imputation":
        note = meta.get("description_zh", "")
        prep["imputed_cells"] = meta.get("imputed_cells", {})
        prep["oob_intercepted"] = meta.get("oob_intercepted", {})
    else:
        note = "排除测量缺失、组别缺失、空白组别与非有限数值。"
    prep.update(
        n_before=n_before, n_after=n, rows_removed=n_before-n,
        description_zh=f"{note}共 {n_before} 行，最终纳入 {k} 组、{n} 行。",
    )


SELECTED_PAIRED_RANK_R = r'''selected_paired_rank <- function(raw, cols, method, policy="listwise", limits=list()) {
  stopifnot(!anyDuplicated(cols), !anyDuplicated(names(raw)), all(cols %in% names(raw)),
            policy %in% c("listwise","mean_imputation"),
            (method=="wilcoxon" && length(cols)==2L) || (method=="friedman" && length(cols)>=3L))
  d <- raw[,cols,drop=FALSE]
  numbers <- d
  imputed <- excluded <- setNames(integer(length(cols)),cols)
  for(nm in cols) {
    v <- d[[nm]]
    x <- decimal_score(v)
    stopifnot(all(is.na(v) | !is.na(x)))
    x[!is.finite(x)] <- NA_real_
    if(policy=="mean_imputation") {
      b <- limits[[nm]]
      if(!is.null(b)) {
        stopifnot(length(b)==2,all(is.finite(b)),b[1]<b[2])
        bad <- !is.na(x) & (x<b[1] | x>b[2])
        excluded[nm] <- sum(bad)
        x[bad] <- NA_real_
      }
      stopifnot(any(!is.na(x)))
      missing <- is.na(x)
      imputed[nm] <- sum(missing)
      if(any(missing)) x[missing] <- matrix_mean(x)
      if(method=="wilcoxon") d[[nm]] <- roundtrip_text(x)
    }
    numbers[[nm]] <- x
  }
  keep <- complete.cases(numbers)
  x <- as.matrix(numbers[keep,,drop=FALSE])
  if(method=="wilcoxon") {
    a <- d[keep,,drop=FALSE]
    stopifnot(nrow(a)>0,all(is.finite(x[,1]-x[,2])))
    delta <- decimal_contrasts(a[[1]],a[[2]])
    out <- rank_analysis(method,x,differences=delta)
    out$zero <- out$N-out$nonzero
    out$p_method <- if(out$nonzero<10L) "sign_flip" else "asymptotic"
  } else {
    out <- rank_analysis(method,x)
    out$p_method <- "chi_square"
  }
  out$imputed <- imputed
  out$excluded <- excluded
  out
}'''


def reference_paired_rank(plan, lines, number, literal):
    from src.output.rank_reference import DECIMAL_CONTRASTS_R, ROUNDTRIP_TEXT_R

    options = plan.get("options") or {}
    method = plan["method"]
    policy = options.get("missing_strategy", "listwise")
    if method not in ("wilcoxon", "friedman") or policy not in ("mean_imputation", "listwise"):
        raise ValueError("请核对配对秩检验与缺失处理设置。")
    setup = ["limits <- list()"]
    for key, bounds in (options.get("item_ranges") or {}).items():
        if key not in plan["variables"] or len(bounds) != 2:
            raise ValueError("范围仅能指定已选测量。")
        lo, hi = map(number, bounds)
        setup.append(f"limits[[{literal(key)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines,
        "# N 是测量完整的参与者数，取值范围只用于均值插补。插补按双精度完成。",
        "# Wilcoxon 用第一列减第二列。排除零差后按绝对差值平均秩计算，W 是正负秩和较小者。",
        "# nonzero 少于 10 时做双侧精确符号翻转，其余用不含连续性校正的正态近似。",
        "# Friedman 保留所有选定时点，按人排秩并校正并列，W 是 Kendall 协调系数。",
        MATRIX_MEAN_R, RANK_ANALYSIS_R, ROUNDTRIP_TEXT_R, DECIMAL_CONTRASTS_R,
        SELECTED_PAIRED_RANK_R, *setup,
        f'answer <- selected_paired_rank(raw,cols,"{method}","{policy}",limits)',
        _SHOW_T_R,
        "show_t_result(answer)",
        "invisible(list(statistic=answer$test[[1]],p.value=answer$test[[2]]))",
        "",
    ])


def record_paired_rank(response, result, n_before, meta):
    complete = int(result.group_stats["N"].iloc[0])
    response["n"] = complete
    response["n_range"] = [complete, complete]
    info = response["statistics"]
    info.update(statistic=result.statistic, p_method=result.p_method, n_complete=complete)
    if result.test_type == "wilcoxon":
        tested = int(result.group_stats["检验有效N"].iloc[0])
        info.update(n_effective=tested, zero_differences=complete-tested)
        details = f"排除 {complete-tested} 对零差后检验 {tested} 对。"
    else:
        info["df"] = len(result.group_stats)-1
        details = f"比较 {len(result.group_stats)} 次测量。"
    prep = response["preprocessing"]
    if meta.get("strategy") == "mean_imputation":
        note = meta.get("description_zh", "")
        prep["imputed_cells"] = meta.get("imputed_cells", {})
        prep["oob_intercepted"] = meta.get("oob_intercepted", {})
    else:
        note = "按被试排除所选测量缺失或非有限的行。"
    prep.update(
        n_before=n_before, n_after=complete, rows_removed=n_before-complete,
        description_zh=f"{note}原表 {n_before} 人，测量完整 {complete} 人。{details}",
    )
