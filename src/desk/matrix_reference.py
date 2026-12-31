"""Measurement coercion and R replay for workdesk Pearson and Spearman matrices."""

from src.output.correlation_reference import CORRELATION_R
from src.output.numeric_reference import DECIMAL_SCORE_R


def correlation_measurement(column, *, errors):
    """Preserve logical observations that a CSV import could only store as object."""
    import pandas as pd

    if column.dtype.kind == "O" and pd.api.types.infer_dtype(column, skipna=True) == "boolean":
        return column.astype("boolean")
    return pd.to_numeric(column, errors=errors)


MATRIX_R = r'''desk_pairs <- function(raw,cols,kind,level=.95,policy="listwise",bounds=list()) {
  stopifnot(length(cols)>=2L,!anyDuplicated(cols),!anyDuplicated(names(raw)),
            all(cols %in% names(raw)),kind %in% c("pearson","spearman"),
            policy %in% c("listwise","pairwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  imputed <- excluded <- setNames(integer(length(cols)),cols)
  for(k in cols) {
    v <- d[[k]]
    logical_column <- any(!is.na(v)) && all(is.na(v) | v %in% c("True","False"))
    x <- if(logical_column) as.numeric(v=="True") else decimal_score(v)
    stopifnot(all(is.na(v) | !is.na(x)))
    x[!is.finite(x)] <- NA_real_
    if(policy=="mean_imputation" && !logical_column) {
      if(!is.null(bounds[[k]])) {
        b <- bounds[[k]]
        stopifnot(length(b)==2L,all(is.finite(b)),b[1]<b[2])
        out <- !is.na(x) & (x<b[1] | x>b[2])
        excluded[k] <- sum(out)
        x[out] <- NA_real_
      }
      if(any(!is.na(x))) {
        imputed[k] <- sum(is.na(x))
        x[is.na(x)] <- matrix_mean(x)
      }
    }
    d[[k]] <- x
  }
  if(policy=="listwise") d <- d[complete.cases(d),,drop=FALSE]
  output <- correlation_pairs(d,kind=kind,level=level)
  output$df <- ifelse(is.finite(output$r),output$N-2L,NA_integer_)
  # Keep each comparison once, in the desk's row-major order.
  output <- output[order(match(output$x,cols),match(output$y,cols)),,drop=FALSE]
  rownames(output) <- NULL
  list(pairs=output,imputed=imputed,excluded=excluded)
}'''


def reference_matrix(plan, lines, number, literal):
    options = plan.get("options") or {}
    method = plan["method"]
    policy = options.get("missing_strategy", "listwise")
    if method not in ("pearson", "spearman") or policy not in (
        "listwise", "pairwise", "mean_imputation",
    ):
        raise ValueError("请核对相关类型与缺失策略。")
    setup = ["limits <- list()"]
    for name, interval in (options.get("item_ranges") or {}).items():
        if name not in plan["variables"] or len(interval) != 2:
            raise ValueError("题项范围必须对应所选测量。")
        lo, hi = map(number, interval)
        setup.append(f"limits[[{literal(name)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines,
        "# 每行一个变量对。N 为这对变量的有效样本量，p 为双侧原始概率。",
        "# p_used 与 mark 按所有可计算的不重复配对做 Holm 校正。",
        "# lower 和 upper 为逐对 Fisher z 近似区间，未做多重校正。",
        "# Spearman 先取配对有效记录，再取平均秩，采用渐近双侧检验。",
        "# 下载中保留的 True/False 按 1/0 参与相关计算。逻辑列不作均值插补。",
        "# 均值插补可能低估标准误。题项范围仅在均值插补时用于拦截越界值。",
        DECIMAL_SCORE_R,
        CORRELATION_R,
        MATRIX_R,
        *setup,
        f'answer <- desk_pairs(raw,cols,"{method}",level,"{policy}",limits)',
        "pair_table <- answer$pairs",
        "print(pair_table)",
        'if(sum(answer$imputed)>0) print(answer$imputed)',
        'if(sum(answer$excluded)>0) print(answer$excluded)',
        # Compatibility with earlier examples accessing the result of a single pair.
        "results <- lapply(seq_len(nrow(pair_table)),function(i) {",
        "  row <- pair_table[i,]",
        "  list(estimate=row$r,parameter=row$df,p.value=row$p,",
        "       conf.int=c(row$lower,row$upper),p.adjusted=row$p_used,n=row$N)",
        "})",
        "",
    ])
