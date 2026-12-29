"""One prespecified partial correlation and the matching independent R download."""

import importlib.metadata
import json
from dataclasses import asdict

PARTIAL_R = r'''# Regress both targets on the same rows and covariates. One prespecified test.
selected_partial <- function(raw,cols,level=.95,policy="listwise",bounds=list()) {
  stopifnot(length(cols)>=3L,!anyDuplicated(cols),!anyDuplicated(names(raw)),
            all(cols %in% names(raw)),is.finite(level),0<level,level<1,
            policy %in% c("listwise","pairwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  imputed <- 0L
  for(k in cols) {
    v <- d[[k]]
    x <- suppressWarnings(as.numeric(v))
    stopifnot(all(is.na(v) | !is.na(x)))
    x[!is.finite(x)] <- NA_real_
    if(policy=="mean_imputation") {
      if(!is.null(bounds[[k]])) {
        b <- bounds[[k]]
        stopifnot(length(b)==2L,all(is.finite(b)),b[1]<b[2])
        x[!is.na(x) & (x<b[1] | x>b[2])] <- NA_real_
      }
      stopifnot(any(!is.na(x)))
      imputed <- imputed+sum(is.na(x))
      x[is.na(x)] <- mean(x,na.rm=TRUE)
    }
    d[[k]] <- x
  }
  z <- as.matrix(d[complete.cases(d),,drop=FALSE])
  n <- nrow(z)
  q <- ncol(z)-2L
  df <- n-q-2L
  if(df<1L) stop("Not enough joint observations")
  # Independent QR fit, invariant to units, translations and control ordering.
  z <- sweep(z,2,z[1,],"-")
  z <- sweep(z,2,colMeans(z),"-")
  sizes <- apply(abs(z),2,max)
  if(any(!is.finite(sizes)) || any(sizes==0)) stop("Invalid or constant column")
  z <- sweep(z,2,sizes,"/")
  z <- sweep(z,2,sqrt(colSums(z^2)),"/")
  fit <- lm.fit(cbind(1,z[,-c(1,2),drop=FALSE]),z[,1:2,drop=FALSE],
                tol=.Machine$double.eps*max(dim(z)))
  if(fit$rank<q+1L) stop("Collinear control columns")
  e <- fit$residuals
  if(any(sqrt(colSums(e^2))<=.Machine$double.eps*max(dim(z))*sqrt(sum(z^2))))
    stop("No residual variation in target")
  r <- cor(e[,1],e[,2])
  p <- if(abs(r)==1) 0 else 2*pt(-abs(r)*sqrt(df/((1-r)*(1+r))),df)
  ci <- c(NA_real_,NA_real_)
  if(df>1L) ci <- tanh(atanh(r)+c(-1,1)*qnorm((1+level)/2)/sqrt(df-1))
  data.frame(n=n,controls=q,df=df,r=r,p_value=p,ci_lower=ci[1],ci_upper=ci[2],
             confidence=level,imputed=imputed,row.names=NULL)
}'''


def reference_partial(plan, lines, number, literal):
    options = plan.get("options", {})
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "pairwise", "mean_imputation"):
        raise ValueError("请核对偏相关缺失设置。")
    setup = ["limits <- list()"]
    for field, interval in (options.get("item_ranges") or {}).items():
        if field not in plan["variables"] or len(interval) != 2:
            raise ValueError("题项范围必须对应所选测量。")
        lo, hi = map(number, interval)
        setup.append(f"limits[[{literal(field)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines,
        "# 仅检验前两列的偏相关，其余各列共同作为控制变量。",
        "# 先对全体所选列取共同有效行，再同时拟合两列残差。",
        "# 检验自由度为 N 减控制变量数再减 2。区间为 Fisher z 近似。",
        PARTIAL_R,
        *setup,
        f'answer <- selected_partial(raw,cols,level,"{policy}",limits)',
        "ans <- answer$r",
        "print(cols[1:2])",
        "print(cols[-c(1,2)])",
        "print(answer)",
        "",
    ])


def analyze_partial(source, plan, execution, definition):
    """Keep the desk's one requested hypothesis separate from a full matrix."""
    from src.analysis.correlation import _stars
    from src.analysis.data_quality import handle_missing
    from src.analysis.descriptive import descriptive_stats
    from src.analysis.selected_partial import selected_partial
    from src.output.correlation_audit import probability_text

    from .engine import _table
    from .publication import correlation_result_text

    targets = plan["variables"]
    controls = execution.covariates
    columns = [*targets, *controls]
    requested = execution.missing_strategy
    strategy = "mean_imputation" if requested == "mean_imputation" else "listwise"
    block, meta = handle_missing(
        source[columns].astype(float), numeric_cols=columns, strategy=strategy,
        selected_columns=columns, item_ranges=execution.item_ranges,
    )
    block = block.dropna()
    fit = selected_partial(block.to_numpy(dtype=float), execution.confidence_level)
    n = fit["n"]
    level = f'{100 * fit["confidence"]:g}%'
    p = fit["p_value"]
    pairs = {
        "title": "逐对相关结果",
        "columns": [
            "变量 1", "变量 2", "使用 N", "相关系数", "原始 p（未校正）",
            "显著性标记（未校正）", f"{level} CI 下限", f"{level} CI 上限", "控制变量", "df",
        ],
        "rows": [[
            *targets, n, fit["r"], probability_text(p), _stars(p), fit["ci_lower"],
            fit["ci_upper"], "、".join(controls), fit["df"],
        ]],
    }
    notes = []
    if strategy == "mean_imputation":
        description = meta["description_zh"]
        if meta.get("imputed_cells"):
            notes.append("均值插补可能低估标准误，区间没有计入插补的不确定性。")
    else:
        description = (
            f"偏相关使用目标和控制变量的共同有效记录。原有 {len(source)} 行，"
            f"排除 {len(source) - n} 行，保留 {n} 行。"
        )
        if requested == "pairwise":
            description += "所选的两个目标需要在同一批样本上控制全部协变量。"
    if fit["ci_lower"] is None:
        notes.append("控制后仅剩 1 个检验自由度，不能计算 Fisher z 区间。")
    notes.append("仅检验指定的目标关系。星号按原始 p < .05、.01、.001 标记，区间按所选置信水平计算。")
    result = {
        "title": definition["label"],
        "n": n,
        "n_range": [n, n],
        "unit": "观测",
        "tables": [_table("描述统计", descriptive_stats(block)), pairs],
        "method": "partial_corr",
        "canonical_method_id": "partial_corr",
        "settings": asdict(execution),
        "statistics": fit,
        "preprocessing": {
            "n_before": len(source),
            "n_after": n,
            "rows_removed": len(source) - n,
            "description_zh": description,
            "imputed_cells": meta.get("imputed_cells", {}),
            "oob_intercepted": meta.get("oob_intercepted", {}),
        },
        "warnings": notes,
        "precision": "系数、p 和置信区间按未舍入数值计算。表中 p 单独格式化显示。",
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy")},
        "schema": "psy-desk/aggregate-result/v1",
    }
    result["summary"] = correlation_result_text(result, plan)
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result
