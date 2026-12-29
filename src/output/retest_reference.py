"""Base R reference for two paired test administrations."""

RETEST_R = r'''retest_pairs <- function(raw,cols,level=.95,missing="listwise") {
  stopifnot(length(cols)==2L, !anyDuplicated(cols), !anyDuplicated(names(raw)),
            all(cols %in% names(raw)), missing %in% c("listwise","error"),
            length(level)==1L, is.finite(level), level>0, level<1)
  block <- raw[,cols,drop=FALSE]
  for(nm in cols) {
    v <- suppressWarnings(as.numeric(block[[nm]]))
    v[!is.finite(v)] <- NA_real_
    block[[nm]] <- v
  }
  valid <- complete.cases(block)
  if(missing=="error" && any(!valid)) stop("Missing or non-finite scores")
  block <- block[valid,,drop=FALSE]
  n <- nrow(block)
  if(n<10L) stop("At least ten complete pairs are required")
  center <- function(x) {
    u <- x-x[1]
    if(any(!is.finite(u))) u <- x/2-x[1]/2
    scale <- max(abs(u))
    if(!is.finite(scale) || scale==0) stop("At least one score is constant")
    u/scale
  }
  x <- center(block[[1]])
  y <- center(block[[2]])
  if(all(x==y) || all(x== -y)) {
    r <- if(all(x==y)) 1 else -1
    p <- 0
    ci <- c(r,r)
  } else {
    fit <- cor.test(x,y,method="pearson",conf.level=level)
    r <- unname(fit$estimate)
    p <- fit$p.value
    ci <- unname(fit$conf.int)
  }
  list(estimate=r,conf.int=ci,p.value=p,parameter=n-2L,N=n,excluded=sum(!valid),level=level)
}'''


def reference_retest(plan, lines):
    opts = plan.get("options") or {}
    policy = opts.get("missing", "listwise")
    if (
        policy not in ("listwise", "error") or set(opts) - {"missing", "confidence"}
        or len(plan["variables"]) != 2 or plan.get("groups")
    ):
        raise ValueError("重测信度需要同一被试的两列测量和有效的缺失处理选项。")
    return "\n".join([
        *lines,
        "# 每行同一被试。两次测量至少需要 10 对有效分数，按记录设置排除或拒绝无效值。",
        "# 先减去各列的固定基点再缩放，避免量纲和平移污染 Pearson r 与 Fisher z 区间。",
        "# r 反映相对排序的稳定性。两批得分即使有系统性差距，也可能高度相关。",
        RETEST_R,
        f'answer <- retest_pairs(raw,cols,level,"{policy}")',
        "results <- list(answer)",
        "print(answer)",
        "",
    ])
