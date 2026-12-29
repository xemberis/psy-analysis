"""Reproduce raw Cronbach alpha and each deletion on one complete sample."""

from .correlation_reference import MATRIX_MEAN_R
from .numeric_reference import DECIMAL_SCORE_R

ALPHA_R = r'''alpha_deltas <- function(x) {
  width <- ncol(x)
  largest <- max(abs(x))
  scale <- 1
  while(scale*width<=2^51 && largest<=2^51/(width*scale)) {
    ticks <- round(x*scale)
    if(all(ticks/scale==x)) {
      return(list(z=sweep(ticks,2L,ticks[1L,],"-"),unit=1/scale))
    }
    scale <- scale*10
  }
  unit <- if(largest==0) 1 else 2^min(1023,floor(log2(largest)))
  relative <- x/unit
  list(z=sweep(relative,2L,relative[1L,],"-"),unit=unit)
}
alpha_total <- function(x) {
  total <- correction <- numeric(nrow(x))
  for(j in seq_len(ncol(x))) {
    y <- x[,j]
    tmp <- total+y
    correction <- correction+ifelse(abs(total)>=abs(y),(total-tmp)+y,(y-tmp)+total)
    total <- tmp
  }
  total+correction
}
alpha_values <- function(x,level) {
  n <- nrow(x)
  k <- ncol(x)
  stopifnot(n>=2L,k>=2L,all(is.finite(x)),level>0,level<1)
  scaled <- alpha_deltas(x)
  z <- scaled$z
  total <- alpha_total(z)
  denom <- var(total)
  if(denom<=0) stop("constant item total")
  vars <- apply(z,2L,var)
  value <- min(1,k/(k-1)*(1-sum(vars)/denom))
  q <- (1-level)/2
  ci <- 1-(1-value)*qf(c(1-q,q),n-1,(n-1)*(k-1))
  stopifnot(all(is.finite(c(value,ci))))
  items <- data.frame(item=colnames(x),M=apply(x,2L,matrix_mean),
                      SD=sqrt(vars)*scaled$unit,CITC=NA_real_,deleted=NA_real_,
                      row.names=NULL,stringsAsFactors=FALSE)
  items$SD[!is.finite(items$SD)] <- NA_real_
  for(j in seq_len(k)) {
    others <- total-z[,j]
    if(max(abs(others))<=1e-5*max(abs(z[,j]),abs(total)))
      others <- alpha_total(z[,-j,drop=FALSE])
    other_var <- var(others)
    if(other_var<=0) next
    if(vars[j]>0) items$CITC[j] <- cor(z[,j],others)
    if(k>2L) {
      estimate <- (k-1)/(k-2)*(1-sum(vars[-j])/other_var)
      if(is.finite(estimate)) items$deleted[j] <- min(1,estimate)
    }
  }
  list(N=n,estimate=value,conf.int=ci,items=items,confidence=level)
}
alpha_pairs <- function(raw,cols,level,policy,limits=list()) {
  stopifnot(!anyDuplicated(cols),all(cols %in% names(raw)),
            policy %in% c("listwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  imputed <- excluded <- setNames(integer(length(cols)),cols)
  for(nm in cols) {
    a <- decimal_score(d[[nm]])
    a[!is.finite(a)] <- NA_real_
    if(policy=="mean_imputation") {
      lim <- limits[[nm]]
      if(!is.null(lim)) {
        out <- !is.na(a) & (a<lim[1L] | a>lim[2L])
        excluded[nm] <- sum(out)
        a[out] <- NA_real_
      }
      if(any(!is.na(a))) {
        imputed[nm] <- sum(is.na(a))
        a[is.na(a)] <- matrix_mean(a)
      }
    }
    d[[nm]] <- a
  }
  ans <- alpha_values(as.matrix(d[complete.cases(d),,drop=FALSE]),level)
  ans$imputed <- imputed
  ans$excluded <- excluded
  ans
}'''


def reference_alpha(plan, lines, number, literal):
    options = plan.get("options") or {}
    policy = options.get("missing_strategy", "listwise")
    if policy == "pairwise":
        policy = "listwise"  # The analysis uses one sample for every deletion.
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("请核对 Cronbach α 的缺失处理设置。")
    setup = ["limits <- list()"]
    for name, interval in (options.get("item_ranges") or {}).items():
        if name not in plan["variables"] or len(interval) != 2:
            raise ValueError("题项范围必须对应所选题项。")
        lo, hi = map(number, interval)
        setup.append(f"limits[[{literal(name)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines[2:],
        "# 原始分数 α 和 Feldt 区间。所有删项结果沿用同一批完整作答。",
        "# CITC 为该题和其余题目总分的相关。deleted 为删去该题后剩余量表的 α。",
        "# NA 表示无法估计。保留常量题，不自动反向计分。均值插补可能低估不确定性。",
        DECIMAL_SCORE_R,
        MATRIX_MEAN_R,
        ALPHA_R,
        *setup,
        f'answer <- alpha_pairs(raw,cols,level,"{policy}",limits)',
        "alpha <- answer$estimate",
        "print(answer[c('N','estimate','conf.int','items')],digits=17)",
        "if(sum(answer$imputed)>0) print(answer$imputed)",
        "if(sum(answer$excluded)>0) print(answer$excluded)",
        "",
    ])
