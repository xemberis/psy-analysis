"""Independent R reference for the desk's odd/even split."""

from .correlation_reference import MATRIX_MEAN_R
from .numeric_reference import DECIMAL_SCORE_R

SPLIT_R = r'''half_vector <- function(a) {
  width <- ncol(a)
  largest <- max(abs(a))
  scale <- 1
  delta <- NULL
  while(scale*width<=2^52 && largest<=2^52/(width*scale)) {
    ticks <- round(a*scale)
    if(all(ticks/scale==a)) {
      totals <- rowSums(ticks)
      delta <- totals-totals[1L]
      break
    }
    scale <- scale*10
  }
  if(is.null(delta)) {
    # Accumulate the scores and the negative reference row together.
    # Keep the low-order residual of each addition for the final sum.
    if(largest > .Machine$double.xmax/(4*width)) a <- a/256
    parts <- list()
    for(j in seq_len(2L*width)) {
      x <- if(j<=width) a[,j] else rep(-a[1L,j-width],nrow(a))
      residuals <- list()
      for(y in parts) {
        swap <- abs(x)<abs(y)
        tmp <- x[swap]
        x[swap] <- y[swap]
        y[swap] <- tmp
        hi <- x+y
        lo <- y-(hi-x)
        if(any(lo!=0)) residuals[[length(residuals)+1L]] <- lo
        x <- hi
      }
      parts <- c(residuals,list(x))
    }
    delta <- Reduce(`+`,parts)
  }
  peak <- max(abs(delta))
  if(peak==0) stop("constant half scores")
  y <- delta/peak
  y <- y-sum(y)/length(y)
  y/sqrt(sum(y*y))
}
split_estimates <- function(x,level) {
  n <- nrow(x)
  k <- ncol(x)
  stopifnot(n>=4L,k>=4L,all(is.finite(x)),level>0,level<1)
  u <- half_vector(x[,seq(1L,k,2L),drop=FALSE])
  v <- half_vector(x[,seq(2L,k,2L),drop=FALSE])
  minus <- sum((u-v)^2)
  plus <- sum((u+v)^2)
  if(plus <= (16*.Machine$double.eps)^2) stop("undefined Spearman-Brown: reversed halves")
  if(minus==0) return(list(N=n,r=1,estimate=1,conf.int=c(1,1),raw.int=c(1,1)))
  ratio <- minus/plus
  radius <- qnorm((1-level)/2,lower.tail=FALSE)/sqrt(n-3)
  z <- -log(ratio)/2+c(-radius,radius)
  list(N=n,r=(plus-minus)/(plus+minus),estimate=1-ratio,
       conf.int=-expm1(-2*z),raw.int=tanh(z))
}
split_pairs <- function(raw,cols,level,policy,limits=list()) {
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
  ans <- split_estimates(as.matrix(d[complete.cases(d),,drop=FALSE]),level)
  ans$imputed <- imputed
  ans$excluded <- excluded
  ans
}'''


def reference_split(plan, lines, number, literal):
    options = plan.get("options") or {}
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("请核对分半信度的缺失处理设置。")
    setup = ["limits <- list()"]
    for name, interval in (options.get("item_ranges") or {}).items():
        if name not in plan["variables"] or len(interval) != 2:
            raise ValueError("题项范围必须对应所选题项。")
        lo, hi = map(number, interval)
        setup.append(f"limits[[{literal(name)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines[2:],
        "# 按选入顺序奇偶分半。r 为原始相关，estimate 为 Spearman-Brown 校正值。",
        "# 对 Fisher z 近似区间进行同样的校正。奇数题时两半不等长，结果仅供参考。",
        "# 取值范围仅在均值插补时生效。插补可能低估不确定性。",
        DECIMAL_SCORE_R,
        MATRIX_MEAN_R,
        SPLIT_R,
        *setup,
        f'answer <- split_pairs(raw,cols,level,"{policy}",limits)',
        "print(answer[c('N','r','estimate','conf.int')],digits=17)",
        "if(sum(answer$imputed)>0) print(answer$imputed)",
        "if(sum(answer$excluded)>0) print(answer$excluded)",
        "",
    ])
