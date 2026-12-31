"""Numerical routines shared with the standalone two-factor scripts."""

from inspect import getsource

from src.analysis.eta_interval import eta_limits
from src.analysis.factorial_math import factorial_test
from src.analysis.group_sample import welch_pair

from .t_reference import WELCH_PAIR_R

FACTORIAL_PREP = r'''import numpy as np
import pandas as pd

def two_factor(data, measure, a, b, level=.95, policy="listwise", bounds=None, sizes=None):
    tags = (measure, a, b)
    if len(set(tags)) != 3 or not data.columns.is_unique:
        raise ValueError("Invalid columns")
    table = data.copy()
    numeric = table.select_dtypes(include="number").columns.tolist()
    if policy == "listwise":
        table = table.dropna(subset=numeric)
    elif policy == "drop_column":
        if any(table[c].isna().mean() > .5 for c in tags if c in numeric):
            raise ValueError("Required column removed")
    elif policy not in ("mean_imputation", "pairwise"):
        raise ValueError("Unknown missing policy")
    for group in (a,b):
        g = table[group]
        known = g.notna() & g.map(lambda x: bool(x.strip()) if isinstance(x, str)
                                  else not isinstance(x, (float, np.floating)) or np.isfinite(x))
        table = table.loc[known]
    x = pd.to_numeric(table[measure], errors="coerce").astype(float)
    if policy == "mean_imputation" and measure in numeric:
        if bounds is not None:
            lo, hi = bounds
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Invalid measurement range")
            x = x.where(x.between(lo, hi))
        average = x.mean()
        if np.isfinite(average):
            x = x.fillna(average)
    main, pairs, cells = factorial_test(x, table[a], table[b], level, eta_limits)
    if sizes is not None and sorted(map(len,cells)) != sizes:
        raise ValueError("各组样本量与原分析不符，请核对分组与缺失标记")
    return pd.DataFrame(main), pd.DataFrame(pairs)
'''
FACTORIAL_PYTHON = "\n\n".join((
    getsource(eta_limits), getsource(welch_pair), getsource(factorial_test), FACTORIAL_PREP,
))

FACTORIAL_R = WELCH_PAIR_R + r'''# Independent inversion via a Poisson mixture of central beta CDFs.
eta_limits <- function(f,v1,v2,level,nobs) {
  if(f<=0) return(c(NA_real_,NA_real_))
  u <- 1/(1+v2/(f*v1))
  prob <- function(delta) {
    if(delta==0) return(pf(f,v1,v2))
    mu <- delta/2
    lim <- qpois(c(1e-14,1-1e-14),mu)
    if(!all(is.finite(lim)) || diff(lim)>2e5) stop("Noncentrality out of range")
    j <- seq(lim[1],lim[2],by=1)
    sum(dpois(j,mu)*pbeta(u,v1/2+j,v2/2))
  }
  endpoint <- function(target) {
    if(prob(0)<=target) return(0)
    upper <- max(1,f*v1)
    while(prob(upper)>target) upper <- upper*2
    nc <- uniroot(function(x) prob(x)-target,c(0,upper),tol=1e-10)$root
    nc/(nc+nobs)
  }
  tail <- (1-level)/2
  limits <- c(endpoint(1-tail),endpoint(tail))
  if(round(limits[2],3)>0) limits else c(NA_real_,NA_real_)
}

two_factor <- function(data,measure,a,b,level=.95,policy="listwise",bounds=NULL,sizes=NULL) {
  tags <- c(measure,a,b)
  stopifnot(!anyDuplicated(tags),all(tags %in% names(data)),!anyDuplicated(names(data)),
            level>0,level<1)
  numeric_vars <- names(data)[vapply(data,is.numeric,logical(1))]
  if(policy=="listwise") {
    if(length(numeric_vars)) data <- data[complete.cases(data[,numeric_vars,drop=FALSE]),,drop=FALSE]
  } else if(policy=="drop_column") {
    for(v in intersect(tags,numeric_vars)) stopifnot(mean(is.na(data[[v]]))<=.5)
  } else stopifnot(policy %in% c("mean_imputation","pairwise"))
  ok <- function(v) {
    valid <- !is.na(v) & nzchar(trimws(as.character(v),whitespace="[\\h\\v]"))
    if(is.numeric(v)) valid <- valid & is.finite(v)
    valid
  }
  data <- data[ok(data[[a]]) & ok(data[[b]]),,drop=FALSE]
  values <- data[[measure]]
  if(is.factor(values)) values <- as.character(values)
  y <- suppressWarnings(as.numeric(values))
  if(policy=="mean_imputation" && measure %in% numeric_vars) {
    if(!is.null(bounds)) {
      stopifnot(length(bounds)==2,all(is.finite(bounds)),bounds[1]<=bounds[2])
      y[y<bounds[1] | y>bounds[2]] <- NA_real_
    }
    average <- mean(y,na.rm=TRUE)
    if(is.finite(average)) y[is.na(y)] <- average
  }
  valid <- is.finite(y)
  factor_for <- function(v) {
    v <- enc2utf8(as.character(v[valid]))
    factor(v,levels=sort(unique(v),method="radix"))
  }
  A <- factor_for(data[[a]])
  B <- factor_for(data[[b]])
  y <- y[valid]
  n <- length(y)
  stopifnot(nlevels(A)>=2,nlevels(B)>=2,nlevels(A)*nlevels(B)<n,all(table(A,B)>0))
  if(!is.null(sizes)) stopifnot(identical(as.integer(sort(as.vector(table(A,B)))),as.integer(sizes)))
  observed <- y
  y <- observed-observed[1]
  stopifnot(any(vapply(split(y,list(A,B)),function(z) diff(range(z))>0,logical(1))))
  X <- model.matrix(~ A*B,contrasts.arg=list(A=contr.sum,B=contr.sum))
  full <- lm.fit(X,y)
  err <- sum(full$residuals^2)
  ed <- n-full$rank
  stopifnot(err>0,ed>0,full$rank==ncol(X))
  result <- do.call(rbind,lapply(1:3,function(k) {
    keep <- attr(X,"assign")!=k
    reduced <- lm.fit(X[,keep,drop=FALSE],y)
    df <- sum(!keep)
    ss <- sum((reduced$residuals-full$residuals)^2)
    f <- (ss/df)/(err/ed)
    p <- pf(f,df,ed,lower.tail=FALSE)
    ci <- eta_limits(f,df,ed,level,n)
    data.frame(term=c("A","B","AB")[k],n=n,ss=ss,df=df,ms=ss/df,F=f,p=p,
               eta=ss/(ss+err),low=ci[1],high=ci[2])
  }))
  result <- rbind(result,data.frame(term="error",n=n,ss=err,df=ed,ms=err/ed,
                      F=NA_real_,p=NA_real_,eta=NA_real_,low=NA_real_,high=NA_real_))
  comparisons <- data.frame()
  if(result$p[3]<.05) for(z in levels(B)) {
    family <- data.frame()
    for(pair in combn(levels(A),2,simplify=FALSE)) {
      u <- observed[A==pair[1] & B==z]
      v <- observed[A==pair[2] & B==z]
      tt <- welch_pair(u,v)
      if(is.null(tt)) next
      family <- rbind(family,data.frame(fixed=z,first=pair[1],second=pair[2],
                      diff=tt$diff,t=tt$t,df=tt$df,p=tt$p))
    }
    if(nrow(family)) {
      family$holm <- p.adjust(family$p,"holm")
      comparisons <- rbind(comparisons,family)
    }
  }
  list(result=result,pairs=comparisons)
}
'''
