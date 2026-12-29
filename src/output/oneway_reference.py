"""Standalone implementations included with one-way analysis downloads."""

from inspect import getsource

from src.analysis.eta_interval import eta_limits
from src.analysis.oneway_math import oneway_statistics

ONEWAY_PYTHON = r'''from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway


{ETA_LIMITS}

{ONEWAY_CORE}

def one_factor(data, measure, group, welch=False, level=.95, policy="listwise", bounds=None,
               sizes=None, group_order=None):
    if not 0 < level < 1 or measure == group or not data.columns.is_unique:
        raise ValueError("Invalid confidence or columns")
    table = data.copy()
    numeric = table.select_dtypes(include="number").columns.tolist()
    if policy == "listwise":
        table = table.dropna(subset=numeric)
    elif policy == "drop_column":
        if any(table[c].isna().mean() > .5 for c in (measure, group) if c in numeric):
            raise ValueError("Required column removed")
    elif policy not in ("mean_imputation", "pairwise"):
        raise ValueError("Unknown missing policy")
    g = table[group]
    known = g.notna() & g.map(lambda x: bool(x.strip()) if isinstance(x, str)
                              else not isinstance(x, (float, np.floating)) or np.isfinite(x))
    table = table.loc[known, [measure, group]].copy()
    x = pd.to_numeric(table[measure], errors="coerce").astype(float)
    x = x.where(np.isfinite(x))
    if policy == "mean_imputation" and measure in numeric:
        if bounds is not None:
            lo, hi = bounds
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Invalid measurement range")
            x = x.where(x.between(lo, hi))
        average = x.mean()
        if np.isfinite(average):
            x = x.fillna(average)
    table[measure] = x.where(np.isfinite(x))
    table = table.dropna(subset=[measure])
    samples = [(str(key), t[measure].to_numpy()) for key,t in table.groupby(group, observed=True, sort=group_order is None)]
    if sizes is not None and sorted(len(x) for _, x in samples) != sizes:
        raise ValueError("各组样本量与原分析不符，请核对分组与缺失标记")
    if group_order == "number":
        from decimal import Decimal
        samples.sort(key=lambda pair: Decimal(pair[0]))
    elif group_order == "text":
        samples.sort(key=lambda pair: pair[0])
    elif isinstance(group_order, list):
        samples = [samples[i-1] for i in group_order]
    n, k = len(table), len(samples)
    if k < 2 or n <= k:
        raise ValueError("Not enough observations or groups")
    names, groups = zip(*samples)
    result, rows = oneway_statistics(groups, names, welch, level)
    return result, pd.DataFrame(rows,columns=["first","second","difference","se","df","p_adj","method"])
'''.replace("{ETA_LIMITS}", getsource(eta_limits)).replace("{ONEWAY_CORE}", getsource(oneway_statistics))

ONEWAY_R = r'''# Independent inversion via a Poisson mixture of central beta CDFs.
eta_limits <- function(f,v1,v2,level) {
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
    nc/(nc+v1+v2+1)
  }
  tail <- (1-level)/2
  limits <- c(endpoint(1-tail),endpoint(tail))
  if(round(limits[2],3)>0) limits else c(NA_real_,NA_real_)
}

# Average the known-variance range tail over the independent residual variance.
range_tail <- function(q,k,df) {
  if(q==0) return(1)
  if(df>=1000) return(ptukey(q,k,df,lower.tail=FALSE))
  f <- function(s) ptukey(q*s,k,Inf,lower.tail=FALSE)*dchisq(df*s*s,df)*2*df*s
  upper <- min(16/q,sqrt(qchisq(1-1e-13,df)/df))
  limit <- integrate(f,0,upper,abs.tol=2e-11,rel.tol=2e-9,subdivisions=200L)$value
  max(0,min(1,limit))
}

one_factor <- function(data,measure,group,welch=FALSE,level=.95,policy="listwise",bounds=NULL,group_order=NULL,sizes=NULL) {
  stopifnot(level>0,level<1,measure!=group,!anyDuplicated(names(data)),
            all(c(measure,group) %in% names(data)))
  nums <- names(data)[vapply(data,is.numeric,logical(1))]
  if(policy=="listwise") {
    if(length(nums)) data <- data[complete.cases(data[,nums,drop=FALSE]),,drop=FALSE]
  } else if(policy=="drop_column") {
    for(id in intersect(nums,c(measure,group))) stopifnot(mean(is.na(data[[id]]))<=.5)
  } else stopifnot(policy %in% c("pairwise","mean_imputation"))
  g <- data[[group]]
  valid <- !is.na(g) & nzchar(trimws(as.character(g),whitespace="[\\h\\v]"))
  if(is.numeric(g)) valid <- valid & is.finite(g)
  g <- g[valid]
  x <- data[[measure]][valid]
  if(is.factor(x)) x <- as.character(x)
  x <- suppressWarnings(as.numeric(x))
  x[!is.finite(x)] <- NA_real_
  if(policy=="mean_imputation" && measure %in% nums) {
    if(!is.null(bounds)) {
      stopifnot(all(is.finite(bounds)),length(bounds)==2L,bounds[1]<=bounds[2])
      x[x<bounds[1] | x>bounds[2]] <- NA_real_
    }
    avg <- mean(x,na.rm=TRUE)
    if(is.finite(avg)) x[is.na(x)] <- avg
  }
  g <- g[is.finite(x)]
  x <- x[is.finite(x)]
  stopifnot(length(x)>0)
  x <- x-(max(0,min(x))+min(0,max(x)))
  if(is.null(group_order)) {
    labels <- if(is.numeric(g)) sort(unique(g)) else sort(unique(enc2utf8(as.character(g))),method="radix")
  } else {
    labels <- unique(as.character(g))
    if(identical(group_order,"number")) {
      codes <- suppressWarnings(as.numeric(labels))
      stopifnot(all(is.finite(codes)),!anyDuplicated(codes))
      labels <- labels[order(codes)]
    } else if(identical(group_order,"text")) {
      labels <- sort(enc2utf8(labels),method="radix")
    } else {
      stopifnot(is.numeric(group_order),length(group_order)==length(labels),
                setequal(group_order,seq_along(labels)))
      labels <- labels[group_order]
    }
  }
  g <- factor(g,levels=labels)
  groups <- split(x,g)
  if(!is.null(sizes)) stopifnot(identical(as.integer(sort(lengths(groups))),as.integer(sizes)))
  n <- length(x)
  k <- length(groups)
  sizes <- lengths(groups)
  means <- vapply(groups,mean,numeric(1))
  variances <- vapply(groups,var,numeric(1))
  stopifnot(k>=2,n>k,any(variances>0,na.rm=TRUE))
  sb <- sum(sizes*(means-mean(x))^2)
  st <- sum((x-mean(x))^2)
  residual <- sum(vapply(groups,function(z) sum((z-mean(z))^2),numeric(1)))
  if(welch) {
    stopifnot(all(sizes>=2),all(variances>0),all(is.finite(variances)))
    fit <- oneway.test(x~g,var.equal=FALSE)
    f <- as.numeric(fit$statistic)
    df1 <- as.numeric(fit$parameter[1])
    df2 <- as.numeric(fit$parameter[2])
    p <- fit$p.value
    ci <- c(NA_real_,NA_real_)
  } else {
    tab <- anova(lm(x~g))
    f <- tab[1,"F value"]
    p <- tab[1,"Pr(>F)"]
    df1 <- tab[1,"Df"]
    df2 <- tab[2,"Df"]
    if(sb==0) {f <- 0; p <- 1}
    ci <- eta_limits(f,df1,df2,level)
  }
  stopifnot(all(is.finite(c(f,p,df1,df2,sb,st))),st>0)
  main <- data.frame(n=n,k=k,welch=welch,df1=df1,df2=df2,F=f,p=p,eta2=sb/st,
                     confidence=level,eta_low=ci[1],eta_high=ci[2],ssb=sb,sst=st,ssw=residual)
  post <- data.frame()
  if(k>2 && p<.05) {
    pairs <- combn(seq_len(k),2,simplify=FALSE)
    post <- do.call(rbind,lapply(pairs,function(ij) {
      i <- ij[1]; j <- ij[2]
      diff <- unname(means[i]-means[j])
      if(welch) {
        weights <- variances[ij]/sizes[ij]
        se <- sqrt(sum(weights))
        df <- 1/sum((weights/sum(weights))^2/(sizes[ij]-1))
      } else {
        se <- sqrt(residual/(n-k)*sum(1/sizes[ij]))
        df <- n-k
      }
      pv <- range_tail(sqrt(2)*abs(diff)/se,k,df)
      data.frame(first=names(groups)[i],second=names(groups)[j],difference=diff,se=se,df=df,
                 p_adj=pv,method=if(welch) "Games-Howell" else "Tukey HSD",row.names=NULL)
    }))
  }
  list(result=main,post_hoc=post,test=if(welch) fit else list(tab),counts=sizes,groups=g)
}
'''
