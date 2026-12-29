"""Calculation code for standalone repeated measures downloads."""

from inspect import getsource

from src.analysis import within_subject

WITHIN_PREP = r'''import pandas as pd


def repeated_analysis(data, measure, level=.95, repeats=0, seed=42,
                      policy="listwise", bounds=None):
    if len(set(measure)) != len(measure) or not data.columns.is_unique:
        raise ValueError("Duplicate column")
    d = data.copy()
    for v in measure:
        values = pd.to_numeric(d[v], errors="coerce").astype(float)
        d[v] = values.where(np.isfinite(values))
    if policy == "listwise":
        d = d.dropna(subset=d.select_dtypes(include="number").columns)
    elif policy == "drop_column":
        if any(d[v].isna().mean() > .5 for v in measure):
            raise ValueError("Missing required column")
    elif policy == "mean_imputation":
        for v in measure:
            if v in (bounds or {}):
                low, high = bounds[v]
                if not np.isfinite([low, high]).all() or low > high:
                    raise ValueError("Invalid measurement range")
                d[v] = d[v].where(d[v].between(low, high))
            d[v] = d[v].fillna(d[v].mean())
    elif policy != "pairwise":
        raise ValueError("Invalid missing policy")
    result = within_test(d[measure], level, repeats, seed)
    sph = result.pop("sphericity") or {}
    result["adjusted"] = int(result["adjusted"])
    for name in ("W", "sphericity_p", "eps_gg", "eps_hf", "p_gg", "p_hf"):
        result[name] = sph.get("p" if name == "sphericity_p" else name)
    return pd.DataFrame([result])
'''

WITHIN_PYTHON = getsource(within_subject) + '\n' + WITHIN_PREP

WITHIN_R = r'''# Each row is one independent subject. A single row index applies to every condition.
row_interval <- function(x, draws, seed, level) {
  had <- exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE)
  if(had) old <- get(".Random.seed",envir=.GlobalEnv)
  on.exit(if(had) assign(".Random.seed",old,envir=.GlobalEnv) else
          rm(".Random.seed",envir=.GlobalEnv),add=TRUE)
  set.seed(seed,kind="Mersenne-Twister")
  n <- nrow(x)
  k <- ncol(x)
  ans <- rep(NA_real_,draws)
  batch <- max(1L,floor(5e5/(n*k)))
  for(start in seq.int(1L,draws,by=batch)) {
    pos <- start:min(draws,start+batch-1L)
    b <- length(pos)
    ids <- floor(runif(n*b)*n)+1L
    sample <- x[ids,,drop=FALSE]
    avg <- matrix(colMeans(matrix(sample,nrow=n)),nrow=b,ncol=k)
    dev <- sweep(avg,1L,rowMeans(avg),"-")
    center <- rep(rowMeans(avg),each=n)
    total <- colSums(matrix(rowSums((sample-center)^2),nrow=n))
    v <- n*rowSums(dev^2)/total
    span <- matrix(sample,nrow=n,ncol=b*k)
    constant <- matrix(colSums(span!=rep(span[1L,],each=n))==0,nrow=b)
    flat <- rowSums(constant)==k & rowSums(avg!=avg[,1L])==0
    v[flat | !is.finite(v)] <- NA_real_
    ans[pos] <- pmax(0,pmin(1,v))
  }
  valid <- sum(is.finite(ans))
  limits <- if(valid>=2) quantile(ans,c((1-level)/2,(1+level)/2),na.rm=TRUE,
                                  type=7,names=FALSE) else c(NA_real_,NA_real_)
  c(limits,valid)
}

within_model <- function(data,measure,level=.95,draws=0L,seed=42L,
                         policy="listwise",bounds=list()) {
  stopifnot(length(measure)>=2,!anyDuplicated(measure),!anyDuplicated(names(data)),
            all(measure %in% names(data)),level>0,level<1,draws==as.integer(draws),
            draws==0 || draws>=2,seed==as.integer(seed),seed>=0)
  for(v in measure) {
    values <- data[[v]]
    if(is.factor(values)) values <- as.character(values)
    values <- suppressWarnings(as.numeric(values))
    values[!is.finite(values)] <- NA_real_
    data[[v]] <- values
  }
  if(policy=="listwise") {
    numeric_vars <- vapply(data,is.numeric,logical(1))
    data <- data[complete.cases(data[,numeric_vars,drop=FALSE]),,drop=FALSE]
  } else if(policy=="drop_column") {
    for(v in measure) stopifnot(mean(is.na(data[[v]]))<=.5)
  } else if(policy=="mean_imputation") {
    for(v in measure) {
      y <- data[[v]]
      limits <- bounds[[v]]
      if(length(limits)) {
        stopifnot(length(limits)==2,all(is.finite(limits)),limits[1]<=limits[2])
        y[y<limits[1] | y>limits[2]] <- NA_real_
      }
      y[is.na(y)] <- mean(y,na.rm=TRUE)
      data[[v]] <- y
    }
  } else stopifnot(policy=="pairwise")
  x <- as.matrix(data[,measure,drop=FALSE])
  x <- x[complete.cases(x),,drop=FALSE]
  n <- nrow(x)
  k <- ncol(x)
  stopifnot(n>=2)
  x <- x-x[1,1]
  d <- k-1L
  # Orthogonal condition contrasts and a multivariate intercept model.
  projected <- x %*% qr.Q(qr(contr.helmert(k)))
  fit <- lm(projected~1)
  ss <- sum(fitted(fit)^2)
  error <- sum(resid(fit)^2)
  subjects <- k*(n-1)*var(rowMeans(x))
  total <- (n*k-1)*var(c(x))
  stopifnot(is.finite(total),error>total*(8*.Machine$double.eps)^2)
  df1 <- d
  df2 <- (n-1)*d
  f <- (ss/df1)/(error/df2)
  p <- pf(f,df1,df2,lower.tail=FALSE)
  W <- sphericity_p <- gg <- hf <- p_gg <- p_hf <- NA_real_
  adjusted <- FALSE
  if(d>1) {
    mat <- cov(projected)
    gg <- max(1/d,min(1,sum(diag(mat))^2/(d*sum(mat^2))))
    denom <- d*(n-1-d*gg)
    hf <- if(denom>0) min(1,max(gg,(n*d*gg-2)/denom)) else 1
    p_gg <- pf(f,df1*gg,df2*gg,lower.tail=FALSE)
    p_hf <- pf(f,df1*hf,df2*hf,lower.tail=FALSE)
    sv <- svd(residuals(fit),nu=0,nv=0)$d
    if(n-1>=d && min(sv)>.Machine$double.eps*max(n,k)*max(sv)) {
      m <- mauchly.test(lm(x~1),X=~1)
      W <- unname(m$statistic)
      sphericity_p <- m$p.value
    }
    adjusted <- !is.finite(sphericity_p) || sphericity_p<.05
  }
  eps <- if(adjusted) gg else 1
  ci <- if(draws>0) row_interval(x,draws,seed,level) else c(NA_real_,NA_real_,0)
  data.frame(n=n,k=k,ss=ss,ss_subject=subjects,ss_error=error,df1=df1,df2=df2,f=f,p=p,
             eta_p=ss/(ss+error),eta_g=ss/total,lower=ci[1],upper=ci[2],valid=ci[3],
             adjusted=as.integer(adjusted),report_df1=df1*eps,report_df2=df2*eps,
             report_p=if(adjusted) p_gg else p,W=W,sphericity_p=sphericity_p,
             eps_gg=gg,eps_hf=hf,p_gg=p_gg,p_hf=p_hf)
}
'''
