"""Standalone numerical routines embedded in downloaded t-test scripts."""

from inspect import getsource

from src.analysis.t_interval import standardized_ci

WELCH_PAIR_R = r'''# Compare two groups only when their standard error is estimable.
welch_pair <- function(left,right) {
  n <- length(left)
  m <- length(right)
  if(min(n,m)<2) return(NULL)
  a <- left-left[1]
  b <- right-right[1]
  vx <- var(a)
  vy <- var(b)
  u <- vx/n
  v <- vy/m
  se2 <- u+v
  if(!is.finite(se2) || se2<=0) return(NULL)
  df <- 1/((u/se2)^2/(n-1)+(v/se2)^2/(m-1))
  difference <- (left[1]-right[1])+(mean(a)-mean(b))
  statistic <- difference/sqrt(se2)
  list(diff=difference,t=statistic,df=df,p=2*pt(abs(statistic),df,lower.tail=FALSE),vx=vx,vy=vy)
}

'''


T_PYTHON = r'''import math
import numpy as np
import pandas as pd
from scipy import stats


{STANDARDIZED_CI}

def t_contrast(frame, kind, columns, group=None, mu=0, confidence=.95,
               missing="listwise", bounds=None, sizes=None, ascending=None):
    """Two-sided contrasts. Preserve the original order of groups and columns."""
    grouped = kind == "independent"
    paired = kind == "paired"
    if kind not in ("independent", "paired", "one_sample"):
        raise ValueError("Unknown contrast")
    required = list(columns) + ([group] if grouped else [])
    if (not frame.columns.is_unique or len(columns) != (2 if paired else 1)
            or len(set(required)) != len(required) or not set(required) <= set(frame)):
        raise ValueError("Check column names and roles")
    if not 0 < confidence < 1 or not math.isfinite(mu):
        raise ValueError("Invalid confidence or null mean")
    table = frame.copy()
    numeric = table.select_dtypes(include="number").columns.tolist()
    if missing == "listwise":
        table = table.dropna(subset=numeric)
    elif missing == "drop_column":
        if any(table[v].isna().mean() > .5 for v in required if v in numeric):
            raise ValueError("A required column was dropped")
    elif missing not in ("mean_imputation", "pairwise"):
        raise ValueError("Unknown missing value policy")
    n_input = len(table)
    if grouped:
        g = table[group]
        valid = g.notna() & g.map(lambda x: bool(x.strip()) if isinstance(x, str)
                                  else not isinstance(x, (float, np.floating)) or np.isfinite(x))
        table = table.loc[valid].copy()
        if missing == "mean_imputation":
            n_input = len(table)
    for col in columns:
        x = pd.to_numeric(table[col], errors="coerce").astype(float)
        if missing == "mean_imputation" and col in numeric:
            if bounds and col in bounds:
                lo, hi = bounds[col]
                if not (np.isfinite([lo, hi]).all() and lo <= hi):
                    raise ValueError("Invalid bounds")
                x = x.where(x.between(lo, hi))
            average = x.mean()
            if np.isfinite(average):
                x = x.fillna(average)
        table[col] = x.where(np.isfinite(x))
    levels = table[group].unique() if grouped else []
    clean = table.dropna(subset=columns)
    welch = False
    if grouped:
        observed = set(clean[group])
        levels = [v for v in levels if v in observed]
        if len(levels) != 2:
            raise ValueError("Two groups required")
        if ascending is not None and (str(levels[0]) < str(levels[1])) != ascending:
            raise ValueError("分组顺序与原分析不符，请使用原始行序")
        x, y = [clean.loc[clean[group].eq(v), columns[0]].to_numpy() for v in levels]
        a, b = len(x), len(y)
        if sizes is not None and [a, b] != sizes:
            raise ValueError("分组人数或组别先后顺序与原分析不符")
        if min(a, b) < 2 or (np.ptp(x) == 0 and np.ptp(y) == 0):
            raise ValueError("Insufficient within-group variation or observations")
        origin = max(0., min(x.min(), y.min())) + min(0., max(x.max(), y.max()))
        x, y = x - origin, y - origin
        with np.errstate(invalid="ignore", divide="ignore"):
            lev = stats.levene(x, y, center="median")
        welch = not (np.isfinite(lev).all() and lev.pvalue > .05)
        fit = stats.ttest_ind(x, y, equal_var=not welch)
        difference = x.mean() - y.mean()
        spread = np.sqrt(((a-1)*x.var(ddof=1) + (b-1)*y.var(ddof=1)) / (a+b-2))
        scale = np.sqrt(a*b / (a+b))
        label = f"{levels[0]} − {levels[1]}"
        n = a+b
    else:
        x = clean[columns[0]].to_numpy()
        origin = 0. if paired or not len(x) else max(0., x.min()) + min(0., x.max())
        x = x - origin
        y = clean[columns[1]].to_numpy() if paired else mu - origin
        delta = x - y
        n = len(delta)
        if n < 2 or np.ptp(delta) == 0:
            raise ValueError("Insufficient observations or no variation")
        fit = stats.ttest_rel(x, y) if paired else stats.ttest_1samp(x, y)
        difference = delta.mean() if paired else x.mean()-y
        spread = (delta if paired else x).std(ddof=1)
        scale = np.sqrt(n)
        label = f"{columns[0]} − {columns[1] if paired else mu}"
    effect = difference / spread
    if kind == "one_sample":
        half = stats.t.ppf((1+confidence)/2, fit.df)*spread/scale
        lo, hi = difference - half, difference + half
    else:
        lo, hi = fit.confidence_interval(confidence_level=confidence)
    if not np.isfinite([fit.statistic, fit.df, fit.pvalue, difference, effect, lo, hi]).all():
        raise ValueError("Non-finite contrast")
    ci = (None, None) if welch else standardized_ci(effect * scale, fit.df, scale, confidence)
    return dict(comparison=label, n_input=n_input, n_used=n, welch=welch,
                confidence=confidence, t=float(fit.statistic), df=float(fit.df),
                p=float(fit.pvalue), difference=float(difference), low=float(lo), high=float(hi),
                measure="dz" if paired else "d", effect=float(effect),
                effect_low=ci[0], effect_high=ci[1])
'''.replace("{STANDARDIZED_CI}", getsource(standardized_ci))

T_R = r'''# Invert the noncentral t distribution. For large noncentralities integrate
# over a standard normal and evaluate the conditional chi-square tail.
standardized_ci <- function(t, df, scale, confidence) {
  tail <- (1-confidence)/2
  cdf <- function(d) {
    if(t == 0) return(pnorm(-d))
    if(abs(d) < 26 && abs(t) < 20) return(suppressWarnings(pt(t, df, ncp=d)))
    z <- sign(t)*d
    f <- function(u) dnorm(u)*pchisq(df*(pmax(0,u+z)/abs(t))^2,df,lower.tail=FALSE)
    p <- integrate(f, -10, 10, abs.tol=2e-11, rel.tol=2e-10, subdivisions=300L)$value
    if(t>0) p else 1-p
  }
  span <- max(12, 5*abs(t))
  vapply(c(1-tail,tail), function(target)
    uniroot(function(d) cdf(d)-target, c(-span,span), tol=2e-10)$root/scale, numeric(1))
}

t_contrast <- function(frame, kind, columns, group=NULL, mu=0, confidence=.95,
                       missing="listwise", bounds=list(), sizes=NULL, ascending=NULL) {
  grouped <- kind=="independent"
  paired <- kind=="paired"
  required <- c(columns, if(grouped) group)
  stopifnot(kind %in% c("independent","paired","one_sample"),
            !anyDuplicated(names(frame)), !anyDuplicated(required),
            length(columns)==(if(paired) 2L else 1L), all(required %in% names(frame)),
            !grouped || length(group)==1L, 0 < confidence, confidence < 1, is.finite(mu))
  numeric_names <- names(frame)[vapply(frame,is.numeric,logical(1))]
  if(missing=="listwise") {
    if(length(numeric_names)) frame <- frame[complete.cases(frame[,numeric_names,drop=FALSE]),,drop=FALSE]
  } else if(missing=="drop_column") {
    for(k in intersect(numeric_names,required)) stopifnot(mean(is.na(frame[[k]]))<=.5)
  } else stopifnot(missing %in% c("mean_imputation","pairwise"))
  n_input <- nrow(frame)
  if(grouped) {
    g <- frame[[group]]
    ok <- !is.na(g) & nzchar(trimws(as.character(g),whitespace="[\\h\\v]"))
    if(is.numeric(g)) ok <- ok & is.finite(g)
    frame <- frame[ok,,drop=FALSE]
    if(missing=="mean_imputation") n_input <- nrow(frame)
    lev <- unique(frame[[group]])
  }
  for(k in columns) {
    x <- frame[[k]]
    if(!is.numeric(x) && !is.logical(x)) x <- as.character(x)
    x <- suppressWarnings(as.numeric(x))
    if(missing=="mean_imputation" && k %in% numeric_names) {
      if(!is.null(bounds[[k]])) {
        b <- bounds[[k]]
        stopifnot(length(b)==2L, all(is.finite(b)), b[1]<=b[2])
        x[x<b[1] | x>b[2]] <- NA_real_
      }
      avg <- mean(x,na.rm=TRUE)
      if(is.finite(avg)) x[is.na(x)] <- avg
    }
    x[!is.finite(x)] <- NA_real_
    frame[[k]] <- x
  }
  frame <- frame[complete.cases(frame[,columns,drop=FALSE]),,drop=FALSE]
  n <- nrow(frame)
  welch <- FALSE
  x <- frame[[columns[1]]]
  if(grouped) {
    g <- frame[[group]]
    lev <- lev[lev %in% g]
    stopifnot(length(lev)==2L)
    if(!is.null(ascending)) stopifnot((order(enc2utf8(as.character(lev)),method="radix")[1]==1L)==ascending)
    y <- x[g==lev[2]]
    x <- x[g==lev[1]]
    a <- length(x)
    b <- length(y)
    if(!is.null(sizes)) stopifnot(all(c(a,b)==sizes))
    origin <- max(0,min(x,y))+min(0,max(x,y))
    x <- x-origin
    y <- y-origin
    stopifnot(min(a,b)>=2L, var(x)+var(y)>0)
    z1 <- abs(x-median(x))
    z2 <- abs(y-median(y))
    within <- sum((z1-mean(z1))^2)+sum((z2-mean(z2))^2)
    Fstat <- (a*b/n)*(mean(z1)-mean(z2))^2*(n-2)/within
    welch <- !is.finite(Fstat) || pf(Fstat,1,n-2,lower.tail=FALSE)<=.05
    fit <- t.test(x, y, var.equal=!welch, conf.level=confidence)
    delta <- mean(x)-mean(y)
    s <- sqrt(((a-1)*var(x)+(b-1)*var(y))/(n-2))
    scale <- sqrt(a*b/n)
    label <- paste(lev,collapse=" − ")
  } else {
    stopifnot(n>=2L)
    if(paired) {
      y <- frame[[columns[2]]]
      fit <- t.test(x, y, paired=TRUE, conf.level=confidence)
      delta <- mean(x-y)
      s <- sd(x-y)
      label <- paste(columns,collapse=" − ")
    } else {
      origin <- max(0,min(x))+min(0,max(x))
      x <- x-origin
      fit <- t.test(x, mu=mu-origin, conf.level=confidence)
      delta <- mean(x)-(mu-origin)
      s <- sd(x)
      label <- paste(columns,"−",mu)
    }
    scale <- sqrt(n)
  }
  interval <- as.numeric(fit$conf.int)
  if(kind=="one_sample") interval <- delta + c(-1,1)*qt((1+confidence)/2,n-1)*s/scale
  effect <- delta/s
  df <- as.numeric(fit$parameter)
  statistic <- as.numeric(fit$statistic)
  stopifnot(all(is.finite(c(statistic,df,fit$p.value,delta,effect,interval))))
  ci <- if(welch) c(NA_real_,NA_real_) else standardized_ci(effect*scale,df,scale,confidence)
  data.frame(comparison=label, n_input=n_input, n_used=n, welch=welch,
             confidence=confidence, t=statistic, df=df, p=fit$p.value,
             difference=delta, low=interval[1], high=interval[2],
             measure=if(paired) "dz" else "d", effect=effect,
             effect_low=ci[1],effect_high=ci[2],row.names=NULL)
}
'''
