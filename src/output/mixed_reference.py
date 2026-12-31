from inspect import getsource

from src.analysis import mixed_design, mixed_sample
from src.analysis.group_sample import welch_pair
from src.analysis.within_subject import _row_generator, spherical_residuals

from .t_reference import WELCH_PAIR_R

MIXED_ENTRY = r'''def fitted_mixed(data, measures, between, within=None, subject=None, level=.95,
                 repeats=0, seed=42, policy="listwise", bounds=None, sizes=None):
    frame, _ = mixed_records(data, measures, between, within, subject, policy, bounds)
    x, groups, labels, times = subject_matrix(frame, measures, between, within, subject)
    if sizes is not None and np.bincount(groups).tolist() != sizes:
        raise ValueError("各组被试人数与原分析不符")
    main, pairs, sph = mixed_test(x, groups, level, repeats, seed)
    return main, pairs, labels, times
'''

MIXED_PYTHON = "\n\n".join((
    getsource(mixed_sample), getsource(_row_generator), getsource(spherical_residuals),
    getsource(welch_pair),
    getsource(mixed_design)
    .replace("from .group_sample import welch_pair", "")
    .replace("from .within_subject import _row_generator, spherical_residuals", ""),
    MIXED_ENTRY,
))

MIXED_R = WELCH_PAIR_R + r'''# Fixed one-between, one-within design. The order of the retained labels defines contrast direction.
mixed_input <- function(data,measures,between,within=NULL,subject=NULL,
                        policy="listwise",bounds=list()) {
  long <- !is.null(within)
  tags <- c(between,within,subject)
  required <- c(measures,tags)
  stopifnot(!anyDuplicated(required),!anyDuplicated(names(data)),all(required %in% names(data)),
            if(long) length(measures)==1 && !is.null(subject) else length(measures)>=2)
  for(v in measures) {
    z <- data[[v]]
    if(is.factor(z)) z <- as.character(z)
    z <- suppressWarnings(as.numeric(z))
    z[!is.finite(z)] <- NA_real_
    data[[v]] <- z
  }
  keep <- rep(TRUE,nrow(data))
  for(v in tags) {
    z <- data[[v]]
    keep <- keep & !is.na(z) & nzchar(trimws(as.character(z),whitespace="[\\h\\v]"))
    if(is.numeric(z)) keep <- keep & is.finite(z)
  }
  x <- data[keep,,drop=FALSE]
  g <- length(unique(x[[between]]))
  k <- if(long) length(unique(x[[within]])) else length(measures)
  stopifnot(g>1,k>1)
  if(long) {
    stopifnot(!anyDuplicated(x[,c(subject,within),drop=FALSE]))
    first <- match(x[[subject]],x[[subject]])
    stopifnot(all(x[[between]]==x[[between]][first]))
  } else if(!is.null(subject)) stopifnot(!anyDuplicated(x[[subject]]))
  numeric_cols <- names(x)[vapply(x,is.numeric,logical(1))]
  if(policy=="listwise") {
    x <- x[complete.cases(x[,numeric_cols,drop=FALSE]),,drop=FALSE]
  } else if(policy=="drop_column") {
    for(v in intersect(numeric_cols,required)) stopifnot(mean(is.na(x[[v]]))<=.5)
  } else if(policy=="mean_imputation") {
    for(v in measures) {
      y <- x[[v]]
      limits <- bounds[[v]]
      if(length(limits)) {
        stopifnot(length(limits)==2,all(is.finite(limits)),limits[1]<=limits[2])
        y[y<limits[1] | y>limits[2]] <- NA_real_
      }
      if(long) {
        t <- match(x[[within]],unique(x[[within]]))
        fill <- ave(y,t,FUN=function(v) mean(v,na.rm=TRUE))
        y[is.na(y)] <- fill[is.na(y)]
      } else y[is.na(y)] <- mean(y,na.rm=TRUE)
      x[[v]] <- y
    }
  } else stopifnot(policy=="pairwise")
  x <- x[complete.cases(x[,measures,drop=FALSE]),,drop=FALSE]
  if(long) {
    ids <- match(x[[subject]],unique(x[[subject]]))
    x <- x[tabulate(ids)[ids]==k,,drop=FALSE]
    ids <- match(x[[subject]],unique(x[[subject]]))
    times <- unique(x[[within]])
    y <- matrix(NA_real_,nrow=length(unique(ids)),ncol=k)
    y[cbind(ids,match(x[[within]],times))] <- x[[measures[1]]]
    labels <- x[[between]][!duplicated(ids)]
  } else {
    times <- measures
    y <- as.matrix(x[,measures,drop=FALSE])
    labels <- x[[between]]
  }
  stopifnot(length(unique(labels))==g,nrow(y)>g,all(is.finite(y)))
  list(matrix=y,group=match(labels,unique(labels)),labels=unique(labels),times=times)
}

stratified_ci <- function(x,grp,level,draws,seed) {
  limits <- matrix(NA_real_,nrow=3,ncol=3)
  limits[,3] <- 0
  if(draws==0) return(limits)
  had <- exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE)
  if(had) old <- get(".Random.seed",envir=.GlobalEnv)
  on.exit(if(had) assign(".Random.seed",old,envir=.GlobalEnv) else
          rm(".Random.seed",envir=.GlobalEnv),add=TRUE)
  set.seed(seed,kind="Mersenne-Twister")
  n <- nrow(x)
  k <- ncol(x)
  groups <- lapply(seq_len(max(grp)),function(i) which(grp==i))
  eta <- matrix(NA_real_,nrow=draws,ncol=3)
  batch <- max(1L,floor(4e5/(n*k)))
  for(start in seq.int(1L,draws,by=batch)) {
    pos <- start:min(draws,start+batch-1L)
    b <- length(pos)
    u <- matrix(runif(n*b),nrow=n)
    cells <- vector("list",length(groups))
    subj <- e <- numeric(b)
    means <- matrix(0,b,k)
    left <- 0L
    for(j in seq_along(groups)) {
      ii <- groups[[j]]
      size <- length(ii)
      idx <- floor(u[left+seq_len(size),,drop=FALSE]*size)+1L
      left <- left+size
      z <- x[ii[as.vector(idx)],,drop=FALSE]
      avg <- matrix(colMeans(matrix(z,nrow=size)),nrow=b,ncol=k)
      cells[[j]] <- avg
      means <- means+size*avg/n
      row_delta <- rowMeans(z)-rep(rowMeans(avg),each=size)
      err <- z-avg[rep(seq_len(b),each=size),,drop=FALSE]-row_delta
      subj <- subj+k*colSums(matrix(row_delta^2,nrow=size))
      e <- e+colSums(matrix(rowSums(err^2),nrow=size))
    }
    overall <- rowMeans(means)
    a <- ab <- numeric(b)
    for(j in seq_along(groups)) {
      size <- length(groups[[j]])
      dev <- cells[[j]]-means
      a <- a+k*size*rowMeans(dev)^2
      ab <- ab+size*rowSums((dev-rowMeans(dev))^2)
    }
    time <- n*rowSums((means-overall)^2)
    ss <- cbind(a,time,ab)
    denom <- ss+cbind(subj,e,e)
    valid <- denom>(8*.Machine$double.eps)^2*(a+ab+time+subj+e)
    draw <- ss/denom
    draw[!valid | !is.finite(draw)] <- NA_real_
    eta[pos,] <- draw
  }
  for(j in 1:3) {
    limits[j,3] <- sum(is.finite(eta[,j]))
    if(limits[j,3]>=2) limits[j,1:2] <- quantile(eta[,j],c((1-level)/2,(1+level)/2),
                                                type=7,names=FALSE,na.rm=TRUE)
  }
  limits
}

mixed_model <- function(data,measures,between,within=NULL,subject=NULL,level=.95,
                        draws=0L,seed=42L,policy="listwise",bounds=list(),sizes=NULL) {
  stopifnot(level>0,level<1,draws==as.integer(draws),draws==0 || draws>=2,
            seed==as.integer(seed),seed>=0)
  m <- mixed_input(data,measures,between,within,subject,policy,bounds)
  x <- m$matrix-m$matrix[1,1]
  grp <- m$group
  if(!is.null(sizes)) stopifnot(identical(tabulate(grp),as.integer(sizes)))
  fct <- factor(grp)
  n <- nrow(x)
  k <- ncol(x)
  g <- nlevels(fct)
  # Between groups on participant means, within and interaction on orthogonal contrasts.
  fit <- lm(x~fct)
  a <- anova(lm(rowMeans(x)~fct))
  w <- anova(fit,X=~1,test="Spherical")
  basis <- qr.Q(qr(contr.helmert(k)))
  residual <- residuals(fit) %*% basis
  ew <- sum(residual^2)
  eb <- k*a[["Sum Sq"]][2]
  stopifnot(min(ew,eb)>sum((x-mean(x))^2)*(8*.Machine$double.eps)^2)
  ss <- c(k*a[["Sum Sq"]][1],n*sum(colMeans(x %*% basis)^2),
          sum((fitted(fit) %*% basis-rep(colMeans(x %*% basis),each=n))^2))
  error <- c(eb,ew,ew)
  df1 <- c(g-1,w[["num Df"]][1:2])
  df2 <- c(n-g,w[["den Df"]][1:2])
  # Avoid subtracting nearly equal residual sums when the time contrast is null.
  # Both F and its upper tail use the explicit projected sums above.
  f <- (ss/df1)/(error/df2)
  p <- pf(f,df1,df2,lower.tail=FALSE)
  gg <- hf <- 1
  W <- sp <- NA_real_
  correct <- FALSE
  if(k>2) {
    cv <- crossprod(residual)/(n-g)
    gg <- min(1,max(1/(k-1),sum(diag(cv))^2/((k-1)*sum(cv^2))))
    divisor <- (k-1)*(n-g-(k-1)*gg)
    hf <- if(divisor>0) min(1,max(gg,((n-g+1)*(k-1)*gg-2)/divisor)) else 1
    sv <- svd(residual,nu=0,nv=0)$d
    if(n-g>=k-1 && min(sv)>.Machine$double.eps*max(n,k)*max(sv)) {
      mt <- mauchly.test(fit,X=~1)
      W <- unname(mt$statistic)
      sp <- mt$p.value
    }
    correct <- !is.finite(sp) || sp<.05
  }
  pgg <- c(NA_real_,pf(f[-1],df1[-1]*gg,df2[-1]*gg,lower.tail=FALSE))
  phf <- c(NA_real_,pf(f[-1],df1[-1]*hf,df2[-1]*hf,lower.tail=FALSE))
  use <- c(FALSE,correct,correct)
  adj <- ifelse(use,gg,1)
  ci <- stratified_ci(x,grp,level,draws,seed)
  stat <- data.frame(term=c("between","within","interaction"),n=n,g=g,k=k,ss=ss,ss_error=error,
                     df1=df1,df2=df2,ms=ss/df1,f=f,p=p,eta=ss/(ss+error),lower=ci[,1],upper=ci[,2],
                     valid=ci[,3],eps_gg=c(NA,gg,gg),eps_hf=c(NA,hf,hf),p_gg=pgg,p_hf=phf,
                     W=c(NA,W,W),sphericity_p=c(NA,sp,sp),adjusted=as.integer(use),
                     report_df1=df1*adj,report_df2=df2*adj,report_p=ifelse(use,pgg,p))
  comparisons <- data.frame()
  if(stat$report_p[3]<.05) {
    records <- list()
    for(j in seq_len(k)) for(pair in combn(g,2,simplify=FALSE)) {
      v <- m$matrix[grp==pair[1],j]
      z <- m$matrix[grp==pair[2],j]
      test <- welch_pair(v,z)
      if(is.null(test)) next
      sd_pooled <- sqrt(((length(v)-1)*test$vx+(length(z)-1)*test$vy)/(length(v)+length(z)-2))
      records[[length(records)+1]] <- data.frame(wave=j,first=pair[1],second=pair[2],diff=test$diff,
                           t=test$t,df=test$df,p=test$p,
                           bonf=NA_real_,d=test$diff/sd_pooled)
    }
    if(length(records)) {
      comparisons <- do.call(rbind,records)
      comparisons$bonf <- p.adjust(comparisons$p,method="bonferroni",n=k*choose(g,2))
    }
  }
  list(result=stat,pairs=comparisons,groups=m$labels,waves=m$times)
}
'''
