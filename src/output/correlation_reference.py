"""Base R reference for the correlation export and synthetic validation."""

MATRIX_MEAN_R = r"""matrix_mean <- function(values) {
  v <- sort(values[is.finite(values)])
  n <- length(v)
  if(n==0L) return(NA_real_)
  # Only use integer ticks if conversion back preserves every input exactly.
  largest <- max(abs(v))
  scale <- 1
  while(scale*n<=2^52 && largest<=2^52/(scale*n)) {
    ticks <- round(v*scale)
    if(all(ticks/scale==v)) return(sum(ticks)/(n*scale))
    scale <- scale*10
  }
  pivot <- v[floor(n/2)+1L]
  scale <- if(largest>=.Machine$double.xmax/(4*n)) largest else 1
  total <- correction <- 0
  for(value in v) {
    term <- (value/scale-pivot/scale)-correction
    updated <- total+term
    correction <- (updated-total)-term
    total <- updated
  }
  (pivot/scale+total/n)*scale
}"""

CORRELATION_R = MATRIX_MEAN_R + r"""
correlation_pairs <- function(x, kind="pearson", level=.95) {
  x <- as.matrix(x)
  # as.matrix on a zero-row data.frame produces a logical matrix, even for doubles.
  if(nrow(x)==0L) storage.mode(x) <- "double"
  stopifnot(is.numeric(x), ncol(x)>=2, 0 < level, level < 1,
            kind %in% c("pearson","spearman","partial_pearson","partial_spearman","point_biserial"))
  x[!is.finite(x)] <- NA_real_
  partial <- startsWith(kind,"partial_")
  ranks <- endsWith(kind,"spearman")
  if (partial) x <- x[complete.cases(x),,drop=FALSE]
  cn <- colnames(x)
  if (is.null(cn)) cn <- paste0("V",seq_len(ncol(x)))
  combos <- combn(ncol(x),2)
  one <- function(ix) {
    ij <- combos[,ix]
    controls <- if (partial) setdiff(seq_len(ncol(x)),ij) else integer()
    block <- x[,c(ij,controls),drop=FALSE]
    block <- block[complete.cases(block),,drop=FALSE]
    n <- nrow(block)
    df <- n - length(controls) - 2
    ans <- data.frame(x=cn[ij[1]],y=cn[ij[2]],N=n,control=paste(cn[controls],collapse=", "),
                      r=NA_real_,p=NA_real_,lower=NA_real_,upper=NA_real_)
    if (df<=0) return(ans)
    if (ranks) block <- apply(block,2,rank)
    if (length(controls)) {
      block <- sweep(block,2,block[1,],"-")
      block <- scale(block,center=TRUE,scale=FALSE)
      size <- apply(abs(block),2,max)
      if (any(size==0)) return(ans)
      block <- sweep(block,2,size,"/")
      fit <- lm.fit(cbind(1,block[,-(1:2),drop=FALSE]),block[,1:2,drop=FALSE],
                    tol=.Machine$double.eps*max(dim(block)))
      if (fit$rank < length(controls)+1L ||
          any(sqrt(colSums(fit$residuals^2)) <= .Machine$double.eps*max(dim(block))*sqrt(sum(block^2)))) return(ans)
      block <- fit$residuals
    }
    if (any(apply(block,2,function(v) length(unique(v))<2))) return(ans)
    if (kind %in% c("pearson","spearman")) {
      # Subtract a local origin before centering to preserve small differences.
      block <- apply(block,2,function(v) {
        u <- v-v[1]
        if(any(!is.finite(u))) u <- v/2-v[1]/2
        u/max(abs(u))
      })
    }
    if (kind %in% c("pearson","spearman") &&
        (all(block[,1]==block[,2]) || all(block[,1]==-block[,2]))) {
      ans$r <- if(all(block[,1]==block[,2])) 1 else -1
      ans$p <- 0
      if(df>1L) ans$lower <- ans$upper <- ans$r
      return(ans)
    }
    fit <- cor.test(block[,1],block[,2],method="pearson",conf.level=level)
    r <- unname(fit$estimate)
    ans$r <- r
    ans$p <- if (!length(controls)) fit$p.value else if (abs(r)>=1) 0 else
      2*pt(-abs(r)*sqrt(df/((1-r)*(1+r))),df)
    if (df>1) {
      ci <- if (!length(controls)) fit$conf.int else
        tanh(atanh(r)+c(-1,1)*qnorm((1+level)/2)/sqrt(df-1))
      ans$lower <- ci[1]
      ans$upper <- ci[2]
    }
    ans
  }
  out <- do.call(rbind,lapply(seq_len(ncol(combos)),one))
  ok <- is.finite(out$p)
  out$p_used <- out$p
  if (kind!="point_biserial" && any(ok)) out$p_used[ok] <- p.adjust(out$p[ok],"holm")
  out$mark <- ifelse(!ok,"",ifelse(out$p_used<.001,"***",ifelse(out$p_used<.01,"**",ifelse(out$p_used<.05,"*",""))))
  out$level <- level
  out
}"""
