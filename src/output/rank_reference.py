"""Standalone base R functions embedded in rank-test reproducibility scripts."""

from .numeric_reference import DECIMAL_SCORE_R

RANK_ANALYSIS_R = r"""rank_analysis <- function(method, x, groups=NULL, adjust="holm", differences=NULL) {
  if (method == "friedman") {
    x <- as.matrix(x)
    n <- nrow(x)
    k <- ncol(x)
    stopifnot(n>=3, k>=3)
    fit <- friedman.test(x)
    stopifnot(is.finite(fit$statistic))
    return(list(test=c(chi2=unname(fit$statistic),p=fit$p.value,
                       W=unname(fit$statistic)/(n*(k-1))),df=k-1,N=n))
  }
  if (method == "wilcoxon") {
    d <- if (is.null(differences)) x[,1]-x[,2] else differences
    d <- d[d!=0]
    n <- length(d)
    stopifnot(n>0,all(is.finite(d)))
    r <- rank(abs(d))
    plus <- sum(r[d>0])
    W <- min(plus,sum(r)-plus)
    if (n<10) {
      values <- 0
      for (v in r) values <- c(values,values+v)
      p <- min(1,2*mean(values<=W))
    } else {
      p <- 2*pnorm(-abs(2*plus-sum(r))/sqrt(sum(r^2)))
    }
    return(list(test=c(W=W,p=p,rank_biserial=2*plus/sum(r)-1),N=nrow(x),nonzero=n))
  }
  groups <- droplevels(if (is.factor(groups)) groups else factor(groups,levels=unique(groups)))
  sizes <- as.numeric(table(groups))
  n <- sum(sizes)
  k <- length(sizes)
  r <- rank(x)
  stopifnot(k>=2, var(r)>0)
  if (method=="mann_whitney") {
    stopifnot(k==2)
    a <- x[groups==levels(groups)[1]]
    b <- x[groups==levels(groups)[2]]
    U <- sum(r[groups==levels(groups)[1]])-length(a)*(length(a)+1)/2
    permutations <- choose(n,min(sizes))
    if (min(sizes)<10 && !anyDuplicated(x)) {
      p <- wilcox.test(a,b,exact=TRUE,correct=FALSE)$p.value
    } else if (min(sizes)<10 && permutations<=10000) {
      observed <- sum(r[groups==levels(groups)[which.min(sizes)]])
      alloc <- combn(r,min(sizes),sum)
      p <- min(1,2*min(mean(alloc>=observed),mean(alloc<=observed)))
    } else {
      p <- wilcox.test(a,b,exact=FALSE,correct=TRUE)$p.value
    }
    effect <- abs(U-prod(sizes)/2)/sqrt(prod(sizes)*var(r))
    return(list(test=c(U=U,p=p,r=effect),first=levels(groups)[1],N=n))
  }
  stopifnot(method=="kruskal_wallis", n>k)
  fit <- kruskal.test(x,groups)
  h <- unname(fit$statistic)
  ans <- list(test=c(H=h,p=fit$p.value,eta2_H=max(0,(h-k+1)/(n-k))),df=k-1,N=n)
  if (fit$p.value<.05 && k>2) {
    pairs <- combn(k,2)
    i <- pairs[1,]
    j <- pairs[2,]
    mr <- as.numeric(tapply(r,groups,mean))
    z <- abs(mr[i]-mr[j])/sqrt(var(r)*(1/sizes[i]+1/sizes[j]))
    raw <- 2*pnorm(-z)
    ans$dunn <- data.frame(first=levels(groups)[i],second=levels(groups)[j],z=z,
                           raw=raw,adjusted=p.adjust(raw,method=adjust))
    ans$adjustment <- adjust
  }
  ans
}"""

ROUNDTRIP_FORMAT_R = r"""roundtrip_text <- function(x) {
  # Use the shortest representation at which a double survives a decimal round trip.
  stopifnot(all(is.finite(x)))
  txt <- rep("",length(x))
  todo <- seq_along(x)
  for(digits in 1:17) {
    if(!length(todo)) break
    candidate <- sprintf("%.*g",digits,x[todo])
    ok <- decimal_score(candidate)==x[todo]
    txt[todo[ok]] <- candidate[ok]
    todo <- todo[!ok]
  }
  stopifnot(!length(todo))
  txt
}"""

ROUNDTRIP_TEXT_R = DECIMAL_SCORE_R + "\n" + ROUNDTRIP_FORMAT_R

DECIMAL_CONTRASTS_R = r"""decimal_contrasts <- function(a,b) {
  # Build integer digit arrays at a common decimal scale before ordering |a-b|.
  n <- length(a)
  z <- tolower(trimws(c(as.character(a),as.character(b))))
  stopifnot(n>0, length(b)==n, all(is.finite(as.numeric(z))))
  sg <- ifelse(startsWith(z,"-"),-1L,1L)
  parts <- strsplit(sub("^[+-]","",z),"e",fixed=TRUE)
  mant <- vapply(parts, "[", "", 1)
  expo <- vapply(parts, function(t) if(length(t)>1) as.integer(t[2]) else 0L, 0L)
  point <- regexpr(".",mant,fixed=TRUE)
  expo <- expo - ifelse(point>0,nchar(mant)-point,0)
  digit <- gsub(".","",mant,fixed=TRUE)
  stopifnot(all(grepl("^[0-9]+$",digit)),all(abs(expo)<=1300),all(nchar(digit)<=1300))
  zeroes <- expo-min(expo)
  width <- 1+max(nchar(digit)+zeroes)
  getdigits <- function(i) {
    d <- as.integer(strsplit(digit[i],"",fixed=TRUE)[[1]])
    c(rep(0L,width-length(d)-zeroes[i]),sg[i]*d,rep(0L,zeroes[i]))
  }
  signs <- numeric(n)
  keys <- character(n)
  for (i in seq_len(n)) {
    d <- getdigits(i)-getdigits(n+i)
    pos <- which(d!=0)
    if (!length(pos)) next
    signs[i] <- sign(d[pos[1]])
    d <- d*signs[i]
    for (j in width:2) {
      d[j-1] <- d[j-1]+d[j]%/%10
      d[j] <- d[j]%%10
    }
    keys[i] <- paste(d,collapse="")
  }
  signs * match(keys,sort(unique(keys),method="radix"))
}"""
