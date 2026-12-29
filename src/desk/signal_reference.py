"""Independent R script for pooled log-linear signal detection."""

SIGNAL_R = r'''read_trials <- function(v) {
  if(is.logical(v)) stop("logical count")
  if(is.numeric(v)) {
    stopifnot(all(is.finite(v)),all(v>=0),all(v<=1e12),all(v==floor(v)))
    return(as.numeric(v))
  }
  s <- trimws(as.character(v))
  pat <- "^[+-]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][+-]?[0-9]+)?$"
  if(anyNA(s) || !all(grepl(pat,s))) stop("invalid trial count")
  neg <- startsWith(s,"-")
  sig <- sub("^[+-]","",s)
  exponent <- numeric(length(s))
  sci <- grepl("[eE]",sig)
  exponent[sci] <- as.numeric(sub("^.*[eE]","",sig[sci]))
  sig <- sub("[eE].*$","",sig)
  point <- regexpr(".",sig,fixed=TRUE)
  exponent <- exponent-ifelse(point>0,nchar(sig)-point,0)
  digits <- sub("^0+","",sub(".","",sig,fixed=TRUE))
  nz <- digits!=""
  short <- sub("0+$","",digits[nz])
  power <- exponent[nz]+nchar(digits[nz])-nchar(short)
  if(any(neg[nz]) || any(power<0) || any(nchar(short)+power>13))
    stop("negative, fractional or excessive count")
  result <- numeric(length(s))
  result[nz] <- as.numeric(short)*10^power
  stopifnot(all(is.finite(result)),all(result<=1e12))
  result
}
sdt_contrast <- function(x,y,u,v) {
  # Calculate the signed difference of products before dividing. Splitting
  # the integer operands preserves small differences above 2^53.
  radix <- 2^20
  a <- floor(x/radix)
  b <- floor(y/radix)
  c <- floor(u/radix)
  d <- floor(v/radix)
  p <- x-a*radix
  q <- y-b*radix
  r <- u-c*radix
  s <- v-d*radix
  ((a*b-c*d)*radix+(a*q+b*p-c*s-d*r))*radix+(p*q-r*s)
}
signal_estimates <- function(hits,misses,false_alarms,correct_rejections,method="loglinear") {
  a <- hits
  b <- hits+misses
  u <- false_alarms
  v <- false_alarms+correct_rejections
  stopifnot(all(b>0),all(v>0),all(b+v<=1e12))
  if(method=="loglinear") {
    a <- 2*a+1
    b <- 2*b+2
    u <- 2*u+1
    v <- 2*v+2
  } else {
    stopifnot(method %in% c("half","clip","half-trial","half_trial"))
    b <- 2*b
    v <- 2*v
    a <- pmin(pmax(2*a,1),b-1)
    u <- pmin(pmax(2*u,1),v-1)
  }
  quantile_z <- function(num,den) {
    ifelse(2*num<=den,qnorm(num/den),qnorm((den-num)/den,lower.tail=FALSE))
  }
  difference <- function(left,right,width) {
    mid <- (left+right)/2
    t <- width/dnorm(mid)
    ifelse(width==0,0,ifelse(abs(left-right)<1e-4,
        t*(1+(1-mid^2)*t^2/24),left-right))
  }
  zh <- quantile_z(a,b)
  zf <- quantile_z(u,v)
  delta <- sdt_contrast(a,v,u,b)
  width <- delta/(b*v)
  dp <- difference(zh,zf,width)
  cval <- -difference(zh,-zf,sdt_contrast(a,v,v-u,b)/(b*v))/2
  weight <- ifelse(delta>=0,a*(v-u),u*(b-a))
  complement <- ((a/b)*((b-a)/b)+(u/v)*((v-u)/v))/(4*(weight/(b*v)))
  area <- ifelse(width>.5,1-complement,
                 ifelse(width< -.5,complement,.5+delta*(1+abs(width))/(4*weight)))
  data.frame(hit_rate=a/b,false_alarm_rate=u/v,d_prime=dp,criterion_c=cval,
             beta=exp(cval*dp),a_prime=area)
}
signal_pool <- function(d) {
  stopifnot(ncol(d)==4L,nrow(d)>0L,!anyDuplicated(names(d)))
  totals <- vapply(d,function(col) sum(read_trials(col)),numeric(1))
  if(sum(totals)>1e12) stop("too many trials")
  answer <- signal_estimates(totals[[1]],totals[[2]],totals[[3]],totals[[4]])
  answer$signal_trials <- totals[[1]]+totals[[2]]
  answer$noise_trials <- totals[[3]]+totals[[4]]
  answer$records <- nrow(d)
  answer
}'''


def reference_signal(lines):
    return "\n".join([
        *lines[2:6],
        "# 每行包含击中、漏报、虚报和正确拒绝四个整数频数。每列先求和。",
        "# 汇总后仅做一次 Hautus log-linear 校正。任何一格缺失均停止。",
        "# 这里报告合计试次指标，不能解释为参与者平均敏感度。",
        "d <- raw[,cols,drop=FALSE]",
        SIGNAL_R,
        "answer <- signal_pool(d)",
        "h <- answer$hit_rate",
        "f <- answer$false_alarm_rate",
        "print(answer,digits=17)",
        "",
    ])
