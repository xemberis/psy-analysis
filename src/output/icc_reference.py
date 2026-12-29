"""Base R reference for a complete, balanced panel of continuous ratings."""

ICC_R = r'''icc_values <- function(x, model, level) {
  n <- nrow(x)
  k <- ncol(x)
  stopifnot(n>=2, k>=2, all(is.finite(x)), level>0, level<1,
            model %in% c("ICC1","ICC2","ICC3","ICC1k","ICC2k","ICC3k"))
  y <- x-x[1,1]
  if(!all(is.finite(y))) y <- x/2-x[1,1]/2
  s <- max(abs(y))
  if(s==0) stop("Constant scores")
  y <- y/s
  a <- rowMeans(y)
  b <- colMeans(y)
  ms_person <- k*var(a)
  ms_rater <- n*var(b)
  e <- y-a
  one <- startsWith(model,"ICC1")
  two <- startsWith(model,"ICC2")
  average <- endsWith(model,"k")
  df <- (if(one) n else n-1)*(k-1)
  if(!one) e <- sweep(e,2,b-mean(y))
  ms_error <- sum(e^2)/df
  offset <- if(two) (ms_rater-ms_error)/n else 0
  tol <- 100*.Machine$double.eps^2
  if(ms_person+ms_error<=tol) stop("No subject variation")
  ratio <- function(ms, avg=average) {
    numerator <- ms-ms_error
    denom <- if(avg) ms+offset else ms+(k-1)*ms_error+k*offset
    if(denom<=0) return(NA_real_)
    numerator/denom
  }
  value <- ratio(ms_person)
  stopifnot(is.finite(value))
  point <- c(ICC=value, low=NA_real_, high=NA_real_)
  if(ms_person<=tol || ms_error<=tol) return(point)
  if(two) {
    single <- ratio(ms_person,FALSE)
    A <- k*single*ms_rater
    B <- (n+(n*(k-1)-k)*single)*ms_error
    df <- (A+B)^2/(A^2/(k-1)+B^2/df)
    if(!is.finite(df) || df<=0) return(point)
  }
  q <- (1-level)/2
  low <- ratio(ms_person*qf(q,df,n-1))
  high <- ratio(ms_person*qf(q,df,n-1,lower.tail=FALSE))
  if(!is.finite(low) || !is.finite(high) || low>=high) return(point)
  c(ICC=value,low=low,high=high)
}'''
