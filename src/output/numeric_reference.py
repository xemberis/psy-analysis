"""R parsing for short decimal scores. No tolerance-based merging of observations."""

DECIMAL_SCORE_R = r"""decimal_score <- function(v) {
  fallback <- suppressWarnings(as.numeric(v))
  if(!is.character(v) || !length(v)) return(fallback)
  # Some R builds round a short decimal through an extended intermediate.
  # For exact integer coefficients and powers of ten, use one binary64
  # multiplication or division. Longer literals keep the standard parser.
  s <- trimws(v)
  idx <- which(is.finite(fallback) & nchar(s)<=64L &
               grepl("^[+-]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][+-]?[0-9]+)?$",s))
  if(!length(idx)) return(fallback)
  value <- s[idx]
  negative <- startsWith(value,"-")
  digits <- sub("^[+-]","",value)
  exponent <- numeric(length(idx))
  sci <- grepl("[eE]",digits)
  exponent[sci] <- as.numeric(sub("^.*[eE]","",digits[sci]))
  digits <- sub("[eE].*$","",digits)
  point <- regexpr(".",digits,fixed=TRUE)
  exponent <- exponent-ifelse(point>0,nchar(digits)-point,0L)
  digits <- sub("^0+","",sub(".","",digits,fixed=TRUE))
  digits[digits==""] <- "0"
  cval <- as.numeric(digits)
  ok <- nchar(digits)<=16L & cval<2^53 & abs(exponent)<=22L
  if(!any(ok)) return(fallback)
  magnitude <- cval[ok]
  pow <- exponent[ok]
  result <- ifelse(pow<0,magnitude/(10^(-pow)),magnitude*(10^pow))
  fallback[idx[ok]] <- ifelse(negative[ok],-result,result)
  fallback
}"""
