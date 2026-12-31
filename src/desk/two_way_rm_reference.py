"""Independent stats::aov check for balanced, fully within-subject A × B designs."""

from .classical_methods import within_design


def reference_two_way_rm(plan, lines, literal):
    a, b, la, lb, _ = within_design(plan["variables"], plan.get("options", {}))
    def levels(labels):
        return "c(" + ", ".join(map(literal, labels)) + ")"

    return "\n".join([
        """fit_two_way_rm <- function() {
old_options <- options(digits=12)
on.exit(options(old_options),add=TRUE)
if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {
  before <- Sys.getlocale("LC_CTYPE")
  if(!nzchar(Sys.setlocale("LC_CTYPE",".UTF-8"))) stop("UTF-8 locale required")
  on.exit(Sys.setlocale("LC_CTYPE",before),add=TRUE)
}""",
        *lines,
        "# 每行一名被试。按 A1B1、A1B2 … 依次排列条件列，缺少任意条件即整行排除。",
        "# 使用 stats::aov 的被试误差层。GG 依据效应分量的奇异值计算。",
        "# report_p 使用 GG 自由度。交互显著时，统一校正全部 B 水平内 A 的两两比较。",
        f"factor_names <- c({literal(a)}, {literal(b)})",
        f"la <- {levels(la)}",
        f"lb <- {levels(lb)}",
        _REFERENCE,
        """invisible(list(answer=answer,cells=cells,comparisons=comparisons))
}
replay <- fit_two_way_rm()
answer <- replay$answer
cells <- replay$cells
comparisons <- replay$comparisons""",
    ])


_REFERENCE = r'''
stopifnot(level >= .8, level <= .999)
x <- as.matrix(data.frame(lapply(d, numeric_field), check.names=FALSE))
x <- x[complete.cases(x), , drop=FALSE]
n <- nrow(x)
a <- length(la)
b <- length(lb)
stopifnot(n >= 3L, ncol(x) == a*b)
ia <- rep(seq_len(a), each=b)
ib <- rep(seq_len(b), times=a)
cells <- data.frame(A=la[ia], B=lb[ib], variable=cols, n=n,
                    mean=colMeans(x), sd=apply(x,2,sd), row.names=NULL)
z <- x - x[1,1]
z <- z - mean(z)
scale_y <- max(abs(z))
if (scale_y == 0) scale_y <- 1
z <- z / scale_y
long <- data.frame(y=as.vector(t(z)), id=factor(rep(seq_len(n), each=a*b)),
                   A=factor(rep(ia,n)), B=factor(rep(ib,n)))
fit <- summary(aov(y ~ A*B + Error(id/(A*B)), data=long))
strata <- c("Error: id:A","Error: id:B","Error: id:A:B")
stopifnot(all(strata %in% names(fit)))
stratum <- function(name) fit[[name]][[1L]]
err <- vapply(strata, function(k) tail(stratum(k)[["Sum Sq"]],1), numeric(1))
total_error <- sum(err) + sum(stratum("Error: id")[["Sum Sq"]])
# Each row is a participant. Remove row, column and grand means to isolate A:B.
av <- sapply(seq_len(a), function(i) rowMeans(z[,ia==i,drop=FALSE]))
bv <- sapply(seq_len(b), function(i) rowMeans(z[,ib==i,drop=FALSE]))
ab <- z - av[,ia] - bv[,ib] + rowMeans(z)
components <- list(av-rowMeans(av), bv-rowMeans(bv), ab)
eps_gg <- function(m,df) {
  if(df == 1) return(1)
  w <- svd(scale(m,center=TRUE,scale=FALSE),nu=0,nv=0)$d^2
  max(1/df,min(1,sum(w)^2 / (df * sum(w^2))))
}
tol <- 32 * .Machine$double.eps
effect <- function(i) {
  tab <- stratum(strata[i])
  ss <- tab[["Sum Sq"]][1]
  d1 <- tab[["Df"]][1]
  d2 <- tab[["Df"]][2]
  f <- p <- eps <- report_p <- eta_p <- eta_g <- NA_real_
  if(err[i] > length(z)*tol^2) {
    f <- tab[["F value"]][1]
    p <- tab[["Pr(>F)"]][1]
    eps <- eps_gg(components[[i]],d1)
    report_p <- pf(f,d1*eps,d2*eps,lower.tail=FALSE)
    eta_p <- ss/(ss+err[i])
    eta_g <- ss/(ss+total_error)
  }
  data.frame(n=n, ss=ss*scale_y^2,df1=d1,df2=d2,ms=ss*scale_y^2/d1,
             f=f,p=p,eps=eps,report_p=report_p,eta_p=eta_p,eta_g=eta_g,
             gg_df1=d1*eps,gg_df2=d2*eps,row.names=NULL)
}
answer <- do.call(rbind,lapply(1:3,effect))
rownames(answer) <- c("A","B","A:B")
print(factor_names)
print(cells)
print(answer)
comparisons <- NULL
if(isTRUE(answer$report_p[3] < .05)) {
  count <- b*choose(a,2)
  critical <- qt((1-level)/(2*count), n-1, lower.tail=FALSE)
  for(j in seq_len(b)) for(pair in combn(seq_len(a),2,simplify=FALSE)) {
    idx <- (pair-1L)*b+j
    delta <- x[,idx[1]]-x[,idx[2]]
    deviations <- delta-delta[1]
    difference <- delta[1]+mean(deviations)
    spread <- sd(deviations)
    tval <- p <- dz <- lo <- hi <- NA_real_
    # Use the same resolution check as the workbench before evaluating the t contrast.
    if(spread > tol*scale_y) {
      se <- spread/sqrt(n)
      tval <- difference/se
      p <- 2*pt(abs(tval), n-1, lower.tail=FALSE)
      dz <- difference/spread
      lo <- difference-critical*se
      hi <- difference+critical*se
    }
    comparisons <- rbind(comparisons,data.frame(B=lb[j],A1=la[pair[1]],A2=la[pair[2]],
      difference=difference,t=tval,df=n-1,p=p,bonferroni=min(1,p*count),
      dz=dz,lower=lo,upper=hi))
  }
  print(comparisons)
}
'''
