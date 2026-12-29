"""Base R reference. Each bootstrap draw re-estimates the complete standardized path model."""

MEDIATION_R = r"""# 以样本标准差标准化，整行配对重抽。排除不能识别所有路径的抽样。
# R 和 NumPy 的随机数序列不同。逐次对齐可把随附 Python 的 resample_positions()
# 生成的 1 起始行号按行组成矩阵传给 replay_draws，每行一次完整抽样。仅在内存足够时使用。
replay_PROCESS <- function(frame,med.type,model,meds,controls,confidence,method,attempts,seed) {
    frame <- frame[complete.cases(frame),,drop=FALSE]
    raw <- as.matrix(frame)
    n <- nrow(raw)
    stopifnot(all(is.finite(raw)),attempts>=2,confidence>0,confidence<1)
    if (!is.null(expected) && n!=expected) stop("有效人数与原分析不符")
    k <- length(meds)
    moderated <- med.type=="moderated"
    binary <- moderated && length(unique(raw[,4]))==2L
    if (moderated) stopifnot(n>=15L)
    if (med.type=="serial") stopifnot(n>=10L, k==2L)
    if (moderated && binary && is.null(labels)) labels <- as.character(sort(unique(raw[,4])))
    fit <- function(x,y) {
        a <- lm.fit(x,y,tol=.Machine$double.eps*max(dim(x)))
        if(a$rank!=ncol(x) || nrow(x)<=ncol(x)) stop("未能独立估计路径")
        as.numeric(a$coefficients)
    }
    evaluate <- function(data) {
        z <- scale(data)
        if(!all(is.finite(z))) stop("存在恒定列或无效值")
        x <- z[,1]
        y <- z[,k+2]
        covs <- z[,controls,drop=FALSE]
        if (moderated) {
            m <- z[,2]
            w <- z[,4]
            first <- model %in% c("model7","model8","model58","model59")
            last <- model %in% c("model14","model15","model58","model59")
            direct <- model %in% c("model8","model15","model59")
            a <- fit(cbind(1,x,if(first) cbind(w,x*w),covs),m)
            b <- fit(cbind(1,x,m,if(last||direct) w,if(last) m*w,if(direct) x*w,covs),y)
            v <- if (first) a[4] else 0
            d <- if (last) b[5] else 0
            at <- if (binary) range(w) else c(-1,0,1)
            effects <- (a[2]+v*at)*(b[3]+d*at)
            names(effects) <- if(binary) labels else c("-1 SD","Mean","+1 SD")
            if(binary || (first && last)) {
                return(c(effects,"Last minus first"=unname(tail(effects,1)-effects[1])))
            }
            return(c(effects,IMM=v*b[3]+a[2]*d))
        }
        m <- z[,seq_len(k)+1L,drop=FALSE]
        b <- fit(cbind(1,x,m,covs),y)
        if(med.type=="serial") {
            a1 <- fit(cbind(1,x,covs),m[,1])[2]
            f2 <- fit(cbind(1,x,m[,1],covs),m[,2])
            p <- a1*b[3]
            q <- f2[2]*b[4]
            h <- a1*f2[3]*b[4]
            return(c(Ind1=p,Ind2=q,Ind3=h,Total=p+q+h,C1=p-q,C2=p-h,C3=q-h))
        }
        a <- vapply(seq_len(k),function(j) fit(cbind(1,x,covs),m[,j])[2],numeric(1))
        effects <- a*b[seq_len(k)+2]
        names(effects) <- meds
        if(k>1) effects <- c(effects,Total=sum(effects))
        effects
    }
    point <- evaluate(raw)
    stopifnot(all(is.finite(point)))
    run <- function(draws=NULL) {
        if(is.null(draws)) {
            set.seed(seed)
        } else {
            stopifnot(is.matrix(draws),is.numeric(draws),ncol(draws)==n,nrow(draws)==attempts,
                      all(is.finite(draws)),all(draws>=1 & draws<=n),all(draws==floor(draws)))
        }
        boot <- matrix(NA_real_,nrow=attempts,ncol=length(point))
        for (i in seq_len(attempts)) {
            ix <- if(is.null(draws)) sample.int(n,n,replace=TRUE) else draws[i,]
            row <- tryCatch(evaluate(raw[ix,,drop=FALSE]),error=function(e) NULL)
            if(length(row)==length(point) && all(is.finite(row))) boot[i,] <- row
        }
        boot <- boot[complete.cases(boot),,drop=FALSE]
        valid <- nrow(boot)
        if(valid<2L) stop("有效重抽次数不足")
        if (valid*(1-confidence)/2<5-1e-12) message("每侧预期尾部重抽次数不足 5，区间端点可能不稳定。")
        endpoints <- function(j) {
            values <- boot[,j]
            tail <- (1-confidence)/2
            q <- c(tail,1-tail)
            if (method=="bc") {
                p <- (sum(values<point[j])+.5*sum(values==point[j]))/valid
                cutoff <- .5/valid
                bias <- qnorm(min(1-cutoff,max(cutoff,p)))
                q <- pnorm(2*bias+c(1,-1)*qnorm(tail))
            }
            quantile(values,q,names=FALSE,type=7)
        }
        ci <- vapply(seq_along(point),endpoints,numeric(2))
        list(n=n,model=model,attempts=attempts,valid=valid,confidence=confidence,
             seed=seed,method=method,estimate=point,lower=ci[1,],upper=ci[2,])
    }
    run
}"""
