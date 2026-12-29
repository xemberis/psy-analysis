"""Standalone MANOVA and MANCOVA scripts for a shared complete sample."""
import inspect

from .ancova_scripts import group_design_lines, validate_group_sample
from .contrast_settings import contrast_settings
from .listwise_scripts import listwise_settings


def manova_settings(plan, output):
    fitted = output.get("result")
    meta = output.get("missing_meta") or {}
    cfg = contrast_settings(plan, fitted)
    if meta.get("strategy") and meta["strategy"] != cfg["missing_strategy"]:
        raise ValueError("缺失处理方法与已分析的样本不符。")
    sample = getattr(plan, "manova_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
    if getattr(fitted, "n_obs", 0):
        if (list(plan.dependent_vars) != fitted.dependent_vars
                or list(plan.independent_vars) != [fitted.group_name]
                or list(getattr(plan, "covariates", None) or []) != fitted.covariates):
            raise ValueError("导出变量与已完成的多元模型不一致。")
        sizes = fitted.descriptive["N"].iloc[:fitted.n_groups]
        sample = dict(sample, n=int(fitted.n_obs), sizes=list(map(int, sizes)))
    validate_group_sample(sample)
    return dict(cfg, manova_sample=sample)


_FIT_R = r"""# 所有因变量和协变量共用同一批受试者。组名只作为分类标签。
df <- df[complete.cases(df[,cols,drop=FALSE]),,drop=FALSE]
groups <- unique(df[[group]])
g <- match(df[[group]],groups)
n <- length(g)
k <- length(groups)
sizes <- tabulate(g,nbins=k)
if (!is.null(expected) && (length(sizes)!=length(expected) || any(sizes!=expected)))
    stop("各组人数与原分析不符，请核对原始分组和缺失记录")
p <- length(dvs)
q <- k-1
s <- min(p,q)
v <- n-k-length(covs)
stopifnot(k>=2, v>=p)
Y <- scale(as.matrix(df[,dvs,drop=FALSE]))
base <- matrix(1,nrow=n,ncol=1)
if (length(covs)) base <- cbind(base,scale(as.matrix(df[,covs,drop=FALSE])))
full <- cbind(base,model.matrix(~factor(g))[,-1,drop=FALSE])
fit <- lm.fit(full,Y,tol=.Machine$double.eps*n)
stopifnot(fit$rank==ncol(full))
err <- fit$residuals
effect <- lm.fit(base,Y,tol=.Machine$double.eps*n)$residuals-err
tol <- .Machine$double.eps*n*norm(Y,"2")
effect[,sqrt(colSums(effect^2))<=tol] <- 0
stopifnot(min(svd(err,nu=0,nv=0)$d)>tol)
R <- qr.R(qr(err,tol=0))
roots <- svd(effect %*% solve(R),nu=0,nv=0)$d[seq_len(s)]^2
row <- function(name,value,f,num,den) {
    if (den<=0) f <- num <- den <- NA_real_
    data.frame(test=name,value=value,F=f,df1=num,df2=den,p=pf(f,num,den,lower.tail=FALSE))
}
num <- p*q
den <- s*(v-p+s)
tr <- sum(roots/(1+roots))
pillai <- row("Pillai",tr,den/num*tr/sum(1/(1+roots)),num,den)
ll <- -sum(log1p(roots))
power <- if(p*p+q*q>5) sqrt((num^2-4)/(p*p+q*q-5)) else 1
den <- (v-(p-q+1)/2)*power-(num-2)/2
wilks <- row("Wilks",exp(ll),den/num*expm1(-ll/power),num,den)
# 与分析页采用相同的 Hotelling-Lawley F 近似。
h <- (v-p-1)/2
if (h>0) {
    a <- 2*(2*h+1)*(h-1)
    den <- 4+(num+2)*a/((p+2*h)*(q+2*h)-a)
    f <- den/num*sum(roots)*2*h/(den-2)
} else {
    den <- s*(s*h+1)
    f <- den/num/s*sum(roots)
}
hotelling <- row("Hotelling-Lawley",sum(roots),f,num,den)
num <- max(p,q)
den <- v-num+q
roy <- row("Roy",roots[1],den/num*roots[1],num,den)
joint <- rbind(pillai,wilks,hotelling,roy)
ss <- colSums(effect^2)
rss <- colSums(err^2)
fs <- ss/q/(rss/v)
terms <- data.frame(measure=dvs,F=fs,df1=q,df2=v,p=pf(fs,q,v,lower.tail=FALSE),eta=ss/(ss+rss))
answer <- list(n=n,confidence=confidence,groups=groups,sizes=sizes,covariates=covs,joint=joint,terms=terms)
message("逐项检验为探索性分析，p 值未做多重比较校正。")
print(answer,digits=10)"""


def manova_scripts(plan, output, file_name, dvs, group, covs):
    from src.analysis.manova import (
        MANOVAResult, manova_sample, _residuals, _partial_eta2_mv,
        _joint_statistics, _box_m_test, manova,
    )
    if len(dvs) < 2:
        raise ValueError("多元分析至少需要两个因变量。")
    cfg = manova_settings(plan, output)
    sample = cfg["manova_sample"]
    py, r = group_design_lines(cfg, sample, file_name, dvs, group, covs)
    py += ["from typing import Optional, List, Dict", "from dataclasses import dataclass, field",
           "import logging", "logger = logging.getLogger(__name__)"]
    py.extend(inspect.getsource(f) for f in (
        MANOVAResult, manova_sample, _residuals, _partial_eta2_mv,
        _joint_statistics, _box_m_test, manova,
    ))
    py.append("answer = manova(df, dvs, group, covariates=covs, confidence=confidence)")
    if sizes := sample.get("sizes"):
        py += [f"if answer.descriptive['N'].tolist()[:answer.n_groups] != {sizes!r}:",
               "    raise ValueError('各组人数与原分析不符，请核对原始分组和缺失记录')"]
    py += ["print('N', answer.n_obs, 'confidence', confidence, 'covariates', covs)",
           "print(answer.descriptive.to_string(index=False))",
           "print(answer.multivariate_tests.to_string(index=False))",
           "print('逐项检验为探索性分析，p 值未做多重比较校正。')",
           "print(answer.univariate_tests.to_string(index=False))",
           "print(answer.warning, answer.missing_warning)"]
    r.append(_FIT_R)
    return {"python": "\n".join(py), "r": "\n".join(r)}
