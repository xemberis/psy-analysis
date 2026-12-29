"""Direct and saved moderation analyses with the original pointwise confidence level."""
from .contrast_settings import contrast_settings, r_string
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def moderation_settings(plan, output):
    fit = output.get("result")
    meta = output.get("missing_meta") or {}
    cfg = contrast_settings(plan, fit)
    if meta.get("strategy") and meta["strategy"] != cfg["missing_strategy"]:
        raise ValueError("调节分析的缺失策略已变更。")
    sample = getattr(plan, "moderation_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
        if meta:
            selected = (list(plan.independent_vars or [])[:2] + list(plan.dependent_vars or [])[:1]
                        + list(getattr(plan, "covariates", None) or []))
            sample.update(imputed=[c for c in selected if c in meta.get("imputed_cols", [])],
                          filter_group=bool(meta.get("moderator_filtered")))
        if getattr(fit, "simple_slopes", None) is not None and getattr(fit, "model_summary", None) is not None:
            if not fit.model_summary.empty and not fit.simple_slopes.empty:
                predictors = list(plan.independent_vars or [])
                if len(predictors) < 2 or getattr(fit, "moderator_name", None) != predictors[1]:
                    raise ValueError("调节变量与原分析不符。")
                sample.update(n=int(fit.model_summary.iat[0, 1]), binary=len(fit.simple_slopes) == 2)
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("调节分析样本记录无效。")
    if "n" in sample and (type(sample["n"]) is not int or sample["n"] < 5 or type(sample.get("binary")) is not bool):
        raise ValueError("请核对原模型有效人数与调节变量类型。")
    screen_lines(sample)
    return dict(cfg, moderation_sample=sample)


_FIT_R = r"""df <- df[complete.cases(df[,cols,drop=FALSE]),,drop=FALSE]
w0 <- df[[w]]
W <- decimal_score(w0)
if (anyNA(W) || length(unique(W)) < length(unique(w0))) {
    lev <- sort(unique(enc2utf8(w0)),method="radix")
    stopifnot(length(lev)==2)
    W <- match(w0,lev)-1
    print(data.frame(group=lev,code=0:1))
}
df[[w]] <- W
n <- length(W)
binary <- length(unique(W))==2
if (!is.null(expected)) stopifnot(n==expected,binary==expected_binary)
stopifnot(n>4+length(controls),all(is.finite(as.matrix(df[,cols,drop=FALSE]))))
A <- as.matrix(df[,cols,drop=FALSE])
Z <- scale(A)
mu <- attr(Z,"scaled:center")
sc <- attr(Z,"scaled:scale")
stopifnot(all(is.finite(Z)),all(sc>0))
design <- cbind(1,Z[,1],Z[,2],Z[,1]*Z[,2],Z[,controls,drop=FALSE])
fit <- lm.fit(design,Z[,3],tol=.Machine$double.eps*n)
stopifnot(fit$rank==ncol(design))
rss <- sum(fit$residuals^2)
stopifnot(rss>.Machine$double.eps^2*n*100)
v <- fit$df.residual
inv <- order(fit$qr$pivot)
covmat <- chol2inv(qr.R(fit$qr))[inv,inv,drop=FALSE]*(rss/v)
critical <- qt((1-confidence)/2,v,lower.tail=FALSE)
units <- sc[3]/c(1,sc[1],sc[2],sc[1]*sc[2],sc[controls])
B <- as.numeric(fit$coefficients*units)
B[1] <- B[1]+mu[3]
SE <- as.numeric(sqrt(diag(covmat))*units)
label <- c("Intercept",cols[1:2],paste(cols[1],cols[2],sep=" × "),controls)
coefficients <- data.frame(term=label,B=B,SE=SE,t=B/SE,p=2*pt(-abs(B/SE),v),
                            lower=B-critical*SE,upper=B+critical*SE)
change <- (B[4]/SE[4])^2/v*rss/sum(Z[,3]^2)
idx <- c(2,4)
b <- as.numeric(fit$coefficients[idx]*sc[3]/sc[1])
V <- covmat[idx,idx]*(sc[3]/sc[1])^2
slope_at <- function(at) {
    z <- (at-mu[2])/sc[2]
    slope <- b[1]+b[2]*z
    se <- sqrt(rowSums((cbind(1,z)%*%t(chol(V)))^2))
    data.frame(w=at,slope=slope,se=se,t=slope/se,p=2*pt(-abs(slope/se),v),
               lower=slope-critical*se,upper=slope+critical*se,predicted=B[1]+B[3]*(at-mu[2]))
}
points <- if(binary) sort(unique(W)) else c(max(min(W),mu[2]-sc[2]),mu[2],min(max(W),mu[2]+sc[2]))
slopes <- slope_at(as.numeric(points))
bounds <- numeric()
significant <- NULL
if (!binary) {
    # 求解斜率区间端点为零的方程，只报告实际观测范围内的临界点。
    P <- tcrossprod(b)-critical^2*V
    abc <- c(P[2,2],2*P[1,2],P[1,1])
    if (max(abs(abc))>0) abc <- abc/max(abs(abc))
    a <- abc[1]
    d <- abc[2]
    e <- abc[3]
    roots <- numeric()
    if (a==0) {
        if (d!=0) roots <- -e/d
    } else {
        disc <- d^2-4*a*e
        tol <- 16*.Machine$double.eps*(d^2+abs(4*a*e))
        if (abs(disc)<=tol) roots <- -d/(2*a)
        if (disc>tol) {
            h <- -(d+if(d>=0) sqrt(disc) else -sqrt(disc))/2
            roots <- c(h/a,e/h)
        }
    }
    raw <- sort(unique(mu[2]+sc[2]*roots))
    bounds <- raw[is.finite(raw)&raw>=min(W)&raw<=max(W)]
    obs <- slope_at(W)
    significant <- sum(obs$lower>0 | obs$upper<0)
}
answer <- list(n=n,confidence=confidence,coefficients=coefficients,change=change,
               slopes=slopes,bounds=bounds,significant=significant)
print(answer,digits=10)"""


def moderation_scripts(plan, output, file_name, ivs, dvs, covs):
    if len(ivs) < 2 or not dvs:
        raise ValueError("请指定自变量、调节变量与结果变量。")
    x, w, y = ivs[0], ivs[1], dvs[0]
    cols = [x, w, y, *covs]
    if not all(isinstance(c, str) and c for c in cols) or len(set(cols)) != len(cols):
        raise ValueError("调节模型的变量缺失或重复。")
    cfg = moderation_settings(plan, output)
    sample = cfg["moderation_sample"]
    level = cfg["confidence_level"]
    missing = cfg["missing_strategy"]
    note = f"# 使用同一份 UTF-8 CSV，保持行列顺序，缺失留空。{missing}，{100*level:g}% 逐点区间。"
    if not sample.get("recorded"):
        note += "\n# 未保存完整的样本筛选设置，请核对有效人数、编码和缺失处理。"
    py = [note, "# 在项目 Python 环境中运行。", "import pandas as pd", "import numpy as np",
          "from src.analysis import advanced",
          f"df = pd.read_csv({str(file_name)!r},dtype=str,keep_default_na=False,na_values=[''])",
          f"x,w,y,controls = {x!r},{w!r},{y!r},{covs!r}", "cols = [x,w,y,*controls]"]
    r = [note, 'if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         f'df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses="character",'
         'fileEncoding="UTF-8-BOM",na.strings="",stringsAsFactors=FALSE)',
         DECIMAL_SCORE_R, "cols <- c(" + ",".join(map(r_string, cols)) + ")",
         "controls <- cols[-(1:3)]", "w <- cols[2]", f"confidence <- {level!r}",
         "stopifnot(all(cols %in% names(df)),!anyDuplicated(names(df)))"]
    if missing == "listwise":
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
    py += ["df = df[cols].copy()", "df[w] = df[w].mask(df[w].str.strip()=='')",
           "for nm in [x,y,*controls]: df[nm] = pd.to_numeric(df[nm],errors='coerce')"]
    r += ["df <- df[,cols,drop=FALSE]", "df[[w]][!nzchar(trimws(df[[w]]))] <- NA_character_",
          "for(nm in cols[-2]) df[[nm]] <- decimal_score(df[[nm]])"]
    if missing == "mean_imputation":
        note = "# 常规区间未计入插补的不确定性。"
        py.append(note)
        r.append(note)
        if sample.get("filter_group"):
            py.append("df = df.loc[df[w].notna()].copy()")
            r.append("df <- df[!is.na(df[[w]]),,drop=FALSE]")
        impute = sample.get("imputed", [x, y, *covs])
        if not isinstance(impute, list) or not all(c in cols for c in impute):
            raise ValueError("原插补列与调节模型不符。")
        for col in impute:
            py.append(f"z = pd.to_numeric(df[{col!r}],errors='coerce')")
            r.append(f"z <- decimal_score(df[[{r_string(col)}]])")
            if col in cfg.get("item_ranges", {}):
                lo, hi = cfg["item_ranges"][col]
                py.append(f"z = z.where(z.between({lo!r},{hi!r}))")
                r.append(f"z[z < {lo!r} | z > {hi!r}] <- NA_real_")
            py.append(f"df[{col!r}] = z.fillna(z.mean())")
            r += ["z[is.na(z)] <- mean(z,na.rm=TRUE)", f"df[[{r_string(col)}]] <- z"]
    py.append(f"res = advanced.moderation_analysis(df,x,w,y,covariates=controls,confidence={level!r})")
    if (n := sample.get("n")) is not None:
        binary = sample["binary"]
        py += [f"if res.model_summary.iat[0,1] != {n} or (len(res.simple_slopes)==2) != {binary!r}:",
               "    raise ValueError('有效人数或调节变量类型与原分析不符')"]
        r += [f"expected <- {n}", f"expected_binary <- {str(binary).upper()}"]
    else:
        r.append("expected <- NULL")
    py += ["print(res.model_summary)", "print(res.coef_table)", "print(res.simple_slopes)",
           "if res.jn_result is not None: print(res.jn_result['bounds_in_range'])"]
    r.append(_FIT_R)
    return {"python": "\n".join(py), "r": "\n".join(r)}
