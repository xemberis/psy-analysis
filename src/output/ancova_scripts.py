"""Standalone downloads for a common-slope model. The settings contain no observed group labels."""
import inspect

from .contrast_settings import contrast_settings, r_string
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def ancova_settings(plan, output):
    fitted = output.get("result")
    meta = output.get("missing_meta") or {}
    cfg = contrast_settings(plan, fitted)
    if meta.get("strategy") and meta["strategy"] != cfg["missing_strategy"]:
        raise ValueError("缺失处理方法与已分析的样本不符。")
    sample = getattr(plan, "ancova_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
        if fitted is not None and getattr(fitted, "n_used", None) is not None:
            sample.update(n=int(fitted.n_used), sizes=[int(v) for v in fitted.coef_table["N"]])
    validate_group_sample(sample)
    return dict(cfg, ancova_sample=sample)


def validate_group_sample(sample):
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("分组样本记录无效。")
    if "sizes" in sample or "n" in sample:
        sizes = sample.get("sizes")
        if (not isinstance(sizes, list) or len(sizes) < 2 or type(sample.get("n")) is not int
                or any(type(v) is not int or v < 1 for v in sizes) or sum(sizes) != sample["n"]):
            raise ValueError("组别人数与有效样本数不一致。")
    screen_lines(sample)


_FIT_R = r"""# Use numeric design columns so user labels never become formula terms.
keep <- complete.cases(df[,cols,drop=FALSE])
df <- df[keep,,drop=FALSE]
labels <- unique(df[[group]])
g <- match(df[[group]],labels)
n <- length(g)
k <- length(labels)
sizes <- tabulate(g,nbins=k)
if (!is.null(expected)) stopifnot(length(sizes)==length(expected),all(sizes==expected))
z <- as.matrix(df[,covs,drop=FALSE])
v <- df[[dv]]
p <- ncol(z)
stopifnot(k >= 2L, n > k+p)
center <- colMeans(z)
z <- sweep(z,2,center)
sc <- apply(abs(z),2,max)
stopifnot(all(is.finite(sc)), all(sc>0))
z <- sweep(z,2,sc,"/")
v0 <- mean(v)
y <- v - v0
d <- model.matrix(~0 + factor(g))
fit <- lm.fit(cbind(d,z),y)
stopifnot(fit$rank==k+p)
err <- sum(fit$residuals^2)
stopifnot(is.finite(err), sqrt(err) > .Machine$double.eps*n*sqrt(sum(y^2)))
mse <- err / fit$df.residual
beta <- fit$coefficients[seq_len(k)]
# Orthogonal projection onto the space not explained by the reduced model.
delta <- lm.fit(cbind(1,z),beta[g])$residuals
ss <- sum(delta^2)
if (sqrt(ss) <= .Machine$double.eps*n*sqrt(sum(y^2))) ss <- 0
stat <- ss/(k-1)/mse
prob <- pf(stat,k-1,fit$df.residual,lower.tail=FALSE)
order_beta <- match(seq_len(k),fit$qr$pivot)
se <- sqrt(mse*diag(chol2inv(qr.R(fit$qr)))[order_beta])
margin <- qt((1-confidence)/2,fit$df.residual,lower.tail=FALSE)*se
adjusted <- v0+beta
means <- data.frame(label=labels,n=sizes,raw=as.numeric(tapply(v,g,mean)),
                    adjusted=adjusted,se=se,lower=adjusted-margin,upper=adjusted+margin)
answer <- list(test=c(F=stat,p=prob,partial_eta_sq=ss/(ss+err)),df=c(k-1,fit$df.residual),
               center=center,confidence=confidence,means=means)
if (any(vapply(seq_len(p), function(i)
      any(tapply(z[,i],g,min)>0 | tapply(z[,i],g,max)<0),logical(1)))) {
    message("部分组的调整涉及外推。")
}
print(answer,digits=10)"""


def group_design_lines(cfg, sample, file_name, dvs, group, covs):
    """Share CSV parsing, listwise screening and imputation across linear group models."""
    from src.analysis.group_sample import finite_measurement, missing_group_mask
    cols = [*dvs, *covs]
    if (not dvs or len(set([*cols, group])) != len(cols)+1
            or not all(isinstance(v, str) and v for v in [*cols, group])):
        raise ValueError("请核对因变量、组别与协变量，不可重复选择同一列。")
    policy, level = cfg["missing_strategy"], cfg["confidence_level"]
    header = "# 使用本次分析的原始 UTF-8 CSV，保持行列顺序。缺失留空，分组按原文本读取。"
    if not sample.get("recorded"):
        header += "\n# 缺少原始样本筛选记录，请核对缺失处理、有效人数和置信水平。"
    py = [header, "from numbers import Real", "import math", "import numpy as np",
          "import pandas as pd", "from scipy import stats", "from scipy.stats import t",
          *(inspect.getsource(f) for f in (finite_measurement, missing_group_mask)),
          f"dvs, group, covs = {dvs!r}, {group!r}, {covs!r}",
          f"confidence = {level!r}", "cols = [*dvs, *covs]",
          f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])"]
    r = [header, 'if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character", '
         'fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)',
         'dvs <- c(' + ','.join(map(r_string, dvs)) + ')', f'group <- {r_string(group)}',
         'covs <- c(' + ','.join(map(r_string, covs)) + ')', 'cols <- c(dvs,covs)',
         f'confidence <- {level!r}', 'stopifnot(all(c(group,cols) %in% names(df)), !anyDuplicated(names(df)))']
    if policy == "listwise":
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
    py += ["df = df.loc[~missing_group_mask(df[group])].copy()",
           "for col in cols: df[col] = finite_measurement(df[col])"]
    r += [DECIMAL_SCORE_R, "valid <- !is.na(df[[group]]) & nzchar(trimws(df[[group]]))",
          "df <- df[valid,,drop=FALSE]",
          "for (nm in cols) {", "    x <- decimal_score(df[[nm]])",
          "    x[!is.finite(x)] <- NA_real_", "    df[[nm]] <- x", "}"]
    if policy == "mean_imputation":
        note = "# 先剔除无分组的行，再按列均值插补。常规区间未计入插补的不确定性。"
        py += [note]
        r += [note]
        for name, (lo, hi) in cfg.get("item_ranges", {}).items():
            py += [f"x = df[{name!r}]", f"df[{name!r}] = x.where(x.between({lo!r}, {hi!r}))"]
            r += [f"x <- df[[{r_string(name)}]]", f"x[x < {lo!r} | x > {hi!r}] <- NA_real_",
                  f"df[[{r_string(name)}]] <- x"]
        py.append("df[cols] = df[cols].fillna(df[cols].mean())")
        r.append("for(nm in cols) df[[nm]][is.na(df[[nm]])] <- mean(df[[nm]],na.rm=TRUE)")
    sizes = sample.get("sizes")
    r.append("expected <- c(" + ",".join(map(str,sizes)) + ")" if sizes else "expected <- NULL")
    return py, r


def ancova_scripts(plan, output, file_name, dv, group, covs):
    from src.analysis.ancova import fit_ancova, ancova_sample
    from src.analysis.descriptive import grouped_descriptive
    from src.analysis.slope_inference import critical_t

    if not covs:
        raise ValueError("请指定至少一个协变量。")
    cfg = ancova_settings(plan, output)
    sample = cfg["ancova_sample"]
    py, r = group_design_lines(cfg, sample, file_name, [dv], group, covs)
    py.extend(inspect.getsource(f) for f in (grouped_descriptive, critical_t, ancova_sample, fit_ancova))
    py += ["answer = fit_ancova(df, dvs[0], group, covs, confidence)"]
    r.append("dv <- dvs[1]")
    if sizes := sample.get("sizes"):
        py += [f"if answer['coef_table']['N'].tolist() != {sizes!r}:",
               "    raise ValueError('各组人数与原分析不符，请核对原始分组和缺失记录')"]
    py += ["print('N', answer['n_used'], 'covariates', answer['covariate_means'])",
           "print(answer['model_summary'].to_string(index=False))",
           "print('partial eta squared', answer['effect_size'])",
           "print(answer['coef_table'].to_string(index=False))",
           "if answer['warning']: print(answer['warning'])"]
    r.append(_FIT_R)
    return {"python": "\n".join(py), "r": "\n".join(r)}
