"""根据实际入模变量、进入顺序和样本规则导出独立的 Python 与 R 脚本。"""
import inspect
from math import isfinite

from .contrast_settings import r_string
from .listwise_scripts import listwise_settings, screen_lines


def _checked_blocks(dv, blocks, method):
    if (not isinstance(blocks, (list, tuple)) or not blocks
            or any(not isinstance(b, (list, tuple)) or not b for b in blocks)):
        raise ValueError("请先核实每层的变量块，不能将缺少分层设置的模型合并复算。")
    blocks = [list(b) for b in blocks]
    labels = [dv, *(v for block in blocks for v in block)]
    if any(not isinstance(x, str) or not x for x in labels) or len(labels) != len(set(labels)):
        raise ValueError("自变量块和因变量应有名称且不能重复。")
    if method == "hierarchical_regression":
        if len(blocks) < 2:
            raise ValueError("层次回归至少需要两层。")
    elif (len(blocks) != 1 or (method == "linear_regression") != (len(blocks[0]) == 1)):
        raise ValueError("回归变量块数量或自变量个数与方法不符。")
    return blocks


def regression_settings(plan, output, method):
    """仅记录模型所需字段与缺失筛查列号。不要按逗号拆分变量名。"""
    saved = getattr(plan, "regression_settings", None)
    if saved is not None:
        if not isinstance(saved, dict):
            raise ValueError("回归复现设置格式无效。")
        _checked_blocks(saved.get("dv"), saved.get("blocks"), method)
        return saved
    result = output.get("result")
    dv = getattr(result, "dependent_var", None) or (getattr(plan, "dependent_vars", None) or [None])[0]
    names = getattr(plan, "independent_vars", None) or []
    coef = getattr(result, "coef_table", None)
    if coef is not None and "变量" in coef and len(coef) > 1:
        names = list(coef["变量"])[1:]
    hierarchical = method == "hierarchical_regression"
    blocks = _checked_blocks(dv, getattr(plan, "blocks", None) if hierarchical else [names], method)
    fitted = getattr(result, "block_tests", None)
    if hierarchical and fitted is not None and (
            [", ".join(b) for b in blocks] != list(fitted["进入变量"])
            or [x for b in blocks for x in b] != names):
        raise ValueError("当前分层计划与已拟合的模型不符。")
    cols = [dv, *(x for b in blocks for x in b)]
    meta = output.get("missing_meta") or {}
    policy = meta.get("strategy") or getattr(plan, "missing_strategy", "listwise")
    fill = []
    bounds = {}
    if policy == "mean_imputation":
        fill = [x for x in cols if x in meta.get("imputed_cols", cols)]
        ranges = getattr(plan, "item_ranges", None) or {}
        for x in cols:
            if x in ranges and (x in fill or x in meta.get("oob_intercepted", {})):
                lo, hi = map(float, ranges[x])
                if not isfinite(lo) or not isfinite(hi) or hi < lo:
                    raise ValueError("变量范围无效。")
                bounds[x] = [lo, hi]
    return dict(dv=dv, blocks=blocks, fill=fill, bounds=bounds,
                n=getattr(result, "n_used", None), **listwise_settings(meta))


def regression_scripts(plan, output, method, file_name):
    from src.analysis.regression import (RegressionInputError, regression_sample,
                                         _prepare_regression, _model_test)

    opts = regression_settings(plan, output, method)
    dv, blocks = opts["dv"], opts["blocks"]
    cols = [dv, *(x for b in blocks for x in b)]
    header = "# 请使用本次分析的原始 CSV，保留输入表列顺序。每层都用同一批有效观测。"
    py = [header, "from typing import List", "import numpy as np", "import pandas as pd",
          "import statsmodels.api as sm", "from scipy import stats", "",
          *(inspect.getsource(obj) for obj in (RegressionInputError, regression_sample,
                                               _prepare_regression, _model_test)),
          f"df = pd.read_csv({file_name!r}, float_precision='round_trip')",
          f"dv = {dv!r}", f"blocks = {blocks!r}",
          "ivs = [x for b in blocks for x in b]"]
    vec = lambda items: "c(" + ", ".join(map(r_string, items)) + ")"
    r = [header, 'if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character", '
         'fileEncoding="UTF-8-BOM", na.strings=c("", "NA", "NaN"), stringsAsFactors=FALSE)',
         f'dv <- {r_string(dv)}', 'blocks <- list(' + ', '.join(map(vec, blocks)) + ')',
         'ivs <- unlist(blocks, use.names=FALSE)', 'cols <- c(dv, ivs)',
         'stopifnot(all(cols %in% names(df)), !anyDuplicated(names(df)))']
    py_screen, r_screen = screen_lines(opts)
    py.extend(py_screen)
    r.extend(r_screen)
    py.append("df = df[[dv, *ivs]].apply(pd.to_numeric, errors='coerce').astype(float)")
    r.append("for (nm in cols) df[[nm]] <- as.numeric(df[[nm]])")
    for col in cols:
        key = r_string(col)
        if col in opts.get("bounds", {}):
            lo, hi = map(float, opts["bounds"][col])
            if not isfinite(lo) or not isfinite(hi) or hi < lo:
                raise ValueError("复现设置的取值范围无效。")
            py.append(f"df[{col!r}] = df[{col!r}].where(df[{col!r}].between({lo}, {hi}))")
            r += [f"z <- df[[{key}]]", f"z[!is.na(z) & (z < {lo} | z > {hi})] <- NA_real_",
                  f"df[[{key}]] <- z"]
        if col in opts.get("fill", []):
            py += [f"z = df[{col!r}]", f"if np.isfinite(z.mean()): df[{col!r}] = z.fillna(z.mean())"]
            r += [f"z <- df[[{key}]]", "mu <- mean(z,na.rm=TRUE)",
                  "if (is.finite(mu)) z[is.na(z)] <- mu", f"df[[{key}]] <- z"]
    py += ["data = _prepare_regression(df, dv, ivs)", "n = len(data)"]
    r += ["data <- as.matrix(df[cols])",
          "data <- data[apply(is.finite(data), 1L, all),,drop=FALSE]", "n <- nrow(data)"]
    if opts.get("n") is not None:
        n = int(opts["n"])
        py.append(f"if n != {n}: raise ValueError('与原分析有效样本数不一致')")
        r.append(f"stopifnot(n == {n})")
    return {"python": "\n".join([*py, _PYTHON]), "r": "\n".join([*r, _R])}


_PYTHON = """
steps, entered = [], []
previous = None
for block in blocks:
    entered.extend(block)
    model = sm.OLS(data[dv], sm.add_constant(data[entered])).fit()
    overall_f, overall_p = _model_test(model)
    gain = max(0., (model.centered_tss if previous is None else previous) - model.ssr)
    previous = model.ssr
    f = p = np.nan
    if overall_p is not None:
        f = gain / model.ssr * model.df_resid / len(block)
        p = stats.f.sf(f, len(block), model.df_resid)
    steps.append(dict(added=block, r2=model.rsquared, change=gain/model.centered_tss,
                      f_change=f, p_change=p, adjusted=model.rsquared_adj,
                      overall_f=overall_f, overall_p=overall_p))
coefficients = pd.DataFrame(dict(B=model.params, SE=model.bse if overall_p is not None else np.nan,
                                 t=model.tvalues if overall_p is not None else np.nan,
                                 p=model.pvalues if overall_p is not None else np.nan))
answer = dict(n=n, steps=steps, coefficients=coefficients)
print('N =', n)
print(pd.DataFrame(steps).to_string(index=False))
print(coefficients)
"""

# Use the same centered projection and machine-precision bound as the Python fit.
REGRESSION_EXACT_R = """
regression_is_exact <- function(x, y, qr_tol) {
  xc <- scale(sweep(x,2,x[1,],"-"), center=TRUE, scale=FALSE)
  yc <- y-y[1]
  yc <- yc-mean(yc)
  tol <- .Machine$double.eps*max(dim(xc))*sqrt(sum(yc^2))
  sqrt(sum(lm.fit(xc,yc,tol=qr_tol)$residuals^2)) <= tol
}
"""


_R = REGRESSION_EXACT_R + """
y <- data[,1]
x <- data[,-1,drop=FALSE]
stopifnot(n > ncol(x)+1, var(y)>0, qr(cbind(1,x))$rank == ncol(x)+1)
tss <- sum((y-mean(y))^2)
previous <- tss
steps <- list()
k <- 0L
for (i in seq_along(blocks)) {
  w <- length(blocks[[i]])
  k <- k+w
  sub <- x[,seq_len(k),drop=FALSE]
  d <- data.frame(y, sub, check.names=FALSE)
  names(d) <- c("y",paste0("v",seq_len(k)))
  fit <- lm(y ~ ., data=d)
  stopifnot(fit$rank == k+1)
  # 去掉大偏移后再判定完全拟合，避免误报显著。
  exact <- regression_is_exact(sub, y, 1e-7)
  rss <- sum(residuals(fit)^2)
  gain <- max(0,previous-rss)
  previous <- rss
  df2 <- df.residual(fit)
  f <- overall <- NA_real_
  if (!exact) {
    f <- gain/rss*df2/w
    overall <- (tss-rss)/rss*df2/k
  }
  steps[[i]] <- data.frame(added=paste(blocks[[i]],collapse=", "), r2=1-rss/tss,
                            change=gain/tss, f_change=f, p_change=pf(f,w,df2,lower.tail=FALSE),
                            adjusted=1-rss/tss*(n-1)/df2, overall_f=overall,
                            overall_p=pf(overall,k,df2,lower.tail=FALSE))
}
co <- if (exact) cbind(B=coef(fit),SE=NA_real_,t=NA_real_,p=NA_real_) else coef(summary(fit))
rownames(co) <- c("(Intercept)",ivs)
answer <- list(n=n,steps=do.call(rbind,steps),coefficients=co)
print(answer)
"""
