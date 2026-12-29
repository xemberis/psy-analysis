"""Fit-specific Cohen and Fleiss downloads. Only level positions and totals are saved."""
from numbers import Real

from .contrast_settings import _number, r_string
from .numeric_reference import DECIMAL_SCORE_R


def rating_settings(fit):
    totals = getattr(fit, "rating_totals", None)
    levels = list(getattr(fit, "category_order", None) or [])
    if not totals or len(totals) != len(levels):
        raise ValueError("缺少各等级评分数。")
    used = [i for i, n in enumerate(totals) if n]
    numeric = all(isinstance(levels[i], Real) and not isinstance(levels[i], bool) for i in used)
    if not numeric and not all(isinstance(levels[i], (str, bool)) for i in used):
        raise ValueError("混合类型评分无法从 CSV 无歧义恢复。")
    used.sort(key=lambda i: levels[i] if numeric else str(levels[i]))
    return dict(method=fit.test_type, numeric=numeric, confidence=fit.confidence_level,
                weights=fit.kappa_weights, n=fit.n_cases, width=len(levels),
                slots=[i + 1 for i in used], counts=[int(totals[i]) for i in used])


def _validate(cfg, method, items):
    if not isinstance(cfg, dict) or cfg.get("method") != method:
        raise ValueError("评分方法与复算依据不符。")
    pair = method == "cohens_kappa"
    width, n = cfg.get("width"), cfg.get("n")
    slots, counts = cfg.get("slots"), cfg.get("counts")
    if (not all(isinstance(name, str) and name for name in items) or len(set(items)) != len(items)
            or (len(items) != 2 if pair else len(items) < 3)
            or type(cfg.get("numeric")) is not bool or type(n) is not int or n < 10
            or type(width) is not int or width < 2 or (pair and width > 1024)
            or not isinstance(slots, list) or not isinstance(counts, list) or len(slots) < 2
            or len(slots) != len(counts) or any(type(i) is not int or i < 1 for i in slots + counts)
            or len(set(slots)) != len(slots) or max(slots) > width or sum(counts) != n * len(items)
            or "weights" not in cfg or cfg["weights"] not in (None, "linear", "quadratic")
            or (not pair and cfg["weights"] is not None) or not 0 < _number(cfg.get("confidence")) < 1):
        raise ValueError("请核对评分列、等级间距、权重或有效评分数。")


def fitted_scripts(plan, output, method, file_name):
    fit = (output or {}).get("result")
    if getattr(fit, "rating_totals", None):
        cfg = rating_settings(fit)
        items = list(fit.rating_columns)
    else:
        cfg = getattr(plan, "rating_settings", None)
        if cfg is None:
            return None
        items = list(plan.dependent_vars or [])
    _validate(cfg, method, items)
    pair = method == "cohens_kappa"
    level = _number(cfg["confidence"])
    n, width, weights = cfg["n"], cfg["width"], cfg["weights"]
    counts, slots = cfg["counts"], cfg["slots"]
    note = ("# 在原表上按完整评分对象计算。按排序位置核对各级评分总数，保留未被选中的等级间距。"
            if pair else "# 在原表上按完整评分对象计算 Fleiss κ。只报告点估计。")
    py = [note, "# 在项目 Python 环境执行。", "import pandas as pd", "import numpy as np",
          "from src.analysis import reliability", f"items = {items!r}",
          f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])[items]"]
    if cfg["numeric"]:
        py += [r"df = df.replace(r'^\s*$', np.nan, regex=True).apply(pd.to_numeric, errors='raise')"]
    py += ["x = reliability.prepare_ratings(df, items).dropna()",
           "values, counts = np.unique(x.to_numpy().ravel(), return_counts=True)",
           f"if len(x) != {n} or counts.tolist() != {counts!r}:",
           "    raise ValueError('完整评分人数或各等级评分数与原分析不符')",
           f"mapping = dict(zip(values, {slots!r}))",
           "x = x.apply(lambda series: series.map(mapping))"]
    if pair:
        py += [f"result = reliability.cohens_kappa(x, *items, weights={weights!r},",
               f"    confidence={level!r}, category_order=list(range(1, {width+1})))",
               "print(result.estimate, result.ci_lower, result.ci_upper, result.n_cases)"]
    else:
        py += ["result = reliability.fleiss_kappa(x, items)", "print(result.estimate, result.n_cases)"]

    r = [note, 'if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
         'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))',
         f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character",'
         'fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)',
         'items <- c(' + ','.join(map(r_string, items)) + ')',
         'stopifnot(!anyDuplicated(names(df)))', 'x <- df[,items,drop=FALSE]']
    if cfg["numeric"]:
        r.append(DECIMAL_SCORE_R)
    r += ['x[] <- lapply(x,function(z){',
          r'  z[!nzchar(trimws(z,whitespace="[\\h\\v]"))] <- NA']
    if cfg["numeric"]:
        r += ['  v <- decimal_score(z)', '  stopifnot(!any(is.na(v) & !is.na(z)))',
              '  v[!is.finite(v)] <- NA_real_', '  v']
    else:
        r.append('  enc2utf8(z)')
    r += ['})', 'x <- as.matrix(na.omit(x))', f'stopifnot(nrow(x)=={n})',
          'lev <- sort(unique(c(x)),method="radix")',
          'slots <- c(' + ','.join(map(str, slots)) + ')',
          'expected <- c(' + ','.join(map(str, counts)) + ')',
          'idx <- match(c(x),lev)', 'stopifnot(length(lev)==length(slots),all(tabulate(idx)==expected))',
          'x <- matrix(slots[idx],nrow=nrow(x))', 'ci <- c(NA_real_,NA_real_)']
    if pair:
        power = {None: 0, "linear": 1, "quadratic": 2}[weights]
        r += [f'level <- {level!r}', f'w <- {power}', f'labels <- seq_len({width})',
              'X <- table(factor(x[,1],levels=labels),factor(x[,2],levels=labels))',
              'D <- abs(row(X)-col(X))/(nrow(X)-1)',
              'if (w==0) D <- 1-diag(nrow(X)) else D <- D^w',
              'p <- X/sum(X)', 'a <- rowSums(p)', 'b <- colSums(p)',
              'e <- sum(outer(a,b)*D)', 'stopifnot(e>0)', 'kappa <- 1-sum(D*p)/e',
              'deriv <- outer(c(D%*%b),c(t(D)%*%a),"+")',
              'z <- ((1-kappa)*deriv-D)/e', 'se <- sqrt(sum(p*(z-sum(p*z))^2)/sum(X))',
              'if (is.finite(se) && se>=10*.Machine$double.eps) {',
              '  ci <- kappa+qnorm(c((1-level)/2,(1+level)/2))*se', '  print(ci)', '}']
    else:
        r += ['chance <- sum((as.numeric(table(x))/length(x))^2)',
              'same <- 0', 'for (i in 2:ncol(x)) for (j in seq_len(i-1)) same <- same+sum(x[,i]==x[,j])',
              'agreement <- same/(nrow(x)*choose(ncol(x),2))', 'stopifnot(chance<1)',
              'kappa <- (agreement-chance)/(1-chance)']
    r.append('print(c(N=nrow(x),kappa=kappa))')
    return {"python": "\n".join(py), "r": "\n".join(r)}
