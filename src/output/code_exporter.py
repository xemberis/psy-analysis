"""jamovi / JASP Syntax Mode 风格可复现代码生成器。

根据 AnalysisPlan（及可选的运行结果 output），自动生成可直接运行的：
1. R 复现脚本（采用心理学界主流 bruceR / lavaan / lme4 / psych / metafor 写法）
2. Python 复现脚本（采用 pandas / scipy / statsmodels / pingouin / semopy 写法）

零模型调用，确定性生成，便于研究生提交审稿复现材料与导师独立核验。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _r_str(val: str) -> str:
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _r_vec(items: List[str]) -> str:
    if not items:
        return "c()"
    return "c(" + ", ".join(_r_str(x) for x in items) + ")"


def _py_list(items: List[str]) -> str:
    return repr(list(items))


def _resolve_canonical(test_type: str) -> str:
    try:
        from src.analysis.method_catalog import resolve_method_id
        return resolve_method_id(test_type or "")
    except Exception:
        return str(test_type or "")


def _r_header(file_name: str, missing_strategy: str, packages: List[str]) -> List[str]:
    pkg_lines = [f"library({p})" for p in packages]
    lines = [
        "# ============================================================",
        "# Psy-Analysis 可复现分析脚本（R · Syntax Mode）",
        "# 说明：运行前请确保已安装所需 R 包（如 install.packages('bruceR', dep=TRUE)）",
        "# ============================================================",
        *pkg_lines,
        "",
        f"df <- import({_r_str(file_name)})" if "bruceR" in packages else f'df <- read.csv({_r_str(file_name)}, check.names = FALSE)',
    ]
    if missing_strategy == "listwise":
        lines.append("# 缺失处理：listwise（整行删除含缺失的观测）")
    elif missing_strategy == "mean_imputation":
        lines.append("# 缺失处理：均值插补（请在正式分析前确认域外值已标为 NA）")
    else:
        lines.append(f"# 缺失处理策略：{missing_strategy}")
    lines.append("")
    return lines


def _py_header(file_name: str, missing_strategy: str, imports: List[str]) -> List[str]:
    lines = [
        "# ============================================================",
        "# Psy-Analysis 可复现分析脚本（Python · Syntax Mode）",
        "# ============================================================",
        "import numpy as np",
        "import pandas as pd",
        *imports,
        "",
        f"df = pd.read_csv({file_name!r})",
    ]
    if missing_strategy == "listwise":
        lines.append("# 缺失处理：listwise")
    else:
        lines.append(f"# 缺失处理策略：{missing_strategy}")
    lines.append("")
    return lines


def _longitudinal_scripts(plan, method, file_name, missing, confidence):
    from src.analysis.panel_spec import from_plan, growth_syntax
    from src.analysis.panel_stats import panel_syntax

    try:
        spec = from_plan(plan, method)
    except ValueError as exc:
        note = "# 请检查波次设置后重新导出。" + str(exc).replace("\n", " ")
        return {"r": note, "python": note}
    if method == "clpm":
        names = [f"{prefix}{j+1}" for j in range(len(spec.x)) for prefix in "xy"]
        syntax = panel_syntax(len(spec.x),spec.random_intercept)
        args = dict(independent_vars=list(spec.x),dependent_vars=list(spec.y),
                    longitudinal_waves=[dict(x_waves=list(spec.x),y_waves=list(spec.y),
                                               random_intercept=spec.random_intercept)])
        command = "fit <- lavaan(model, data = d, estimator = 'ML', fixed.x = FALSE, meanstructure = FALSE)"
    else:
        names = [f"z{j+1}" for j in range(len(spec.waves))]+[f"c{i+1}" for i in range(len(spec.predictors))]
        syntax = growth_syntax(spec)
        args = dict(dependent_vars=list(spec.waves),covariates=list(spec.predictors),
                    longitudinal_waves=[dict(waves=list(spec.waves),time_scores=list(spec.times),
                                               predictors=list(spec.predictors))])
        command = "fit <- growth(model, data = d, estimator = 'ML', fixed.x = TRUE)"
    args.update(test_type=method,confidence_level=confidence,missing_strategy=missing)
    ranges = getattr(plan,"item_ranges",None)
    if ranges:
        args["item_ranges"] = ranges
    py = _py_header(file_name,missing,["from src.analysis.runner import run_analysis",
                                       "from src.parser.intent_resolver import AnalysisPlan"])
    py += [f"plan = AnalysisPlan(**{args!r})", "out = run_analysis(df, plan)", "res = out['result']",
           "if res is None: raise ValueError(out['errors'])", "print(res.column_map)",
           "print(res.fit_indices)", "print(res.path_table)",
           "if res.growth_params is not None: print(res.growth_params)", "print(res.warnings)"]
    r = _r_header(file_name,missing,["lavaan"])
    r += ["# 使用和 Python 相同的完整个案。R 的默认 RMSEA 分母与项目口径可能不同。"]
    if missing=="listwise":
        r += ["num <- vapply(df, is.numeric, logical(1))",
              "if (any(num)) df <- df[complete.cases(df[, num, drop = FALSE]), , drop = FALSE]"]
    elif missing!="pairwise":
        r += ["# 需先在项目中导出同一预处理后的数据。不要直接对原始表执行此对照。",
              'if (!isTRUE(getOption("preprocessed.input"))) stop("请先核对预处理后的数据并设置 options(preprocessed.input=TRUE)")']
    r += [f"original <- {_r_vec(spec.columns)}", "d <- df[, original, drop=FALSE]",
          f"names(d) <- {_r_vec(names)}",
          "d[] <- lapply(d, function(x) if (is.logical(x)) as.numeric(x) else as.numeric(as.character(x)))",
          "d <- na.omit(d)", "print(data.frame(alias=names(d),original=original))"]
    if method=="lgcm" and spec.predictors:
        r += [f"pred <- {_r_vec(names[len(spec.waves):])}", "d[pred] <- lapply(d[pred],function(v) v-mean(v))"]
    r += ["model <- '",syntax,"'",command,'stopifnot(lavInspect(fit, "converged"), lavInspect(fit, "post.check"))',
          "summary(fit, fit.measures=TRUE,standardized=TRUE)",
          f"print(parameterEstimates(fit,ci=TRUE,level={confidence!r},standardized=TRUE))"]
    return {"r":"\n".join(r),"python":"\n".join(py)}


def _latent_scripts(plan, method, file_name, missing, factors, paths, level, seed):
    """Python replays the saved model. R uses independent ML and percentile draws."""
    from src.analysis.cfa import _build_model_syntax
    draws = int(getattr(plan, "n_bootstrap", 200))
    if not factors:
        items = list(getattr(plan, "dependent_vars", []) or [])
        count = int(getattr(plan, "n_factors", None) or 1)
        k = len(items) // count
        factors = {f"因子{j+1}": items[j*k:(j+1)*k if j+1 < count else None] for j in range(count)}
    items = list(dict.fromkeys(v for cols in factors.values() for v in cols))
    if method == "sem":
        syntax = [name+" =~ "+" + ".join(cols) for name, cols in factors.items()] + list(paths)
    else:
        syntax = _build_model_syntax(items, factors).splitlines()
    py = _py_header(file_name, missing, [
        "import semopy",
        "from src.parser.intent_resolver import AnalysisPlan",
        "from src.analysis.runner import run_analysis",
        "from src.output.latent_summary import latent_summary, latent_tables",
    ])
    py += [
        "# 在本项目根目录执行，沿用同一数据预处理与模型设置。",
        f"plan = AnalysisPlan(test_type={method!r}, dependent_vars={items!r},",
        f"    factor_structure={factors!r}, structural_paths={paths if method == 'sem' else []!r},",
        f"    missing_strategy={missing!r}, confidence_level={level!r},",
        f"    n_bootstrap={draws}, bootstrap_seed={seed})",
        "output = run_analysis(df, plan)",
        "res = output['result']",
        "if res is None: raise ValueError(output['errors'])",
        "print(latent_summary(res))",
        "for name, table in latent_tables(res).items(): print(name, table.to_string(index=False))",
    ]
    r = _r_header(file_name, missing, ["lavaan"]) + [
        f"d <- df[, {_r_vec(items)}, drop=FALSE]",
        "d[] <- lapply(d, function(x) {z <- as.numeric(x); z[!is.finite(z)] <- NA; z})",
    ]
    if missing == "mean_imputation":
        r.append("d[] <- lapply(d, function(x) {x[is.na(x)] <- mean(x, na.rm=TRUE); x})")
    r += [
        "d <- na.omit(d)",
        f'model <- paste({_r_vec(syntax)}, collapse="\\n")',
        f"fit <- {method}(model, data=d, estimator='ML')",
        'stopifnot(lavInspect(fit, "converged"))',
        "summary(fit, fit.measures=TRUE, standardized=TRUE, rsquare=TRUE)",
        "# 本项目的 RMSEA 分母为 N-1，以下将 lavaan 的 N 口径换算至同一尺度。",
        'if (fitMeasures(fit,"df") > 0) print(fitMeasures(fit, c("rmsea","rmsea.ci.lower","rmsea.ci.upper")) * sqrt(nrow(d)/(nrow(d)-1)))',
    ]
    if method == "sem":
        r += [
            "# 重抽使用 R 的随机数流，同一种子下各次样本与 Python 有差异。",
            f"set.seed({seed})", f"B <- {draws}L", f"level <- {level!r}",
            'paths <- subset(parameterEstimates(fit), op == "~")',
            'first <- data.frame(x=paths$rhs, m=paths$lhs)',
            'second <- data.frame(m=paths$rhs, y=paths$lhs)',
            'triples <- subset(merge(first, second, by="m"), x!=y & x!=m & y!=m)',
            'if(nrow(triples)) {',
            '  products <- function(h) {',
            '    p <- subset(parameterEstimates(h), op == "~")',
            '    pick <- function(y,x) p$est[match(paste(y,x),paste(p$lhs,p$rhs))]',
            '    with(triples, pick(m,x)*pick(y,m))',
            '  }',
            '  if(nrow(triples)) print(data.frame(x=triples$x, m=triples$m, y=triples$y, ab=products(fit)))',
            '  if(B > 0 && nrow(triples)) {',
            '    boot <- bootstrapLavaan(fit, R=B, FUN=products)',
            '    for(j in seq_len(ncol(boot))) {',
            '      v <- boot[is.finite(boot[,j]),j]',
            '      print(c(path=j, valid=length(v), planned=B))',
            '      if(length(v)>=10) print(c(SE=sd(v), quantile(v, c((1-level)/2,(1+level)/2), type=7)))',
            '    }',
            '  }',
            '}',
        ]
    return {"r": "\n".join(r), "python": "\n".join(py)}


def _legacy_categorical_readers(plan, output, method, file_name, missing, dv, ivs, level):
    from src.analysis.logistic_regression import _label
    record = (output or {}).get("result")
    categories = list(getattr(record, "categories", []) or [])
    ref = getattr(record, "reference", None)
    if ref is None:
        ref = getattr(plan, "reference_category", None)
    if ref is not None:
        ref = _label(ref)
    order = [_label(v) for v in (getattr(plan, "category_order", []) or [])]
    ordinal = method == "ordinal_logistic"
    binary = method == "binary_logistic"
    if ordinal and categories:
        order = categories
    cutoff = float(getattr(plan, "classification_threshold", .5))
    if missing == "pairwise":
        missing = "listwise"
    bounds = {v: list(map(float,b)) for v,b in (getattr(plan,"item_ranges",None) or {}).items()
              if v in ivs and missing == "mean_imputation"}
    py = _py_header(file_name, missing, [
        "from src.parser.intent_resolver import AnalysisPlan",
        "from src.analysis.runner import run_analysis",
        "from src.output.logistic_summary import logistic_summary",
    ])
    py += [
        "# 在本项目根目录执行。",
        f"plan = AnalysisPlan(test_type={method!r}, dependent_vars={[dv]!r}, independent_vars={ivs!r},",
        f"    confidence_level={level!r}, reference_category={ref!r}, category_order={order!r},",
        f"    classification_threshold={cutoff!r}, missing_strategy={missing!r}, item_ranges={bounds!r})",
        "output = run_analysis(df, plan)",
        "res = output['result']",
        "if res is None: raise ValueError(output['errors'])",
        "print(logistic_summary(res))",
        "print(res.coef_table.to_string(index=False))",
        "print(res.classification_table)",
    ]
    r = _r_header(file_name, missing, ["stats"] if binary else ["MASS" if ordinal else "nnet"])
    r += [
        f"vars <- {_r_vec([dv,*ivs])}",
        "d <- df[,vars,drop=FALSE]",
        'names(d) <- c("y",paste0("x",seq_len(ncol(d)-1)))',
        "print(setNames(vars,names(d)))",
        'if(is.numeric(d$y)) d$y[!is.finite(d$y)] <- NA',
        'if(is.logical(d$y)) d$y <- ifelse(d$y,"True","False")',
        'd <- d[!is.na(d$y) & nzchar(trimws(as.character(d$y))),,drop=FALSE]',
        'd[-1] <- lapply(d[-1],function(v){x <- as.numeric(v); x[!is.finite(x)] <- NA; x})',
    ]
    for v,(low,high) in bounds.items():
        key = "x"+str(ivs.index(v)+1)
        r.append(f"d${key}[d${key} < {low} | d${key} > {high}] <- NA")
    if missing == "mean_imputation":
        r.append("d[-1] <- lapply(d[-1],function(x){x[is.na(x)] <- mean(x,na.rm=TRUE); x})")
    r += [
        "d <- na.omit(d)",
        "labels <- as.character(sort(unique(d$y)))",
        f"level <- {level!r}",
        "zcrit <- qnorm((1+level)/2)",
    ]
    if categories or (ordinal and order):
        r += [f"fixed <- {_r_vec(categories or order)}",
              'stopifnot(setequal(labels,fixed))', 'labels <- fixed']
    elif not ordinal:
        if ref is not None:
            r.append(f"base <- {_r_str(ref)}")
        else:
            r.append("base <- labels[which.max(tabulate(match(as.character(d$y),labels)))]")
            if binary:
                r.append('if(setequal(labels,c("0","1"))) base <- "0"')
        r += ['stopifnot(base %in% labels)', 'labels <- c(base,setdiff(labels,base))']
    else:
        r.append('if(!is.numeric(d$y)) stop("Specify ordered levels before fitting")')
    if not categories:
        warn = "# 未保存拟合编码，请先核对结局列、参照组、类别顺序、分类阈值和置信水平。"
        py.insert(0,warn)
        r.insert(0,warn)
    return py, r, cutoff


def _categorical_scripts(plan, output, method, file_name, missing, dv, ivs, level):
    """Replay the selected coding and avoid interpolating column names into formulas."""
    if method == "logistic_regression":
        method = "binary_logistic"
    from .logistic_scripts import logistic_settings, fitted_readers
    cfg = logistic_settings(plan, output)
    binary = method == "binary_logistic"
    ordinal = method == "ordinal_logistic"
    if cfg is not None:
        py, r = fitted_readers(cfg, method, file_name, dv, ivs)
        cutoff = cfg["cutoff"]
    else:
        py, r, cutoff = _legacy_categorical_readers(
            plan, output, method, file_name, missing, dv, ivs, level
        )
    r += [f'd$y <- factor(d$y,levels=labels,ordered={"TRUE" if ordinal else "FALSE"})', "print(levels(d$y))"]
    if binary:
        r += [
            "m <- glm(y ~ ., data=d, family=binomial())",
            "stopifnot(m$converged, length(labels)==2)",
            "b <- coef(m); se <- sqrt(diag(vcov(m)))",
            f"pred <- 1L + as.integer(fitted(m) >= {cutoff!r})",
        ]
    elif ordinal:
        r += [
            'm <- MASS::polr(y ~ .,data=d,Hess=TRUE,method="logistic",control=list(maxit=1500,reltol=1e-12))',
            "stopifnot(m$convergence==0)",
            "b <- coef(m); se <- sqrt(diag(vcov(m)))[seq_along(b)]",
            "print(cbind(cutpoint=m$zeta,SE=sqrt(diag(vcov(m)))[names(m$zeta)]))",
            'pred <- max.col(fitted(m),ties.method="first")',
        ]
    else:
        r += [
            "m <- nnet::multinom(y ~ .,data=d,Hess=TRUE,trace=FALSE,maxit=1500,reltol=1e-14)",
            "stopifnot(m$convergence==0)",
            "b <- coef(m); se <- summary(m)$standard.errors",
            'pred <- max.col(fitted(m),ties.method="first")',
        ]
    r += [
        "print(summary(m))",
        "print(list(OR=exp(b),lower=exp(b-zcrit*se),upper=exp(b+zcrit*se)))",
        "print(table(actual=d$y,predicted=factor(labels[pred],levels=labels)))",
    ]
    return {"r":"\n".join(r), "python":"\n".join(py)}


def _kappa_scripts(plan, output, method, file_name, level):
    from .rating_scripts import fitted_scripts
    scripts = fitted_scripts(plan, output, method, file_name)
    if scripts is not None:
        return scripts
    fitted = (output or {}).get("result")
    items = list(getattr(plan, "dependent_vars", None) or [])
    pair = method == "cohens_kappa"
    if pair:
        items = [getattr(plan, "rater1_col", None) or (items[0] if items else "R1"),
                 getattr(plan, "rater2_col", None) or (items[1] if len(items)>1 else "R2")]
    else:
        items = list(getattr(plan, "rater_cols", None) or items or ["R1","R2","R3"])
    order = list(getattr(fitted, "category_order", None) or getattr(plan, "category_order", None) or [])
    weights = getattr(plan, "kappa_weights", None)
    text_labels = bool(order) and all(isinstance(v, str) for v in order)
    py = _py_header(file_name, "listwise", ["# 在项目 Python 环境运行，按完整评分对象分析。",
                                            "from src.analysis import reliability"])
    r = _r_header(file_name, "listwise", ["stats"])
    if text_labels:
        py = [f"df = pd.read_csv({file_name!r}, dtype=str, keep_default_na=False)" if
              ln.startswith("df = pd.read_csv") else ln for ln in py]
        r = [f'df <- read.csv({_r_str(file_name)},check.names=FALSE,colClasses="character",na.strings="")' if
             ln.startswith("df <- read.csv") else ln for ln in r]
    py.append(f"items = {items!r}")
    r += [f"items <- {_r_vec(items)}", "x <- df[,items,drop=FALSE]",
          "for(nm in items) {",
          "  z <- x[[nm]]",
          "  if (is.numeric(z)) z[!is.finite(z)] <- NA else z[!nzchar(trimws(z))] <- NA",
          "  x[[nm]] <- z", "}", "x <- na.omit(x)", "stopifnot(nrow(x)>=10)"]
    if pair:
        py += [f"result = reliability.cohens_kappa(df,*items,weights={weights!r},",
               f"    confidence={level!r},category_order={order!r})",
               "print(result.estimate,result.ci_lower,result.ci_upper,result.n_cases)"]
        power = {None:0, "linear":1, "quadratic":2}[weights]
        r += [f"level <- {level!r}", f"w <- {power}",
              f"lev <- {_r_vec(list(map(str, order)))}" if order else "lev <- sort(unique(unlist(x)))",
              "X <- table(factor(x[[1]],levels=lev),factor(x[[2]],levels=lev))",
              "stopifnot(sum(X)==nrow(x),length(lev)>1)",
              "D <- abs(row(X)-col(X))/(nrow(X)-1)",
              "if (w==0) D <- 1-diag(nrow(X)) else D <- D^w",
              "p <- X/sum(X)", "a <- rowSums(p)", "b <- colSums(p)",
              "e <- sum(outer(a,b)*D)", "stopifnot(e>0)",
              "kappa <- 1-sum(D*p)/e", "print(c(N=nrow(x),kappa=kappa))",
              "deriv <- outer(c(D%*%b),c(t(D)%*%a),'+')",
              "z <- ((1-kappa)*deriv-D)/e", "se <- sqrt(sum(p*(z-sum(p*z))^2)/sum(X))",
              "if(is.finite(se) && se>10*.Machine$double.eps) print(kappa+qnorm(c((1-level)/2,(1+level)/2))*se)"]
    else:
        py += ["result = reliability.fleiss_kappa(df,items)", "print(result.estimate,result.n_cases)"]
        r += ["stopifnot(ncol(x)>=3)", "print(irr::kappam.fleiss(x,exact=FALSE)$value)"]
    warning = "# 缺少原评分依据，请核对评分者、等级顺序、权重和置信水平后执行。"
    py.insert(0, warning)
    r.insert(0, warning)
    return {"python":"\n".join(py), "r":"\n".join(r)}


def _scale_scripts(plan, method, file_name, missing, level, seed, output=None):
    items = list(getattr(plan, "dependent_vars", None) or getattr(plan, "scale_items", None) or [])
    if method == "test_retest":
        items = [getattr(plan, "time1_col", None) or (items[0] if items else "T1"),
                 getattr(plan, "time2_col", None) or (items[1] if len(items) > 1 else "T2")]
    elif method == "icc":
        items = list(getattr(plan, "rater_cols", None) or items)
    items = items or ["Q1", "Q2", "Q3", "Q4"]
    continuous = method in ("icc", "test_retest", "mcdonalds_omega", "efa", "common_method_bias")
    no_ci = method in ("efa", "common_method_bias")
    if continuous:
        fitted = (output or {}).get("result")
        items = list(getattr(fitted, "rating_columns", None) or items)
    from .contrast_settings import scale_settings
    from .listwise_scripts import screen_lines

    cfg = scale_settings(plan, output or {})
    if method == "common_method_bias":
        items = cfg["cmv_fit"]["items"]
    if method == "efa" and "efa_fit" in cfg:
        from .efa_scripts import validate
        items = validate(cfg["efa_fit"])
    level, missing = cfg["confidence_level"], cfg["missing_strategy"]
    bounds = cfg.get("item_ranges", {})
    sample = cfg.get("scale_sample", {})
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("信度样本筛选设置无效。")
    imports = ["import numpy as np"]
    if method == "common_method_bias":
        imports += ["# 请在同版项目根目录及其 Python 环境中运行。",
                    "from src.analysis.cmv import common_method_bias"]
    elif method == "efa":
        imports += ["# 请在项目根目录及其 Python 环境中运行。",
                    "from src.analysis.factor_analysis import exploratory_factor_analysis"]
    elif method == "test_retest":
        imports.append("from scipy.stats import pearsonr")
    elif method in ("split_half", "cronbach_alpha"):
        from inspect import getsource

        from src.analysis.matrix_pair import matrix_mean
        from src.output.correlation_reference import MATRIX_MEAN_R
        from src.output.numeric_reference import DECIMAL_SCORE_R

        if method == "cronbach_alpha":
            from src.analysis import alpha_scores as module
            from src.output.alpha_reference import ALPHA_R as reference

            imports.append("import pingouin as pg")
            statement = "from src.analysis.alpha_scores import alpha_values"
        else:
            from src.analysis import split_scores as module
            from src.output.split_reference import SPLIT_R as reference

            statement = "from src.analysis.split_scores import split_estimates"
        try:
            imports.extend([getsource(module), getsource(matrix_mean)])
        except (OSError, TypeError):
            imports += ["# 请在同版项目的 Python 环境中运行。", statement,
                        "from src.analysis.matrix_pair import matrix_mean"]
    else:
        imports += ["# 请在项目根目录及其 Python 环境中运行。",
                    "from src.analysis import reliability"]
    py = _py_header(file_name, missing, imports) + [
        f"items = {items!r}", f"level = {level!r}",
        "if len(set(items)) != len(items): raise ValueError('duplicate items')",
        "for name in items:",
        "    df[name] = pd.to_numeric(df[name], errors='coerce').replace([np.inf,-np.inf], np.nan)",
    ]
    py = [f"df = pd.read_csv({file_name!r}, float_precision='round_trip')"
          if line.startswith("df = pd.read_csv") else line for line in py]
    if continuous:
        from .numeric_reference import DECIMAL_SCORE_R
        r = ['if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
             'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))',
             f'df <- read.csv({_r_str(file_name)},check.names=FALSE,fileEncoding="UTF-8-BOM",'
             'colClasses="character",na.strings="",stringsAsFactors=FALSE)', DECIMAL_SCORE_R]
        convert = "decimal_score"
    else:
        r = _r_header(file_name, missing, ["stats"])
        convert = "as.numeric"
    r += [
        f"items <- {_r_vec(items)}", f"level <- {level!r}", "q <- (1-level)/2",
        "stopifnot(!anyDuplicated(items), all(items %in% names(df)))",
        "for (nm in items) {",
        f"  df[[nm]] <- {convert}(df[[nm]])",
        "  df[[nm]][!is.finite(df[[nm]])] <- NA_real_",
        "}",
    ]
    if method in ("split_half", "cronbach_alpha"):
        r += [DECIMAL_SCORE_R, MATRIX_MEAN_R, reference,
              f"raw <- read.csv({_r_str(file_name)},check.names=FALSE,colClasses='character',na.strings='')",
              "for(nm in items) {",
              "  v <- decimal_score(raw[[nm]])",
              "  v[!is.finite(v)] <- NA_real_",
              "  df[[nm]] <- v",
              "}"]
    if missing == "listwise" and sample.get("recorded"):
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
    elif missing == "listwise":
        py.append("df = df.dropna(subset=df.select_dtypes(include='number').columns)")
        r.append("df <- df[complete.cases(df[,vapply(df,is.numeric,logical(1)),drop=FALSE]),,drop=FALSE]")
    elif missing == "mean_imputation":
        for name, (lo, hi) in bounds.items():
            py.append(f"df.loc[~df[{name!r}].between({lo!r},{hi!r}), {name!r}] = np.nan")
            r += [f"v <- df[[{_r_str(name)}]]", f"v[v < {lo!r} | v > {hi!r}] <- NA_real_",
                  f"df[[{_r_str(name)}]] <- v"]
        if method in ("split_half", "cronbach_alpha"):
            py.append("df[items] = df[items].fillna(df[items].apply(matrix_mean))")
            r.append("for(nm in items) df[[nm]][is.na(df[[nm]])] <- matrix_mean(df[[nm]])")
        else:
            py.append("df[items] = df[items].fillna(df[items].mean())")
            r.append("for (nm in items) df[[nm]][is.na(df[[nm]])] <- mean(df[[nm]],na.rm=TRUE)")
    elif missing == "drop_column":
        py.append("if (df[items].isna().mean() > .50).any(): raise ValueError('item dropped')")
        r.append("stopifnot(all(colMeans(is.na(df[,items,drop=FALSE]))<=.50))")
    py += ["x = df[items].dropna()", "print('N',len(x))" if no_ci else "print('N',len(x),'confidence',level)"]
    r += ["x <- as.matrix(na.omit(df[,items,drop=FALSE]))", "n <- nrow(x)", "k <- ncol(x)",
          "print(c(N=n))" if no_ci else "print(c(N=n, confidence=level))"]
    if "n" in sample:
        n = sample["n"]
        if type(n) is not int or n < 1:
            raise ValueError("记录的信度样本数无效。")
        label = "因素分析" if method == "efa" else "信度分析"
        if method == "common_method_bias":
            label = "共同方法偏差检查"
        py.append(f"if len(x) != {n}: raise ValueError('有效样本数与原{label}不一致')")
        r.append(f"stopifnot(n == {n})")
    if method == "common_method_bias":
        from .cmv_scripts import cmv_lines
        more_py, more_r = cmv_lines(cfg["cmv_fit"])
        return {"r": "\n".join(r + more_r), "python": "\n".join(py + more_py)}
    if method == "efa":
        from .efa_scripts import efa_lines
        more_py, more_r = efa_lines(cfg.get("efa_fit"))
        return {"r": "\n".join(r + more_r), "python": "\n".join(py + more_py)}
    if method == "cronbach_alpha":
        py += ["answer = alpha_values(x, level)",
               "alpha, ci = answer['estimate'], answer['limits']",
               "if answer['well_conditioned']:",
               "    reference, _ = pg.cronbach_alpha(pd.DataFrame(answer['deltas']), ci=level)",
               "    if not np.isclose(alpha, reference, rtol=1e-8, atol=1e-10):",
               "        raise ValueError('inconsistent item variance')",
               "detail = pd.DataFrame(answer['items'], index=items, columns=['SD','CITC','deleted'])",
               "detail.insert(0, 'M', x.apply(matrix_mean))",
               "print(alpha, *ci)", "print(detail.to_string(float_format=lambda a: format(a,'.17g')))"]
        r += ["Alpha <- function(X) alpha_values(X,level)", "answer <- Alpha(x)",
              "a <- alpha <- answer$estimate", "print(answer,digits=17)"]
    elif method == "test_retest":
        from .retest_reference import RETEST_R

        py += ["if len(x)<10: raise ValueError('too few pairs')",
               "def relative(v):",
               "    a = np.asarray(v, dtype=float)",
               "    with np.errstate(over='ignore'): u = a-a[0]",
               "    if not np.isfinite(u).all(): u = a/2-a[0]/2",
               "    largest = np.max(np.abs(u))",
               "    if largest==0: raise ValueError('constant scores')",
               "    return u/largest",
               "a, b = relative(x.iloc[:,0]), relative(x.iloc[:,1])",
               "if np.array_equal(a,b) or np.array_equal(a,-b):",
               "    values = np.repeat(1. if np.array_equal(a,b) else -1.,3)",
               "else:",
               "    fit = pearsonr(a,b)",
               "    values = np.array([fit.statistic,*fit.confidence_interval(level)])",
               "print('Test-retest r',values)"]
        r += [RETEST_R, "fit <- retest_pairs(df,items,level)",
              "values <- c(fit$estimate,fit$conf.int)", "print(values)"]
    elif method == "split_half":
        py += ["fit = split_estimates(x, level)",
               "values = np.array([fit[0], *fit[4:]])",
               "corrected = np.array(fit[1:4])",
               "print('Spearman-Brown', *corrected)"]
        r += ["answer <- split_estimates(x,level)",
              "values <- c(answer$r,answer$raw.int)",
              "print(c(answer$estimate,answer$conf.int),digits=17)"]
    elif method == "icc":
        from .icc_reference import ICC_R
        if sample.get("recorded") and not (cfg.get("icc_type") or getattr(plan, "icc_type", None)):
            raise ValueError("缺少组内相关模型，请核对原始分析。")
        icc = cfg.get("icc_type") or getattr(plan, "icc_type", "ICC2") or "ICC2"
        icc = {"ICC(1,1)":"ICC1", "ICC(A,1)":"ICC2", "ICC(C,1)":"ICC3",
               "ICC(1,k)":"ICC1k", "ICC(A,k)":"ICC2k", "ICC(C,k)":"ICC3k"}.get(icc, icc)
        if icc not in ("ICC1","ICC2","ICC3","ICC1k","ICC2k","ICC3k"):
            raise ValueError("组内相关模型无效。")
        py += [f"result = reliability.intraclass_correlation(x, items, icc_type={icc!r}, confidence=level)",
               "print(result.icc_type,result.estimate,result.ci_lower,result.ci_upper)"]
        r += [ICC_R, f"icc <- {_r_str(icc)}", "values <- icc_values(x,icc,level)",
              "print(icc)", "print(values,digits=17)"]
    else:
        from .omega_scripts import omega_lines
        more_py, more_r = omega_lines(cfg["n_bootstrap"], cfg["bootstrap_seed"])
        py.extend(more_py)
        r.extend(more_r)
    return {"r": "\n".join(r), "python": "\n".join(py)}


def _rank_scripts(plan, method, file_name, output, dvs, ivs, grouping):
    from .rank_settings import rank_settings
    from .listwise_scripts import screen_lines
    from .numeric_reference import DECIMAL_SCORE_R
    from src.output.rank_reference import RANK_ANALYSIS_R, DECIMAL_CONTRASTS_R, ROUNDTRIP_TEXT_R
    from src.output.correlation_reference import MATRIX_MEAN_R

    grouped = method in ("mann_whitney", "kruskal_wallis")
    measurements = (dvs[:1] if grouped else dvs[:2] if method == "wilcoxon" else dvs[:]) or (
        ["Y"] if grouped else ["T1","T2"] if method == "wilcoxon" else ["T1","T2","T3"])
    group = (ivs[0] if ivs else grouping or "Group") if grouped else None
    cfg = rank_settings(plan, output or {}, method)
    missing, adjust = cfg["missing_strategy"], cfg["mc_method"]
    bounds, sample = cfg["item_ranges"], cfg["rank_sample"]
    screen = missing == "listwise" and sample.get("recorded")
    py_screen, r_screen = screen_lines(sample)
    # 已按实际列号完成整表筛查，后续仅由各检验排除自身不完整的测量。
    args = dict(test_type=method, dependent_vars=measurements, independent_vars=[group] if grouped else [],
                missing_strategy="pairwise" if screen else missing, mc_method=adjust, item_ranges=bounds)
    py = _py_header(file_name, missing, [
        "# 在项目 Python 环境中运行，保留精确检验、同秩处理及多重比较设置。",
        "from src.analysis.runner import run_analysis",
        "from src.parser.intent_resolver import AnalysisPlan",
    ])
    py = [f"df = pd.read_csv({file_name!r}, float_precision='round_trip')" if
          ln.startswith("df = pd.read_csv") else ln for ln in py]
    if method == "wilcoxon" and missing != "mean_imputation":
        # 符号秩按原始十进制差编秩，先转成二进制浮点可能错误地制造零差。
        py += [f"measurements = {measurements!r}",
               f"df[measurements] = pd.read_csv({file_name!r}, usecols=measurements, dtype=str)[measurements]"]
    if grouped:
        py += [f"group = {group!r}",
               f"df[group] = pd.read_csv({file_name!r}, usecols=[group], dtype=str, "
               "keep_default_na=False, na_values=[''])[group]"]
    if screen:
        py += ["# 按记录执行原始列表删除，避免重新推断无关列的数据类型。", *py_screen]
    if method == "kruskal_wallis" and sample.get("order"):
        py += [f"order = {sample['order']!r}",
               "valid = df[group].notna() & df[group].str.strip().ne('')"]
        if missing != "mean_imputation":
            py.append(f"valid &= np.isfinite(pd.to_numeric(df[{measurements[0]!r}], errors='coerce'))")
        py += ["labels = df.loc[valid,group].unique()",
               "if len(labels) != len(order): raise ValueError('有效组数与原分析不一致')",
               "df[group] = pd.Categorical(df[group], categories=[labels[i-1] for i in order], ordered=True)"]
    py += [f"plan = AnalysisPlan(**{args!r})", "output = run_analysis(df, plan)",
           "result = output.get('result')", "if result is None: raise ValueError(output['errors'])"]
    if sample.get("sizes"):
        py += [f"if result.group_stats['N'].tolist() != {sample['sizes']!r}: raise ValueError('组内样本数不一致')"]
    elif sample.get("n"):
        py.append(f"if result.group_stats['N'].iloc[0] != {sample['n']}: raise ValueError('完整样本数不一致')")
    if sample.get("nonzero"):
        py.append(f"if result.group_stats['检验有效N'].iloc[0] != {sample['nonzero']}: raise ValueError('非零配对数不一致')")
    py += ["details = result.full_precision()",
           "print(details.test_type, details.statistic, details.p_value, details.effect_size_name, details.effect_size)",
           "print(result.group_stats)", "if details.post_hoc is not None: print(details.post_hoc)",
           "if result.warning: print(result.warning)"]
    r = ['if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         *_r_header(file_name,missing,["stats"]), RANK_ANALYSIS_R,
         f'original <- read.csv({_r_str(file_name)},check.names=FALSE,colClasses="character",'
         'fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)']
    if method == "wilcoxon":
        r += [DECIMAL_CONTRASTS_R, ROUNDTRIP_TEXT_R]
    else:
        r.append(DECIMAL_SCORE_R)
    r += [f"cols <- {_r_vec(measurements)}", "stopifnot(all(cols %in% names(df)), !anyDuplicated(cols))",
          "for(nm in cols) {", "  v <- decimal_score(original[[nm]])", "  v[!is.finite(v)] <- NA_real_",
          "  df[[nm]] <- v", "}"]
    if grouped:
        r += [f"grp <- {_r_str(group)}", "stopifnot(grp %in% names(df), !grp %in% cols)",
              "df[[grp]] <- original[[grp]]"]
    if screen:
        r.extend(r_screen)
    elif missing == "listwise":
        r.append("df <- df[complete.cases(df[,vapply(df,is.numeric,logical(1)),drop=FALSE]),,drop=FALSE]")
    if grouped:
        r += ["g <- df[[grp]]", "ok <- !is.na(g) & nzchar(trimws(as.character(g)))",
              "if (is.numeric(g)) ok <- ok & is.finite(g)",
              "df <- df[ok,,drop=FALSE]", "group_order <- unique(df[[grp]])"]
    if missing == "mean_imputation":
        for key,(lo,hi) in bounds.items():
            r += [f"v <- df[[{_r_str(key)}]]", f"v[v < {lo!r} | v > {hi!r}] <- NA_real_",
                  f"df[[{_r_str(key)}]] <- v"]
        r.extend([MATRIX_MEAN_R, "for(nm in cols) df[[nm]][is.na(df[[nm]])] <- matrix_mean(df[[nm]])"])
    elif missing == "drop_column":
        r.append("stopifnot(all(colMeans(is.na(df[,cols,drop=FALSE]))<=.5))")
    r.append("df <- df[complete.cases(df[,cols,drop=FALSE]),,drop=FALSE]")
    if grouped:
        if sample.get("order"):
            order = ",".join(map(str, sample["order"]))
            r += ["labels <- unique(df[[grp]])", f"stopifnot(length(labels)=={len(sample['order'])})",
                  f"g <- factor(df[[grp]],levels=labels[c({order})])"]
        else:
            r.append("g <- factor(df[[grp]],levels=group_order)" if method=="mann_whitney" else "g <- factor(df[[grp]])")
        if sample.get("sizes"):
            sizes = ",".join(map(str, sample["sizes"]))
            r.append(f"stopifnot(all(as.integer(table(g))==c({sizes})))")
        r.append(f"answer <- rank_analysis({_r_str(method)},df[[cols[1]]],g,adjust={_r_str(adjust)})")
    elif method == "wilcoxon":
        r += ["x <- df[,cols,drop=FALSE]",
              "raw <- lapply(x,roundtrip_text)" if missing=="mean_imputation" else "raw <- original[rownames(df),cols,drop=FALSE]",
              "d <- decimal_contrasts(raw[[1]],raw[[2]])",
              "answer <- rank_analysis('wilcoxon',x,differences=d)"]
    else:
        r.append("answer <- rank_analysis('friedman',as.matrix(df[,cols,drop=FALSE]))")
    if sample.get("n"):
        r.append(f"stopifnot(answer$N=={sample['n']})")
    if sample.get("nonzero"):
        r.append(f"stopifnot(answer$nonzero=={sample['nonzero']})")
    r.append("print(answer)")
    return {"python":"\n".join(py),"r":"\n".join(r)}


def generate_reproducible_code(
    plan: Any,
    output: Optional[Dict[str, Any]] = None,
    *,
    file_name: str = "data.csv",
) -> Dict[str, str]:
    """根据 AnalysisPlan 生成 R 与 Python 复现脚本。

    返回 ``{"r": r_code, "python": py_code}``。
    """
    raw_type = getattr(plan, "test_type", None) or (output or {}).get("test_type", "descriptive")
    method = _resolve_canonical(str(raw_type))
    dvs = list(getattr(plan, "dependent_vars", None) or [])
    ivs = list(getattr(plan, "independent_vars", None) or [])
    covs = list(getattr(plan, "covariates", None) or [])
    grouping = getattr(plan, "grouping_var", None) or (ivs[0] if ivs else None)
    missing = getattr(plan, "missing_strategy", None) or (output or {}).get("missing_strategy", "listwise")
    conf = float(getattr(plan, "confidence_level", 0.95) or 0.95)
    n_boot = int(getattr(plan, "n_bootstrap", 5000) or 5000)
    seed = int(getattr(plan, "bootstrap_seed", 42))
    factors = getattr(plan, "factor_structure", None) or {}
    paths = getattr(plan, "structural_paths", None) or []

    dv0 = dvs[0] if dvs else "Y"
    iv0 = ivs[0] if ivs else "X"
    grp = grouping or iv0

    # ---------- 描述统计 ----------
    if method == "descriptive":
        cols = dvs or ["var1", "var2"]
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"Describe(df[, {_r_vec(cols)}, drop = FALSE], file = \"Table_Descriptive.docx\")",
        ]
        py_lines = _py_header(file_name, missing, ["from scipy import stats"]) + [
            f"cols = {_py_list(cols)}",
            "desc = df[cols].describe().T",
            "desc['skew'] = df[cols].skew()",
            "desc['kurtosis'] = df[cols].kurt()",
            "print(desc.round(3))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- t 检验 ----------
    if method in ("independent_ttest", "paired_ttest", "one_sample_ttest"):
        from .t_syntax import contrast_scripts
        return contrast_scripts(plan, method, file_name, output)

    # ---------- ANOVA / ANCOVA / MANOVA ----------
    if method in ("one_way_anova", "welch_anova"):
        from .oneway_syntax import oneway_scripts
        return oneway_scripts(plan, method, file_name, output)

    if method == "two_way_anova":
        from .factorial_syntax import factorial_scripts
        return factorial_scripts(plan, file_name, output)

    if method in ("repeated_measures_anova", "repeated_anova", "rm_anova"):
        from .within_syntax import within_scripts
        return within_scripts(plan, file_name, output)

    if method == "mixed_anova":
        from .mixed_syntax import mixed_scripts
        return mixed_scripts(plan, file_name, output)

    if method == "ancova":
        from .ancova_scripts import ancova_scripts
        return ancova_scripts(plan, output or {}, file_name, dv0, ivs[0] if ivs else grp, covs)

    if method in ("manova", "mancova"):
        from .multivariate_scripts import manova_scripts
        return manova_scripts(plan, output or {}, file_name, dvs, ivs[0] if ivs else grp, covs)

    # ---------- 相关与偏相关 ----------
    if method in ("pearson_corr", "spearman_corr", "partial_corr", "point_biserial"):
        from .correlation_scripts import correlation_scripts
        return correlation_scripts(plan, output or {}, method, file_name, dvs, ivs)

    # ---------- 回归 ----------
    if method in ("linear_regression", "multiple_regression", "hierarchical_regression"):
        from .regression_scripts import regression_scripts
        return regression_scripts(plan, output or {}, method, file_name)
    if method in ("logistic_regression", "binary_logistic", "ordinal_logistic", "multinomial_logistic"):
        return _categorical_scripts(plan, output, method, file_name, missing, dv0, ivs, conf)

    # ---------- 非参数 & 卡方 ----------
    if method in ("mann_whitney", "wilcoxon", "kruskal_wallis", "friedman"):
        return _rank_scripts(plan, method, file_name, output, dvs, ivs, grouping)

    if method in ("chi_square", "chi_square_gof"):
        from .frequency_scripts import frequency_scripts
        return frequency_scripts(plan, output or {}, method, file_name, dvs, ivs)

    # ---------- 信度 / EFA / 共同方法偏差 ----------
    if method in ("cohens_kappa", "fleiss_kappa"):
        return _kappa_scripts(plan, output, method, file_name, conf)
    if method in ("cronbach_alpha", "mcdonalds_omega", "split_half", "test_retest", "icc", "efa", "common_method_bias"):
        return _scale_scripts(plan, method, file_name, missing, conf, seed, output)

    # ---------- CFA / SEM / 测量不变性 / 纵向 ----------
    if method in ("clpm", "lgcm"):
        return _longitudinal_scripts(plan,method,file_name,missing,conf)
    if method in ("cfa", "sem"):
        return _latent_scripts(plan, method, file_name, missing, factors, paths, conf, seed)
    if method == "measurement_invariance":
        syntax_lines = []
        if factors:
            for fname, items in factors.items():
                syntax_lines.append(f"  {fname} =~ {' + '.join(items)}")
        else:
            syntax_lines.append("  F1 =~ Q1 + Q2 + Q3")
        for p in paths:
            syntax_lines.append(f"  {p}")
        syntax_block = "\n".join(syntax_lines)
        r_call = f'fit <- cfa(model, data = df, group = {_r_str(grp)})'
        r_lines = _r_header(file_name, missing, ["lavaan"]) + [
            "model <- '",
            syntax_block,
            "'",
            r_call,
            'summary(fit, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)',
        ]
        py_lines = _py_header(file_name, missing, ["import semopy"]) + [
            f'model_syntax = """\n{syntax_block}\n"""',
            "m = semopy.Model(model_syntax)",
            "m.fit(df.dropna(), obj='MLW')",
            "print(semopy.calc_stats(m))",
            "print(m.inspect(std_est=True))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 中介 / 链式中介 / 调节 / 有调节中介（PROCESS 家族） ----------
    if method == "moderation":
        from .moderation_scripts import moderation_scripts
        return moderation_scripts(plan, output or {}, file_name, ivs, dvs, covs)
    if method in ("mediation", "serial_mediation", "moderated_mediation"):
        from .mediation_scripts import mediation_scripts
        return mediation_scripts(plan, output or {}, method, file_name)

    # ---------- HLM ----------
    if method in ("hlm", "hierarchical_linear_model", "mixed_effects"):
        from .hlm_scripts import hlm_scripts
        return hlm_scripts(plan, output, file_name)

    # ---------- 元分析 ----------
    if method == "meta_analysis":
        from .meta_scripts import meta_scripts
        return meta_scripts(plan, output, file_name)

    # ---------- 通用兜底 ----------
    r_lines = _r_header(file_name, missing, ["bruceR"]) + [
        f"# 分析方法：{method}（DV={dvs}, IV={ivs}）",
        "summary(df)",
    ]
    py_lines = _py_header(file_name, missing, ["from src.analysis.runner import run_analysis"]) + [
        f"# 分析方法：{method}（DV={dvs}, IV={ivs}）",
        "print(df.describe())",
    ]
    return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}
