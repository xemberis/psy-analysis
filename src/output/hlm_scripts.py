"""Standalone REML scripts. Keep only column roles, preprocessing and cluster counts."""
from .contrast_settings import _number, r_string
from .listwise_scripts import listwise_settings, screen_lines


def hlm_settings(plan, output):
    fit = (output or {}).get("result")
    if output is not None and "result" in output and fit is None:
        raise ValueError("请先检查原分析，当前没有可复算的多层模型。")
    meta = (output or {}).get("missing_meta") or {}
    if fit is not None:
        if not getattr(fit, "is_mixedlm", False) or not getattr(fit, "converged", False):
            raise ValueError("原结果为近似法或未收敛，不能作为已拟合的混合模型导出。")
        if getattr(fit, "has_interactions", False):
            raise ValueError("当前复算脚本不支持自定义跨层交互。")
        spec = dict(response=getattr(fit, "response", None), group=getattr(fit, "group_var", None),
                    predictors=getattr(fit, "predictors", None), center=getattr(fit, "centering", None),
                    slopes=getattr(fit, "random_slopes", None), sizes=getattr(fit, "cluster_sizes", None),
                    numeric=getattr(fit, "numeric_group", False), policy=meta.get("strategy", "pairwise"),
                    bounds=meta.get("hlm_bounds", {}), screen=listwise_settings(meta))
    else:
        spec = getattr(plan, "hlm_settings", None)
        if spec is None:
            dep = getattr(plan, "dependent_vars", None) or []
            spec = dict(response=dep[0] if dep else None, group=getattr(plan, "grouping_var", None),
                        predictors=list(getattr(plan, "independent_vars", None) or []),
                        center=(getattr(plan, "centering", None) or "none").strip().lower(),
                        slopes=list(getattr(plan, "random_slopes", None) or []), sizes=[],
                        numeric=False, policy=getattr(plan, "missing_strategy", None) or "listwise",
                        bounds=getattr(plan, "item_ranges", None) or {}, screen={})
    if not isinstance(spec, dict) or spec.get("invalid"):
        raise ValueError("无法核对原多层模型的拟合方式。")
    y, g = spec.get("response"), spec.get("group")
    x, slopes, sizes = spec.get("predictors"), spec.get("slopes"), spec.get("sizes")
    if (not isinstance(x, list) or not x or not isinstance(slopes, list)
            or not all(isinstance(v, str) and v for v in [y, g, *x, *slopes])
            or len(set([y, g, *x])) != len(x)+2 or len(set(slopes)) != len(slopes)
            or not set(slopes).issubset(x) or spec.get("center") not in ("none", "cgm", "cwc")
            or spec.get("policy") not in ("listwise", "pairwise", "mean_imputation", "drop_column")
            or type(spec.get("numeric")) is not bool):
        raise ValueError("请核对多层模型的分组列、测量列、中心化与随机斜率。")
    if (not isinstance(sizes, list) or any(type(n) is not int or n < 1 for n in sizes)
            or (fit is not None and (len(sizes) != fit.n_groups or sum(sizes) != fit.n_total))
            or (getattr(plan, "hlm_settings", None) is not None and len(sizes) < 2)):
        raise ValueError("原多层模型的分组人数无效。")
    bounds = {}
    if spec["policy"] == "mean_imputation":
        limits = spec.get("bounds")
        if not isinstance(limits, dict):
            raise ValueError("均值插补范围无效。")
        for name in [y, *x]:
            if name not in limits:
                continue
            pair = limits[name]
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("均值插补范围须含上下界。")
            lo, hi = map(_number, pair)
            if lo > hi:
                raise ValueError("均值插补范围无效。")
            bounds[name] = [lo, hi]
    return dict(spec, sizes=sorted(sizes), bounds=bounds, predictors=list(x), slopes=list(slopes))


def hlm_scripts(plan, output, file_name):
    cfg = hlm_settings(plan, output)
    y, g, xs = cfg["response"], cfg["group"], cfg["predictors"]
    center, sizes = cfg["center"], cfg["sizes"]
    columns = [y] + xs
    # Generated formulas use only local aliases, even for names containing formula operators.
    keys = [f"x{i+1}" for i in range(len(xs))]
    re = "1" + "".join(" + " + keys[xs.index(s)] for s in cfg["slopes"])
    fixed = "y ~ " + " + ".join(keys)
    note = "# 使用原表与原列序，空字段按缺失处理。按行输出模型列对应关系，组标签保留前导零和 NA。"
    if not sizes:
        note += "\n# 仅基于计划生成。请先对照原分析完成未选数值列的缺失筛选，核对模型是否收敛。"
    py_screen, r_screen = screen_lines(cfg.get("screen"))
    py = [note, "import numpy as np", "import pandas as pd",
          "from statsmodels.regression.mixed_linear_model import MixedLM",
          f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])",
          *py_screen, f"columns, group = {columns!r}, {g!r}",
          "labels = df[group]", "keep = labels.notna() & labels.str.strip().ne('')"]
    r = [note, "# 需要 lme4 或 nlme。不同优化器的方差估计和标准误可能略有差异。",
         'if (.Platform$OS.type=="windows") invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))',
         f"df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses='character',",
         "               na.strings='',fileEncoding='UTF-8-BOM',stringsAsFactors=FALSE)",
         *r_screen, "columns <- c(" + ",".join(map(r_string,columns)) + ")",
         f"group <- {r_string(g)}", "stopifnot(all(c(columns,group) %in% names(df)))",
         "labels <- df[[group]]",
         r"keep <- !is.na(labels) & nzchar(trimws(labels,whitespace='[\\h\\v]'))"]
    if cfg["numeric"]:
        py.append("keep &= np.isfinite(pd.to_numeric(labels, errors='coerce'))")
        r.append("keep <- keep & is.finite(suppressWarnings(as.numeric(labels)))")
    py += ["d = df.loc[keep,columns].copy()", "d.columns = ['y'] + " + repr(keys),
           "d['cluster'] = labels[keep]", f"bounds = {cfg['bounds']!r}",
           "for col,name in zip(d.columns[:-1],columns):",
           "    v = pd.to_numeric(d[col].replace({'True':'1','False':'0'}), errors='coerce').astype(float)",
           "    v = v.where(np.isfinite(v))"]
    r += ["d <- df[keep,columns,drop=FALSE]", "names(d) <- c('y',paste0('x',seq_len(ncol(d)-1)))",
          "d$cluster <- factor(labels[keep])", "bounds <- list()"]
    for i, name in enumerate(columns,1):
        if name in cfg["bounds"]:
            lo, hi = cfg["bounds"][name]
            r.append(f"bounds[['{i}']] <- c({lo!r},{hi!r})")
    r += ["for (i in seq_along(columns)) {", "  v <- d[[i]]",
          "  v[v %in% 'True'] <- '1'", "  v[v %in% 'False'] <- '0'",
          "  v <- suppressWarnings(as.numeric(v))", "  v[!is.finite(v)] <- NA_real_"]
    if cfg["policy"] == "mean_imputation":
        py += ["    if name in bounds: v = v.where(v.between(*bounds[name]))",
               "    v = v.fillna(v.mean())"]
        r += ["  lim <- bounds[[as.character(i)]]",
              "  if (length(lim)) v[v<lim[1] | v>lim[2]] <- NA_real_",
              "  v[is.na(v)] <- mean(v,na.rm=TRUE)"]
    py += ["    d[col] = v", "d = d.dropna()", "counts = sorted(d.groupby('cluster').size().tolist())"]
    r += ["  d[[i]] <- v", "}", "d <- droplevels(d[complete.cases(d),,drop=FALSE])",
          "counts <- sort(as.integer(table(d$cluster)))"]
    if sizes:
        py += [f"if counts != {sizes!r}: raise ValueError('分组人数与原拟合不符，请核对原表')"]
        r += ["stopifnot(identical(counts,as.integer(c(" + ",".join(map(str,sizes)) + "))))"]
    py += [f"center = {center!r}", "for col in d.columns[1:-1]:",
           "    grouped = d.groupby('cluster')[col]",
           "    if center == 'cwc' and grouped.std().fillna(0).mean() > 1e-8:",
           "        d[col] -= grouped.transform('mean')",
           "    elif center != 'none':", "        d[col] -= d[col].mean()",
           "print('N',len(d),'groups',len(counts),'centering',center)",
           "print(dict(zip(d.columns[:-1],columns)))",
           f"model = MixedLM.from_formula({fixed!r}, groups='cluster', data=d, re_formula={re!r})",
           "res = model.fit(reml=True,method=['lbfgs','powell'],maxiter=200)",
           "if not res.converged: raise ValueError('模型未收敛，请核对原数据和随机项')",
           "print(res.summary())"]
    r += [f"center <- '{center}'", "for (j in 2:length(columns)) {", "  v <- d[[j]]",
          "  s <- tapply(v,d$cluster,sd)", "  s[is.na(s)] <- 0",
          "  if (center=='cwc' && mean(s)>1e-8) d[[j]] <- v-ave(v,d$cluster,FUN=mean)",
          "  else if (center!='none') d[[j]] <- v-mean(v)", "}",
          "print(c(N=nrow(d),groups=length(counts)))", "print(center)",
          "print(setNames(columns,names(d)[seq_along(columns)]))",
          "if (requireNamespace('lme4',quietly=TRUE)) {",
          f"  m_hlm <- lme4::lmer({fixed} + ({re} | cluster),data=d,REML=TRUE)",
          "  beta <- lme4::fixef(m_hlm)", "} else {",
          f"  m_hlm <- nlme::lme({fixed},random= ~ {re} | cluster,data=d,method='REML')",
          "  beta <- nlme::fixef(m_hlm)", "}", "print(summary(m_hlm))", "print(beta,digits=16)"]
    return {"python":"\n".join(py), "r":"\n".join(r)}
