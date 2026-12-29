"""Meta-analysis replay from the actual variance source and fitted study sample."""
from .contrast_settings import _number, r_string
from .listwise_scripts import listwise_settings, screen_lines


def _confidence(value):
    level = _number(value)
    if not 0 < level < 1:
        raise ValueError("元分析置信水平无效。")
    return level


def meta_settings(plan, output):
    fit = (output or {}).get("result")
    if fit is not None:
        if not getattr(fit, "source_columns", None):
            raise ValueError("旧版结果缺少效应量、标准误或区间的来源列，请重新分析。")
        cfg = dict(fit.source_columns)
        cfg.update(model=fit.model, effect_type=fit.effect_type, confidence=fit.confidence,
                   input_confidence=getattr(fit, "input_confidence", None),
                   k=int(fit.k), screen=listwise_settings(output.get("missing_meta")))
    elif output is not None and "result" in output:
        raise ValueError("原分析没有可供复算的元分析结果。")
    else:
        cfg = getattr(plan, "meta_settings", None)
        if cfg is None:
            cfg = dict(getattr(plan, "meta_cols", None) or {})
            dvs = getattr(plan, "dependent_vars", None) or []
            ivs = getattr(plan, "independent_vars", None) or []
            cfg["effect_col"] = cfg.get("effect_col") or (dvs[0] if dvs else "effect_size")
            if not (cfg.get("se_col") or cfg.get("ci_lower_col") or cfg.get("ci_upper_col")):
                cfg["se_col"] = ivs[0] if ivs else (dvs[1] if len(dvs)>1 else "se")
            cfg["label_col"] = cfg.get("label_col") or getattr(plan, "grouping_var", None)
            cfg["confidence"] = getattr(plan, "confidence_level", .95)
            cfg.setdefault("model", "random")
            cfg.setdefault("effect_type", "d")
            cfg.update(screen={}, k=None)
    if not isinstance(cfg, dict) or cfg.get("invalid"):
        raise ValueError("原元分析设置不完整。")
    from src.analysis.meta_analysis import _model_name
    level = _confidence(cfg.get("confidence"))
    effect, se, label = (cfg.get(key) for key in ("effect_col","se_col","label_col"))
    low, high, source = None, None, None
    if se:
        columns = [effect,se]
    else:
        low, high = cfg.get("ci_lower_col"), cfg.get("ci_upper_col")
        source = _confidence(level if cfg.get("input_confidence") is None else cfg["input_confidence"])
        columns = [effect,low,high]
    if (not all(isinstance(c,str) and c for c in columns) or len(set(columns)) != len(columns)
            or (label is not None and (not isinstance(label,str) or not label))):
        raise ValueError("请核对效应量、标准误或置信区间列。")
    k = cfg.get("k")
    if (k is not None and (type(k) is not int or k < 2)) or (
            k is None and getattr(plan, "meta_settings", None) is not None):
        raise ValueError("元分析研究数无效。")
    if cfg.get("effect_type") not in ("d","g","r","z","log_or"):
        raise ValueError("原分析的效应量单位未识别。")
    return dict(effect_col=effect,se_col=se or None,ci_lower_col=low,ci_upper_col=high,
                label_col=label,model=_model_name(cfg.get("model")),effect_type=cfg["effect_type"],
                confidence=level,input_confidence=source,k=k,screen=cfg.get("screen"))


_META_R = r"""
k <- length(y)
stopifnot(k>=2L,all(is.finite(y)),all(is.finite(se)),all(se>0))
v <- se^2
stopifnot(all(is.finite(v)),all(is.finite(1/v)))
w0 <- 1/v
delta <- y-y[1]
q <- sum(w0*(delta-weighted.mean(delta,w0))^2)
df_q <- k-1L

# Profile the residual likelihood on a scaled grid. Compare interior minima with zero.
reml_variance <- function(z,v) {
  z <- z-mean(z)
  ss <- sum(z^2)
  if (ss<=min(v)) return(0)
  if (all(v==v[1])) return(max(0,ss/(length(z)-1)-v[1]))
  scale <- max(v,ss/(length(z)-1))
  z <- z/sqrt(scale)
  v <- v/scale
  score <- function(t) {
    a <- 1/(v+t)
    e <- z-weighted.mean(z,a)
    sum(a*(1-a/sum(a))-(e*a)^2)
  }
  dev <- function(t) {
    a <- 1/(v+t)
    e <- z-weighted.mean(z,a)
    sum(log(v+t))+log(sum(a))+sum(a*e^2)
  }
  lo <- min(v)/32
  hi <- ss/scale
  stopifnot(lo>0)
  n <- min(1024,max(64,ceiling(8*(log(hi)-log(lo)))))
  grid <- c(0,exp(seq(log(lo),log(hi),length.out=n)))
  f <- vapply(grid,score,0.0)
  cross <- which(head(f,-1)<0 & tail(f,-1)>=0)
  roots <- c(0,vapply(cross,function(i)
    uniroot(score,grid[i:(i+1)],tol=max(lo*1e-13,.Machine$double.xmin))$root,0.0))
  scale*roots[which.min(vapply(roots,dev,0.0))]
}
tau <- switch(method, FE=0, DL=max(0,(q-df_q)/sum(w0*(1-w0/sum(w0)))),
              REML=reml_variance(delta,v))
w <- 1/(v+tau)
mu <- y[1]+weighted.mean(delta,w)
uncertainty <- sqrt(1/sum(w))
z <- mu/uncertainty
half <- qnorm((1-confidence)/2,lower.tail=FALSE)*uncertainty
summary_values <- c(k=k,pooled_effect=mu,pooled_se=uncertainty,ci_lower=mu-half,
                    ci_upper=mu+half,z_value=z,p_value=2*pnorm(-abs(z)),q_statistic=q,
                    q_p_value=pchisq(q,df_q,lower.tail=FALSE),
                    i_squared=if (q>0) max(0,100*(q-df_q)/q) else 0,tau_squared=tau)
print(list(model=method,unit=unit,confidence=confidence))
print(summary_values,digits=16)
print(data.frame(study=labels,effect=y,se=se,weight_percent=100*w/sum(w)))
if (k>=3 && sd(se)>0) {
  precision <- 1/se
  egger <- lm(I(y/se)~precision)
  if (egger$rank==2) print(coef(summary(egger))[1,,drop=FALSE])
}
# Optional visualization using the same estimated between-study variance.
if (interactive() && requireNamespace("metafor",quietly=TRUE)) {
  plot_fit <- if (method=="FE") {
    metafor::rma(yi=y,sei=se,slab=labels,method=method,level=level)
  } else {
    metafor::rma(yi=y,sei=se,slab=labels,method=method,tau2=tau,level=level)
  }
  metafor::forest(plot_fit)
  metafor::funnel(plot_fit)
}
"""

def meta_scripts(plan, output, file_name):
    cfg = meta_settings(plan, output)
    effect, se, label = cfg["effect_col"], cfg["se_col"], cfg["label_col"]
    lo, hi = cfg["ci_lower_col"], cfg["ci_upper_col"]
    columns = [effect, se] if se else [effect, lo, hi]
    model, unit = cfg["model"], cfg["effect_type"]
    method = {"fixed":"FE","random":"DL","reml":"REML"}[model]
    conf, source, k = cfg["confidence"], cfg["input_confidence"], cfg["k"]
    note = "# 按原列序读取 CSV。标签按原文保留，空字段视为缺失。"
    if k is None:
        note += "\n# 仅有分析计划，请先按原分析的缺失筛选核对纳入研究。"
    if source is not None:
        note += f"\n# 由原研究 {100*source:g}% 双侧正态区间的宽度换算标准误，输出 {100*conf:g}% 区间。"
    p_screen, r_screen = screen_lines(cfg["screen"])
    py = [note, "# 使用项目 Python 环境，在项目根目录执行。", "import pandas as pd",
          "from src.analysis.meta_analysis import run_meta_analysis",
          f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])",
          *p_screen, f"cols = {columns!r}",
          "for col in cols: df[col] = df[col].astype(float)"]
    r = [note, 'if (.Platform$OS.type=="windows") invisible(Sys.setlocale("LC_CTYPE",".UTF-8"))',
         f"df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses='character',",
         "               na.strings='',fileEncoding='UTF-8-BOM',stringsAsFactors=FALSE)",
         *r_screen, "cols <- c(" + ",".join(map(r_string,columns)) + ")",
         "stopifnot(all(cols %in% names(df)))", "y <- as.numeric(df[[cols[1]]])",
         f'method <- "{method}"',f'unit <- "{unit}"', f"level = {100*conf!r}", f"confidence <- {conf!r}"]
    if k is not None:
        py += [f"if len(df) != {k}: raise ValueError('纳入研究数已改变，请核对原表')"]
        r += [f"stopifnot(nrow(df)=={k})"]
    if label is not None:
        py += [f"if {label!r} not in df: raise ValueError('缺少原研究标签列')"]
        r += [f"stopifnot({r_string(label)} %in% names(df))",f"labels <- df[[{r_string(label)}]]"]
    else:
        r += ["labels <- paste0('研究',seq_along(y))"]
    if se:
        r += ["se <- as.numeric(df[[cols[2]]])"]
    else:
        r += ["lo <- as.numeric(df[[cols[2]]])", "hi <- as.numeric(df[[cols[3]]])",
              "stopifnot(all(is.finite(lo)),all(is.finite(hi)),all(hi>lo),all(lo<=y),all(y<=hi))",
              f"se <- (hi-lo)/(2*qnorm((1-{source!r})/2,lower.tail=FALSE))"]
    r += [_META_R]
    py += [f"res = run_meta_analysis(df, effect_col={effect!r}, se_col={se!r}, label_col={label!r},",
           f"    ci_lower_col={lo!r}, ci_upper_col={hi!r}, input_confidence={source!r},",
           f"    effect_type={unit!r}, model={model!r}, confidence={conf!r}, generate_plot=False)",
           "print(res.full_precision())",
           "# 如需同时绘制森林图，可把 generate_plot 改为 True，并查看 res.forest_fig。"]
    return {"python":"\n".join(py), "r":"\n".join(r)}
