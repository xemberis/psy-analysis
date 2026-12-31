"""Reproduce contingency and goodness-of-fit tests in independent, base R scripts."""

from __future__ import annotations

import math
from numbers import Real

TESTS = {"chi_square": "chi", "chi_square_gof": "gof", "fisher_exact": "fisher"}


def category_missing_policy(method, requested):
    # Older workdesk plans offered this setting, but neither category was imputed.
    return "listwise" if method == "chi_square" and requested == "mean_imputation" else requested


COUNT_TESTS_R = r'''# Pearson effect sizes and equal-tail intervals from noncentral chi-square inversion.
chi_effect_ci <- function(stat,df,n,dim=NULL,level=.95) {
  stopifnot(is.finite(stat),stat>=0,df>=1,n>0,level>0,level<1,is.null(dim)||dim>=1)
  tail <- (1-level)/2
  scale <- as.numeric(n)*(if(is.null(dim)) 1 else dim)
  cdf <- function(delta) {
    if(delta==0) return(pchisq(stat,df))
    if(delta<8) return(pchisq(stat,df,ncp=delta^2))
    r <- sqrt(stat)
    if(df==1) return(pnorm(r-delta)-pnorm(-r-delta))
    # Condition on one shifted standard normal to avoid large-ncp cancellation.
    lo <- max(-10,-r-delta)
    hi <- min(10,r-delta)
    if(hi<=lo) return(0)
    mass <- function(z) dnorm(z)*pchisq(pmax(0,(r-delta-z)*(r+delta+z)),df-1)
    pivot <- sqrt(max(0,stat-df+1))-delta
    width <- min(1,sqrt(2*(df-1))/max(1,2*r))
    cuts <- sort(unique(pmin(hi,pmax(lo,c(lo,pivot+width*c(-9,0,9),hi)))))
    sum(vapply(seq_len(length(cuts)-1L),function(j)
      integrate(mass,cuts[j],cuts[j+1L],abs.tol=2e-12,rel.tol=5e-11,
                subdivisions=220L)$value,numeric(1)))
  }
  at_zero <- cdf(0)
  if(at_zero<=tail) return(c(NA_real_,NA_real_))
  boundary <- function(goal) {
    if(at_zero<=goal) return(0)
    top <- sqrt(stat)+12
    root <- uniroot(function(q) cdf(q)-goal,c(0,top),tol=2e-10)$root
    out <- root/sqrt(scale)
    if(is.null(dim)) out else min(1,out)
  }
  c(boundary(1-tail),boundary(tail))
}

# Exclude four floating-point steps at 5 from the warning count only.
small_expected <- function(values) sum(values < 5 - 16*.Machine$double.eps)

independence_check <- function(tab) {
  stopifnot(length(dim(tab))==2L,min(dim(tab))>=2,all(is.finite(tab)),all(tab>=0),
            all(tab==floor(tab)),all(colSums(tab)>0),all(rowSums(tab)>0))
  corrected <- all(dim(tab)==2L)
  fit <- chisq.test(tab,correct=corrected)
  expected <- fit$expected
  pearson <- sum((tab-expected)^2/expected)
  dimension <- min(dim(tab))-1
  v <- sqrt(pearson/(sum(tab)*dimension))
  ci <- chi_effect_ci(pearson,unname(fit$parameter),sum(tab),dimension)
  list(test=fit,yates=corrected,raw=pearson,effect=v,lower=ci[1],upper=ci[2],
       small=small_expected(expected),n=sum(tab))
}

fit_check <- function(counts,probs=NULL,max_levels=100L) {
  k <- length(counts)
  if(is.null(probs)) probs <- rep(1/k,k)
  stopifnot(2<=k,k<=max_levels,all(is.finite(counts)),all(counts>=0),
            all(counts==floor(counts)),sum(counts)>0,length(probs)==k,
            all(is.finite(probs)),all(probs>0),all(probs<1),abs(sum(probs)-1)<=1e-12)
  probs <- probs/sum(probs)
  fit <- chisq.test(as.numeric(counts),p=probs,rescale.p=TRUE)
  x2 <- unname(fit$statistic)
  ci <- chi_effect_ci(x2,k-1,sum(counts))
  list(test=fit,raw=x2,effect=sqrt(x2/sum(counts)),lower=ci[1],upper=ci[2],
       small=small_expected(fit$expected),n=sum(counts))
}

fisher_check <- function(tab,side="two.sided") {
  stopifnot(length(dim(tab))==2L,all(dim(tab)==2L),all(is.finite(tab)),all(tab>=0),
            all(tab==floor(tab)),all(colSums(tab)>0),all(rowSums(tab)>0),
            side %in% c("two.sided","less","greater"))
  fit <- fisher.test(tab,alternative=side,conf.int=FALSE)
  numerator <- as.double(tab[1,1])*tab[2,2]
  denominator <- as.double(tab[1,2])*tab[2,1]
  list(test=fit,sample_OR=numerator/denominator,conditional_OR=unname(fit$estimate),n=sum(tab))
}'''

CATEGORY_INPUT_R = r'''# Keep identifiers as strings and follow the category order chosen for the analysis.
category_vector <- function(z,requested=NULL,mode="text",extra=FALSE) {
  stopifnot(mode %in% c("number","text"))
  observed <- unique(z)
  if(mode=="number") {
    keys <- suppressWarnings(as.numeric(observed))
    stopifnot(all(is.finite(keys)),!anyDuplicated(keys))
    if(is.null(requested)) {
      lev <- observed[order(keys)]
    } else {
      wanted <- suppressWarnings(as.numeric(requested))
      stopifnot(all(is.finite(wanted)),!anyDuplicated(wanted))
      location <- match(wanted,keys)
      lev <- as.character(requested)
      lev[!is.na(location)] <- observed[location[!is.na(location)]]
    }
  } else {
    lev <- if(is.null(requested)) sort(enc2utf8(observed),method="radix") else requested
  }
  stopifnot(!anyNA(lev),!anyDuplicated(lev),all(observed %in% lev),
            extra || length(lev)==length(observed))
  factor(z,levels=lev)
}

selected_categories <- function(raw,cols,kind,row_order=NULL,col_order=NULL,probs=NULL,
                                side="two.sided",modes=c("text","text")) {
  stopifnot(kind %in% c("chi","fisher","gof"),length(cols)==(if(kind=="gof") 1L else 2L),
            !anyDuplicated(cols),!anyDuplicated(names(raw)),all(cols %in% names(raw)))
  d <- raw[,cols,drop=FALSE]
  for(k in cols) {
    v <- d[[k]]
    d <- d[!is.na(v) & nzchar(trimws(v,whitespace="[\\h\\v]")),,drop=FALSE]
  }
  stopifnot(nrow(d)>0)
  a <- category_vector(d[[1]],row_order,modes[1],kind=="gof")
  if(kind=="gof") {
    tab <- table(a,dnn=cols)
    result <- fit_check(tab,probs)
  } else {
    b <- category_vector(d[[2]],col_order,modes[2])
    tab <- table(a,b,dnn=cols)
    result <- if(kind=="chi") independence_check(tab) else fisher_check(tab,side)
  }
  result$tab <- tab
  result
}'''


def export_groups(data, group):
    """Preserve text labels, while preventing silent merging of distinct groups in CSV."""
    from src.analysis.group_sample import missing_group_mask

    out = data.copy()
    groups = out[group]
    missing = missing_group_mask(groups)
    active = groups.loc[~missing]
    labels = active.astype(str)
    if active.nunique() != labels.nunique() or (
        labels.groupby(active, sort=False, observed=True).nunique().gt(1).any()
    ):
        raise ValueError("分组值写入 CSV 后会混淆，请统一分组类型或使用 Python 重放。")
    out[group] = groups.mask(missing)
    return out


def _mode(levels):
    """CSV loses the distinction between numeric 2,10 and textual '2','10'."""
    if not levels:
        return "text"
    if all(isinstance(x, Real) and not isinstance(x, bool) for x in levels):
        return "number"
    if all(isinstance(x, str) for x in levels) or all(isinstance(x, bool) for x in levels):
        return "text"
    raise ValueError("混合类别类型不宜用 CSV 复算，请统一类别编码或使用 Python 重放。")


def order_modes(run):
    """Only infer sort types from stored aggregates. Never put observed labels into code."""
    settings = (run.get("result") or {}).get("settings") or {}
    method = run["plan"]["method"]
    if method == "chi_square":
        return (run.get("result") or {}).get("category_modes")
    if method == "fisher_exact":
        return [_mode(settings.get(key)) for key in ("row_order", "column_order")]
    if method == "chi_square_gof":
        return [_mode(settings.get("category_order")), "text"]
    return ["text", "text"]


def _labels(values, literal):
    if values is None or values == []:
        return "NULL"
    if not isinstance(values, list) or any(
        not isinstance(x, (str, int, float)) or isinstance(x, float) and not math.isfinite(x)
        for x in values
    ):
        raise ValueError("请核对类别顺序。")
    if any(isinstance(value, str) and not value.strip() for value in values):
        raise ValueError("空白标签表示缺失，不能作为类别顺序中的零频类别。")
    return "c(" + ",".join(literal(str(x)) for x in values) + ")"


def reference_counts(plan, lines, number, literal, modes=None):
    kind = TESTS[plan["method"]]
    options = plan.get("options", {})
    requested = options.get("missing_strategy", "listwise")
    if category_missing_policy(plan["method"], requested) != "listwise":
        raise ValueError("分类检验复算只接受完整记录。")
    rows = options.get("category_order" if kind == "gof" else "row_order")
    columns = options.get("column_order")
    side = {"two-sided": "two.sided", "less": "less", "greater": "greater"}.get(
        options.get("alternative", "two-sided")
    )
    if side is None:
        raise ValueError("Fisher 检验的备择方向无效。")
    props = options.get("expected_props")
    if props is not None and (not isinstance(props, list) or (props and kind != "gof")):
        raise ValueError("请核对拟合优度期望比例。")
    probabilities = "NULL"
    if props:
        if any(isinstance(value, bool) for value in props):
            raise ValueError("期望比例不能使用布尔值。")
        try:
            probabilities = "c(" + ",".join(number(float(value)) for value in props) + ")"
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("期望比例须是有限数值列表。") from exc
    modes = modes or [_mode(rows), _mode(columns)]
    if len(modes) != 2 or any(x not in ("number", "text") for x in modes):
        raise ValueError("无法识别类别顺序。")
    code = [
        *lines,
        "# 每行一条观测。以导出表的行、列顺序判断单侧检验方向。",
        *(["# 旧记录的均值插补选项不插补类别，按完整分类行复算。"] if requested == "mean_imputation" else []),
        COUNT_TESTS_R,
        CATEGORY_INPUT_R,
        f'answer <- selected_categories(raw,cols,"{kind}",',
        f'  {_labels(rows, literal)}, {_labels(columns, literal)}, {probabilities},',
        f'  "{side}", c("{modes[0]}","{modes[1]}"))',
        "tab <- answer$tab",
        "print(tab)",
        "fit <- answer$test",
    ]
    if kind == "fisher":
        code += [
            "# 工作台使用样本比值比。R 的条件极大似然估计另列，两个估计可能不同。",
            "print(c(sample_OR=answer$sample_OR,conditional_OR=answer$conditional_OR,p=fit$p.value))",
            "print(fit$alternative)",
        ]
    else:
        code += [
            "print(fit)",
            "print(fit$expected)",
            "# 只有 2×2 独立性检验使用连续性校正。效应及其区间均使用原始 Pearson 统计量。",
            "print(c(yates=answer$yates,raw_pearson=answer$raw,",
            ("  cramer_V=answer$effect," if kind == "chi" else "  cohen_w=answer$effect,"),
            "  lower=answer$lower,upper=answer$upper,below_5=answer$small))",
        ]
    return "\n".join([*code, "invisible(fit)", ""])
