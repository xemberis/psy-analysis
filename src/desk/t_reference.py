"""Downloadable, directional t contrasts for the research desk."""

from src.output.t_reference import T_R

KINDS = {"ttest": "independent", "paired_ttest": "paired", "one_sample_ttest": "one_sample"}

SELECTED_T_R = r'''# Keep only selected columns, clean the measurements and preserve group order.
fit_selected_t <- function(raw,cols,kind,confidence=.95,mu=0,policy="listwise",bounds=list()) {
  grouped <- kind=="independent"
  paired <- kind=="paired"
  stopifnot(kind %in% c("independent","paired","one_sample"),
            !anyDuplicated(cols), !anyDuplicated(names(raw)), all(cols %in% names(raw)),
            length(cols)==(if(kind=="one_sample") 1L else 2L),
            policy %in% c("listwise","mean_imputation"))
  d <- raw[,cols,drop=FALSE]
  measure <- if(paired) cols else cols[1]
  logical_measure <- setNames(rep(FALSE,length(measure)),measure)
  for(k in measure) {
    original <- d[[k]]
    logical_measure[k] <- paired && any(!is.na(original)) &&
      all(is.na(original) | original %in% c("True","False"))
    v <- if(logical_measure[k]) as.numeric(original=="True") else suppressWarnings(as.numeric(original))
    stopifnot(all(is.na(original) | !is.na(v)))
    v[!is.finite(v)] <- NA_real_
    d[[k]] <- v
  }
  if(grouped) {
    label <- d[[2]]
    keep <- !is.na(label) & nzchar(trimws(label,whitespace="[\\h\\v]"))
    d <- d[keep,,drop=FALSE]
  }
  if(policy=="mean_imputation") {
    for(k in measure[!logical_measure]) {
      v <- d[[k]]
      if(!is.null(bounds[[k]])) {
        b <- bounds[[k]]
        stopifnot(length(b)==2,all(is.finite(b)),b[1]<b[2])
        v[!is.na(v) & (v<b[1] | v>b[2])] <- NA_real_
      }
      stopifnot(any(is.finite(v)))
      v[is.na(v)] <- mean(v,na.rm=TRUE)
      d[[k]] <- v
    }
  }
  d <- d[complete.cases(d),,drop=FALSE]
  group <- if(grouped) cols[2] else NULL
  ans <- t_contrast(d,kind,measure,group,mu,confidence)
  ans$n_input <- NULL
  labels <- alternative <- NULL
  if(grouped) {
    labels <- factor(d[[2]],levels=unique(d[[2]]))
    x <- d[[1]][labels==levels(labels)[1]]
    y <- d[[1]][labels==levels(labels)[2]]
    origin <- max(0,min(x,y))+min(0,max(x,y))
    x <- x-origin
    y <- y-origin
    alternative <- t.test(x,y,conf.level=confidence)
    test <- if(ans$welch) alternative else t.test(x,y,var.equal=TRUE,conf.level=confidence)
    alternative$estimate <- alternative$estimate+origin
    test$estimate <- test$estimate+origin
  } else if(paired) {
    test <- t.test(d[[1]],d[[2]],paired=TRUE,conf.level=confidence)
  } else {
    origin <- max(0,min(d[[1]]))+min(0,max(d[[1]]))
    test <- t.test(d[[1]]-origin,mu=mu-origin,conf.level=confidence)
    test$estimate <- test$estimate+origin
    test$null.value[] <- mu
    test$conf.int[] <- test$conf.int+origin
  }
  stopifnot(isTRUE(all.equal(unname(test$statistic),ans$t,tolerance=1e-10)))
  list(contrast=ans,groups=labels,welch=alternative,selected=test)
}'''


_SHOW_T_R = r'''# Use UTF-8 only while printing or writing the selected result. Restore LC_CTYPE on exit.
show_t_result <- function(value,file=NULL) {
  if(.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) {
    before <- Sys.getlocale("LC_CTYPE")
    active <- suppressWarnings(Sys.setlocale("LC_CTYPE",".UTF-8"))
    if(nzchar(active)) {
      on.exit(Sys.setlocale("LC_CTYPE",before),add=TRUE)
    } else {
      warning("UTF-8 unavailable: check label encoding before using the result.")
    }
  }
  if(is.null(file)) print(value) else
    write.csv(value,file,row.names=FALSE,na="",fileEncoding="UTF-8")
  invisible(value)
}'''


def reference_t(plan, lines, number, literal):
    kind = KINDS[plan["method"]]
    options = plan.get("options", {})
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("t 检验需要按完整观测或均值插补复算。")
    mu = number(options.get("test_value", 0))
    setup = ["limits <- list()"]
    for col, bounds in (options.get("item_ranges") or {}).items():
        if col not in plan["variables"] or len(bounds) != 2:
            raise ValueError("题项范围必须对应所选测量列。")
        lo, hi = map(number, bounds)
        setup.append(f"limits[[{literal(col)}]] <- c({lo},{hi})")
    return "\n".join([
        *lines,
        "# contrast 为工作台采用的结果。第一组减第二组，或第一列减第二列。",
        "# 单样本的 difference、low、high 为样本均值减检验值及其区间。",
        "# 独立组按有效行首次出现排序。welch=TRUE 表示采用不等方差检验。",
        "# 独立组和单样本给出 d，配对给出 dz。Welch 不套用等方差 d 区间。",
        T_R.replace("−", r"\u2212"),
        SELECTED_T_R,
        *setup,
        f'answer <- fit_selected_t(raw,cols,"{kind}",level,{mu},"{policy}",limits)',
        "contrast <- answer$contrast",
        "g <- answer$groups",
        "if(!is.null(g)) print(table(g))",
        "welch <- answer$welch",
        "# 如需另存 UTF-8 表格，运行 show_t_result(contrast, \"contrast.csv\")。",
        _SHOW_T_R,
        "show_t_result(contrast)",
        "invisible(answer$selected)",
        "",
    ])
