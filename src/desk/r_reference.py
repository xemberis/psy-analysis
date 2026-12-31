"""Independent reference calculations using only R's base and stats packages."""

from __future__ import annotations

import json
import math
import re


def inputs(plan):
    options = plan.get("options", {})
    cols = [*plan["variables"], *plan.get("groups", []), *options.get("covariates", [])]
    if plan["method"] == "mixed_anova":
        subject = options.get("subject")
        if subject or len(plan["variables"]) == 1:
            cols.append(subject)
    if (
        not cols
        or any(not isinstance(x, str) or not x for x in cols)
        or len(cols) != len(set(cols))
    ):
        raise ValueError("复算数据列缺失或重复。")
    return cols


def export_csv(frame, plan):
    """Only explicitly selected columns, never the parent dataset or paper."""
    import csv

    data = frame.loc[:, inputs(plan)]
    if plan.get("method") == "two_way_rm_anova":
        from .classical_methods import _numeric

        data = _numeric(data, plan["variables"])
    if plan.get("method") == "sdt":
        from src.analysis.experimental import checked_trials

        data = checked_trials(data)
    from .categorical_reference import TESTS, export_groups
    from .t_reference import KINDS

    if plan.get("method") in {"ttest", "anova", "welch_anova", "mann_whitney", "kruskal_wallis"}:
        data = export_groups(data, plan["groups"][0])
    if plan.get("method") in TESTS:
        for name in plan["variables"]:
            data = export_groups(data, name)
    if plan.get("method") == "mixed_anova":
        for name in data.columns.difference(plan["variables"], sort=False):
            data = export_groups(data, name)
    correlation_matrix = plan.get("method") in {"pearson", "spearman"}
    preserve_logical = correlation_matrix or plan.get("method") == "paired_ttest"
    finite_measurements = correlation_matrix or plan.get("method") == "regression"
    checked_measurements = finite_measurements or plan.get("method") in KINDS or plan.get("method") == "mixed_anova"
    if checked_measurements or plan.get("method") in {
        "two_way_anova", "repeated_anova", "mann_whitney", "kruskal_wallis", "friedman",
    }:
        import pandas as pd

        convert_measurement = pd.to_numeric
        if correlation_matrix:
            from .matrix_reference import correlation_measurement

            convert_measurement = correlation_measurement
        # Export the measured column as numbers. Object columns may hold real
        # negative observations, which must not be mistaken for formula text.
        data = data.copy()
        for measure in plan["variables"]:
            column = data[measure]
            if checked_measurements and column.dtype.kind in "OSU" and (
                column.dropna().astype(str).str.contains(r"[\x00-\x1f\x7f-\x9f]").any()
            ):
                raise ValueError("测量列含控制字符，无法安全导出。")
            try:
                converted = convert_measurement(column, errors="raise")
                if finite_measurements and pd.api.types.is_complex_dtype(converted.dtype):
                    raise ValueError("只导出实数测量。")
                # Logical scores need to remain distinguishable from numeric 0/1:
                # the existing mean-imputation policy does not interpolate them.
                if preserve_logical and pd.api.types.is_bool_dtype(converted.dtype):
                    data[measure] = converted.astype("boolean")
                else:
                    data[measure] = converted.astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError("测量列含非数值或公式文本，无法安全导出。") from exc
            if finite_measurements:
                data[measure] = data[measure].replace([math.inf, -math.inf], math.nan)
    if plan.get("method") in ("test_retest", "split_half", "reliability"):
        import numpy as np
        import pandas as pd

        # Match the measurement adapter: only finite numeric scores are exported.
        data = data.apply(pd.to_numeric, errors="coerce").astype(float)
        data = data.where(np.isfinite(data))
        if plan.get("options", {}).get("missing") == "error" and data.isna().any().any():
            raise ValueError("存在缺失、非数值或非有限测量，请先清理。")
    signed = plan.get("method") == "wilcoxon"
    if signed:
        from .rank_reference import signed_column

        data = data.copy()
        impute = plan.get("options", {}).get("missing_strategy") == "mean_imputation"
        for measure in plan["variables"]:
            data[measure] = signed_column(data[measure], impute=impute)
    trigger = r"^\s*[=+@-]"
    for name, column in data.items():
        if re.search(trigger, name) or (
            not (signed and name in plan["variables"])
            and column.dtype.kind in "OSU"
            and column.dropna().astype(str).str.contains(trigger).any()
        ):
            raise ValueError(
                "存在可被表格软件当作公式的文本，请改用 Parquet 数据及 Python 重放。"
            )
    if plan.get("method") == "two_way_anova":
        from .factorial_reference import factor_labels

        for name in plan["groups"]:
            data[name] = factor_labels(data[name])
    return data.to_csv(index=False, quoting=csv.QUOTE_ALL, lineterminator="\n").encode(
        "utf-8"
    )


def _r_column(name):
    """Use R's ASCII Unicode escapes, including one escape for each non-BMP code point."""
    if "\x00" in name or any(0xD800 <= ord(ch) <= 0xDFFF for ch in name):
        raise ValueError("列名含 R 字符串不能表示的字符。")
    literal = json.dumps(name, ensure_ascii=False)
    return "".join(
        ch if ord(ch) < 128 else (f"\\u{ord(ch):04x}" if ord(ch) < 65536 else f"\\U{ord(ch):08x}")
        for ch in literal
    )


def _num(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("复算脚本的参数不是有效数值。")
    return str(value)


_MIXED_INPUT_R = r'''# Selected columns only. Keep identifiers as text (e.g. "01" is not "1").
fit_selected_mixed <- function(d,measures,between,within,subject,level,draws,seed,policy,bounds) {
  for(k in measures) {
    v <- d[[k]]
    score <- suppressWarnings(as.numeric(v))
    stopifnot(all(is.na(v) | !is.na(score)))
    d[[k]] <- score
  }
  m <- mixed_input(d,measures,between,within,subject,policy,bounds)
  stopifnot(all(tabulate(m$group)>=2L))
  ans <- mixed_model(d,measures,between,within,subject,level,draws,seed,policy,bounds)
  ans$counts <- tabulate(m$group)
  ans
}'''


def _mixed_reference(plan, opts, lines):
    from src.output.mixed_reference import MIXED_R
    from .classical_methods import catalog
    from .engine import effective_definition

    definition = effective_definition(next(m for m in catalog() if m["id"] == "mixed_anova"), plan)
    measures, groups = plan["variables"], plan.get("groups", [])
    subject = opts.get("subject") or None
    long = definition["group_count"] == 2
    if (
        not definition["min_vars"] <= len(measures) <= definition["max_vars"]
        or len(groups) != definition["group_count"]
        or (long and subject is None)
        or set(opts) - {field["key"] for field in definition["fields"]}
    ):
        raise ValueError("混合设计复算设置与长表或宽表的变量角色不符。")
    policy = opts.get("missing_strategy", "listwise")
    repeats, seed = opts.get("n_bootstrap", 0), opts.get("seed", 42)
    if policy not in ("listwise", "pairwise", "mean_imputation", "drop_column"):
        raise ValueError("混合设计的缺失处理设置无法识别。")
    if (type(repeats) is not int or not 0 <= repeats <= 10000 or repeats == 1
            or type(seed) is not int or not 0 <= seed <= 2147483647):
        raise ValueError("混合设计的重抽样次数或随机种子无效。")
    bounds = opts.get("item_ranges") or {}
    if not isinstance(bounds, dict):
        raise ValueError("测量范围只能对应所选的连续测量变量。")
    setup = ["limits <- list()"]
    for name, pair in bounds.items():
        if name not in measures or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("测量范围只能对应所选的连续测量变量。")
        lo, hi = map(_num, pair)
        if pair[0] > pair[1]:
            raise ValueError("每项测量范围需要有限且递增的上下限。")
        setup.append(f"limits[[{_r_column(name)}]] <- c({lo},{hi})")
    within = _r_column(groups[0]) if long else "NULL"
    identifier = _r_column(subject) if subject else "NULL"
    layout_note = (
        "# 长表每行一名被试的一次测量。"
        if long else "# 宽表每行一名被试，组内条件按所选测量列顺序排列。"
    )
    return "\n".join([
        *lines,
        layout_note,
        "# 按所选缺失策略处理后，仅保留完整被试，每组至少两人。",
        "# 看 report_df1、report_df2 和 report_p。adjusted=1 表示使用 GG 校正。",
        "# 对照 groups 和 waves 的首次出现顺序。组间差值为第一组减第二组。",
        MIXED_R,
        _MIXED_INPUT_R,
        *setup,
        f"answer <- fit_selected_mixed(d,cols[seq_len({len(measures)})],"
        f"{_r_column(groups[-1])},{within},{identifier},level,{repeats},{seed},"
        f"{_r_column(policy)},limits)",
        "print(answer$groups); print(answer$counts); print(answer$waves)",
        "print(answer$result)",
        "if(nrow(answer$pairs)) print(answer$pairs)",
        "",
    ])


def reference(plan, *, category_modes=None, group_order=None):
    method = plan["method"]
    opts = plan.get("options", {})
    missing = opts.get("missing_strategy", opts.get("missing", "listwise"))
    from .categorical_reference import TESTS, category_missing_policy, reference_counts
    from .oneway_reference import ONEWAY_TESTS, reference_oneway
    from .t_reference import KINDS, reference_t

    if method not in KINDS and method not in ONEWAY_TESTS and method not in {
        "partial_corr", "pearson", "spearman", "two_way_anova", "repeated_anova",
        "mann_whitney", "kruskal_wallis", "wilcoxon", "friedman", "test_retest", "split_half", "reliability",
        "mixed_anova",
    } and (
        category_missing_policy(method, missing) not in ("listwise", "pairwise", "complete") or opts.get("item_ranges")
    ):
        raise ValueError(
            "请先将插补和取值范围处理保存为数据版本，或使用 Python 按原设置重算。"
        )
    names = inputs(plan)
    v = len(plan["variables"])
    quoted = ", ".join(_r_column(s) for s in names)
    lines = [
        "# R 独立核对核心统计量，尚未逐方法验证全部区间、校正和诊断项。",
        "# 请使用结果页另存的 data.csv。分组按标签核对，核对组序后再解读正负号。",
        "options(digits=12)",
        "raw <- read.csv('data.csv', check.names=FALSE, colClasses='character', na.strings='', encoding='UTF-8')",
        f"cols <- c({quoted})",
        "stopifnot(!anyDuplicated(names(raw)), all(cols %in% names(raw)))",
        "d <- raw[,cols,drop=FALSE]",
        "numeric_field <- function(z) { x <- as.numeric(z); stopifnot(all(is.na(z) | is.finite(x))); x }",
        f"level <- {_num(opts.get('confidence', 0.95))}",
    ]
    if method == "sdt":
        from .signal_reference import reference_signal

        return reference_signal(lines)
    if method == "reliability":
        from src.output.alpha_reference import reference_alpha

        return reference_alpha(plan, lines, _num, _r_column)
    if method == "split_half":
        from src.output.split_reference import reference_split

        return reference_split(plan, lines, _num, _r_column)
    if method == "test_retest":
        from src.output.retest_reference import reference_retest

        return reference_retest(plan, lines)
    if method in ("wilcoxon", "friedman"):
        from .rank_reference import reference_paired_rank

        return reference_paired_rank(plan, lines, _num, _r_column)
    if method in ("mann_whitney", "kruskal_wallis"):
        from .rank_reference import reference_group_rank

        return reference_group_rank(plan, lines, _num, group_order)
    if method == "two_way_rm_anova":
        from .two_way_rm_reference import reference_two_way_rm

        return reference_two_way_rm(plan, lines, _r_column)
    if method == "repeated_anova":
        from .within_reference import reference_within

        return reference_within(plan, lines, _num, _r_column)
    if method == "two_way_anova":
        from .factorial_reference import reference_factorial

        return reference_factorial(plan, lines, _num)
    if method in ONEWAY_TESTS:
        return reference_oneway(plan, lines, _num, group_order)
    if method in KINDS:
        return reference_t(plan, lines, _num, _r_column)
    if method in ("pearson", "spearman"):
        from .matrix_reference import reference_matrix

        return reference_matrix(plan, lines, _num, _r_column)
    if method == "regression":
        from src.output.regression_scripts import REGRESSION_EXACT_R

        return "\n".join([*lines, REGRESSION_EXACT_R, _REGRESSION_R])
    if method == "partial_corr":
        from .partial_reference import reference_partial

        return reference_partial(plan, lines, _num, _r_column)
    if method == "mixed_anova":
        return _mixed_reference(plan, opts, lines)
    if method in TESTS:
        return reference_counts(plan, lines, _num, _r_column, category_modes)
    lines.append(f"d[seq_len({v})] <- lapply(d[seq_len({v})], numeric_field)")
    if missing != "pairwise":
        lines.append("d <- d[complete.cases(d),,drop=FALSE]")
    if plan.get("groups"):
        lines += [f"g <- factor(d[[{v + 1}]])", "print(table(g))"]
    if method == "normality_test" and opts.get("test", "auto") in ("auto", "shapiro"):
        lines += [
            'if(nrow(d)>5000) stop("N > 5000, use Python for D’Agostino")',
            "print(lapply(d,shapiro.test))",
        ]
    elif method == "levene_test" and opts.get("center", "median") in ("median", "mean"):
        lines += [
            f"z <- abs(d[[1]]-ave(d[[1]], g, FUN={opts.get('center', 'median')}))",
            "print(anova(lm(z ~ g)))",
        ]
    else:
        code = {
            "descriptive": "print(sapply(d,function(z) c(n=length(z),mean=mean(z),sd=sd(z),median=median(z))))",
        }.get(method)
        if not code:
            return None
        lines.append(code)
    return "\n".join(lines) + "\n"


_REGRESSION_R = r'''
# CSV measurements are numeric, and non-finite values were exported as missing.
d[] <- lapply(d, numeric_field)
d <- d[complete.cases(d),,drop=FALSE]
y <- d[[1L]]
x <- as.matrix(d[,-1L,drop=FALSE])
n <- nrow(d)
k <- ncol(x)
stopifnot(n > k+1L, all(vapply(d, function(values) length(unique(values)) > 1L, logical(1))))
design <- cbind(1, x)
singular <- svd(design, nu=0L, nv=0L)$d
stopifnot(all(singular > max(singular)*max(dim(design))*.Machine$double.eps))
# Rank is checked using the workdesk's matrix-rank rule, not lm's default QR tolerance.
fit <- lm(y ~ x, tol=0)
stopifnot(fit$rank == k+1L)
exact <- regression_is_exact(x, y, qr_tol=0)
df2 <- df.residual(fit)
tss <- sum((y-mean(y))^2)
rss <- sum(residuals(fit)^2)
r2 <- 1-rss/tss
overall <- p <- NA_real_
co <- cbind(B=unname(coef(fit)), SE=NA_real_, t=NA_real_, p=NA_real_)
if (!exact) {
  co[,] <- unname(coef(summary(fit)))
  overall <- (tss-rss)/rss*df2/k
  p <- pf(overall,k,df2,lower.tail=FALSE)
}
rownames(co) <- c("(Intercept)", colnames(x))
halfwidth <- qt((1+level)/2,df2)*co[,"SE"]
model <- data.frame(N=n, R2=r2, adjusted_R2=1-rss/tss*(n-1)/df2, F=overall, p=p)
beta <- if (k > 1L) co[-1L,"B"]*apply(x,2,sd)/sd(y) else NULL
# Completely fitted models retain descriptive estimates only.
answer <- list(n=n, model=model, coefficients=co, standardized=beta,
               intervals=cbind(lower=co[,"B"]-halfwidth, upper=co[,"B"]+halfwidth))
print(answer)
'''
