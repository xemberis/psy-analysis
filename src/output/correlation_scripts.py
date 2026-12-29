"""Correlation downloads preserving the fitted columns, preprocessing and pair counts."""
from numbers import Real

import numpy as np

from .contrast_settings import contrast_settings, r_string
from .correlation_reference import CORRELATION_R
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def correlation_settings(plan, output):
    fit = output.get("result")
    meta = output.get("missing_meta") or {}
    cfg = contrast_settings(plan, fit)
    if meta.get("strategy") and meta["strategy"] != cfg["missing_strategy"]:
        raise ValueError("缺失策略与原分析不符。")
    sample = getattr(plan, "correlation_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("原始样本设置无效。")
    if getattr(fit, "corr_matrix", None) is not None:
        columns = list(fit.corr_matrix)
        selection = list(plan.dependent_vars or [])
        if getattr(fit, "binary_levels", None) is not None:
            selection = selection[:1] + list(plan.independent_vars or [])[:1]
            levels = fit.binary_levels
            if all(isinstance(v, (bool, np.bool_)) for v in levels):
                group_type = "logical"
            elif all(isinstance(v, Real) for v in levels):
                group_type = "number"
            elif all(isinstance(v, str) for v in levels):
                group_type = "text"
            else:
                raise ValueError("混合类型的分组无法通过 CSV 无损复原。")
            sample = dict(sample, group_type=group_type)
        if [v for v in selection if v in columns] != columns:
            raise ValueError("当前变量与已拟合的相关矩阵不符。")
        size = len(columns)
        counts = fit.n_matrix.loc[columns, columns].to_numpy()[np.triu_indices(size, 1)]
        sample = dict(sample, columns=columns, counts=list(map(int, counts)))
    screen_lines(sample)
    return dict(cfg, correlation_sample=sample)


def _vector(names):
    return "c(" + ",".join(map(r_string, names)) + ")"


def correlation_scripts(plan, output, method, file_name, dvs, ivs):
    kind = {"pearson_corr": "pearson", "spearman_corr": "spearman",
            "partial_corr": "partial_pearson", "point_biserial": "point_biserial"}[method]
    binary = method == "point_biserial"
    cfg = correlation_settings(plan, output)
    sample = cfg["correlation_sample"]
    default = (dvs[:1] + ivs[:1]) if binary else (dvs or ivs)
    cols = sample.get("columns", default)
    if (not isinstance(cols, list) or len(cols) < (3 if method == "partial_corr" else 2)
            or not all(isinstance(x, str) and x for x in cols) or len(set(cols)) != len(cols)
            or [x for x in default if x in cols] != cols or (binary and len(cols) != 2)):
        raise ValueError("请核对相关矩阵变量。")
    counts = sample.get("counts")
    if counts is not None and (not isinstance(counts, list) or len(counts) != len(cols)*(len(cols)-1)//2
                               or any(type(n) is not int or n < 0 for n in counts)):
        raise ValueError("相关矩阵的有效人数记录无效。")
    missing, level = cfg["missing_strategy"], cfg["confidence_level"]
    measures = cols[:1] if binary else cols
    bounds = {key: v for key, v in cfg.get("item_ranges", {}).items() if key in measures}
    args = dict(test_type=method, dependent_vars=measures, independent_vars=cols[1:] if binary else [],
                missing_strategy=missing, confidence_level=level, item_ranges=bounds)
    note = f"# 缺失处理 {missing}。按原始行列顺序保存 UTF-8 CSV，缺失留空。"
    if not sample.get("recorded"):
        note += "\n# 缺少原始样本记录，请核对各对人数、分组编码和缺失策略。"
    py = [note, "# 在项目 Python 环境中复算。", "import numpy as np", "import pandas as pd",
          "from src.analysis.runner import run_analysis",
          "from src.parser.intent_resolver import AnalysisPlan",
          "from src.output.correlation_audit import correlation_audit_rows",
          f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])",
          f"cols, measures = {cols!r}, {measures!r}",
          "for nm in measures:",
          "    x = df[nm].replace({'True': '1', 'False': '0'}).astype(float)",
          "    df[nm] = x.where(np.isfinite(x))"]
    r = [note, 'if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character", '
         'fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)',
         CORRELATION_R, DECIMAL_SCORE_R, f"cols <- {_vector(cols)}", f"measures <- {_vector(measures)}",
         "stopifnot(all(cols %in% names(df)), !anyDuplicated(names(df)))",
         "for(nm in measures) {", "  v <- df[[nm]]",
         '  v[which(v=="True")] <- "1"', '  v[which(v=="False")] <- "0"',
         "  z <- decimal_score(v)", "  z[!is.finite(z)] <- NA_real_", "  df[[nm]] <- z", "}"]
    if missing == "listwise":
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
        if not sample.get("recorded"):
            r.append("df <- df[complete.cases(df[,measures,drop=FALSE]),,drop=FALSE]")
    if binary:
        group_type = sample.get("group_type", "text")
        if group_type not in ("number", "logical", "text"):
            raise ValueError("二分类变量类型无效。")
        if group_type == "number":
            py.append("df[cols[1]] = pd.to_numeric(df[cols[1]],errors='raise')")
            r.append("df[[cols[2]]] <- decimal_score(df[[cols[2]]])")
        elif group_type == "logical":
            py.append("df[cols[1]] = df[cols[1]].map({'True': True, 'False': False})")
            r.append('df[[cols[2]]] <- match(df[[cols[2]]], c("False","True"))-1L')
        r += ["g <- df[[cols[2]]]", "known <- !is.na(g) & nzchar(trimws(as.character(g)))",
              "if(is.numeric(g)) known <- known & is.finite(g)", "df <- df[known,,drop=FALSE]"]
    py += [f"plan = AnalysisPlan(**{args!r})", "output = run_analysis(df[cols].copy(), plan)",
           "result = output.get('result')", "if result is None: raise ValueError(output['errors'])"]
    if missing == "mean_imputation":
        for key, (lo, hi) in bounds.items():
            r += [f"z <- df[[{r_string(key)}]]", f"z[z < {lo!r} | z > {hi!r}] <- NA_real_",
                  f"df[[{r_string(key)}]] <- z"]
        mean_expr = "matrix_mean(df[[nm]])" if kind in ("pearson", "spearman") else "mean(df[[nm]],na.rm=TRUE)"
        r.append(f"for(nm in measures) df[[nm]][is.na(df[[nm]])] <- {mean_expr}")
    elif missing == "drop_column":
        r.append("stopifnot(all(colMeans(is.na(df[,measures,drop=FALSE]))<=.5))")
    if binary:
        r += ["df <- df[complete.cases(df[,cols,drop=FALSE]),,drop=FALSE]",
              "g <- df[[cols[2]]]", "if (is.character(g)) g <- enc2utf8(g)",
              'lev <- sort(unique(g),method="radix")',
              "stopifnot(length(lev)==2)", "df[[cols[2]]] <- match(g,lev) - 1L",
              "print(data.frame(code=0:1, group=lev))"]
    r += ["# 每个偏相关都控制其余列。秩相关按平均秩计算，p 使用 t 近似。",
          f"answer <- correlation_pairs(df[,cols,drop=FALSE], {r_string(kind)}, {level!r})"]
    if counts is not None:
        py += ["observed = result.n_matrix.to_numpy()[np.triu_indices(len(cols), 1)]",
               f"if observed.tolist() != {counts!r}: raise ValueError('变量对有效人数与原分析不符')"]
        r += ["expected <- c(" + ",".join(map(str, counts)) + ")",
              'if (!all(answer$N==expected)) stop("变量对有效人数与原分析不符")']
    py += ["print(result.method_label(), result.confidence_label, result.coding_label)",
           "print(correlation_audit_rows(result).to_string(index=False))"]
    r += ["print(answer, digits=10, row.names=FALSE)"]
    return {"r": "\n".join(r), "python": "\n".join(py)}
