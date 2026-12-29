"""Assemble self-contained R and Python scripts for two-sided t contrasts."""
from .contrast_settings import contrast_settings, r_string
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def t_sample(plan, output):
    if not output or "t_numeric" not in output:
        return getattr(plan, "t_sample", None)
    fit = output.get("result")
    if fit is None:
        raise ValueError("没有可复算的 t 检验结果。")
    meta = output["missing_meta"]
    if meta.get("strategy") != (getattr(plan, "missing_strategy", None) or "listwise"):
        raise ValueError("缺失处理策略与已分析样本不符。")
    sample = dict(listwise_settings(meta), numeric=output["t_numeric"],
                  n=int(fit.n_used), before=int(fit.n_input))
    if fit.test_type == "independent":
        sample["sizes"] = list(map(int, fit.group_stats["N"]))
        left, right = fit.group_stats["组别"]
        sample["ascending"] = str(left) < str(right)
    return sample


def _prepare_csv(sample, file_name, columns, group, policy):
    locale = ['if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
              'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))']
    if sample is None:
        note = "# 旧记录缺少原始样本信息，请核对自动识别的分组、数值列和有效人数。"
        return ([note, f"df = pd.read_csv({str(file_name)!r}, float_precision='round_trip')"],
                [note, *locale, f"df <- read.csv({r_string(file_name)},check.names=FALSE,stringsAsFactors=FALSE,",
                 '               fileEncoding="UTF-8-BOM",na.strings=c("", "NA", "NaN", "N/A", "NULL"))'],
                policy, "", "", [], [])
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("t 检验样本信息无效。")
    n, before, flags = sample.get("n"), sample.get("before"), sample.get("numeric")
    if (type(n) is not int or type(before) is not int or not 2 <= n <= before
            or not isinstance(flags, list) or len(flags) != len(columns) + int(group is not None)
            or any(type(v) is not bool for v in flags)):
        raise ValueError("请核对 t 检验样本数与列类型。")
    py_options = r_options = ""
    if group is not None:
        sizes, direction = sample.get("sizes"), sample.get("ascending")
        if (not isinstance(sizes, list) or len(sizes)!=2 or type(direction) is not bool
                or any(type(v) is not int or v<2 for v in sizes) or sum(sizes)!=n):
            raise ValueError("请核对分组样本数和顺序。")
        py_options = f", sizes={sizes!r}, ascending={direction!r}"
        r_options = f", sizes=c({sizes[0]},{sizes[1]}), ascending={str(direction).upper()}"
    note = f"# 原策略 {policy}。空字段表示缺失。保留文本分组和首次出现的顺序。"
    py = [note, f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])"]
    r = [note, *locale, f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character",'
         'fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)', DECIMAL_SCORE_R]
    if policy=="listwise":
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
        policy = "pairwise"
    for col, numeric in zip(columns, flags):
        if numeric:
            py.append(f"df[{col!r}] = df[{col!r}].astype(float)")
            r.append(f"df[[{r_string(col)}]] <- decimal_score(df[[{r_string(col)}]])")
    if group is not None and flags[-1]:
        py += [f"g = df[{group!r}]", f"df[{group!r}] = g.where(np.isfinite(g.astype(float)))"]
        r += [f"g <- df[[{r_string(group)}]]", "g[!is.finite(decimal_score(g))] <- NA_character_",
              f"df[[{r_string(group)}]] <- g"]
    py_check = [f"if (answer['n_input'],answer['n_used']) != ({before},{n}): "
                "raise ValueError('样本量与原分析不符，请核对原表与缺失标记')"]
    r_check = [f"stopifnot(answer$n_input=={before},answer$n_used=={n})"]
    return py, r, policy, py_options, r_options, py_check, r_check


def contrast_scripts(plan, method, file_name, output=None):
    from .t_reference import T_PYTHON, T_R

    kind = {"independent_ttest": "independent", "one_sample_ttest": "one_sample",
            "paired_ttest": "paired"}[method]
    cfg = contrast_settings(plan, (output or {}).get("result"))
    measures = list(getattr(plan, "dependent_vars", None) or [])
    ivs = list(getattr(plan, "independent_vars", None) or [])
    if kind == "paired":
        columns = (measures[:2] + ["T1", "T2"][len(measures):])
    else:
        columns = measures[:1] or ["Y"]
    group = None
    if kind == "independent":
        group = ivs[0] if ivs else getattr(plan, "grouping_var", None) or "Group"
    confidence, missing = cfg["confidence_level"], cfg["missing_strategy"]
    mu = cfg.get("test_value", 0)
    bounds = cfg.get("item_ranges", {})
    read_py, read_r, missing, opts_py, opts_r, check_py, check_r = _prepare_csv(
        t_sample(plan, output), file_name, columns, group, missing)
    # Both scripts read the same input columns. Keep observed group and pair order.
    header = ("# 双侧 t 检验。独立组按出现顺序相减，配对用第一列减第二列，单样本用均值减检验值。\n"
              "# 使用分析时的原始 CSV、列名和行序。请核对导入列的类型和缺失标记。\n"
              "# Welch 检验保留合并标准差的 d，不报告等方差假设下的 d 区间。\n")
    py = [header, T_PYTHON,
          *read_py,
          f"answer = t_contrast(df, {kind!r}, {columns!r}, group={group!r}, mu={mu!r},",
          f"                    confidence={confidence!r}, missing={missing!r}, bounds={bounds!r}{opts_py})",
          *check_py,
          "print(pd.Series(answer).to_string())"]
    r_cols = "c(" + ", ".join(r_string(v) for v in columns) + ")"
    r_group = "NULL" if group is None else r_string(group)
    r = [header, T_R,
         *read_r,
         "bounds <- list()"]
    for key, (lo, hi) in bounds.items():
        r.append(f"bounds[[{r_string(key)}]] <- c({lo!r},{hi!r})")
    r.extend([f"answer <- t_contrast(df, {r_string(kind)}, {r_cols}, group={r_group}, mu={mu!r},",
              f"                     confidence={confidence!r}, missing={r_string(missing)}, bounds=bounds{opts_r})",
              *check_r,
              "print(answer,digits=10,row.names=FALSE)"])
    if kind != "one_sample":
        target = "Table_Paired_TTest.docx" if kind == "paired" else "Table_TTest.docx"
        r.extend(['# 可选 Word 表格。未安装 flextable 时仍可直接查看检验结果。',
                  'if (requireNamespace("flextable",quietly=TRUE)) {',
                  '  tab <- data.frame(metric=names(answer), value=vapply(answer,as.character,character(1)))',
                  f'  flextable::save_as_docx(flextable::flextable(tab),path="{target}")',
                  '}'])
    return {"python": "\n".join(py), "r": "\n".join(r)}
