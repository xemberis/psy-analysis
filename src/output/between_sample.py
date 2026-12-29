"""Replay the fitted between-subjects sample without storing observed group labels."""
from .contrast_settings import r_string
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def between_sample(plan, output):
    if output and output.get("between_sample"):
        meta = output.get("missing_meta") or {}
        if meta.get("strategy") != (getattr(plan, "missing_strategy", None) or "listwise"):
            raise ValueError("缺失处理策略与已分析样本不符。")
        return dict(output["between_sample"], **listwise_settings(meta))
    return getattr(plan, "between_sample", None)


def between_lines(plan, output, file_name, measure, factors, policy):
    sample = between_sample(plan, output)
    locale = ['if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
              'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))']
    if sample is None:
        warn = "# 未保存原分析的分组和样本筛选依据，请核对自动识别的类型、分组顺序和样本量。"
        py = [warn, f"data = pd.read_csv({str(file_name)!r}, float_precision='round_trip')"]
        r = [warn, *locale, f"data <- read.csv({r_string(file_name)}, check.names=FALSE, stringsAsFactors=FALSE,",
             '                 fileEncoding="UTF-8-BOM", na.strings=c("", "NA", "NaN", "N/A", "NULL"))']
        return py, r, policy, "", ""
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("方差分析样本记录无效。")
    sizes, numeric, order = sample.get("sizes"), sample.get("numeric"), sample.get("order")
    if (not isinstance(sizes, list) or len(sizes)<2 or any(type(n) is not int or n<1 for n in sizes)
            or not isinstance(numeric, list) or len(numeric)!=len(factors)+1
            or any(type(x) is not bool for x in numeric)):
        raise ValueError("请核对分组人数和原列类型。")
    py_opts = f", sizes={sizes!r}"
    r_opts = ", sizes=c(" + ",".join(map(str, sizes)) + ")"
    if len(factors)==1:
        if isinstance(order, list) and all(type(x) is int for x in order) and (
                sorted(order)==list(range(1, len(sizes)+1))):
            r_order = "c(" + ",".join(map(str, order)) + ")"
        elif type(order) is str and order in ("text", "number"):
            r_order = r_string(order)
        else:
            raise ValueError("单因素比较缺少有效的分组顺序。")
        py_opts += f", group_order={order!r}"
        r_opts += f", group_order={r_order}"
    note = f"# 原策略 {policy}。沿用原表列序，空字段视为缺失。组名中的 NA 与前导零保留。"
    py = [note, f"df = pd.read_csv({str(file_name)!r}, dtype=str, keep_default_na=False, na_values=[''])"]
    r = [note, *locale, f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character",',
         '               fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)', DECIMAL_SCORE_R]
    if policy=="listwise":
        py_screen, r_screen = screen_lines(sample)
        py.extend(py_screen)
        r.extend(r_screen)
        # Do not infer an additional set of numeric columns from the CSV.
        policy = "pairwise"
    if policy=="mean_imputation" and not numeric[0]:
        # The original engine only imputes columns of numeric dtype.
        policy = "pairwise"
    if numeric[0]:
        py += [f"df[{measure!r}] = df[{measure!r}].astype(float)"]
        r += [f"df[[{r_string(measure)}]] <- decimal_score(df[[{r_string(measure)}]])"]
    for col, flag in zip(factors,numeric[1:]):
        if not flag:
            continue
        # Keep numeric labels as printed by CSV, including high-precision IDs.
        py += [f"g = df[{col!r}]", f"df[{col!r}] = g.where(np.isfinite(g.astype(float)))"]
        r += [f"g <- df[[{r_string(col)}]]", "g[!is.finite(decimal_score(g))] <- NA_character_",
              f"df[[{r_string(col)}]] <- g"]
        if len(factors)==2:
            py.append(f"df[{col!r}] = df[{col!r}].str.replace(r'^(-?[0-9]+)[.]0$',r'\\1',regex=True)")
            r.append(f'df[[{r_string(col)}]] <- sub("^(-?[0-9]+)[.]0$", "\\\\1", g)')
    return py+["data = df"], r+["data <- df"], policy, py_opts, r_opts
