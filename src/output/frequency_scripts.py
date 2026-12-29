"""Standalone CSV reproductions for one-column goodness of fit and independence."""
from math import fsum, isclose, isfinite
from numbers import Integral, Real

from .contrast_settings import r_string
from .listwise_scripts import listwise_settings, screen_lines


def _checked(settings):
    """The persisted card can come from an older export. Only emit validated literals."""
    if not settings:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("拟合优度复算设置无效。")
    props, positions = settings.get("proportions"), settings.get("positions")
    mode = settings.get("mode")
    if (not isinstance(props, (tuple, list)) or not isinstance(positions, (tuple, list))
            or len(props) != len(positions) or len(props) < 2 or mode not in ("number", "text")
            or any(not isinstance(x, Real) or isinstance(x, bool) or not isfinite(x)
                   or not 0 < x < 1 for x in props)
            or not isclose(fsum(props), 1., abs_tol=1e-12, rel_tol=0.)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in positions)):
        raise ValueError("无法核对拟合优度的期望比例或类别顺序。")
    kept = sorted(i for i in positions if i)
    if not kept or kept != list(range(1, len(kept)+1)):
        raise ValueError("观测到的类别位置应连续且唯一。")
    return dict(proportions=list(map(float, props)), positions=list(map(int, positions)), mode=mode)


def frequency_settings(plan, fitted=None):
    """Save ranks and planned probabilities only. A zero position is an unobserved class."""
    saved = getattr(plan, "frequency_settings", None)
    table = getattr(fitted, "contingency_table", None)
    if table is None or getattr(fitted, "test_type", None) != "gof":
        return _checked(saved)
    levels = list(table["类别"])
    observed = [x for x, count in zip(levels, table["观测频数"]) if count > 0]
    numeric = all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) for x in observed)
    keys = observed if numeric else list(map(str, observed))
    order = {value: i for i, value in enumerate(sorted(keys), 1)}
    if len(order) != len(observed):
        raise ValueError("类别转为文本后重名，无法按 CSV 复现。")
    positions = [order[x if numeric else str(x)] if count else 0
                 for x, count in zip(levels, table["观测频数"])]
    return _checked(dict(proportions=list(table["期望比例"]), positions=positions,
                         mode="number" if numeric else "text"))


_PY_GOODNESS = """
counts = data[cols[0]].value_counts(sort=False)
if numeric:
    category_keys = pd.to_numeric(counts.index, errors="raise")
    if not np.isfinite(category_keys).all() or not category_keys.is_unique:
        raise ValueError("请核对数值类别")
    counts = counts.iloc[np.argsort(category_keys)]
else:
    counts = counts.sort_index()
if positions:
    if len(counts) != sum(i > 0 for i in positions):
        raise ValueError("观测类别与原分析不一致，请核对数据及类别顺序")
    tab = np.array([counts.iloc[i-1] if i else 0 for i in positions])
else:
    tab = counts.to_numpy()
    proportions = [1/len(tab)]*len(tab)
if len(tab) < 2:
    raise ValueError("拟合优度检验至少需要两个类别")
n = int(tab.sum())
expected = n * np.array(proportions)
chi2, effect = pearson_effect(tab, expected)
dof = len(tab)-1
p = float(stats.chi2.sf(chi2, dof))
lower, upper = effect_interval(chi2, dof, n)
print("类别按原分析顺序排列，位置 0 表示未观测的计划类别", positions)
print("观测类别顺序", list(counts.index))
print("Cohen's w", effect)
"""

_PY_INDEPENDENCE = """
tab = pd.crosstab(data[cols[0]], data[cols[1]])
if min(tab.shape) < 2:
    raise ValueError("两个变量各需至少两个有效类别")
n = int(tab.to_numpy().sum())
chi2, p, dof, expected = stats.chi2_contingency(tab, correction=True)
dim = min(tab.shape)-1
raw, effect = pearson_effect(tab, expected, dim)
lower, upper = effect_interval(raw, dof, n, dimension=dim)
print("Yates", dof==1, "Pearson X2", raw, "Cramer's V", effect)
"""

_R_GOODNESS = """
lev <- unique(data[[1]])
if (numeric_levels) {
  keys <- as.numeric(lev)
  stopifnot(all(is.finite(keys)), !anyDuplicated(keys))
  lev <- lev[order(keys)]
} else {
  lev <- sort(enc2utf8(lev), method="radix")
}
counts <- table(factor(data[[1]], levels=lev))
if (length(positions)) {
  stopifnot(length(lev)==sum(positions>0))
  tab <- c(0, as.numeric(counts))[positions+1]
} else {
  tab <- counts
}
answer <- fit_check(tab, probabilities, max_levels=Inf)
print(list(observed_levels=lev, positions=positions, cohen_w=answer$effect))
"""


def frequency_sample(output):
    fitted = output.get("result")
    table = getattr(fitted, "contingency_table", None)
    sample = listwise_settings(output.get("missing_meta"))
    if table is not None and hasattr(table, "to_numpy"):
        if getattr(fitted, "test_type", None) == "gof":
            sample["n"] = int(table["观测频数"].sum())
        elif getattr(fitted, "test_type", None) == "independence":
            sample["n"] = int(table.to_numpy().sum())
    if output.get("missing_meta"):
        sample["recorded"] = True
    return sample


def frequency_scripts(plan, output, method, file_name, dvs, ivs):
    from inspect import getsource
    from src.analysis import chi_bounds
    from src.analysis.chi_square import small_expected_mask
    from src.desk.categorical_reference import COUNT_TESTS_R

    gof = method == "chi_square_gof"
    cols = dvs[:1] if gof else (ivs + dvs)[:2]
    if (len(cols) != (1 if gof else 2) or len(set(cols)) != len(cols)
            or not all(isinstance(c, str) and c for c in cols)):
        raise ValueError("请指定拟合优度的一个分类变量，或独立性检验的两个不同分类变量。")
    settings = frequency_settings(plan, output.get("result")) if gof else {}
    sample = getattr(plan, "frequency_sample", None)
    if sample is None:
        sample = frequency_sample(output)
    py_screen, r_screen = screen_lines(sample)
    if sample.get("invalid"):
        raise ValueError("分类样本的原始缺失筛选记录无效。")
    if not sample.get("recorded") and not py_screen:
        note = "# 未记录整表预处理，仅排除所选分类变量的缺失值。请核对原分析是否另有行筛选。"
        py_screen.append(note)
        r_screen.append(note)
    props = settings.get("proportions", [])
    order = settings.get("positions", [])
    numeric = settings.get("mode") == "number"
    # Import only numeric definitions. The downloaded files do not require this project.
    py = [
        "# 使用原分析的 CSV，空字段视为缺失，保留文本类别和前导零。",
        "import pandas as pd", "from scipy import stats", getsource(chi_bounds),
        getsource(small_expected_mask), f"cols = {cols!r}",
        f"df = pd.read_csv({file_name!r}, dtype=str, keep_default_na=False, na_values=[''], encoding='utf-8-sig')",
        *py_screen,
        "data = df[cols].dropna()",
        "if data.empty: raise ValueError('没有完整的分类记录')",
    ]
    r = [
        "# 使用原分析的 CSV，空字段视为缺失。保留文本类别和前导零。",
        'if (!isTRUE(l10n_info()[["UTF-8"]]) && .Platform$OS.type=="windows") {',
        '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))',
        '}',
        "library(stats)", COUNT_TESTS_R,
        f"cols <- c({', '.join(map(r_string, cols))})",
        f'df <- read.csv({r_string(file_name)}, check.names=FALSE, colClasses="character",',
        '               fileEncoding="UTF-8-BOM", na.strings="", stringsAsFactors=FALSE)',
        "stopifnot(!anyDuplicated(names(df)), all(cols %in% names(df)))",
        *r_screen,
        "data <- na.omit(df[,cols,drop=FALSE])", "stopifnot(nrow(data)>0)",
    ]
    if "n" in sample:
        n = sample["n"]
        if type(n) is not int or n < 1:
            raise ValueError("记录的分类有效样本数无效。")
        py.append(f"if len(data) != {n}: raise ValueError('有效样本数与原分析不一致，请检查缺失值及观测类别')")
        r.append(f"stopifnot(nrow(data) == {n})")
    if gof:
        note = ("# 仅适用于原分析数据。类别按原表顺序还原，位置 0 对应未观测的计划类别。"
                if props else "# 未记录期望比例。这里按实际观测类别等比例计算，请先核对原研究方案。")
        py.insert(0, note)
        r.insert(0, note)
        py.extend([f"positions = {order!r}", f"proportions = {props!r}",
                   f"numeric = {numeric!r}", _PY_GOODNESS])
        r.extend(["positions <- c(" + ",".join(map(str, order)) + ")",
                  "probabilities <- " + ("c(" + ",".join(map(str, props)) + ")" if props else "NULL"),
                  f"numeric_levels <- {str(numeric).upper()}", _R_GOODNESS])
    else:
        py.append(_PY_INDEPENDENCE)
        r.extend(["tab <- table(data[[1]],data[[2]],dnn=cols)", "answer <- independence_check(tab)",
                  "print(c(yates=answer$yates, raw_pearson=answer$raw, cramer_V=answer$effect))"])
    py.extend(["below_5 = int(small_expected_mask(expected).sum())", "print(tab)", "print(expected)",
               "print('N', n, 'chi2', chi2, 'df', dof, 'p', p, '95% CI', lower, upper, 'below_5', below_5)"])
    r.extend(["fit <- answer$test", "print(tab)", "print(fit)", "print(fit$expected)",
              "print(c(n=answer$n,lower=answer$lower,upper=answer$upper,below_5=answer$small))"])
    return {"python": "\n".join(py), "r": "\n".join(r)}
