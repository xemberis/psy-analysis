"""Assemble one-way ANOVA scripts without requiring an application install."""

from .between_sample import between_lines
from .contrast_settings import contrast_settings, r_string
from .oneway_reference import ONEWAY_PYTHON, ONEWAY_R


def oneway_scripts(plan, method, file_name, output=None):
    settings = contrast_settings(plan, (output or {}).get("result"))
    measure = (getattr(plan, "dependent_vars", None) or ["Y"])[0]
    group = (getattr(plan, "independent_vars", None) or [getattr(plan, "grouping_var", None) or "Group"])[0]
    welch = method == "welch_anova"
    bounds = settings.get("item_ranges", {}).get(measure)
    r_bounds = "NULL" if bounds is None else f"c({bounds[0]!r}, {bounds[1]!r})"
    level, policy = settings["confidence_level"], settings["missing_strategy"]
    py_read, r_read, policy, py_opts, r_opts = between_lines(
        plan, output, file_name, measure, [group], policy)
    header = ("# 使用分析时的原始 CSV。请先核对列名、列类型和缺失标记。\n"
              "# 总体 p < .05 且至少三组时才进行事后比较。SE 为两组均值差的标准误。\n"
              "# Welch 使用 Games-Howell 并报告未加权 η²，不给出普通 F 的 η² 区间。\n"
              "# 普通单因素方差分析使用 Tukey HSD，组大小不同采用 Tukey-Kramer。\n")
    py = [header, ONEWAY_PYTHON,
          *py_read,
          f"answer, post_hoc = one_factor(data, {measure!r}, {group!r}, welch={welch!r},",
          f"                              level={level!r}, policy={policy!r}, bounds={bounds!r}{py_opts})",
          "print(pd.Series(answer).to_string())",
          "if not post_hoc.empty: print(post_hoc.to_string(index=False))"]
    r = [header, ONEWAY_R,
         *r_read,
         f"res <- one_factor(data, {r_string(measure)}, {r_string(group)}, welch={str(welch).upper()},",
         f"                  level={level!r}, policy={r_string(policy)}, bounds={r_bounds}{r_opts})",
         "answer <- res$result", "post_hoc <- res$post_hoc",
         "print(answer, digits=10, row.names=FALSE)",
         "if(nrow(post_hoc)) print(post_hoc, digits=10, row.names=FALSE)",
         '# 可选 Word 表格。控制台结果不依赖此包。',
         'if(requireNamespace("flextable",quietly=TRUE)) {',
         '  tab <- data.frame(metric=names(answer),value=vapply(answer,as.character,character(1)))',
         '  tabs <- list(ANOVA=flextable::flextable(tab))',
         '  if(nrow(post_hoc)) tabs$Comparisons <- flextable::flextable(post_hoc)',
         '  flextable::save_as_docx(values=tabs,path="Table_ANOVA.docx")',
         '}']
    return {"python": "\n".join(py), "r": "\n".join(r)}
