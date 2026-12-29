"""Generate stand-alone two-factor models with the fitted preprocessing settings."""

from .between_sample import between_lines
from .contrast_settings import contrast_settings, r_string
from .factorial_reference import FACTORIAL_PYTHON, FACTORIAL_R


def factorial_scripts(plan, file_name, output=None):
    settings = contrast_settings(plan, (output or {}).get("result"))
    y = (getattr(plan, "dependent_vars", None) or ["Y"])[0]
    factors = list(getattr(plan, "independent_vars", None) or [])
    a = factors[0] if factors else "A"
    b = factors[1] if len(factors) > 1 else "B"
    bounds = settings.get("item_ranges", {}).get(y)
    r_bounds = "NULL" if bounds is None else f"c({bounds[0]!r}, {bounds[1]!r})"
    level, policy = settings["confidence_level"], settings["missing_strategy"]
    py_read, r_read, policy, py_opts, r_opts = between_lines(
        plan, output, file_name, y, [a, b], policy)
    header = ("# 使用分析时的原始 CSV。请先核对列名、列类型和缺失标记。\n"
              "# 两个固定因素的完整析因设计。Type III 主效应对另一因素各水平等权平均。\n"
              "# ηp² 区间用非中心 F 反演，采用 λ/(λ+N) 换算。空区间表示无法估计。\n"
              "# 交互作用 p < .05 时，在 B 的各水平内进行 A 的 Welch 两两比较与 Holm 校正。\n"
              "# 方差不可估计的比较会跳过。first 减 second 为均值差的方向。\n")
    py = [header, FACTORIAL_PYTHON,
          *py_read,
          f"answer, pairs = two_factor(data, {y!r}, {a!r}, {b!r},",
          f"                           level={level!r}, policy={policy!r}, bounds={bounds!r}{py_opts})",
          "print(answer.to_string(index=False, float_format=lambda x: f'{x:.10g}'))",
          "if not pairs.empty: print(pairs.to_string(index=False, float_format=lambda x: f'{x:.10g}'))"]
    r = [header, FACTORIAL_R,
         *r_read,
         f"res <- two_factor(data, {r_string(y)}, {r_string(a)}, {r_string(b)},",
         f"                  level={level!r}, policy={r_string(policy)}, bounds={r_bounds}{r_opts})",
         "answer <- res$result", "pairs <- res$pairs",
         "print(answer, digits=10, row.names=FALSE)",
         "if(nrow(pairs)) print(pairs, digits=10, row.names=FALSE)",
         '# 可选 Word 表格。控制台结果不依赖此包。',
         'if(requireNamespace("flextable",quietly=TRUE)) {',
         '  tabs <- list(ANOVA=flextable::flextable(answer))',
         '  if(nrow(pairs)) tabs$Comparisons <- flextable::flextable(pairs)',
         '  flextable::save_as_docx(values=tabs,path="Table_TwoWay_ANOVA.docx")',
         '}']
    return {"python": "\n".join(py), "r": "\n".join(r)}
