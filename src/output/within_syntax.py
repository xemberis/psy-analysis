"""Independent Python and R downloads for wide repeated-measures designs."""

from .wave_sample import wave_lines
from .contrast_settings import contrast_settings, r_string
from .within_reference import WITHIN_PYTHON, WITHIN_R


def within_scripts(plan, file_name, output=None):
    config = contrast_settings(plan, (output or {}).get("result"))
    columns = list(getattr(plan, "dependent_vars", None) or [])
    names = "c(" + ", ".join(map(r_string, columns)) + ")"
    bounds = config.get("item_ranges", {})
    r_bounds = "list(" + ", ".join(
        f"{r_string(name)}=c({low!r}, {high!r})" for name, (low, high) in bounds.items()
    ) + ")"
    level, policy = config["confidence_level"], config["missing_strategy"]
    repeats, seed = config["n_bootstrap"], config["bootstrap_seed"]
    py_read, r_read, policy, _, _, py_after, r_after = wave_lines(
        plan, output, file_name, columns, policy)
    header = ("# 每行一名被试，测量列按原分析顺序排列。请核对 CSV 的列类型和缺失标记。\n"
              "# 报告 report_df1、report_df2 和 report_p。adjusted=1 时已用 Greenhouse-Geisser 校正。\n"
              "# 三个及以上条件且 W 不可估计时也采用 GG。原始 p 仅供对照。\n"
              "# eta_g 采用整行重抽的百分位区间，valid 是有效重抽次数，0 次表示不提供区间。\n")
    python = [header, WITHIN_PYTHON,
              *py_read,
              f"answer = repeated_analysis(data, {columns!r}, level={level!r}, repeats={repeats!r},",
              f"                           seed={seed!r}, policy={policy!r}, bounds={bounds!r})",
              *py_after,
              "print(answer.to_string(index=False, float_format=lambda v: f'{v:.10g}'))"]
    r = [header, WITHIN_R,
         *r_read,
         f"answer <- within_model(data, {names}, level={level!r}, draws={repeats!r},",
         f"                       seed={seed!r}, policy={r_string(policy)}, bounds={r_bounds})",
         *r_after,
         "print(answer, digits=10, row.names=FALSE)"]
    return {"python": "\n".join(python), "r": "\n".join(r)}
