"""Stand-alone scripts for mixed designs."""

from .wave_sample import wave_lines
from .contrast_settings import contrast_settings, r_string
from .mixed_reference import MIXED_PYTHON, MIXED_R


def mixed_scripts(plan, file_name, output=None):
    config = contrast_settings(plan, (output or {}).get("result"))
    columns = list(getattr(plan, "dependent_vars", None) or [])
    factors = list(getattr(plan, "independent_vars", None) or [])
    group = factors[0] if factors else "group"
    wave = factors[1] if len(factors) > 1 else None
    subject = config["grouping_var"]
    names = "c(" + ", ".join(map(r_string, columns)) + ")"
    bounds = config.get("item_ranges", {})
    r_bounds = "list(" + ", ".join(
        f"{r_string(name)}=c({low!r}, {high!r})" for name, (low, high) in bounds.items()
    ) + ")"
    r_wave = "NULL" if wave is None else r_string(wave)
    r_id = "NULL" if subject is None else r_string(subject)
    level, policy = config["confidence_level"], config["missing_strategy"]
    repeats, seed = config["n_bootstrap"], config["bootstrap_seed"]
    py_read, r_read, policy, py_opt, r_opt, py_after, r_after = wave_lines(
        plan, output, file_name, columns, policy, [v for v in (group, wave, subject) if v is not None])
    header = ("# 一个组间因素和一个组内因素，Type II 平方和。核对 CSV 列类型与缺失标记。\n"
              "# adjusted=1 时采用 GG 校正。请报告 report_df1、report_df2 和 report_p。\n"
              "# 偏 η² 的百分位区间按组分层、以被试为单位重抽，各组人数不变。\n"
              "# 交互作用报告 p < .05 时，按时点做组间 Welch 比较，Bonferroni 校正覆盖全部计划比较。\n"
              "# first、second 和 wave 为从 1 开始的序号，差值方向为 first 减 second。\n")
    py = [header, MIXED_PYTHON,
          *py_read,
          f"answer, pairs, groups, waves = fitted_mixed(data, {columns!r}, {group!r}, {wave!r}, {subject!r},",
          f"                  level={level!r}, repeats={repeats!r}, seed={seed!r}, policy={policy!r}, bounds={bounds!r}{py_opt})",
          *py_after,
          "print('groups',groups,'waves',waves)",
          "print(answer.to_string(index=False, float_format=lambda v: f'{v:.10g}'))",
          "if not pairs.empty: print(pairs.to_string(index=False, float_format=lambda v: f'{v:.10g}'))"]
    r = [header, MIXED_R,
         *r_read,
         f"model <- mixed_model(data, {names}, {r_string(group)}, {r_wave}, {r_id},",
         f"           level={level!r}, draws={repeats!r}, seed={seed!r}, policy={r_string(policy)}, bounds={r_bounds}{r_opt})",
         "answer <- model$result", "pairs <- model$pairs",
         *r_after, "print(model$groups)", "print(model$waves)",
         "print(answer, digits=10, row.names=FALSE)",
         "if(nrow(pairs)) print(pairs, digits=10, row.names=FALSE)"]
    return {"python": "\n".join(py), "r": "\n".join(r)}
