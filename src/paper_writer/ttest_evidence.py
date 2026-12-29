"""按检验记录生成答辩要点，不从显著性或缺省值推测研究设计。"""
import numpy as np

from src.analysis.group_sample import group_interval
from .qa_fields import count as _count, get as _get, number as _number, p as _p, valid as _valid


T_TESTS = ("independent_ttest", "paired_ttest", "one_sample_ttest")


def _sample(field, paired, preprocessing):
    n, total, missing = (field(k) for k in ("n_used", "n_input", "n_missing_group"))
    if not _count(n) or n < 2 or (_count(total) and n > total):
        return "当前记录未提供有效样本量，请查清理后的检验记录。"
    unit = "个完整配对" if paired else "行"
    text = f"实际使用 {int(n)} {unit}。"
    original, after, removed = (_get(preprocessing, k) for k in ("original_n", "n_after", "rows_removed"))
    if all(_count(v) for v in (original, after, removed, total)) and (
            after == total and original - after == removed and removed > 0):
        text += f"预处理前 {int(original)} 行，其中未纳入 {int(removed)} 行。"
    if _get(preprocessing, "imputed_cols"):
        text += "预处理包含插补，需核对插补列及其对比较结果的影响。"
    if _count(total) and total > n:
        text += f"输入 {int(total)} 行，未纳入 {int(total - n)} 行"
        if _count(missing) and 0 < missing <= total - n:
            text += f"，其中缺少分组 {int(missing)} 行"
        text += "。"
    return text


def _test_summary(field):
    parts = []
    t, df = field("t_statistic"), field("df")
    if _valid(t) and _valid(df) and df > 0:
        parts.append(f"t({df:g}) = {_number(t)}")
    p = _p(field("p_value"))
    if p:
        parts.append(p)
    delta = field("mean_diff")
    if _valid(delta):
        parts.append(f"均值差 = {_number(delta)}")
    low, high, level = (field(k) for k in ("ci_lower", "ci_upper", "confidence_level"))
    if _valid(low) and _valid(high) and low <= high and _valid(level) and 0 < level < 1:
        parts.append(f"均值差的 {100 * level:.10g}% 置信区间为 {group_interval(low, high)}")
    return "，".join(parts) + "。" if parts else "没有可核对的检验数值，请先查原表。"


def _diagnostic(check):
    p, name = _p(_get(check, "p_value")), _get(check, "test_name")
    if p and isinstance(name, str) and name.strip():
        return f"{name}，{p}"
    return ""


def _independent_checks(field, assumptions):
    p = _p(_get(field("assumption_equal_var"), "p_value"))
    note = f"Levene 检验的 {p}。" if p else "Levene 检验没有可用结果。"
    welch = field("is_welch")
    if isinstance(welch, (bool, np.bool_)):
        note += "本次采用 Welch t 检验。" if welch else "本次采用等方差 t 检验。"
    else:
        note += "当前记录未注明是否采用 Welch 校正。"
    groups = _get(assumptions, "normality")
    details = []
    if isinstance(groups, dict):
        for group, check in groups.items():
            detail = _diagnostic(check)
            if detail:
                details.append(f"{group}组 {detail}")
    return note + ("分组正态性检验为" + "，".join(details) + "。" if details
                   else "当前未提供可用的分组正态性检验结果。")


def ttest_evidence(kind, output):
    result = output.get("result")

    def field(key):
        return _get(result, key, output.get(key))

    paired = kind == "paired_ttest"
    direction = field("comparison")
    evidence = {
        "sample_note": _sample(field, paired, output.get("missing_meta")),
        "test_result": _test_summary(field),
        "direction": f"相减顺序为「{direction}」。" if direction else "解读正负号前需核对相减顺序。",
    }
    effect = field("effect_size")
    name = field("effect_size_name") or ("Cohen's dz" if paired else "Cohen's d")
    evidence["effect_note"] = f"{name} = {_number(effect)}。" if _valid(effect) else "未提供有效效应量。"
    if kind == "independent_ttest":
        evidence["checks"] = _independent_checks(field, output.get("assumptions"))
    else:
        target = "差值" if paired else "测量值"
        check = _diagnostic(field("assumption_normality"))
        evidence["checks"] = (f"{target}的正态性检验为 {check}。" if check
                              else f"当前结果未提供{target}的正态性检验。")
    if kind == "one_sample_ttest":
        ref = field("test_value")
        evidence["reference"] = f"参照值为 {_number(ref)}。" if _valid(ref) else "未记录参照值。"
    return evidence
