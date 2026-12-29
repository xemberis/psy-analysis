"""信度答辩用实际估计值及其区间。旧结果不补写未知的方法或置信水平。"""
from src.analysis.reliability import retest_text
from src.analysis.reliability_bands import alpha_grade
from src.analysis.thresholds import SPLIT_HALF
from .qa_fields import count, get, valid

RELIABILITY_TESTS = ("cronbach_alpha", "split_half")


def _metric(result, method):
    # ReliabilityResult.alpha 也保存其他方法的主指标，先核对方法。
    value = get(result, "raw_estimate")
    if value is None:
        value = get(result, "estimate")
    if value is None:
        value = get(result, "alpha")
    if value is None and method == "cronbach_alpha":
        value = get(result, "cronbach_alpha")
        label = str(get(result, "effect_size_name", "")).casefold()
        if value is None and "cronbach" in label and ("α" in label or "alpha" in label):
            value = get(result, "effect_size")
    return value if valid(value) and value <= 1 else None


def _interval(result, value):
    level = get(result, "confidence_level")
    lo, hi = get(result, "ci_lower"), get(result, "ci_upper")
    if not (value is not None and all(valid(v) for v in (lo, hi, level))
            and 0 < level < 1 and lo <= hi <= 1):
        return "未记录可核实的置信区间。"
    name = str(get(result, "ci_method") or "").strip()
    return (f"{name + ' ' if name else ''}{100*level:g}% 置信区间为 "
            f"[{retest_text(lo, 4)}, {retest_text(hi, 4)}]。")


def reliability_evidence(method, result):
    if get(result, "test_type") not in (None, "", method):
        result = None
    n, k = get(result, "n_cases"), get(result, "n_items")
    sample = f"实际入模 N = {int(n)}" if count(n) and n else "未记录有效样本数"
    sample += f"，共 {int(k)} 个题项。" if count(k) and k else "，未记录题项数。"
    value = _metric(result, method)
    interval = _interval(result, value)
    if method == "cronbach_alpha":
        note = "未记录可核实的 α 系数。"
        if value is not None:
            grade = alpha_grade(value)
            note = f"α = {retest_text(value, 4)}，按本工具的内部一致性分档为{grade}。"
            if value < 0:
                note += "系数为负，先检查反向计分及题项间的相关。"
        return {"alpha_evidence": sample + note + interval}

    raw = get(result, "split_half_r")
    halves = "未记录两半总分的相关。"
    if valid(raw) and -1 <= raw <= 1:
        halves = f"两半总分相关 r = {retest_text(raw, 4)}。"
    if count(k) and k >= 4 and get(result, "test_type") == "split_half":
        halves += f"按所选题项的顺序奇偶分半，分别为 {(int(k)+1)//2} 题和 {int(k)//2} 题。"
        if k % 2:
            halves += "两半题数不同，等长校正只作近似。"
    corrected = "未记录可核实的校正系数。"
    if value is not None:
        comparison = "达到" if value >= SPLIT_HALF.good else "未达到"
        corrected = (f"Spearman-Brown = {retest_text(value, 4)}，"
                     f"{comparison}本工具的参考线 {SPLIT_HALF.good:.2f}。")
        if value < 0:
            corrected += "应核对反向计分及两半内容的可比性。"
    return {"half_sample": sample + halves, "corrected_note": corrected + interval}
