"""Use fitted interactions and the actual conditional probes for defense answers."""
from src.analysis.group_sample import group_interval, group_number
from src.analysis.moderation import interaction_alpha, interaction_p_text
from .qa_fields import count, get, p, rows, valid


def _names(plan, key):
    values = get(plan, key)
    if isinstance(values, (list, tuple)) and all(isinstance(v, str) and v for v in values):
        return values
    return []


def _interval(interval, level):
    if not (isinstance(interval, (list, tuple)) and len(interval) == 2
            and all(valid(v) for v in interval) and interval[0] <= interval[1]):
        return ""
    return f"，{100*level:g}% CI {group_interval(*interval)}"


def _interaction(result, level):
    b, prob = get(result, "interaction_b"), get(result, "interaction_p")
    if not valid(b) or not p(prob) or level is None:
        return "未提供完整的交互项系数、检验概率和置信水平，无法判定调节效应。"
    alpha = interaction_alpha(level)
    verdict = "显著" if prob < alpha else "未达显著"
    text = (f"按 {100*level:g}% 置信水平（α = {alpha:g}），交互项{verdict}，"
            f"b = {group_number(b, 4)}，{interaction_p_text(prob, level)}"
            + _interval(get(result, "interaction_ci"), level))
    change = get(result, "r2_change")
    if valid(change) and 0 <= change <= 1:
        text += f"，加入交互项后 ΔR² = {group_number(change, 4)}"
    return text + "。"


def _slopes(result, w, level, n):
    probes = rows(get(result, "simple_slopes"))
    if not probes or not w or level is None:
        return "未提供可核对的简单斜率和水平记录。"
    parts = []
    for row in probes:
        label, value = row.get(f"{w}的水平"), row.get(f"{w}实际值")
        slope, prob = row.get("简单斜率"), row.get("p")
        if not (isinstance(label, str) and label and valid(value) and valid(slope) and p(prob)
                and row.get("置信水平", f"{100*level:g}%") == f"{100*level:g}%"):
            continue
        parts.append(f"{label}（{w} = {value:.6g}）斜率 = {group_number(slope, 4)}，"
                     + interaction_p_text(prob, level)
                     + _interval([row.get("CI下限"), row.get("CI上限")], level))
    frame = get(result, "simple_slopes")
    binary = getattr(frame, "attrs", {}).get("binary")
    lead = "二分类调节变量按实际两组报告。" if binary is True else ""
    expected = len(probes) if binary is None else (2 if binary else 3)
    if len(parts) != len(probes) or len(parts) != expected:
        lead += "水平记录不完整，请核对斜率表。"
    if parts:
        lead += "逐点估计如下。" + "。".join(parts) + "。"
    region = get(result, "jn_result")
    num, den = get(region, "n_significant"), get(region, "n")
    if (binary is not True and count(num) and count(den) and den == n and 0 <= num <= den
            and get(region, "confidence_level") == level):
        lead += (f"在样本观测到的调节变量取值中，按行计有 {int(num)}/{int(den)} "
                 "处的斜率逐点置信区间排除零。该比例不代表交互项的显著性。")
    return lead


def moderation_evidence(plan, result):
    predictors = _names(plan, "independent_vars")
    outcomes = _names(plan, "dependent_vars")
    controls = _names(plan, "covariates")
    w = get(result, "moderator_name")
    if not isinstance(w, str) or not w:
        w = predictors[1] if len(predictors) > 1 else ""
    model = "检验预测变量与结果变量的关系是否随调节变量而改变。"
    if predictors and outcomes and w:
        model = f"检验「{predictors[0]}」与「{outcomes[0]}」的关系是否随「{w}」而改变。"
        if controls:
            model += "模型纳入的控制变量为" + "、".join(controls) + "。"
    ns = [r.get("值") for r in rows(get(result, "model_summary")) if r.get("指标") == "有效样本 N"]
    n = ns[0] if len(ns) == 1 and count(ns[0]) and ns[0] > 0 else None
    sample = f"模型实际纳入 N = {int(n)}。" if n else "未提供可核对的有效样本量。"
    level = get(result, "confidence_level")
    if not valid(level) or not 0 < level < 1:
        level = None
    return dict(moderation_model=model, moderation_n=sample,
                moderation_test=_interaction(result, level), moderation_slopes=_slopes(result, w, level, n))
