"""Generate traceable Chinese/APA experiment Methods drafts from design & lineage."""

from __future__ import annotations


def build_experiment_method_text(
    design: dict, lineage_chain: list[dict], run: dict
) -> str:
    """Draft Methods text strictly from saved design parameters & real cleaning counts."""
    if design.get("paradigm") != "stroop":
        return ""
    colors = design.get("colors", [])
    color_desc = "、".join(f"{c['label']}（{c['key'].upper()} 键）" for c in colors)
    theme_desc = "深色中性背景" if design.get("canvas_theme") == "dark" else "浅色背景"
    repeat_note = (
        "，且约束相邻试次不出现相同字义或相同墨水颜色"
        if design.get("no_immediate_repeat")
        else ""
    )
    feedback_note = "练习阶段提供正误反馈" if design.get("practice_feedback") else "练习阶段不提供反馈"
    ratio_pct = round(float(design.get("congruent_ratio", 0.5)) * 100)

    parts = [
        f"实验设计与程序（{design.get('title', 'Stroop 实验')}）："
        f"本研究采用单因素被试内色词 Stroop 范式，基于本地离线 jsPsych 8 程序施测。"
        f"刺激在{theme_desc}中央呈现，包含 {len(colors)} 种颜色与按键映射：{color_desc}。"
        f"实验分为练习阶段（{design.get('practice_trials', 0)} 个试次，{feedback_note}）"
        f"与正式阶段（{design.get('formal_trials', 0)} 个试次，均分为 {design.get('blocks', 1)} 个区组，区组间提供休息）。"
        f"正式试次按区组内随机方式呈现，一致与不一致试次比例约为 {ratio_pct}%∶{100 - ratio_pct}%{repeat_note}。"
        f"每个试次依次呈现注视点 {design.get('fixation_ms', 500)} ms、目标刺激（最长反应时限 {design.get('timeout_ms', 2000)} ms），"
        f"试次间隔为 {design.get('iti_min_ms', 500)}–{design.get('iti_max_ms', 800)} ms。"
    ]

    metrics_step = None
    for item in lineage_chain:
        rules = item.get("rules") or {}
        if "trial_metrics" in rules:
            metrics_step = (item, rules["trial_metrics"])
            break

    if metrics_step is not None:
        item, tm = metrics_step
        details = item.get("trial_metrics_summary") or {}
        prep_bits = []
        if details.get("collected_participants") is not None:
            prep_bits.append(
                f"共回收 {details['collected_participants']} 份作答"
                f"（完成 {details.get('completed_participants', 0)} 人，"
                f"中断 {details.get('interrupted_participants', 0)} 人）"
            )
        if tm.get("completed_only"):
            prep_bits.append("仅纳入完整作答记录")
        if tm.get("exclude_practice"):
            prep_bits.append("剔除练习试次")
        if tm.get("require_correct_for_rt"):
            prep_bits.append("反应时分析仅保留正确且未超时的正式试次")
        if tm.get("min_rt") is not None and tm.get("max_rt") is not None:
            prep_bits.append(
                f"反应时保留范围为 {tm['min_rt']:g}–{tm['max_rt']:g} {tm.get('unit', 'ms')}"
            )
        trim = tm.get("trim", "none")
        if trim in {"sd", "mad"}:
            prep_bits.append(
                f"按被试×条件采用 ±{tm.get('threshold', 3):g} {trim.upper()} 截尾"
            )
        if details.get("rt_excluded_incorrect"):
            prep_bits.append(f"反应时分析剔除错误/超时试次 {details['rt_excluded_incorrect']} 条")
        if details.get("rt_excluded_range"):
            prep_bits.append(f"剔除超范围反应时 {details['rt_excluded_range']} 条")
        if details.get("rt_excluded_trimmed"):
            prep_bits.append(f"截尾剔除极端值 {details['rt_excluded_trimmed']} 条")
        prep_bits.append("正确率与遗漏率以全部有效正式试次为分母计算")
        parts.append("数据预处理与排除：" + "；".join(prep_bits) + "。")

    parts.append("被试招募渠道、人口学特征、知情同意及伦理审批编号需由研究者补充：[待研究者补充]。")
    return "\n".join(parts)
