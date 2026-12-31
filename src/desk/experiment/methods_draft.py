"""Generate traceable Chinese/APA experiment Methods drafts from design & lineage."""

from __future__ import annotations


def build_experiment_method_text(
    design: dict, lineage_chain: list[dict], run: dict
) -> str:
    """Draft Methods text strictly from saved design parameters & real cleaning counts."""
    paradigm = design.get("paradigm")
    title = design.get("title", "行为实验")
    theme_desc = "深色中性背景" if design.get("canvas_theme") == "dark" else "浅色背景"
    feedback_note = "练习阶段提供正误反馈" if design.get("practice_feedback") else "练习阶段不提供反馈"

    # Use deterministic per-block totals, not the requested fractions rounded as if realized.
    counts = {}
    if (paradigm in {"go_nogo", "flanker", "stroop", "n_back"}
            and not design.get("custom_stimuli") and "design_contract" in design):
        from collections import Counter
        from .paradigms import generate_experiment_schedule

        counts = Counter(t["condition"] for t in generate_experiment_schedule(design, 1) if not t["practice"])

    if paradigm == "stroop":
        colors = design.get("colors", [])
        color_desc = "、".join(f"{c['label']}（{c['key'].upper()} 键）" for c in colors)
        practice = design.get("practice_trials", 0)
        practice_text = f"练习 {practice} 个试次（{feedback_note}）。" if practice else "未设置练习试次。"
        custom = design.get("custom_stimuli") or []
        if custom:
            conditions = "、".join(dict.fromkeys(item["condition"] for item in custom))
            variant = f"自定义刺激 Stroop 范式，词表含 {len(custom)} 条刺激，条件为{conditions}"
            sampling = (
                "各区组按试次数整轮使用词表，余下的试次从词表中随机不放回抽取，随后在区组内随机排列。"
                "各条件试次数取决于词表构成及抽样结果。"
            )
            if any(item.get("color_hex") or item.get("correct_key") for item in custom):
                sampling += "词表中单独指定的颜色或正确按键优先。"
        else:
            variant = "单因素被试内色词 Stroop 范式"
            sampling = (
                f"区组内随机排列，按各区组试次数的 {design.get('congruent_ratio', 0.5):.2%} "
                "四舍五入确定一致试次数，其余为不一致试次。"
            )
            if design.get("spec_version", 1) >= 2 and counts:
                sampling = (
                    f"区组内随机排列，按预设比例四舍五入并保留两类试次。正式阶段一致 {counts['一致']} 次，"
                    f"不一致 {counts['不一致']} 次。"
                )
            if design.get("no_immediate_repeat") and len(colors) >= 3:
                sampling += "程序在区组内尝试减少相邻试次的字义或墨色重复。"
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用{variant}，基于本地离线 jsPsych 8 程序施测。"
            f"刺激在{theme_desc}中央呈现，默认颜色与按键映射为{color_desc}。"
            f"{practice_text}正式阶段共 {design.get('formal_trials', 0)} 个试次，分为 {design.get('blocks', 1)} 个区组。"
            f"{sampling}"
            f"每个试次依次呈现注视点 {design.get('fixation_ms', 500)} ms、目标刺激（最长反应时限 {design.get('timeout_ms', 2000)} ms），"
            f"试次间隔为 {design.get('iti_min_ms', 500)}–{design.get('iti_max_ms', 800)} ms。"
        )
    elif paradigm == "flanker":
        neutral_note = "（含中性条件）" if design.get("include_neutral") else "（一致与不一致两条件）"
        if counts:
            neutral_note = "（" + "、".join(f"{k} {counts[k]} 次" for k in ("一致", "不一致", "中性") if counts[k]) + "）"
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用经典箭头 Flanker 侧翼冲突范式{neutral_note}，基于本地离线 jsPsych 8 程序在{theme_desc}施测。"
            f"向左按 {str(design.get('left_key', 'f')).upper()} 键，向右按 {str(design.get('right_key', 'j')).upper()} 键。"
            f"练习 {design.get('practice_trials', 0)} 试次（{feedback_note}），正式 {design.get('formal_trials', 0)} 试次（{design.get('blocks', 2)} 个区组），"
            f"注视点 {design.get('fixation_ms', 500)} ms，最长反应时限 {design.get('timeout_ms', 2000)} ms。"
        )
    elif paradigm == "go_nogo":
        go_pct = (counts["Go"] / sum(counts.values()) if counts else float(design.get("go_ratio", 0.75))) * 100
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用 Go/No-Go 反应抑制范式，基于本地离线 jsPsych 8 程序施测。"
            f"Go 刺激「{design.get('go_stimulus', '●')}」（占比约 {go_pct:g}%）需尽快按 {str(design.get('go_key', 'j')).upper()} 键；"
            f"No-Go 刺激「{design.get('nogo_stimulus', '▲')}」（占比约 {100 - go_pct:g}%）需抑制按键。"
            f"练习 {design.get('practice_trials', 0)} 试次，正式 {design.get('formal_trials', 0)} 试次（{design.get('blocks', 2)} 区组），"
            f"最长反应时限 {design.get('timeout_ms', 2000)} ms。"
        )
    elif paradigm == "n_back":
        count_note = (f"正式阶段目标 {counts['目标']} 次、非目标 {counts['非目标']} 次。" if counts else "")
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用 {design.get('n_level', 2)}-back 工作记忆刷新范式，基于本地离线 jsPsych 8 程序施测。"
            f"设计设定的刺激呈现上限为 {min(design.get('stimulus_ms', 500), design.get('timeout_ms', 2000))} ms，"
            f"每区组前 {design.get('n_level', 2)} 次按非目标计分，后续试次的预设目标比例为 {design.get('target_ratio', 0.3):.1%}。"
            f"{count_note}目标按 {str(design.get('target_key', 'j')).upper()} 键，"
            + (f"非目标按 {design['nontarget_key'].upper()} 键。" if design.get('nontarget_key') else "非目标不按键。")
            + f"练习 {design.get('practice_trials', 0)} 试次，正式 {design.get('formal_trials', 0)} 试次（{design.get('blocks', 2)} 区组），"
            f"最长反应时限 {design.get('timeout_ms', 2000)} ms。"
        )
    elif paradigm == "recognition":
        old_count = (sum(x.get("item_type") == "old" for x in design["custom_stimuli"])
                     if design.get("custom_stimuli") else design.get("practice_trials", 12))
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用学习-再认两阶段记忆范式，基于本地离线 jsPsych 8 程序施测。"
            f"学习阶段呈现 {old_count} 个旧词（每词 {design.get('study_duration_ms', 1200)} ms），"
            f"测验阶段混合呈现 {design.get('formal_trials', 24)} 个新旧词，旧词按 {str(design.get('old_key', 'f')).upper()} 键、新词按 {str(design.get('new_key', 'j')).upper()} 键。"
        )
    elif paradigm == "custom_blocks":
        n_stages = len(design.get("stages") or [])
        header = (
            f"实验设计与程序（{title}）："
            f"本研究采用自定义阶段编排行为实验（共 {n_stages} 个顺序阶段），基于本地离线 jsPsych 8 程序施测。"
        )
    else:
        return ""

    parts = [header]
    metrics_step = None
    for item in reversed(lineage_chain):
        rules = item.get("rules") or {}
        if "trial_metrics" in rules:
            metrics_step = (item, rules["trial_metrics"])
            break

    if metrics_step is not None:
        item, tm = metrics_step
        details = item.get("trial_metrics_summary") or {}
        # The submitted rule may omit defaults or request an unavailable metric.
        # New records retain what ran. Older records have only the submitted rule.
        applied = details.get("applied") or {}
        tm = {**tm, **applied}
        prep_bits = []
        if details.get("collected_participants") is not None:
            people = f"{details['collected_participants']} 个独立编号"
            if "collected_receipts" in details:
                people = f"共回收 {details['collected_receipts']} 份作答，" + people
            if tm.get("status_recorded") and "included_participants" in details:
                people += f"，至少完成一次 {details['completed_participants']} 人"
                if "interrupted_receipts" in details:
                    people += f"，中断 {details['interrupted_receipts']} 份"
            prep_bits.append(people)
        if tm.get("completed_only"):
            prep_bits.append("仅纳入完整作答记录")
        if details.get("repeated_participants"):
            action = "按编号合并试次" if tm.get("repeat_policy") == "pool" else "排除这些编号"
            prep_bits.append(f"{details['repeated_participants']} 个编号有多份可纳入作答，{action}")
        if "included_participants" in details:
            prep_bits.append(f"试次汇总最终纳入 {details['included_participants']} 人")
        if tm.get("excluded_study") or (
            paradigm == "recognition" and tm.get("exclude_practice") and design.get("practice_trials")
        ):
            prep_bits.append("排除学习阶段试次")
        elif tm.get("exclude_practice") and design.get("practice_trials"):
            prep_bits.append("排除练习试次")
        if tm.get("require_correct_for_rt"):
            prep_bits.append("反应时分析仅保留正确且未超时的有效反应"
                             if tm.get("exclude_timeouts", True) else "反应时分析仅保留正确反应")
        elif tm.get("exclude_timeouts"):
            prep_bits.append("反应时分析排除超时试次")
        if tm.get("observed_response"):
            prep_bits.append("未按键的试次不计算反应时")
        if tm.get("min_rt") is not None and tm.get("max_rt") is not None:
            prep_bits.append(
                f"反应时保留范围为 {tm['min_rt']:g}–{tm['max_rt']:g} {tm.get('unit', 'ms')}"
            )
        trim = tm.get("trim", "none")
        if trim in {"sd", "mad"}:
            group = "被试×条件" if tm.get("condition") else "被试"
            spread = "1.4826 × MAD" if trim == "mad" else "样本标准差"
            prep_bits.append(f"按{group}分组，组内至少 3 次有效反应时按 ±{float(tm.get('threshold', 3)):g} × {spread} 截尾")
        for field, reason in (("timeout", "超时"), ("incorrect", "错误"), ("no_response", "未按键")):
            count = details.get(f"rt_excluded_{field}")
            if count:
                prep_bits.append(f"反应时分析剔除{reason}试次 {count} 条")
        if details.get("rt_excluded_range"):
            prep_bits.append(f"剔除超范围反应时 {details['rt_excluded_range']} 条")
        if details.get("rt_excluded_trimmed"):
            prep_bits.append(f"截尾剔除极端值 {details['rt_excluded_trimmed']} 条")
        if details.get("formal_trials_total") is not None and details.get("rt_retained_trials") is not None:
            prep_bits.append(f"纳入统计 {details['formal_trials_total']} 个试次，其中有效反应时 {details['rt_retained_trials']} 个")
        for diff in applied.get("differences", []):
            prep_bits.append(f"{diff['name']} = {diff['left']} − {diff['right']}")
        if "sdt" in (tm.get("metrics") or []):
            if paradigm == "recognition" or (paradigm == "n_back" and design.get("nontarget_key")):
                prep_bits.append("双键任务的超时记入遗漏和错误，不纳入信号检测的四类判断")
            elif paradigm in {"go_nogo", "n_back"}:
                prep_bits.append("未按键在目标试次计作漏报，在抑制试次计作正确拒绝")
            prep_bits.append(
                "逐被试击中率和虚报率采用 Hautus (1995) 对数线性校正（分子加 0.5、分母加 1），据此计算 d′ 和判断标准 c"
            )
            if applied:
                missing = "缺少目标或非目标有效判断" + ("或全程未按键" if tm.get("observed_response") else "")
                prep_bits.append(f"{missing}时 d′ 和 c 留空")
        rates = [label for key, label in (("accuracy", "正确率"), ("omission_rate", "遗漏率"))
                 if key in (tm.get("metrics") or [])]
        if rates:
            unit = "各被试各条件" if tm.get("condition") else "各被试"
            prep_bits.append("与".join(rates) + f"以{unit}纳入统计的全部试次为分母计算")
        parts.append("数据预处理与排除：" + "；".join(prep_bits) + "。")

    parts.append("被试招募渠道、人口学特征、知情同意及伦理审批编号需由研究者补充：[待研究者补充]。")
    return "\n".join(parts)
