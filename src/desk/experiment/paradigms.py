"""Declarative schedule generators, checkers & synthetic dry-runs for all jsPsych 8 paradigms."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone

from .stroop import (
    CANVAS_HEX,
    check_stroop_design,
    contrast_ratio,
    generate_stroop_schedule,
    generate_synthetic_stroop_receipts,
    mulberry32,
)

DEFAULT_RECOGNITION_WORDS = [
    {"id": "rec_01", "word": "山峰", "item_type": "old", "condition": "中性"},
    {"id": "rec_02", "word": "书桌", "item_type": "old", "condition": "中性"},
    {"id": "rec_03", "word": "晨雾", "item_type": "old", "condition": "中性"},
    {"id": "rec_04", "word": "钟表", "item_type": "old", "condition": "中性"},
    {"id": "rec_05", "word": "河流", "item_type": "old", "condition": "中性"},
    {"id": "rec_06", "word": "窗户", "item_type": "old", "condition": "中性"},
    {"id": "rec_07", "word": "雨伞", "item_type": "old", "condition": "中性"},
    {"id": "rec_08", "word": "街道", "item_type": "old", "condition": "中性"},
    {"id": "rec_09", "word": "森林", "item_type": "old", "condition": "中性"},
    {"id": "rec_10", "word": "灯塔", "item_type": "old", "condition": "中性"},
    {"id": "rec_11", "word": "火车", "item_type": "old", "condition": "中性"},
    {"id": "rec_12", "word": "茶杯", "item_type": "old", "condition": "中性"},
    {"id": "rec_13", "word": "桥梁", "item_type": "new", "condition": "中性"},
    {"id": "rec_14", "word": "信封", "item_type": "new", "condition": "中性"},
    {"id": "rec_15", "word": "海浪", "item_type": "new", "condition": "中性"},
    {"id": "rec_16", "word": "铅笔", "item_type": "new", "condition": "中性"},
    {"id": "rec_17", "word": "云朵", "item_type": "new", "condition": "中性"},
    {"id": "rec_18", "word": "钥匙", "item_type": "new", "condition": "中性"},
    {"id": "rec_19", "word": "花园", "item_type": "new", "condition": "中性"},
    {"id": "rec_20", "word": "台阶", "item_type": "new", "condition": "中性"},
    {"id": "rec_21", "word": "微风", "item_type": "new", "condition": "中性"},
    {"id": "rec_22", "word": "地图", "item_type": "new", "condition": "中性"},
    {"id": "rec_23", "word": "月光", "item_type": "new", "condition": "中性"},
    {"id": "rec_24", "word": "背包", "item_type": "new", "condition": "中性"},
]


def _shuffle(items: list, rng) -> list:
    arr = list(items)
    for i in range(len(arr) - 1, 0, -1):
        j = int(math.floor(rng() * (i + 1)))
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def _sample_iti(design: dict, rng) -> int:
    lo, hi = design["iti_min_ms"], design["iti_max_ms"]
    span = hi - lo + 1
    return lo if span <= 1 else lo + int(math.floor(rng() * span))


def _generate_emotional_stroop(design: dict, seed: int, quick_pilot: bool) -> list[dict]:
    """Stroop variant using researcher-uploaded custom_stimuli (e.g. Emotional Stroop)."""
    rng = mulberry32(seed)
    colors = design["colors"]
    stimuli = design["custom_stimuli"]
    practice_n = min(4, design["practice_trials"]) if quick_pilot else design["practice_trials"]
    formal_n = min(8, design["formal_trials"]) if quick_pilot else design["formal_trials"]
    blocks = 1 if quick_pilot else design["blocks"]

    def build_seq(count: int, block: int, practice: bool, start_idx: int) -> list[dict]:
        full, rem = divmod(count, len(stimuli))
        picked = list(stimuli) * full + (_shuffle(stimuli, rng)[:rem] if rem else [])
        picked = _shuffle(picked, rng)
        out = []
        for offset, st in enumerate(picked):
            ink = colors[int(math.floor(rng() * len(colors)))]
            if st.get("color_hex"):
                matched = next((c for c in colors if c["hex"] == st["color_hex"]), None)
                if matched:
                    ink = matched
            correct_key = st.get("correct_key") or ink["key"]
            pad = f"{offset + 1:03d}"
            out.append(
                {
                    "trial_id": f"P{pad}" if practice else f"B{block}_T{pad}",
                    "trial_index": start_idx + offset,
                    "block": block,
                    "practice": practice,
                    "phase": "practice" if practice else "formal",
                    "stimulus_id": f"{st['id']}__c_{ink['id']}",
                    "word_id": st["id"],
                    "word_label": st["word"],
                    "display_text": st["word"],
                    "color_id": ink["id"],
                    "color_label": ink["label"],
                    "color_hex": st.get("color_hex") or ink["hex"],
                    "condition": st["condition"],
                    "congruency": st["condition"],
                    "correct_response": correct_key,
                    "iti_ms": _sample_iti(design, rng),
                }
            )
        return out

    schedule: list[dict] = []
    if practice_n > 0:
        schedule.extend(build_seq(practice_n, 0, True, len(schedule)))
    base, rem = divmod(formal_n, blocks)
    for b in range(1, blocks + 1):
        schedule.extend(build_seq(base + (1 if b <= rem else 0), b, False, len(schedule)))
    return schedule


def generate_flanker_schedule(design: dict, seed: int, *, quick_pilot: bool = False) -> list[dict]:
    rng = mulberry32(seed)
    practice_n = min(4, design["practice_trials"]) if quick_pilot else design["practice_trials"]
    formal_n = min(8, design["formal_trials"]) if quick_pilot else design["formal_trials"]
    blocks = 1 if quick_pilot else design["blocks"]
    left_key, right_key = design["left_key"], design["right_key"]
    include_neutral = bool(design.get("include_neutral", False))
    ink = "#edf2f0" if design["canvas_theme"] == "dark" else "#173b38"

    cong_pool = [
        ("flk_cl", "<<<<<", "一致", "congruent", left_key),
        ("flk_cr", ">>>>>", "一致", "congruent", right_key),
    ]
    incong_pool = [
        ("flk_il", ">><>>", "不一致", "incongruent", left_key),
        ("flk_ir", "<<><<", "不一致", "incongruent", right_key),
    ]
    neutral_pool = [
        ("flk_nl", "--<--", "中性", "neutral", left_key),
        ("flk_nr", "-->--", "中性", "neutral", right_key),
    ]

    def build_block(count: int, block: int, practice: bool, start_idx: int) -> list[dict]:
        if design.get("spec_version", 1) >= 2:
            n_neut = int(math.floor(count / 3 + 0.5)) if include_neutral and count >= 3 else 0
            directional = count - n_neut
            n_cong = int(math.floor(directional * design["congruent_ratio"] + 0.5))
            if directional >= 2:
                n_cong = max(1, min(directional - 1, n_cong))
            n_incong = directional - n_cong
        elif include_neutral:
            n_cong = int(math.floor(count / 3.0 + 0.5))
            n_incong = int(math.floor(count / 3.0 + 0.5))
            n_neut = max(0, count - n_cong - n_incong)
        else:
            n_cong = int(math.floor(count * design["congruent_ratio"] + 0.5))
            n_incong = count - n_cong
            n_neut = 0

        def pick(pool, n):
            full, rem = divmod(n, len(pool))
            return list(pool) * full + (_shuffle(pool, rng)[:rem] if rem else [])

        items = _shuffle(pick(cong_pool, n_cong) + pick(incong_pool, n_incong) + pick(neutral_pool, n_neut), rng)
        out = []
        for offset, (sid, text, cond, cong, key) in enumerate(items):
            pad = f"{offset + 1:03d}"
            out.append(
                {
                    "trial_id": f"P{pad}" if practice else f"B{block}_T{pad}",
                    "trial_index": start_idx + offset,
                    "block": block,
                    "practice": practice,
                    "phase": "practice" if practice else "formal",
                    "stimulus_id": sid,
                    "word_label": text,
                    "display_text": text,
                    "color_label": "默认",
                    "color_hex": ink,
                    "condition": cond,
                    "congruency": cong,
                    "correct_response": key,
                    "iti_ms": _sample_iti(design, rng),
                }
            )
        return out

    schedule: list[dict] = []
    if practice_n > 0:
        schedule.extend(build_block(practice_n, 0, True, len(schedule)))
    base, rem = divmod(formal_n, blocks)
    for b in range(1, blocks + 1):
        schedule.extend(build_block(base + (1 if b <= rem else 0), b, False, len(schedule)))
    return schedule


def generate_go_nogo_schedule(design: dict, seed: int, *, quick_pilot: bool = False) -> list[dict]:
    rng = mulberry32(seed)
    practice_n = min(4, design["practice_trials"]) if quick_pilot else design["practice_trials"]
    formal_n = min(8, design["formal_trials"]) if quick_pilot else design["formal_trials"]
    blocks = 1 if quick_pilot else design["blocks"]
    go_stim, nogo_stim = design["go_stimulus"], design["nogo_stimulus"]
    go_key = design["go_key"]
    go_hex = "#4cd964" if design["canvas_theme"] == "dark" else "#126e5c"
    nogo_hex = "#ff5c5c" if design["canvas_theme"] == "dark" else "#b53420"

    def build_block(count: int, block: int, practice: bool, start_idx: int) -> list[dict]:
        n_go = int(math.floor(count * design["go_ratio"] + 0.5))
        n_go = max(1, min(count - 1, n_go)) if count >= 2 else count
        n_nogo = count - n_go
        items = _shuffle(["go"] * n_go + ["nogo"] * n_nogo, rng)
        out = []
        for offset, kind in enumerate(items):
            is_go = kind == "go"
            pad = f"{offset + 1:03d}"
            out.append(
                {
                    "trial_id": f"P{pad}" if practice else f"B{block}_T{pad}",
                    "trial_index": start_idx + offset,
                    "block": block,
                    "practice": practice,
                    "phase": "practice" if practice else "formal",
                    "stimulus_id": "gng_go" if is_go else "gng_nogo",
                    "word_label": go_stim if is_go else nogo_stim,
                    "display_text": go_stim if is_go else nogo_stim,
                    "color_label": "Go" if is_go else "No-Go",
                    "color_hex": go_hex if is_go else nogo_hex,
                    "condition": "Go" if is_go else "No-Go",
                    "congruency": "target" if is_go else "nontarget",
                    "is_target": is_go,
                    "correct_response": go_key if is_go else None,
                    "iti_ms": _sample_iti(design, rng),
                }
            )
        return out

    schedule: list[dict] = []
    if practice_n > 0:
        schedule.extend(build_block(practice_n, 0, True, len(schedule)))
    base, rem = divmod(formal_n, blocks)
    for b in range(1, blocks + 1):
        schedule.extend(build_block(base + (1 if b <= rem else 0), b, False, len(schedule)))
    return schedule


def generate_nback_schedule(design: dict, seed: int, *, quick_pilot: bool = False) -> list[dict]:
    rng = mulberry32(seed)
    n_level = design["n_level"]
    letters = design["letters"]
    target_key = design["target_key"]
    nontarget_key = design.get("nontarget_key")
    practice_n = min(6, design["practice_trials"]) if quick_pilot else design["practice_trials"]
    formal_n = min(10, design["formal_trials"]) if quick_pilot else design["formal_trials"]
    blocks = 1 if quick_pilot else design["blocks"]
    ink = "#edf2f0" if design["canvas_theme"] == "dark" else "#173b38"

    def build_block(count: int, block: int, practice: bool, start_idx: int) -> list[dict]:
        eligible = max(0, count - n_level)
        n_targets = int(math.floor(eligible * design["target_ratio"] + 0.5))
        n_targets = max(0, min(eligible, n_targets))
        prefix = n_level
        if design.get("spec_version", 1) >= 2:
            prefix = min(n_level, count)
            if eligible >= 2:
                n_targets = max(1, n_targets)
        flags = [False] * prefix + _shuffle([True] * n_targets + [False] * (eligible - n_targets), rng)
        seq: list[str] = []
        out = []
        for offset, is_target in enumerate(flags):
            if is_target and offset >= n_level:
                letter = seq[offset - n_level]
            else:
                forbidden = seq[offset - n_level] if offset >= n_level else None
                choices = [ch for ch in letters if ch != forbidden] or letters
                letter = choices[int(math.floor(rng() * len(choices)))]
            seq.append(letter)
            pad = f"{offset + 1:03d}"
            out.append(
                {
                    "trial_id": f"P{pad}" if practice else f"B{block}_T{pad}",
                    "trial_index": start_idx + offset,
                    "block": block,
                    "practice": practice,
                    "phase": "practice" if practice else "formal",
                    "stimulus_id": f"nb{n_level}_{letter}_{'T' if is_target else 'N'}",
                    "word_label": letter,
                    "display_text": letter,
                    "color_label": "默认",
                    "color_hex": ink,
                    "condition": "目标" if is_target else "非目标",
                    "congruency": "target" if is_target else "nontarget",
                    "is_target": is_target,
                    "correct_response": target_key if is_target else nontarget_key,
                    "iti_ms": _sample_iti(design, rng),
                }
            )
        return out

    schedule: list[dict] = []
    if practice_n > 0:
        schedule.extend(build_block(practice_n, 0, True, len(schedule)))
    base, rem = divmod(formal_n, blocks)
    for b in range(1, blocks + 1):
        schedule.extend(build_block(base + (1 if b <= rem else 0), b, False, len(schedule)))
    return schedule


def generate_recognition_schedule(design: dict, seed: int, *, quick_pilot: bool = False) -> list[dict]:
    rng = mulberry32(seed)
    items = design.get("custom_stimuli") or DEFAULT_RECOGNITION_WORDS
    old_items = [x for x in items if x.get("item_type") == "old"]
    new_items = [x for x in items if x.get("item_type") == "new"]
    if quick_pilot:
        old_items = old_items[:4]
        new_items = new_items[:4]
    ink = "#edf2f0" if design["canvas_theme"] == "dark" else "#173b38"
    old_key, new_key = design["old_key"], design["new_key"]

    study_order = _shuffle(old_items, rng)
    test_order = _shuffle(old_items + new_items, rng)
    schedule: list[dict] = []

    for offset, item in enumerate(study_order):
        schedule.append(
            {
                "trial_id": f"S{offset + 1:03d}",
                "trial_index": len(schedule),
                "block": 0,
                "practice": True,
                "phase": "study",
                "stimulus_id": f"study_{item['id']}",
                "word_label": item["word"],
                "display_text": item["word"],
                "color_label": "学习",
                "color_hex": ink,
                "condition": item.get("condition", "学习"),
                "congruency": "study",
                "is_target": True,
                "correct_response": None,
                "iti_ms": _sample_iti(design, rng),
            }
        )
    for offset, item in enumerate(test_order):
        is_old = item.get("item_type") == "old"
        schedule.append(
            {
                "trial_id": f"T{offset + 1:03d}",
                "trial_index": len(schedule),
                "block": 1,
                "practice": False,
                "phase": "test",
                "stimulus_id": f"test_{item['id']}",
                "word_label": item["word"],
                "display_text": item["word"],
                "color_label": "旧词" if is_old else "新词",
                "color_hex": ink,
                "condition": "旧词" if is_old else "新词",
                "congruency": "target" if is_old else "nontarget",
                "is_target": is_old,
                "correct_response": old_key if is_old else new_key,
                "iti_ms": _sample_iti(design, rng),
            }
        )
    return schedule


def generate_experiment_schedule(
    design: dict, seed: int, *, quick_pilot: bool = False
) -> list[dict]:
    paradigm = design.get("paradigm", "stroop")
    if paradigm == "stroop":
        if design.get("custom_stimuli"):
            return _generate_emotional_stroop(design, seed, quick_pilot)
        return generate_stroop_schedule(design, seed, quick_pilot=quick_pilot)
    if paradigm == "flanker":
        return generate_flanker_schedule(design, seed, quick_pilot=quick_pilot)
    if paradigm == "go_nogo":
        return generate_go_nogo_schedule(design, seed, quick_pilot=quick_pilot)
    if paradigm == "n_back":
        return generate_nback_schedule(design, seed, quick_pilot=quick_pilot)
    if paradigm == "recognition":
        return generate_recognition_schedule(design, seed, quick_pilot=quick_pilot)
    if paradigm == "custom_blocks":
        from .custom_blocks import generate_custom_blocks_schedule

        return generate_custom_blocks_schedule(design, seed, quick_pilot=quick_pilot)
    raise ValueError(f"不支持的实验范式：{paradigm}")


def allowed_keys_for_design(design: dict) -> set[str]:
    paradigm = design.get("paradigm", "stroop")
    if paradigm == "stroop":
        keys = {c["key"] for c in design["colors"]}
        for st in design.get("custom_stimuli") or []:
            if st.get("correct_key"):
                keys.add(st["correct_key"])
        return keys
    if paradigm == "flanker":
        return {design["left_key"], design["right_key"]}
    if paradigm == "go_nogo":
        return {design["go_key"]}
    if paradigm == "n_back":
        keys = {design["target_key"]}
        if design.get("nontarget_key"):
            keys.add(design["nontarget_key"])
        return keys
    if paradigm == "recognition":
        return {design["old_key"], design["new_key"]}
    if paradigm == "custom_blocks":
        from .custom_blocks import allowed_keys_for_custom_blocks

        return allowed_keys_for_custom_blocks(design)
    return set()


def check_experiment_design(design: dict, seed: int = 2026) -> dict:
    paradigm = design.get("paradigm", "stroop")
    if paradigm == "stroop" and not design.get("custom_stimuli"):
        return check_stroop_design(design, seed)

    schedule = generate_experiment_schedule(design, seed)
    practice = [t for t in schedule if t["practice"]]
    formal = [t for t in schedule if not t["practice"]]
    avg_iti = (design.get("iti_min_ms", 500) + design.get("iti_max_ms", 800)) / 2.0
    avg_trial_ms = design.get("fixation_ms", 500) + min(850, design.get("timeout_ms", 2000) * 0.45) + avg_iti
    duration_ms = len(schedule) * avg_trial_ms
    if paradigm == "custom_blocks":
        duration_ms = sum(
            t["fixation_ms"] + min(850, t["timeout_ms"] * 0.45) + t["iti_ms"]
            for t in schedule
        )
    estimated_minutes = round((duration_ms + 30000) / 60000.0, 1)

    blocks = []
    block_ids = sorted({t["block"] for t in formal})
    for b in block_ids:
        bt = [t for t in formal if t["block"] == b]
        counts = Counter(t["condition"] for t in bt)
        c_n = sum(1 for t in bt if t.get("congruency") in ("congruent", "target"))
        n_neutral = counts["中性"] if paradigm == "flanker" else 0
        blocks.append(
            {
                "block": b,
                "total": len(bt),
                "congruent": c_n,
                "incongruent": len(bt) - c_n - n_neutral,
                "neutral": n_neutral,
                "condition_counts": dict(counts),
                "adjacent_repeats": sum(
                    a["word_label"] == b["word_label"] for a, b in zip(bt, bt[1:])
                ),
            }
        )

    contrast = []
    warnings = []
    if paradigm == "stroop":
        bg = CANVAS_HEX[design["canvas_theme"]]
        for c in design["colors"]:
            ratio = contrast_ratio(c["hex"], bg)
            contrast.append(
                {
                    "id": c["id"],
                    "label": c["label"],
                    "hex": c["hex"],
                    "key": c["key"].upper(),
                    "contrast_ratio": ratio,
                    "accessible": ratio >= 4.5,
                }
            )
            if ratio < 4.5:
                warnings.append(f"颜色「{c['label']}」与画布对比度 {ratio}:1 偏低（建议 ≥ 4.5:1）。")
        warnings.append(
            f"已载入 {len(design.get('custom_stimuli') or [])} 条自定义刺激词（情绪/自定义 Stroop 模式）。"
        )
    elif paradigm == "flanker" and design.get("include_neutral"):
        if design.get("spec_version", 1) >= 2:
            warnings.append("中性试次约占各区组的三分之一。一致比例仅用于其余试次，按区组取整并保留各条件。")
    elif paradigm == "go_nogo":
        go_count = sum(t["condition"] == "Go" for t in formal)
        warnings.append(f"Go 按区组取整，实占 {go_count / len(formal):.1%}。No-Go 试次不按键才算正确抑制。")
    elif paradigm == "n_back":
        warnings.append(f"每区组前 {design['n_level']} 个试次按非目标作答并计分，后续试次按目标比例取整。")
    elif paradigm == "recognition":
        warnings.append(f"包含 {len(practice)} 个学习阶段旧词与 {len(formal)} 个测验阶段新旧混合词，自动支持逐被试 d'/c 计算。")

    return {
        "paradigm": paradigm,
        "total_trials": len(schedule),
        "practice_trials": len(practice),
        "formal_trials": len(formal),
        "blocks": blocks,
        "condition_counts": dict(Counter(t["condition"] for t in formal)),
        "estimated_minutes": estimated_minutes,
        "contrast": contrast,
        "warnings": warnings,
        "sample_trials": formal[:12],
    }


def generate_synthetic_experiment_receipts(
    project_id: str,
    study_id: str,
    design: dict,
    *,
    n_participants: int = 12,
    seed: int = 2026,
) -> list[dict]:
    paradigm = design.get("paradigm", "stroop")
    if paradigm == "stroop" and not design.get("custom_stimuli"):
        return generate_synthetic_stroop_receipts(
            project_id, study_id, design, n_participants=n_participants, seed=seed
        )

    rng = mulberry32(seed)
    keys = sorted(allowed_keys_for_design(design))
    receipts = []

    def gauss_approx() -> float:
        u1 = max(1e-7, rng())
        u2 = rng()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    for idx in range(1, n_participants + 1):
        p_seed = int(math.floor(rng() * 2147483647)) + 1
        schedule = generate_experiment_schedule(design, p_seed)
        interrupted = n_participants >= 3 and idx == n_participants
        has_blur = n_participants >= 2 and idx == 2
        limit = max(1, len(schedule) // 2) if interrupted else len(schedule)
        base_rt = 480.0 + gauss_approx() * 50.0
        effect_ms = 55.0 + gauss_approx() * 15.0
        trial_records = []
        total_elapsed = 0.0

        for t in schedule[:limit]:
            timeout_ms = t.get("timeout_ms", design.get("timeout_ms", 2000))
            if t.get("phase") == "study":
                rt = float(design.get("study_duration_ms", 1200))
                response = None
            elif t["correct_response"] is None:
                # No-Go / inhibit trial: ~15% false alarm rate
                if rng() < 0.15 and keys:
                    response = keys[0]
                    rt = round(max(200.0, min(timeout_ms - 20.0, base_rt - 40 + gauss_approx() * 50)), 2)
                else:
                    response = None
                    rt = float(timeout_ms)
            else:
                is_hard = t.get("congruency") in ("incongruent", "target")
                if rng() < 0.02:
                    response = None
                    rt = float(timeout_ms)
                else:
                    mu = base_rt + (effect_ms if is_hard else 0.0)
                    rt = round(max(210.0, min(timeout_ms - 20.0, mu + gauss_approx() * 65.0)), 2)
                    err_p = 0.10 if is_hard else 0.04
                    if rng() < err_p and len(keys) > 1:
                        wrong = [k for k in keys if k != t["correct_response"]]
                        response = wrong[int(math.floor(rng() * len(wrong)))]
                    else:
                        response = t["correct_response"]
            total_elapsed += design.get("fixation_ms", 500) + rt + t.get("iti_ms", 500)
            trial_records.append(
                {
                    "trial_id": t["trial_id"],
                    "trial_index": t["trial_index"],
                    "block": t["block"],
                    "practice": t["practice"],
                    "stimulus_id": t["stimulus_id"],
                    "response": response,
                    "rt_ms": rt,
                }
            )

        receipts.append(
            {
                "schema": "psy-local-v2",
                "engine": "jspsych_v8",
                "paradigm": paradigm,
                "project_id": project_id,
                "study_id": study_id,
                "design_id": design["id"],
                "design_version": design["version"],
                "participant_id": f"SYN_{idx:03d}",
                "receipt_id": f"syn_rcpt_{design['id'][:8]}_{idx:03d}",
                "record_revision": 1,
                "status": "interrupted" if interrupted else "completed",
                "seed": p_seed,
                "duration_ms": round(total_elapsed),
                "synthetic": True,
                "runtime_meta": {
                    "jspsych_version": "8.5.0",
                    "blur_count": 2 if has_blur else 0,
                    "visibility_hidden_count": 1 if has_blur else 0,
                    "estimated_fps": 60,
                },
                "started_at": datetime.now(timezone.utc).isoformat(),
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "trials": trial_records,
            }
        )
        if paradigm == "custom_blocks":
            from .custom_blocks import stage_boundaries

            receipts[-1]["stage_events"] = [
                {
                    "stage_id": stage["id"], "kind": stage["kind"], "after_trials": pos,
                    "answers": {i["id"]: (i["min"] + i["max"]) // 2 for i in stage.get("items", [])},
                }
                for pos, stage in stage_boundaries(design, schedule) if pos <= limit
            ]
    return receipts
