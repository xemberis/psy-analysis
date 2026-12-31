"""Lightweight ordered stage-block builder (`custom_blocks`) for jsPsych 8."""

from __future__ import annotations

import copy
import math
import re
import uuid
from datetime import datetime, timezone

from .schema import _int_in, within_power
from .stroop import mulberry32

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_KEY_RE = re.compile(r"^[a-z0-9]$")
_STAGE_KINDS = frozenset({"instructions", "survey_mini", "trial_block", "rest", "ending"})


def _shuffle(items: list, rng) -> list:
    arr = list(items)
    for i in range(len(arr) - 1, 0, -1):
        j = int(math.floor(rng() * (i + 1)))
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def _clean_stage(raw: dict, idx: int) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"第 {idx} 个阶段格式无效")
    kind = str(raw.get("kind", "")).strip()
    if kind not in _STAGE_KINDS:
        raise ValueError(f"第 {idx} 个阶段类型不支持：{kind}")
    sid = str(raw.get("id") or f"stage_{idx:02d}")[:40]
    title = str(raw.get("title", "")).strip()[:120] or f"阶段 {idx}"

    if kind != "trial_block":
        page = {
            "id": sid,
            "kind": kind,
            "title": title,
            "body": str(raw.get("body", "")).strip()[:3000],
            "button_text": str(raw.get("button_text", "继续")).strip()[:40] or "继续",
        }
        if kind != "survey_mini":
            return page

    if kind == "survey_mini":
        raw_items = raw.get("items") or []
        if not isinstance(raw_items, list) or not 1 <= len(raw_items) <= 10:
            raise ValueError(f"简短问卷阶段「{title}」需包含 1 至 10 道题目")
        items = []
        for k, it in enumerate(raw_items, 1):
            if not isinstance(it, dict):
                raise ValueError("题项格式无效")
            text = str(it.get("text", "")).strip()[:300]
            if not text:
                raise ValueError(f"阶段「{title}」第 {k} 题题干不能为空")
            lo = _int_in(it.get("min", 1), f"「{title}」第 {k} 题量尺下限", 0, 10)
            hi = _int_in(it.get("max", 7), f"「{title}」第 {k} 题量尺上限", 0, 10)
            if not 0 <= lo < hi <= 10:
                raise ValueError("简短题量尺上下界需为 0 至 10 且上限大于下限")
            items.append({"id": str(it.get("id") or f"M{idx}_{k}")[:30], "text": text, "min": lo, "max": hi})
        return {**page, "items": items}

    # kind == "trial_block"
    raw_trials = raw.get("trials") or []
    if not isinstance(raw_trials, list) or not 1 <= len(raw_trials) <= 100:
        raise ValueError(f"试次区组「{title}」需包含 1 至 100 条刺激定义")
    reps = _int_in(raw.get("repetitions", 1), f"「{title}」重复轮数", 1, 10)
    fixation_ms = _int_in(raw.get("fixation_ms", 500), f"「{title}」注视点时长", 100, 3000)
    timeout_ms = _int_in(raw.get("timeout_ms", 2000), f"「{title}」最长反应时", 300, 10000)
    iti_ms = _int_in(raw.get("iti_ms", 500), f"「{title}」试次间隔", 0, 5000)

    cleaned_trials = []
    for k, tr in enumerate(raw_trials, 1):
        if not isinstance(tr, dict):
            raise ValueError("试次定义格式无效")
        stim = str(tr.get("stimulus", "")).strip()[:120]
        cond = str(tr.get("condition", "默认")).strip()[:40] or "默认"
        if not stim:
            raise ValueError(f"区组「{title}」第 {k} 条刺激内容不能为空")
        raw_key = tr.get("correct_key")
        if raw_key is None or str(raw_key).strip() == "":
            ckey = None
        else:
            ckey = str(raw_key).strip().lower()
            if not _KEY_RE.fullmatch(ckey):
                raise ValueError(f"区组「{title}」第 {k} 条正确按键无效（需为单个字母/数字或留空）")
        hx = tr.get("color_hex")
        if hx:
            hx = str(hx).strip().lower()
            if not _HEX_RE.fullmatch(hx):
                raise ValueError(f"区组「{title}」第 {k} 条色值无效")
        cleaned_trials.append(
            {
                "id": str(tr.get("id") or f"cb_{idx}_{k:03d}")[:40],
                "stimulus": stim,
                "condition": cond,
                "correct_key": ckey,
                **({"color_hex": hx} if hx else {}),
            }
        )
    return {
        "id": sid,
        "kind": "trial_block",
        "title": title,
        "practice": bool(raw.get("practice", False)),
        "randomize": bool(raw.get("randomize", True)),
        "repetitions": reps,
        "fixation_ms": fixation_ms,
        "timeout_ms": timeout_ms,
        "iti_ms": iti_ms,
        "trials": cleaned_trials,
    }


def validate_ending(stages):
    """Check new designs and distributions, never reorder an existing receipt."""
    if any(stage.get("kind") == "ending" for stage in stages[:-1]):
        raise ValueError("结束页必须是最后一个阶段。请将其移至末尾，删除重复的结束页后另存新版本。")


def _validate_stage_ids(stages):
    ids = [stage["id"] for stage in stages]
    columns = [
        f"survey_{stage['id']}_{item['id']}"
        for stage in stages for item in stage.get("items", [])
    ]
    if len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError("阶段编号或问卷题项列名重复，请改为唯一编号。")


def stage_boundaries(design, schedule):
    """Interleave non-trial stages using the actual (full or pilot) block sizes."""
    from collections import Counter

    stages = design["stages"]
    _validate_stage_ids(stages)
    counts = Counter(t["stage_id"] for t in schedule)
    position = 0
    for stage in stages:
        if stage["kind"] == "trial_block":
            position += counts[stage["id"]]
        else:
            yield position, stage


def verified_stage_answers(design, schedule, receipt):
    expected = list(stage_boundaries(design, schedule))
    events = receipt.get("stage_events", [])
    if not isinstance(events, list) or len(events) > len(expected):
        raise ValueError("自定义阶段记录数量无效。")
    answers = {}
    count = len(receipt["trials"])
    for index, (position, stage) in enumerate(expected):
        if index >= len(events):
            if receipt["status"] == "completed" or position < count:
                raise ValueError("缺少必经阶段记录，不能确认为完整实验。旧程序请重新导出，漏采内容不能补算。")
            break
        event = events[index]
        if (
            not isinstance(event, dict)
            or event.get("stage_id") != stage["id"]
            or event.get("kind") != stage["kind"]
            or type(event.get("after_trials")) is not int
            or event["after_trials"] != position
            or position > count
        ):
            raise ValueError("自定义阶段标识、顺序或对应试次位置不符。")
        values = event.get("answers", {})
        items = stage.get("items", [])
        if not isinstance(values, dict) or set(values) != {item["id"] for item in items}:
            raise ValueError("问卷阶段答案与题项不符。")
        for item in items:
            value = values[item["id"]]
            if type(value) is not int or not item["min"] <= value <= item["max"]:
                raise ValueError("问卷阶段作答超出量尺范围。")
            answers[f"survey_{stage['id']}_{item['id']}"] = value
    return answers


def clean_custom_blocks_design(raw: dict) -> dict:
    d = copy.deepcopy(raw)
    title = str(d.get("title", "")).strip()
    if not title or len(title) > 200:
        raise ValueError("请填写不超过 200 字的实验名称")
    raw_stages = d.get("stages") or []
    if not isinstance(raw_stages, list) or not 1 <= len(raw_stages) <= 12:
        raise ValueError("自定义实验需包含 1 至 12 个顺序阶段")
    stages = [_clean_stage(st, i) for i, st in enumerate(raw_stages, 1)]
    validate_ending(stages)
    _validate_stage_ids(stages)
    formal_blocks = [st for st in stages if st["kind"] == "trial_block" and not st["practice"]]
    formal_count = sum(len(st["trials"]) * st["repetitions"] for st in formal_blocks)
    practice_count = sum(
        len(st["trials"]) * st["repetitions"]
        for st in stages
        if st["kind"] == "trial_block" and st["practice"]
    )
    if formal_count < 2:
        raise ValueError("自定义实验至少需要包含 1 个正式试次区组且正式试次不少于 2 条")

    conds = list(
        dict.fromkeys(
            tr["condition"] for st in formal_blocks for tr in st["trials"]
        )
    )
    max_timeout = max(st["timeout_ms"] for st in formal_blocks)
    responding = {
        tr["condition"] for st in formal_blocks for tr in st["trials"] if tr.get("correct_key")
    }
    all_respond = len(responding) == len(conds)
    analyses = []
    if all_respond and len(conds) == 2:
        analyses.append(
            {
                "id": "custom_rt_paired",
                "label": f"条件间反应时差异（配对样本 t 检验：{conds[0]} vs {conds[1]}）",
                "role": "primary",
                "method": "paired_ttest",
                "variables": [f"{conds[0]}_平均RT", f"{conds[1]}_平均RT"],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95},
            }
        )
    elif all_respond and 3 <= len(conds) <= 12:
        analyses.append(
            {
                "id": "custom_rt_rm",
                "label": f"多条件反应时差异（重复测量方差分析：{len(conds)} 条件）",
                "role": "primary",
                "method": "repeated_anova",
                "variables": [f"{c}_平均RT" for c in conds],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95},
            }
        )
    analyses.append(
        {
            "id": "custom_desc",
            "label": "各条件反应时与正确率描述统计" if all_respond else "各条件正确率描述统计",
            "role": "supplementary" if all_respond else "primary",
            "method": "descriptive",
            "variables": [*(f"{c}_平均RT" for c in conds if all_respond), *(f"{c}_正确率" for c in conds)],
            "groups": [],
            "options": {"missing_strategy": "listwise"},
        }
    )

    canvas_theme = str(d.get("canvas_theme", "dark")).strip().lower()
    if canvas_theme not in {"dark", "light"}:
        canvas_theme = "dark"

    return {
        "id": uuid.uuid4().hex,
        "version": uuid.uuid4().hex,
        "kind": "experiment",
        "engine": "jspsych_v8",
        "paradigm": "custom_blocks",
        "spec_version": 1,
        "title": title,
        "instructions": str(d.get("instructions", "请按屏幕提示完成各阶段任务。")).strip()[:5000],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "canvas_theme": canvas_theme,
        "fixation_ms": 500,
        "timeout_ms": max_timeout,
        "iti_min_ms": 500,
        "iti_max_ms": 500,
        "practice_trials": practice_count,
        "formal_trials": formal_count,
        "blocks": len(formal_blocks),
        "practice_feedback": bool(d.get("practice_feedback", True)),
        "show_key_hints": str(d.get("show_key_hints", "practice_only")),
        "allow_custom_pid": bool(d.get("allow_custom_pid", True)),
        "stages": stages,
        "assignment": {"mode": "within", "groups": [], "fixed_group": None},
        "design_contract": {
            "paradigm": "custom_blocks",
            "engine": "jspsych_v8",
            "factors": [{"name": "condition", "label": "实验条件", "type": "within", "levels": conds}],
            "recommended_cleaning": {
                "subject": "participant_id",
                "condition": "condition",
                "rt": "rt_ms",
                "correct": "correct",
                "outcome": "outcome",
                "practice": "practice",
                "timed_out": "timed_out",
                "status": "collection_status",
                "blur": "visibility_hidden_count",
                "completed_only": True,
                "exclude_practice": True,
                "require_correct_for_rt": True,
                "min_rt": 150,
                "max_rt": max_timeout,
                "unit": "ms",
                "trim": "none",
                "threshold": 3,
                "metrics": ["rt_mean", "rt_median", "accuracy", "omission_rate", "valid_trials", "blur_count"],
                "differences": [],
            },
            "recommended_analyses": analyses,
            "recommended_power": within_power(len(conds)),
        },
    }


def generate_custom_blocks_schedule(
    design: dict, seed: int, *, quick_pilot: bool = False
) -> list[dict]:
    """Deterministic trial schedule matching desktop/src/experiment/runtime/prng.ts."""
    rng = mulberry32(seed)
    ink = "#173b38" if design.get("canvas_theme") == "light" else "#edf2f0"
    schedule: list[dict] = []
    block_no = 0
    for stage in design.get("stages") or []:
        if stage.get("kind") != "trial_block":
            continue
        block_no += 1
        is_practice = bool(stage.get("practice", False))
        reps = 1 if quick_pilot else max(1, int(stage.get("repetitions", 1)))
        raw_trials = stage.get("trials") or []
        expanded = []
        for _ in range(reps):
            expanded.extend(raw_trials)
        if stage.get("randomize", True):
            expanded = _shuffle(expanded, rng)
        if quick_pilot:
            expanded = expanded[:6]
        for offset, tr in enumerate(expanded):
            pad = f"{offset + 1:03d}"
            schedule.append(
                {
                    "trial_id": f"P{block_no}_{pad}" if is_practice else f"B{block_no}_T{pad}",
                    "trial_index": len(schedule),
                    "stage_id": stage["id"],
                    "block": 0 if is_practice else block_no,
                    "practice": is_practice,
                    "phase": "practice" if is_practice else "formal",
                    "stimulus_id": tr.get("id") or f"cb_{block_no}_{offset + 1}",
                    "word_label": tr["stimulus"],
                    "display_text": tr["stimulus"],
                    "color_label": "自定义",
                    "color_hex": tr.get("color_hex") or ink,
                    "condition": tr["condition"],
                    "congruency": tr["condition"],
                    "correct_response": tr.get("correct_key"),
                    "iti_ms": int(stage.get("iti_ms", design.get("iti_min_ms", 500))),
                    "timeout_ms": int(stage.get("timeout_ms", design.get("timeout_ms", 2000))),
                    "fixation_ms": int(stage.get("fixation_ms", design.get("fixation_ms", 500))),
                }
            )
    return schedule


def allowed_keys_for_custom_blocks(design: dict) -> set[str]:
    keys = set()
    for st in design.get("stages") or []:
        if st.get("kind") == "trial_block":
            for tr in st.get("trials") or []:
                if tr.get("correct_key"):
                    keys.add(str(tr["correct_key"]).lower())
    return keys or {"f", "j"}
