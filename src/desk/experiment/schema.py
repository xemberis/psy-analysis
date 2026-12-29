"""Declarative schema and design-as-contract generator for jsPsych 8 paradigms."""

from __future__ import annotations

import copy
import math
import re
import uuid
from datetime import datetime, timezone

DEFAULT_STROOP_COLORS = [
    {"id": "red", "label": "红", "hex": "#ff5c5c", "key": "d"},
    {"id": "green", "label": "绿", "hex": "#4cd964", "key": "f"},
    {"id": "blue", "label": "蓝", "hex": "#4da6ff", "key": "j"},
    {"id": "yellow", "label": "黄", "hex": "#ffd43b", "key": "k"},
]

PARADIGMS = {
    "stroop": {
        "id": "stroop",
        "name": "Stroop 色词干扰任务",
        "domain": "干扰控制与抑制加工",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "经典色词一致/不一致按键反应任务，支持自定义色板、区组平衡与防连续重复。",
        "references": [
            "Stroop, J. R. (1935). Studies of interference in serial verbal reactions. Journal of Experimental Psychology, 18(6), 643–662.",
            "MacLeod, C. M. (1991). Half a century of research on the Stroop effect: An integrative review. Psychological Bulletin, 109(2), 163–203.",
        ],
    }
}

_COLOR_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_KEY_RE = re.compile(r"^[a-z0-9]$")


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _int_in(value, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{label}需为 {low} 至 {high} 之间的整数")
    return value


def _float_in(value, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}需为有效数值")
    num = float(value)
    if not math.isfinite(num) or not low <= num <= high:
        raise ValueError(f"{label}需在 {low:g} 至 {high:g} 之间")
    return round(num, 4)


def _clean_colors(raw) -> list[dict]:
    items = DEFAULT_STROOP_COLORS if raw is None else raw
    if not isinstance(items, list) or not 2 <= len(items) <= 6:
        raise ValueError("Stroop 刺激颜色需包含 2 至 6 种")
    cleaned, seen_ids, seen_labels, seen_keys = [], set(), set(), set()
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError("颜色配置项格式无效")
        cid = str(entry.get("id", "")).strip()
        label = str(entry.get("label", "")).strip()
        hex_code = str(entry.get("hex", "")).strip().lower()
        key = str(entry.get("key", "")).strip().lower()
        if not _COLOR_ID_RE.fullmatch(cid) or cid in seen_ids:
            raise ValueError("颜色编号需以字母开头且不能重复")
        if not label or len(label) > 12 or label in seen_labels:
            raise ValueError("颜色文字标签不能为空、不超过 12 字且不能重复")
        if not _HEX_RE.fullmatch(hex_code):
            raise ValueError(f"颜色 {label} 的十六进制色值无效（需形如 #ff5c5c）")
        if not _KEY_RE.fullmatch(key) or key in seen_keys:
            raise ValueError("反应按键需为单个字母或数字且不能重复")
        seen_ids.add(cid)
        seen_labels.add(label)
        seen_keys.add(key)
        cleaned.append({"id": cid, "label": label, "hex": hex_code, "key": key})
    return cleaned


def build_stroop_contract(design: dict) -> dict:
    """Attach a declarative analysis/cleaning/power contract to a Stroop design."""
    timeout_ms = design["timeout_ms"]
    return {
        "paradigm": "stroop",
        "engine": "jspsych_v8",
        "factors": [
            {
                "name": "condition",
                "label": "色词一致性",
                "type": "within",
                "levels": ["一致", "不一致"],
            }
        ],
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
            "min_rt": 200,
            "max_rt": timeout_ms,
            "unit": "ms",
            "trim": "none",
            "threshold": 3,
            "metrics": [
                "rt_mean",
                "rt_median",
                "accuracy",
                "omission_rate",
                "valid_trials",
                "blur_count",
            ],
            "differences": [
                {
                    "name": "Stroop干扰效应_ms",
                    "left": "不一致_平均RT",
                    "right": "一致_平均RT",
                }
            ],
        },
        "recommended_analyses": [
            {
                "id": "stroop_rt_paired",
                "label": "Stroop 干扰效应（配对样本 t 检验 · 反应时）",
                "role": "primary",
                "method": "paired_ttest",
                "variables": ["不一致_平均RT", "一致_平均RT"],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95},
            },
            {
                "id": "stroop_acc_paired",
                "label": "各条件正确率差异（配对样本 t 检验）",
                "role": "supplementary",
                "method": "paired_ttest",
                "variables": ["一致_正确率", "不一致_正确率"],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95},
            },
            {
                "id": "stroop_desc",
                "label": "各条件反应时、正确率与干扰效应描述统计",
                "role": "supplementary",
                "method": "descriptive",
                "variables": [
                    "一致_平均RT",
                    "不一致_平均RT",
                    "Stroop干扰效应_ms",
                    "一致_正确率",
                    "不一致_正确率",
                ],
                "groups": [],
                "options": {"missing_strategy": "listwise"},
            },
        ],
        "recommended_power": {
            "method": "paired_t",
            "mode": "sample_size",
            "effect": 0.5,
            "alpha": 0.05,
            "power": 0.8,
        },
    }


def clean_jspsych_design(raw: dict) -> dict:
    """Validate and normalize a compact jsPsych 8 paradigm design."""
    if not isinstance(raw, dict):
        raise ValueError("实验设计应为对象")
    d = copy.deepcopy(raw)
    if d.get("kind", "experiment") != "experiment":
        raise ValueError("jsPsych 引擎仅用于行为实验设计")
    if d.get("engine") != "jspsych_v8":
        raise ValueError("不支持的实验运行引擎")
    paradigm = str(d.get("paradigm", "stroop")).strip().lower()
    if paradigm != "stroop":
        raise ValueError("当前阶段仅支持 Stroop 实验范式")
    title = str(d.get("title", "")).strip()
    if not title or len(title) > 200:
        raise ValueError("请填写不超过 200 字的实验名称")
    instructions = str(
        d.get(
            "instructions",
            "屏幕中央将依次出现彩色汉字。请忽略汉字本身的字义，尽可能又快又准地根据汉字的墨水颜色按下对应按键。",
        )
    ).strip()[:5000]
    if not instructions:
        raise ValueError("请填写参与者指导语")
    colors = _clean_colors(d.get("colors"))
    canvas_theme = str(d.get("canvas_theme", "dark")).strip().lower()
    if canvas_theme not in {"dark", "light"}:
        raise ValueError("画布主题仅支持深色（dark）或浅色（light）")
    congruent_ratio = _float_in(d.get("congruent_ratio", 0.5), "一致条件比例", 0.2, 0.8)
    practice_trials = _int_in(d.get("practice_trials", 16), "练习试次数", 0, 80)
    formal_trials = _int_in(d.get("formal_trials", 160), "正式试次数", 8, 600)
    blocks = _int_in(d.get("blocks", 4), "实验区组数", 1, 12)
    if formal_trials < blocks * 2:
        raise ValueError("每个正式区组至少应包含 2 个试次，请增加正式试次数或减少区组数")
    fixation_ms = _int_in(d.get("fixation_ms", 500), "注视点时长（毫秒）", 100, 3000)
    timeout_ms = _int_in(d.get("timeout_ms", 2000), "最长反应时限（毫秒）", 300, 10000)
    iti_min_ms = _int_in(d.get("iti_min_ms", 500), "最小试次间隔（毫秒）", 0, 5000)
    iti_max_ms = _int_in(d.get("iti_max_ms", 800), "最大试次间隔（毫秒）", 0, 5000)
    if iti_min_ms > iti_max_ms:
        raise ValueError("最小试次间隔不能大于最大试次间隔")
    show_key_hints = str(d.get("show_key_hints", "practice_only")).strip()
    if show_key_hints not in {"always", "practice_only", "none"}:
        raise ValueError("按键提示模式无效")
    no_immediate_repeat = bool(d.get("no_immediate_repeat", True))
    practice_feedback = bool(d.get("practice_feedback", True))
    allow_custom_pid = bool(d.get("allow_custom_pid", True))

    result = {
        "id": uuid.uuid4().hex,
        "version": uuid.uuid4().hex,
        "kind": "experiment",
        "engine": "jspsych_v8",
        "paradigm": "stroop",
        "spec_version": 1,
        "title": title,
        "instructions": instructions,
        "created_at": _stamp(),
        "colors": colors,
        "canvas_theme": canvas_theme,
        "congruent_ratio": congruent_ratio,
        "practice_trials": practice_trials,
        "formal_trials": formal_trials,
        "blocks": blocks,
        "fixation_ms": fixation_ms,
        "timeout_ms": timeout_ms,
        "iti_min_ms": iti_min_ms,
        "iti_max_ms": iti_max_ms,
        "practice_feedback": practice_feedback,
        "show_key_hints": show_key_hints,
        "no_immediate_repeat": no_immediate_repeat,
        "allow_custom_pid": allow_custom_pid,
        "randomization": {
            "mode": "block_balanced",
            "no_immediate_repeat": no_immediate_repeat,
        },
        "assignment": {"mode": "within", "groups": [], "fixed_group": None},
    }
    result["design_contract"] = build_stroop_contract(result)
    return result
