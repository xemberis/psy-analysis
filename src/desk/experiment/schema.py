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

DEFAULT_NBACK_LETTERS = ["B", "C", "D", "F", "G", "H", "J", "K"]

PARADIGMS = {
    "stroop": {
        "id": "stroop",
        "name": "Stroop 色词干扰任务",
        "domain": "干扰控制与抑制加工",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "经典色词或自定义情绪词干扰按键任务，支持自定义色板、区组平衡与防连续重复。",
        "references": [
            "Stroop, J. R. (1935). Studies of interference in serial verbal reactions. Journal of Experimental Psychology, 18(6), 643–662.",
            "MacLeod, C. M. (1991). Half a century of research on the Stroop effect: An integrative review. Psychological Bulletin, 109(2), 163–203.",
        ],
    },
    "flanker": {
        "id": "flanker",
        "name": "Flanker 侧翼冲突任务",
        "domain": "选择性注意与冲突加工",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "经典箭头侧翼干扰任务，支持一致/不一致/中性条件与配对检验自动衔接。",
        "references": [
            "Eriksen, B. A., & Eriksen, C. W. (1974). Effects of noise letters upon the identification of a target letter in a nonsearch task. Perception & Psychophysics, 16(1), 143–149.",
        ],
    },
    "go_nogo": {
        "id": "go_nogo",
        "name": "Go/No-Go 反应抑制任务",
        "domain": "反应抑制与冲动控制",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "区分正确击中、遗漏、虚报与正确抑制，自动计算逐被试信号检测指标 d' 与判断标准 c。",
        "references": [
            "Donders, F. C. (1969). On the speed of mental processes. Acta Psychologica, 30, 412–431.",
            "Hautus, M. J. (1995). Corrections for extreme proportions and their biasing effects on estimated values of d'. Behavior Research Methods, 27(1), 46–51.",
        ],
    },
    "n_back": {
        "id": "n_back",
        "name": "N-back 工作记忆任务",
        "domain": "工作记忆刷新",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "支持 1-back / 2-back / 3-back 目标比例设置与逐被试 d'/c 信号检测汇总。",
        "references": [
            "Kirchner, W. K. (1958). Age differences in short-term retention of rapidly changing information. Journal of Experimental Psychology, 55(4), 352–358.",
        ],
    },
    "recognition": {
        "id": "recognition",
        "name": "再认记忆实验（学习 + 测验）",
        "domain": "情景记忆与信号检测",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "两阶段学习-再认范式，支持导入自定义 Excel/CSV 词表并自动计算逐被试 d' 与判断标准 c。",
        "references": [
            "Macmillan, N. A., & Creelman, C. D. (2005). Detection Theory: A User's Guide (2nd ed.). Lawrence Erlbaum.",
        ],
    },
    "custom_blocks": {
        "id": "custom_blocks",
        "name": "自定义积木阶段实验",
        "domain": "自定义行为实验",
        "engine": "jspsych_v8",
        "status": "verified_functional",
        "summary": "通过有序阶段积木（指导语、简短题项、试次区组、休息、结束）快速组装自定义实验。",
        "references": [],
    },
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


def _clean_key(value, label: str, *, allow_none: bool = False) -> str | None:
    if value is None or str(value).strip() == "":
        if allow_none:
            return None
        raise ValueError(f"{label}不能为空")
    k = str(value).strip().lower()
    if not _KEY_RE.fullmatch(k):
        raise ValueError(f"{label}需为单个英文字母或数字")
    return k


def _clean_colors(raw) -> list[dict]:
    items = DEFAULT_STROOP_COLORS if raw is None else raw
    if not isinstance(items, list) or not 2 <= len(items) <= 6:
        raise ValueError("Stroop 刺激颜色需包含 2 至 6 种")
    cleaned, seen_ids, seen_labels, seen_keys = [], set(), set(), set()
    seen_hex = set()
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
        if hex_code in seen_hex:
            raise ValueError("同一墨色不能对应多个按键，请修改重复色值")
        seen_hex.add(hex_code)
        seen_ids.add(cid)
        seen_labels.add(label)
        seen_keys.add(key)
        cleaned.append({"id": cid, "label": label, "hex": hex_code, "key": key})
    return cleaned


def _clean_custom_stimuli(raw, paradigm: str) -> list[dict]:
    if not raw:
        return []
    if not isinstance(raw, list) or not 2 <= len(raw) <= 200:
        raise ValueError("自定义刺激表需包含 2 至 200 条记录")
    cleaned = []
    for idx, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError("刺激项格式无效")
        word = str(item.get("word", "")).strip()
        if not word or len(word) > 80:
            raise ValueError(f"第 {idx} 条刺激词不能为空且不超过 80 字")
        cond = str(item.get("condition", "自定义")).strip()[:40] or "自定义"
        entry: dict = {"id": str(item.get("id") or f"stim_{idx:03d}")[:40], "word": word, "condition": cond}
        if paradigm == "recognition":
            itype = str(item.get("item_type", "")).strip().lower()
            if itype not in {"old", "new"}:
                raise ValueError(f"第 {idx} 条再认词必须标明 old 或 new")
            entry["item_type"] = itype
        if item.get("correct_key") is not None and str(item["correct_key"]).strip():
            entry["correct_key"] = _clean_key(item["correct_key"], "刺激正确按键")
        if item.get("color_hex"):
            hx = str(item["color_hex"]).strip().lower()
            if not _HEX_RE.fullmatch(hx):
                raise ValueError(f"第 {idx} 条刺激色值无效")
            entry["color_hex"] = hx
        cleaned.append(entry)
    if len({item["id"] for item in cleaned}) != len(cleaned):
        raise ValueError("刺激编号不能重复")
    if paradigm == "recognition":
        if len({item["word"] for item in cleaned}) != len(cleaned):
            raise ValueError("再认词表中每个词只能出现一次，不能重复或同时标为新旧词")
        if sum(1 for x in cleaned if x["item_type"] == "old") < 2 or sum(
            1 for x in cleaned if x["item_type"] == "new"
        ) < 2:
            raise ValueError("再认词表需至少包含 2 个旧词和 2 个新词")
    return cleaned


def _validate_ink_mapping(colors: list[dict], stimuli: list[dict]) -> None:
    # Each possible visible ink must have exactly one answer in the participant legend.
    for i, item in enumerate(stimuli, 1):
        if not item.get("color_hex") and not item.get("correct_key"):
            continue
        matches = [
            c for c in colors if c["key"] == item.get("correct_key", c["key"])
            and c["hex"] == item.get("color_hex", c["hex"])
        ]
        if len(matches) != 1:
            raise ValueError(f"第 {i} 条刺激的色值或按键与当前颜色映射不一致")
        item["color_hex"] = matches[0]["hex"]


def within_power(count: int) -> dict:
    """Pre-fill a within-subject comparison only when the planner supports it."""
    if not 2 <= count <= 20:
        return {"method": "", "note": f"当前设计含 {count} 个条件，请按主要研究假设选择适用的规划方法。"}
    paired = count == 2
    return {
        "method": "paired_t" if paired else "rm_anova",
        "measurements": count,
        "mode": "sample_size",
        "effect": 0.5 if paired else 0.25,
        "alpha": 0.05,
        "power": 0.8,
        "note": f"按同一被试的 {count} 个条件{'配对比较' if paired else '整体比较'}预填。请核对主要假设及效应量，默认值仅供试算。",
    }


def build_stroop_contract(design: dict) -> dict:
    timeout_ms = design["timeout_ms"]
    custom = design.get("custom_stimuli") or []
    if custom:
        conds = list(dict.fromkeys(x["condition"] for x in custom))
        rt_cols = [f"{c}_平均RT" for c in conds]
        acc_cols = [f"{c}_正确率" for c in conds]
        analyses = []
        if len(conds) == 2:
            analyses.append(
                {
                    "id": "custom_stroop_rt",
                    "label": f"条件间反应时差异（配对 t 检验：{conds[0]} vs {conds[1]}）",
                    "role": "primary",
                    "method": "paired_ttest",
                    "variables": [rt_cols[0], rt_cols[1]],
                    "groups": [],
                    "options": {"missing_strategy": "listwise", "confidence": 0.95},
                }
            )
        elif 3 <= len(conds) <= 12:
            analyses.append(
                {
                    "id": "custom_stroop_rm",
                    "label": f"多条件反应时差异（重复测量方差分析：{len(conds)} 条件）",
                    "role": "primary",
                    "method": "repeated_anova",
                    "variables": rt_cols,
                    "groups": [],
                    "options": {"missing_strategy": "listwise", "confidence": 0.95},
                }
            )
        analyses.append(
            {
                "id": "custom_stroop_desc",
                "label": "各条件反应时与正确率描述统计",
                "role": "supplementary",
                "method": "descriptive",
                "variables": [*rt_cols, *acc_cols],
                "groups": [],
                "options": {"missing_strategy": "listwise"},
            }
        )
        return {
            "paradigm": "stroop",
            "engine": "jspsych_v8",
            "factors": [{"name": "condition", "label": "刺激条件", "type": "within", "levels": conds}],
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
                "metrics": ["rt_mean", "rt_median", "accuracy", "omission_rate", "valid_trials", "blur_count"],
                "differences": [],
            },
            "recommended_analyses": analyses,
            "recommended_power": within_power(len(conds)),
        }

    return {
        "paradigm": "stroop",
        "engine": "jspsych_v8",
        "factors": [{"name": "condition", "label": "色词一致性", "type": "within", "levels": ["一致", "不一致"]}],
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
            "metrics": ["rt_mean", "rt_median", "accuracy", "omission_rate", "valid_trials", "blur_count"],
            "differences": [{"name": "Stroop干扰效应_ms", "left": "不一致_平均RT", "right": "一致_平均RT"}],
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
                "variables": ["一致_平均RT", "不一致_平均RT", "Stroop干扰效应_ms", "一致_正确率", "不一致_正确率"],
                "groups": [],
                "options": {"missing_strategy": "listwise"},
            },
        ],
        "recommended_power": within_power(2),
    }


def _build_flanker_contract(design: dict) -> dict:
    timeout_ms = design["timeout_ms"]
    levels = ["一致", "不一致", "中性"] if design.get("include_neutral") else ["一致", "不一致"]
    return {
        "paradigm": "flanker",
        "engine": "jspsych_v8",
        "factors": [{"name": "condition", "label": "侧翼一致性", "type": "within", "levels": levels}],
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
            "max_rt": timeout_ms,
            "unit": "ms",
            "trim": "none",
            "threshold": 3,
            "metrics": ["rt_mean", "rt_median", "accuracy", "omission_rate", "valid_trials", "blur_count"],
            "differences": [{"name": "Flanker干扰效应_ms", "left": "不一致_平均RT", "right": "一致_平均RT"}],
        },
        "recommended_analyses": [
            {
                "id": "flanker_rt_paired",
                "label": "Flanker 冲突效应（配对样本 t 检验 · 反应时）",
                "role": "primary",
                "method": "paired_ttest",
                "variables": ["不一致_平均RT", "一致_平均RT"],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95},
            },
            {
                "id": "flanker_desc",
                "label": "Flanker 各条件反应时与正确率描述统计",
                "role": "supplementary",
                "method": "descriptive",
                "variables": [*(f"{level}_平均RT" for level in levels), "Flanker干扰效应_ms",
                              *(f"{level}_正确率" for level in levels)],
                "groups": [],
                "options": {"missing_strategy": "listwise"},
            },
        ],
        "recommended_power": within_power(len(levels)),
    }


def _build_sdt_paradigm_contract(design: dict, paradigm: str, label: str) -> dict:
    timeout_ms = design["timeout_ms"]
    return {
        "paradigm": paradigm,
        "engine": "jspsych_v8",
        "factors": [{"name": "condition", "label": label, "type": "within", "levels": {
            "go_nogo": ["Go", "No-Go"], "n_back": ["目标", "非目标"], "recognition": ["旧词", "新词"],
        }[paradigm]}],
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
            "max_rt": timeout_ms,
            "unit": "ms",
            "trim": "none",
            "threshold": 3,
            "metrics": ["rt_mean", "accuracy", "omission_rate", "sdt", "valid_trials", "blur_count"],
            "differences": [],
        },
        "recommended_analyses": [
            {
                "id": f"{paradigm}_sdt_desc",
                "label": "逐被试信号检测指标（d'、c、击中率、虚报率）描述统计",
                "role": "primary",
                "method": "descriptive",
                "variables": ["灵敏度_d_prime", "判断标准_c", "击中率", "虚报率"],
                "groups": [],
                "options": {"missing_strategy": "listwise"},
            },
            {
                "id": f"{paradigm}_dprime_onesample",
                "label": "辨别力 d' 是否偏离 0（双侧单样本 t 检验）",
                "role": "supplementary",
                "method": "one_sample_ttest",
                "variables": ["灵敏度_d_prime"],
                "groups": [],
                "options": {"missing_strategy": "listwise", "confidence": 0.95, "test_value": 0},
            },
        ],
        "recommended_power": {"method": "", "note": "若主要指标是 d′ 与固定值的比较，当前规划器没有对应的单样本检验。请先明确研究假设，再选择适用的方法。"},
    }


def clean_jspsych_design(raw: dict) -> dict:
    """Validate and normalize any compact jsPsych 8 paradigm design."""
    if not isinstance(raw, dict):
        raise ValueError("实验设计应为对象")
    d = copy.deepcopy(raw)
    if d.get("kind", "experiment") != "experiment":
        raise ValueError("jsPsych 引擎仅用于行为实验设计")
    if d.get("engine") != "jspsych_v8":
        raise ValueError("不支持的实验运行引擎")
    paradigm = str(d.get("paradigm", "stroop")).strip().lower()
    if paradigm not in PARADIGMS:
        raise ValueError(f"不支持的实验范式：{paradigm}")
    if paradigm == "custom_blocks":
        from .custom_blocks import clean_custom_blocks_design

        return clean_custom_blocks_design(d)

    title = str(d.get("title", "")).strip()
    if not title or len(title) > 200:
        raise ValueError("请填写不超过 200 字的实验名称")
    canvas_theme = str(d.get("canvas_theme", "dark")).strip().lower()
    if canvas_theme not in {"dark", "light"}:
        raise ValueError("画布主题仅支持深色（dark）或浅色（light）")
    fixation_ms = _int_in(d.get("fixation_ms", 500), "注视点时长（毫秒）", 100, 3000)
    timeout_ms = _int_in(d.get("timeout_ms", 2000), "最长反应时限（毫秒）", 300, 10000)
    iti_min_ms = _int_in(d.get("iti_min_ms", 500), "最小试次间隔（毫秒）", 0, 5000)
    iti_max_ms = _int_in(d.get("iti_max_ms", 800), "最大试次间隔（毫秒）", 0, 5000)
    if iti_min_ms > iti_max_ms:
        raise ValueError("最小试次间隔不能大于最大试次间隔")
    show_key_hints = str(d.get("show_key_hints", "practice_only")).strip()
    if show_key_hints not in {"always", "practice_only", "none"}:
        raise ValueError("按键提示模式无效")
    practice_feedback = bool(d.get("practice_feedback", True))
    allow_custom_pid = bool(d.get("allow_custom_pid", True))

    base = {
        "id": uuid.uuid4().hex,
        "version": uuid.uuid4().hex,
        "kind": "experiment",
        "engine": "jspsych_v8",
        "paradigm": paradigm,
        "spec_version": 2,
        "title": title,
        "created_at": _stamp(),
        "canvas_theme": canvas_theme,
        "fixation_ms": fixation_ms,
        "timeout_ms": timeout_ms,
        "iti_min_ms": iti_min_ms,
        "iti_max_ms": iti_max_ms,
        "practice_feedback": practice_feedback,
        "show_key_hints": show_key_hints,
        "allow_custom_pid": allow_custom_pid,
        "assignment": {"mode": "within", "groups": [], "fixed_group": None},
    }

    if paradigm == "stroop":
        instructions = str(
            d.get(
                "instructions",
                "屏幕中央将依次出现彩色汉字。请忽略汉字本身的字义，尽可能又快又准地根据汉字的墨水颜色按下对应按键。",
            )
        ).strip()[:5000]
        if not instructions:
            raise ValueError("请填写参与者指导语")
        colors = _clean_colors(d.get("colors"))
        congruent_ratio = _float_in(d.get("congruent_ratio", 0.5), "一致条件比例", 0.2, 0.8)
        practice_trials = _int_in(d.get("practice_trials", 16), "练习试次数", 0, 80)
        formal_trials = _int_in(d.get("formal_trials", 160), "正式试次数", 8, 600)
        blocks = _int_in(d.get("blocks", 4), "实验区组数", 1, 12)
        if formal_trials < blocks * 2:
            raise ValueError("每个正式区组至少应包含 2 个试次，请增加正式试次数或减少区组数")
        no_immediate_repeat = bool(d.get("no_immediate_repeat", True))
        custom_stimuli = _clean_custom_stimuli(d.get("custom_stimuli"), "stroop")
        _validate_ink_mapping(colors, custom_stimuli)
        if custom_stimuli:
            no_immediate_repeat = False
        result = {
            **base,
            "instructions": instructions,
            "colors": colors,
            "congruent_ratio": congruent_ratio,
            "practice_trials": practice_trials,
            "formal_trials": formal_trials,
            "blocks": blocks,
            "no_immediate_repeat": no_immediate_repeat,
            "custom_stimuli": custom_stimuli,
            "randomization": {"mode": "word_list" if custom_stimuli else "block_balanced", "no_immediate_repeat": no_immediate_repeat},
        }
        result["design_contract"] = build_stroop_contract(result)
        return result

    if paradigm == "flanker":
        instructions = str(
            d.get("instructions", "屏幕中央将出现一排箭头。请忽略两侧箭头，尽可能又快又准地判断正中间箭头的方向并按键。")
        ).strip()[:5000]
        left_key = _clean_key(d.get("left_key", "f"), "向左按键")
        right_key = _clean_key(d.get("right_key", "j"), "向右按键")
        if left_key == right_key:
            raise ValueError("向左与向右按键不能相同")
        practice_trials = _int_in(d.get("practice_trials", 12), "练习试次数", 0, 80)
        formal_trials = _int_in(d.get("formal_trials", 96), "正式试次数", 8, 600)
        blocks = _int_in(d.get("blocks", 2), "实验区组数", 1, 12)
        if d.get("include_neutral") and formal_trials < blocks * 3:
            raise ValueError("包含中性条件时，每个正式区组至少需要 3 个试次")
        if formal_trials < blocks * 2:
            raise ValueError("每个区组至少需 2 个试次")
        result = {
            **base,
            "instructions": instructions,
            "left_key": left_key,
            "right_key": right_key,
            "include_neutral": bool(d.get("include_neutral", False)),
            "congruent_ratio": _float_in(d.get("congruent_ratio", 0.5), "一致条件比例", 0.2, 0.8),
            "practice_trials": practice_trials,
            "formal_trials": formal_trials,
            "blocks": blocks,
            "randomization": {"mode": "block_balanced"},
        }
        result["design_contract"] = _build_flanker_contract(result)
        return result

    if paradigm == "go_nogo":
        instructions = str(
            d.get("instructions", "看到 Go 刺激时请尽快按下反应键；看到 No-Go 刺激时请抑制冲动、不要按任何键。")
        ).strip()[:5000]
        go_stimulus = str(d.get("go_stimulus", "●")).strip()[:20] or "●"
        nogo_stimulus = str(d.get("nogo_stimulus", "▲")).strip()[:20] or "▲"
        if go_stimulus == nogo_stimulus:
            raise ValueError("Go 与 No-Go 刺激不能相同")
        go_key = _clean_key(d.get("go_key", "j"), "Go 反应键")
        practice_trials = _int_in(d.get("practice_trials", 12), "练习试次数", 0, 80)
        formal_trials = _int_in(d.get("formal_trials", 80), "正式试次数", 8, 600)
        blocks = _int_in(d.get("blocks", 2), "实验区组数", 1, 12)
        if formal_trials < blocks * 2:
            raise ValueError("每个区组至少需 2 个试次")
        result = {
            **base,
            "instructions": instructions,
            "go_stimulus": go_stimulus,
            "nogo_stimulus": nogo_stimulus,
            "go_key": go_key,
            "go_ratio": _float_in(d.get("go_ratio", 0.75), "Go 试次比例", 0.5, 0.9),
            "practice_trials": practice_trials,
            "formal_trials": formal_trials,
            "blocks": blocks,
            "randomization": {"mode": "block_balanced"},
        }
        result["design_contract"] = _build_sdt_paradigm_contract(result, "go_nogo", "Go/No-Go 类型")
        return result

    if paradigm == "n_back":
        stimulus_ms = _int_in(d.get("stimulus_ms", min(500, timeout_ms)), "刺激呈现时长（毫秒）", 200, 3000)
        if stimulus_ms > timeout_ms:
            raise ValueError("刺激呈现时长不能超过最长反应时限")
        n_level = _int_in(d.get("n_level", 2), "N-back 负荷阶数", 1, 3)
        instructions = str(
            d.get(
                "instructions",
                f"屏幕将依次出现单个字母。请判断当前字母是否与前第 {n_level} 个出现的字母相同，相同请按目标键。",
            )
        ).strip()[:5000]
        raw_letters = d.get("letters") or DEFAULT_NBACK_LETTERS
        if not isinstance(raw_letters, list) or not 4 <= len(raw_letters) <= 20:
            raise ValueError("N-back 刺激字符池需包含 4 至 20 个不同字符")
        letters = [str(ch).strip() for ch in raw_letters]
        if len(set(letters)) != len(letters) or any(len(ch) != 1 for ch in letters):
            raise ValueError("N-back 每个刺激须为单个字符且不能重复")
        target_key = _clean_key(d.get("target_key", "j"), "目标按键")
        nontarget_key = _clean_key(d.get("nontarget_key", "f"), "非目标按键", allow_none=True)
        if nontarget_key and nontarget_key == target_key:
            raise ValueError("目标与非目标按键不能相同")
        practice_trials = _int_in(d.get("practice_trials", 12), "练习试次数", 0, 80)
        formal_trials = _int_in(d.get("formal_trials", 60), "正式试次数", 10, 400)
        blocks = _int_in(d.get("blocks", 2), "实验区组数", 1, 10)
        if formal_trials < blocks * (n_level + 2):
            raise ValueError("每个区组试次数需大于 N-back 阶数 + 2")
        result = {
            **base,
            "instructions": instructions,
            "n_level": n_level,
            "letters": letters,
            "target_ratio": _float_in(d.get("target_ratio", 0.3), "目标比例", 0.2, 0.5),
            "target_key": target_key,
            "nontarget_key": nontarget_key,
            "stimulus_ms": stimulus_ms,
            "practice_trials": practice_trials,
            "formal_trials": formal_trials,
            "blocks": blocks,
            "randomization": {"mode": "n_back_target_ratio"},
        }
        result["design_contract"] = _build_sdt_paradigm_contract(result, "n_back", f"{n_level}-back 目标")
        return result

    # paradigm == "recognition"
    instructions = str(
        d.get("instructions", "本实验分为学习与测验两阶段。请先认真记住学习阶段出现的词语，随后在测验阶段判断每个词是否刚刚学过。")
    ).strip()[:5000]
    old_key = _clean_key(d.get("old_key", "f"), "旧词按键")
    new_key = _clean_key(d.get("new_key", "j"), "新词按键")
    if old_key == new_key:
        raise ValueError("旧词与新词按键不能相同")
    custom_stimuli = _clean_custom_stimuli(d.get("custom_stimuli"), "recognition")
    for idx, item in enumerate(custom_stimuli, 1):
        if item.get("correct_key") and item["correct_key"] != (old_key if item["item_type"] == "old" else new_key):
            raise ValueError(f"第 {idx} 条刺激按键与新旧词映射不一致")
    study_duration_ms = _int_in(d.get("study_duration_ms", 1200), "学习阶段单词时长（毫秒）", 400, 5000)
    from .paradigms import DEFAULT_RECOGNITION_WORDS

    items = custom_stimuli or DEFAULT_RECOGNITION_WORDS
    result = {
        **base,
        "instructions": instructions,
        "old_key": old_key,
        "new_key": new_key,
        "study_duration_ms": study_duration_ms,
        "custom_stimuli": custom_stimuli,
        "practice_trials": sum(item["item_type"] == "old" for item in items),
        "formal_trials": len(items),
        "blocks": 1,
        "randomization": {"mode": "study_test_shuffle"},
    }
    result["design_contract"] = _build_sdt_paradigm_contract(result, "recognition", "新旧词判断")
    return result
