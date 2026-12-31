"""Parse researcher-uploaded CSV/Excel stimulus tables for jsPsych 8 paradigms."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from src.data.loader import load_data

MAX_STIMULUS_BYTES = 5 * 1024 * 1024
MAX_STIMULUS_ROWS = 200
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_KEY_RE = re.compile(r"^[a-z0-9]$")


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _clean_cell(val) -> str:
    if val is None or pd.isna(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).strip()


def parse_stimulus_upload(payload: bytes, filename: str, paradigm: str) -> dict:
    """Parse CSV/TSV/Excel stimulus list into compact validated paradigm items."""
    if not payload or len(payload) > MAX_STIMULUS_BYTES:
        raise ValueError("刺激材料文件为空或超过 5 MB，请精简后重试。")
    suffix = Path(filename or "stimuli.csv").suffix.lower()
    if suffix not in {".csv", ".tsv", ".xlsx", ".xls"}:
        raise ValueError("刺激材料仅支持 CSV、TSV 或 Excel（.xlsx/.xls）文件。")
    buf = io.BytesIO(payload)
    buf.name = "stimuli" + suffix
    df, _ = load_data(buf)
    if df is None or df.empty:
        raise ValueError("刺激材料表为空，请检查文件内容。")
    if len(df) > MAX_STIMULUS_ROWS:
        raise ValueError(f"单次导入刺激材料不超过 {MAX_STIMULUS_ROWS} 条，请精简后重试。")

    cols = [str(c) for c in df.columns]
    df.columns = cols
    word_col = _find_col(cols, ("word", "stimulus", "text", "刺激", "刺激词", "词语"))
    if not word_col:
        raise ValueError("未找到刺激词列（请命名为 word、stimulus 或 刺激词）。")

    cond_col = _find_col(cols, ("condition", "valence", "category", "条件", "效价", "类别"))
    key_col = _find_col(cols, ("correct_key", "key", "correct_response", "正确按键", "按键"))
    hex_col = _find_col(cols, ("color_hex", "hex", "color", "颜色色值"))
    type_col = _find_col(cols, ("item_type", "old_new", "type", "类型", "新旧"))

    items = []
    warnings = []
    seen_conditions = []

    for idx, row in enumerate(df.itertuples(index=False), 1):
        rec = dict(zip(cols, row))
        word = _clean_cell(rec.get(word_col))
        if not word:
            warnings.append(f"第 {idx} 行刺激词为空，已跳过。")
            continue
        if len(word) > 80:
            raise ValueError(f"第 {idx} 行刺激词超过 80 字，请精简。")

        cond = _clean_cell(rec.get(cond_col)) if cond_col else ""
        if not cond:
            cond = "自定义"
        if len(cond) > 40:
            raise ValueError(f"第 {idx} 行条件名称超过 40 字。")
        if cond not in seen_conditions:
            seen_conditions.append(cond)

        item: dict = {"id": f"stim_{idx:03d}", "word": word, "condition": cond}
        if paradigm == "recognition":
            raw_type = _clean_cell(rec.get(type_col)).lower() if type_col else ""
            if raw_type in {"old", "study", "target", "旧", "旧词", "学习"}:
                item["item_type"] = "old"
            elif raw_type in {"new", "foil", "lure", "新", "新词", "干扰"}:
                item["item_type"] = "new"
            else:
                raise ValueError(f"第 {idx} 行缺少有效的新旧词标签，请在 item_type 列明确填写 old 或 new")
        if key_col:
            raw_key = _clean_cell(rec.get(key_col)).lower()
            if raw_key:
                if raw_key in {"none", "null", "无", "不按"}:
                    raise ValueError(f"第 {idx} 行不能指定抑制反应，请使用有效按键或将按键列留空")
                elif _KEY_RE.fullmatch(raw_key):
                    item["correct_key"] = raw_key
                else:
                    raise ValueError(f"第 {idx} 行按键「{raw_key}」无效，仅支持单个字母/数字或留空。")
        if hex_col:
            raw_hex = _clean_cell(rec.get(hex_col)).lower()
            if raw_hex:
                if _HEX_RE.fullmatch(raw_hex):
                    item["color_hex"] = raw_hex
                else:
                    raise ValueError(f"第 {idx} 行色值「{raw_hex}」应为 #RRGGBB 格式")
        items.append(item)

    if len(items) < 2:
        raise ValueError("有效刺激材料少于 2 条，无法用于实验。")
    if paradigm == "recognition":
        if len({item["word"] for item in items}) != len(items):
            raise ValueError("再认词表中每个词只能出现一次，不能重复或同时标为新旧词")
        n_old = sum(1 for x in items if x.get("item_type") == "old")
        n_new = len(items) - n_old
        if n_old < 2 or n_new < 2:
            raise ValueError("再认实验词表需至少包含 2 个旧词（old）与 2 个新词（new）。")
    return {
        "stimuli": items,
        "count": len(items),
        "conditions": seen_conditions,
        "warnings": warnings,
    }
