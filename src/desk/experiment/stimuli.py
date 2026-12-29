"""Parse researcher-uploaded CSV/Excel stimulus tables for jsPsych 8 paradigms."""

from __future__ import annotations

import io
import re
from pathlib import Path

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
        word = str(rec.get(word_col, "") if rec.get(word_col) is not None else "").strip()
        if not word or word.lower() == "nan":
            warnings.append(f"第 {idx} 行刺激词为空，已跳过。")
            continue
        if len(word) > 80:
            raise ValueError(f"第 {idx} 行刺激词超过 80 字，请精简。")

        cond = (
            str(rec.get(cond_col, "")).strip()
            if cond_col and rec.get(cond_col) is not None and str(rec.get(cond_col)).strip().lower() != "nan"
            else "自定义"
        )
        if len(cond) > 40:
            raise ValueError(f"第 {idx} 行条件名称超过 40 字。")
        if cond not in seen_conditions:
            seen_conditions.append(cond)

        item: dict = {"id": f"stim_{idx:03d}", "word": word, "condition": cond}
        if paradigm == "recognition":
            raw_type = (
                str(rec.get(type_col, "")).strip().lower()
                if type_col and rec.get(type_col) is not None
                else ""
            )
            if raw_type in {"old", "study", "target", "旧", "旧词", "学习"}:
                item["item_type"] = "old"
            elif raw_type in {"new", "foil", "lure", "新", "新词", "干扰"}:
                item["item_type"] = "new"
            else:
                item["item_type"] = "old" if idx % 2 == 1 else "new"
        if key_col and rec.get(key_col) is not None:
            raw_key = str(rec.get(key_col)).strip().lower()
            if raw_key and raw_key != "nan":
                if raw_key in {"none", "null", "无", "不按"}:
                    item["correct_key"] = None
                elif _KEY_RE.fullmatch(raw_key):
                    item["correct_key"] = raw_key
                else:
                    raise ValueError(f"第 {idx} 行按键「{raw_key}」无效，仅支持单个字母/数字或留空。")
        if hex_col and rec.get(hex_col) is not None:
            raw_hex = str(rec.get(hex_col)).strip().lower()
            if raw_hex and raw_hex != "nan":
                if _HEX_RE.fullmatch(raw_hex):
                    item["color_hex"] = raw_hex
                else:
                    warnings.append(f"第 {idx} 行色值「{raw_hex}」不是 #RRGGBB 格式，已忽略。")
        items.append(item)

    if len(items) < 2:
        raise ValueError("有效刺激材料少于 2 条，无法用于实验。")
    if paradigm == "recognition":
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
