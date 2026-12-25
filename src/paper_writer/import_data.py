"""论文资料的本地输入校验。先核对完整文件，再更新论文工作区。"""

from __future__ import annotations

import math
import re


class PaperDataError(ValueError):
    """只提供字段名称和位置，错误消息不包含研究内容。"""


METHOD_ALIASES = {
    "theoretical": "theoretical_contributions", "practical": "practical_implications",
    "limitations": "limitations", "future": "future_directions", "control_vars": "control_vars",
}


def text_list(values, field):
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise PaperDataError(f"{field} 应为文本列表。")
    return [v.strip() for v in values if v.strip()]


def normalize_methods(data):
    if not isinstance(data, dict):
        raise PaperDataError("请使用包含方法字段的 JSON 对象或 Excel 表格。")
    out = {}
    for field in ("participants_n", "male_ratio", "age_mean", "age_sd"):
        if field not in data:
            continue
        value = data[field]
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise PaperDataError(f"{field} 需要填写数字。") from exc
        if isinstance(value, bool) or not math.isfinite(number) or number < 0:
            raise PaperDataError(f"{field} 需要填写非负有限数字。")
        if field == "participants_n":
            if not number.is_integer() or number > 2 ** 53 - 1:
                raise PaperDataError("participants_n 需要填写有效的整数人数。")
            number = int(number)
        if field == "male_ratio" and number > 1:
            raise PaperDataError("male_ratio 需要在 0 到 1 之间，例如 0.45。")
        out[field] = number
    for field in ("participants_desc", "procedure", "ethics"):
        if field in data:
            if not isinstance(data[field], str):
                raise PaperDataError(f"{field} 应为文本。")
            out[field] = data[field]
    for alias, field in METHOD_ALIASES.items():
        if alias in data or field in data:
            out[alias] = text_list(data.get(alias, data.get(field)), alias)
    if "materials" in data:
        materials = data["materials"]
        if not isinstance(materials, list):
            raise PaperDataError("materials 应为量表列表。")
        out["materials"] = []
        for index, item in enumerate(materials, 1):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                raise PaperDataError(f"第 {index} 个量表缺少名称。")
            if any(isinstance(item.get(k), (list, dict)) for k in ("items", "alpha", "source")):
                raise PaperDataError(f"第 {index} 个量表的题数、系数和来源应为单个值。")
            out["materials"].append({
                **item, **{k: str(item[k]) if item.get(k) is not None else ""
                           for k in ("name", "items", "alpha", "source")},
            })
    if not out:
        raise PaperDataError("未发现可导入的方法字段。Excel 请使用「基本信息」「量表」或「讨论」工作表。")
    return out


def literature_rows(rows):
    """保留作者顺序，避免把 false、0、空值或一串作者逐字解释为其他含义。"""
    if not isinstance(rows, list) or not rows:
        raise PaperDataError("请提供至少一条文献。JSON 需要使用列表。")
    result = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("title"), str) or not row["title"].strip():
            raise PaperDataError(f"第 {index} 条文献缺少标题。")
        entry = dict(row)
        authors = row.get("authors", [])
        if isinstance(authors, str):
            authors = re.split(r"[;；]|\s+and\s+", authors, flags=re.I)
        entry["authors"] = text_list(authors, f"第 {index} 条文献的作者")
        for key in ("key", "title", "year", "journal", "volume", "issue", "pages", "doi", "relevance"):
            value = row.get(key)
            if isinstance(value, (list, dict)):
                raise PaperDataError(f"第 {index} 条文献的 {key} 应为单个值。")
            entry[key] = str(value).strip() if value is not None else ""
        flag = str(entry.get("is_chinese", "")).lower().strip()
        if flag in {"", "none"}:
            entry["is_chinese"] = bool(re.search("[一-鿿]", entry["title"] + "".join(entry["authors"])))
        elif flag in {"0", "false", "否", "no"}:
            entry["is_chinese"] = False
        elif flag in {"1", "true", "是", "yes"}:
            entry["is_chinese"] = True
        else:
            raise PaperDataError(f"第 {index} 条文献的 is_chinese 需要填写 true 或 false。")
        result.append(entry)
    return result
