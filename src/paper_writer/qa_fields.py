"""答辩中的数值字段。旧版导出为字典，新版也可直接传分析结果。"""
import math
from numbers import Real

from src.analysis.group_sample import group_number, group_p_text


def get(record, key, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def valid(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def number(value):
    return group_number(0 if value == 0 else value)


def p(value):
    return group_p_text(value, 4) if valid(value) and 0 <= value <= 1 else ""


def count(value):
    return valid(value) and value >= 0 and int(value) == value


def rows(frame):
    """结果表可能来自运行时 DataFrame，也可能来自导出的记录列表。"""
    if isinstance(frame, list):
        return [row for row in frame if isinstance(row, dict)]
    if hasattr(frame, "columns") and frame.columns.is_unique:
        return frame.to_dict("records")
    return []
