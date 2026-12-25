"""论文初稿只从已经保存的汇总读取数值，不重新进行检验或推断假设是否成立。"""

from __future__ import annotations

import math
from numbers import Real

import pandas as pd


def usable_output(output):
    return isinstance(output, dict) and not any(
        isinstance(item, dict) and item.get("severity") == "error"
        for item in (output.get("errors") or [])
    )


def method_name(key, output):
    return str(output.get("test_name_zh") or output.get("test_type") or key)


def _value(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        return f"{value:.6g}" if math.isfinite(value) else "—"
    return str(value).replace("\n", " ") if value is not None and value is not pd.NA else "—"


def _rows(frame, limit):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return []
    rows = []
    for index, row in frame.head(limit).iterrows():
        prefix = [] if isinstance(frame.index, pd.RangeIndex) else [_value(index)]
        parts = [f"{key} = {_value(value)}" for key, value in row.items() if _value(value)]
        rows.append("，".join([*prefix, *parts]) + "。")
    if len(frame) > limit:
        rows.append(f"共 {len(frame)} 行，此处按原表顺序摘录前 {limit} 行，完整结果见对应的分析汇总。")
    return rows


def _descriptive(output):
    frame = output.get("descriptive")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    columns = [c for c in ("变量", "组别", "N", "M", "SD") if c in frame]
    if not any(k in columns for k in ("N", "M", "SD")):
        return None
    return frame.loc[:, columns]


def _statistics(output):
    from src.output.result_tables import saved_details
    tables = saved_details(output)
    for key in (
        "检验样本记录", "t 检验结果", "逐对相关结果", "方差分析表", "校正后方差分析表",
        "非参数检验", "卡方检验结果", "信度结果", "效应量", "模型摘要", "回归系数", "分层检验",
        "Bootstrap 区间", "比值比",
    ):
        table = tables.get(key)
        if isinstance(table, pd.DataFrame) and not table.empty:
            yield key, table


def analysis_excerpt(key, output, *, short=False):
    """同一输入在即时生成与项目恢复后共用表名、检验值、校正与缺失口径。"""
    if not usable_output(output):
        return ""
    name = method_name(key, output)
    if short:
        for label, table in _statistics(output):
            if label in ("检验样本记录", "效应量"):
                continue
            return f"{name}（{label}首行）{_rows(table, 1)[0]}"
        first = _rows(_descriptive(output), 1)
        return f"描述统计（首行）{first[0]}" if first else ""
    lines = []
    desc = _rows(_descriptive(output), 4)
    if desc:
        lines.extend(["**描述统计**", *desc])
    for label, table in _statistics(output):
        lines.extend([f"**{label}**", *_rows(table, 6)])
    if not lines:
        return ""
    source = output.get("snapshot_id")
    heading = f"**{name}**" + (f"（快照 {source}）" if source else "")
    meta = output.get("missing_meta") or {}
    counts = [f"{label} {_value(meta[field])} 行" for field, label in (
        ("original_n", "原始输入"), ("rows_removed", "预处理排除"), ("n_after", "预处理后保留"),
    ) if meta.get(field) is not None]
    if counts:
        heading += "\n" + "，".join(counts) + "。各项检验的实际样本量见相应记录。"
    return "\n\n".join([heading, *lines])
