"""中介分析的展示只读本次区间表，避免从四舍五入后的端点重新判断。"""

from math import isfinite
from numbers import Real

import pandas as pd


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _usable(row):
    return (
        isinstance(row.get("效应"), str) and bool(row["效应"])
        and all(_finite(row.get(col)) for col in ("β", "CI下限", "CI上限"))
        and row["CI下限"] <= row["CI上限"]
        and ("Bootstrap n" not in row or (_finite(row["Bootstrap n"]) and row["Bootstrap n"] > 0))
    )


def interval_table(result):
    """旧快照可能将空区间标为不显著。只在展示副本更正，不改用户的记录。"""
    frame = getattr(result, "bootstrap_ci", None)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    invalid = [not _usable(row) for row in frame.to_dict("records")]
    if any(invalid):
        frame = frame.copy()
        frame.loc[invalid, "判断"] = "无法计算"
    return frame


def valid_intervals(result):
    frame = result if isinstance(result, pd.DataFrame) else getattr(result, "bootstrap_ci", None)
    if not isinstance(frame, pd.DataFrame):
        return []
    return [row for row in frame.to_dict("records") if _usable(row)]


def bootstrap_count(result, *, en=False):
    frame = result if isinstance(result, pd.DataFrame) else getattr(result, "bootstrap_ci", None)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return ""
    row = frame.iloc[0]
    valid, attempted = row.get("Bootstrap n"), row.get("尝试次数")
    if not _finite(valid) or valid < 1:
        return ""
    if _finite(attempted) and attempted >= valid:
        if en:
            return f"{int(valid)} valid bootstrap samples from {int(attempted)} attempts"
        return f"Bootstrap 有效 {int(valid)} 次，尝试 {int(attempted)} 次"
    return f"{int(valid)} bootstrap samples" if en else f"Bootstrap 记录 {int(valid)} 次"


def mediation_summary(result, *, en=False):
    rows = valid_intervals(result)
    if not rows:
        return "No valid mediation intervals recorded." if en else "缺少有效的中介效应区间，请复核数据或重新分析。"
    count = bootstrap_count(result, en=en)
    heading = "Mediation analysis" if en else "中介效应分析"
    title = f"{heading} ({count})" if count else heading
    lines = [title + ("." if en else "。")]
    for row in rows:
        name = row["效应"]
        if en and name == "总间接效应":
            name = "Total indirect effect"
        lines.append(
            f"{name}, β = {row['β']:.3f}, 95% CI [{row['CI下限']}, {row['CI上限']}]"
            + ("." if en else "。")
        )
    if len(rows) < len(result.bootstrap_ci):
        lines.append("Some intervals were unavailable." if en else "存在无法计算的区间，仅列出有效结果。")
    return "\n".join(lines)
