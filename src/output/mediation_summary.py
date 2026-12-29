"""中介分析的展示只读本次区间表，避免从四舍五入后的端点重新判断。"""

from math import isfinite
from numbers import Real

import pandas as pd

from src.analysis.group_sample import group_number, group_interval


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
    """仅从当前端点判断，避免旧快照结论覆盖更新后的区间。"""
    frame = result if isinstance(result, pd.DataFrame) else getattr(result, "bootstrap_ci", None)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    def verdict(row):
        if not _usable(row):
            return "无法计算"
        return "✅ 显著" if row["CI下限"] > 0 or row["CI上限"] < 0 else "⚠ 不显著"
    return frame.assign(判断=[verdict(row) for row in frame.to_dict("records")])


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


def interval_info(result, *, en=False):
    """Read the saved interval labels. Snapshots from earlier versions used 95% BC."""
    frame = result if isinstance(result, pd.DataFrame) else getattr(result, "bootstrap_ci", None)
    level = f"{100*getattr(result, 'confidence_level', .95):g}%"
    method = "百分位" if getattr(result, "bootstrap_method", "bc") == "percentile" else "偏差校正"
    if isinstance(frame, pd.DataFrame) and not frame.empty:
        level = str(frame.iloc[0].get("置信水平", level))
        method = str(frame.iloc[0].get("区间方法", method))
    if en:
        method = "Percentile" if method == "百分位" else "Bias-corrected"
    return level, method


def defense_intervals(result):
    """逐路径读取原始区间，不沿用快照里可能已过时的显著性标签。"""
    from src.analysis.bootstrap_interval import excludes_zero

    def read(key):
        return result.get(key) if isinstance(result, dict) else getattr(result, key, None)

    frame = read("bootstrap_ci")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return "未提供中介效应区间，无法判断。"
    lines = []
    for index, row in enumerate(frame.to_dict("records"), 1):
        name = row.get("效应")
        if not isinstance(name, str) or not name.strip():
            lines.append(f"第 {index} 行未提供路径名，无法判断。")
            continue
        valid, attempts = row.get("Bootstrap n"), row.get("尝试次数")
        counts_ok = all(
            key not in row or (_finite(row[key]) and float(row[key]).is_integer() and row[key] >= 2)
            for key in ("Bootstrap n", "尝试次数")
        )
        if (not _usable(row) or not counts_ok
                or (attempts is not None and valid is not None and attempts < valid)):
            lines.append(f"{name} 的区间或抽样记录无效，无法判断。")
            continue
        level = row.get("置信水平")
        if not isinstance(level, str) or not level.strip():
            confidence = read("confidence_level")
            level = f"{100*confidence:g}%" if _finite(confidence) and 0 < confidence < 1 else "置信水平未记录"
        method = row.get("区间方法")
        if not isinstance(method, str) or not method.strip():
            method = {"bc": "偏差校正", "percentile": "百分位"}.get(read("bootstrap_method"), "区间方法未记录")
        count = f"有效 {int(valid)} 次" if valid is not None else "有效次数未记录"
        if attempts is not None:
            count += f"，尝试 {int(attempts)} 次"
        lo, hi = row["CI下限"], row["CI上限"]
        decision = "区间不含零" if excludes_zero(lo, hi) else "区间含零"
        lines.append(f"{name}，β = {group_number(row['β'])}，{level} CI {group_interval(lo, hi)}，"
                     f"{decision}。Bootstrap {method}，{count}。")
    return "\n".join(lines)


def chain_verdict(result, *, en=False):
    """A saved verdict may predate a correction. Read the named chain interval."""
    matches = [row for row in valid_intervals(result)
               if row["效应"].strip().partition(" ")[0].rstrip(":：") == "Ind3"]
    if len(matches) != 1:
        return ("The chain interval is missing or ambiguous." if en else
                "缺少可唯一识别的链式路径 Ind3 区间，无法判断链式间接效应。")
    row = matches[0]
    excludes = row["CI下限"] > 0 or row["CI上限"] < 0
    if en:
        return "The Ind3 interval excludes zero." if excludes else "The Ind3 interval includes zero."
    return "链式路径 Ind3 区间不含零。" if excludes else "链式路径 Ind3 区间含零。"


def mediation_summary(result, *, en=False):
    rows = valid_intervals(result)
    if not rows:
        return "No valid mediation intervals recorded." if en else "缺少有效的中介效应区间，请复核数据或重新分析。"
    level, method = interval_info(result, en=en)
    count = bootstrap_count(result, en=en)
    heading = "Mediation analysis" if en else "中介效应分析"
    serial = getattr(result, "test_type", "") == "serial_mediation"
    if serial:
        heading = "Serial mediation (PROCESS Model 6)" if en else "链式中介效应分析（PROCESS Model 6）"
    title = f"{heading} ({count})" if count else heading
    lines = [title + (f". {method} bootstrap." if en else f"。区间使用{method}法。")]
    for row in rows:
        name = row["效应"]
        if en and name == "总间接效应":
            name = "Total indirect effect"
        lines.append(
            f"{name}, β = {group_number(row['β'])}, {level} CI {group_interval(row['CI下限'], row['CI上限'])}"
            + ("." if en else "。")
        )
    if len(rows) < len(result.bootstrap_ci):
        lines.append("Some intervals were unavailable." if en else "存在无法计算的区间，仅列出有效结果。")
    if serial:
        lines.append(chain_verdict(result, en=en))
        contrasts = valid_intervals(getattr(result, "contrasts", None))
        for row in contrasts:
            name = row["效应"].replace("对比 ", "Contrast ", 1) if en else row["效应"]
            lines.append(f"{name}, Δβ = {group_number(row['β'])}, {level} CI "
                         f"{group_interval(row['CI下限'], row['CI上限'])}" + ("." if en else "。"))
        if len(contrasts) != 3:
            lines.append("Some paired contrasts were unavailable." if en else "部分或全部路径对比无法计算。")
    if reason := getattr(result, "proportion_reason", ""):
        from src.analysis.mediation_share import share_note
        lines.append(share_note(reason, en=en))
    return "\n".join(lines)
