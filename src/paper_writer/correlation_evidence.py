"""相关答辩的摘要和逐对示例。只读已计算矩阵，每对只统计一次。"""
from itertools import combinations
from math import comb

import pandas as pd

from src.analysis.group_sample import group_interval
from src.output.correlation_audit import probability_text
from .qa_fields import count, get, number, valid


CORRELATION_TESTS = ("pearson_corr", "spearman_corr", "partial_corr", "point_biserial")
_DETAIL_LIMIT = 6


def _matrix(frame, labels):
    if isinstance(frame, pd.DataFrame) and frame.index.is_unique and frame.columns.is_unique:
        return frame.reindex(index=labels, columns=labels).to_numpy()
    return None


def _probability(value):
    return valid(value) and 0 <= value <= 1


def _p_text(label, value):
    formatted = probability_text(value)
    return label + (" " if formatted.startswith("<") else " = ") + formatted


def _detail(pair, coefficient, symbol, raw, adjusted, interval):
    if not valid(coefficient) or not -1 <= coefficient <= 1:
        return pair + "，相关系数无法估计。"
    pieces = [pair, f"{symbol} = {number(coefficient)}"]
    if _probability(raw):
        pieces.append(_p_text("原始 p", raw))
    if _probability(adjusted):
        pieces.append(_p_text("Holm 校正 p", adjusted))
    low, high, level = interval
    if (valid(low) and valid(high) and -1 <= low <= high <= 1 and valid(level) and 0 < level < 1):
        pieces.append(f"{level*100:.10g}% 置信区间 {group_interval(low, high)}")
    return "，".join(pieces) + "。"


def correlation_evidence(kind, result):
    evidence = dict(
        sample_note="未提供可核对的相关矩阵。", pair_details="未提供逐对结果。",
        adjustment="未提供可核对的多重比较校正结果。", coding="未提供实际二分类编码。",
    )
    matrix = get(result, "raw_corr_matrix")
    if matrix is None:
        matrix = get(result, "corr_matrix")
    binary = kind == "point_biserial"
    partial = kind == "partial_corr"
    rank = kind == "spearman_corr" or (partial and get(result, "test_type") == "partial_spearman")
    symbol = "rpb" if binary else ("ρ" if rank else "r")
    if (not isinstance(matrix, pd.DataFrame) or len(matrix.columns) < 2 or
            not matrix.columns.is_unique or not matrix.index.is_unique or
            set(matrix.index) != set(matrix.columns) or (binary and len(matrix.columns) != 2)):
        return evidence
    labels = list(matrix.columns)
    levels = get(result, "binary_levels")
    if binary and isinstance(levels, (list, tuple)) and len(levels) == 2:
        evidence["coding"] = f"本次采用 {labels[1]}（0 = {levels[0]}，1 = {levels[1]}）。"
    r = _matrix(matrix, labels)
    n = _matrix(get(result, "n_matrix"), labels)
    raw = get(result, "raw_p_matrix")
    raw = _matrix(raw if raw is not None else get(result, "p_matrix"), labels)
    adjusted = None if binary else _matrix(get(result, "adjusted_p_matrix"), labels)
    low = _matrix(get(result, "ci_low_matrix"), labels)
    high = _matrix(get(result, "ci_high_matrix"), labels)
    level = get(result, "confidence_level")

    total = comb(len(labels), 2)
    usable = tested = hits = 0
    details = []
    for i, j in combinations(range(len(labels)), 2):
        coefficient = r[i, j]
        corrected = adjusted[i, j] if adjusted is not None else None
        if valid(coefficient) and -1 <= coefficient <= 1:
            usable += 1
            if _probability(corrected):
                tested += 1
                hits += int(corrected < .05)
        if len(details) >= _DETAIL_LIMIT:
            continue
        size = n[i, j] if n is not None else None
        note = f"N = {int(size)}" if count(size) else "未提供有效 N"
        if partial:
            controls = [str(name) for idx, name in enumerate(labels) if idx not in (i, j)]
            note += "，控制 " + "、".join(controls) if controls else "，无其他控制变量"
        pair = f"{labels[i]}与{labels[j]}（{note}）"
        interval = (low[i, j] if low is not None else None, high[i, j] if high is not None else None, level)
        details.append(_detail(pair, coefficient, symbol, raw[i, j] if raw is not None else None,
                               corrected, interval))
    evidence["sample_note"] = f"共 {total} 对变量，其中 {usable} 对可估计相关系数。"
    if tested:
        evidence["adjustment"] = f"有 {tested} 对记录了 Holm 校正 p，其中 {hits} 对小于 .05。"
    if total > len(details):
        details.append(f"按原列顺序列出前 {len(details)} 对，其余 {total-len(details)} 对请查逐对结果表。")
    evidence["pair_details"] = "\n\n".join(details)
    return evidence
