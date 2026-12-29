"""按实际频数表核对卡方检验，避免从警告文本推断假设是否满足。"""
import math

import numpy as np
import pandas as pd

from src.analysis.chi_square import small_expected_mask
from src.analysis.group_sample import group_interval
from .qa_fields import count, get, number, p, valid


CATEGORICAL_TESTS = ("chi_square_independence", "chi_square_gof")


def _cells(values, n, unit):
    if (not values or not all(valid(x) and x > 0 for x in values)
            or not math.isclose(math.fsum(values), n, rel_tol=1e-10)):
        return "没有完整的期望频数，需核对原表。"
    low = int(small_expected_mask(values).sum())
    if low:
        return f"期望频数在 {len(values)} 个{unit}中有 {low} 个小于 5。请核对渐近近似是否适合。"
    return f"{len(values)} 个{unit}均不低于 5。仍需单独确认观测是否独立。"


def _counts(result, gof):
    table = get(result, "contingency_table")
    unavailable = ("未提供可用的观测频数。", "没有完整的期望频数，需核对原表。", "未提供期望比例。")
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique or table.empty:
        return unavailable
    if gof:
        if "观测频数" not in table or len(table) < 2:
            return unavailable
        observed = list(table["观测频数"])
    else:
        if min(table.shape) < 2 or not table.index.is_unique:
            return unavailable
        observed = list(table.to_numpy().flat)
    if not all(count(v) for v in observed):
        return unavailable
    n = sum(int(x) for x in observed)
    if not n:
        return unavailable
    sample = f"有效观测共 {n} 条。"
    if gof:
        values = list(table.get("期望频数", []))
        ratios = list(table.get("期望比例", []))
        note = unavailable[2]
        if (len(ratios) == len(values) == len(table) and "类别" in table
                and all(valid(x) and 0 < x < 1 for x in ratios)
                and math.isclose(math.fsum(ratios), 1., rel_tol=1e-10)
                and all(valid(v) and math.isclose(x*n, v, rel_tol=1e-10) for x, v in zip(ratios, values))):
            names = list(table["类别"])
            preview = "、".join(f"{a} {100*v:.6g}%" for a, v in zip(names[:6], ratios[:6]))
            note = f"表内期望比例为 {preview}。" if len(names) <= 6 else f"前六类的期望比例为 {preview}，其余见原表。"
        return sample, _cells(values, n, "类别"), note
    left, right = table.index.name, table.columns.name
    if left is not None and right is not None:
        sample += f"列联表按「{left}」和「{right}」交叉计数。"
    expected = get(result, "expected_table")
    values = []
    if (isinstance(expected, pd.DataFrame) and expected.shape == table.shape
            and expected.index.is_unique and expected.columns.is_unique):
        aligned = expected.reindex_like(table).to_numpy()
        values = list(aligned.flat)
        if all(valid(x) for x in values):
            actual = table.to_numpy(dtype=float)
            implied = np.outer(actual.sum(axis=1), actual.sum(axis=0)) / n
            if not np.allclose(aligned.astype(float), implied, atol=1e-10, rtol=1e-10):
                values = []
    return sample, _cells(values, n, "单元格"), ""


def categorical_evidence(kind, result):
    gof = kind == "chi_square_gof"
    sample, expected, ratio = _counts(result, gof)
    stat, df, prob = get(result, "chi_sq"), get(result, "df"), p(get(result, "p_value"))
    inference = "未提供完整的卡方检验结果。"
    if valid(stat) and stat >= 0 and count(df) and df > 0 and prob:
        inference = f"χ²({int(df)}) = {number(stat)}，{prob}。"
        if not gof and get(result, "yates_corrected") is True:
            inference = "本次检验采用 Yates 连续性校正。" + inference
    name = "Cohen's w" if gof else "Cramér's V"
    es = get(result, "effect_size")
    effect = "未提供可用的效应量。"
    if valid(es) and es >= 0 and (gof or es <= 1):
        effect = f"{name} = {number(es)}。"
        low, high = get(result, "effect_size_ci_lower"), get(result, "effect_size_ci_upper")
        if valid(low) and valid(high) and 0 <= low <= high and (gof or high <= 1):
            effect += f"效应量区间为 {group_interval(low, high)}。"
        else:
            effect += "效应量区间未提供。"
    return dict(sample_note=sample, expected_note=expected, ratio_note=ratio,
                test_result=inference, effect_note=effect)
