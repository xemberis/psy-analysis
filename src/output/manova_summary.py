"""Report only explicitly named multivariate tests, without rounding before comparison."""
from decimal import Decimal
from math import isfinite
from numbers import Real

import pandas as pd

from src.analysis.group_sample import group_number, group_p_text


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _field(row, *keys):
    return next((v for key in keys if _finite(v := row.get(key))), None)


def primary_row(result):
    frame = getattr(result, "multivariate_tests", None)
    if isinstance(frame, pd.DataFrame) and not frame.empty:
        for token, label in (("wilks", "Wilks' Λ"), ("pillai", "Pillai's trace")):
            for idx, row in frame.iterrows():
                if token in str(row.get("检验", row.get("Test", idx))).lower():
                    return label, row
    return "Wilks' Λ", {"统计量": getattr(result, "wilks_lambda", None),
                        "p": getattr(result, "p_value", None), "F": getattr(result, "f_value", None)}


def manova_summary(result, *, en=False, variables=None):
    variables = variables or {}
    controls = getattr(result, "covariates", None) or variables.get("covariates", [])
    adjusted = bool(controls) or getattr(result, "test_type", "") == "mancova"
    title = "MANCOVA" if adjusted else "MANOVA"
    n = getattr(result, "n_obs", None)
    if _finite(n) and n > 0:
        title += f" (N = {int(n)})"
    group = getattr(result, "group_name", None) or (variables.get("independent") or [""])[0]
    measures = getattr(result, "dependent_vars", None) or variables.get("dependent", [])
    if group and measures:
        title += f" [{group} / {', '.join(measures)}]"
    if controls:
        title += (" adjusted for " if en else "，控制") + ", ".join(controls)
    name, row = primary_row(result)
    value = _field(row, "统计量", "Value", "Wilks' λ", "value")
    prob = _field(row, "p", "Pr > F", "p_value")
    f = _field(row, "F", "F Value", "f")
    level = getattr(result, "confidence_level", None)
    if value is None or prob is None or not 0 <= prob <= 1 or f is None or f < 0:
        return title + (". Joint test unavailable." if en else "。缺少完整的具名多元检验结果。")
    prob_text = group_p_text(prob, 4)
    if _finite(level) and 0 < level < 1:
        alpha = float(Decimal(1) - Decimal(str(level)))
        if round(float(prob),4) == alpha and prob != alpha:
            prob_text = f"p {'<' if prob < alpha else '>'} {alpha:g}"
        if en:
            title += f". At {level*100:g}% confidence, the joint group test was "
            title += "significant" if prob < alpha else "not significant"
        else:
            title += f"。按 {level*100:g}% 置信水平，组间联合检验"
            title += "显著" if prob < alpha else "未达显著"
    num = _field(row, "假设 df", "Num DF")
    den = _field(row, "误差 df", "Den DF")
    df = f"({num:g}, {den:.6g})" if num and den else ""
    return (title + (". " if en else "。") + f"{name} = {group_number(value,4)}, F{df} = {group_number(f,4)}, "
            + prob_text + ("." if en else "。"))


def manova_tables(result):
    kind = "协方差" if result.test_type == "mancova" else "方差"
    frames = {"多元检验": getattr(result, "multivariate_tests", None),
              f"逐项{kind}分析（未校正）": getattr(result, "univariate_tests", None)}
    if getattr(result, "box_m", None):
        frames["Box's M（原始测量）"] = pd.DataFrame([result.box_m])
    return {k: v for k,v in frames.items() if isinstance(v,pd.DataFrame) and not v.empty}
