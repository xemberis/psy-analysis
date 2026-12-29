"""Report the fitted omnibus group comparison once, before display rounding."""
import math
from decimal import Decimal
from numbers import Real

import pandas as pd

from src.analysis.group_sample import group_number, group_p_text


def _get(result, field):
    return result.get(field) if isinstance(result, dict) else getattr(result, field, None)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _stat(result, *names):
    return next((v for key in names if _finite(v := _get(result, key))), None)


def partial_eta(result):
    value = _stat(result, "partial_eta2", "eta_squared")
    if value is None and str(_get(result, "effect_size_name")).startswith("η²p"):
        value = _stat(result, "effect_size")
    return value if value is not None and 0 <= value <= 1 else None


def ancova_test(result, *, en=False):
    f = _stat(result, "f_statistic", "F")
    p = _stat(result, "p_value", "p")
    if f is None or f < 0 or p is None or not 0 <= p <= 1:
        return ""
    df1, df2 = (_stat(result, key) for key in ("df_between", "df_within"))
    stat = "F"
    if all(v and v > 0 and int(v) == v for v in (df1, df2)):
        stat += f"({int(df1)}, {int(df2)})"
    level = _get(result, "confidence_level")
    prob = group_p_text(p, 4)
    verdict = ""
    if _finite(level) and 0 < level < 1:
        cutoff = float(Decimal(1) - Decimal(str(level)))
        if p != cutoff and round(float(p), 4) == cutoff:
            prob = f"p {'<' if p < cutoff else '>'} {cutoff:g}"
        if en:
            finding = "significant" if p < cutoff else "not significant"
            verdict = f"At {100*level:g}% confidence, the adjusted group difference was {finding}. "
        else:
            finding = "显著" if p < cutoff else "未达显著"
            verdict = f"按 {100*level:g}% 置信水平，调整后的组间差异{finding}。"
    eta = partial_eta(result)
    effect = f", η²p = {group_number(eta, 4)}" if eta is not None else ""
    return verdict + f"{stat} = {group_number(f, 4)}, {prob}{effect}" + ("." if en else "。")


def ancova_means(result):
    frame = _get(result, "coef_table")
    if isinstance(frame, pd.DataFrame) and frame.columns.is_unique:
        frame = frame.to_dict("records")
    targets = _get(result, "covariate_means")
    if not isinstance(targets, dict) or not targets or not all(map(_finite, targets.values())):
        return "缺少协变量调整位置，请核对原始模型。"
    if not isinstance(frame, list) or not frame:
        return "未提供调整后均值。"
    at = "、".join(f"{key} = {group_number(val)}" for key, val in targets.items())
    items = []
    for row in frame[:6]:
        if (not isinstance(row, dict) or not _finite(row.get("调整后均值"))
                or not isinstance(row.get("组别"), str)):
            return "调整均值记录不完整。"
        items.append(f"{row['组别']} 组 {group_number(row['调整后均值'])}")
    more = f"（这里只列前六组，共 {len(frame)} 组）" if len(frame) > 6 else ""
    warning = _get(result, "warning")
    return (f"把协变量固定在全样本均值（{at}）时，调整后均值为" + "、".join(items)
            + more + "。" + (warning if isinstance(warning, str) else ""))


def ancova_evidence(result, covariates):
    n = _stat(result, "n_used")
    sample = f"本次模型使用 N = {int(n)}。" if n and n > 0 and n == int(n) else "未提供模型有效样本量。"
    if isinstance(covariates, (list, tuple)) and covariates and all(isinstance(c, str) for c in covariates):
        model = "本次模型的协变量为" + "、".join(covariates) + "。"
    else:
        model = "请核对本次纳入的协变量。"
    return dict(ancova_model=model, ancova_sample=sample, ancova_means=ancova_means(result),
                ancova_test=ancova_test(result) or "未提供完整的组间检验统计量。")
