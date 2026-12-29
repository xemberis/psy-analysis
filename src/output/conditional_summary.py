"""Report the recorded conditional indirect effects, separating indices from contrasts."""
from math import isfinite
from numbers import Real

import pandas as pd

from src.analysis.group_sample import group_interval, group_number
from .mediation_summary import bootstrap_count


def _valid(row, key):
    def finite(v):
        return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
    if not all(finite(row.get(k)) for k in [key, "CI下限", "CI上限"]) or row["CI下限"] > row["CI上限"]:
        return False
    count = row.get("Bootstrap n")
    if "Bootstrap n" in row and not (finite(count) and count >= 2 and float(count).is_integer()):
        return False
    if "尝试次数" in row:
        attempted = row["尝试次数"]
        if not (finite(count) and finite(attempted) and attempted >= count and float(attempted).is_integer()):
            return False
    return True


def _excludes(row):
    return row["CI下限"] > 0 or row["CI上限"] < 0


def index_label(result):
    table = getattr(result, "imm_table", None)
    if isinstance(table, pd.DataFrame) and len(table) == 1:
        name = table.iloc[0].get("指标")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return ""


def index_title(result):
    name = index_label(result)
    if name.startswith("条件间接效应差"):
        return "条件间接效应差"
    if name.startswith("IMM") or name.startswith("有调节中介指数"):
        return "有调节中介指数"
    return "调节中介效应"


def checked_table(result, *, index):
    """Correct obsolete decisions only in the presentation copy."""
    field = "imm_table" if index else "conditional_indirect"
    key = "估计值" if index else "条件间接效应 (β)"
    source = getattr(result, field, None)
    if not isinstance(source, pd.DataFrame) or source.empty:
        return None
    table = source.copy()
    title = index_title(result)
    def decision(row):
        if not _valid(row, key) or (index and not index_label(result)):
            return "无法计算"
        if index:
            return title + ("显著" if _excludes(row) else "未达显著")
        return "✅ 显著" if _excludes(row) else "⚠ 不显著"
    table["判断"] = [decision(row) for row in table.to_dict("records")]
    return table


def index_estimate(result):
    label = index_label(result)
    if label:
        row = result.imm_table.iloc[0]
        if _valid(row, "估计值"):
            return dict(name=label, value=float(row["估计值"]),
                        ci_low=float(row["CI下限"]), ci_high=float(row["CI上限"]))
    return None


def conditional_verdict(result, *, en=False):
    estimate = index_estimate(result)
    if not estimate:
        return "The interval is unavailable." if en else "调节中介效应区间无法计算，请核对原始记录。"
    significant = estimate["ci_low"] > 0 or estimate["ci_high"] < 0
    if en:
        text = "The interval excludes zero." if significant else "The interval includes zero."
    else:
        text = index_title(result) + ("区间不含零。" if significant else "区间含零。")
    if "+1SD - -1SD" in estimate["name"]:
        text += (" This two-point contrast does not test the whole curve." if en else
                 "该差值只比较正负一个标准差处的效应，不能判断整条曲线的整体调节效应。")
    return text


def conditional_summary(result, *, en=False):
    table = getattr(result, "model_summary", None)
    model = ""
    if isinstance(table, pd.DataFrame) and {"指标", "值"}.issubset(table):
        rows = table.loc[table["指标"] == "PROCESS 模型", "值"]
        if len(rows) == 1:
            model = str(rows.iloc[0])
    index = getattr(result, "imm_table", None)
    row = index.iloc[0] if isinstance(index, pd.DataFrame) and len(index) == 1 else {}
    confidence = getattr(result, "confidence_level", None)
    level = row.get("置信水平")
    if not isinstance(level, str) or not level.strip():
        if isinstance(confidence, Real) and 0 < confidence < 1:
            level = f"{100*confidence:g}%"
        else:
            level = "Level unrecorded" if en else "置信水平未记录"
    method = row.get("区间方法")
    if not isinstance(method, str) or not method.strip():
        method = {"bc": "偏差校正", "percentile": "百分位"}.get(getattr(result, "bootstrap_method", None), "")
    if en:
        method = {"偏差校正": "Bias-corrected", "百分位": "Percentile"}.get(method, method)
    count = bootstrap_count(index, en=en) if index_estimate(result) else ""
    title = "Moderated mediation" if en else "有调节的中介效应分析"
    lines = [" · ".join(v for v in [title, model, method, count] if v)]
    estimate = index_estimate(result)
    if estimate:
        label = estimate["name"]
        if en:
            label = label.replace("条件间接效应差", "Conditional indirect effect difference").replace(
                "有调节中介指数", "Index of moderated mediation")
        limits = group_interval(estimate["ci_low"], estimate["ci_high"])
        lines.append(f"{label} = {group_number(estimate['value'])}, {level} Bootstrap CI {limits}")
    lines.append(conditional_verdict(result, en=en))
    conditions = checked_table(result, index=False)
    if conditions is None:
        lines.append("No conditional effects recorded." if en else "未记录各水平的条件间接效应。")
        return "\n".join(lines)
    column = next((c for c in conditions if str(c).endswith(" 水平")), None)
    for row in conditions.to_dict("records"):
        name = row.get(column)
        if not isinstance(name, str) or not name.strip() or row["判断"] == "无法计算":
            lines.append("A conditional interval is unavailable." if en else "部分条件间接效应区间无法计算。")
            continue
        limits = group_interval(row["CI下限"], row["CI上限"])
        recorded = row.get("置信水平")
        cond_level = recorded if isinstance(recorded, str) and recorded.strip() else level
        if en:
            column_label = str(column).removesuffix(" 水平") + " level"
            name = {"低 (-1SD)": "Low (-1 SD)", "均值 (M)": "Mean", "高 (+1SD)": "High (+1 SD)"}.get(name, name)
        else:
            column_label = column
        lines.append(f"{column_label} {name}, β = {group_number(row['条件间接效应 (β)'])}, {cond_level} CI {limits}")
    return "\n".join(lines)
