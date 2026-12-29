"""只从回归实际拟合结果生成答辩依据，旧记录缺项时明确保留缺口。"""
from .qa_fields import count, get, number, p, rows, valid

REGRESSION_TESTS = ("linear_regression", "multiple_regression", "hierarchical_regression")


def _step_notes(result):
    items = []
    for i, row in enumerate(rows(get(result, "block_tests")), 1):
        step = f"第 {i} 层"
        if row.get("进入变量"):
            step += "加入 " + str(row["进入变量"])
        change = row.get("ΔR²")
        step += f"，ΔR² = {change:.4f}" if valid(change) else "，未记录解释量增量"
        f, prob = row.get("ΔF"), p(row.get("ΔF p"))
        if valid(f) and f >= 0 and prob:
            step += f"，ΔF = {number(f)}，{prob}。"
        else:
            step += "，未提供有效的增量检验，不能据此判定显著性。"
        items.append(step)
    return "".join(items) or "未记录各层结果，不能从最终模型推断各层贡献。"


def regression_evidence(method, result):
    n = get(result, "n_used")
    sample = [f"实际入模 N = {int(n)}" if count(n) and n else "未记录有效样本量"]
    dv = get(result, "dependent_var")
    if dv:
        sample.append(f"因变量为 {dv}")
    slopes = rows(get(result, "coef_table"))[1:]
    names = [str(row["变量"]) for row in slopes if row.get("变量")]
    if names:
        sample.append("预测变量为 " + "、".join(names))
    model = []
    for label, field in (("R²", "r_squared"), ("调整 R²", "adj_r_squared")):
        value = get(result, field)
        if valid(value):
            model.append(f"{label} = {value:.4f}")
    f, prob = get(result, "f_stat"), p(get(result, "f_p"))
    if valid(f) and f >= 0 and prob:
        model.append(f"整体 F = {number(f)}，{prob}")
    else:
        model.append("整体检验信息不足，不能推断显著性")
    evidence = {"sample_note": "，".join(sample) + "。", "model_note": "，".join(model) + "。"}
    if method == "linear_regression":
        slope = slopes[0] if len(slopes) == 1 else {}
        b, prob = slope.get("B"), p(slope.get("p"))
        if valid(b):
            evidence["slope"] = f"斜率 B = {number(b)}" + (f"，{prob}。" if prob else "，没有可核实的系数检验。")
        else:
            evidence["slope"] = "没有记录可核实的斜率。"
    if method == "hierarchical_regression":
        evidence["steps"] = _step_notes(result)
    if method == "multiple_regression":
        vif = [f"{row['变量']} 的 VIF = {number(row['VIF'])}"
               for row in rows(get(result, "vif_table"))
               if row.get("变量") and valid(row.get("VIF")) and row["VIF"] > 0]
        evidence["vif"] = "，".join(vif) + "。" if vif else "目前没有可核实的 VIF 数值。"
    return evidence
