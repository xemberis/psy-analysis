"""方差分析答辩只复述已记录的检验和比较，不把缺失的统计量当作零。"""
from math import comb

from src.analysis.group_sample import group_interval
from .qa_fields import count, get, number, p, rows, valid


ANOVA_TESTS = ("one_way_anova", "welch_anova", "two_way_anova", "repeated_anova")


def _size(n, unit="行"):
    return f"实际纳入 {int(n)} {unit}。" if count(n) and n >= 2 else "未提供有效样本量。"


def _f(f, df1, df2, prob):
    if not valid(f) or f < 0 or not p(prob):
        return "未提供可核对的 F 和 p 值。"
    df = f"({df1:.5g}, {df2:.5g})" if all(valid(v) and v > 0 for v in (df1, df2)) else ""
    return f"F{df} = {number(f)}，{p(prob)}。"


def _eta(value, label="η²", low=None, high=None, level=None):
    if not valid(value) or not 0 <= value <= 1:
        return f"未提供有效的{label}。"
    text = f"{label} = {number(value)}。"
    if (valid(low) and valid(high) and 0 <= low <= high <= 1 and valid(level) and 0 < level < 1):
        text += f"{100*level:.10g}% 置信区间为 {group_interval(low, high)}。"
    return text


def _comparisons(table, *, stratified=False):
    records = rows(table)
    if not records:
        return "没有分层比较表。" if stratified else "没有事后比较表。"
    methods = ("Holm",) if stratified else ("Tukey HSD", "Games-Howell")
    found = [m for m in methods if any(f"p ({m})" in row for row in records)]
    if len(found) != 1:
        return "未识别唯一的校正方法，请核对原表。"
    method = found[0]
    probs = [row.get(f"p ({method})") for row in records]
    usable = [v for v in probs if p(v)]
    if not usable:
        return f"{method} 列没有可用的校正概率。"
    size = len(usable)
    hits = sum(v < .05 for v in usable)
    label = "各层内" if stratified else ""
    return f"{label}{method} 校正概率共 {len(probs)} 项，有效 {size} 项，其中 {hits} 项小于 .05。"


def _oneway(result):
    main = get(result, "oneway_stats")
    k = get(main, "k")
    note = _size(get(main, "n"))
    if count(k) and k >= 2:
        note += f"共 {int(k)} 组，两两比较最多 {comb(int(k), 2)} 对。"
    else:
        note += "未提供有效组数。"
    prob = p(get(get(result, "assumption_homogeneity"), "p_value"))
    checks = f"Levene 检验的 {prob}。" if prob else "未提供可用的方差齐性检验结果。"
    return dict(
        sample_note=note, checks=checks,
        test_result=_f(get(main, "F"), get(main, "df1"), get(main, "df2"), get(main, "p")),
        comparisons=_comparisons(get(result, "post_hoc")),
        effect_note=_eta(get(main, "eta2", get(result, "effect_size")), low=get(main, "eta_low"),
                         high=get(main, "eta_high"), level=get(main, "confidence")),
    )


def _factorial(result):
    table = rows(get(result, "table"))
    terms = {r.get("term"): r for r in rows(get(result, "factorial_stats"))}
    labels = {r.get("效应"): r.get("来源") for r in table}
    residual = terms.get("error", {})
    stats, effects = [], []
    for key in ("A", "B", "AB"):
        row = terms.get(key)
        if not row:
            continue
        label = labels.get(key) or {"A": "因素 A", "B": "因素 B", "AB": "交互项"}[key]
        stats.append(f"「{label}」" + _f(row.get("F"), row.get("df"), residual.get("df"), row.get("p")))
        effects.append(f"「{label}」" + _eta(row.get("eta"), "偏 η²", row.get("low"), row.get("high"),
                                           get(result, "confidence_level")))
    return dict(
        sample_note=_size(residual.get("n")), effect_note="".join(effects) or "未提供分项效应量。",
        test_result="".join(stats) or "未提供分项检验。",
        comparisons=_comparisons(get(result, "simple_effects"), stratified=True),
    )


def _repeated(result):
    table = rows(get(result, "table"))
    first, error = (table + [{}, {}])[:2]
    d1, d2, prob = first.get("df"), error.get("df"), first.get("p")
    note = _size(get(result, "n_subjects"), "名被试")
    sph = get(result, "sphericity")
    if count(d1) and d1 >= 1:
        note += f"每名被试有 {int(d1)+1} 个水平。"
    two_levels = count(d1) and d1 == 1
    if two_levels:
        checks = "仅有两个水平，无需检验球形性。"
    elif p(get(sph, "p")):
        checks = f"球形性检验的 {p(get(sph, 'p'))}。"
    else:
        checks = "未提供可用的球形性检验结果。"
    corrected = rows(get(result, "corrected_table"))
    prefix = ""
    if corrected:
        row = corrected[0]
        method = row.get("校正方法")
        if (method in ("Greenhouse-Geisser", "Huynh-Feldt") and p(row.get("校正p"))
                and all(valid(row.get(k)) and row[k] > 0 for k in ("校正df1", "校正df2"))):
            prefix = f"采用 {method} 校正，"
            d1, d2, prob = row.get("校正df1"), row.get("校正df2"), row.get("校正p")
        else:
            prob = None
    elif not two_levels and get(sph, "passed") is not True:
        # 与检验引擎一致。无法检验球形性时也需要校正，不用原始 p 顶替。
        prob = None
    return dict(
        sample_note=note, checks=checks, test_result=prefix + _f(first.get("F"), d1, d2, prob),
        effect_note=_eta(first.get("η²G"), "广义 η²", get(result, "ci_lower"), get(result, "ci_upper"),
                         get(result, "confidence_level")),
    )


def anova_evidence(kind, output):
    result = output.get("result")
    if kind == "two_way_anova":
        return _factorial(result)
    if kind == "repeated_anova":
        return _repeated(result)
    return _oneway(result)
