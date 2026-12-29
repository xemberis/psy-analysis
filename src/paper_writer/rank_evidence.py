"""四种秩检验的实际样本、推断和效应量，支持旧版记录列表。"""
from .qa_fields import count, get, number, p, rows, valid
from src.analysis.method_catalog import resolve_method_id

RANK_TESTS = ("mann_whitney", "wilcoxon", "kruskal_wallis", "friedman")
_STAT = {"mann_whitney": "U", "wilcoxon": "W", "kruskal_wallis": "H", "friedman": "χ²"}
_EFFECT = {"mann_whitney": "r", "wilcoxon": "匹配对秩双列相关",
           "kruskal_wallis": "η²H", "friedman": "Kendall's W"}
_METHOD = {"exact": "精确分布", "permutation": "精确置换检验", "sign_flip": "精确符号翻转检验",
           "asymptotic": "渐近正态近似", "chi_square": "渐近卡方近似"}


def _sample(kind, groups):
    unavailable = "未记录可核实的样本数。"
    ns = [g.get("N") for g in groups]
    if not ns or not all(count(n) and n > 0 for n in ns):
        return unavailable
    if kind in ("mann_whitney", "kruskal_wallis"):
        if len(ns) < 2 or (kind == "mann_whitney" and len(ns) != 2):
            return unavailable
        sizes = [f"{row.get('组别', i+1)} 组 {int(row['N'])}" for i, row in enumerate(groups[:6])]
        return f"有效 N = {int(sum(ns))}，" + "、".join(sizes) + ("（仅列前六组）。" if len(ns)>6 else "。")
    if len(set(ns)) != 1:
        return unavailable
    n = int(ns[0])
    if kind == "friedman":
        return f"完整样本 N = {n}，共 {len(ns)} 个条件。" if len(ns) >= 3 else unavailable
    used = groups[0].get("检验有效N")
    if (len(ns) < 2 or not count(used) or used > n or used < 1
            or any(g.get("检验有效N") != used for g in groups)):
        return f"完整配对 {n} 对，未记录可核实的非零差对数。"
    return f"完整配对 {n} 对，排除零差 {n-int(used)} 对，检验有效 n = {int(used)}。"


def _dunn(table):
    pairs = rows(table)
    if not pairs:
        return "未记录 Dunn 两两比较，不能指定具体哪些组有差异。"
    candidates = [k for k in pairs[0] if isinstance(k, str) and k.startswith("p (")
                  and k.endswith(")") and k != "p (未校正)"]
    if len(candidates) > 1:
        return "Dunn 表有多个校正列，需先确认本次检验采用的列。"
    key = candidates[0] if candidates else "p (未校正)"
    if any(not row.get("比较") or not p(row.get(key)) for row in pairs):
        return "Dunn 记录不完整，无法核对全部组对。"
    significant = sum(row[key] < .05 for row in pairs)
    label = key[3:-1]
    warning = "未控制多重比较错误率。" if not candidates else ""
    listed = "、".join(f"{r['比较']}（{p(r[key])}）" for r in pairs[:6])
    prefix = "仅列前六对" if len(pairs)>6 else "各对结果"
    return f"Dunn 比较采用{label}列，{significant}/{len(pairs)} 对低于 .05。{warning}{prefix}为{listed}。"


def rank_evidence(kind, result):
    recorded = get(result, "test_type")
    if recorded and resolve_method_id(str(recorded)) != kind:
        result = None
    detail = get(result, "calculation") or {}

    def field(key):
        return get(detail, key, get(result, key))

    groups = rows(get(result, "group_stats"))
    method = _METHOD.get(str(get(result, "p_method")), "未记录概率计算方式")
    stat, prob = field("statistic"), p(field("p_value"))
    test = (f"{_STAT[kind]} = {number(stat)}，{prob}（{method}）。"
            if valid(stat) and stat >= 0 and prob else "未记录完整的检验统计量及概率。")
    effect = field("effect_size")
    lower = -1 if kind == "wilcoxon" else 0
    comment = "未记录可核实的效应量。"
    label = get(result, "effect_size_name")
    if (valid(effect) and lower <= effect <= 1
            and (not label or label == _EFFECT[kind]
                 or (kind == "mann_whitney" and label == "r (|Z|/√N)"))):
        value = f"{effect:.4f}"
        if float(value) in (-1, 0, 1) and float(value) != effect:
            value = f"{float(effect)!r}"
        comment = f"{_EFFECT[kind]} = {value}。"
    if kind == "wilcoxon" and len(groups) >= 2 and all(g.get("测量") for g in groups[:2]):
        comment += f"按 {groups[0]['测量']} − {groups[1]['测量']} 计算差值。"
    evidence = {"rank_sample": _sample(kind, groups), "rank_result": test, "rank_effect": comment}
    if kind == "kruskal_wallis":
        evidence["rank_followup"] = _dunn(field("post_hoc"))
    if kind == "friedman":
        evidence["rank_followup"] = ("已有后续比较表，需核对方法与多重比较校正。"
                                     if rows(field("post_hoc")) else "未记录两两比较，不能指定哪些条件不同。")
    return evidence
