"""Rank-test reproduction settings. Never save group values or row identifiers."""
from .contrast_settings import _number
from .listwise_scripts import listwise_settings

_ADJUST = {"p (Holm-Bonferroni)": "holm", "p (Bonferroni)": "bonferroni",
           "p (FDR-BH)": "fdr", "p (未校正)": "none"}


def rank_settings(plan, output, method):
    fitted = output.get("result")
    meta = output.get("missing_meta") or {}
    policy = meta.get("strategy") or getattr(plan, "missing_strategy", None) or "listwise"
    if policy not in ("listwise", "pairwise", "mean_imputation", "drop_column"):
        raise ValueError("请核对秩检验缺失值处理方法。")
    adjust = getattr(plan, "mc_method", None) or "holm"
    if method == "kruskal_wallis" and getattr(fitted, "dunn_p_column", None):
        adjust = _ADJUST.get(fitted.dunn_p_column)
    if adjust not in _ADJUST.values():
        raise ValueError("请核对多重比较校正方式。")
    bounds = {}
    if policy == "mean_imputation":
        items = getattr(plan, "dependent_vars", None) or []
        if method in ("mann_whitney", "kruskal_wallis"):
            items = items[:1]
        for key, pair in (getattr(plan, "item_ranges", None) or {}).items():
            if key not in items:
                continue
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("秩检验测量范围无效。")
            lo, hi = map(_number, pair)
            if lo > hi:
                raise ValueError("测量范围的最小值大于最大值。")
            bounds[key] = [lo, hi]
    sample = getattr(plan, "rank_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
        group_stats = getattr(fitted, "group_stats", None)
        if group_stats is not None and "N" in group_stats and len(group_stats):
            if method in ("mann_whitney", "kruskal_wallis"):
                sample["sizes"] = [int(n) for n in group_stats["N"]]
                sample["n"] = sum(sample["sizes"])
                if getattr(fitted, "group_order", None):
                    sample["order"] = list(fitted.group_order)
            else:
                sample["n"] = int(group_stats["N"].iloc[0])
                if "检验有效N" in group_stats:
                    sample["nonzero"] = int(group_stats["检验有效N"].iloc[0])
    if not isinstance(sample, dict) or sample.get("invalid"):
        raise ValueError("秩检验样本设置无效。")
    for key in ("n", "nonzero"):
        if key in sample and (type(sample[key]) is not int or sample[key] < 1):
            raise ValueError("有效样本数无效。")
    if "sizes" in sample or "order" in sample:
        sizes = sample.get("sizes")
        if (not isinstance(sizes, list) or len(sizes) < 2
                or any(type(n) is not int or n < 1 for n in sizes) or sum(sizes) != sample.get("n")):
            raise ValueError("秩检验组数或组内样本数无效。")
        if "order" in sample:
            order = sample["order"]
            if (not isinstance(order, list) or any(type(x) is not int for x in order)
                    or sorted(order) != list(range(1, len(sizes)+1))):
                raise ValueError("秩检验分组顺序无效。")
    return dict(mc_method=adjust, missing_strategy=policy, item_ranges=bounds, rank_sample=sample)
