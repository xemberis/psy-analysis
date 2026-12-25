"""Versioned, data-free recipes for local analysis methods."""

import json
import math
from collections import Counter
from dataclasses import replace

from src.parser.intent_resolver import AnalysisPlan

MAX_RECIPE_SIZE = 128 * 1024
_MAX_STEPS = 40
_FORMAT = "psy-analysis-pipeline"
_METHODS = {
    "descriptive": (0, 0),
    "independent_ttest": (1, 1),
    "paired_ttest": (2, 0),
    "one_sample_ttest": (1, 0),
    "one_way_anova": (1, 1),
    "welch_anova": (1, 1),
    "pearson_corr": (2, 0),
    "spearman_corr": (2, 0),
    "partial_corr": (3, 0),
    "linear_regression": (1, 1),
    "multiple_regression": (1, 2),
    "cronbach_alpha": (2, 0),
    "split_half": (4, 0),
    "mann_whitney": (1, 1),
    "wilcoxon": (2, 0),
    "friedman": (3, 0),
}
_STRATEGIES = {"listwise", "pairwise", "mean_imputation", "drop_column"}


def _number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _column_name(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 200


def _columns(value) -> bool:
    return isinstance(value, list) and len(value) <= 100 and all(_column_name(v) for v in value)


def required_recipe_columns(plan: AnalysisPlan) -> list[str]:
    return list(dict.fromkeys([*plan.dependent_vars, *plan.independent_vars]))


def bind_recipe_columns(
    plans: list[AnalysisPlan], mapping: dict[str, str], columns: list[str]
) -> list[AnalysisPlan]:
    """Copy a recipe with explicit, one-to-one remapping of absent required columns."""
    available = Counter(columns)
    required = {column for plan in plans for column in required_recipe_columns(plan)}
    if any(source not in required or available[source] for source in mapping):
        raise ValueError("只能映射当前数据缺少的必需列。")
    if any(not _column_name(target) or available[target] != 1 for target in mapping.values()):
        raise ValueError("目标列必须在当前数据中存在且列名唯一。")

    # A mapping also follows that name in ancillary configuration, including
    # admissible scale ranges used before the analysis runs.
    references = set(required)
    for plan in plans:
        references.update(plan.covariates + plan.scale_items)
        references.update(name for block in plan.blocks for name in block)
        references.update(plan.item_ranges or {})
        if plan.grouping_var:
            references.add(plan.grouping_var)
    if len({mapping.get(name, name) for name in references}) < len(references):
        raise ValueError("不同的源列不能映射到同一个目标列。")

    def rename_columns(names):
        return [mapping.get(name, name) for name in names]

    rebound = []
    for plan in plans:
        updated = replace(
            plan,
            dependent_vars=rename_columns(plan.dependent_vars),
            independent_vars=rename_columns(plan.independent_vars),
            covariates=rename_columns(plan.covariates),
            scale_items=rename_columns(plan.scale_items),
            blocks=[rename_columns(block) for block in plan.blocks],
            grouping_var=mapping.get(plan.grouping_var, plan.grouping_var),
            item_ranges={mapping.get(name, name): bounds for name, bounds in plan.item_ranges.items()}
            if plan.item_ranges is not None else None,
        )
        rebound.append(updated)
    return rebound


def _decode_step(data: dict) -> AnalysisPlan:
    if not isinstance(data, dict):
        raise ValueError("缺少有效的分析配置。")
    method = data.get("test_type")
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError("包含不支持交换的分析方法。当前仅支持常用的本地统计方法。")
    dependent, independent = data.get("dependent_vars", []), data.get("independent_vars", [])
    if not _columns(dependent) or not _columns(independent):
        raise ValueError("变量应为有效的列名列表。")
    if len(dependent) != len(set(dependent)) or len(independent) != len(set(independent)):
        raise ValueError("同一组变量不能重复选择同一列。")
    if set(dependent).intersection(independent):
        raise ValueError("因变量与自变量不能使用同一列。")
    grouping_var = data.get("grouping_var")
    covariates, scale_items = data.get("covariates", []), data.get("scale_items", [])
    blocks = data.get("blocks", [])
    if grouping_var not in (None, "") and not _column_name(grouping_var):
        raise ValueError("分组变量必须是有效的列名。")
    if not _columns(covariates) or not _columns(scale_items):
        raise ValueError("协变量和题项应为有效的列名列表。")
    if not isinstance(blocks, list) or len(blocks) > 25 or not all(_columns(block) for block in blocks):
        raise ValueError("变量块必须为有效的列名列表。")
    min_dependent, min_independent = _METHODS[method]
    if len(dependent) < min_dependent or len(independent) < min_independent:
        raise ValueError("所选方法缺少所需的变量。")
    confidence = data.get("confidence_level", 0.95)
    test_value = data.get("test_value")
    if not _number(confidence) or not 0 < confidence < 1:
        raise ValueError("置信水平必须在 0 和 1 之间。")
    if test_value is not None and not _number(test_value):
        raise ValueError("检验参照值必须为有限数值。")
    strategy = data.get("missing_strategy", "listwise")
    if not isinstance(strategy, str) or strategy not in _STRATEGIES:
        raise ValueError("缺失值处理方式不受支持。")
    ranges = data.get("item_ranges")
    if ranges is not None:
        if not isinstance(ranges, dict) or len(ranges) > 100:
            raise ValueError("量表取值范围无效。")
        for column, bounds in ranges.items():
            if (
                not _column_name(column) or not isinstance(bounds, (list, tuple))
                or len(bounds) != 2 or not all(_number(v) for v in bounds) or bounds[0] > bounds[1]
            ):
                raise ValueError("量表取值范围无效。")
    return AnalysisPlan(
        test_type=method, dependent_vars=dependent, independent_vars=independent,
        grouping_var=grouping_var, covariates=covariates, scale_items=scale_items, blocks=blocks,
        test_value=test_value, confidence_level=confidence,
        item_ranges={col: tuple(bounds) for col, bounds in ranges.items()} if ranges else None,
        missing_strategy=strategy,
    )


def encode_recipe(plans: list[AnalysisPlan]) -> str:
    """Export only allowlisted configuration; no requests, timestamps, results or row hashes."""
    if not 1 <= len(plans) <= _MAX_STEPS:
        raise ValueError(f"可交换方案需要 1–{_MAX_STEPS} 个步骤。")
    steps = []
    for plan in plans:
        if not isinstance(plan, AnalysisPlan):
            raise ValueError("包含非标准的分析配置。")
        data = {
            "test_type": plan.test_type,
            "dependent_vars": plan.dependent_vars,
            "independent_vars": plan.independent_vars,
            "grouping_var": plan.grouping_var,
            "covariates": plan.covariates,
            "scale_items": plan.scale_items,
            "blocks": plan.blocks,
            "test_value": plan.test_value,
            "confidence_level": plan.confidence_level,
            "item_ranges": plan.item_ranges,
            "missing_strategy": getattr(plan, "missing_strategy", "listwise") or "listwise",
        }
        _decode_step(data)
        steps.append({"plan": data})
    encoded = json.dumps({"format": _FORMAT, "version": 1, "steps": steps}, ensure_ascii=False, indent=2)
    if len(encoded.encode("utf-8")) > MAX_RECIPE_SIZE:
        raise ValueError("方案超过 128 KB，无法导出。")
    return encoded


def decode_recipe(payload: str | bytes) -> list[AnalysisPlan]:
    """Validate all steps before a caller may apply any of them."""
    if len(payload if isinstance(payload, bytes) else payload.encode("utf-8")) > MAX_RECIPE_SIZE:
        raise ValueError("方案超过 128 KB，未载入。")
    try:
        data = json.loads(payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload.lstrip("\ufeff"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("无法读取 JSON。请使用 UTF-8 编码的方案文件。") from exc
    if not isinstance(data, dict):
        raise ValueError("方案必须是 JSON 对象。")
    legacy = "format" not in data and "version" not in data
    if not legacy and (
        data.get("format") != _FORMAT or type(data.get("version")) is not int or data["version"] != 1
    ):
        raise ValueError("无法识别该方案格式或版本。")
    steps = data.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_STEPS:
        raise ValueError(f"方案必须包含 1–{_MAX_STEPS} 个步骤。")
    plans = []
    for i, step in enumerate(steps, 1):
        plan_data = step.get("plan") if isinstance(step, dict) else None
        try:
            if legacy and (not isinstance(plan_data, dict) or plan_data.get("__type__") != "AnalysisPlan"):
                raise ValueError("不支持该旧版方案配置。")
            plans.append(_decode_step(plan_data))
        except ValueError as exc:
            raise ValueError(f"第 {i} 步：{exc}") from exc
    return plans
