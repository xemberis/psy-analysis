"""JSON-safe aggregate adapter for the existing local statistical engine."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import importlib.metadata
from functools import lru_cache
import json
import math
from numbers import Integral, Real
from typing import Any
import numpy as np
import pandas as pd


def _entry(id, label, category, low, high, groups, hint, execution, **extra):
    return dict(
        id=id,
        label=label,
        category=category,
        min_vars=low,
        max_vars=high,
        group_count=groups,
        description=hint,
        variables_hint=hint,
        execution=execution,
        **extra,
    )


_METHODS = [
    _entry(
        "descriptive",
        "描述统计",
        "描述与关系",
        1,
        50,
        0,
        "选择要描述的数值变量。",
        "descriptive",
    ),
    _entry(
        "pearson",
        "Pearson 相关",
        "描述与关系",
        2,
        30,
        0,
        "选择两个或更多连续变量。",
        "pearson_corr",
    ),
    _entry(
        "spearman",
        "Spearman 等级相关",
        "描述与关系",
        2,
        30,
        0,
        "选择两个或更多数值或有序变量。",
        "spearman_corr",
    ),
    _entry(
        "partial_corr",
        "偏相关",
        "描述与关系",
        2,
        2,
        0,
        "选择两个目标变量，在高级设置填写协变量。",
        "partial_corr",
        needs=["covariates"],
    ),
    _entry(
        "regression",
        "线性回归",
        "回归与预测",
        2,
        30,
        0,
        "首个变量为因变量，其余为预测变量。",
        "multiple_regression",
    ),
    _entry(
        "logistic",
        "二项 Logistic 回归",
        "回归与预测",
        2,
        30,
        0,
        "首个变量为二分类结局，其余为数值预测变量。",
        "binary_logistic",
    ),
    _entry(
        "ttest",
        "独立样本 t 检验",
        "组间与前后测",
        1,
        1,
        1,
        "一个因变量和一个含两个水平的分组变量；内核按 Levene 检验选择合并方差或 Welch 校正。",
        "independent_ttest",
    ),
    _entry(
        "paired_ttest",
        "配对样本 t 检验",
        "组间与前后测",
        2,
        2,
        0,
        "依次选择两次测量，每行须为同一参与者。",
        "paired_ttest",
    ),
    _entry(
        "one_sample_ttest",
        "单样本 t 检验",
        "组间与前后测",
        1,
        1,
        0,
        "选择测量变量，并填写检验值。",
        "one_sample_ttest",
    ),
    _entry(
        "anova",
        "单因素方差分析",
        "组间与前后测",
        1,
        1,
        1,
        "选择一个因变量和一个分组变量。",
        "one_way_anova",
    ),
    _entry(
        "welch_anova",
        "Welch 方差分析",
        "组间与前后测",
        1,
        1,
        1,
        "选择因变量和分组变量，允许组间方差不等。",
        "welch_anova",
    ),
    _entry(
        "two_way_anova",
        "双因素方差分析",
        "组间与前后测",
        1,
        1,
        2,
        "先选因变量，再按 A、B 顺序选两个分类因素。交互显著时固定 B，比较各 A 水平。",
        "two_way_anova",
    ),
    _entry(
        "repeated_anova",
        "重复测量方差分析",
        "组间与前后测",
        2,
        12,
        0,
        "宽表每行一名参与者，按测量顺序选取各列。",
        "repeated_anova",
    ),
    _entry(
        "mann_whitney",
        "Mann–Whitney U",
        "非参数检验",
        1,
        1,
        1,
        "选择测量列与两组标签。U 对应分组描述第一组，双侧 p 按样本量和并列情况计算。",
        "mann_whitney",
    ),
    _entry(
        "wilcoxon",
        "Wilcoxon 配对检验",
        "非参数检验",
        2,
        2,
        0,
        "每人一行，按第一列减第二列。排除零差后用两侧秩和的较小值 W，另报完整与非零差人数。",
        "wilcoxon",
    ),
    _entry(
        "kruskal_wallis",
        "Kruskal–Wallis 检验",
        "非参数检验",
        1,
        1,
        1,
        "选择测量列与分组列。至少三组且总体 p < .05 时进行 Dunn 比较，可选择校正方法。",
        "kruskal_wallis",
    ),
    _entry(
        "friedman",
        "Friedman 重复测量检验",
        "非参数检验",
        3,
        12,
        0,
        "宽表每行一人，至少三次测量。按人排秩，报告并列校正的卡方、自由度和 Kendall 协调系数。",
        "friedman",
    ),
    _entry(
        "chi_square",
        "卡方独立性检验",
        "分类数据",
        2,
        2,
        0,
        "选择两列分类变量，输入应为逐条记录。",
        "chi_square_independence",
    ),
    _entry(
        "reliability",
        "Cronbach α 信度",
        "量表与效度",
        2,
        80,
        0,
        "选择已完成反向计分的题项，使用完整作答。",
        "cronbach_alpha",
    ),
    _entry(
        "split_half",
        "分半信度",
        "量表与效度",
        4,
        80,
        0,
        "按题项顺序选择至少四题，已完成反向计分。",
        "split_half",
    ),
    _entry(
        "omega",
        "McDonald ω 信度",
        "量表与效度",
        3,
        80,
        0,
        "选择已完成反向计分的题项。",
        "mcdonald_omega",
    ),
    _entry(
        "efa",
        "探索性因素分析",
        "量表与效度",
        3,
        80,
        0,
        "选择题项，内核要求有效样本至少为 100 且不少于题项数的五倍，使用平行分析确定因素数。",
        "efa",
    ),
    _entry(
        "cfa",
        "验证性因素分析",
        "量表与效度",
        3,
        80,
        0,
        "选择题项，明确填写因子与题项映射。",
        "cfa",
        needs=["factor_structure"],
    ),
    _entry(
        "sem",
        "结构方程模型",
        "量表与效度",
        3,
        80,
        0,
        "选择题项，填写因子映射和结构路径。",
        "sem",
        needs=["factor_structure", "structural_paths"],
    ),
    _entry(
        "mediation",
        "中介效应",
        "机制分析",
        3,
        8,
        0,
        "依次选择 X、中介变量、Y。中间多列为并列中介。",
        "mediation",
    ),
    _entry(
        "moderation",
        "调节效应",
        "机制分析",
        3,
        3,
        0,
        "依次选择 X、调节变量、Y。",
        "moderation",
    ),
    _entry(
        "ancova",
        "协方差分析",
        "组间与前后测",
        1,
        1,
        1,
        "选择因变量和分组变量，填写协变量。",
        "ancova",
        needs=["covariates"],
    ),
    _entry(
        "hlm",
        "多层线性模型",
        "多层与纵向",
        2,
        20,
        1,
        "首列为因变量，其余为数值预测变量；分组列为班级、学校等群组编号。",
        "hlm",
    ),
    _entry(
        "meta",
        "元分析",
        "证据整合",
        2,
        2,
        0,
        "首列为各研究效应量，第二列为同尺度的正标准误；每行是一项研究。相关元分析宜先转换为 Fisher z；选择 r 时不会自动变换。",
        "meta_analysis",
    ),
    _entry(
        "clpm",
        "交叉滞后面板模型",
        "多层与纵向",
        4,
        20,
        0,
        "选择所有波次列，填写 X 和 Y 各自的时间顺序；至少两波、30 个完整个案。",
        "clpm",
        needs=["x_waves", "y_waves"],
    ),
    _entry(
        "lgcm",
        "线性潜增长模型",
        "多层与纵向",
        3,
        12,
        0,
        "按时间顺序选择至少三次测量，可填写严格递增的测量时间。至少30个完整个案。",
        "lgcm",
    ),
    _entry(
        "sdt",
        "汇总信号检测",
        "实验心理学",
        4,
        4,
        0,
        "依次选择击中、漏报、虚报、正确拒绝的频数列。合计所有行后计算指标，不检验参与者间差异。",
        "sdt",
    ),
]
_BY_ID = {row["id"]: row for row in _METHODS}
_GROUP_RANKS = {"mann_whitney", "kruskal_wallis"}
_PAIRED_RANKS = {"wilcoxon", "friedman"}
_RANKS = _GROUP_RANKS | _PAIRED_RANKS
_CORRELATIONS = {"pearson", "spearman", "partial_corr"}
_CONFIDENCE = _CORRELATIONS | {
    "ttest",
    "paired_ttest",
    "one_sample_ttest",
    "anova",
    "welch_anova",
    "two_way_anova",
    "repeated_anova",
    "reliability",
    "split_half",
    "omega",
    "mediation",
    "moderation",
    "sem",
    "logistic",
    "meta",
    "clpm",
    "lgcm",
}


_PLUGINS = ("advanced_methods", "classical_methods", "measurement_methods")


@lru_cache(maxsize=1)
def _adapters():
    from importlib import import_module

    result = {}
    for path in _PLUGINS:
        module = import_module("." + path, __package__)
        for item in module.catalog():
            key = item["id"]
            if key in result or key in _BY_ID:
                raise ValueError(f"重复的统计方法编号 {key}")
            result[key] = (module, item)
    return result


def compatibility():
    """Resolve legacy IDs without counting aliases as separate calculations."""
    from src.analysis.method_catalog import canonical_id_map

    routes = {m["execution"]: m["id"] for m in _METHODS}
    routes.update({k: k for k in _adapters()})
    routes.update(
        {
            "linear_regression": "regression",
            "logistic_regression": "logistic",
            "mcdonalds_omega": "omega",
            "chi_square": "chi_square",
            "repeated_measures_anova": "repeated_anova",
            "ai_item_review": "item_review",
        }
    )
    return {name: routes.get(key) for name, key in canonical_id_map().items()}


def _draw_defaults(method):
    if method == "repeated_anova":
        from .within_reference import DEFAULT_DRAWS, MAX_R_SEED

        return DEFAULT_DRAWS, MAX_R_SEED
    return (200 if method == "sem" else 1000), 2**32 - 1


def catalog() -> list[dict]:
    """Only list executable adapters, with dynamically renderable fields."""
    rows = []
    for definition in _METHODS:
        row = {k: v for k, v in definition.items() if k != "execution"}
        row["groups_hint"] = (
            "选择分组列，标签按原值保留。" if row["group_count"] else ""
        )
        fields = [
            dict(
                key="missing_strategy",
                label="缺失处理",
                type="select",
                default="listwise",
                choices=[
                    dict(value="listwise", label="完整观测"),
                    dict(value="mean_imputation", label="均值插补"),
                ],
            )
        ]
        if row["id"] in _CORRELATIONS:
            fields[0]["choices"].append(dict(value="pairwise", label="逐对完整观测"))
        if row["id"] in {"hlm", "meta", "clpm", "lgcm", "chi_square"}:
            fields[0]["choices"] = [dict(value="listwise", label="完整记录")]
        if row["id"] in _CONFIDENCE:
            fields.append(
                dict(
                    key="confidence",
                    label="置信水平",
                    type="number",
                    default=0.95,
                    min=0.8,
                    max=0.999,
                    step=0.001 if row["id"] in {"two_way_anova", "repeated_anova"} else 0.01,
                )
            )
        if row["id"] == "kruskal_wallis":
            fields.append({
                "key": "mc_method", "label": "Dunn 事后比较校正", "type": "select", "default": "holm",
                "choices": [
                    {"value": "holm", "label": "Holm-Bonferroni"},
                    {"value": "bonferroni", "label": "Bonferroni"},
                    {"value": "fdr", "label": "FDR-BH"},
                    {"value": "none", "label": "不校正"},
                ],
            })
        if row["id"] in _RANKS | {"anova", "welch_anova", "two_way_anova", "repeated_anova"}:
            fields.append(
                {
                    "key": "item_ranges", "type": "json", "default": {},
                    "label": "测量列有效范围（仅用于均值插补）", "example": '{"前测":[0,100]}',
                }
            )
        if row["id"] == "logistic":
            fields.extend(
                [
                    dict(
                        key="reference_category",
                        label="参照类别",
                        type="json",
                        default=None,
                        example='"对照"',
                        help="单次运行可保留 null。自动规则请填写类别，如 0 或带双引号的文本。",
                    ),
                    dict(
                        key="classification_threshold",
                        label="分类阈值",
                        type="number",
                        default=0.5,
                        min=0.001,
                        max=0.999,
                        step=0.01,
                    ),
                ]
            )
        if row["id"] in {"mediation", "moderation"}:
            fields.append(
                dict(key="covariates", label="协变量", type="json", default=[])
            )
        if row["id"] == "mediation":
            fields.append(
                dict(
                    key="bootstrap_method",
                    label="区间方法",
                    type="select",
                    default="bc",
                    choices=[
                        dict(value="bc", label="偏差校正"),
                        dict(value="percentile", label="百分位数"),
                    ],
                )
            )
        if row["id"] == "one_sample_ttest":
            fields.append(
                dict(key="test_value", label="检验值", type="number", default=0)
            )
        if row["id"] in {"mediation", "omega", "sem", "repeated_anova"}:
            repeated = row["id"] == "repeated_anova"
            default_draws, max_seed = _draw_defaults(row["id"])
            fields.extend(
                [
                    dict(
                        key="n_bootstrap",
                        label="整行重抽次数（0 关闭或 2 至 20000）" if repeated else "重抽样次数",
                        type="number",
                        default=default_draws,
                        min=0 if repeated else 100,
                        max=20000,
                        step=1 if repeated else 100,
                    ),
                    dict(
                        key="seed",
                        label="随机种子",
                        type="number",
                        default=42,
                        min=0,
                        max=max_seed,
                        step=1,
                    ),
                ]
            )
        for key in row.get("needs", []):
            fields.append(
                dict(
                    key=key,
                    label={
                        "covariates": "协变量列名列表",
                        "factor_structure": "因子与题项映射",
                        "structural_paths": "结构路径列表",
                        "x_waves": "X各波次列名（按时间顺序）",
                        "y_waves": "Y各波次列名（按时间顺序）",
                    }[key],
                    type="json",
                    required=True,
                    default={} if key == "factor_structure" else [],
                )
            )
        if row["id"] == "hlm":
            fields.extend(
                [
                    dict(
                        key="centering",
                        label="预测变量中心化",
                        type="select",
                        default="none",
                        choices=[
                            dict(value="none", label="不中心化"),
                            dict(value="cgm", label="总均值中心化"),
                            dict(value="cwc", label="组均值中心化"),
                        ],
                    ),
                    dict(
                        key="random_slopes",
                        label="随机斜率变量列表",
                        type="json",
                        default=[],
                    ),
                ]
            )
        if row["id"] == "meta":
            fields.extend(
                [
                    dict(
                        key="meta_model",
                        label="合并模型",
                        type="select",
                        default="random",
                        choices=[
                            dict(value="fixed", label="固定效应"),
                            dict(value="random", label="随机效应 DL"),
                            dict(value="reml", label="随机效应 REML"),
                        ],
                    ),
                    dict(
                        key="effect_type",
                        label="输入效应量",
                        type="select",
                        default="d",
                        choices=[
                            dict(value=x, label=x)
                            for x in ["d", "g", "r", "z", "log_or"]
                        ],
                    ),
                ]
            )
        if row["id"] == "clpm":
            fields.append(
                dict(
                    key="random_intercept",
                    label="分离个体间差异（RI-CLPM至少三波）",
                    type="select",
                    default="false",
                    choices=[
                        dict(value="false", label="CLPM"),
                        dict(value="true", label="RI-CLPM"),
                    ],
                )
            )
        if row["id"] == "lgcm":
            fields.append(
                dict(
                    key="time_scores",
                    label="测量时间列表（可留空使用0、1、2…）",
                    type="json",
                    default=[],
                )
            )
        if row["id"] == "sdt":
            fields = []
        row["fields"] = fields
        row["options"] = [f["key"] for f in fields]
        rows.append(row)
    for _, item in _adapters().values():
        row = {k: v for k, v in item.items() if k != "execution"}
        row["options"] = [f["key"] for f in row["fields"]]
        rows.append(row)
    return rows


def _names(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(x, str) or not x for x in value
    ):
        raise ValueError(f"{label}必须为列名列表。")
    if len(set(value)) != len(value):
        raise ValueError(f"{label}不能重复。")
    return list(value)


def _number(value, label, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{label}必须为 {low:g} 到 {high:g} 之间的有限数值。")
    return float(value)


def _build_plan(spec: dict):
    from src.parser.intent_resolver import AnalysisPlan

    if not isinstance(spec, dict) or spec.get("method") not in _BY_ID:
        raise ValueError("请选择受支持的分析方法。")
    method = spec["method"]
    definition = _BY_ID[method]
    variables = _names(spec.get("variables"), "分析变量")
    groups = _names(spec.get("groups", []), "分组变量")
    if not definition["min_vars"] <= len(variables) <= definition["max_vars"]:
        raise ValueError(
            f"{definition['label']}需要 {definition['min_vars']} 到 {definition['max_vars']} 个分析变量。"
        )
    if len(groups) != definition["group_count"] or set(groups) & set(variables):
        raise ValueError(
            f"请选择 {definition['group_count']} 个不同于分析变量的分组变量。"
        )
    options = spec.get("options") or {}
    if not isinstance(options, dict):
        raise ValueError("高级设置必须为对象。")
    allowed = {
        "confidence",
        "missing_strategy",
        "test_value",
        "covariates",
        "factor_structure",
        "structural_paths",
        "n_bootstrap",
        "seed",
        "item_ranges",
        "mc_method",
        "bootstrap_method",
        "reference_category",
        "classification_threshold",
        "centering",
        "random_slopes",
        "meta_model",
        "effect_type",
        "x_waves",
        "y_waves",
        "random_intercept",
        "time_scores",
    }
    unknown = set(options) - allowed
    if unknown:
        raise ValueError("无法应用的高级设置：" + "、".join(sorted(unknown)))
    confidence = _number(options.get("confidence", 0.95), "置信水平", 0.8, 0.999)
    if method not in _CONFIDENCE and confidence != 0.95:
        raise ValueError("当前方法内核仅支持默认 95% 区间。")
    missing = options.get("missing_strategy", "listwise")
    if missing not in {"listwise", "pairwise", "mean_imputation"}:
        raise ValueError("缺失策略应为 listwise、pairwise 或 mean_imputation。")
    if method == "chi_square":
        from .categorical_reference import category_missing_policy

        missing = category_missing_policy(method, missing)
    if missing == "pairwise" and method not in _CORRELATIONS:
        raise ValueError("逐对删除仅用于相关分析。")
    if method in {"hlm", "meta", "clpm", "lgcm", "sdt"} and missing != "listwise":
        raise ValueError(
            "该方法只接受完整记录，不能对研究效应、纵向波次或频数做均值插补。"
        )
    covariates = _names(options.get("covariates", []), "协变量")
    if set(covariates) & (set(variables) | set(groups)):
        raise ValueError("协变量不能与分析变量或分组变量重复。")
    if covariates and method not in {
        "partial_corr",
        "ancova",
        "mediation",
        "moderation",
    }:
        raise ValueError("当前方法不接受协变量。")
    for needed in definition.get("needs", []):
        if not options.get(needed):
            raise ValueError(f"当前方法需要在高级设置提供 {needed}。")
    kwargs = dict(
        test_type=definition["execution"],
        dependent_vars=variables,
        independent_vars=groups,
        grouping_var=groups[0] if groups else None,
        confidence_level=confidence,
        missing_strategy=missing,
        covariates=covariates,
    )
    if method in {"regression", "logistic", "hlm"}:
        kwargs.update(dependent_vars=variables[:1], independent_vars=variables[1:])
        if method == "regression" and len(variables) == 2:
            kwargs["test_type"] = "linear_regression"
    elif method in {"mediation", "moderation"}:
        kwargs.update(dependent_vars=variables[-1:], independent_vars=variables[:-1])
    elif method == "chi_square":
        kwargs.update(dependent_vars=variables[1:], independent_vars=variables[:1])
    if method == "hlm":
        center = options.get("centering", "none")
        if center not in {"none", "cgm", "cwc"}:
            raise ValueError("中心化应为 none、cgm 或 cwc。")
        slopes = _names(options.get("random_slopes", []), "随机斜率")
        if not set(slopes) <= set(variables[1:]):
            raise ValueError("随机斜率只能从已选预测变量中指定。")
        kwargs.update(centering=center, random_slopes=slopes)
    elif {"centering", "random_slopes"} & set(options):
        raise ValueError("随机斜率和中心化仅用于多层模型。")
    if method == "meta":
        model = options.get("meta_model", "random")
        effect = options.get("effect_type", "d")
        if model not in {"fixed", "random", "reml"} or effect not in {
            "d",
            "g",
            "r",
            "z",
            "log_or",
        }:
            raise ValueError("请核对元分析模型和输入效应类型。")
        kwargs["meta_cols"] = dict(
            effect_col=variables[0],
            se_col=variables[1],
            model=model,
            effect_type=effect,
        )
    elif {"meta_model", "effect_type"} & set(options):
        raise ValueError("合并模型和输入效应类型仅用于元分析。")
    if method == "clpm":
        from src.analysis.panel_spec import panel_spec

        ri = options.get("random_intercept", False)
        if isinstance(ri, str) and ri in {"true", "false"}:
            ri = ri == "true"
        panel = panel_spec(
            _names(options.get("x_waves"), "X波次"),
            _names(options.get("y_waves"), "Y波次"),
            ri,
        )
        if set(panel.columns) != set(variables):
            raise ValueError("X和Y波次映射必须完整覆盖所选变量且每列只使用一次。")
        kwargs.update(
            independent_vars=list(panel.x),
            dependent_vars=list(panel.y),
            longitudinal_waves=[
                dict(x_waves=list(panel.x), y_waves=list(panel.y), random_intercept=ri)
            ],
        )
    elif {"x_waves", "y_waves", "random_intercept"} & set(options):
        raise ValueError("交叉滞后波次和随机截距设置仅用于CLPM。")
    if method == "lgcm":
        from src.analysis.panel_spec import growth_spec

        times = options.get("time_scores") or None
        growth = growth_spec(variables, times)
        kwargs["longitudinal_waves"] = [
            dict(waves=list(growth.waves), time_scores=list(growth.times))
        ]
    elif "time_scores" in options:
        raise ValueError("测量时间列表仅用于线性潜增长模型。")
    if "test_value" in options:
        if method != "one_sample_ttest":
            raise ValueError("test_value 仅适用于单样本 t 检验。")
        kwargs["test_value"] = _number(options["test_value"], "检验值", -1e15, 1e15)
    if method in {"mediation", "omega", "sem", "repeated_anova"}:
        default_draws, max_seed = _draw_defaults(method)
        count = options.get("n_bootstrap", default_draws)
        minimum = 2 if method == "repeated_anova" else 100
        seed = options.get("seed", 42)
        if (
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or (not minimum <= count <= 20000 and not (method == "repeated_anova" and count == 0))
        ):
            if method == "repeated_anova":
                raise ValueError("重复测量的重抽样次数应为 0 或 2 到 20000 的整数。")
            raise ValueError("重抽样次数必须为 100 到 20000 的整数。")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, Integral)
            or not 0 <= seed <= max_seed
        ):
            raise ValueError(f"随机种子必须为 0 到 {max_seed} 的整数。")
        kwargs.update(n_bootstrap=int(count), bootstrap_seed=int(seed))
    elif "n_bootstrap" in options or "seed" in options:
        raise ValueError("当前方法不接受重抽样次数或随机种子。")
    if "bootstrap_method" in options:
        if method != "mediation" or options["bootstrap_method"] not in {
            "bc",
            "percentile",
        }:
            raise ValueError("中介区间方法应为 bc 或 percentile。")
        kwargs["bootstrap_method"] = options["bootstrap_method"]
    if method in {"cfa", "sem"}:
        factors = options["factor_structure"]
        if not isinstance(factors, dict) or not factors:
            raise ValueError("因子映射必须为因子名到题项列表的对象。")
        items = []
        for name, value in factors.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError("因子名称必须为合法的变量标识符。")
            cols = _names(value, "因子题项")
            if len(cols) < 2:
                raise ValueError("每个因子至少需要两个不同题项。")
            items.extend(cols)
        if len(items) != len(set(items)) or set(items) != set(variables):
            raise ValueError("因子映射必须完整覆盖所选题项且题项不能跨因子重复。")
        kwargs["factor_structure"] = factors
    elif "factor_structure" in options:
        raise ValueError("因子映射仅适用于 CFA 和 SEM。")
    if method == "sem":
        paths = _names(options["structural_paths"], "结构路径")
        if not paths or any(len(p) > 250 for p in paths):
            raise ValueError("请提供明确的结构路径。")
        for path in paths:
            if path.count("~") != 1:
                raise ValueError("结构路径格式应为 因子Y ~ 因子X + 因子Z。")
            target, source = path.split("~")
            names = [target.strip(), *[x.strip() for x in source.split("+")]]
            if (
                any(name not in kwargs["factor_structure"] for name in names)
                or names[0] in names[1:]
            ):
                raise ValueError("结构路径只能引用已定义的因子，因变量不能预测自身。")
        kwargs["structural_paths"] = paths
    elif "structural_paths" in options:
        raise ValueError("结构路径仅适用于 SEM。")
    if "mc_method" in options:
        if method != "kruskal_wallis" or options["mc_method"] not in (
            "holm", "bonferroni", "fdr", "none",
        ):
            raise ValueError("Dunn 校正仅支持 Kruskal-Wallis 的 Holm、Bonferroni、FDR 或不校正。")
        kwargs["mc_method"] = options["mc_method"]
    if "item_ranges" in options:
        ranges = options["item_ranges"]
        if not isinstance(ranges, dict):
            raise ValueError("题项范围必须为列名到 [最低分,最高分] 的对象。")
        converted = {}
        for name, limits in ranges.items():
            if (
                name not in variables
                or not isinstance(limits, (list, tuple))
                or len(limits) != 2
            ):
                raise ValueError("题项范围只能包含已选分析变量。")
            lo, hi = [_number(x, "题项界限", -1e15, 1e15) for x in limits]
            if lo >= hi:
                raise ValueError("题项最低分必须小于最高分。")
            converted[name] = (lo, hi)
        kwargs["item_ranges"] = converted
    if method == "logistic":
        if options.get("reference_category") is not None:
            ref = options["reference_category"]
            if not isinstance(ref, (str, int, float)) or isinstance(ref, bool):
                raise ValueError("参考类别应为字符串或数值。")
            kwargs["reference_category"] = ref
        if "classification_threshold" in options:
            kwargs["classification_threshold"] = _number(
                options["classification_threshold"], "分类阈值", 0.001, 0.999
            )
    elif {"reference_category", "classification_threshold"} & set(options):
        raise ValueError("当前方法不接受分类预测设置。")
    return AnalysisPlan(**kwargs), definition


def _cell(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)):
        return ", ".join(str(_cell(x)) for x in value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _table(title, frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    if len(frame) > 10000 or len(frame.columns) > 150:
        raise ValueError("结果汇总表过大，请减少分析变量。")
    use_index = (
        not isinstance(frame.index, pd.RangeIndex) or frame.index.name is not None
    )
    columns = ([str(frame.index.name or "项")] if use_index else []) + [
        str(x) for x in frame.columns
    ]
    rows = []
    for index, row in zip(frame.index, frame.itertuples(index=False, name=None)):
        rows.append(([_cell(index)] if use_index else []) + [_cell(x) for x in row])
    return dict(title=title, columns=columns, rows=rows)


def _diagnostics(assumptions):
    """Scalar diagnostics only, without observation-level arrays."""
    rows = []

    def visit(value, label):
        if is_dataclass(value):
            value = asdict(value)
        if not isinstance(value, dict):
            return
        if "test_name" in value and "p_value" in value:
            rows.append(
                [
                    label,
                    _cell(value.get("test_name")),
                    _cell(value.get("statistic")),
                    _cell(value.get("p_value")),
                    _cell(value.get("message_zh")),
                    _cell(value.get("suggested_action")),
                ]
            )
        else:
            for name, child in value.items():
                visit(child, f"{label} / {name}" if label else str(name))

    visit(assumptions, "")
    return (
        dict(
            title="假设与诊断",
            columns=["范围", "检验", "统计量", "p", "说明", "建议"],
            rows=rows,
        )
        if rows
        else None
    )


def _sdt(source, plan, execution, definition):
    from src.analysis.experimental import checked_trials, compute_sdt

    counts = checked_trials(source[plan["variables"]])
    total = counts.sum(axis=0).to_numpy(dtype=np.int64)
    result = compute_sdt(*total, correction="loglinear")
    metrics = asdict(result)
    metrics.update(signal_trials=int(total[0] + total[1]), noise_trials=int(total[2] + total[3]))
    table = dict(
        title="合计试次信号检测",
        columns=["指标", "估计值"],
        rows=[
            ["信号试次数", int(total[0] + total[1])],
            ["噪声试次数", int(total[2] + total[3])],
            ["击中率（校正后）", result.hit_rate],
            ["虚报率（校正后）", result.fa_rate],
            ["敏感度 d′", result.d_prime],
            ["反应标准 c", result.criterion_c],
            ["β", result.beta],
            ["A′", result.a_prime],
        ],
    )
    return dict(
        title=definition["label"],
        n=len(source),
        n_range=[len(source)] * 2,
        unit="频数记录",
        tables=[table],
        summary=f"合计 {len(source)} 行频数记录、{int(total.sum())} 个试次，采用 Hautus log-linear 校正。d′ = {result.d_prime:g}，c = {result.criterion_c:g}。",
        warnings=[
            "结果为合计试次指标，不是参与者平均敏感度，不用于参与者间的显著性检验。",
            "先对每类频数求和，再给四格各加 0.5。原始计数缺失或非整数时无法复算。",
        ],
        method="sdt",
        canonical_method_id="sdt",
        settings=asdict(execution),
        statistics=metrics,
        preprocessing={"n_before": len(source), "n_after": len(source), "rows_removed": 0},
        precision="按原始频数比较概率差。表格保留计算精度，摘要按有效数字显示。",
        versions={},
        schema="psy-desk/aggregate-result/v1",
    )


def effective_definition(definition: dict, plan: dict) -> dict:
    """Resolve published selection layouts without changing catalog defaults."""
    layouts = definition.get("layouts")
    if not layouts:
        return definition
    options = plan.get("options", {})
    variables = plan.get("variables", [])
    if not isinstance(options, dict) or not isinstance(variables, list):
        raise ValueError("分析变量与高级设置的格式无效。")  # noqa: TRY004 -- HTTP input errors use ValueError.
    layout = options.get("data_layout", "auto")
    if layout == "auto":
        layout = "wide" if len(variables) >= 2 else "long"
    if not isinstance(layout, str) or layout not in layouts:
        raise ValueError("混合设计数据形态应为 auto、wide 或 long。")
    return {**definition, **layouts[layout]}


def analyze(df: pd.DataFrame, plan: dict) -> dict:
    """Run one checked plan and return persistable aggregate results."""
    if not isinstance(plan, dict) or not isinstance(plan.get("method"), str):
        raise ValueError("需要选择分析方法。")
    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValueError("分析需要非空且没有重名列的数据表。")
    if plan["method"] in _adapters():
        module, definition = _adapters()[plan["method"]]
        definition = effective_definition(definition, plan)
        variables = _names(plan.get("variables"), "分析变量")
        groups = _names(plan.get("groups", []), "分组变量")
        if len(set(variables + groups)) != len(variables + groups) or not set(
            variables + groups
        ) <= set(df.columns):
            raise ValueError("变量不存在或重复分配，请核对使用的数据版本。")
        if (
            len(variables) < definition["min_vars"]
            or (definition["max_vars"] and len(variables) > definition["max_vars"])
            or len(groups) != definition["group_count"]
        ):
            raise ValueError(definition["description"])
        result = module.analyze(df, plan)
        if (
            not isinstance(result.get("n"), Integral)
            or result["n"] < 1
            or not result.get("tables")
        ):
            raise ValueError("模型未输出有效样本或可核对的汇总表。")
        result.setdefault("method", plan["method"])
        result.setdefault("canonical_method_id", plan["method"])
        result.setdefault("n_range", [result["n"], result["n"]])
        result.setdefault("schema", "psy-desk/aggregate-result/v1")
        versions = result.setdefault("versions", {})
        for package in ("numpy", "scipy", "pandas", "statsmodels"):
            versions.setdefault(package, importlib.metadata.version(package))
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        return result
    from src.analysis.runner import run_analysis, chart_frame
    from src.output.result_tables import saved_details
    from src.output.formatter import format_result_summary

    execution, definition = _build_plan(plan)
    columns = list(
        dict.fromkeys(
            [*plan["variables"], *plan.get("groups", []), *execution.covariates]
        )
    )
    absent = [name for name in columns if name not in df.columns]
    if absent:
        raise ValueError("数据中缺少列：" + "、".join(absent))
    # Unselected columns must not participate in listwise deletion.
    source = df.loc[:, columns].copy(deep=True)
    if plan["method"] == "sdt":
        return _sdt(source, plan, execution, definition)
    numeric = list(plan["variables"]) + execution.covariates
    if plan["method"] == "chi_square":
        from src.analysis.group_sample import missing_group_mask

        numeric = []
        for name in columns:
            source[name] = source[name].mask(missing_group_mask(source[name]))
    elif plan["method"] == "logistic":
        numeric = plan["variables"][1:]
    convert_measurement = pd.to_numeric
    if plan["method"] in {"pearson", "spearman"}:
        from .matrix_reference import correlation_measurement

        convert_measurement = correlation_measurement
    for name in numeric:
        if plan["method"] == "wilcoxon":
            from .rank_reference import signed_column

            source[name] = signed_column(
                source[name], impute=execution.missing_strategy == "mean_imputation",
            )
            continue
        converted = convert_measurement(source[name], errors="coerce")
        malformed = source[name].notna() & converted.isna()
        if malformed.any():
            raise ValueError(
                f"变量「{name}」含 {int(malformed.sum())} 个非数值内容，请先完成编码或清洗。"
            )
        if (plan["method"] in {"pearson", "spearman"} and execution.missing_strategy == "listwise"
                and pd.api.types.is_bool_dtype(converted.dtype)):
            # The correlation already measures selected logical columns as 0/1.
            # Include them in full-row screening without mean-imputing logical values.
            converted = converted.astype(float)
        source[name] = converted.replace([np.inf, -np.inf], np.nan)
    if plan["method"] == "two_way_anova":
        from .factorial_reference import factor_labels

        for name in plan["groups"]:
            source[name] = factor_labels(source[name])
        source[numeric[0]] = source[numeric[0]].astype(float)
    if plan["method"] == "partial_corr":
        from .partial_reference import analyze_partial

        return analyze_partial(source, plan, execution, definition)
    output = run_analysis(source, execution)
    failures = [
        str(x.get("message", "分析失败"))
        for x in output.get("errors", [])
        if isinstance(x, dict) and x.get("severity") == "error"
    ]
    if failures:
        raise ValueError("；".join(dict.fromkeys(failures)))
    result = output.get("result")
    if plan["method"] != "descriptive" and result is None:
        raise ValueError("分析没有生成有效结果。请核对变量、样本与方法设置。")
    if plan["method"] == "hlm" and (not result.is_mixedlm or not result.converged):
        raise ValueError(
            "多层模型未成功收敛。普通回归近似不能作为已完成的多层分析，请核对群组、模型和样本。"
        )
    if plan["method"] in _RANKS | {"meta", "pearson", "spearman"}:
        result = result.full_precision()
        output["result"] = result
    tables = []
    if plan["method"] not in _RANKS | {"reliability"} and (table := _table("描述统计", output.get("descriptive"))):
        tables.append(table)
    for title, frame in saved_details(output, matrices=True).items():
        if plan["method"] == "reliability" and title == "题目分析":
            frame = result.raw_item_stats
        if table := _table(str(title), frame):
            tables.append(table)
    # Use the same formatted p values as the pair table. A rounded 0.0 in a
    # matrix is not a zero probability, and diagonal entries aren't tests.
    if plan["method"] in _CORRELATIONS:
        pairs = next((t for t in tables if "原始 p（未校正）" in t["columns"]), None)
        if pairs:
            idx = pairs["columns"].index("原始 p（未校正）")
            values = {frozenset(r[:2]): r[idx] for r in pairs["rows"]}
            for matrix in tables:
                if matrix["title"] == "原始 p 矩阵（未校正）":
                    for row in matrix["rows"]:
                        for j, col in enumerate(matrix["columns"][1:], 1):
                            if row[0] == col:
                                row[j] = None
                            else:
                                row[j] = values.get(frozenset((row[0], col)), row[j])
    for field, title in [
        ("loadings", "因素载荷"),
        ("eigenvalues", "特征值"),
        ("variance_explained", "解释方差"),
        ("communalities", "共同度"),
        ("bootstrap_ci", "Bootstrap 区间"),
        ("simple_slopes", "简单斜率"),
        ("std_coef_table", "标准化系数"),
        ("contrasts", "间接效应比较"),
        ("imm_table", "有调节中介指数"),
        ("conditional_indirect", "条件间接效应"),
        ("fixed_effects", "固定效应估计"),
    ]:
        if not any(t["title"] == title for t in tables):
            if table := _table(title, getattr(result, field, None)):
                tables.append(table)
    if table := _diagnostics(output.get("assumptions", {})):
        tables.append(table)
    if plan["method"] == "meta":
        tables.extend(
            [
                dict(
                    title="元分析汇总",
                    columns=[
                        "效应量",
                        "研究数 k",
                        "合并效应",
                        "SE",
                        "区间下限",
                        "区间上限",
                        "z",
                        "p",
                    ],
                    rows=[
                        [
                            result.effect_label,
                            result.k,
                            result.pooled_effect,
                            result.pooled_se,
                            result.ci_lower,
                            result.ci_upper,
                            result.z_value,
                            result.p_value,
                        ]
                    ],
                ),
                dict(
                    title="异质性",
                    columns=["Q", "df", "p", "I² (%)", "τ²", "模型"],
                    rows=[
                        [
                            result.q_statistic,
                            result.q_df,
                            result.q_p_value,
                            result.i_squared,
                            result.tau_squared,
                            result.model,
                        ]
                    ],
                ),
                dict(
                    title="纳入研究与权重",
                    columns=["研究", "效应量", "SE", "区间下限", "区间上限", "权重"],
                    rows=[
                        [
                            str(label),
                            float(effect),
                            float(se),
                            float(ci[0]),
                            float(ci[1]),
                            float(weight),
                        ]
                        for label, effect, se, ci, weight in zip(
                            result.study_labels,
                            result.study_effects,
                            result.study_ses,
                            result.study_cis,
                            result.study_weights,
                        )
                    ],
                ),
            ]
        )
    warnings = [
        str(x["message"])
        for x in output.get("errors", [])
        if isinstance(x, dict) and x.get("severity") != "error" and x.get("message")
    ]
    for attr in (
        "warning",
        "missing_warning",
        "cross_loading_warning",
        "heywood_warning",
        "communality_warning",
    ):
        if text := getattr(result, attr, None):
            warnings.append(str(text))
    warnings.extend(str(x) for x in (getattr(result, "warnings", []) or []))
    if plan["method"] == "meta":
        warnings.extend(str(x) for x in (result.diagnostics or []))
        if result.effect_type == "r":
            warnings.append(
                "当前按原始 r 尺度和给定标准误合并，未自动进行 Fisher z 变换；请核对效应量尺度与分布假设。"
            )
    precision_note = (
        "汇总值沿用现有统计内核精度；部分统计量在内核内已舍入，不代表原始全精度。"
    )
    if plan["method"] in {"pearson", "spearman"}:
        precision_note = (
            "逐对系数和 Fisher z 区间保留计算精度。星号按未舍入的 Holm 校正 p 标记，"
            "只对可计算的不同配对校正，逐对区间未做多重校正。"
        )
        raw = result.observed_p.to_numpy()
        invalid = int((~np.isfinite(raw[np.triu_indices(len(raw), k=1)])).sum())
        if invalid:
            warnings.append(f"{invalid} 对样本不足或变量无变异，保留样本量，检验和区间留空。")
        if plan["method"] == "spearman":
            warnings.append(
                "Spearman 基于每对有效行的平均秩。p 值为渐近近似，样本较少时建议用置换检验复核。"
            )
    if plan["method"] in {"anova", "welch_anova"}:
        precision_note = (
            "总体检验和效应量数值保留计算精度，摘要按显示位数报告。"
            "总体 p < .05 且至少三组时才做事后比较，比较列已按对应的学生化极差分布校正。"
        )
        if result.is_welch:
            warnings.append("Welch 的 η² 使用未加权平方和比值，不报告普通 F 的效应量区间。")
    if plan["method"] == "two_way_anova":
        precision_note = (
            "两个主效应和交互作用均按 Type III 检验。偏 η² 区间端点在效应量表中保留计算精度。"
            "交互 p < .05 时固定第二因素，在各层内对可估计的 Welch 比较分别做 Holm 校正。"
            "均值差按第一组减第二组，组名按文本顺序排列。"
        )
    if plan["method"] == "repeated_anova":
        precision_note = (
            "以重复测量报告中的自由度和 p 为准。三种及以上条件在球形性未通过或无法检验时采用 "
            "Greenhouse-Geisser 校正。广义 η² 的百分位区间按参与者整行重抽。"
            if result.bootstrap_requested else
            "以重复测量报告中的自由度和 p 为准。已关闭整行重抽，不估计广义 η² 区间。"
        )
    if plan["method"] == "mann_whitney":
        precision_note = (
            "U 按分组描述第一组计算。双侧 p 按样本量与并列情况选择精确、置换或渐近法。"
            "r 按 U 的同秩校正方差计算。统计量和 p 保留计算精度，描述表按显示位数舍入。"
        )
    if plan["method"] == "kruskal_wallis":
        precision_note = (
            "H 采用同秩校正和渐近卡方检验。至少三组且总体 p < .05 时报告 Dunn 事后比较。"
            "统计量、效应量和比较表保留计算精度，描述表按显示位数舍入。"
        )
    if plan["method"] == "wilcoxon":
        precision_note = (
            "按第一列减第二列计算差值，剔除零差。W 是正负秩和中较小者。"
            "非零差少于 10 对用精确符号翻转，其余用无连续性校正的双侧正态近似。"
            "完整配对按记录的小数比较，均值插补使用双精度数值。"
        )
    if plan["method"] == "friedman":
        precision_note = (
            "只纳入所选测量完整的被试。按人排秩，校正并列，效应量为 Kendall 协调系数 W。"
            "卡方近似在人数少或重复测量次数少时可能不准确。统计量和 p 保留计算精度。"
        )
    if plan["method"] == "split_half":
        precision_note = (
            "按选入顺序奇偶分半，先计算两半总分的 Pearson 相关，再作 Spearman-Brown 等长校正。"
            "区间为 Fisher z 区间经同一校正后的近似结果。接近反向时估计可能非常不稳定。"
        )
    if plan["method"] == "reliability":
        precision_note = (
            "按原始得分计算 Cronbach α，报告 Feldt 区间。各次删项沿用同一批完整作答。"
            "题总相关按该题与其余题总分计算，删项后不足两题或总分恒定时不估计 α。"
            "不自动反向计分。接近恒定的总分可能导致极不稳定的负值。"
        )
    warnings.append(precision_note)
    n = next(
        (
            int(getattr(result, k))
            for k in ("n_used", "n_cases", "n_obs", "n_complete", "n_total", "k")
            if isinstance(getattr(result, k, None), Integral)
        ),
        None,
    )
    meta = output.get("missing_meta") or {}
    if n is None:
        used_frame = chart_frame(source, output)
        if used_frame is not None:
            n = len(used_frame.dropna(subset=columns))
        else:
            n = len(source.dropna(subset=columns))
        contingency = getattr(result, "contingency_table", None)
        if isinstance(contingency, pd.DataFrame):
            n = int(contingency.to_numpy().sum())
    if hasattr(result, "n_matrix"):
        pairs = result.n_matrix.to_numpy()[np.triu_indices(len(result.n_matrix), k=1)]
        positive = pairs[np.isfinite(pairs)]
        n_range = (
            [int(positive.min()), int(positive.max())] if positive.size else [0, 0]
        )
        n = n_range[1]
        if n_range[0] != n_range[1]:
            warnings.append(
                f"各相关配对使用 {n_range[0]}–{n_range[1]} 个有效观测，样本量以逐对结果表为准。"
            )
    else:
        n_range = [n, n]
    if plan["method"] == "descriptive":
        counts = pd.to_numeric(output["descriptive"]["N"], errors="coerce").dropna()
        n = int(counts.max()) if len(counts) else 0
        n_range = [int(counts.min()), n] if len(counts) else [0, 0]
        summary = f"已完成 {len(plan['variables'])} 个变量的描述统计，有效观测数为 {n_range[0]}–{n_range[1]}。"
    else:
        summary = format_result_summary(output)
        if plan["method"] == "meta":
            from src.analysis.meta_analysis import format_meta_report

            summary = format_meta_report(result)
        elif plan["method"] == "hlm":
            kind = "随机截距与随机斜率" if result.random_slopes else "随机截距"
            summary = (
                f"两水平{kind}模型成功收敛，纳入 {result.n_groups} 个群组、{result.n_total} 个完整个案。"
                f"中心化策略为 {result.centering}。ICC = {result.icc:g}，"
                f"随机截距方差 = {result.random_effect_var:g}，残差方差 = {result.residual_var:g}。"
                "请结合固定效应估计、模型设计和警告判断结果。"
            )
        if not summary.strip() or summary in {"未知结果类型。", "Unknown result type."}:
            summary = (
                f"{definition['label']}已完成。请核对汇总表、模型诊断和警告后采用结果。"
            )
    preprocessing = {
        k: _cell(meta.get(k))
        for k in ("n_before", "n_after", "rows_removed", "description_zh")
        if k in meta
    }
    prepared_n = preprocessing.get("n_after")
    final_screen = {"regression": "回归完整个案筛选", "paired_ttest": "完整配对筛选"}.get(plan["method"])
    if final_screen and isinstance(prepared_n, int) and prepared_n > n:
        description = preprocessing.get("description_zh") or ""
        if plan["method"] == "paired_ttest" and execution.missing_strategy == "mean_imputation" and any(
            pd.api.types.is_bool_dtype(source[name].dtype) and source[name].isna().any()
            for name in columns
        ):
            description += "逻辑类型测量的缺失值不作均值插补。"
        preprocessing.update(
            n_after=n,
            rows_removed=len(source) - n,
            description_zh=f"{description}{final_screen}另排除 {prepared_n - n} 行，有效 N={n}。",
        )
    if plan["method"] == "chi_square":
        preprocessing.update(
            n_before=len(source),
            n_after=n,
            rows_removed=len(source) - n,
            description_zh=f"两列共 {len(source)} 条记录，剔除缺失、空白和非有限类别后保留 {n} 条。",
        )
    scalar = {
        name: _cell(getattr(result, name, None))
        for name in (
            "p_value",
            "t_statistic",
            "df",
            "effect_size",
            "effect_size_name",
            "r_squared",
            "adj_r_squared",
            "f_stat",
            "f_p",
            "ci_lower",
            "ci_upper",
            "estimate",
            "n_factors",
            "kmo",
            "bartlett_p",
            "chi_sq",
            "yates_corrected",
            "is_welch",
            "comparison",
        )
        if getattr(result, name, None) is not None
    }
    for name in (
        "icc",
        "n_groups",
        "random_effect_var",
        "residual_var",
        "r2_marginal",
        "r2_conditional",
        "lrt_chi2",
        "lrt_p",
        "pooled_effect",
        "pooled_se",
        "q_statistic",
        "i_squared",
        "tau_squared",
        "k",
    ):
        if getattr(result, name, None) is not None:
            scalar[name] = _cell(getattr(result, name))
    if plan["method"] == "split_half":
        scalar["split_half_r"] = _cell(result.split_half_r)
    if plan["method"] in ("reliability", "split_half"):
        scalar["confidence"] = result.confidence_level
        preprocessing.update(
            n_before=len(source), n_after=n, rows_removed=len(source) - n,
            imputed_cells=dict(meta.get("imputed_cells") or {}),
            oob_intercepted=dict(meta.get("oob_intercepted") or {}),
        )
    versions = {}
    for package in ("numpy", "pandas", "scipy", "statsmodels", "pingouin", "semopy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    response = dict(
        title=definition["label"],
        n=n,
        n_range=n_range,
        tables=tables,
        summary=summary,
        warnings=list(dict.fromkeys(warnings)),
        method=plan["method"],
        canonical_method_id=output.get("canonical_method_id"),
        settings=asdict(execution),
        statistics=scalar,
        preprocessing=preprocessing,
        snapshot_id=output.get("snapshot_id"),
        versions=versions,
        precision=precision_note,
        schema="psy-desk/aggregate-result/v1",
    )
    if plan["method"] in _PAIRED_RANKS:
        from .rank_reference import record_paired_rank

        record_paired_rank(response, result, len(source), meta)
    if plan["method"] in _GROUP_RANKS:
        from .rank_reference import record_group_rank

        record_group_rank(response, result, len(source), meta)
    if plan["method"] in {"anova", "welch_anova"}:
        from .oneway_reference import record_oneway

        record_oneway(response, result, len(source), meta)
    if plan["method"] == "two_way_anova":
        from .factorial_reference import record_factorial

        record_factorial(response, result, len(source), meta, _table)
    if plan["method"] == "repeated_anova":
        from .within_reference import record_within

        record_within(response, result, len(source), meta)
    if plan["method"] == "meta":
        response["unit"] = "项研究"
    if plan["method"] == "chi_square":
        response["category_modes"] = [
            "number" if pd.api.types.is_numeric_dtype(source[name])
            and not pd.api.types.is_bool_dtype(source[name]) else "text"
            for name in columns
        ]
    json.dumps(response, ensure_ascii=False, allow_nan=False)
    return response


def generate_run_code(run: dict, language: str) -> str:
    """Preserve numeric versus text ordering without exporting observed categories."""
    plan = run["plan"]
    if language == "r" and plan.get("method") in _GROUP_RANKS | {"anova", "welch_anova"}:
        hint = (run.get("result") or {}).get("group_order_hint")
        return generate_code(plan, language, group_order=hint)
    if language == "r" and plan.get("method") in {"chi_square", "fisher_exact", "chi_square_gof"}:
        from .categorical_reference import order_modes

        return generate_code(plan, language, category_modes=order_modes(run))
    text = generate_code(plan, language)
    if plan.get("method") in {"pearson", "spearman"} and (
        (plan.get("options") or {}).get("missing_strategy", "listwise") == "listwise"
    ):
        counts = (run.get("result") or {}).get("n_range")
        if isinstance(counts, list) and len(counts) == 2 and counts[0] != counts[1]:
            text = (
                "# 此历史记录的完整观测配对人数不一致。当前脚本按完整行重算，"
                "请重新分析后核对结果。\n" + text
            )
    if plan.get("method") == "partial_corr":
        tables = (run.get("result") or {}).get("tables", [])
        if any(t.get("title") == "逐对相关结果" and len(t.get("rows", [])) > 1 for t in tables):
            text = (
                "# 此记录由旧版全矩阵检验生成。当前只复算目标对的原始 p，"
                "不复用旧矩阵的多重校正标记。\n" + text
            )
    return text


def generate_code(plan: dict, language: str, *, category_modes=None, group_order=None) -> str:
    """Return code as text. Generated scripts are never executed by the service."""
    adapter = _adapters().get(plan.get("method"))
    if not adapter:
        execution, _ = _build_plan(plan)
    if language not in {"r", "python"}:
        raise ValueError("复现脚本语言仅支持 python 或 r。")
    if language == "python":
        literal = json.dumps(plan, ensure_ascii=False, allow_nan=False)
        return (
            "# Psy-Analysis 新工作台设置重放，需要同版工作台及结果记录中的依赖。\n"
            "# 在数据与计分页导出对应版本为 data.parquet，放在运行目录，核对版本、列类型和特殊缺失编码。\n"
            "# 本脚本不连接外部服务。\n"
            "import json\nimport pandas as pd\nfrom src.desk.engine import analyze\n\n"
            "df = pd.read_parquet('data.parquet', engine='pyarrow')\n"
            f"plan = json.loads({literal!r})\n"
            "result = analyze(df, plan)\nprint(result['summary'])\n"
            "for table in result['tables']:\n"
            "    print(table['title'])\n"
            "    print(pd.DataFrame(table['rows'], columns=table['columns']))\n"
        )
    from .r_reference import reference

    base = reference(plan, category_modes=category_modes, group_order=group_order)
    if base:
        return base
    if adapter:
        generator = getattr(adapter[0], "generate_r", None)
        if generator is not None:
            return generator(plan)
        raise ValueError("此方法暂未提供经过核对的 R 脚本，请使用同版本 Python 重放。")
    from src.output.code_exporter import generate_reproducible_code

    source = generate_reproducible_code(execution, file_name="data.csv").get("r", "")
    if not source.strip() or source.strip().endswith("summary(df)"):
        raise ValueError("当前模型没有可核对的 R 实现，请使用 Python 重放。")
    return (
        "# R 独立核对参考脚本。尚未逐方法验证跨软件等价性。\n"
        "# 核对分组编码、缺失处理、估计方法、样本数及区间算法。\n"
        "# 未支持的参数与差异须人工核对。\n" + source
    )
