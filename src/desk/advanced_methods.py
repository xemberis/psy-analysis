"""Aggregate adapters for advanced local models.

Catalog discovery is lightweight. Estimators and table exporters are imported
only when an analysis is actually requested.
"""

from __future__ import annotations

import json
import math
from numbers import Integral, Real


def _field(key, label, kind="json", default=None, **extra):
    return dict(key=key, label=label, type=kind, default=default, **extra)


def catalog() -> list[dict]:
    common = [
        _field(
            "missing_strategy",
            "缺失处理",
            "select",
            "listwise",
            choices=[{"value": "listwise", "label": "完整观测"}],
        ),
    ]
    confidence = _field(
        "confidence", "置信水平", "number", 0.95, min=0.8, max=0.999, step=0.01
    )
    bootstrap = [
        _field(
            "n_bootstrap", "重抽样次数", "number", 1000, min=100, max=20000, step=100
        ),
        _field("seed", "随机种子", "number", 42, min=0, max=4294967295, step=1),
        _field(
            "bootstrap_method",
            "重抽样区间",
            "select",
            "bc",
            choices=[
                {"value": "bc", "label": "偏差校正"},
                {"value": "percentile", "label": "百分位"},
            ],
        ),
        _field("covariates", "协变量列表", default=[], example='["年龄", "基线分数"]'),
    ]
    entries = [
        {
            "id": "measurement_invariance",
            "label": "多组测量不变性",
            "category": "量表与效度",
            "min_vars": 4,
            "max_vars": 30,
            "group_count": 1,
            "description": "选择题项和分组列，填写完整因子映射。计算形态、弱、强不变性，逐阶段保存真实优化器收敛记录。",
            "fields": [
                *common,
                _field(
                    "factor_structure",
                    "因子与题项映射",
                    default={},
                    required=True,
                    example='{"F1":["q1","q2","q3","q4"]}',
                ),
            ],
        },
        {
            "id": "serial_mediation",
            "label": "链式中介（Model 6）",
            "category": "机制分析",
            "min_vars": 4,
            "max_vars": 4,
            "group_count": 0,
            "description": "严格按 X、M1、M2、Y 选择四列数值变量。协变量另填，区间基于同一批完整记录重抽样。",
            "fields": [*common, confidence, *bootstrap],
        },
        {
            "id": "moderated_mediation",
            "label": "有调节的中介",
            "category": "机制分析",
            "min_vars": 4,
            "max_vars": 4,
            "group_count": 0,
            "description": "依次选择 X、中介 M、调节 W、Y。当前入口要求 W 已完成数值编码；模型编号须符合研究假设。",
            "fields": [
                *common,
                confidence,
                *bootstrap,
                _field(
                    "process_model",
                    "PROCESS 模型",
                    "select",
                    "model7",
                    choices=[
                        {"value": f"model{x}", "label": f"Model {x}"}
                        for x in [7, 8, 14, 15, 58, 59]
                    ],
                ),
            ],
        },
        {
            "id": "hierarchical_regression",
            "label": "分层回归",
            "category": "回归与预测",
            "min_vars": 3,
            "max_vars": 30,
            "group_count": 0,
            "description": "首列为因变量，其余为预测变量。填写依次新增的变量块，每个预测变量只进入一次；各模型使用同一批完整个案。",
            "fields": [
                *common,
                _field(
                    "blocks",
                    "各步新增的变量块",
                    default=[],
                    required=True,
                    example='[["年龄"],["压力","支持"]]',
                ),
            ],
        },
        {
            "id": "ordinal_logistic",
            "label": "有序 Logistic 回归",
            "category": "分类数据",
            "min_vars": 2,
            "max_vars": 25,
            "group_count": 0,
            "description": "首列为有序结局，后续列为数值预测变量。必须明确从低到高的类别顺序，至少三个类别。",
            "fields": [
                *common,
                confidence,
                _field(
                    "category_order",
                    "从低到高的类别顺序",
                    default=[],
                    required=True,
                    example='["低","中","高"]',
                ),
            ],
        },
        {
            "id": "multinomial_logistic",
            "label": "多项 Logistic 回归",
            "category": "分类数据",
            "min_vars": 2,
            "max_vars": 25,
            "group_count": 0,
            "description": "首列为无序多分类结局，后续列为数值预测变量。至少三个类别，参考类别与各对比方向会保留在结果中。",
            "fields": [
                *common,
                confidence,
                _field(
                    "reference_category",
                    "参考类别（留空使用有效样本最多类别）",
                    default=None,
                    example='"对照"',
                ),
            ],
        },
    ]
    return entries


def _names(value, label):
    if not isinstance(value, list) or any(
        not isinstance(x, str) or not x.strip() for x in value
    ):
        raise ValueError(f"{label}必须为非空列名列表。")
    if len(value) != len(set(value)):
        raise ValueError(f"{label}不能重复。")
    return list(value)


def _finite(value, name, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{name}必须为 {low:g} 到 {high:g} 之间的有限数值。")
    return float(value)


def _prepare(df, spec):
    import numpy as np
    import pandas as pd

    from src.analysis.group_sample import missing_group_mask
    from src.parser.intent_resolver import AnalysisPlan

    methods = {item["id"]: item for item in catalog()}
    if not isinstance(spec, dict) or spec.get("method") not in methods:
        raise ValueError("请选择受支持的高级方法。")
    kind = spec["method"]
    definition = methods[kind]
    variables = _names(spec.get("variables"), "分析变量")
    groups = _names(spec.get("groups", []), "分组变量")
    if not definition["min_vars"] <= len(variables) <= definition["max_vars"]:
        raise ValueError(
            f"{definition['label']}需要 {definition['min_vars']} 到 {definition['max_vars']} 个分析变量。"
        )
    if len(groups) != definition["group_count"] or set(groups) & set(variables):
        raise ValueError(
            f"请选择 {definition['group_count']} 个不同于分析变量的分组列。"
        )
    options = spec.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("高级设置必须为对象。")  # noqa: TRY004 - API input contract uses ValueError.
    allowed = {f["key"] for f in definition["fields"]} | {"confidence"}
    extra = set(options) - allowed
    if extra:
        raise ValueError("此方法不接受设置：" + "、".join(sorted(extra)))
    if options.get("missing_strategy", "listwise") != "listwise":
        raise ValueError("当前高级适配使用同一批完整观测，不做隐式插补或逐对删除。")
    confidence = _finite(options.get("confidence", 0.95), "置信水平", 0.8, 0.999)
    if (
        kind in {"measurement_invariance", "hierarchical_regression"}
        and confidence != 0.95
    ):
        raise ValueError("该方法原内核仅支持默认 95% 置信口径。")
    covs = _names(options.get("covariates", []), "协变量")
    if set(covs) & (set(variables) | set(groups)):
        raise ValueError("协变量不能重复使用分析列或分组列。")
    columns = [*variables, *groups, *covs]
    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValueError("请提供非空且无重名列的数据。")
    absent = [x for x in columns if x not in df]
    if absent:
        raise ValueError("数据缺少列：" + "、".join(absent))
    frame = df[columns].copy(deep=True)
    numeric = (
        variables[1:]
        if kind in {"ordinal_logistic", "multinomial_logistic"}
        else variables
    )
    numeric = [*numeric, *covs]
    for name in numeric:
        raw = frame[name]
        values = pd.to_numeric(raw, errors="coerce")
        if (raw.notna() & values.isna()).any():
            raise ValueError(f"列「{name}」含非数值内容，请先编码或清洗。")
        frame[name] = values.replace([np.inf, -np.inf], np.nan)
    categories = (
        [*groups, *variables[:1]]
        if kind in {"ordinal_logistic", "multinomial_logistic"}
        else groups
    )
    for name in categories:
        frame[name] = frame[name].mask(missing_group_mask(frame[name].astype(object)))
    frame = frame.dropna(subset=columns).reset_index(drop=True)
    if frame.empty:
        raise ValueError("所选变量没有完整有效观测。")
    kwargs = {
        "test_type": kind,
        "confidence_level": confidence,
        "missing_strategy": "listwise",
        "covariates": covs,
    }
    if kind == "measurement_invariance":
        structure = options.get("factor_structure")
        if not isinstance(structure, dict) or not structure:
            raise ValueError("测量不变性需要因子到题项列表的映射。")
        items = []
        for name, raw in structure.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("因子名称必须为非空字符串。")
            members = _names(raw, "因子题项")
            if len(members) < 2:
                raise ValueError("每个因子至少需要两个题项。")
            items.extend(members)
        if len(items) != len(set(items)) or set(items) != set(variables):
            raise ValueError("因子映射须完整覆盖全部所选题项，每题仅属于一个因子。")
        labels = list(pd.unique(frame[groups[0]]))
        if len(set(map(str, labels))) != len(labels):
            raise ValueError("分组标签转为文本后重复，请先统一编码。")
        if len(labels) < 2:
            raise ValueError("测量不变性至少需要两个有效分组。")
        # The old kernel silently regularizes a singular covariance. Require a
        # positive definite matrix before calling it so that is never hidden.
        for _, group in frame.groupby(groups[0], observed=True):
            x = group[variables].to_numpy(dtype=float)
            if len(x) <= len(variables):
                raise ValueError("各组完整样本数必须大于所选题项数。")
            covariance = np.cov(x, rowvar=False, ddof=0)
            scale = float(np.max(np.diag(covariance)))
            if scale <= 0 or np.linalg.eigvalsh(covariance).min() <= scale * 1e-10:
                raise ValueError(
                    "组内题项协方差矩阵奇异或近似奇异，不能用隐式正则化代替识别检查。"
                )
        kwargs.update(
            dependent_vars=variables,
            independent_vars=groups,
            grouping_var=groups[0],
            factor_structure=structure,
        )
    elif kind == "hierarchical_regression":
        blocks = options.get("blocks")
        if not isinstance(blocks, list) or len(blocks) < 2:
            raise ValueError("分层回归至少需要两个按顺序新增的变量块。")
        clean_blocks = [_names(block, "变量块") for block in blocks]
        flat = [v for block in clean_blocks for v in block]
        if (
            any(not block for block in clean_blocks)
            or len(flat) != len(set(flat))
            or set(flat) != set(variables[1:])
        ):
            raise ValueError(
                "变量块须完整覆盖所选预测变量，每个变量只能进入一次，且每块非空。"
            )
        kwargs.update(
            dependent_vars=variables[:1],
            independent_vars=variables[1:],
            blocks=clean_blocks,
        )
    elif kind in {"serial_mediation", "moderated_mediation"}:
        count = options.get("n_bootstrap", 1000)
        seed = options.get("seed", 42)
        if (
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or not 100 <= count <= 20000
        ):
            raise ValueError("重抽样次数必须为 100 到 20000 的整数。")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, Integral)
            or not 0 <= seed < 2**32
        ):
            raise ValueError("随机种子必须为 0 到 4294967295 的整数。")
        mode = options.get("bootstrap_method", "bc")
        if mode not in {"bc", "percentile"}:
            raise ValueError("区间方法应为 bc 或 percentile。")
        kwargs.update(
            dependent_vars=variables[-1:],
            independent_vars=variables[:-1],
            n_bootstrap=int(count),
            bootstrap_seed=int(seed),
            bootstrap_method=mode,
        )
        if kind == "moderated_mediation":
            model = options.get("process_model", "model7")
            if model not in {f"model{x}" for x in [7, 8, 14, 15, 58, 59]}:
                raise ValueError("不支持该 PROCESS 模型编号。")
            kwargs["process_model"] = model
    else:
        kwargs.update(dependent_vars=variables[:1], independent_vars=variables[1:])
        if kind == "ordinal_logistic":
            order = options.get("category_order")
            if (
                not isinstance(order, list)
                or len(order) < 3
                or any(
                    isinstance(x, bool)
                    or not isinstance(x, (str, int, float))
                    or isinstance(x, float)
                    and not math.isfinite(x)
                    for x in order
                )
            ):
                raise ValueError(
                    "请明确列出至少三个类别，从低到高，不接受空值或非有限编码。"
                )
            kwargs["category_order"] = order
        elif (ref := options.get("reference_category")) is not None:
            if (
                isinstance(ref, bool)
                or not isinstance(ref, (str, int, float))
                or isinstance(ref, float)
                and not math.isfinite(ref)
            ):
                raise ValueError("参考类别必须为有限标量或文本。")
            kwargs["reference_category"] = ref
    return frame, AnalysisPlan(**kwargs), definition, len(df) - len(frame)


def analyze(df, plan: dict) -> dict:
    import importlib.metadata
    from dataclasses import asdict

    import pandas as pd

    from src.analysis.runner import run_analysis
    from src.desk.engine import _cell, _table
    from src.output.formatter import format_result_summary
    from src.output.result_tables import saved_details

    frame, execution, definition, removed = _prepare(df, plan)
    output = run_analysis(frame, execution)
    errors = [
        str(e.get("message", "分析失败"))
        for e in output.get("errors", [])
        if isinstance(e, dict) and e.get("severity") == "error"
    ]
    if errors:
        raise ValueError("；".join(dict.fromkeys(errors)))
    result = output.get("result")
    if result is None:
        raise ValueError("原统计内核未生成有效结果。")
    tables = []
    for title, table in saved_details(output, matrices=True).items():
        if block := _table(title, table):
            tables.append(block)
    for attr, title in [
        ("comparison_table", "多组模型比较"),
        ("bootstrap_ci", "重抽样区间"),
        ("contrasts", "间接效应差异"),
        ("std_coef_table", "完全标准化系数"),
    ]:
        if not any(t["title"] == title for t in tables) and (
            block := _table(title, getattr(result, attr, None))
        ):
            tables.append(block)
    warnings = [
        str(e["message"])
        for e in output.get("errors", [])
        if isinstance(e, dict) and e.get("message") and e.get("severity") != "error"
    ]
    for attr in ["warning", "missing_warning"]:
        if text := getattr(result, attr, None):
            warnings.append(str(text))
    warnings.extend(str(w) for w in (getattr(result, "warnings", []) or []))
    if removed:
        warnings.insert(
            0,
            f"按所选变量的完整记录分析，排除 {removed} 行，实际纳入 {len(frame)} 行。",
        )
    summary = format_result_summary(output)
    statistics = {}
    required_review = False
    if execution.test_type == "measurement_invariance":
        comparison = result.comparison_table
        if not isinstance(comparison, pd.DataFrame) or len(comparison) != 3:
            raise ValueError("不变性内核没有返回完整的三个嵌套模型。")
        values = pd.to_numeric(comparison["χ²"], errors="coerce")
        if (
            values.isna().any()
            or any(not math.isfinite(float(x)) for x in values)
            or (values < 0).any()
            or (values.diff().dropna() < -0.002).any()
        ):
            raise ValueError("不变性模型的有限值或嵌套顺序未通过核对。")
        diagnostics = getattr(result, "optimization_diagnostics", [])
        if (
            not result.converged
            or len(diagnostics) != len(result.groups) + 2
            or not all(row.get("converged") for row in diagnostics)
        ):
            raise ValueError("测量不变性缺少完整成功的收敛记录，不能发布拟合比较。")
        tables.append(
            {
                "title": "优化器收敛记录",
                "columns": ["阶段", "收敛", "采用算法", "目标函数", "迭代次数"],
                "rows": [
                    [
                        row["stage"],
                        "是",
                        row["selected"],
                        _cell(row["attempts"][-1]["objective"]),
                        row["attempts"][-1]["iterations"],
                    ]
                    for row in diagnostics
                ],
            }
        )
        summary = result.apa_text_zh
        statistics = {
            "n_per_group": result.n_per_group,
            "highest_level": result.highest_level,
            "converged": True,
            "optimization_diagnostics": diagnostics,
        }
    elif execution.test_type in {"serial_mediation", "moderated_mediation"}:
        path_summary = summary
        summary = (
            f"{definition['label']}使用 {len(frame)} 个完整观测、{execution.n_bootstrap} 次请求重抽样，"
            f"随机种子 {execution.bootstrap_seed}，{100 * execution.confidence_level:g}% {'偏差校正' if execution.bootstrap_method == 'bc' else '百分位'}区间。"
            "路径系数采用所选数值变量的样本内 z 标准化口径。"
            "请逐路径核对有效重抽样次数、区间和模型设定。\n" + path_summary
        )
        statistics = {
            "effect_size": _cell(result.effect_size),
            "effect_size_name": result.effect_size_name,
        }
    elif not summary.strip() or summary in {"未知结果类型。", "Unknown result type."}:
        summary = f"{definition['label']}完成，请核对各模型与系数表。"
    if not tables:
        raise ValueError("分析未提供可审阅的汇总表。")
    n = getattr(result, "n_obs", None) or getattr(result, "n_used", None) or len(frame)
    if execution.test_type == "measurement_invariance":
        n = sum(result.n_per_group.values())
    precision = "汇总表沿用原统计内核数值口径；部分指标已在内核内舍入。"
    warnings.append(precision)
    versions = {}
    for name in ["numpy", "pandas", "scipy", "statsmodels", "semopy"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    response = {
        "title": definition["label"],
        "n": int(n),
        "n_range": [int(n)] * 2,
        "tables": tables,
        "summary": summary,
        "warnings": list(dict.fromkeys(warnings)),
        "settings": asdict(execution),
        "statistics": statistics,
        "preprocessing": {
            "n_before": len(df),
            "n_after": int(n),
            "rows_removed": len(df) - int(n),
        },
        "versions": versions,
        "precision": precision,
        "method": execution.test_type,
        "canonical_method_id": execution.test_type,
        "snapshot_id": output.get("snapshot_id"),
        "requires_review": required_review,
        "schema": "psy-desk/aggregate-result/v1",
    }
    json.dumps(response, ensure_ascii=False, allow_nan=False)
    return response
