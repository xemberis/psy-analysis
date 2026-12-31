"""Explicit-input adapters for reliability and validity methods."""

from __future__ import annotations

import copy
import math


def _field(key, label, kind, default, **extra):
    return dict(key=key, label=label, type=kind, default=default, **extra)


def _choice(key, label, choices, default):
    return _field(
        key,
        label,
        "select",
        default,
        choices=[{"value": v, "label": t} for v, t in choices],
    )


def catalog():
    confidence = _field(
        "confidence", "置信水平", "number", 0.95, min=0.8, max=0.999, step=0.01
    )
    missing = _choice(
        "missing",
        "缺失、非数值与非有限测量",
        [("listwise", "整行排除并报告数量"), ("error", "发现后停止")],
        "listwise",
    )
    factors = _field(
        "factor_structure",
        "因子与题项映射",
        "json",
        {},
        example='{"F1":["Q1","Q2","Q3"],"F2":["Q4","Q5","Q6"]}',
        help="题项必须已完成反向计分，映射须覆盖全部所选题项且不得重复。",
    )
    specs = [
        (
            "ave_cr",
            "聚合效度 AVE 与组合信度 CR",
            1,
            80,
            0,
            "原始题项模式选择被试×题项数据并填写因子映射。载荷模式依次选择因子名、题项名、标准化载荷三列，有缺项或无效值时停止计算。",
            [
                _choice(
                    "input_mode",
                    "输入内容",
                    [("items", "原始题项：拟合 CFA"), ("loadings", "已有标准化载荷表")],
                    "items",
                ),
                factors,
            ],
        ),
        (
            "cohens_kappa",
            "两评分者 Cohen κ",
            2,
            2,
            0,
            "每行一个评分对象，依次选择两名评分者的分类评分。加权评分须明确类别等级顺序。",
            [
                confidence,
                _choice(
                    "weights",
                    "加权方式",
                    [
                        ("none", "无权（名义类别）"),
                        ("linear", "线性加权"),
                        ("quadratic", "二次加权"),
                    ],
                    "none",
                ),
                _field(
                    "category_order",
                    "类别等级顺序",
                    "json",
                    [],
                    example='["低","中","高"]',
                ),
            ],
        ),
        (
            "common_method_bias",
            "共同方法偏差检查",
            3,
            80,
            0,
            "选择原始题项得分，每行一名被试；Harman 检查仅作线索，不能证明不存在共同方法偏差。",
            [
                _choice(
                    "cmv_method",
                    "检查方式",
                    [("harman", "Harman 单因素"), ("ulmc", "Harman 与显式 ULMC 模型")],
                    "harman",
                ),
                factors,
            ],
        ),
        (
            "composite_reliability",
            "题项模型组合信度 CR",
            2,
            80,
            0,
            "输入被试×题项得分并填写因子映射；每因子单独拟合单因子 ML 模型，不是已给定载荷表。",
            [factors],
        ),
        (
            "criterion_validity",
            "效标关联效度",
            2,
            80,
            0,
            "依次选择量表题项，最后一列选外部效标；对完整作答题项求总分，再与效标作 Pearson 相关。",
            [
                confidence,
                _choice(
                    "criterion_kind",
                    "效标时间关系",
                    [("concurrent", "同期测量"), ("predictive", "后续测量")],
                    "concurrent",
                ),
            ],
        ),
        (
            "cvi",
            "内容效度指数 CVI",
            3,
            80,
            0,
            "每行一道待评题目，每列一位专家，评分只能为 1、2、3、4。这里的 N 是题目数。",
            [],
        ),
        (
            "discriminant_validity",
            "区分效度",
            0,
            80,
            0,
            "HTMT 输入被试×题项得分及因子映射；Fornell–Larcker 直接输入已估计的因子 AVE 与潜变量相关矩阵。",
            [
                _choice(
                    "criterion",
                    "检验准则",
                    [
                        ("htmt", "HTMT 原始题项"),
                        ("fornell_larcker", "Fornell–Larcker 已估计参数"),
                    ],
                    "htmt",
                ),
                factors,
                _field(
                    "threshold",
                    "HTMT 提示阈值",
                    "number",
                    0.85,
                    min=0.5,
                    max=1,
                    step=0.01,
                ),
                _field(
                    "ave", "各因子 AVE", "json", {}, example='{"F1":0.64,"F2":0.49}'
                ),
                _field(
                    "factor_correlations",
                    "潜变量相关矩阵",
                    "json",
                    {},
                    example='{"F1":{"F1":1,"F2":0.3},"F2":{"F1":0.3,"F2":1}}',
                ),
            ],
        ),
        (
            "fleiss_kappa",
            "多评分者 Fleiss κ",
            3,
            30,
            0,
            "每行一个对象，每列一名评分者，至少三名评分者的分类评分；不接受已经汇总的类别频数表。",
            [],
        ),
        (
            "icc",
            "组内相关系数 ICC",
            2,
            30,
            0,
            "每行一个对象，每列一名评分者，输入连续评分宽表；明确模型、绝对或相对一致性及单次或均分。",
            [
                confidence,
                _choice(
                    "icc_type",
                    "ICC 模型",
                    [
                        ("ICC1", "ICC1 单向随机、单次绝对一致"),
                        ("ICC2", "ICC2 双向随机、单次绝对一致"),
                        ("ICC3", "ICC3 双向混合、单次相对一致"),
                        ("ICC1k", "ICC1k 单向随机、评分均值"),
                        ("ICC2k", "ICC2k 双向随机、绝对一致均值"),
                        ("ICC3k", "ICC3k 双向混合、相对一致均值"),
                    ],
                    "ICC2",
                ),
            ],
        ),
        (
            "known_groups_validity",
            "已知组别效度",
            1,
            80,
            1,
            "选择量表题项与一个事先确定的分组变量；完整题项总分比较，两组为 Welch t，三组及以上为传统单因素 ANOVA。",
            [],
        ),
        (
            "test_retest",
            "重测信度",
            2,
            2,
            0,
            "依次选择同一被试的第一次和第二次总分，每行对应同一被试；相关反映稳定性，不等于绝对一致性。",
            [confidence],
        ),
    ]
    out = []
    for identifier, label, low, high, groups, hint, fields in specs:
        out.append(
            {
                "id": identifier,
                "label": label,
                "category": "测量信度与效度",
                "min_vars": low,
                "max_vars": high,
                "group_count": groups,
                "description": hint,
                "variables_hint": hint,
                "fields": copy.deepcopy(
                    [*fields, *([] if identifier == "cvi" else [missing])]
                ),
            }
        )
    return out


def _number(value, label, low=None, high=None):
    if isinstance(value, bool):
        raise ValueError(label + "须为有限数值。")  # noqa: TRY004
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(label + "须为有限数值。") from exc
    if (
        not math.isfinite(value)
        or low is not None
        and value < low
        or high is not None
        and value > high
    ):
        raise ValueError(label + "超出允许范围。")
    return value


def _factor_map(options, variables, minimum=2, count=1):
    factors = options.get("factor_structure")
    if not isinstance(factors, dict) or len(factors) < count:
        raise ValueError(f"至少填写 {count} 个因子的题项映射。")
    used = []
    for name, columns in factors.items():
        if name in variables or name == "__CMV__":
            raise ValueError("因子名不能与题项名或保留的方法因子名称相同。")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(columns, list)
            or len(columns) < minimum
        ):
            raise ValueError(f"每个因子须有名称和至少 {minimum} 个题项。")
        if not all(isinstance(c, str) and c in variables for c in columns):
            raise ValueError("因子映射含未选中的题项。")
        used.extend(columns)
    if len(set(used)) != len(used) or set(used) != set(variables):
        raise ValueError("因子映射须恰好覆盖所选题项，题项不能重复分配。")
    return factors


def _numeric(df, columns, options, minimum):
    import numpy as np
    import pandas as pd

    data = df[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    data = data.where(np.isfinite(data))
    bad = int(data.isna().any(axis=1).sum())
    if bad and options.get("missing", "listwise") == "error":
        raise ValueError("存在缺失、非数值或非有限测量，请先清理或选择整行排除。")
    data = data.dropna()
    if len(data) < minimum:
        raise ValueError(f"完整有效观测至少需要 {minimum} 行，当前为 {len(data)}。")
    return data, bad


def _check(df, plan):
    import pandas as pd

    if not isinstance(df, pd.DataFrame) or not isinstance(plan, dict):
        raise ValueError("需要有效数据表和分析设置。")  # noqa: TRY004
    spec = next((m for m in catalog() if m["id"] == plan.get("method")), None)
    if not spec:
        raise ValueError("测量方法不存在。")
    variables, groups, options = (
        plan.get("variables", []),
        plan.get("groups", []),
        plan.get("options", {}),
    )
    if (
        not isinstance(variables, list)
        or not isinstance(groups, list)
        or not isinstance(options, dict)
    ):
        raise ValueError("变量、分组及参数格式无效。")  # noqa: TRY004
    if (
        not all(isinstance(c, str) and c in df for c in variables + groups)
        or len(set(variables + groups)) != len(variables + groups)
        or not df.columns.is_unique
    ):
        raise ValueError("变量不存在、重复或同时被指定为题项与分组。")
    if (
        not spec["min_vars"] <= len(variables) <= spec["max_vars"]
        or len(groups) != spec["group_count"]
    ):
        raise ValueError("所选变量或分组数量不符合此方法要求。")
    allowed = {f["key"] for f in spec["fields"]}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError("此方法不支持参数：" + "、".join(sorted(unknown)))
    for field in spec["fields"]:
        value = options.get(field["key"], field["default"])
        if field["type"] == "select" and value not in [
            c["value"] for c in field["choices"]
        ]:
            raise ValueError(field["label"] + "无效。")
        if field["type"] == "number":
            _number(value, field["label"], field.get("min"), field.get("max"))
    return spec, variables, groups, options


def _package(
    spec,
    df,
    options,
    n,
    tables,
    summary,
    warnings=None,
    unit="被试",
    statistics=None,
    excluded=0,
):
    from .engine import _table

    prepared = [_table(name, table) for name, table in tables]
    return {
        "title": spec["label"],
        "n": int(n),
        "tables": [t for t in prepared if t],
        "summary": summary,
        "warnings": list(warnings or []),
        "settings": {
            "method": spec["id"],
            **{
                field["key"]: copy.deepcopy(options.get(field["key"], field["default"]))
                for field in spec["fields"]
            },
        },
        "unit": unit,
        "statistics": statistics or {},
        "preprocessing": {
            "n_before": len(df) if unit != "因子" else None,
            "n_after": int(n),
            "excluded_n": int(excluded),
            "missing": options.get("missing", "listwise"),
            "note": (
                "空白评分和非有限数值按缺失处理。有效的文本类别保留。"
                if spec["id"] in {"cohens_kappa", "fleiss_kappa"}
                else "非数值与非有限测量按缺失处理。"
            ),
        },
        "precision": {
            "legacy_table_rounding": "部分旧内核表及区间可能保留 2 至 4 位小数，具体见提示。"
        },
    }


def _loadings(df, variables, *, imported=False):
    import numpy as np
    import pandas as pd

    if len(variables) != 3:
        raise ValueError("载荷表请依次选因子名、题项名、标准化载荷三列。")
    data = df[variables].copy()
    data.columns = ["因子", "题目", "标准化载荷"]
    if (
        data.isna().any().any()
        or any(not isinstance(x, str) or not x.strip() for x in data["因子"])
        or any(not isinstance(x, str) or not x.strip() for x in data["题目"])
    ):
        raise ValueError("因子名、题项名与载荷必须完整。因子名和题项名请按文本导入。")
    if imported:
        factor_names = data["因子"].drop_duplicates().str.strip()
        if factor_names.duplicated().any():
            raise ValueError("存在因子名仅首尾空白不同的情况，请核对后统一命名。")
        data["因子"] = data["因子"].str.strip()
        data["题目"] = data["题目"].str.strip()
    if data["题目"].duplicated().any():
        raise ValueError("载荷表中的题项不能重复或跨因子重复。")
    column = data["标准化载荷"]
    values = pd.to_numeric(column, errors="coerce")
    if pd.api.types.is_complex_dtype(values.dtype) or any(isinstance(x, (bool, np.bool_)) for x in column):
        raise ValueError("标准化载荷须为实数，不能填布尔值或复数。")
    if values.isna().any() or not np.isfinite(values).all() or (values.abs() >= 1).any():
        raise ValueError(
            "标准化载荷必须有限且绝对值小于 1；边界或 Heywood 解需先核对模型。"
        )
    data["标准化载荷"] = values
    if (data.groupby("因子").size() < 2).any():
        raise ValueError("每个因子至少需要两个题项载荷。")
    return data


def _ave_table(loadings):
    import numpy as np
    import pandas as pd

    rows = []
    for name, group in loadings.groupby("因子", sort=False):
        values = group["标准化载荷"].to_numpy(dtype=float)
        if (values < 0).any():
            raise ValueError(
                "载荷存在负值，请先确认反向题与因子方向；适配器不会自动取绝对值。"
            )
        variance = float(np.sum(1 - values**2))
        cr = float(values.sum() ** 2 / (values.sum() ** 2 + variance))
        ave = float(np.mean(values**2))
        rows.append(
            {
                "因子": name,
                "题项数": len(group),
                "AVE": ave,
                "√AVE": math.sqrt(ave),
                "CR": cr,
            }
        )
    return pd.DataFrame(rows)


def analyze(df, plan):
    import numpy as np
    import pandas as pd

    spec, variables, groups, options = _check(df, plan)
    df = df.reset_index(drop=True)
    method = spec["id"]
    confidence = _number(options.get("confidence", 0.95), "置信水平", 0.8, 0.999)
    if method == "ave_cr":
        warnings = []
        imported = options.get("input_mode", "items") == "loadings"
        if imported:
            loads = _loadings(df, variables, imported=True)
            n, excluded, unit = len(loads), 0, "题项载荷"
            warnings.append(
                "输入为已估计标准化载荷，N 是载荷行数，不是原模型被试数。每题仅属于一个因子，默认误差方差为 1−λ²，未计入误差协方差。"
            )
            warnings.append(
                "本次只汇总已有载荷，未重新拟合模型。请结合原模型拟合及误差结构解释，不提供 AVE 或 CR 的置信区间。"
            )
        else:
            from src.analysis.cfa import confirmatory_factor_analysis

            factors = _factor_map(options, variables, minimum=3)
            data, excluded = _numeric(df, variables, options, 50)
            if (data.nunique() < 2).any():
                raise ValueError("题项没有变异，无法拟合测量模型。")
            fit = confirmatory_factor_analysis(data, factors)
            if fit.is_fallback or fit.converged is not True or fit.loadings is None or not fit.ave_per_factor:
                raise ValueError("CFA 未产生收敛的标准化载荷，未报告 AVE/CR。")
            loads = _loadings(fit.loadings, ["潜在变量", "观测变量", "标准载荷"])
            n, unit = len(data), "被试"
            warnings.extend(fit.warnings)
            warnings.append(
                "AVE/CR 需结合测量模型拟合、题项含义与误差结构解释；不提供其置信区间。"
            )
        detail = _ave_table(loads)
        summary = f"对 {len(detail)} 个因子计算 AVE 与 CR。"
        if imported:
            summary = f"用 {n} 条题项载荷计算 {len(detail)} 个因子的 AVE 与 CR。"
        result = _package(
            spec,
            df,
            options,
            n,
            [("因子 AVE 与 CR", detail)],
            summary,
            warnings,
            unit,
            excluded=excluded,
        )
        if imported:
            result["settings"]["missing"] = "error"
            result["preprocessing"].update(
                missing="error",
                note="载荷或名称缺失、载荷不合法时整表停止计算。所有计数均为题项载荷行数。",
            )
        return result
    if method == "cvi":
        from src.analysis.validity import content_validity_index

        data = df[variables].copy()
        data.index = [f"题目 {i + 1}" for i in range(len(data))]
        result = content_validity_index(data)
        detail = result.detail
        ave = result.main_value
        ua = float((detail["高相关专家数"] == len(variables)).mean())
        warnings = ["专家数与题项数须分别报告；阈值仅作提示，不能自动决定删除题目。"]
        if result.warning:
            warnings.append(result.warning)
        output = _package(
            spec,
            df,
            options,
            len(data),
            [
                (
                    "内容效度汇总",
                    pd.DataFrame(
                        [
                            {
                                "题目数": len(data),
                                "专家数": len(variables),
                                "S-CVI/Ave": ave,
                                "S-CVI/UA": ua,
                            }
                        ]
                    ),
                ),
                ("逐题内容效度", detail),
            ],
            f"{len(variables)} 位专家对 {len(data)} 道题目评分，S-CVI/Ave={ave:.9g}。",
            warnings,
            "题目",
            {"s_cvi_ave": ave, "s_cvi_ua": ua, "experts": len(variables)},
        )
        output["preprocessing"].update(
            missing="error", note="所有题目均需每位专家给出 1 至 4 的整数评分。"
        )
        return output
    if (
        method == "discriminant_validity"
        and options.get("criterion", "htmt") == "fornell_larcker"
    ):
        from src.analysis.validity import discriminant_fornell_larcker

        ave, source = options.get("ave"), options.get("factor_correlations")
        if (
            not isinstance(ave, dict)
            or len(ave) < 2
            or not all(isinstance(k, str) and k.strip() for k in ave)
        ):
            raise ValueError("至少输入两个因子的 AVE。")
        ave = {k: _number(v, "AVE", 0, 1) for k, v in ave.items()}
        if (
            not isinstance(source, dict)
            or set(source) != set(ave)
            or any(
                not isinstance(v, dict) or set(v) != set(ave) for v in source.values()
            )
        ):
            raise ValueError("相关矩阵的行列必须与 AVE 因子完全对应。")
        matrix = pd.DataFrame(source, dtype=object).loc[list(ave), list(ave)]
        result = discriminant_fornell_larcker(ave, matrix)
        matrix = matrix.astype(float)
        matrix = (matrix + matrix.T) * .5
        rows = [
            {
                "因子 A": a,
                "因子 B": b,
                "|r|": abs(matrix.loc[a, b]),
                "√AVE A": math.sqrt(ave[a]),
                "√AVE B": math.sqrt(ave[b]),
                "满足准则": abs(matrix.loc[a, b])
                < min(math.sqrt(ave[a]), math.sqrt(ave[b])),
            }
            for i, a in enumerate(ave)
            for b in list(ave)[i + 1 :]
        ]
        return _package(
            spec,
            df,
            options,
            len(ave),
            [("Fornell–Larcker 比较", pd.DataFrame(rows))],
            result.interpretation,
            [
                "使用的是输入的潜变量参数，未重新拟合 CFA；N 是因子数，原模型被试数需另行报告。"
            ]
            + ([result.warning] if result.warning else []),
            "因子",
            {"passed": result.fornell_larcker_pass},
        )
    if method in ("cohens_kappa", "fleiss_kappa"):
        from src.analysis import reliability

        data = reliability.prepare_ratings(df, variables)[variables]
        bad = int(data.isna().any(axis=1).sum())
        if bad and options.get("missing", "listwise") == "error":
            raise ValueError("评分存在缺失或空白，请先核对。")
        data = data.dropna()
        if method == "cohens_kappa":
            weights = options.get("weights", "none")
            order = options.get("category_order", [])
            if not isinstance(order, list) or any(
                type(x) not in (str, int, float)
                or isinstance(x, float)
                and not math.isfinite(x)
                for x in order
            ):
                raise ValueError("类别顺序应为有限数值或文本组成的数组。")
            if weights != "none" and len(order) < 2:
                raise ValueError("加权 κ 必须明确填写至少两个类别的等级顺序。")
            result = reliability.cohens_kappa(
                data,
                *variables,
                weights=None if weights == "none" else weights,
                confidence=confidence,
                category_order=order or None,
            )
        else:
            result = reliability.fleiss_kappa(data, variables)
        row = {
            "对象数": result.n_cases,
            "评分者数": len(variables),
            "κ": result.estimate,
            "区间下限": result.ci_lower if result.has_interval else None,
            "区间上限": result.ci_upper if result.has_interval else None,
        }
        notes = [result.warning] if result.warning else []
        if method == "fleiss_kappa":
            notes.append("仅提供 Fleiss κ 点估计，未估计置信区间。")
        elif result.has_interval:
            notes.append("κ 点估计保留计算精度；现有内核的区间端点保留三位小数。")
        return _package(
            spec,
            df,
            options,
            len(data),
            [("分类评分一致性", pd.DataFrame([row]))],
            f"{result.agreement_design}，κ={result.estimate:.6g}，完整对象数 {len(data)}。",
            notes,
            "评分对象",
            {"kappa": result.estimate},
            bad,
        )
    if method == "known_groups_validity":
        from src.analysis.known_groups import compare_groups

        comparison = compare_groups(
            df, variables, groups[0], strict=options.get("missing") == "error", sorted_labels=True
        )
        two = len(comparison.degrees) == 1
        degrees = dict(zip(["df"] if two else ["df1", "df2"], comparison.degrees))
        detail = comparison.detail.rename(columns={
            "组": "组别", "n": "有效人数", "M": "总分均值", "SD": "总分标准差"
        })
        detail["组别"] = detail["组别"].map(str)
        effect_name = "Cohen d（第一组减第二组）" if two else "η²"
        row = {
            "检验": "Welch t" if two else "单因素 ANOVA F",
            "统计量": comparison.statistic,
            **degrees,
            "p": comparison.probability,
            effect_name: comparison.effect,
        }
        warnings = ["差异显著不等于效度已被充分证明。"]
        if comparison.probability >= 0.05:
            warnings.append("组间差异未达显著，已知组别效度证据不足。")
        elif abs(comparison.effect) < (0.20 if two else 0.01):
            warnings.append("效应量较小，请结合量表用途判断实际意义。")
        report = _package(
            spec, df, options, comparison.n,
            [("已知组别比较", pd.DataFrame([row])), ("分组总分描述", detail)],
            "按组别标签排序比较完整作答的量表总分。"
            + ("两组效应方向为分组表第一组减第二组。" if two else ""),
            warnings,
            statistics={
                "statistic": comparison.statistic,
                "p": comparison.probability,
                "effect_size": comparison.effect,
                **degrees,
            },
            excluded=len(df) - comparison.n,
        )
        report["settings"]["group_order"] = detail["组别"].tolist()
        report["preprocessing"]["note"] = "缺失、空白或非有限分组与无效题项合并按行处理。"
        return report
    minimum = (
        50
        if method == "composite_reliability"
        else 10
        if method
        in (
            "criterion_validity",
            "test_retest",
            "common_method_bias",
            "discriminant_validity",
        )
        else 2
        if method == "icc"
        else 3
    )
    if method == "discriminant_validity":
        from src.analysis.validity import discriminant_htmt

        factors = _factor_map(options, variables, minimum=2, count=2)
        threshold = _number(options.get("threshold", 0.85), "HTMT 阈值", 0.5, 1)
        result = discriminant_htmt(df, factors, threshold)
        excluded = len(df) - result.n_cases
        if excluded and options.get("missing", "listwise") == "error":
            raise ValueError("存在缺失、非数值或非有限测量，请先清理或选择整行排除。")
        if result.n_cases < minimum:
            raise ValueError(f"完整有效观测至少需要 {minimum} 行，当前为 {result.n_cases}。")
        rows = []
        for i, a in enumerate(factors):
            for b in list(factors)[i + 1:]:
                value = float(result.detail.at[i, b])
                rows.append({
                    "因子 A": a, "因子 B": b, "HTMT": value,
                    "阈值": threshold, "超过阈值": value > threshold,
                })
        return _package(
            spec, df, options, result.n_cases,
            [("HTMT 因子对", pd.DataFrame(rows))],
            "使用完整作答题项的绝对 Pearson 相关计算 HTMT。" + result.interpretation,
            ["仅提供 HTMT 点估计，未提供 bootstrap 推断区间；阈值用于提示。"]
            + ([result.warning] if result.warning else []),
            statistics={"passed": result.fornell_larcker_pass, "max_htmt": result.main_value},
            excluded=excluded,
        )
    data, excluded = _numeric(df, variables, options, minimum)
    if method != "criterion_validity" and (data.nunique() < 2).any():
        raise ValueError("至少一个测量变量没有变异，请核对数据。")
    if method == "icc":
        from src.analysis.reliability import intraclass_correlation

        result = intraclass_correlation(
            data, variables, options.get("icc_type", "ICC2"), confidence
        )
        row = {
            "模型": result.icc_type,
            "ICC": result.estimate,
            "区间下限": result.ci_lower,
            "区间上限": result.ci_upper,
            "置信水平": confidence,
            "评分对象数": len(data),
            "评分者数": len(variables),
        }
        return _package(
            spec,
            df,
            options,
            len(data),
            [("ICC 结果", pd.DataFrame([row]))],
            result.agreement_design,
            [result.warning] if result.warning else [],
            "评分对象",
            {"icc": result.estimate},
            excluded,
        )
    if method == "test_retest":
        from src.analysis.reliability import retest_text, test_retest_reliability

        result = test_retest_reliability(data, *variables, confidence=confidence)
        low, high = result.ci_lower, result.ci_upper
        return _package(
            spec,
            df,
            options,
            len(data),
            [
                (
                    "重测相关",
                    pd.DataFrame(
                        [
                            {
                                "r": result.estimate,
                                "区间下限": low,
                                "区间上限": high,
                                "置信水平": confidence,
                                "配对人数": len(data),
                            }
                        ]
                    ),
                )
            ],
            f"重测 Pearson r={retest_text(result.estimate, 6)}，"
            f"{result.confidence_label} CI [{retest_text(low, 6)}, {retest_text(high, 6)}]，"
            f"共 {len(data)} 对。",
            ["按行配对，不自动按编号匹配；高相关不等于两次得分绝对一致。"]
            + ([result.warning] if result.warning else []),
            statistics={
                "r": result.estimate, "ci_lower": low, "ci_upper": high, "confidence": confidence,
                "n_complete": len(data),
            },
            excluded=excluded,
        )
    if method == "criterion_validity":
        from src.analysis.validity import criterion_validity

        result = criterion_validity(
            data,
            variables[:-1],
            variables[-1],
            options.get("criterion_kind", "concurrent"),
            confidence=confidence,
        )
        row = {
            "题项数": len(variables) - 1,
            "效标": variables[-1],
            "类型": result.detail.iloc[0]["类型"],
            "r": result.criterion_r,
            "p": result.criterion_p,
            "置信水平": confidence,
            "区间下限": result.criterion_ci_lower,
            "区间上限": result.criterion_ci_upper,
            "有效人数": result.n_cases,
        }
        return _package(
            spec, df, options, result.n_cases, [("效标关联", pd.DataFrame([row]))],
            result.interpretation, [result.warning],
            statistics={"r": result.criterion_r, "p": result.criterion_p,
                        "ci_lower": result.criterion_ci_lower, "ci_upper": result.criterion_ci_upper},
            excluded=excluded,
        )
    if method == "composite_reliability":
        from src.analysis.reliability import composite_reliability

        factors = _factor_map(options, variables)
        result = composite_reliability(data, factors)
        loads = result.item_stats
        if (
            loads is None
            or not np.isfinite(loads["标准化载荷"]).all()
            or (loads["误差方差"] <= 0).any()
        ):
            raise ValueError("单因子载荷出现边界或负误差方差，不能报告组合信度。")
        rows = [{"因子": k, "CR": v} for k, v in result.cr_per_factor.items()]
        return _package(
            spec,
            df,
            options,
            len(data),
            [("分因子组合信度", pd.DataFrame(rows)), ("单因子 ML 载荷", loads)],
            "各因子分别拟合单因子 ML 模型计算 CR。",
            [
                "现有内核的 CR 与载荷保留三位小数；没有 CR 置信区间。",
                "此结果不是联合 CFA 测量模型的 CR；若已完成 CFA，可使用 AVE/CR 的标准化载荷输入模式。",
            ]
            + ([result.warning] if result.warning else []),
            excluded=excluded,
        )

    if method == "common_method_bias":
        from src.analysis.cmv import common_method_bias, harman_pct

        factors = (
            _factor_map(options, variables, minimum=3, count=2)
            if options.get("cmv_method", "harman") == "ulmc"
            else None
        )
        result = common_method_bias(data, variables, factors)
        first_pct = result.harman_first_factor_pct
        tables = [
            (
                "Harman 未旋转主成分",
                pd.DataFrame(
                    [
                        {
                            "题项数": result.n_items,
                            "有效人数": result.n_obs,
                            "第一特征值": result.harman_first_eigenvalue,
                            "第一主成分解释率 %": first_pct,
                            "特征值大于 1 的数量": result.harman_n_factors_gt1,
                        }
                    ]
                ),
            )
        ]
        if factors:
            if not result.ulmc_performed or result.ulmc_comparison is None:
                raise ValueError(
                    "所选 ULMC 模型未成功估计，不回退为仅 Harman 的成功结果。"
                )
            comparison = result.ulmc_comparison
            fit_values = comparison.iloc[:2][["χ²", "df", "CFI", "TLI", "RMSEA"]].apply(
                pd.to_numeric, errors="coerce"
            )
            if (
                len(fit_values) != 2
                or not np.isfinite(fit_values.to_numpy()).all()
                or (fit_values["df"] <= 0).any()
            ):
                raise ValueError(
                    "ULMC 模型自由度或拟合指标不可估计，未形成有效模型比较。"
                )
            tables.append(("ULMC 与理论模型比较", result.ulmc_comparison))
        return _package(
            spec,
            df,
            options,
            len(data),
            tables,
            f"第一未旋转主成分解释率为 {harman_pct(first_pct)}%。",
            [
                "Harman 检查敏感度有限，低于经验阈值不能证明不存在共同方法偏差；应结合设计、来源与模型假设。",
            ]
            + (
                [
                    "ULMC 比较使用两个模型未舍入的拟合值。TLI 可能超出 0 至 1，请结合模型识别和变化方向解释。"
                ]
                if factors
                else []
            )
            + list(result.warnings),
            statistics={"first_factor_percent": first_pct},
            excluded=excluded,
        )
    raise ValueError("未找到此测量方法的执行路径。")
