"""Aggregate adapters for categorical tests, diagnostics and multivariate designs."""

from __future__ import annotations

import math
from copy import deepcopy


def _field(key, label, kind, default, **extra):
    return dict(key=key, label=label, type=kind, default=default, **extra)


def catalog():
    missing = _field(
        "missing_strategy",
        "缺失处理",
        "select",
        "listwise",
        choices=[
            {"value": "listwise", "label": "所选列完整观测（混合设计按完整被试）"}
        ],
    )
    alpha = _field("alpha", "显著性阈值", "number", 0.05, min=0.001, max=0.2, step=0.01)
    confidence = _field(
        "confidence", "置信水平", "number", 0.95, min=0.8, max=0.999, step=0.01
    )
    entries = [
        (
            "chi_square_gof",
            "卡方拟合优度",
            "分类数据",
            1,
            1,
            0,
            "选择一列逐人类别。默认比较已观测类别的均匀分布；自定义类别顺序可包含零频类别。",
            [
                _field(
                    "category_order",
                    "类别顺序（可选）",
                    "json",
                    [],
                    example='["A", "B", "C"]',
                ),
                _field(
                    "expected_props",
                    "期望比例（可选，按上述顺序）",
                    "json",
                    [],
                    example="[0.5, 0.3, 0.2]",
                ),
            ],
        ),
        (
            "fisher_exact",
            "Fisher 精确检验",
            "分类数据",
            2,
            2,
            0,
            "依次选择行、列两个二分类变量，输入逐人记录；默认双侧，展示实际列联表顺序。",
            [
                _field(
                    "alternative",
                    "备择假设",
                    "select",
                    "two-sided",
                    choices=[
                        {"value": "two-sided", "label": "双侧"},
                        {"value": "less", "label": "OR < 1"},
                        {"value": "greater", "label": "OR > 1"},
                    ],
                ),
                _field(
                    "row_order",
                    "行类别顺序（可选）",
                    "json",
                    [],
                    example='["对照", "实验"]',
                ),
                _field(
                    "column_order",
                    "列类别顺序（可选）",
                    "json",
                    [],
                    example='["否", "是"]',
                ),
            ],
        ),
        (
            "point_biserial",
            "点二列相关",
            "描述与关系",
            1,
            1,
            1,
            "选择一个连续变量和一个二分类分组列；结果显示二分类的 0/1 编码。",
            [confidence],
        ),
        (
            "normality_test",
            "正态性检验",
            "假设与诊断",
            1,
            30,
            0,
            "选择数值列，按所选列完整观测检验。自动模式在 N≤5000 用 Shapiro，更多用 D’Agostino K²。",
            [
                alpha,
                _field(
                    "test",
                    "检验方法",
                    "select",
                    "auto",
                    choices=[
                        {"value": "auto", "label": "自动选择"},
                        {"value": "shapiro", "label": "Shapiro–Wilk（N≤5000）"},
                        {"value": "dagostino", "label": "D’Agostino–Pearson K²（N≥8）"},
                    ],
                ),
            ],
        ),
        (
            "levene_test",
            "Levene 方差齐性检验",
            "假设与诊断",
            1,
            1,
            1,
            "选择一个数值变量及分组列。默认以组内中位数为中心（Brown–Forsythe）。",
            [
                alpha,
                _field(
                    "center",
                    "中心",
                    "select",
                    "median",
                    choices=[
                        {"value": "median", "label": "中位数（稳健）"},
                        {"value": "mean", "label": "均值（经典 Levene）"},
                    ],
                ),
            ],
        ),
        (
            "manova",
            "多元方差分析 MANOVA",
            "组间与前后测",
            2,
            12,
            1,
            "选择至少两个连续因变量和一个分类分组列；共同完整观测，默认优先查看 Pillai’s trace。",
            [],
        ),
        (
            "mixed_anova",
            "混合设计方差分析",
            "组间与前后测",
            1,
            30,
            2,
            "长表：选择一个因变量，分组依次选组内、组间因素，填写被试编号。宽表：按时点顺序选择至少两个测量列，另选一个组间因素，每行一名被试。",
            [
                _field(
                    "data_layout",
                    "数据形态",
                    "select",
                    "auto",
                    choices=[
                        {
                            "value": "auto",
                            "label": "自动（一个测量列为长表，多列为宽表）",
                        },
                        {"value": "long", "label": "长表：每人每条件一行"},
                        {"value": "wide", "label": "宽表：每人一行，时点分别成列"},
                    ],
                ),
                _field(
                    "subject",
                    "被试编号列名",
                    "json",
                    "",
                    required=False,
                    example='"participant_id"',
                    help='长表必填，如 "participant_id"。宽表可选，指定后将核对每人仅一行。',
                ),
                confidence,
                _field(
                    "n_bootstrap",
                    "偏 η² 分层被试重抽样次数（0 不计算区间）",
                    "number",
                    0,
                    min=0,
                    max=10000,
                    step=100,
                ),
                _field(
                    "seed",
                    "重抽样随机种子",
                    "number",
                    42,
                    min=0,
                    max=2147483647,
                    step=1,
                ),
                _field(
                    "item_ranges",
                    "所选测量的合法范围（均值插补时使用）",
                    "json",
                    {},
                    example='{"pre":[1,7],"post":[1,7]}',
                ),
            ],
        ),
        (
            "two_way_rm_anova",
            "双因素重复测量方差分析",
            "组间与前后测",
            4,
            36,
            0,
            "全被试内 A×B 宽表设计（每行一名被试）。按 A1B1、A1B2…A2B1、A2B2 行优先顺序选取全部 A×B 个测量列，并填写两因素水平名称。",
            [
                _field("factor_a_name", "因素 A 名称", "json", "因素A", example='"情绪效价"'),
                _field(
                    "factor_a_levels",
                    "因素 A 水平列表（至少 2 级）",
                    "json",
                    ["A1", "A2"],
                    required=True,
                    example='["积极", "消极"]',
                ),
                _field("factor_b_name", "因素 B 名称", "json", "因素B", example='"一致性"'),
                _field(
                    "factor_b_levels",
                    "因素 B 水平列表（至少 2 级）",
                    "json",
                    ["B1", "B2"],
                    required=True,
                    example='["一致", "不一致"]',
                ),
                dict(confidence, label="简单比较的同时置信水平"),
            ],
        ),
    ]
    return [
        {
            "id": i,
            "label": label,
            "category": cat,
            "min_vars": low,
            "max_vars": high,
            "group_count": groups,
            "description": hint,
            "variables_hint": hint,
            "groups_hint": "按方法说明依次选择分组列。",
            "fields": deepcopy(
                [
                    dict(
                        missing,
                        choices=[
                            {"value": "listwise", "label": "完整被试"},
                            {
                                "value": "pairwise",
                                "label": "完整混合设计（不保留单次观测）",
                            },
                            {
                                "value": "mean_imputation",
                                "label": "按测量条件均值插补（保留记录）",
                            },
                            {
                                "value": "drop_column",
                                "label": "沿用旧列缺失策略（不能移除设计所需列）",
                            },
                        ],
                    )
                    if i == "mixed_anova"
                    else missing,
                    *fields,
                ]
            ),
            **(
                {
                    "layouts": {
                        "long": {"min_vars": 1, "max_vars": 1, "group_count": 2},
                        "wide": {"min_vars": 2, "max_vars": 30, "group_count": 1},
                    }
                }
                if i == "mixed_anova"
                else {}
            ),
        }
        for i, label, cat, low, high, groups, hint, fields in entries
    ]


def _finite(value, label, default):
    from numbers import Real

    value = default if value is None else value
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 < value < 1
    ):
        raise ValueError(f"{label}必须是 0 到 1 之间的有限数值。")
    return float(value)


def _validated(df, plan):
    import pandas as pd

    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValueError("需要非空且没有重名列的数据表。")
    if not isinstance(plan, dict):
        raise ValueError("分析设置应为对象。")  # noqa: TRY004 - HTTP validation contract
    definition = next((x for x in catalog() if x["id"] == plan.get("method")), None)
    if definition is None:
        raise ValueError("未找到此统计方法。")
    variables, groups = plan.get("variables"), plan.get("groups", [])
    if not isinstance(variables, list) or not isinstance(groups, list):
        raise ValueError("变量和分组应为列名列表。")  # noqa: TRY004 - HTTP validation contract
    columns = variables + groups
    if any(not isinstance(c, str) or c not in df for c in columns) or len(
        set(columns)
    ) != len(columns):
        raise ValueError("变量不存在或被重复分配。")
    if definition["id"] == "mixed_anova":
        from .engine import effective_definition

        definition = effective_definition(definition, plan)
    if (
        not definition["min_vars"] <= len(variables) <= definition["max_vars"]
        or len(groups) != definition["group_count"]
    ):
        raise ValueError("变量或分组数量与方法不符，请查看操作说明。")
    options = plan.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("高级设置应为对象。")  # noqa: TRY004 - HTTP validation contract
    allowed = {f["key"] for f in definition["fields"]}
    if set(options) - allowed:
        raise ValueError("此方法含不支持的高级设置。")
    if definition["id"] == "mixed_anova":
        if options.get("missing_strategy", "listwise") not in {
            "listwise",
            "pairwise",
            "mean_imputation",
            "drop_column",
        }:
            raise ValueError("混合设计的缺失处理设置无法识别。")
    elif options.get("missing_strategy", "listwise") != "listwise":
        raise ValueError("此方法只支持完整观测，未进行自动插补。")
    return definition, variables, groups, options


def _numeric(df, columns):
    import numpy as np
    import pandas as pd

    out = df.copy(deep=True)
    for column in columns:
        if pd.api.types.is_bool_dtype(out[column]):
            raise ValueError(f"「{column}」是布尔变量，请核对连续变量编码。")
        values = pd.to_numeric(out[column], errors="coerce")
        if (out[column].notna() & values.isna()).any():
            raise ValueError(f"「{column}」含非数值答案，请先清洗或编码。")
        out[column] = values.replace([np.inf, -np.inf], np.nan).astype(float)
    return out


def _clean(df, columns, numeric=()):
    from src.analysis.group_sample import missing_group_mask

    out = _numeric(df.loc[:, columns], numeric)
    for col in set(columns) - set(numeric):
        out = out.loc[~missing_group_mask(out[col])]
    return out.dropna().copy()


def _levels(series, configured=None):
    from numbers import Real

    import pandas as pd

    values = series.unique().tolist()
    if configured:
        if not isinstance(configured, list) or any(
            isinstance(v, (list, dict, tuple))
            or v is None
            or (isinstance(v, Real) and not math.isfinite(v))
            for v in configured
        ):
            raise ValueError("类别顺序应为无缺失、无重复的类别列表。")
        if any(isinstance(value, str) and not value.strip() for value in configured):
            raise ValueError("空白标签表示缺失，不能作为类别顺序中的零频类别。")
        # Python's equality makes True == 1. The labels are distinct categories.
        keys = {(pd.api.types.is_bool(value), value) for value in configured}
        if (
            not pd.Index(configured).is_unique
            or any((pd.api.types.is_bool(value), value) not in keys for value in values)
        ):
            raise ValueError("类别顺序必须包含全部观测类别，类别类型须一致，且不能重复。")
        return list(configured)
    if configured is not None and not isinstance(configured, list):
        raise ValueError("类别顺序应为列表。")
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=lambda x: (type(x).__name__, str(x)))


def _table(title, columns, rows):
    from .engine import _cell

    return {
        "title": title,
        "columns": columns,
        "rows": [[_cell(v) for v in row] for row in rows],
    }


def _frame(title, frame):
    from .engine import _table as convert

    return convert(title, frame)


def _safe(value):
    from .engine import _cell

    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    return _cell(value)


def _base(definition, source_n, n, settings, tables, summary, warnings=(), **extra):
    import importlib.metadata

    versions = {}
    for name in ("scipy", "pandas", "statsmodels", "pingouin"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return _safe(
        dict(
            title=definition["label"],
            n=int(n),
            tables=[t for t in tables if t],
            summary=summary,
            warnings=list(warnings),
            settings=deepcopy(settings),
            unit="观测",
            preprocessing={
                "n_before": int(source_n),
                "n_after": int(n),
                "excluded": int(source_n - n),
            },
            versions=versions,
            schema="psy-desk/aggregate-result/v1",
            **extra,
        )
    )


def _gof(df, definition, variables, options):
    import pandas as pd

    from src.analysis.chi_square import chi_square_gof

    column = variables[0]
    clean = _clean(df, variables)
    levels = _levels(clean[column], options.get("category_order"))
    if not 2 <= len(levels) <= 100:
        raise ValueError("拟合优度需要 2 到 100 个类别；编号列不适合当作分类结果。")
    clean[column] = pd.Categorical(clean[column], categories=levels, ordered=True)
    proportions = options.get("expected_props")
    if proportions is not None and not isinstance(proportions, list):
        raise ValueError("期望比例应为数值列表。")
    if proportions and any(isinstance(v, bool) for v in proportions):
        raise ValueError("期望比例不能使用布尔值。")
    result = chi_square_gof(clean, column, expected_props=proportions or None)
    settings = {
        "method": definition["id"],
        "category_order": levels,
        "expected_props": result.contingency_table["期望比例"].tolist(),
        "missing_strategy": "listwise",
        "confidence": 0.95,
    }
    stats = {
        "chi_square": result.chi_sq,
        "df": result.df,
        "p": result.p_value,
        "cohen_w": result.effect_size,
    }
    tables = [
        _frame("类别与期望分布", result.contingency_table),
        _table(
            "拟合优度检验",
            ["χ²", "df", "p", "Cohen w", "95% CI 下限", "95% CI 上限"],
            [
                [
                    result.chi_sq,
                    result.df,
                    result.p_value,
                    result.effect_size,
                    result.effect_size_ci_lower,
                    result.effect_size_ci_upper,
                ]
            ],
        ),
    ]
    return _base(
        definition,
        len(df),
        len(clean),
        settings,
        tables,
        "比较逐人类别频数与指定期望分布。类别顺序和期望比例见表，未从数据估计分布参数。",
        [result.warning] if result.warning else [],
        statistics=stats,
    )


def _fisher(df, definition, variables, options):
    import pandas as pd
    from scipy.stats import fisher_exact

    clean = _clean(df, variables)
    rows = _levels(clean[variables[0]], options.get("row_order"))
    cols = _levels(clean[variables[1]], options.get("column_order"))
    if (
        len(rows) != 2
        or len(cols) != 2
        or any(x not in clean[variables[0]].values for x in rows)
        or any(x not in clean[variables[1]].values for x in cols)
    ):
        raise ValueError("Fisher 精确检验需要两个实际各含两个水平的变量。")
    table = pd.crosstab(clean[variables[0]], clean[variables[1]]).reindex(
        index=rows, columns=cols, fill_value=0
    )
    alternative = options.get("alternative", "two-sided")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("请选择有效的备择假设。")
    result = fisher_exact(table.to_numpy(), alternative=alternative)
    odds = float(result.statistic)
    warnings = (
        []
        if math.isfinite(odds)
        else ["样本比值比因零单元格为无穷大；p 值仍为精确检验结果。"]
    )
    return _base(
        definition,
        len(df),
        len(clean),
        {
            "method": definition["id"],
            "row_order": rows,
            "column_order": cols,
            "alternative": alternative,
            "missing_strategy": "listwise",
        },
        [
            _table(
                "2×2 列联表",
                [variables[0] + " / " + variables[1], *map(str, cols)],
                [[label, *table.loc[label].tolist()] for label in rows],
            ),
            _table(
                "Fisher 精确检验",
                ["样本 OR", "p", "备择假设"],
                [[odds if math.isfinite(odds) else "∞", result.pvalue, alternative]],
            ),
        ],
        "OR 按显示的 2×2 表计算为 a×d/(b×c)。单侧方向依赖行列顺序；检验未使用连续性校正。",
        warnings,
        statistics={
            "odds_ratio": odds if math.isfinite(odds) else None,
            "p": float(result.pvalue),
        },
    )


def _point(df, definition, variables, groups, options):
    import numpy as np
    from scipy.stats import pointbiserialr

    from src.analysis.correlation import point_biserial_corr
    from src.analysis.correlation_math import fisher_limits

    from .tables import _preview_cell

    dv, iv = variables[0], groups[0]
    clean = _clean(df, [dv, iv], [dv])
    if len(clean) < 3 or clean[dv].nunique() < 2 or clean[iv].nunique() != 2:
        raise ValueError(
            "点二列相关需要至少三条有效观测、非常量数值变量及两个分组水平。"
        )
    confidence = _finite(options.get("confidence"), "置信水平", 0.95)
    result = point_biserial_corr(clean, dv, iv, confidence=confidence)
    levels = result.binary_levels
    binary = clean[iv].map({levels[0]: 0, levels[1]: 1}).to_numpy(dtype=float)
    # Keep the numerical mapping intact and preserve its original labels in the UI.
    display_levels = [_preview_cell(level, identifier=True) for level in levels]
    raw = pointbiserialr(binary, clean[dv].to_numpy(dtype=float))
    if not np.isfinite([raw.statistic, raw.pvalue]).all():
        raise ValueError("相关检验未得到有限结果，请检查变量和样本。")
    low, high = fisher_limits(float(raw.statistic), len(clean), confidence)
    warns = (
        [] if low is not None else ["有效观测不足四条，未计算 Fisher-z 近似置信区间。"]
    )
    table = _table(
        "点二列相关",
        ["连续变量", "二分类变量", "N", "r_pb", "p", "CI 下限", "CI 上限"],
        [[dv, iv, len(clean), raw.statistic, raw.pvalue, low, high]],
    )
    coding = _table(
        "编码与组内描述",
        ["原类别", "编码", "N", "均值", "SD"],
        [
            [
                display_levels[i],
                i,
                int(clean[iv].eq(level).sum()),
                clean.loc[clean[iv].eq(level), dv].mean(),
                clean.loc[clean[iv].eq(level), dv].std(),
            ]
            for i, level in enumerate(levels)
        ],
    )
    return _base(
        definition,
        len(df),
        len(clean),
        {
            "method": definition["id"],
            "confidence": confidence,
            "binary_order": display_levels,
            "missing_strategy": "listwise",
        },
        [table, coding],
        "按表中类别编码计算连续变量与二分类变量的 Pearson 等价相关。区间使用 Fisher-z 近似。",
        warns,
        statistics={
            "r": float(raw.statistic),
            "p": float(raw.pvalue),
            "ci_low": low,
            "ci_high": high,
        },
    )


def _diagnostic(df, definition, variables, groups, options):
    import numpy as np
    from scipy import stats

    alpha = _finite(options.get("alpha"), "显著性阈值", 0.05)
    clean = _clean(df, variables + groups, variables)
    rows, warnings, statistics = [], [], {}
    if definition["id"] == "normality_test":
        chosen = options.get("test", "auto")
        if chosen not in {"auto", "shapiro", "dagostino"}:
            raise ValueError("正态性检验方法无效。")
        method = (
            "shapiro"
            if chosen == "auto" and len(clean) <= 5000
            else "dagostino"
            if chosen == "auto"
            else chosen
        )
        if len(clean) < (3 if method == "shapiro" else 8) or (
            method == "shapiro" and len(clean) > 5000
        ):
            raise ValueError(
                "Shapiro 需要 3–5000 条完整观测；D’Agostino K² 至少需要 8 条。"
            )
        if method == "dagostino" and len(clean) < 20:
            warnings.append("D’Agostino K² 在少于 20 条观测时近似可能不够准确。")
        for column in variables:
            if clean[column].nunique() < 2:
                raise ValueError(f"「{column}」没有有效变异，无法检验正态性。")
            estimate = (
                stats.shapiro(clean[column])
                if method == "shapiro"
                else stats.normaltest(clean[column])
            )
            if not np.isfinite(estimate).all():
                raise ValueError("未得到有限的正态性检验结果。")
            rows.append(
                [
                    column,
                    len(clean),
                    "Shapiro–Wilk" if method == "shapiro" else "D’Agostino K²",
                    estimate.statistic,
                    estimate.pvalue,
                    "发现显著偏离" if estimate.pvalue < alpha else "未发现显著偏离",
                ]
            )
            statistics[column] = {
                "statistic": float(estimate.statistic),
                "p": float(estimate.pvalue),
            }
        settings = {
            "method": definition["id"],
            "test": method,
            "alpha": alpha,
            "missing_strategy": "listwise",
        }
        table = _table(
            "正态性检验", ["变量", "N", "检验", "统计量", "p", "按 α 的提示"], rows
        )
        summary = "所选数值列共同完整观测。p 不显著不证明正态，亦不单凭正态性检验自动改换统计方法。多变量诊断未进行多重比较校正。"
    else:
        center = options.get("center", "median")
        if center not in {"median", "mean"}:
            raise ValueError("Levene 中心应为 median 或 mean。")
        levels = _levels(clean[groups[0]])
        values = [
            clean.loc[clean[groups[0]].eq(g), variables[0]].to_numpy() for g in levels
        ]
        if len(values) < 2 or any(len(v) < 2 for v in values):
            raise ValueError("Levene 检验至少需要两组，每组至少两条有效观测。")
        estimate = stats.levene(*values, center=center)
        if not np.isfinite(estimate).all():
            raise ValueError("组内绝对偏差没有足够变异，Levene 检验无法计算。")
        statistics = {
            "F": float(estimate.statistic),
            "p": float(estimate.pvalue),
            "df1": len(levels) - 1,
            "df2": len(clean) - len(levels),
        }
        table = _table(
            "方差齐性检验",
            ["变量", "中心", "N", "组数", "F", "df1", "df2", "p"],
            [
                [
                    variables[0],
                    center,
                    len(clean),
                    len(levels),
                    statistics["F"],
                    statistics["df1"],
                    statistics["df2"],
                    statistics["p"],
                ]
            ],
        )
        settings = {
            "method": definition["id"],
            "center": center,
            "alpha": alpha,
            "missing_strategy": "listwise",
        }
        summary = (
            "以组内中位数为中心的检验亦称 Brown–Forsythe；未发现差异不证明方差相等，结果仅作诊断。"
            if center == "median"
            else "经典 Levene 检验以组内均值为中心。结果仅作诊断，不自动改变原分析方法。"
        )
    return _base(
        definition,
        len(df),
        len(clean),
        settings,
        [table],
        summary,
        warnings,
        statistics=statistics,
    )


def _multivariate(df, definition, variables, groups, options):
    import numpy as np
    import pandas as pd
    from statsmodels.multivariate.manova import MANOVA

    from src.analysis.manova import manova

    clean = _clean(df, variables + groups, variables)
    levels = _levels(clean[groups[0]])
    if len(levels) < 2 or any(clean[groups[0]].eq(g).sum() < 2 for g in levels):
        raise ValueError("MANOVA 至少需要两组且每组至少两条有效观测。")
    names = [f"dv_{i}" for i in range(len(variables))]
    safe = clean.rename(
        columns=dict(zip(variables, names)) | {groups[0]: "factor_group"}
    )
    safe["factor_group"] = pd.Categorical(
        safe["factor_group"].map({g: f"group_{i}" for i, g in enumerate(levels)})
    )
    residual = np.vstack(
        [
            safe.loc[safe.factor_group.eq(f"group_{i}"), names].to_numpy()
            - safe.loc[safe.factor_group.eq(f"group_{i}"), names].mean().to_numpy()
            for i in range(len(levels))
        ]
    )
    if len(clean) - len(levels) <= len(variables) or np.linalg.matrix_rank(
        residual
    ) < len(variables):
        raise ValueError(
            "MANOVA 残差自由度不足或因变量线性依赖，请增加样本或调整变量。"
        )
    centers = [
        safe.loc[safe.factor_group.eq(f"group_{i}"), names].mean().to_numpy()
        for i in range(len(levels))
    ]
    if all(np.array_equal(center, centers[0]) for center in centers[1:]):
        # H is exactly zero. Statsmodels drops all zero roots before Roy's
        # maximum and can fail; Pillai's exact V=0,F=0,p=1 remains defined.
        p, q, v = len(variables), len(levels) - 1, len(clean) - len(levels)
        s = min(p, q)
        return _base(
            definition,
            len(df),
            len(clean),
            {
                "method": definition["id"],
                "group_order": levels,
                "missing_strategy": "listwise",
                "primary_test": "Pillai's trace",
            },
            [
                _table(
                    "分组的多元检验（原始精度）",
                    ["检验", "统计量", "F", "假设 df", "误差 df", "p"],
                    [["Pillai's trace", 0.0, 0.0, p * q, s * (v - p + s), 1.0]],
                )
            ],
            "各组观测均值向量完全相同，Pillai’s trace 为 0，F 为 0，p 为 1。",
            [
                "零效应的特征根分解仅报告 Pillai 检验；其他多元统计量及单变量后续检验未提供。"
            ],
            statistics={"Pillai's trace": {"value": 0.0, "F": 0.0, "p": 1.0}},
        )
    try:
        legacy = manova(safe, names, "factor_group")
        raw = (
            MANOVA.from_formula(" + ".join(names) + " ~ factor_group", data=safe)
            .mv_test()
            .results["factor_group"]["stat"]
        )
    except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
        raise ValueError(
            "多元模型数值分解失败，请核对因变量尺度、样本和线性依赖。"
        ) from exc
    if not np.isfinite(
        raw[["Value", "F Value", "Num DF", "Den DF", "Pr > F"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("多元检验未得到有限结果，请检查设计与残差。")
    multi = _table(
        "分组的多元检验（原始精度）",
        ["检验", "统计量", "F", "假设 df", "误差 df", "p"],
        [
            [
                name,
                row["Value"],
                row["F Value"],
                row["Num DF"],
                row["Den DF"],
                row["Pr > F"],
            ]
            for name, row in raw.iterrows()
        ],
    )
    desc = legacy.descriptive.copy()
    desc["因变量"] = desc["因变量"].replace(dict(zip(names, variables)))
    desc["组别"] = desc["组别"].replace(
        {f"group_{i}": str(g) for i, g in enumerate(levels)}
    )
    uni = legacy.univariate_tests.copy()
    uni["因变量"] = uni["因变量"].replace(dict(zip(names, variables)))
    warnings = [legacy.warning] if legacy.warning else []
    warnings.append(
        "单变量后续 ANOVA 为探索性、未校正多重比较，使用现有内核的显示精度；主要推断请查看原始精度多元检验。"
    )
    return _base(
        definition,
        len(df),
        len(clean),
        {
            "method": definition["id"],
            "group_order": levels,
            "missing_strategy": "listwise",
            "primary_test": "Pillai's trace",
        },
        [multi, _frame("分组描述", desc), _frame("探索性单变量 ANOVA", uni)],
        "以多个因变量联合比较分类组别，默认优先查看 Pillai’s trace；不把数值组码当连续协变量。",
        warnings,
        statistics={
            name: {
                "value": float(row["Value"]),
                "F": float(row["F Value"]),
                "p": float(row["Pr > F"]),
            }
            for name, row in raw.iterrows()
        },
    )


def _mixed(df, definition, variables, groups, options):
    from numbers import Integral

    import numpy as np

    from src.analysis.group_sample import missing_group_mask
    from src.analysis.mixed_design import mixed_test
    from src.analysis.mixed_sample import mixed_records, subject_matrix

    layout = options.get("data_layout", "auto")
    if layout == "auto":
        layout = "wide" if len(variables) >= 2 else "long"
    subject = options.get("subject") or None
    columns = variables + groups
    if (layout == "long" and subject is None) or (
        subject is not None
        and (not isinstance(subject, str) or subject not in df or subject in columns)
    ):
        raise ValueError("请填写独立的被试编号列名，不能与因变量或因素重复。")
    within, between = groups if layout == "long" else (None, groups[0])
    source = _numeric(df[columns + ([subject] if subject else [])], variables)
    total_subjects = (
        int(source.loc[~missing_group_mask(source[subject]), subject].nunique())
        if subject
        else len(source)
    )
    policy = options.get("missing_strategy", "listwise")
    bounds = options.get("item_ranges") or {}
    if not isinstance(bounds, dict) or any(c not in variables for c in bounds):
        raise ValueError("测量范围只能对应所选的连续测量变量。")
    for low_high in bounds.values():
        if (
            not isinstance(low_high, (list, tuple))
            or len(low_high) != 2
            or any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not np.isfinite(x)
                for x in low_high
            )
            or low_high[0] > low_high[1]
        ):
            raise ValueError("每项测量范围需要有限且递增的上下限。")
    confidence = _finite(options.get("confidence"), "置信水平", 0.95)
    repeats, seed = options.get("n_bootstrap", 0), options.get("seed", 42)
    if (
        isinstance(repeats, bool)
        or not isinstance(repeats, Integral)
        or not 0 <= repeats <= 10000
        or repeats == 1
    ):
        raise ValueError("重抽样次数应为 0 或 2 到 10000 的整数。")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or not 0 <= seed <= 2147483647
    ):
        raise ValueError("随机种子应为 0 到 2147483647 的整数。")
    complete, preparation = mixed_records(
        source, variables, between, within, subject, policy, bounds
    )
    matrix, codes, levels, time_levels = subject_matrix(
        complete, variables, between, within, subject
    )
    sizes = np.bincount(codes)
    if min(sizes) < 2:
        raise ValueError("混合设计每组至少需要两名所有条件完整的被试。")

    # Use the same within-group residual covariance for the test, the two
    # repeated effects, the summary and the downloaded numerical results.
    effects, pairs, sph = mixed_test(matrix, codes, confidence, repeats, seed)
    if not np.isfinite(effects[["f", "p", "report_p"]].to_numpy()).all():
        raise ValueError("混合设计检验没有有限的 F 或 p，请检查残差和样本变异。")
    within_label = within or "测量条件"
    if within_label == between:
        within_label = "组内测量条件"
    names = {
        "between": between,
        "within": within_label,
        "interaction": f"{within_label} × {between}",
    }
    rows, metrics = [], {}
    for r in effects.itertuples(index=False):
        label = names[r.term]
        applicable = r.term != "between" and sph is not None
        corrected_p = r.p_gg if applicable else None
        epsilon = r.eps_gg if applicable else None
        rows.append(
            [
                label,
                r.ss,
                r.df1,
                r.df2,
                r.f,
                r.p,
                corrected_p,
                r.eta,
                epsilon,
                r.report_df1,
                r.report_df2,
                r.report_p,
                "GG" if r.adjusted else "无",
                r.lower,
                r.upper,
                r.valid,
            ]
        )
        metrics[label] = {
            "F": r.f,
            "p": r.report_p,
            "p_raw": r.p,
            "p_gg": corrected_p,
            "df1": r.report_df1,
            "df2": r.report_df2,
            "partial_eta_squared": r.eta,
            "eps_gg": epsilon,
            "adjusted": bool(r.adjusted),
            "eta_interval": [r.lower, r.upper] if repeats else None,
            "bootstrap_valid": int(r.valid),
        }

    counts_table = _table(
        "完整被试与观测",
        ["组别", "被试 N", "记录行数", "组内条件数"],
        [
            [
                g,
                size,
                size * len(time_levels) if layout == "long" else size,
                len(time_levels),
            ]
            for g, size in zip(levels, sizes)
        ],
    )
    table = _table(
        "混合设计 ANOVA",
        [
            "效应",
            "SS",
            "df1",
            "df2",
            "F",
            "原始 p",
            "GG 校正 p",
            "偏 η²",
            "ε",
            "报告 df1",
            "报告 df2",
            "报告 p",
            "采用校正",
            "偏 η² CI 下限",
            "偏 η² CI 上限",
            "有效重抽",
        ],
        rows,
    )
    warnings = [
        "N 按所有组内条件完整的被试计数。缺少任一条件的被试整体排除，未自动插补或平均重复记录。"
    ]
    if policy == "mean_imputation":
        warnings = [
            "按已选择的均值插补策略填充所选测量缺失。长表按测量条件均值、宽表按各测量列均值；未平均重复被试记录。"
        ]
    elif policy == "drop_column":
        warnings.append("旧列缺失策略仅在不删除设计所需测量列时可运行。")
    if layout == "wide":
        warnings.append(
            "宽表按所选测量列顺序作为组内水平。每行是一名被试，不从数据值推断被试配对。"
        )
    if repeats == 0:
        warnings.append("未请求偏 η² 重抽样区间，区间列留空。")
    elif effects["valid"].min() < repeats:
        warnings.append(
            f"部分被试重抽样无法估计误差。各效应有效重抽为 "
            f"{int(effects['valid'].min())}–{int(effects['valid'].max())}/{int(repeats)}，"
            "区间按有效重抽计算；不足时留空。"
        )
    interaction = effects.iloc[2]
    if sph is not None:
        if sph["passed"] is not True:
            reason = (
                "未通过球形性检验" if sph["passed"] is False else "无法可靠检验球形性"
            )
            warnings.append(
                f"{reason}，组内效应和交互效应均使用 Greenhouse–Geisser 校正后的自由度和 p。"
            )
        else:
            warnings.append(
                "球形性检验未拒绝原假设。报告原始自由度和 p，另列 GG 校正值供核对。"
            )
    tables = [table, counts_table]
    if interaction.report_p < 0.05:
        planned = len(time_levels) * len(levels) * (len(levels) - 1) // 2
        if not pairs.empty:
            tables.append(
                _table(
                    "交互作用后的组间比较（按测量条件）",
                    [
                        "测量条件",
                        "组 1",
                        "组 2",
                        "均值差",
                        "Welch t",
                        "df",
                        "原始 p",
                        "Bonferroni p",
                        "Cohen's d",
                    ],
                    [
                        [
                            time_levels[r.wave - 1],
                            levels[r.first - 1],
                            levels[r.second - 1],
                            r.diff,
                            r.t,
                            r.df,
                            r.p,
                            r.bonf,
                            r.d,
                        ]
                        for r in pairs.itertuples(index=False)
                    ],
                )
            )
        warnings.append(
            f"交互作用的报告 p 小于 .05。各时点的组间 Welch 比较按全部 {planned} 对做 Bonferroni 校正。"
            "差值为组 1 减组 2，组别及测量顺序按完整记录中首次出现的顺序。"
        )
        if len(pairs) != planned:
            warnings.append(
                f"另有 {planned - len(pairs)} 对误差无法估计，未列入比较表。"
            )

    caption = "GG 校正后" if interaction.adjusted else "未校正"
    n = len(matrix)
    result = _base(
        definition,
        total_subjects,
        n,
        {
            "method": definition["id"],
            "data_layout": layout,
            "subject": subject,
            "within": within,
            "between": between,
            "within_order": time_levels,
            "group_order": levels,
            "missing_strategy": policy,
            "confidence": confidence,
            "n_bootstrap": int(repeats),
            "seed": int(seed),
            "item_ranges": bounds,
            "correction": "Greenhouse-Geisser" if interaction.adjusted else "none",
            "ss_type": "II",
        },
        tables,
        f"{n} 名完整被试。{within_label} × {between} 交互效应（{caption}）"
        f" F({interaction.report_df1:.6g}, {interaction.report_df2:.6g}) = {interaction.f:.6g}，"
        f"p = {interaction.report_p:.6g}，偏 η² = {interaction.eta:.6g}。",
        warnings,
        statistics=metrics,
    )
    result["unit"] = "被试"
    result["preprocessing"].update(
        rows_before=len(df),
        rows_after=len(complete),
        sphericity=_safe(sph),
        missing_details=_safe(preparation),
        data_layout=layout,
    )
    return result


def _helmert_orthonormal(k: int):
    import numpy as np

    mat = np.zeros((k - 1, k), dtype=float)
    for i in range(k - 1):
        mat[i, : i + 1] = 1.0
        mat[i, i + 1] = -(i + 1)
        mat[i] /= math.sqrt((i + 1) * (i + 2))
    return mat


def _gg_epsilon(cov_matrix, df1: int) -> float:
    import numpy as np

    if df1 <= 1:
        return 1.0
    # Epsilon is scale-free. Normalize before squaring the covariance entries.
    scale = float(np.max(np.abs(cov_matrix)))
    if scale == 0:
        return 1.0  # the corresponding zero-error effect is suppressed below
    cov_matrix = cov_matrix / scale
    tr = float(np.trace(cov_matrix))
    tr_sq = float(np.trace(cov_matrix @ cov_matrix))
    if tr_sq <= 0 or not math.isfinite(tr) or not math.isfinite(tr_sq):
        return 1.0
    eps = (tr * tr) / (df1 * tr_sq)
    return float(max(1.0 / df1, min(1.0, eps)))


def two_way_rm_summary(n, table):
    """Build new drafts from the original table, including pre-correction saved runs."""
    effects = [dict(zip(table["columns"], row)) for row in table["rows"]]
    if len(effects) != 3:
        raise ValueError("双因素重复测量方差分析表缺少效应")

    def describe(label, effect):
        if effect["F"] is None or effect["GG 校正 p"] is None:
            return f"{label}不可检验（误差方差不足）"
        df1, df2 = effect["df1"], effect["df2"]
        if df1 > 1:
            eps = effect["GG ε"]
            dfs = f"{df1 * eps:.4f}, {df2 * eps:.4f}"
            label += "（GG 校正）"
            p = effect["GG 校正 p"]
        else:
            dfs = f"{df1}, {df2}"
            p = effect["原始 p"]
        if not (0 <= p <= 1 and math.isfinite(effect["F"]) and effect["F"] >= 0):
            raise ValueError("历史效应无有效的 F 或 p 值，请重新分析。")
        # Avoid both p = 0 underflow and rounding a decision across .05.
        p_text = "p < .001" if p < .001 else f"p = {p:.4g}"
        if p != .05 and p_text == "p = 0.05":
            p_text = "p < .05" if p < .05 else "p > .05"
        return (f"{label} F({dfs}) = {effect['F']:.3f}, "
                f"{p_text}, 偏 η² = {effect['偏 η²']:.3f}")

    return f"完整被试 N = {n}。" + "；".join([
        describe(f"{effects[0]['效应']} 主效应", effects[0]),
        describe(f"{effects[1]['效应']} 主效应", effects[1]),
        describe("交互效应", effects[2]),
    ]) + "。"


def within_design(variables, options):
    """One unambiguous A-major column map shared by analysis and R export."""
    def factor_name(key, default):
        name = options.get(key)
        if name is None:
            return default
        if not isinstance(name, str):
            raise ValueError("因素名称应为文本。")
        return name.strip() or default

    fa_name = factor_name("factor_a_name", "因素A")
    fb_name = factor_name("factor_b_name", "因素B")
    if fa_name == fb_name:
        raise ValueError("两个因素名称不能相同。")
    fa_levels = options.get("factor_a_levels")
    fb_levels = options.get("factor_b_levels")
    if (
        not isinstance(fa_levels, list)
        or not isinstance(fb_levels, list)
        or len(fa_levels) < 2
        or len(fb_levels) < 2
        or any(isinstance(x, bool) or not isinstance(x, (str, int, float))
               or (isinstance(x, float) and not math.isfinite(x))
               or not str(x).strip() for x in fa_levels + fb_levels)
    ):
        raise ValueError("请为因素 A 与因素 B 各填写至少 2 个有效水平名称。")
    fa_levels = [str(x).strip() for x in fa_levels]
    fb_levels = [str(x).strip() for x in fb_levels]
    a, b = len(fa_levels), len(fb_levels)
    if len(set(fa_levels)) != a or len(set(fb_levels)) != b:
        raise ValueError("同一因素的水平名称不能重复，请检查条件列顺序。")
    if len(variables) != a * b:
        raise ValueError(
            f"所选列数（{len(variables)}）与 {fa_name}({a}) × {fb_name}({b}) = {a * b} 不一致，请按行优先顺序选择全部条件列。"
        )

    confidence = _finite(options.get("confidence"), "置信水平", 0.95)
    if not .8 <= confidence <= .999:
        raise ValueError("置信水平应在 0.8 至 0.999 之间。")
    return fa_name, fb_name, fa_levels, fb_levels, confidence


def _two_way_rm_anova(df, definition, variables, options):
    import numpy as np
    from scipy import stats

    fa_name, fb_name, fa_levels, fb_levels, confidence = within_design(variables, options)
    a, b = len(fa_levels), len(fb_levels)
    complete = _clean(df, variables, variables)
    n = len(complete)
    if n < 3:
        raise ValueError("完整观测被试不足 3 人，无法执行双因素重复测量方差分析。")

    raw = complete.to_numpy(dtype=float)
    cells = raw.reshape(n, a, b)
    # Center before forming contrasts so a common offset cannot dominate the
    # roundoff bound. Compare squared residuals on the scale of the inputs.
    with np.errstate(over="ignore"):
        centered = cells - cells[0, 0, 0]
        span = float(np.max(np.abs(centered)))
    if span > math.sqrt(np.finfo(float).max / (64 * raw.size)) or (
        0 < span < math.sqrt(np.finfo(float).tiny)
    ):
        raise ValueError("测量值范围超出平方和的计算精度，请换算单位后再分析。")
    y = centered - centered.mean()
    resolution = 32 * np.finfo(float).eps * float(np.max(np.abs(y)))
    ss_floor = y.size * resolution ** 2

    grand = y.mean()
    m_s = y.mean(axis=(1, 2), keepdims=True)
    m_a = y.mean(axis=(0, 2), keepdims=True)
    m_b = y.mean(axis=(0, 1), keepdims=True)
    m_ab = y.mean(axis=0, keepdims=True)
    m_sa = y.mean(axis=2, keepdims=True)
    m_sb = y.mean(axis=1, keepdims=True)

    ss_a = float(n * b * np.sum((m_a - grand) ** 2))
    ss_b = float(n * a * np.sum((m_b - grand) ** 2))
    ss_ab = float(n * np.sum((m_ab - m_a - m_b + grand) ** 2))
    ss_s = float(a * b * np.sum((m_s - grand) ** 2))
    ss_sa = float(b * np.sum((m_sa - m_s - m_a + grand) ** 2))
    ss_sb = float(a * np.sum((m_sb - m_s - m_b + grand) ** 2))
    ss_sab = float(np.sum((y - m_sa - m_sb - m_ab + m_s + m_a + m_b - grand) ** 2))
    ss_total_err = ss_s + ss_sa + ss_sb + ss_sab

    df_a, df_sa = a - 1, (n - 1) * (a - 1)
    df_b, df_sb = b - 1, (n - 1) * (b - 1)
    df_ab, df_sab = (a - 1) * (b - 1), (n - 1) * (a - 1) * (b - 1)

    pa = _helmert_orthonormal(a)
    pb = _helmert_orthonormal(b)
    sa_mat = y.mean(axis=2)
    sb_mat = y.mean(axis=1)
    eps_a = _gg_epsilon(np.cov((sa_mat @ pa.T), rowvar=False, ddof=1), df_a) if df_a > 1 else 1.0
    eps_b = _gg_epsilon(np.cov((sb_mat @ pb.T), rowvar=False, ddof=1), df_b) if df_b > 1 else 1.0
    pab = np.kron(pa, pb)
    eps_ab = _gg_epsilon(np.cov((y.reshape(n, -1) @ pab.T), rowvar=False, ddof=1), df_ab) if df_ab > 1 else 1.0

    warnings = []

    def effect_row(name, ss_eff, df1, ss_err, df2, eps):
        ms_eff = ss_eff / df1
        ms_err = ss_err / df2
        if not math.isfinite(ss_err) or not math.isfinite(ss_eff) or ss_err <= ss_floor:
            warnings.append(f"{name} 的误差方差为零或低于数值分辨率，该效应不可检验。请核对条件列与被试内差值。")
            f_val = p_raw = p_gg = eta_p = eta_g = eps = None
        else:
            f_val = ms_eff / ms_err
            p_raw = float(stats.f.sf(f_val, df1, df2))
            p_gg = float(stats.f.sf(f_val, df1 * eps, df2 * eps))
            eta_p = ss_eff / (ss_eff + ss_err)
            eta_g = ss_eff / (ss_eff + ss_total_err)
        return {
            "name": name,
            "ss": ss_eff,
            "df1": df1,
            "df2": df2,
            "ms": ms_eff,
            "f": f_val,
            "p": p_raw,
            "eps": eps,
            "p_gg": p_gg,
            "eta_p": eta_p,
            "eta_g": eta_g,
        }

    eff_a = effect_row(fa_name, ss_a, df_a, ss_sa, df_sa, eps_a)
    eff_b = effect_row(fb_name, ss_b, df_b, ss_sb, df_sb, eps_b)
    eff_ab = effect_row(f"{fa_name} × {fb_name}", ss_ab, df_ab, ss_sab, df_sab, eps_ab)

    anova_table = _table(
        "双因素重复测量方差分析表",
        ["效应", "SS", "df1", "df2", "MS", "F", "原始 p", "GG ε", "GG 校正 p", "偏 η²", "广义 η²", "GG df1", "GG df2"],
        [
            [e["name"], e["ss"], e["df1"], e["df2"], e["ms"], e["f"], e["p"], e["eps"], e["p_gg"], e["eta_p"], e["eta_g"],
             e["df1"] * e["eps"] if e["eps"] is not None else None,
             e["df2"] * e["eps"] if e["eps"] is not None else None]
            for e in (eff_a, eff_b, eff_ab)
        ],
    )

    cell_rows = []
    for i, la in enumerate(fa_levels):
        for j, lb in enumerate(fb_levels):
            col_vals = cells[:, i, j]
            cell_rows.append([la, lb, variables[i * b + j], n, float(col_vals.mean()), float(col_vals.std(ddof=1))])
    desc_table = _table(
        "各条件组合描述统计",
        [fa_name, fb_name, "变量列", "N", "均值 M", "标准差 SD"],
        cell_rows,
    )
    tables = [anova_table, desc_table]
    if len(df) > n:
        warnings.append(f"原始 {len(df)} 行中剔除了 {len(df) - n} 名存在缺失或非有限测量值的被试（完整观测 N = {n}）。")

    if eff_ab["p_gg"] is not None and eff_ab["p_gg"] < 0.05:
        n_pairs = b * (a * (a - 1) // 2)
        critical = stats.t.isf((1 - confidence) / (2 * n_pairs), n - 1)
        pair_rows = []
        for j, lb in enumerate(fb_levels):
            for i1 in range(a):
                for i2 in range(i1 + 1, a):
                    diff = cells[:, i1, j] - cells[:, i2, j]
                    deviations = diff - diff[0]
                    mean_d = float(diff[0] + deviations.mean())
                    sd_d = float(deviations.std(ddof=1))
                    if sd_d <= resolution:
                        warnings.append(f"{lb} 下 {fa_levels[i1]} 与 {fa_levels[i2]} 差值无可用变异，简单效应不可检验。")
                        pair_rows.append([lb, fa_levels[i1], fa_levels[i2], mean_d, None, n - 1, None, None, None, None, None])
                        continue
                    d_z = mean_d / sd_d
                    se = sd_d / math.sqrt(n)
                    t_val = mean_d / se
                    p_val = float(2 * stats.t.sf(abs(t_val), n - 1))
                    margin = critical * se
                    pair_rows.append(
                        [
                            lb,
                            fa_levels[i1],
                            fa_levels[i2],
                            mean_d,
                            t_val,
                            n - 1,
                            p_val,
                            min(1.0, p_val * n_pairs),
                            d_z,
                            mean_d - margin,
                            mean_d + margin,
                        ]
                    )
        tables.append(
            _table(
                "交互作用简单效应配对比较（Bonferroni 校正）",
                [fb_name, f"{fa_name} 水平1", f"{fa_name} 水平2", "均值差", "配对 t", "df", "原始 p", "Bonferroni p", "Cohen's dz",
                 f"{confidence * 100:.10g}% 同时CI下限",
                 f"{confidence * 100:.10g}% 同时CI上限"],
                pair_rows,
            )
        )
        warnings.append(f"交互作用显著，已按 {fb_name} 各水平展开 {fa_name} 的配对简单效应比较（Bonferroni 校正，共 {n_pairs} 对）。")

    metrics = {
        "f_a": eff_a["f"],
        "p_a": eff_a["p_gg"],
        "eta_p_a": eff_a["eta_p"],
        "f_b": eff_b["f"],
        "p_b": eff_b["p_gg"],
        "eta_p_b": eff_b["eta_p"],
        "f_ab": eff_ab["f"],
        "p_ab": eff_ab["p_gg"],
        "eta_p_ab": eff_ab["eta_p"],
        "gg_eps_ab": eff_ab["eps"],
    }
    result = _base(
        definition,
        len(df),
        n,
        {
            "method": definition["id"],
            "factor_a_name": fa_name,
            "factor_a_levels": fa_levels,
            "factor_b_name": fb_name,
            "factor_b_levels": fb_levels,
            "missing_strategy": "listwise",
            "confidence": confidence,
            "alpha": 0.05,
            "simple_comparisons": "A within B, Bonferroni across all pairs",
        },
        tables,
        two_way_rm_summary(n, anova_table),
        warnings,
        statistics=metrics,
    )
    result["unit"] = "被试"
    return result


def analyze(df, plan):
    definition, variables, groups, options = _validated(df, plan)
    method = definition["id"]
    if method == "chi_square_gof":
        return _gof(df, definition, variables, options)
    if method == "fisher_exact":
        return _fisher(df, definition, variables, options)
    if method == "point_biserial":
        return _point(df, definition, variables, groups, options)
    if method in {"normality_test", "levene_test"}:
        return _diagnostic(df, definition, variables, groups, options)
    if method == "manova":
        return _multivariate(df, definition, variables, groups, options)
    if method == "two_way_rm_anova":
        return _two_way_rm_anova(df, definition, variables, options)
    return _mixed(df, definition, variables, groups, options)
