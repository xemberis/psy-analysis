"""Plot specifications for stored aggregate results, with no raw observations."""

from __future__ import annotations

import io
import math
import re


def _num(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _column(columns, candidates):
    return next((columns.index(c) for c in candidates if c in columns), None)


def _cell(row, index):
    return row[index] if index is not None and index < len(row) else None


def _confidence(result, table):
    for name in table.get("columns", []):
        if match := re.search(r"(\d+(?:\.\d+)?%)\s*CI", name):
            return match[1]
    if "置信水平" in table.get("columns", []) and table.get("rows"):
        value = _cell(table["rows"][0], table["columns"].index("置信水平"))
        if isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+)?%", value):
            return value
    confidence = _num(result.get("settings", {}).get("confidence_level"))
    return (
        f"{confidence * 100:g}%"
        if confidence is not None and 0 < confidence < 1
        else "表列"
    )


def _interval_indices(columns):
    low = _column(
        columns,
        [
            "CI下限",
            "CI 下限",
            "区间下限",
            "置信区间下限",
            "CI_lower",
            "ci_lower",
            "lower",
            "[0.025",
        ],
    )
    high = _column(
        columns,
        [
            "CI上限",
            "CI 上限",
            "区间上限",
            "置信区间上限",
            "CI_upper",
            "ci_upper",
            "upper",
            "0.975]",
        ],
    )
    if low is None:
        low = next(
            (
                i
                for i, col in enumerate(columns)
                if re.search(r"CI\s*下限|lower.*CI|CI.*lower", col, re.IGNORECASE)
            ),
            None,
        )
    if high is None:
        high = next(
            (
                i
                for i, col in enumerate(columns)
                if re.search(r"CI\s*上限|upper.*CI|CI.*upper", col, re.IGNORECASE)
            ),
            None,
        )
    return low, high


def _labels(table):
    cols = table["columns"]
    if "自变量" in cols and "因变量" in cols:
        return [
            f"{_cell(row, cols.index('自变量'))} → {_cell(row, cols.index('因变量'))}"
            for row in table["rows"]
        ]
    if "潜在变量" in cols and "观测变量" in cols:
        return [
            f"{_cell(row, cols.index('潜在变量'))} → {_cell(row, cols.index('观测变量'))}"
            for row in table["rows"]
        ]
    index = _column(
        cols,
        [
            "变量",
            "路径",
            "项",
            "预测变量",
            "parameter",
            "Parameter",
            "研究",
            "组别",
            "名称",
        ],
    )
    return [
        str(_cell(row, index)) if index is not None else str(i + 1)
        for i, row in enumerate(table["rows"])
    ]


def coefficient_spec(result):
    table = next(
        (
            t
            for t in result.get("tables", [])
            if t.get("title")
            in {"回归系数", "固定效应估计", "路径系数", "纵向路径", "比值比"}
        ),
        None,
    )
    if not table:
        return None
    cols = table["columns"]
    value = _column(
        cols,
        [
            "B",
            "Estimate",
            "估计值",
            "系数",
            "估计",
            "OR",
            "比值比",
            "β",
            "Coef.",
            "coef",
        ],
    )
    if value is None:
        return None
    lo, hi = _interval_indices(cols)
    se = _column(cols, ["SE", "标准误", "Std. Err.", "Std. Error", "Std.Err"])
    points, errors = [], set()
    for label, row in zip(_labels(table), table["rows"]):
        if label.casefold().strip() in {"截距", "常量", "intercept", "const"}:
            continue
        estimate = _num(_cell(row, value))
        if estimate is None:
            continue
        lower, upper, error = _num(_cell(row, lo)), _num(_cell(row, hi)), "point"
        if lower is not None and upper is not None and lower <= estimate <= upper:
            error = "ci"
        else:
            sd = _num(_cell(row, se))
            lower, upper = (
                (estimate - sd, estimate + sd)
                if sd is not None and sd >= 0
                else (None, None)
            )
            error = "se" if lower is not None else "point"
        errors.add(error)
        points.append({"label": label, "value": estimate, "low": lower, "high": upper})
        if len(points) == 12:
            break
    if not points:
        return None
    note = "截距保留在完整结果表中，图内最多展示 12 个非截距参数。"
    if "se" in errors:
        note += "缺少区间的参数以 ±1 SE 显示，标准误线不表示置信区间。"
    if "ci" in errors:
        note += f"置信区间采用结果表保存的{_confidence(result, table)}区间。"
    if "point" in errors:
        note += "未提供不确定性的参数仅显示点估计。"
    ratio = cols[value] in {"OR", "比值比"}
    return {
        "kind": "coefficients",
        "label": "回归与路径系数" if not ratio else "比值比与区间",
        "axis": cols[value],
        "points": points,
        "reference": 1 if ratio else 0,
        "note": note,
        "table": table["title"],
    }


def means_spec(result):
    table = next(
        (t for t in result.get("tables", []) if t.get("title") == "分组描述"), None
    )
    if table is None and result.get("method") == "descriptive":
        # A model's auxiliary descriptives often have unrelated measurement units.
        table = next(
            (t for t in result.get("tables", []) if t.get("title") == "描述统计"), None
        )
    if not table:
        return None
    cols = table["columns"]
    mean, sd, n = (
        _column(cols, ["M", "Mean", "mean", "均值"]),
        _column(cols, ["SD", "Std", "std", "标准差"]),
        _column(cols, ["N", "n", "人数", "样本量"]),
    )
    if mean is None:
        return None
    points = []
    for label, row in zip(_labels(table), table["rows"]):
        value, error, count = (
            _num(_cell(row, mean)),
            _num(_cell(row, sd)),
            _num(_cell(row, n)),
        )
        if value is None:
            continue
        error = error if error is not None and error >= 0 else None
        points.append(
            {
                "label": label + (f" (N={count:g})" if count is not None else ""),
                "value": value,
                "low": value - error if error is not None else None,
                "high": value + error if error is not None else None,
            }
        )
        if len(points) == 10:
            break
    if not points:
        return None
    return {
        "kind": "means",
        "label": "分组或变量均值与标准差",
        "axis": "M ± SD",
        "points": points,
        "reference": None,
        "note": "最多展示前 10 组或变量。误差线为样本标准差 SD，不是标准误或置信区间。不同量尺的变量均值不可直接比较。",
        "table": table["title"],
    }


def loadings_spec(result):
    table = next(
        (
            t
            for t in result.get("tables", [])
            if t.get("title") in {"因素载荷", "因子载荷"}
        ),
        None,
    )
    if not table:
        return None
    cols, rows = table["columns"], table["rows"]
    long_value = _column(cols, ["标准载荷", "标准化载荷", "Estimate", "载荷"])
    factor = _column(cols, ["潜在变量", "因子"])
    observed = _column(cols, ["观测变量", "题目", "题项", "变量"])
    if long_value is not None and factor is not None and observed is not None:
        factors = list(dict.fromkeys(str(_cell(r, factor)) for r in rows))[:6]
        items = list(dict.fromkeys(str(_cell(r, observed)) for r in rows))[:20]
        lookup = {
            (str(_cell(r, observed)), str(_cell(r, factor))): _num(_cell(r, long_value))
            for r in rows
        }
        matrix = [[lookup.get((item, fac)) for fac in factors] for item in items]
    else:
        labels = _labels(table)
        numeric = [
            i
            for i, col in enumerate(cols)
            if col
            not in {
                "项",
                "变量",
                "题目",
                "题项",
                "名称",
                "SE",
                "z",
                "p",
                "t",
                "标准误",
                "Std.Err",
                "Std. Err",
            }
            and any(_num(_cell(row, i)) is not None for row in rows)
        ]
        if not numeric:
            return None
        numeric = numeric[:6]
        factors, items = [cols[i] for i in numeric], labels[:20]
        matrix = [[_num(_cell(r, i)) for i in numeric] for r in rows[:20]]
    if (
        not items
        or not factors
        or not any(v is not None for row in matrix for v in row)
    ):
        return None
    return {
        "kind": "loadings",
        "label": "因子载荷",
        "rows": items,
        "columns": factors,
        "matrix": matrix,
        "table": table["title"],
        "note": "最多展示 20 个题项与 6 个因子，空白单元格表示未估计或不可用，不能解释为零。数值和标准化口径以保存的载荷表为准。",
    }


def meta_spec(result):
    table = next(
        (t for t in result.get("tables", []) if t.get("title") == "纳入研究与权重"),
        None,
    )
    if not table:
        return None
    cols = table["columns"]
    values, lo, hi, weight = (
        _column(cols, ["效应量"]),
        *_interval_indices(cols),
        _column(cols, ["权重"]),
    )
    if values is None:
        return None
    points = []
    for label, row in zip(_labels(table), table["rows"]):
        value, low, high = (
            _num(_cell(row, values)),
            _num(_cell(row, lo)),
            _num(_cell(row, hi)),
        )
        if value is None:
            continue
        valid = low is not None and high is not None and low <= value <= high
        points.append(
            {
                "label": label,
                "value": value,
                "low": low if valid else None,
                "high": high if valid else None,
                "weight": _num(_cell(row, weight)),
            }
        )
        if len(points) == 20:
            break
    pooled = next(
        (t for t in result.get("tables", []) if t.get("title") == "元分析汇总"), None
    )
    if pooled and pooled.get("rows"):
        pc, row = pooled["columns"], pooled["rows"][0]
        effect = _num(_cell(row, _column(pc, ["合并效应"])))
        a, b = _interval_indices(pc)
        low, high = _num(_cell(row, a)), _num(_cell(row, b))
        if effect is not None:
            valid = low is not None and high is not None and low <= effect <= high
            points.append(
                {
                    "label": "合并效应",
                    "value": effect,
                    "low": low if valid else None,
                    "high": high if valid else None,
                    "pooled": True,
                }
            )
    if not points:
        return None
    return {
        "kind": "meta",
        "label": "元分析森林图",
        "axis": "Effect size",
        "points": points,
        "reference": 0,
        "table": table["title"],
        "note": f"单项研究最多展示 20 项可用结果，合并效应来自全部纳入研究。区间采用保存的{_confidence(result, table)}置信区间，单项研究点面积按已保存的正权重比例缩放；未提供权重时使用等大标记。效应量尺度和模型以元分析汇总为准。",
    }


def specifications(result):
    if (forest := meta_spec(result)) is not None:
        return [forest]
    return [
        spec
        for fn in (coefficient_spec, means_spec, loadings_spec)
        if (spec := fn(result)) is not None
    ]


def render_figure(spec, run, number):
    from src.desk.publication_figures import _chinese_font

    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
    except ImportError:
        return {"data": None, "note": "绘图依赖不可用，完整结果保留在汇总表中。"}
    font_path = _chinese_font()
    font = (
        FontProperties(fname=str(font_path))
        if font_path
        else FontProperties(family="DejaVu Sans")
    )
    is_matrix = spec["kind"] == "loadings"
    count = len(spec["rows"] if is_matrix else spec["points"])
    fig = Figure(
        figsize=(7.4, max(2.7, 0.33 * count + 1.4)), dpi=160, facecolor="white"
    )
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    if is_matrix:
        import numpy as np

        data = np.array(
            [[float("nan") if x is None else x for x in row] for row in spec["matrix"]],
            dtype=float,
        )
        bound = max(1.0, float(np.nanmax(np.abs(data))))
        image = ax.imshow(
            np.ma.masked_invalid(data),
            cmap="BrBG",
            vmin=-bound,
            vmax=bound,
            aspect="auto",
        )
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04)
        for i, row in enumerate(spec["matrix"]):
            for j, value in enumerate(row):
                if value is not None:
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color="white" if abs(value) > 0.65 * bound else "#19382f",
                        fontsize=8,
                    )
        ax.set_xticks(
            range(len(spec["columns"])),
            spec["columns"]
            if font_path
            else [f"Factor {i + 1}" for i in range(len(spec["columns"]))],
            fontproperties=font,
            fontsize=9,
        )
        ax.set_yticks(
            range(count),
            [s[:30] for s in spec["rows"]]
            if font_path
            else [f"Item {i + 1}" for i in range(count)],
            fontproperties=font,
            fontsize=9,
        )
        ax.tick_params(length=0)
    else:
        weights = [
            p.get("weight")
            for p in spec["points"]
            if p.get("weight") is not None and p["weight"] > 0
        ]
        highest = max(weights, default=1)
        for y, point in enumerate(spec["points"]):
            low, high = point.get("low"), point.get("high")
            if low is not None and high is not None and low <= point["value"] <= high:
                ax.plot([low, high], [y, y], color="#62978b", linewidth=1.8)
            size = (
                85
                if point.get("pooled")
                else 130 * point["weight"] / highest
                if point.get("weight") is not None and point["weight"] > 0
                else 32
            )
            ax.scatter(
                [point["value"]],
                [y],
                s=size,
                marker="D" if point.get("pooled") else "o",
                color="#176253",
                zorder=3,
            )
            ax.text(
                1.02,
                y,
                f"{point['value']:.3g}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
                color="#24433c",
            )
        labels = (
            [p["label"][:40] for p in spec["points"]]
            if font_path
            else [
                "Pooled" if p.get("pooled") else f"Item {i + 1}"
                for i, p in enumerate(spec["points"])
            ]
        )
        ax.set_yticks(range(count), labels, fontproperties=font, fontsize=9)
        ax.set_ylim(count - 0.5, -0.5)
        if spec.get("reference") is not None:
            ax.axvline(
                spec["reference"],
                linestyle="--",
                color="#9aada8",
                linewidth=0.9,
                zorder=0,
            )
        ax.grid(axis="x", color="#e1e9e6", linewidth=0.6)
        axis_label = (
            spec.get("axis", "Estimate")
            if font_path
            else {"means": "Mean ± SD", "meta": "Effect size"}.get(
                spec["kind"], "Estimate"
            )
        )
        ax.set_xlabel(axis_label, fontproperties=font, fontsize=9)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#aebfba")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8)
    title = f"图 {number} · {run.get('study_name', '研究')} · {spec['label']}"
    source = f"来源为分析记录 {run['id']}，数据版本 {run.get('version_id', '')}，{spec['table']}。"
    note = spec["note"] + (
        "图内采用英文编号，原变量对应见图注。" if not font_path else ""
    )
    fig.tight_layout(pad=1.4, rect=(0, 0, 0.94 if not is_matrix else 1, 1))
    output = io.BytesIO()
    fig.savefig(
        output,
        format="png",
        dpi=160,
        facecolor="white",
        metadata={"Title": spec["kind"], "Source": source},
    )
    fig.clear()
    return {
        "title": title,
        "source": source,
        "note": note,
        "data": output.getvalue(),
        "kind": spec["kind"],
        "filename": f"figures/analysis-{number}-{spec['kind']}.png",
        "pairs": [
            f"Item {i + 1} · {label}"
            for i, label in enumerate(
                spec["rows"] if is_matrix else [p["label"] for p in spec["points"]]
            )
        ],
    }
