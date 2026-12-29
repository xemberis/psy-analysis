"""Correlation interval figures from aggregate result tables only."""

from __future__ import annotations

import io
import math
import os
import re
from pathlib import Path


def _chinese_font():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        fonts / "msyh.ttc",
        fonts / "simhei.ttf",
        fonts / "simsun.ttc",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    return next((p for p in candidates if p.is_file()), None)


def _finite(value):
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError, OverflowError):
        return None


def correlation_interval(table):
    """Read the actual confidence label from the paired audit columns."""
    columns = table.get("columns", [])
    for index, name in enumerate(columns):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?%)\s+CI 下限\s*", str(name))
        if match:
            label = match.group(1)
            upper = next(
                (
                    i
                    for i, c in enumerate(columns)
                    if str(c).strip() == f"{label} CI 上限"
                ),
                None,
            )
            if upper is not None:
                return index, upper, label
    return None, None, None


def correlation_pairs(result):
    """Keep the same first ten table rows as the interactive result view."""
    table = next(
        (t for t in result.get("tables", []) if t.get("title") == "逐对相关结果"), None
    )
    required = ["变量 1", "变量 2", "使用 N", "相关系数"]
    if not table or not all(c in table.get("columns", []) for c in required):
        return [], 0
    columns = table["columns"]
    indices = {c: columns.index(c) for c in required}
    lo_index, hi_index, confidence_label = correlation_interval(table)
    pairs = []
    for number, row in enumerate(table.get("rows", [])[:10], 1):

        def get(index, values=row):
            return values[index] if index is not None and index < len(values) else None

        r = _finite(get(indices["相关系数"]))
        if r is None or not -1 <= r <= 1:
            continue
        lo, hi = _finite(get(lo_index)), _finite(get(hi_index))
        ci = lo is not None and hi is not None and -1 <= lo <= r <= hi <= 1
        n = _finite(get(indices["使用 N"]))
        pairs.append(
            {
                "number": number,
                "label": f"{get(indices['变量 1'])} × {get(indices['变量 2'])}",
                "r": r,
                "lo": lo if ci else None,
                "hi": hi if ci else None,
                "n": int(n) if n is not None and n >= 0 else None,
                "confidence_label": confidence_label,
            }
        )
    return pairs, len(table.get("rows", []))


def correlation_figure(run, number):
    pairs, total = correlation_pairs(run.get("result", {}))
    if not pairs:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
    except ImportError:
        return {
            "note": "绘图依赖不可用，完整的相关系数和区间保留在逐对结果表中。",
            "data": None,
        }
    font_path = _chinese_font()
    font = (
        FontProperties(fname=str(font_path))
        if font_path
        else FontProperties(family="DejaVu Sans")
    )
    confidence = pairs[0].get("confidence_label")
    interval_title = f"与 {confidence} 置信区间" if confidence else ""
    title = f"图 {number} · {run.get('study_name', '研究')}的相关系数{interval_title}"
    source = f"来源为分析记录 {run['id']}，数据版本 {run.get('version_id', '')}。"
    notes = []
    if total > 10:
        notes.append(f"仅展示逐对结果表前 10 对，共 {total} 对。")
    if len(pairs) < min(total, 10):
        notes.append("不可计算的相关配对未绘制。")
    if any(p["lo"] is None for p in pairs):
        notes.append("未提供有效区间的配对仅显示系数点，区间以结果表为准。")
    if not font_path:
        notes.append("本机没有可用中文绘图字体，图内使用 Pair 编号，对应变量见图注。")
    fig = Figure(
        figsize=(7.4, max(2.7, 0.44 * len(pairs) + 1.35)), dpi=160, facecolor="white"
    )
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    for y, pair in enumerate(pairs):
        if pair["lo"] is not None:
            ax.plot(
                [pair["lo"], pair["hi"]],
                [y, y],
                color="#2d746c",
                linewidth=2.0,
                solid_capstyle="round",
                zorder=2,
            )
            ax.plot(
                [pair["lo"], pair["lo"]],
                [y - 0.09, y + 0.09],
                color="#2d746c",
                linewidth=1.1,
            )
            ax.plot(
                [pair["hi"], pair["hi"]],
                [y - 0.09, y + 0.09],
                color="#2d746c",
                linewidth=1.1,
            )
        ax.scatter([pair["r"]], [y], color="#185e55", s=30, zorder=3)
        ax.text(
            1.025,
            y,
            f"{pair['r']:.3f}",
            va="center",
            fontsize=9,
            fontproperties=font,
            transform=ax.get_yaxis_transform(),
            clip_on=False,
            color="#233c3c",
        )
    labels = [
        f"{p['number']}. {p['label'][:36] + ('…' if len(p['label']) > 36 else '')}   (N={p['n'] if p['n'] is not None else '?'})"
        if font_path
        else f"Pair {p['number']}   (N={p['n'] if p['n'] is not None else '?'})"
        for p in pairs
    ]
    ax.set_yticks(range(len(pairs)), labels, fontproperties=font, fontsize=9)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.set_xlim(-1.04, 1.04)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    axis_label = (
        f"Correlation coefficient ({confidence} CI)"
        if confidence
        else "Correlation coefficient"
    )
    ax.set_xlabel(axis_label, fontproperties=font, fontsize=9)
    ax.axvline(0, color="#a0acb2", linestyle="--", linewidth=0.9, zorder=0)
    ax.grid(axis="x", color="#e3e8e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", colors="#536065", labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#becaca")
    fig.tight_layout(pad=1.35, rect=(0, 0, 0.94, 1))
    out = io.BytesIO()
    metadata_title = (
        f"Correlations and {confidence} confidence intervals"
        if confidence
        else "Correlations"
    )
    fig.savefig(
        out,
        format="png",
        dpi=160,
        facecolor="white",
        metadata={"Title": metadata_title, "Source": source},
    )
    fig.clear()
    return {
        "title": title,
        "source": source,
        "note": " ".join(notes),
        "data": out.getvalue(),
        "filename": f"figures/analysis-{number}-correlation-ci.png",
        "pairs": [f"Pair {p['number']} · {p['label']}" for p in pairs],
        "kind": "correlation",
    }


def figures(parts):
    from src.desk.publication_visuals import render_figure, specifications

    output = []
    for run in parts.get("runs", []):
        if (fig := correlation_figure(run, len(output) + 1)) is not None:
            output.append(fig)
        for spec in specifications(run.get("result", {})):
            output.append(render_figure(spec, run, len(output) + 1))
    return output
