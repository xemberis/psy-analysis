"""Plotly 图表工厂函数"""

from typing import Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats

from .fonts import get_chinese_font
from config.settings import COLOR_PALETTE, CHART_TEMPLATE, CHART_HEIGHT

FONT = dict(family=get_chinese_font(), size=12)
TITLE_FONT = dict(family=get_chinese_font(), size=16)


def _base_layout(title: str, xlabel: str = "", ylabel: str = "") -> dict:
    """通用图表布局"""
    return dict(
        title=dict(text=title, font=TITLE_FONT),
        template=CHART_TEMPLATE,
        height=CHART_HEIGHT,
        font=FONT,
        xaxis=dict(title=dict(text=xlabel, font=FONT)) if xlabel else None,
        yaxis=dict(title=dict(text=ylabel, font=FONT)) if ylabel else None,
        hoverlabel=dict(font=FONT),
    )


def bar_with_error(
    data: pd.DataFrame,
    dv: str,
    iv: str,
    title: str = "各组均值比较",
) -> go.Figure:
    """分组柱状图 + 标准误误差线。

    v5.9 修复：独立 t 检验的 group_stats（组别/N/M/SD）没有 SEM 列，
    旧实现 data.get("SEM", [0]*n).tolist() 对 list 调 .tolist() 直接崩，
    导致**每个独立样本 t 检验**在图表渲染阶段抛 AttributeError。
    现在：SEM 缺失时由 SD/√N 推导；列名兼容 组别/组/group；输入可为
    DataFrame 或 list[dict]；数值统一 pd.to_numeric 归一。
    """
    if isinstance(data, pd.DataFrame):
        table = data
    else:
        try:
            table = pd.DataFrame(data)
        except Exception:
            table = pd.DataFrame()

    if table.empty:
        return go.Figure()

    group_col = next(
        (c for c in ("组别", "组", "group", "Group", "分组") if c in table.columns),
        table.columns[0],
    )
    x = table[group_col].astype(str).tolist()

    # 组号、缺失值和真正的零均值必须分开显示。
    y_src = table.get("M", table.get("mean"))
    y = [None] * len(x)
    if y_src is not None:
        values = pd.to_numeric(y_src, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        y = [float(v) if np.isfinite(v) else None for v in values]

    # SEM 可显式给出或由 SD/√N 推导。无有效估计时不显示误差线。
    if "SEM" in table.columns:
        sem_src = pd.to_numeric(table["SEM"], errors="coerce")
    elif "SD" in table.columns and "N" in table.columns:
        sd = pd.to_numeric(table["SD"], errors="coerce")
        n = pd.to_numeric(table["N"], errors="coerce")
        n = n.where((n > 0) & np.isfinite(n))
        sem_src = sd / np.sqrt(n)
    else:
        sem_src = None
    sem = [None] * len(y)
    if sem_src is not None:
        estimates = sem_src.to_numpy(dtype=float, na_value=np.nan)
        sem = [float(e) if m is not None and np.isfinite(e) and e >= 0 else None
               for m, e in zip(y, estimates)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x,
        y=y,
        error_y=dict(type="data", array=sem, visible=any(e is not None for e in sem)),
        marker_color=COLOR_PALETTE[:len(x)],
        text=[f"{v:.2f}" if v is not None else "" for v in y],
        textposition="outside",
        customdata=[f"{e:.3f}" if e is not None else "无可用估计" for e in sem],
        hovertemplate="%{x}<br>均值: %{y:.2f}<br>标准误: %{customdata}<extra></extra>",
    ))

    fig.update_layout(**_base_layout(title, xlabel=iv, ylabel=dv))
    if all(v is None for v in y):
        fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                           text="没有可用于绘图的均值")
    return fig


def box_plot(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    title: str = "分组箱线图",
) -> go.Figure:
    """分组箱线图 + 散点叠加。

    v5.9: iv 为 None 时按「每列一个箱」渲染（配对检验的两列对比场景，
    如 render_charts 的 paired_cols 分支传入 box_plot(df, col1, None)），
    旧实现 df[None] 直接 TypeError 导致配对分析整页渲染崩溃。
    """
    fig = go.Figure()

    if iv is None:
        # 配对/多列对比：dv 本身视为列名列表或单列
        cols = dv if isinstance(dv, (list, tuple)) else [dv]
        palette = COLOR_PALETTE[:len(cols)]
        for i, col in enumerate(cols):
            if col not in df.columns:
                continue
            col_data = pd.to_numeric(df[col], errors="coerce").dropna()
            fig.add_trace(go.Box(
                y=col_data,
                name=str(col),
                marker_color=palette[i % len(palette)],
                boxpoints="outliers",
                boxmean="sd",
            ))
        fig.update_layout(**_base_layout(title, xlabel="变量", ylabel="得分"))
        return fig

    groups = df[iv].dropna().unique()
    palette = COLOR_PALETTE[:len(groups)]

    for i, group in enumerate(groups):
        group_data = pd.to_numeric(df[df[iv] == group][dv], errors="coerce").dropna()

        fig.add_trace(go.Box(
            y=group_data,
            name=str(group),
            marker_color=palette[i % len(palette)],
            boxpoints="outliers",
            boxmean="sd",
        ))

    fig.update_layout(**_base_layout(title, xlabel=iv, ylabel=dv))
    return fig


def contingency_heatmap(
    table: pd.DataFrame,
    title: str = "列联表频数热力图",
) -> go.Figure:
    """v5.9: 卡方检验列联表频数热力图。

    此前卡方检验 charts_data 里有 contingency 但 render_charts 没有对应
    分支，用户做完卡方一张图都看不到。用频数着色，单元格标注数值。
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        return go.Figure()

    z = table.astype(float).fillna(0).values
    x_labels = [str(c) for c in table.columns]
    y_labels = [str(i) for i in table.index]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        colorscale="Blues",
        text=[[f"{v:g}" for v in row] for row in z],
        texttemplate="%{text}",
        hovertemplate="%{y} × %{x}<br>频数: %{z}<extra></extra>",
        colorbar=dict(title="频数"),
    ))
    fig.update_layout(**_base_layout(title, xlabel="", ylabel=""))
    return fig


def scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "散点图与回归线",
    color_by: str = None,
    *,
    show_fit: bool = True,
    show_fit_statistics: bool = True,
) -> go.Figure:
    """散点图 + 回归线 + 置信区间"""
    clean = df[[x_col, y_col]].copy()
    clean[x_col] = pd.to_numeric(clean[x_col], errors="coerce")
    clean[y_col] = pd.to_numeric(clean[y_col], errors="coerce")
    paired = clean.to_numpy(dtype=float, na_value=np.nan)
    x, y = paired[np.isfinite(paired).all(axis=1)].T

    fig = go.Figure()

    # 散点
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="markers",
        name="数据点",
        marker=dict(
            color=COLOR_PALETTE[0],
            size=8,
            opacity=0.6,
        ),
        hovertemplate=f"{x_col}: %{{x:.2f}}<br>{y_col}: %{{y:.2f}}<extra></extra>",
    ))

    # 回归线
    if show_fit and len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        slope, intercept, r, p, std_err = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = slope * x_line + intercept

        # 置信区间
        n = len(x)
        y_pred = slope * x + intercept
        residual_std = np.sqrt(np.sum((y - y_pred) ** 2) / (n - 2))
        x_mean = x.mean()
        se_line = residual_std * np.sqrt(
            1 / n + (x_line - x_mean) ** 2 / np.sum((x - x_mean) ** 2)
        )
        t_val = stats.t.ppf(0.975, n - 2)
        fit_label = "一元线性拟合"
        if show_fit_statistics:
            p_label = "p<0.001" if p < 0.001 else f"p={p:.4f}"
            fit_label += f" (Pearson r={r:.3f}, {p_label})"

        fig.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=fit_label,
            line=dict(color=COLOR_PALETTE[1], width=2),
        ))
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_line, x_line[::-1]]),
            y=np.concatenate([y_line + t_val * se_line, (y_line - t_val * se_line)[::-1]]),
            fill="toself",
            fillcolor="rgba(237,125,49,0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            name="均值的 95% 置信区间",
        ))

    fig.update_layout(**_base_layout(title, xlabel=x_col, ylabel=y_col))
    return fig


def correlation_heatmap(
    corr_matrix: pd.DataFrame,
    sig_mask: pd.DataFrame = None,
    title: str = "相关矩阵热力图",
    *,
    sample_sizes: pd.DataFrame = None,
    symbol: str = "r",
    holm: bool = False,
) -> go.Figure:
    """相关热力图。逐对 N 和标记来自计算结果，不对已舍入的 p 值再做校正。"""
    from src.output.correlation_audit import correlation_display_matrix

    annot = correlation_display_matrix(corr_matrix, sig_mask)
    custom = None
    hover = "%{y} × %{x}<br>" + symbol + " = %{text}"
    notes = []
    if sample_sizes is not None:
        custom = sample_sizes.reindex_like(corr_matrix).to_numpy(dtype=float, na_value=np.nan)
        pairs = custom[np.triu_indices_from(custom, 1)]
        pairs = pairs[np.isfinite(pairs)]
        if pairs.size:
            bounds = str(int(pairs.min()))
            if pairs.min() != pairs.max():
                bounds += f"–{int(pairs.max())}"
            notes.append(f"逐对 N = {bounds}")
        hover += "<br>N = %{customdata:.0f}"
    if sig_mask is not None and holm:
        notes.append("Holm 校正　* p&lt;.05　** p&lt;.01　*** p&lt;.001")
    if notes:
        title += "<br><sup>" + "<br>".join(notes) + "</sup>"

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.to_numpy(dtype=float, na_value=np.nan),
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.index.tolist(),
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=annot.values,
        texttemplate="%{text}" if len(annot) <= 12 else None,
        textfont=dict(size=11),
        customdata=custom,
        hovertemplate=hover + "<extra></extra>",
        hoverongaps=False,
        colorbar=dict(title=symbol),
    ))

    fig.update_layout(**_base_layout(title))
    fig.update_xaxes(tickangle=45, automargin=True, type="category")
    fig.update_yaxes(autorange="reversed", automargin=True, type="category")
    if notes:
        fig.update_layout(margin=dict(t=105))
    return fig


def _finite_values(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return values[np.isfinite(values)]


def _unavailable_plot(title, reason):
    fig = go.Figure()
    fig.update_layout(**_base_layout(title))
    fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, text=reason)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def distribution_plot(
    df: pd.DataFrame,
    col: str,
    group_col: str = None,
    title: str = "分布图",
) -> go.Figure:
    """直方图 + KDE 密度曲线"""
    fig = go.Figure()

    grouped = group_col is not None and group_col in df.columns
    source = df.loc[df[group_col].notna()] if grouped else df
    s = _finite_values(source[col])
    if not len(s):
        return _unavailable_plot(title, "没有可绘制的有效数值。")
    sd = s.std(ddof=1) if len(s) > 1 else None
    sd_text = f"{sd:.2f}" if sd is not None and np.isfinite(sd) else "—"
    summary = f"n={len(s)}, M={s.mean():.2f}, SD={sd_text}"
    if grouped:
        for i, (name, group) in enumerate(source.groupby(group_col)):
            gs = _finite_values(group[col])
            if not len(gs):
                continue
            fig.add_trace(go.Histogram(
                x=gs,
                name=str(name),
                opacity=0.6,
                marker_color=COLOR_PALETTE[i % len(COLOR_PALETTE)],
                histnorm="probability density",
                nbinsx=20,
            ))
    elif sd is None or np.all(s == s[0]):
        fig.add_trace(go.Bar(x=[str(s[0])], y=[len(s)], name="频数", marker_color=COLOR_PALETTE[0]))
        fig.update_layout(**_base_layout(f"{title}<br><sup>{summary}</sup>", xlabel=col, ylabel="频数"))
        fig.update_xaxes(type="category")
        return fig
    elif not np.isfinite(sd) or sd == 0:
        return _unavailable_plot(title, "数值范围超出可用精度，请核对单位。")
    else:
        fig.add_trace(go.Histogram(
            x=s,
            name="概率密度",
            marker_color=COLOR_PALETTE[0],
            opacity=0.7,
            histnorm="probability density",
            nbinsx=20,
        ))

        # KDE
        kde_x = np.linspace(s.min(), s.max(), 200)
        try:
            kde = stats.gaussian_kde(s)
            fig.add_trace(go.Scatter(
                x=kde_x,
                y=kde(kde_x),
                mode="lines",
                name="密度曲线",
                line=dict(color=COLOR_PALETTE[1], width=2),
            ))
        except (ValueError, np.linalg.LinAlgError):
            summary += " · 密度曲线不可用"

        # 正态参考线
        norm_y = stats.norm.pdf(kde_x, s.mean(), sd)
        fig.add_trace(go.Scatter(
            x=kde_x,
            y=norm_y,
            mode="lines",
            name="正态参考",
            line=dict(color="gray", width=1, dash="dash"),
        ))

    fig.update_layout(**_base_layout(f"{title}<br><sup>{summary}</sup>", xlabel=col, ylabel="密度"))
    return fig


def qq_plot(
    df: pd.DataFrame,
    col: str,
    title: str = "Q-Q 图",
    *,
    show_test: bool = True,
) -> go.Figure:
    """Q-Q 图（评估正态性）"""
    s = _finite_values(df[col])
    n = len(s)
    sd = s.std(ddof=1) if n > 1 else None
    if sd is None or not np.isfinite(sd) or sd == 0:
        return _unavailable_plot(title, "Q-Q 图需要至少两个不同的有效数值。")
    # 中点概率 (i - 0.5) / n。重复打开及导出时使用完全相同的理论分位数。
    theoretical = stats.norm.ppf((np.arange(n) + 0.5) / n)
    observed = np.sort((s - s.mean()) / sd)

    fig = go.Figure()

    # QQ散点
    fig.add_trace(go.Scatter(
        x=theoretical,
        y=observed,
        mode="markers",
        name="数据点",
        marker=dict(color=COLOR_PALETTE[0], size=6, opacity=0.6),
    ))

    # 参考线 y=x
    lims = [min(theoretical.min(), observed.min()), max(theoretical.max(), observed.max())]
    fig.add_trace(go.Scatter(
        x=lims,
        y=lims,
        mode="lines",
        name="正态参考线",
        line=dict(color="gray", dash="dash", width=1),
    ))

    # Shapiro-Wilk
    if show_test and 3 <= n <= 5000:
        sw_stat, sw_p = stats.shapiro(s)
        p_label = "p&lt;.001" if sw_p < 0.001 else f"p={sw_p:.3f}"
        note = f"Shapiro-Wilk: W={sw_stat:.3f}, {p_label}"
    else:
        note = f"n={n}"

    fig.update_layout(**_base_layout(
        f"{title}<br><sup>{note}</sup>",
        xlabel="理论正态分位数",
        ylabel="标准化样本分位数",
    ))
    return fig


def forest_plot(
    coef_table: pd.DataFrame,
    title: str = "回归系数森林图",
) -> go.Figure:
    """回归系数森林图（显示B值和95%置信区间）"""
    # 排除截距
    plot_data = coef_table[~coef_table.iloc[:, 0].isin(["截距", "常量", "const"])].copy()

    if plot_data.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title))
        return fig

    names = plot_data.iloc[:, 0].tolist()
    b_vals = plot_data["B"].astype(float).tolist()

    # 简单估计CI：B ± 1.96*SE
    se_vals = plot_data["SE"].astype(float).tolist()
    ci_lower = [b - 1.96 * se for b, se in zip(b_vals, se_vals)]
    ci_upper = [b + 1.96 * se for b, se in zip(b_vals, se_vals)]

    p_vals = plot_data["p"].tolist()
    colors = [COLOR_PALETTE[0] if p < 0.05 else "#A5A5A5" for p in p_vals]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=b_vals,
        y=names,
        mode="markers",
        name="B估计值",
        marker=dict(color=colors, size=12),
        error_x=dict(
            type="data",
            symmetric=False,
            array=[cu - b for cu, b in zip(ci_upper, b_vals)],
            arrayminus=[b - cl for cl, b in zip(ci_lower, b_vals)],
        ),
        hovertemplate="%{y}<br>B=%{x:.3f}<br>95%CI: [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>",
        customdata=list(zip(ci_lower, ci_upper)),
    ))

    # 零参考线
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(**_base_layout(title, xlabel="回归系数 (B)", ylabel="预测变量"))
    return fig


def scree_plot(
    eigenvalues: pd.DataFrame,
    title: str = "因素分析碎石图",
) -> go.Figure:
    """EFA碎石图（特征值 + 平行分析参考线）"""
    fig = go.Figure()

    factors = eigenvalues["因素"].tolist()
    ev = eigenvalues["特征值"].astype(float).tolist()

    fig.add_trace(go.Scatter(
        x=list(range(1, len(factors) + 1)),
        y=ev,
        mode="lines+markers",
        name="实际特征值",
        marker=dict(size=8, color=COLOR_PALETTE[0]),
        line=dict(width=2, color=COLOR_PALETTE[0]),
    ))

    # 特征值=1 参考线
    fig.add_hline(y=1, line_dash="dash", line_color="red", opacity=0.5,
                  annotation_text="特征值=1")

    fig.update_layout(**_base_layout(
        title,
        xlabel="因素序号",
        ylabel="特征值",
    ))
    fig.update_xaxes(tickvals=list(range(1, len(factors) + 1)))
    return fig


def mediation_interval_plot(table: pd.DataFrame) -> go.Figure:
    """单个及并列中介的点估计和实际区间端点。二者独立绘制，允许区间不包含估计值。"""
    from html import escape
    from src.output.mediation_summary import bootstrap_count, valid_intervals, interval_info
    level, method_label = interval_info(table)

    rows = valid_intervals(table)
    if not rows:
        raise ValueError("缺少有效的中介效应区间。")
    labels = []
    points = []
    segments, positions = [], []
    for i, row in enumerate(rows):
        label = row["效应"]
        labels.append(escape(label if len(label) <= 20 else label[:10] + "…" + label[-8:]))
        lo, hi = row["CI下限"], row["CI上限"]
        segments.extend([lo, hi, None])
        positions.extend([i, i, None])
        points.append([escape(label), str(lo), str(hi)])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        mode="lines", x=segments, y=positions, line=dict(color=COLOR_PALETTE[0], width=3),
        connectgaps=False, hoverinfo="skip", name=f"{level} 区间",
    ))
    fig.add_trace(go.Scatter(
        mode="markers", x=[row["β"] for row in rows], y=list(range(len(rows))),
        marker=dict(color=COLOR_PALETTE[1], size=11, line=dict(width=1, color="white")),
        name="标准化间接效应", customdata=points,
        hovertemplate=("%{customdata[0]}<br>β = %{x:.3f}"
                       f"<br>{level} CI [%{{customdata[1]}}, %{{customdata[2]}}]<extra></extra>"),
    ))
    fig.add_shape(type="line", xref="x", x0=0, x1=0, yref="paper", y0=0, y1=1,
                  line=dict(color="#667085", dash="dot", width=1.2))
    notes = [bootstrap_count(table)]
    if len(rows) != len(table):
        notes.append(f"{len(table) - len(rows)} 个区间无法核对，未绘制")
    title = f"间接效应与 {level} {method_label}区间"
    if summary := " · ".join(filter(None, notes)):
        title += f"<br><sup>{summary}</sup>"
    fig.update_layout(**_base_layout(title, xlabel="标准化间接效应 β"))
    fig.update_layout(showlegend=False, height=max(350, 180 + 46 * len(rows)),
                      margin=dict(l=28, r=24, t=86, b=62))
    fig.update_xaxes(rangemode="tozero", zeroline=False)
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(rows))), ticktext=labels,
                     range=[len(rows) - 0.5, -0.5], automargin=True)
    return fig


def mediation_diagram(
    coef_table: pd.DataFrame,
    bootstrap_ci: pd.DataFrame,
    title: str = "中介效应路径图",
    *,
    variables=None,
) -> go.Figure:
    """单中介模型只画实际估计出的四条路径。兼容旧 B 表和当前标准化 β 表。"""
    from html import escape
    from src.analysis.group_sample import group_interval, group_number
    from src.output.mediation_summary import valid_intervals, interval_info
    level, _ = interval_info(bootstrap_ci)

    symbol = "β" if "β" in coef_table else "B"
    paths = {}
    for _, row in coef_table.iterrows():
        path = str(row.iloc[0]).split(" ", 1)[0]
        if path not in ("a", "b", "c", "c'"):
            continue
        value = float(row[symbol])
        if path in paths or not np.isfinite(value):
            raise ValueError("单中介路径不唯一或系数缺失。")
        paths[path] = value
    if len(paths) != 4:
        raise ValueError("缺少完整的单中介路径。")

    fig = go.Figure()
    nodes = [(0.14, 0.53), (0.50, 0.86), (0.86, 0.53)]
    labels = variables if variables is not None and len(variables) == 3 else ["自变量", "中介变量", "因变量"]
    for (x, y), role, name in zip(nodes, "XMY", labels):
        label = str(name)
        short = label if len(label) <= 10 else label[:5] + "…" + label[-4:]
        width = 5 if len(short) <= 5 else (len(short) + 1) // 2
        shown = "<br>".join(escape(short[i:i + width]) for i in range(0, len(short), width))
        fig.add_annotation(
            x=x, y=y, text=f"<b>{role}</b><br>{shown}", hovertext=escape(label),
            showarrow=False, bgcolor="white", bordercolor=COLOR_PALETTE[0], borderpad=4,
            width=66, height=46, valign="middle",
            font=dict(size=12, color="black"),
        )

    def arrow(path, start, end, label):
        fig.add_annotation(
            x=end[0], y=end[1], ax=start[0], ay=start[1], axref="x", ayref="y",
            text="", showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.5,
            startstandoff=43, standoff=43,
            arrowcolor=COLOR_PALETTE[0],
        )
        fig.add_annotation(x=label[0], y=label[1], text=f"{path} = {paths[path]:.3f}",
                           showarrow=False, font=dict(size=12))

    arrow("a", nodes[0], nodes[1], (0.20, 0.81))
    arrow("b", nodes[1], nodes[2], (0.80, 0.81))
    arrow("c'", nodes[0], nodes[2], (0.50, 0.45))
    notes = [f"总效应 c = {paths['c']:.3f}"]
    if isinstance(bootstrap_ci, pd.DataFrame) and len(bootstrap_ci) == 1 and symbol in bootstrap_ci:
        frame = bootstrap_ci if symbol == "β" else bootstrap_ci.rename(columns={"B": "β"})
        if "效应" not in frame:
            frame = frame.assign(效应="间接效应")
        rows = valid_intervals(frame)
        if rows:
            row = rows[0]
            notes += [f"间接效应 ab = {group_number(row['β'])}", f"{level} CI {group_interval(row['CI下限'], row['CI上限'])}"]
    fig.add_annotation(x=0.5, y=0.19, text="<br>".join(notes), showarrow=False, font=dict(size=12))
    fig.update_layout(**_base_layout(f"{title}（{symbol}）"))
    axis = dict(range=[0, 1], visible=False, fixedrange=True)
    fig.update_layout(xaxis=axis, yaxis=axis, showlegend=False, height=390,
                      margin=dict(l=22, r=22, t=65, b=20))
    return fig


def interaction_plot(
    df: pd.DataFrame,
    dv: str,
    iv1: str,
    iv2: str,
    title: str = "交互作用图",
) -> go.Figure:
    """双因素交互作用折线图"""
    fig = go.Figure()

    means = df.groupby([iv1, iv2])[dv].mean().unstack()

    for i, col in enumerate(means.columns):
        fig.add_trace(go.Scatter(
            x=means.index.astype(str),
            y=means[col].values,
            mode="lines+markers",
            name=str(col),
            marker=dict(size=10, color=COLOR_PALETTE[i % len(COLOR_PALETTE)]),
            line=dict(width=2),
        ))

    fig.update_layout(**_base_layout(title, xlabel=iv1, ylabel=f"{dv} (均值)"))
    return fig


def johnson_neyman_plot(
    jn_result: dict,
    x_name: str = "X",
    m_name: str = "W",
    title: Optional[str] = None,
) -> go.Figure:
    """Johnson-Neyman 调节效应显著域图（条件斜率曲线 + 逐点置信带 + 临界边界竖线）。"""
    jn_df = jn_result.get("jn_table")
    if not isinstance(jn_df, pd.DataFrame) or jn_df.empty:
        raise ValueError("缺少有效的 Johnson-Neyman 网格数据。")

    fig = go.Figure()
    w = jn_df["W"].to_numpy(dtype=float)
    slope = jn_df["slope"].to_numpy(dtype=float)
    lo = jn_df["ci_lower"].to_numpy(dtype=float)
    hi = jn_df["ci_upper"].to_numpy(dtype=float)

    level = f"{100*jn_result.get('confidence_level', .95):g}%"
    fig.add_trace(go.Scatter(
        x=np.concatenate([w, w[::-1]]),
        y=np.concatenate([hi, lo[::-1]]),
        fill="toself",
        fillcolor="rgba(68, 114, 196, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        name=f"{level} 逐点置信区间",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=w, y=slope, mode="lines",
        line=dict(color=COLOR_PALETTE[0], width=2.5),
        name=f"{x_name} 条件斜率",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.7)

    for bound in jn_result.get("bounds_in_range") or []:
        fig.add_vline(
            x=float(bound), line_dash="dot", line_color="#C0392B",
            annotation_text=f"JN = {float(bound):.6g}",
            annotation_position="top",
        )

    pct = jn_result.get("pct_significant", 0.0)
    fig.update_layout(**_base_layout(
        title or f"Johnson-Neyman 显著域图（{level} 逐点区间，{pct:.1f}% 的观测值位于显著域）",
        xlabel=f"调节变量 ({m_name})",
        ylabel=f"{x_name} 对因变量的简单斜率",
    ))
    return fig


def simple_slopes_plot(
    simple_slopes_df: pd.DataFrame,
    x_name: str = "X",
    m_name: str = "W",
    y_name: str = "Y",
    title: Optional[str] = None,
) -> go.Figure:
    """Observed-unit predictions at mean controls, with a relative fallback for legacy tables."""
    if not isinstance(simple_slopes_df, pd.DataFrame) or simple_slopes_df.empty:
        raise ValueError("缺少简单斜率数据。")
    from src.analysis.group_sample import group_number

    fig = go.Figure()
    meta = simple_slopes_df.attrs
    absolute = "X均值处预测值" in simple_slopes_df and "x_grid" in meta and "x_mean" in meta
    level = float(meta.get("confidence_level", .95))
    x_grid = np.asarray(meta["x_grid"] if absolute else [-1.,0.,1.])
    shift = x_grid - float(meta["x_mean"]) if absolute else x_grid
    lvl_col = simple_slopes_df.columns[0]
    for i, (_, row) in enumerate(simple_slopes_df.iterrows()):
        slope = float(row["简单斜率"])
        baseline = float(row["X均值处预测值"]) if absolute else 0.
        if not np.isfinite([slope, baseline]).all():
            raise ValueError("简单斜率或预测值不可用。")
        p_val = float(row.get("p", float("nan")))
        sig_tag = ("*" if p_val < 1-level else "ns") if np.isfinite(p_val) else "未检验"
        fig.add_trace(go.Scatter(
            x=x_grid, y=baseline+slope*shift, mode="lines+markers",
            name=f"{row[lvl_col]} (b={group_number(slope)}, {sig_tag})",
            line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)], width=2.5),
            marker=dict(size=8),
        ))
    fig.update_layout(**_base_layout(
        title or f"{m_name} 的简单斜率（α = {1-level:g}）",
        xlabel=x_name if absolute else f"{x_name} 变化量（原单位）",
        ylabel=f"{y_name} 预测值" if absolute else f"{y_name} 相对变化",
    ))
    return fig


def conditional_indirect_plot(
    cond_df: pd.DataFrame,
    w_name: str = "W",
    title: Optional[str] = None,
) -> go.Figure:
    """有调节的中介条件间接效应误差棒图（-1SD / M / +1SD）。"""
    if not isinstance(cond_df, pd.DataFrame) or cond_df.empty:
        raise ValueError("缺少条件间接效应数据。")

    lvl_col = cond_df.columns[0]
    est_col = "条件间接效应 (β)" if "条件间接效应 (β)" in cond_df.columns else cond_df.columns[1]
    labels = cond_df[lvl_col].astype(str).tolist()
    est = cond_df[est_col].astype(float).tolist()
    lo = cond_df["CI下限"].astype(float).tolist()
    hi = cond_df["CI上限"].astype(float).tolist()

    from src.output.mediation_summary import interval_info
    level, method_label = interval_info(cond_df)
    fig = go.Figure()
    # A bias-corrected interval may lie entirely on one side of its point estimate.
    fig.add_trace(go.Scatter(
        x=labels, y=est, mode="markers+lines",
        marker=dict(size=10, color=COLOR_PALETTE[0]),
        line=dict(color=COLOR_PALETTE[0], width=2), name="条件间接效应",
        customdata=list(zip(lo, hi)),
        hovertemplate="%{x}<br>β=%{y}<br>" + level + " CI [%{customdata[0]}, %{customdata[1]}]<extra></extra>",
    ))
    x_lines, y_lines = [], []
    for text, lower, upper in zip(labels, lo, hi):
        x_lines.extend((text, text, None))
        y_lines.extend((lower, upper, None))
    fig.add_trace(go.Scatter(x=x_lines, y=y_lines, mode="lines+markers",
                             name=f"{level} 区间", marker=dict(symbol="line-ew", size=7, line=dict(width=1)),
                             line=dict(color=COLOR_PALETTE[0], width=1.5)))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.7)
    fig.update_layout(**_base_layout(
        title or f"不同 {w_name} 水平下的条件间接效应（{level} Bootstrap {method_label}区间）",
        xlabel=f"调节变量水平 ({w_name})",
        ylabel="条件间接效应 (β)",
    ))
    return fig


def meta_forest_plot(result, title: Optional[str] = None) -> go.Figure:
    """元分析交互式森林图（各研究效应量和置信区间 + 底部汇总菱形）。"""
    if hasattr(result, "full_precision"):
        result = result.full_precision()
    ci_label = getattr(result, "ci_label", "95% CI")
    labels = list(result.study_labels) + [f"汇总 ({result.model.upper()})"]
    effs = list(result.study_effects) + [float(result.pooled_effect)]
    lo = [float(c[0]) for c in result.study_cis] + [float(result.ci_lower)]
    hi = [float(c[1]) for c in result.study_cis] + [float(result.ci_upper)]
    y_pos = list(range(len(labels) - 1, -1, -1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=effs[:-1], y=y_pos[:-1], mode="markers",
        marker=dict(size=[max(8, min(18, w * 0.4 + 6)) for w in result.study_weights], color=COLOR_PALETTE[0], symbol="square"),
        error_x=dict(
            type="data", symmetric=False,
            array=[h - e for h, e in zip(hi[:-1], effs[:-1])],
            arrayminus=[e - l for e, l in zip(effs[:-1], lo[:-1])],
        ),
        name="单项研究",
    ))
    fig.add_trace(go.Scatter(
        x=[effs[-1]], y=[y_pos[-1]], mode="markers",
        marker=dict(size=14, color="#C0392B", symbol="diamond"),
        error_x=dict(type="data", symmetric=False, array=[hi[-1] - effs[-1]], arrayminus=[effs[-1] - lo[-1]]),
        name="汇总效应",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.7)
    fig.update_layout(**_base_layout(
        title or f"元分析森林图 (k={result.k}, I²={result.i_squared:.1f}%)",
        xlabel=f"效应量 ({result.effect_type}) 及 {ci_label}",
        ylabel="研究",
    ))
    fig.update_yaxes(tickvals=y_pos, ticktext=labels)
    return fig


def meta_funnel_plot(result, title: Optional[str] = None) -> go.Figure:
    """元分析漏斗图（效应量 vs 倒置标准误 + 95% 伪置信边界 + 可选 Trim-and-Fill 补点）。"""
    if hasattr(result, "full_precision"):
        result = result.full_precision()
    effs = np.asarray(result.study_effects, dtype=float)
    ses = np.asarray(result.study_ses, dtype=float) if getattr(result, "study_ses", None) else np.array([
        max(1e-4, (c[1] - c[0]) / (2.0 * 1.96)) for c in result.study_cis
    ])
    mu = float(result.pooled_effect)
    max_se = float(np.max(ses)) * 1.15 if len(ses) else 1.0
    se_grid = np.linspace(0.0, max_se, 40)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mu - 1.96 * se_grid, y=se_grid, mode="lines", line=dict(dash="dash", color="gray"), name="95% 下界"))
    fig.add_trace(go.Scatter(x=mu + 1.96 * se_grid, y=se_grid, mode="lines", line=dict(dash="dash", color="gray"), showlegend=False))
    fig.add_trace(go.Scatter(
        x=effs, y=ses, mode="markers",
        marker=dict(size=9, color=COLOR_PALETTE[0]),
        text=result.study_labels,
        name="纳入研究",
    ))
    tf = getattr(result, "trim_and_fill", None)
    if isinstance(tf, dict) and tf.get("imputed_effects"):
        fig.add_trace(go.Scatter(
            x=tf["imputed_effects"], y=tf["imputed_ses"], mode="markers",
            marker=dict(size=9, color="white", line=dict(color="#C0392B", width=2)),
            name="剪补法插补研究",
        ))
    fig.add_vline(x=mu, line_dash="dot", line_color=COLOR_PALETTE[0])
    fig.update_layout(**_base_layout(
        title or "元分析漏斗图（发表偏倚诊断）",
        xlabel=f"效应量 ({result.effect_type})",
        ylabel="标准误 (SE)",
    ))
    fig.update_yaxes(autorange="reversed")
    return fig


def build_result_charts(charts_data: dict, df: pd.DataFrame, *, limit=None):
    """页面与导出共用图表清单、顺序和样本。单张绘制失败不影响其他结果。"""
    charts: list = []  # list of (fig, chart_type_zh, variables)
    skipped: list = []  # (chart_type_zh, reason) — 单图失败不阻断整页

    def _safe(chart_type_zh: str, variables: list, factory):
        """v5.9：单张图构建失败只跳过该图，绝不让整页结果白屏。"""
        if limit is not None and len(charts) >= limit:
            return
        try:
            fig = factory()
            charts.append((fig, chart_type_zh, variables))
        except Exception as exc:  # noqa: BLE001
            skipped.append((chart_type_zh, f"{type(exc).__name__}，请检查绘图变量和有效记录。"))

    if "box_data" in charts_data and "anova_result" not in charts_data:
        bd = charts_data["box_data"]
        _safe("箱线图", [bd["dv"], bd["iv"]],
              lambda: box_plot(df, bd["dv"], bd["iv"], title=f"{bd['dv']} 分组箱线图"))
    if "corr_matrix" in charts_data:
        cm = charts_data["corr_matrix"]
        _safe("相关热力图", list(cm.columns) if hasattr(cm, "columns") else [],
              lambda: correlation_heatmap(
                  cm, sig_mask=charts_data.get("corr_stars"),
                  title=f"{charts_data.get('corr_label', '相关矩阵')}热力图",
                  symbol=charts_data.get("corr_symbol", "r"),
                  sample_sizes=charts_data.get("corr_n"), holm=charts_data.get("corr_holm", False)))
    if "contingency" in charts_data:
        ct = charts_data["contingency"]
        if isinstance(ct, pd.DataFrame):
            _safe("列联表热力图", [], lambda: contingency_heatmap(ct))
    if "scatter_cols" in charts_data:
        cols = charts_data["scatter_cols"]
        if len(cols) >= 2:
            _safe("散点图", cols[:2], lambda: scatter_with_regression(
                df, cols[0], cols[1], title=f"{cols[0]} vs {cols[1]}",
                show_fit=charts_data.get("scatter_fit", True),
                show_fit_statistics="corr_matrix" not in charts_data))
    if "bar_data" in charts_data:
        bd = charts_data["bar_data"]
        if isinstance(bd, pd.DataFrame) and len(bd.columns) >= 2:
            grouped = charts_data.get("box_data")
            if grouped:
                dv_name, iv_name = grouped["dv"], grouped["iv"]
                _safe("柱状图", [dv_name, iv_name], lambda: bar_with_error(bd, dv_name, iv_name))
            else:
                names = [str(v) for v in bd.iloc[:, 0]]
                _safe("柱状图", names, lambda: bar_with_error(bd, "均值", "变量", title="各变量均值"))
    if "anova_result" in charts_data and "box_data" in charts_data:
        bd = charts_data["box_data"]
        _safe("ANOVA箱线图", [bd["dv"], bd["iv"]],
              lambda: box_plot(df, bd["dv"], bd["iv"], title=f"{bd['dv']} 各组箱线图（ANOVA）"))
    if "interaction_data" in charts_data:
        id_ = charts_data["interaction_data"]
        _safe("交互图", [id_["dv"], id_["iv1"], id_["iv2"]],
              lambda: interaction_plot(df, id_["dv"], id_["iv1"], id_["iv2"]))
    if "histogram_cols" in charts_data:
        for col in charts_data["histogram_cols"][:3]:
            if col in df.columns:
                _safe("分布图", [col],
                      lambda c=col: distribution_plot(df, c, title=f"{c} 分布图"))
    if "scree_data" in charts_data:
        eigen = charts_data["scree_data"]
        if isinstance(eigen, pd.DataFrame):
            _safe("碎石图", [], lambda: scree_plot(eigen, title="因素分析碎石图"))
    if "qq_col" in charts_data:
        col = charts_data["qq_col"]
        if col in df.columns:
            _safe("QQ图", [col], lambda c=col: qq_plot(
                df, c, title=f"{c} Q-Q 图", show_test=charts_data.get("qq_show_test", True)))
    if "forest_data" in charts_data:
        fd = charts_data["forest_data"]
        if isinstance(fd, pd.DataFrame):
            _safe("森林图", [], lambda: forest_plot(fd, title="回归系数森林图"))
    if "mediation_data" in charts_data:
        md = charts_data["mediation_data"]
        if isinstance(md, dict):
            coef = md.get("coef_table")
            ci = md.get("bootstrap_ci")
            if isinstance(coef, pd.DataFrame):
                _safe("中介路径图", md.get("variables", []),
                      lambda: mediation_diagram(coef, ci, variables=md.get("variables")))
    if "mediation_intervals" in charts_data:
        data = charts_data["mediation_intervals"]
        if isinstance(data, dict):
            _safe("间接效应区间图", data.get("variables", []), lambda: mediation_interval_plot(data["table"]))
    if "paired_cols" in charts_data:
        cols = charts_data["paired_cols"]
        if isinstance(cols, (list, tuple)) and len(cols) >= 2:
            _safe("配对箱线图", list(cols[:2]),
                  lambda: box_plot(df, list(cols[:2]), None,
                                   title=f"{cols[0]} 与 {cols[1]} 箱线图对比"))
    if "simple_slopes" in charts_data:
        ss = charts_data["simple_slopes"]
        if isinstance(ss, dict) and isinstance(ss.get("table"), pd.DataFrame):
            _safe("简单斜率图", [ss.get("x", "X"), ss.get("m", "W")],
                  lambda: simple_slopes_plot(ss["table"], ss.get("x", "X"), ss.get("m", "W"), ss.get("y", "Y")))
    if "johnson_neyman" in charts_data:
        jn = charts_data["johnson_neyman"]
        if isinstance(jn, dict) and isinstance(jn.get("jn_result"), dict):
            _safe("Johnson-Neyman 显著域图", [jn.get("x", "X"), jn.get("m", "W")],
                  lambda: johnson_neyman_plot(jn["jn_result"], jn.get("x", "X"), jn.get("m", "W")))
    if "conditional_indirect" in charts_data:
        ci_d = charts_data["conditional_indirect"]
        if isinstance(ci_d, dict) and isinstance(ci_d.get("table"), pd.DataFrame):
            _safe("条件间接效应图", [ci_d.get("w", "W")],
                  lambda: conditional_indirect_plot(ci_d["table"], ci_d.get("w", "W")))
    if "meta_forest" in charts_data:
        mf = charts_data["meta_forest"]
        if isinstance(mf, dict) and mf.get("result") is not None:
            _safe("元分析森林图", [], lambda: meta_forest_plot(mf["result"]))
    if "meta_funnel" in charts_data:
        fn = charts_data["meta_funnel"]
        if isinstance(fn, dict) and fn.get("result") is not None:
            _safe("元分析漏斗图", [], lambda: meta_funnel_plot(fn["result"]))
    return charts, skipped
