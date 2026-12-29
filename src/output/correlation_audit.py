"""逐对相关分析结果。"""
import pandas as pd

from src.analysis.correlation import CorrResult


def correlation_display_matrix(matrix, mask=None):
    """展示同一次检验保存的星号。对角线只表示自身相关，不参与检验。"""
    stars = None if mask is None else mask.reindex_like(matrix).to_numpy()
    values = matrix.to_numpy(dtype=float, na_value=float("nan"))
    rows = []
    for i, row in enumerate(values):
        cells = []
        for j, value in enumerate(row):
            mark = stars[i, j] if i != j and stars is not None else ""
            suffix = mark if isinstance(mark, str) and mark in ("*", "**", "***") else ""
            cells.append(f"{value:.3f}{suffix}" if -1 <= value <= 1 else "—")
        rows.append(cells)
    return pd.DataFrame(rows, columns=matrix.columns, index=matrix.index)


def probability_text(p):
    """Do not round a p value across a star threshold."""
    if pd.isna(p) or not 0 <= p <= 1:
        return "—"
    if p < .0001:
        return "<0.0001"
    value = f"{p:.4f}"
    if float(value) in (.05, .01, .001) and float(value) != p:
        return f"{p:.8g}" if float(f"{p:.8g}") != float(value) else repr(float(p))
    return value


def correlation_audit_rows(result: CorrResult) -> pd.DataFrame:
    """页面、HTML 和批量复跑共用逐对结果，保留原始 p 和实际显著性标记。"""
    names = list(result.corr_matrix.columns)
    ci_low, ci_high = result.ci_low_matrix, result.ci_high_matrix
    star_column = "显著性标记（Holm 校正）" if result.uses_holm else "显著性标记（未校正）"
    rows = []
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            p = result.observed_p.iat[i, j]
            row = {
                "变量 1": left,
                "变量 2": names[j],
                "使用 N": int(result.n_matrix.iat[i, j]),
                "相关系数": result.corr_matrix.iat[i, j],
                "原始 p（未校正）": probability_text(p),
                star_column: result.sig_mask.iat[i, j],
            }
            if result.adjusted_p_matrix is not None:
                row["Holm 校正 p"] = probability_text(result.adjusted_p_matrix.iat[i, j])
            if result.coding_label:
                row["分组编码"] = result.coding_label
            if ci_low is not None and ci_high is not None:
                row[f"{result.confidence_label} CI 下限"] = ci_low.iat[i, j]
                row[f"{result.confidence_label} CI 上限"] = ci_high.iat[i, j]
            if result.test_type.startswith("partial_"):
                row["控制变量"] = "、".join(str(name) for k, name in enumerate(names) if k not in (i, j))
            rows.append(row)
    return pd.DataFrame(rows)
