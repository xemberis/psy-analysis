"""列类型推断与缺失值报告"""

import pandas as pd
from typing import Dict


def _classify(nonmissing: pd.Series, n_unique: int, *, preserve_text=False):
    """返回推断结果及可复用的数值列，避免对数字文本再解析一次。"""
    if preserve_text and (
        pd.api.types.is_object_dtype(nonmissing) or pd.api.types.is_string_dtype(nonmissing)
    ):
        if not n_unique:
            return "text_free", None
        return _classify_labels(nonmissing, n_unique)
    if nonmissing.empty:
        return "numeric", pd.to_numeric(nonmissing, errors="coerce")

    if pd.api.types.is_datetime64_any_dtype(nonmissing):
        return "datetime", None

    if pd.api.types.is_numeric_dtype(nonmissing):
        if n_unique <= 2:
            return "categorical_binary", None
        if n_unique <= 15 and n_unique / len(nonmissing) < 0.05:
            return "categorical_multi", None
        return "numeric", nonmissing

    if pd.api.types.is_object_dtype(nonmissing) or pd.api.types.is_string_dtype(nonmissing):
        try:
            numeric = pd.to_numeric(nonmissing, errors="raise")
        except (ValueError, TypeError):
            pass
        else:
            return "numeric", numeric.dropna()
        return _classify_labels(nonmissing, n_unique)
    return "text_free", None


def _classify_labels(nonmissing: pd.Series, n_unique: int):
    if n_unique <= 2:
        return "categorical_binary", None
    if n_unique <= 20 and n_unique / len(nonmissing) <= 0.15:
        return "categorical_multi", None
    return "text_free", None


def infer_column_type(series: pd.Series) -> str:
    """推断数值、二分类、多分类、日期或自由文本类型。"""
    observed = series.dropna()
    preserve_text = series.name in series.attrs.get("text_columns", ())
    return _classify(observed, observed.nunique(), preserve_text=preserve_text)[0]


def inspect_dataframe(df: pd.DataFrame) -> Dict:
    """每列只提取一次非缺失值和水平，复用于分类、缺失数与取值列表。"""
    columns_info = {}
    n_total = len(df)
    text_columns = set(df.attrs.get("text_columns", ()))
    for col, series in df.items():
        observed = series.dropna()
        values = observed.unique()
        n_unique = len(values)
        col_type, numeric = _classify(observed, n_unique, preserve_text=col in text_columns)
        n_missing = n_total - len(observed)
        info = {
            "type": col_type,
            "n_missing": n_missing,
            "missing_rate": round(n_missing / n_total, 4) if n_total > 0 else 0.0,
            "n_unique": n_unique,
            "dtype": str(series.dtype),
        }
        if col_type in ("categorical_binary", "categorical_multi"):
            info["unique_values"] = sorted(str(v) for v in values[:30])
        if numeric is not None:
            try:
                info["mean"] = round(float(numeric.mean()), 2)
                info["std"] = round(float(numeric.std()), 2)
                info["min"] = round(float(numeric.min()), 2)
                info["max"] = round(float(numeric.max()), 2)
            except (ValueError, TypeError):
                pass
        columns_info[col] = info

    return columns_info


def generate_missing_report(df: pd.DataFrame) -> str:
    """生成缺失值中文报告"""
    total = len(df)
    lines = [f"总样本量: {total}\n"]

    missing_stats = df.isna().sum()
    missing_cols = missing_stats[missing_stats > 0]

    if len(missing_cols) == 0:
        lines.append("✓ 无缺失值")
    else:
        for col, count in missing_cols.items():
            pct = count / total * 100
            lines.append(f"  {col}: {count} 个缺失 ({pct:.1f}%)")

    return "\n".join(lines)
