"""Standardized external jsPsych 7/8 CSV/JSON importer (keeps English cols & null responses)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.tabular import read_csv
from src.data.trial_records import (
    DECODER,
    NESTED_PARTICIPANT_COLUMNS,
    PARTICIPANT_COLUMNS,
    SUBJECT_COLUMN_ALIASES,
    RecordColumns,
    read_trial_frame,
)
from ..table_download import safe_filename


def parse_external_jspsych(
    payload: bytes, filename: str, *, text_columns: list[str] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Import external jsPsych 7/8 CSV or JSON/JSONL without dropping null responses or renaming to Chinese."""
    safe_name = safe_filename(filename or "jspsych.json", "jspsych.json")
    suffix = Path(safe_name).suffix.lower()
    warnings: list[str] = []
    if suffix in {".json", ".jsonl"}:
        if text_columns:
            raise ValueError("JSON 编号请在原文件中用字符串表示，按文本保留列仅支持 CSV 和 TSV。")
        buf = io.BytesIO(payload)
        buf.name = "upload" + suffix
        frame, raw_meta = read_trial_frame(buf, text_identifiers=True)
        warnings.extend(raw_meta.get("warnings", []))
        fmt = raw_meta.get("format", "json")
    elif suffix in {".csv", ".tsv"}:
        buf = io.BytesIO(payload)
        buf.name = "upload" + suffix
        # Identify aliases before pandas can coerce an ID such as 001 to 1.
        header, _ = read_csv(buf, nrows=0)
        buf.seek(0)
        protected = {*PARTICIPANT_COLUMNS, "condition", "condition_id", "condition_code"}
        protected.add("rt_ms" if any(c.strip() == "rt_ms" for c in header.columns) else "rt")
        columns = [c for c in header.columns if c.strip() in protected]
        frame, raw_meta = read_csv(buf, text_columns=list(dict.fromkeys([*columns, *(text_columns or [])])))
        warnings.extend(raw_meta.get("warnings", []))
        fmt = "csv"
    else:
        raise ValueError("外部 jsPsych 规范导入仅支持 CSV、TSV、JSON 或 JSONL 文件。")

    if frame.empty:
        raise ValueError("外部 jsPsych 文件为空，没有可导入的试次记录。")

    df = frame.copy(deep=True)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("去掉首尾空格后列名重复，请核对文件表头。")
    if "schema" in df and df["schema"].isin(["psy-local-v1", "psy-local-v2", "psy-local-bundle-v1"]).any():
        raise ValueError("这是本机离线作答文件，请到“问卷与实验 → 数据回收”核验。")

    # Flatten nested JSON `data` column if present without dropping any row.
    if "data" in df.columns:
        expanded = RecordColumns()
        invalid = 0
        for raw in df["data"]:
            fields = {}
            if isinstance(raw, str) and raw.strip():
                try:
                    raw = DECODER.decode(raw)
                except (ValueError, RecursionError):
                    invalid += 1
                    raw = None
            if isinstance(raw, dict):
                for key, value in raw.items():
                    col = key if key not in df.columns else f"data_{key}"
                    if col not in df.columns:
                        fields[col] = value
            expanded.append(fields)
        if invalid:
            warnings.append(f"{invalid} 行嵌套 data 不是有效 JSON 对象，已保留原值。")
        if expanded.columns:
            nested = expanded.frame(
                index=df.index,
                identifier_columns=PARTICIPANT_COLUMNS | NESTED_PARTICIPANT_COLUMNS,
                text_identifiers=True,
            )
            df = pd.concat([df, nested], axis=1)

    # Standardize key column names to English canonical schema (keep originals if conflict).
    if "rt_ms" not in df.columns and "rt" in df.columns:
        df = df.rename(columns={"rt": "rt_ms"})
    if "participant_id" not in df.columns:
        for cand in SUBJECT_COLUMN_ALIASES:
            if cand in df.columns:
                df = df.rename(columns={cand: "participant_id"})
                break
    quality = {}
    if "rt_ms" in df.columns:
        raw = df["rt_ms"].astype("string")
        missing = raw.isna() | raw.str.strip().eq("")
        times = pd.to_numeric(raw, errors="coerce")
        valid = (np.isfinite(times) & times.ge(0)).fillna(False)
        invalid = ~missing & ~valid
        rows = (invalid.to_numpy().nonzero()[0] + 1).tolist()
        quality = {"missing": int(missing.sum()), "invalid": len(rows), "invalid_rows": rows}
        if rows:
            backup = "rt_ms_raw"
            while backup in df:
                backup += "_"
            df[backup] = raw
            sample = "、".join(map(str, rows[:30])) + ("…" if len(rows) > 30 else "")
            warnings.append(
                f"反应时有 {len(rows)} 行无效"
                f"（数据行号，不含表头：{sample}）。无效值留空，原文保存在 {backup}，请核对毫秒单位。"
            )
        df["rt_ms"] = times.where(valid)

    meta = {
        "source_type": f"jspsych_standard_{fmt}",
        "format": fmt,
        "filename": safe_name,
        "row_count": len(df),
        "col_count": len(df.columns),
        "source_columns": list(df.columns),
        "warnings": warnings,
        "rt_quality": quality,
    }
    return df, meta
