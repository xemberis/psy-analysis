"""Standardized external jsPsych 7/8 CSV/JSON importer (keeps English cols & null responses)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from src.data.tabular import read_csv
from src.data.trial_records import DECODER, RecordColumns, read_trial_frame


def parse_external_jspsych(payload: bytes, filename: str) -> tuple[pd.DataFrame, dict]:
    """Import external jsPsych 7/8 CSV or JSON/JSONL without dropping null responses or renaming to Chinese."""
    suffix = Path(filename or "jspsych.json").suffix.lower()
    warnings: list[str] = []
    if suffix in {".json", ".jsonl"}:
        buf = io.BytesIO(payload)
        buf.name = "upload" + suffix
        frame, raw_meta = read_trial_frame(buf)
        warnings.extend(raw_meta.get("warnings", []))
        fmt = raw_meta.get("format", "json")
    elif suffix in {".csv", ".tsv"}:
        buf = io.BytesIO(payload)
        buf.name = "upload" + suffix
        frame, raw_meta = read_csv(buf)
        warnings.extend(raw_meta.get("warnings", []))
        fmt = "csv"
    else:
        raise ValueError("外部 jsPsych 规范导入仅支持 CSV、TSV、JSON 或 JSONL 文件。")

    if frame.empty:
        raise ValueError("外部 jsPsych 文件为空，没有可导入的试次记录。")

    df = frame.copy(deep=True)
    df.columns = [str(c).strip() for c in df.columns]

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
            df = pd.concat([df, expanded.frame(index=df.index)], axis=1)

    # Standardize key column names to English canonical schema (keep originals if conflict).
    if "rt_ms" not in df.columns and "rt" in df.columns:
        df = df.rename(columns={"rt": "rt_ms"})
    if "participant_id" not in df.columns:
        for cand in ("subject", "subject_id", "PROLIFIC_PID", "worker_id", "participant"):
            if cand in df.columns:
                df = df.rename(columns={cand: "participant_id"})
                break
    if "rt_ms" in df.columns:
        df["rt_ms"] = pd.to_numeric(df["rt_ms"], errors="coerce")

    meta = {
        "source_type": f"jspsych_standard_{fmt}",
        "format": fmt,
        "filename": Path(filename.replace("\\", "/")).name,
        "row_count": len(df),
        "col_count": len(df.columns),
        "source_columns": list(df.columns),
        "warnings": warnings,
    }
    return df, meta
