"""Explicit, local downloads of row-level data. Never part of the paper package."""

from __future__ import annotations

import csv
import io
from itertools import chain
import re

from fastapi.responses import Response

_FORMULA = re.compile(r"^[\s\ufeff]*[=+@\-＝＋＠－]|^[\t\r\n]")
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_UNSAFE_FILENAME = re.compile(r'[\x00-\x1f\x7f"\\/:*?<>|]+')
_EXCEL_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def safe_filename(name: str, fallback: str = "download") -> str:
    base = str(name or "").replace("\\", "/").split("/")[-1]
    cleaned = _UNSAFE_FILENAME.sub("", base).strip(" .")
    return cleaned or fallback


def attachment(payload, name, media_type):
    safe_name = safe_filename(name)
    return Response(
        payload,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _csv_cell(value):
    if isinstance(value, str) and _FORMULA.match(value):
        return "'" + value
    return value


def csv_download(rows, name):
    output = io.BytesIO()
    with io.TextIOWrapper(output, encoding="utf-8-sig", newline="") as text:
        writer = csv.writer(text)
        for row in rows:
            writer.writerow([_csv_cell(value) for value in row])
        text.flush()
        return attachment(output.getvalue(), name, "text/csv")


def _xlsx_cell(sheet, value, cell_cls=None):
    if isinstance(value, int) and abs(value) >= 10**15:
        value = str(value)
    if not isinstance(value, str):
        return value
    if len(value) > 32767 or _INVALID_XML.search(value):
        raise ValueError(
            "有单元格超过 Excel 长度限制或含不支持的控制字符。请改用 CSV 或 Parquet。"
        )
    if cell_cls is None:
        from openpyxl.cell import WriteOnlyCell as cell_cls
    # openpyxl would otherwise interpret answers like '=1+1' or '#N/A'.
    cell = cell_cls(sheet, value=value)
    cell.data_type = "s"
    return cell


def _xlsx_download(frame, rows):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.utils import get_column_letter

    if len(frame) >= 1048576 or len(frame.columns) > 16384:
        raise ValueError("记录或列数超过 Excel 上限，请改用 CSV 或 Parquet。")
    book = Workbook(write_only=True)
    sheet = book.create_sheet("研究数据")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = (
        f"A1:{get_column_letter(len(frame.columns))}{len(frame) + 1}"
    )
    output = io.BytesIO()
    try:
        for row in rows:
            sheet.append([_xlsx_cell(sheet, value, WriteOnlyCell) for value in row])
    finally:
        # Finalizing also removes the write-only worksheet's temporary XML.
        book.save(output)
    return attachment(output.getvalue(), "data.xlsx", _EXCEL_TYPE)


def export_table(frame, format):
    from .tables import _cell

    values = (map(_cell, row) for row in frame.itertuples(index=False, name=None))
    rows = chain([frame.columns], values)
    if format == "csv":
        return csv_download(rows, "data.csv")
    if format == "xlsx":
        return _xlsx_download(frame, rows)
    raise ValueError("请选择 Excel、CSV 或 Parquet。")
