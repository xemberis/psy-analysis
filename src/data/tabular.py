"""CSV 与 Excel 的预览、列选择和完整加载共用同一条解析路径。"""

import codecs
import csv
import re
import zipfile
from contextlib import contextmanager
from io import StringIO, TextIOBase, TextIOWrapper
from itertools import islice

import pandas as pd


class DataImportError(ValueError):
    """用户可见的导入提示，不能包含源文件中的作答文本。"""


def rewind(source):
    if hasattr(source, "seek"):
        source.seek(0)


def _prefix(source, limit=65536):
    if hasattr(source, "read"):
        rewind(source)
        try:
            return source.read(limit)
        finally:
            rewind(source)
    with open(source, "rb") as stream:
        return stream.read(limit)


def _encodings(prefix):
    if isinstance(prefix, str):
        return ("utf-8",)
    if prefix.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
        return ("utf-32",)
    if prefix.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        return ("utf-16",)
    if prefix.startswith(codecs.BOM_UTF8):
        return ("utf-8-sig",)
    if b"\x00" in prefix:
        raise DataImportError("CSV 包含空字节。请确认文件类型并另存为 UTF-8 CSV。")
    return ("utf-8", "gbk", "gb18030", "latin-1")


def check_header(header):
    """先看原表头，避免 pandas 把同名变量悄悄重命名为 .1 等。"""
    seen = {}
    raw = {}
    for pos, name in enumerate(header, 1):
        key = str(name).strip()
        if not key:
            continue
        previous = seen.get(key) or raw.get(name)
        if previous:
            raise DataImportError(f"第 {previous}、{pos} 列的列名重复，请在原文件中分别命名后重试。")
        seen[key] = pos
        raw[name] = pos


def _csv_layout(sample, *, maybe_truncated=False):
    # 只检查少量逻辑行。引号内的分隔符、换行均不参与计数。
    # 有歧义时保留逗号优先，避免改变常规 CSV 中的自由文本列。
    layouts = []
    for sep in (",", "\t", ";"):
        reader = csv.reader(StringIO(sample, newline=""), delimiter=sep)
        rows = list(islice((r for r in reader if r and (len(r) > 1 or r[0].strip())), 12))
        if not rows:
            continue
        width = len(rows[0])
        stable = len(rows) > 1 and all(len(r) == width for r in rows[1:])
        layouts.append((sep, rows, width, stable))
        if stable and width > 1:
            break
    if not layouts:
        raise DataImportError("CSV 文件为空，请检查是否包含表头和数据行。")
    # 即使有一行缺失尾部字段，也优先采用表头中明确存在的分隔符。
    candidates = [item for item in layouts if item[2] > 1]
    sep, rows, width, _ = next(
        (item for item in candidates if item[3]), candidates[0] if candidates else layouts[0]
    )
    if not maybe_truncated:
        check_header(rows[0])
    if any(len(r) > width for r in rows[1:]):
        raise DataImportError("CSV 数据行的字段多于表头，请检查分隔符、引号和列名。")
    return sep, rows[0]


@contextmanager
def _text_stream(source, encoding):
    rewind(source)
    if not hasattr(source, "read"):
        with open(source, "r", encoding=encoding, newline="") as text:
            yield text
    elif isinstance(source, TextIOBase):
        yield source
    else:
        wrapper = TextIOWrapper(source, encoding=encoding, newline="")
        try:
            yield wrapper
        finally:
            # 上传流由调用方持有，不能让包装器关闭它。
            wrapper.detach()


def _check_csv_rows(source, encoding, sep):
    """pandas 会补齐短行，选列还会截断长行。流式检查所有逻辑行。"""
    last_blank = False

    def checked_lines(text):
        nonlocal last_blank
        for line_no, line in enumerate(text, 1):
            if "\x00" in line:
                raise DataImportError(f"CSV 第 {line_no} 行附近含空字节，请重新导出后上传。")
            last_blank = not line.strip()
            if len(line) > 65536:
                # 校验只看结构，压缩超长正文避免触及 csv 的字段上限，不修改原始输入。
                line = re.sub(fr'[^{sep}"\r\n]+', 'x', line)
            yield line

    with _text_stream(source, encoding) as text:
        reader = csv.reader(checked_lines(text), delimiter=sep, strict=True)
        width = None
        for row in reader:
            if not row or (len(row) == 1 and last_blank):
                continue
            if width is None:
                width = len(row)
            elif len(row) != width:
                relation = "多于" if len(row) > width else "少于"
                raise DataImportError(
                    f"CSV 第 {reader.line_num} 行附近的字段{relation}表头"
                    f"（应有 {width} 列，实际 {len(row)} 列），请检查分隔符和引号。"
                )


def _full_header(source, encoding, sep):
    """超宽表头可能超过探测前缀，按完整逻辑行检查列名。"""
    with _text_stream(source, encoding) as text:
        reader = csv.reader(text, delimiter=sep, strict=True)
        header = next((row for row in reader if row and (len(row) > 1 or row[0].strip())), [])
    if header:
        header[0] = header[0].lstrip("\ufeff")
    check_header(header)
    return header


def _keep_text(value):
    """转换器在 pandas 的数值和缺失值推断前运行。空字段以外均保留。"""
    return value if value != "" else pd.NA


def _text_names(text_columns):
    if isinstance(text_columns, str):
        text_columns = [text_columns]
    names = list(text_columns or ())
    if any(not isinstance(column, str) for column in names):
        raise DataImportError("按文本保留的列需使用完整列名。")
    return set(names)


def read_csv(source, usecols=None, nrows=None, *, preferred_encoding=None, text_columns=None):
    converters = dict.fromkeys(_text_names(text_columns), _keep_text)
    prefix = _prefix(source)
    encodings = _encodings(prefix)
    if preferred_encoding and preferred_encoding != "utf-8-sig" and len(encodings) > 1:
        encodings = dict.fromkeys([preferred_encoding, *encodings])
    for encoding in encodings:
        try:
            # 分块边界可能恰好落在一个汉字中间，不能据此否定整份文件的编码。
            sample = prefix if isinstance(prefix, str) else codecs.getincrementaldecoder(encoding)().decode(prefix)
            if "\x00" in sample:
                raise DataImportError("CSV 包含空字节，请检查文件格式。")
            sep, header = _csv_layout(sample.lstrip("\ufeff"), maybe_truncated=len(prefix) == 65536)
            if len(prefix) == 65536:
                header = _full_header(source, encoding, sep)
            if nrows is None:
                _check_csv_rows(source, encoding, sep)
            rewind(source)
            df = pd.read_csv(
                source, sep=sep, encoding=encoding, usecols=usecols, nrows=nrows,
                converters=converters or None,
            )
        except UnicodeError:
            continue
        except (pd.errors.ParserError, csv.Error) as exc:
            raise DataImportError("CSV 解析失败，请检查各行列数、分隔符和引号是否配对。") from exc
        except pd.errors.EmptyDataError as exc:
            raise DataImportError("CSV 文件为空，请提供包含表头的数据。") from exc
        finally:
            rewind(source)
        if len(df) and not isinstance(df.index, pd.RangeIndex):
            raise DataImportError("CSV 数据行的字段多于表头，请检查分隔符、引号和列名。")
        warnings = []
        if encoding == "latin-1":
            warnings.append("已按 Latin-1 读取，若出现乱码请另存为 UTF-8 后重试。")
        if any(not str(col).strip() for col in header):
            warnings.append("部分列没有表头，已使用自动列名。请核对变量对应关系。")
        meta = {
            "source_type": "csv", "encoding": encoding, "delimiter": sep,
            "row_count": len(df), "col_count": len(df.columns), "warnings": warnings,
        }
        if converters:
            if not converters.keys() <= set(df.columns):
                raise DataImportError("按文本保留的列不在导入范围内，请重新选择。")
            names = [col for col in df.columns if col in converters]
            for col in names:
                df[col] = df[col].astype("string")
            df.attrs["text_columns"] = names
            meta["text_columns"] = list(names)
        return df, meta
    raise DataImportError("CSV 编码不符合文件标记，请将文件另存为 UTF-8 后重试。")


_MAX_XLSX_ENTRIES = 1000
_MAX_XLSX_UNCOMPRESSED = 200 * 1024 * 1024


def _check_ooxml_zip(source, *, label: str = "Excel"):
    """拦截超大解压体积、过多条目或加密的 OOXML（.xlsx/.docx）压缩包，防止内存耗尽。"""
    head = _prefix(source, limit=4)
    if not isinstance(head, (bytes, bytearray)) or not head.startswith(b"PK"):
        return
    rewind(source)
    try:
        with zipfile.ZipFile(source) as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_XLSX_ENTRIES:
                raise DataImportError(f"{label} 压缩包内文件数过多，请检查文件是否异常。")
            total_size = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise DataImportError(f"暂不支持加密的 {label} 文件，请先取消密码保护后再导入。")
                total_size += info.file_size
                if total_size > _MAX_XLSX_UNCOMPRESSED:
                    raise DataImportError(f"{label} 解压后体积超过 200 MB 上限，请拆分后导入。")
    except zipfile.BadZipFile as exc:
        raise DataImportError(f"{label} 文件结构损坏，无法读取，请重新另存后再试。") from exc
    finally:
        rewind(source)


_check_xlsx_zip = _check_ooxml_zip


def excel_sheets(source):
    _check_xlsx_zip(source)
    rewind(source)
    try:
        with pd.ExcelFile(source) as book:
            if not book.sheet_names:
                raise DataImportError("工作簿没有可用的工作表。")
            return book.sheet_names
    finally:
        rewind(source)


def _excel_text(value):
    # Excel 解析器在 converter 之后仍匹配 NA、NULL 等，给非空原值加可逆前缀。
    return pd.NA if pd.isna(value) or value == "" else "_" + str(value)


def read_excel(source, sheet_name=None, usecols=None, nrows=None, *, text_columns=None):
    _check_xlsx_zip(source)
    rewind(source)
    try:
        with pd.ExcelFile(source) as book:
            if not book.sheet_names:
                raise DataImportError("工作簿没有可用的工作表。")
            if sheet_name is None:
                sheet_name = book.sheet_names[0]
            header = book.parse(sheet_name, header=None, nrows=1, keep_default_na=False, dtype=object)
            if not header.empty:
                check_header(header.iloc[0])
            requested = _text_names(text_columns)
            converters = {}
            if requested:
                # 按实际表头映射数字列名，先验证选列，避免 pandas 把未选的整数键当作位置。
                columns = book.parse(sheet_name, usecols=usecols, nrows=1).columns
                converters = {c: _excel_text for c in columns if str(c) in requested}
                if len(converters) != len(requested):
                    raise DataImportError("按文本保留的列不在导入范围内，请重新选择。")
            # 空白尾表头会被 Excel 引擎裁掉，读首条记录才能看见这一列。
            df = book.parse(sheet_name, usecols=usecols, nrows=1 if nrows == 0 else nrows,
                            converters=converters or None)
            if nrows == 0:
                df = df.head(0)
            meta = {
                "source_type": "excel", "encoding": None, "sheet_name": sheet_name,
                "row_count": len(df), "col_count": len(df.columns),
            }
            if (not header.empty and any(not str(c).strip() for c in header.iloc[0])) or len(df.columns) > header.shape[1]:
                meta["warnings"] = ["部分列没有表头，已使用自动列名。请核对变量对应关系。"]
            if converters:
                df.columns = df.columns.map(str)
                names = [col for col in df if col in requested]
                for col in names:
                    df[col] = df[col].astype("string").str.slice(1)
                df.attrs["text_columns"] = meta["text_columns"] = names
            return df, meta
    finally:
        rewind(source)
