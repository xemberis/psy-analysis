"""jsPsych 数组及逐行试次解析，主上传页和实验工具共用同一组校验。"""

import json
import math
from io import BytesIO
from itertools import chain, repeat

import pandas as pd

from src.data.tabular import DataImportError, _text_stream, rewind


SUBJECT_COLUMN_ALIASES = ("subject", "subject_id", "PROLIFIC_PID", "worker_id", "participant")
PARTICIPANT_COLUMNS = frozenset({"participant_id", *SUBJECT_COLUMN_ALIASES})
NESTED_PARTICIPANT_COLUMNS = frozenset(f"data_{name}" for name in PARTICIPANT_COLUMNS)


def _identifier_values(values, as_text):
    types = {type(value) for value in values if value is not None}
    if as_text and types not in ({float}, {bool}):
        return pd.array(values, dtype="string")
    if types == {int}:
        # 先构造对象数组，避免 pandas 把整数和缺失混合推断为浮点。
        exact = pd.array(values, dtype=object)
        for dtype in ("Int64", "UInt64"):
            try:
                return pd.array(exact, dtype=dtype)
            except OverflowError:
                continue
        return exact
    if int in types and float in types:
        return pd.array(values, dtype=object)
    return values


class RecordColumns:
    """按字段累计值，只在下次遇到同一字段或结束时补齐缺行。"""

    def __init__(self):
        self.columns = {}
        self.count = 0

    def append(self, row):
        for key, value in row.items():
            col = self.columns.setdefault(key, [])
            if len(col) < self.count:
                col.extend(repeat(None, self.count - len(col)))
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            col.append(value)
        self.count += 1

    def frame(self, index=None, *, identifier_columns=(), text_identifiers=False):
        for col in self.columns.values():
            col.extend(repeat(None, self.count - len(col)))
        columns = self.columns
        if identifier_columns:
            columns = {
                name: _identifier_values(values, text_identifiers)
                if name.strip() in identifier_columns else values
                for name, values in columns.items()
            }
        return pd.DataFrame(columns, index=range(self.count) if index is None else index)


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DataImportError("同一对象内的字段重复")
    return result


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise DataImportError("含非有限数值")
    return number


DECODER = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_finite_float,
                           parse_float=_finite_float)


def _lines(stream):
    try:
        for n, line in enumerate(stream, 1):
            # 仅以 CR、LF 或 CRLF 分行。U+2028、U+2029 和 U+0085 可出现在回答中。
            yield n, line.lstrip("\ufeff") if n == 1 else line
    except UnicodeDecodeError as exc:
        buffer = getattr(stream, "buffer", None)
        offset = buffer.tell() - len(exc.object) if buffer is not None else 0
        raise DataImportError(f"jsPsych 文件在第 {offset + exc.start + 1} 字节附近解码失败，请检查导出编码。") from exc


def _parse(stream, *, text_identifiers):
    lines = _lines(stream)
    first = next(((n, line) for n, line in lines if line.strip()), None)
    if first is None:
        raise DataImportError("jsPsych JSON 文件为空。")
    data = RecordColumns()
    problems = {}
    examples = []
    if first[1].lstrip().startswith("["):
        fmt = "json_array"
        text = "".join(chain([first[1]], (line for _, line in lines)))
        try:
            trials = DECODER.decode(text)
        except json.JSONDecodeError as exc:
            line = first[0] + exc.lineno - 1
            raise DataImportError(f"jsPsych JSON 数组解析失败，请检查第 {line} 行第 {exc.colno} 列。") from exc
        except DataImportError as exc:
            raise DataImportError(f"jsPsych JSON 数组解析失败，{exc}。") from exc
        except (ValueError, RecursionError) as exc:
            raise DataImportError("jsPsych JSON 数组解析失败，请检查嵌套层级或数字长度。") from exc
        for index, row in enumerate(trials, 1):
            if not isinstance(row, dict):
                raise DataImportError(f"jsPsych 数组第 {index} 项不是对象，请检查导出的试次格式。")
            data.append(row)
        del text, trials
    else:
        fmt = "jsonl"
        for n, line in chain([first], lines):
            if not line.strip():
                continue
            try:
                row = DECODER.decode(line)
                if isinstance(row, dict):
                    data.append(row)
                    continue
                reason = "非对象"
            except DataImportError as exc:
                reason = str(exc)
            except (ValueError, RecursionError):
                reason = "格式错误"
            problems[reason] = problems.get(reason, 0) + 1
            if len(examples) < 8:
                examples.append(n)
    skipped = sum(problems.values())
    warnings = []
    if problems:
        positions = "、".join(map(str, examples)) + (" 等" if skipped > len(examples) else "")
        detail = "、".join(f"{reason} {count} 行" for reason, count in problems.items())
        warnings.append(
            f"JSONL 已跳过 {skipped} 行无效试次（行号 {positions}），保留 {data.count} 行。"
            f"{detail}。请核对原文件后再分析。"
        )
    if not data.count:
        raise DataImportError("未能从 jsPsych JSON 文件解析到任何试次数据。" + "".join(warnings))
    frame = data.frame(identifier_columns=PARTICIPANT_COLUMNS, text_identifiers=text_identifiers)
    return frame, {
        "format": fmt, "n_trials": data.count, "skipped_rows": skipped,
        "skipped_row_examples": examples, "skipped_reasons": problems, "warnings": warnings,
    }


def read_trial_frame(source, *, encoding="utf-8", text_identifiers=False):
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)
    try:
        with _text_stream(source, encoding) as text:
            return _parse(text, text_identifiers=text_identifiers)
    finally:
        rewind(source)
