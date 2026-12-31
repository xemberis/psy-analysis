"""Local data preparation. Every change produces a new frame and audit record."""

from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.trial_records import NESTED_PARTICIPANT_COLUMNS, PARTICIPANT_COLUMNS


_PREVIEW_IDENTIFIER_COLUMNS = PARTICIPANT_COLUMNS | NESTED_PARTICIPANT_COLUMNS
_JS_MAX_SAFE_INTEGER = 2**53 - 1


def _names(frame, columns):
    if (
        not isinstance(columns, list)
        or any(not isinstance(c, str) for c in columns)
        or len(set(columns)) != len(columns)
        or any(c not in frame for c in columns)
    ):
        raise ValueError("列名重复或不存在，请重新核对变量。")
    return columns


def _number(value, label):
    try:
        n = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}应为有限数字。") from exc
    if not math.isfinite(n):
        raise ValueError(f"{label}应为有限数字。")
    return n


def _cell(value: Any):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (list, tuple, dict)):
        import json

        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (ValueError, TypeError):
        pass
    return str(value)


def _preview_cell(value, identifier):
    value = _cell(value)
    if identifier and type(value) is int and abs(value) > _JS_MAX_SAFE_INTEGER:
        return str(value)
    return value


def parse_upload(payload: bytes, filename: str, options: dict | None = None):
    from src.data.loader import load_data

    options = options or {}
    if not payload or len(payload) > 50 * 1024 * 1024:
        raise ValueError("文件为空或超过 50 MB，请检查文件或拆分数据。")
    suffix = Path(filename).suffix.lower()
    allowed = {
        ".csv",
        ".tsv",
        ".xlsx",
        ".xls",
        ".sav",
        ".json",
        ".jsonl",
        ".docx",
        ".md",
        ".markdown",
    }
    if suffix not in allowed:
        raise ValueError(
            "请选择 CSV、Excel、SPSS、jsPsych、Word 或 Markdown 表格文件。"
        )
    source = io.BytesIO(payload)
    source.name = "upload" + suffix
    if options.get("jspsych_standard") is True:
        from .experiment.external_import import parse_external_jspsych

        df, meta = parse_external_jspsych(payload, filename, text_columns=options.get("text_columns"))
        if options.get("columns"):
            df = df[_names(df, options["columns"])].copy()
    elif suffix == ".sav":
        if options.get("text_columns"):
            raise ValueError(
                "SPSS 文件请在原软件中保留编号类型，按文本导入列仅支持 CSV 和 Excel。"
            )
        with tempfile.TemporaryDirectory(prefix="psy-import-") as folder:
            path = Path(folder) / "upload.sav"
            path.write_bytes(payload)
            df, meta = load_data(str(path))
            if options.get("columns"):
                df = df[_names(df, options["columns"])].copy()
    else:
        df, meta = load_data(
            source,
            sheet_name=options.get("sheet_name"),
            usecols=options.get("columns"),
            text_columns=options.get("text_columns"),
        )
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("没有可导入的数据行。当前数据保持不变。")
    df = df.copy(deep=True)
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any() or any(not c.strip() for c in df.columns):
        raise ValueError("表头为空或重复，请修正后重新导入。")
    expected = options.get("expected_columns")
    if expected is not None and (
        not isinstance(expected, list)
        or not all(isinstance(c, str) for c in expected)
        or len(expected) != len(set(expected))
        or set(expected) != set(df.columns)
    ):
        raise ValueError("文件字段与保存的导入映射不一致，请取消复用并重新核对列名。")
    from .table_download import safe_filename

    meta = {
        **meta,
        "filename": safe_filename(filename, "data.csv"),
        "row_count": len(df),
        "col_count": len(df.columns),
        "source_columns": list(df.columns),
    }
    if suffix in {".xlsx", ".xls"}:
        source.seek(0)
        from src.data.loader import preview_sheets

        meta["sheets"] = preview_sheets(source)
    if options.get("rename"):
        df, change = transform(df, {"rename": options["rename"]})
        meta["mapping"] = change["mapping"]
    return df, meta


def preview(df: pd.DataFrame, *, offset: int = 0, limit: int = 50):
    offset, limit = max(0, int(offset)), max(1, min(200, int(limit)))
    profile = []
    identifiers = [str(c).strip() in _PREVIEW_IDENTIFIER_COLUMNS for c in df.columns]
    missing_cells = 0
    for c, identifier in zip(df.columns, identifiers, strict=True):
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        fast_unique = (
            numeric
            or isinstance(s.dtype, pd.StringDtype)
            or pd.api.types.is_bool_dtype(s)
            or (
                isinstance(s.dtype, pd.CategoricalDtype)
                and (
                    isinstance(s.cat.categories.dtype, pd.StringDtype)
                    or pd.api.types.is_integer_dtype(s.cat.categories.dtype)
                    or pd.api.types.is_bool_dtype(s.cat.categories.dtype)
                )
            )
        )
        unique = (
            s.nunique(dropna=True) if fast_unique else s.map(_cell).nunique(dropna=True)
        )
        missing = int(s.isna().sum())
        missing_cells += missing
        row = {
            "name": str(c),
            "dtype": str(s.dtype),
            "kind": "number" if numeric else "text",
            "missing": missing,
            "unique": int(unique),
        }
        if identifier:
            row["identifier"] = True
        if numeric:
            vals = (
                s
                if pd.api.types.is_integer_dtype(s)
                else pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            )
            row.update(
                min=_preview_cell(vals.min(), identifier),
                max=_preview_cell(vals.max(), identifier),
                mean=_cell(vals.mean()),
            )
        profile.append(row)
    notices = []
    if "collection_status" in df:
        incomplete = int(df["collection_status"].ne("completed").sum())
        if incomplete:
            notices.append(
                f"包含 {incomplete} 条未完成或中断采集记录。分析前请核对，或按 collection_status = completed 筛选。"
            )
    return {
        "columns": [str(c) for c in df.columns],
        "rows": [
            [_preview_cell(v, identifier) for v, identifier in zip(row, identifiers, strict=True)]
            for row in df.iloc[offset : offset + limit].itertuples(
                index=False, name=None
            )
        ],
        "total": len(df),
        "offset": offset,
        "limit": limit,
        "profile": profile,
        "missing_cells": missing_cells,
        "warnings": notices,
    }


def _retain(work, mask, label, audit, exclusions):
    # Indices refer to the input version until aggregation, never spreadsheet lines.
    keep = mask.fillna(False)
    kept = work.loc[keep].copy()
    count = len(work) - len(kept)
    if exclusions is not None and count:
        exclusions.append((label, work.index[~keep] + 1))
    audit.append({"step": label, "excluded": count, "remaining": len(kept)})
    return kept


def _scored_columns(rules):
    columns = {
        rule["column"] for rule in rules.get("reverse", [])
        if isinstance(rule.get("column"), str)
    }
    for scale in rules.get("scales", []):
        items = scale.get("items")
        if isinstance(items, list):
            columns.update(item for item in items if isinstance(item, str))
    return columns


def transform(
    df: pd.DataFrame, rules: dict | None, *, exclusions=None, review=None,
    scoring_missing_as_empty: bool = True,
):
    if not isinstance(rules, dict):
        raise ValueError("处理规则应为对象。")  # noqa: TRY004 -- HTTP input errors use ValueError.
    unknown = set(rules) - {
        "rename",
        "missing_values",
        "reverse",
        "scales",
        "filters",
        "trials",
        "trial_metrics",
        "questionnaire",
        "dictionary",
        "compute",
        "recode",
        "pivot",
    }
    if unknown:
        raise ValueError("未知处理规则：" + "、".join(sorted(unknown)))
    for key in (
        "missing_values",
        "trials",
        "trial_metrics",
        "questionnaire",
        "dictionary",
        "pivot",
    ):
        if key in rules and not isinstance(rules[key], dict):
            raise ValueError(f"{key} 应为规则对象。")
    for key in ("reverse", "scales", "filters", "compute", "recode"):
        if key in rules and (
            not isinstance(rules[key], list)
            or any(not isinstance(r, dict) for r in rules[key])
        ):
            raise ValueError(f"{key} 应为规则列表。")
    work = df.copy(deep=True).reset_index(drop=True)
    original_n = len(work)
    audit, warnings, generated, reversals = [], [], [], []
    mapping = rules.get("rename", {})
    if not isinstance(mapping, dict) or any(k not in work for k in mapping):
        raise ValueError("字段映射包含不存在的列。")
    if any(not isinstance(v, str) or not v.strip() for v in mapping.values()):
        raise ValueError("新列名不能为空。")
    work = work.rename(columns=mapping)
    if work.columns.duplicated().any():
        raise ValueError("字段映射产生重复列名。")
    for c, markers in rules.get("missing_values", {}).items():
        _names(work, [c])
        if not isinstance(markers, list):
            raise ValueError("缺失编码应为列表。")  # noqa: TRY004 -- HTTP input errors use ValueError.
        mask = work[c].isin(markers)
        work.loc[mask, c] = np.nan
        audit.append(
            {
                "step": f"{c} 缺失编码",
                "affected": int(mask.sum()),
                "remaining": len(work),
            }
        )

    def retain(mask, label):
        nonlocal work
        work = _retain(work, mask, label, audit, exclusions)

    for rule in rules.get("filters", []):
        c, op, v = rule.get("column"), rule.get("op"), rule.get("value")
        _names(work, [c])
        s = work[c]
        if op in {"gte", "lte"}:
            s, v = pd.to_numeric(s, errors="coerce"), _number(v, "筛选阈值")
            mask = s.ge(v) if op == "gte" else s.le(v)
        elif op == "eq":
            mask = s.eq(v)
        elif op == "ne":
            mask = s.ne(v) & s.notna()
        elif op in {"in", "notin"}:
            if not isinstance(v, list):
                raise ValueError("筛选选项应为列表。")
            mask = s.isin(v) if op == "in" else ~s.isin(v) & s.notna()
        elif op == "notna":
            mask = s.notna()
        else:
            raise ValueError("不支持的筛选方式。")
        retain(mask, f"{c} · {op}")

    id_check = None
    scored_missing = False
    questionnaire = rules.get("questionnaire") or {}
    if questionnaire:
        from src.questionnaire.import_cleaning import (
            compute_longstring,
            parse_duration_series,
        )

        if questionnaire.get("completed_only"):
            completed_column = questionnaire.get(
                "completed_column", "collection_status"
            )
            _names(work, [completed_column])
            retain(
                work[completed_column].eq(
                    questionnaire.get("completed_value", "completed")
                ),
                "仅已完成的采集记录",
            )
        attention = questionnaire.get("attention", [])
        if not isinstance(attention, list) or any(
            not isinstance(a, dict) for a in attention
        ):
            raise ValueError("注意力检查应为题目与预期值的列表。")
        for check in attention:
            column = check.get("column")
            _names(work, [column])
            expected = check.get("expected")
            if not isinstance(expected, (str, int, float, bool)) or (
                isinstance(expected, float) and not np.isfinite(expected)
            ):
                raise ValueError("注意力检查的预期答案应为有限标量。")
            retain(work[column].eq(expected), f"注意力检查 {column}")
        duration = questionnaire.get("duration")
        if duration:
            _names(work, [duration])
            threshold = _number(questionnaire.get("min_seconds", 0), "最短时长")
            if threshold < 0:
                raise ValueError("最短时长不能为负。")
            duration_unit = questionnaire.get(
                "duration_unit", "ms" if duration.endswith("_ms") else "s"
            )
            if duration_unit not in {"ms", "s"}:
                raise ValueError("作答时长单位应为 ms 或 s。")
            seconds = (
                pd.to_numeric(work[duration], errors="coerce") / 1000
                if duration_unit == "ms"
                else parse_duration_series(work[duration])
            )
            unusable = int((work[duration].notna() & seconds.isna()).sum())
            if unusable:
                warnings.append(
                    f"{duration} 有 {unusable} 个无法按所选单位解析的时长，未纳入有效样本。"
                )
            retain(
                seconds.ge(threshold) & np.isfinite(seconds),
                f"作答时长 ≥ {threshold:g} 秒（源单位 {duration_unit}）",
            )
        items = questionnaire.get("items") or []
        maximum = questionnaire.get("max_missing")
        if maximum is not None:
            _names(work, items)
            if not items or type(maximum) is not int or not 0 <= maximum <= len(items):
                raise ValueError(
                    "请选题，并填写不超过所选题数的非负整数作为允许缺失题数。"
                )
            missing = work[items].isna()
            if questionnaire.get("blank_answers_as_missing") is True:
                for column in items:
                    values = work[column]
                    if pd.api.types.infer_dtype(values, skipna=True) == "string":
                        missing[column] |= values.str.strip().eq("").fillna(False)
            if scoring_missing_as_empty:
                scored = _scored_columns(rules).intersection(items)
                scored_missing = bool(scored)
                for column in scored:
                    # Match scoring without changing raw answers or screening labels.
                    missing[column] |= pd.to_numeric(work[column], errors="coerce").isna()
            retain(missing.sum(axis=1).le(maximum), f"所选 {len(items)} 题中缺失 ≤ {maximum} 题")
        if questionnaire.get("max_longstring"):
            _names(work, items)
            raw_length = questionnaire["max_longstring"]
            if isinstance(raw_length, bool) or not isinstance(raw_length, int):
                raise ValueError("连续同值题数应为整数。")
            length = raw_length
            if not items or length < 1:
                raise ValueError("请指定规律作答题目和正整数阈值。")
            retain(
                compute_longstring(work, items).le(length), f"连续同值题数 ≤ {length}"
            )
        id_column = questionnaire.get("id_column")
        policy = questionnaire.get("duplicate_policy", "review")
        if policy not in ("review", "first", "last") or (
            not id_column and policy != "review"
        ):
            raise ValueError("请指定编号列并确认重复编号的处理方式。")
        if id_column is not None:
            _names(work, [id_column])
            ids = work[id_column].astype("string").str.strip()
            blank = ids.isna() | ids.eq("")
            repeated = ~blank & ids.duplicated(keep=False)
            if review is not None and repeated.any():
                review["duplicate_rows"] = (work.index[repeated][:50] + 1).tolist()
            id_check = dict(
                groups=int(ids[repeated].nunique()),
                rows=int(repeated.sum()),
                blank=int(blank.sum()),
            )
            if id_check["blank"]:
                warnings.append(
                    f"{id_check['blank']} 条记录没有编号，已分别保留，未合并。"
                )
            if policy == "review":
                if id_check["groups"]:
                    warnings.append(
                        "发现重复编号，当前仅提示，未据此排除。追踪研究和多次测量可能有意使用相同编号。"
                    )
            else:
                position = "首条" if policy == "first" else "末条"
                retain(
                    blank | ~ids.duplicated(keep=policy),
                    f"重复编号仅保留{position}合格记录",
                )

    retained_trials = None
    trial = rules.get("trials") or {}
    if trial:
        work = _trials(work, trial, audit, warnings, exclusions)
        retained_trials = int(audit[-1]["remaining"])
        if trial.get("aggregate"):
            keys = [trial["subject"]] + (
                [trial["condition"]] if trial.get("condition") else []
            )
            work = (
                work.groupby(keys, observed=True, dropna=False)[trial["rt"]]
                .agg(Mean_RT="mean", Median_RT="median", Trial_N="count")
                .reset_index()
            )
            audit.append(
                {
                    "step": "被试×条件汇总",
                    "retained_trials": retained_trials,
                    "remaining": len(work),
                }
            )

    trial_metrics = rules.get("trial_metrics") or {}
    trial_metrics_summary = None
    if trial_metrics:
        work, trial_metrics_summary = _trial_metrics(
            work, trial_metrics, audit, warnings, exclusions
        )
        retained_trials = int(trial_metrics_summary["formal_trials_total"])

    for rule in rules.get("reverse", []):
        c = rule.get("column")
        _names(work, [c])
        low, high = (
            _number(rule.get("min"), "量尺最小值"),
            _number(rule.get("max"), "量尺最大值"),
        )
        if low >= high:
            raise ValueError("量尺最大值必须大于最小值。")
        s = pd.to_numeric(work[c], errors="coerce")
        bad = s.notna() & (~s.between(low, high) | ~np.isfinite(s))
        if bad.any():
            raise ValueError(f"{c} 有 {int(bad.sum())} 个越界值，请先定义缺失编码。")
        coerced = int((work[c].notna() & s.isna()).sum())
        if coerced:
            warnings.append(f"{c} 有 {coerced} 个非数值答案已记为缺失。")
        work[c] = low + high - s
        reversals.append({"column": c, "min": low, "max": high})
    for scale in rules.get("scales", []):
        _scale(work, scale, generated, warnings)
    for spec in rules.get("compute", []):
        _compute(work, spec, audit, warnings)
    for spec in rules.get("recode", []):
        _recode(work, spec, audit)
    before_shape = len(work)
    pivot = rules.get("pivot") or {}
    if pivot:
        work = _pivot(work, pivot, audit, warnings)
    retained = retained_trials if (trial or trial_metrics) else before_shape
    summary = {
        "original_n": original_n,
        "retained_n": retained,
        "output_n": len(work),
        "excluded_n": original_n - retained,
        "missing_cells": int(work.isna().sum().sum()),
        "steps": audit,
        "warnings": warnings,
        "mapping": mapping,
        "scales": generated,
        "reverse": reversals,
        "dictionary": rules.get("dictionary", {}),
    }
    if id_check is not None:
        summary["id_check"] = id_check
    if scored_missing:
        summary["scoring_missing_as_empty"] = True
    if trial:
        summary["unit"] = trial.get("unit", "ms")
    if trial_metrics_summary is not None:
        summary["unit"] = trial_metrics.get("unit", "ms")
        summary["trial_metrics_summary"] = trial_metrics_summary
    if pivot:
        summary["pivot"] = pivot
        summary["paired_columns"] = [c for c in work if c != pivot.get("subject")]
    _validate_dictionary(work, summary["dictionary"])
    return work.reset_index(drop=True), summary


def _new_column(work, name):
    if not isinstance(name, str) or not name.strip() or len(name) > 200:
        raise ValueError("请填写不超过 200 字的新列名。")
    name = name.strip()
    if name in work:
        raise ValueError(f"列 {name} 已存在，请使用新列名保留来源。")
    return name


def _compute(work, spec, audit, warnings):
    if set(spec) - {"name", "op", "columns", "constant", "min", "max", "min_answered"}:
        raise ValueError("计算列只接受预设运算及其声明式参数。")
    name = _new_column(work, spec.get("name"))
    columns = _names(work, spec.get("columns", []))
    if not columns or len(columns) > 1000:
        raise ValueError("计算列需要 1 到 1000 个来源变量。")
    op = spec.get("op")
    if not isinstance(op, str):
        raise ValueError("计算方式应为已提供的运算名称。")  # noqa: TRY004 -- HTTP input errors use ValueError.
    one = {"center", "zscore", "log1p", "reverse", "add_constant", "multiply_constant"}
    if op in one and len(columns) != 1:
        raise ValueError("所选变换需要恰好一个来源变量。")
    if op in {"difference", "ratio"} and len(columns) != 2:
        raise ValueError("差值或比值需要按顺序选择两个来源变量。")
    if op not in one | {"mean", "sum", "product", "difference", "ratio"}:
        raise ValueError("未知计算方式，仅允许声明式的预设运算。")
    values = work[columns].apply(pd.to_numeric, errors="coerce")
    if (values.notna() & ~np.isfinite(values)).any().any():
        raise ValueError("来源变量包含无穷值，请先处理。")
    nonnumeric = int((work[columns].notna() & values.isna()).sum().sum())
    if nonnumeric:
        warnings.append(
            f"{name} 的来源有 {nonnumeric} 个非数值单元格，计算时记为缺失。"
        )
    first = values.iloc[:, 0]
    if op in {"mean", "sum", "product"}:
        minimum = spec.get("min_answered", len(columns))
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, int)
            or not 1 <= minimum <= len(columns)
        ):
            raise ValueError("计算合成列的最低有效个数应为合法整数。")
        result = {
            "mean": lambda: values.mean(axis=1),
            "sum": lambda: values.sum(axis=1, min_count=1),
            "product": lambda: values.prod(axis=1, min_count=1),
        }[op]()
        result = result.where(values.notna().sum(axis=1) >= minimum)
    elif op == "center":
        if not first.notna().any():
            raise ValueError("来源变量没有有效数值。")
        result = first - first.mean()
    elif op == "zscore":
        sd = first.std(ddof=1)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("来源变量标准差为零或有效样本不足，无法标准化。")
        result = (first - first.mean()) / sd
    elif op == "log1p":
        if (first.dropna() <= -1).any():
            raise ValueError("ln(x + 1) 要求所有有效值大于 -1。")
        result = np.log1p(first)
    elif op == "reverse":
        low, high = (
            _number(spec.get("min"), "量尺下限"),
            _number(spec.get("max"), "量尺上限"),
        )
        if low >= high or (first.notna() & ~first.between(low, high)).any():
            raise ValueError("量尺范围无效或来源值越界。")
        result = low + high - first
    elif op in {"add_constant", "multiply_constant"}:
        n = _number(spec.get("constant"), "常数")
        result = first + n if op == "add_constant" else first * n
    elif op == "difference":
        result = first - values.iloc[:, 1]
    else:
        denominator = values.iloc[:, 1]
        zeros = int(denominator.eq(0).sum())
        if zeros:
            warnings.append(f"{name} 有 {zeros} 行分母为零，结果记为缺失。")
        result = first / denominator.where(denominator.ne(0))
    if (result.notna() & ~np.isfinite(result)).any():
        raise ValueError("计算溢出，请调整数据或变换方式。")
    work[name] = result
    audit.append(
        {
            "step": f"计算列 {name} · {op}",
            "affected": int(result.notna().sum()),
            "remaining": len(work),
        }
    )


def _recode(work, spec, audit):
    if set(spec) - {"column", "name", "mapping", "otherwise"}:
        raise ValueError("重编码只接受来源列、新列名、值映射和未匹配值策略。")
    column = spec.get("column")
    _names(work, [column])
    name = _new_column(work, spec.get("name"))
    mapping = spec.get("mapping")
    if not isinstance(mapping, list) or not mapping or len(mapping) > 1000:
        raise ValueError("重编码需提供 1 到 1000 条原值→新值映射。")
    otherwise = spec.get("otherwise", "keep")
    if not isinstance(otherwise, str) or otherwise not in {"keep", "missing"}:
        raise ValueError("未匹配值只可选择保留或记为缺失。")
    source = work[column]
    output = (
        source.astype(object).copy()
        if otherwise == "keep"
        else pd.Series(None, index=work.index, dtype=object)
    )
    used, count = [], 0
    for entry in mapping:
        if not isinstance(entry, dict) or set(entry) != {"from", "to"}:
            raise ValueError("每条映射需且仅需 from 与 to。")
        old, new = entry["from"], entry["to"]
        if any(
            isinstance(x, (list, dict))
            or (isinstance(x, float) and not math.isfinite(x))
            for x in (old, new)
        ):
            raise ValueError("映射值只能是有限标量或空值。")
        if any(old == x for x in used):
            raise ValueError("同一来源值不能重复映射。")
        used.append(old)
        mask = source.isna() if old is None else source.eq(old).fillna(False)
        count += int(mask.sum())
        output.loc[mask] = new
    work[name] = output.infer_objects()
    audit.append(
        {"step": f"重编码 {column} → {name}", "affected": count, "remaining": len(work)}
    )


def _pivot(work, spec, audit, warnings):
    from src.analysis.response_times import observed_key

    if set(spec) - {"subject", "condition", "value", "aggregation"}:
        raise ValueError("长转宽只接受被试、条件、数值和汇总方式。")
    subject, condition, value = (
        spec.get("subject"),
        spec.get("condition"),
        spec.get("value"),
    )
    _names(work, [subject, condition, value])
    if not observed_key(work[subject]).all() or not observed_key(work[condition]).all():
        raise ValueError("长转宽需要非缺失的被试编号与条件。")
    method = spec.get("aggregation", "mean")
    if not isinstance(method, str) or method not in {
        "mean",
        "median",
        "first",
        "error",
    }:
        raise ValueError("重复试次仅可均值、中位数、首值或报错。")
    series = pd.to_numeric(work[value], errors="coerce")
    if (work[value].notna() & series.isna()).any() or (
        series.notna() & ~np.isfinite(series)
    ).any():
        raise ValueError("长转宽的目标列包含非数值或无穷值，请先编码。")
    keys = [subject, condition]
    source = work.assign(**{value: series})
    if method == "first":
        # 直接选首行，避免 pandas 的 first 聚合跳过首行空值。
        source = source.drop_duplicates(keys, keep="first")
    if method in {"first", "error"}:
        if method == "error" and source.duplicated(keys).any():
            raise ValueError("同一被试与条件有多条记录，请选择明确的汇总方式。")
        shaped = source.pivot(index=subject, columns=condition, values=value)
    else:
        shaped = source.pivot_table(
            index=subject, columns=condition, values=value, aggfunc=method,
            sort=False, dropna=False, observed=True,
        )
    levels = list(work[condition].drop_duplicates())
    shaped = shaped.reindex(index=list(work[subject].drop_duplicates()), columns=levels)
    labels = [str(c) for c in shaped.columns]
    if subject in labels or len(set(labels)) != len(labels):
        raise ValueError("条件值转换为列名后产生冲突，请先重编码条件。")
    shaped.columns = labels
    incomplete = int(shaped.isna().any(axis=1).sum())
    if incomplete:
        warnings.append(
            f"{incomplete} 名被试未在每个条件下都有有效值。配对检验仅采用两个条件均有效的被试。"
        )
    audit.append(
        {
            "step": f"长表转宽表 · {method}",
            "affected": len(work),
            "remaining": len(shaped),
            "incomplete_subjects": incomplete,
        }
    )
    return shaped.reset_index()


def _validate_dictionary(work, dictionary):
    _names(work, list(dictionary))
    for c, entry in dictionary.items():
        if not isinstance(entry, dict):
            raise ValueError("变量字典的每列属性应为对象。")  # noqa: TRY004 -- HTTP input errors use ValueError.
        if "min" in entry or "max" in entry:
            low, high = (
                _number(entry.get("min"), "字典下限"),
                _number(entry.get("max"), "字典上限"),
            )
            if low >= high:
                raise ValueError(f"{c} 的字典范围无效。")


def _observed_response(frame):
    """Older local files used the deadline as RT even on correct inhibition."""
    if "response" not in frame:
        return None
    return frame["response"].notna() & frame["response"].astype("string").str.strip().ne("")


def _trials(work, trial, audit, warnings, exclusions=None):
    from src.analysis.response_times import (
        finite_times,
        flag_value,
        numeric_setting,
        observed_key,
        trial_flags,
        trim_trials,
    )

    subject, rt, condition = (
        trial.get("subject"),
        trial.get("rt"),
        trial.get("condition"),
    )
    _names(work, [subject, rt] + ([condition] if condition else []))

    def retain(mask, label):
        nonlocal work
        work = _retain(work, mask, label, audit, exclusions)

    def source(key, canonical):
        # Omitting a selector adopts a known offline column. Explicit null lets
        # a researcher keep these rows and is documented in the audit warnings.
        column = trial.get(key, canonical if canonical in work else None)
        if column:
            _names(work, [column])
        return column

    def flag(series):
        return trial_flags(series).astype("boolean")

    status = source("status", "collection_status")
    if status:
        retain(
            work[status].eq(trial.get("completed_value", "completed")),
            "仅已完成的采集记录",
        )
    else:
        warnings.append("未使用采集完成状态列，无法据此排除中断或未完成记录。")
    practice = source("practice", "practice")
    if practice:
        values = flag(work[practice])
        invalid = int(values.isna().sum())
        if invalid:
            warnings.append(f"练习标记有 {invalid} 条缺失或无法识别，未纳入正式试次。")
        retain(values.eq(False), "排除练习试次")
    elif not trial.get("phase"):
        warnings.append("未使用练习标记或阶段列，无法据此排除练习试次。")
    timeout = source("timed_out", "timed_out")
    if timeout:
        values = flag(work[timeout])
        invalid = int(values.isna().sum())
        if invalid:
            warnings.append(f"超时标记有 {invalid} 条缺失或无法识别，未纳入正式试次。")
        retain(values.eq(False), "排除超时试次")
    else:
        warnings.append("未使用超时标记列，仅按反应时范围筛选，无法识别范围内的超时。")
    phase, correct = trial.get("phase"), source("correct", "correct")
    if phase:
        _names(work, [phase])
        retain(work[phase].eq(trial.get("phase_value", "test")), "仅正式试次")
    if correct:
        expected = trial.get("correct_value", 1)
        target = flag_value(expected)
        if target is None:
            retain(work[correct].eq(expected), "仅正确试次")
        else:
            values = trial_flags(work[correct])
            invalid = int(values.isna().sum())
            if invalid:
                warnings.append(
                    f"正确性标记有 {invalid} 条缺失或无法识别，未纳入有效试次。"
                )
            retain(values.eq(target), "仅正确试次")
    else:
        warnings.append("未使用正确性列，无法据此排除错误反应。")
    lower, upper = (
        numeric_setting(trial.get("min_rt", 0), "反应时下限"),
        numeric_setting(trial.get("max_rt", 3000), "反应时上限"),
    )
    if lower >= upper:
        raise ValueError("反应时上限必须大于下限。")
    observed = _observed_response(work)
    if observed is not None:
        retain(observed, "反应时仅纳入有实际反应的试次")
    work[rt] = finite_times(work[rt])
    retain(
        work[rt].between(lower, upper) & np.isfinite(work[rt]),
        f"反应时范围 {lower:g}–{upper:g} {trial.get('unit', 'ms')}",
    )
    retain(observed_key(work[subject]), "被试编号不缺失")
    if condition:
        retain(observed_key(work[condition]), "所选条件不缺失")
    keys = [subject] + ([condition] if condition else [])
    trim = trial.get("trim", "none")
    if not isinstance(trim, str) or trim not in {"none", "sd", "mad"}:
        raise ValueError("极端值规则应为 none、sd 或 mad。")
    if trim != "none":
        threshold = numeric_setting(trial.get("threshold", 3), "截尾系数")
        mask = trim_trials(work, keys, rt, trim, threshold)
        retain(mask, f"被试×条件 {trim.upper()} 截尾 ({threshold:g})")
    return work


def _trial_metrics(work, spec, audit, warnings, exclusions=None):
    """Aggregate raw trial-level experiment data into multi-metric wide subject table.

    Computes accuracy/omission on all valid formal trials while computing RT metrics
    on correct, non-timeout, range-filtered (and optionally trimmed) formal trials.
    """
    from src.analysis.response_times import (
        finite_times,
        numeric_setting,
        observed_key,
        trial_flags,
        trim_trials,
    )

    subject = spec.get("subject")
    condition = spec.get("condition")
    rt = spec.get("rt")
    _names(work, [subject, rt] + ([condition] if condition else []))

    def opt_col(key, canonical):
        col = spec.get(key, canonical if canonical in work else None)
        if col:
            _names(work, [col])
        return col

    status_col = opt_col("status", "collection_status")
    practice_col = opt_col("practice", "practice")
    correct_col = opt_col("correct", "correct")
    timeout_col = opt_col("timed_out", "timed_out")
    blur_col = opt_col("blur", "visibility_hidden_count")

    # A receipt can span many trials and a person can have several receipts.
    identified = work.loc[observed_key(work[subject])]
    collected_n = int(identified[subject].nunique())
    complete_value = spec.get("completed_value", "completed")
    completed = identified[status_col].eq(complete_value) if status_col else None
    completed_n = int(identified.loc[completed, subject].nunique()) if status_col else collected_n
    receipt_counts = {}
    has_receipts = "receipt_id" in work and subject != "receipt_id"
    policy = spec.get("repeat_policy", "error")
    if policy not in ("error", "exclude", "pool"):
        raise ValueError("同号多份作答的处理方式无效。")
    if has_receipts:
        if not observed_key(identified["receipt_id"]).all():
            raise ValueError("存在缺失的作答编号，请先核对原始记录。")
        by_receipt = identified.groupby("receipt_id", sort=False)
        if (by_receipt[subject].nunique().gt(1).any()
                or (status_col and by_receipt[status_col].nunique(dropna=False).gt(1).any())):
            raise ValueError("同一作答编号对应多个被试或状态，请核对原始记录。")
        receipt_counts["collected_receipts"] = int(by_receipt.ngroups)
        if status_col:
            receipt_counts["interrupted_receipts"] = int(
                identified.loc[identified[status_col].eq("interrupted"), "receipt_id"].nunique()
            )

    def retain_global(mask, label):
        nonlocal work
        work = _retain(work, mask, label, audit, exclusions)

    completed_only = bool(spec.get("completed_only", True) and status_col)
    exclude_practice = bool(spec.get("exclude_practice", True) and practice_col)
    correct_only = bool(spec.get("require_correct_for_rt", True) and correct_col)
    if completed_only:
        retain_global(
            work[status_col].eq(spec.get("completed_value", "completed")),
            "仅已完成作答",
        )
    if exclude_practice:
        retain_global(
            trial_flags(work[practice_col]).astype("boolean").eq(False),
            "排除练习试次",
        )
    excluded_study = "phase" in work.columns and bool(work["phase"].eq("study").any())
    if excluded_study:
        retain_global(work["phase"].ne("study"), "排除学习阶段试次")
    retain_global(observed_key(work[subject]), "被试编号不缺失")
    if condition:
        retain_global(observed_key(work[condition]), "实验条件不缺失")

    repeated_n = 0
    if has_receipts:
        counts = work.groupby(subject, sort=False)["receipt_id"].nunique()
        repeated = counts.index[counts.gt(1)]
        repeated_n = len(repeated)
        if repeated_n and policy == "error":
            raise ValueError(
                f"{repeated_n} 个编号有多份可纳入作答，请在“同号多份作答”中选择排除这些编号或合并试次。"
            )
        if repeated_n and policy == "exclude":
            retain_global(~work[subject].isin(repeated), "排除同号多份作答的被试")
        if repeated_n and policy == "pool":
            warnings.append(f"{repeated_n} 个编号的多份作答已按试次合并，共用一个被试编号。")
    formal_work = work
    formal_total = len(formal_work)
    if formal_total == 0:
        raise ValueError("筛选后没有剩余正式试次，请调整纳入条件。")

    rt_work = formal_work.copy()
    rt_excluded_timeout = 0
    rt_excluded_incorrect = 0
    rt_excluded_range = 0
    rt_excluded_trimmed = 0

    def retain_rt(mask, label):
        nonlocal rt_work
        before = len(rt_work)
        rt_work = _retain(rt_work, mask, label, audit, exclusions)
        return before - len(rt_work)

    if timeout_col:
        rt_excluded_timeout = retain_rt(
            trial_flags(rt_work[timeout_col]).astype("boolean").eq(False),
            "RT分析排除超时试次",
        )
    if correct_only:
        rt_excluded_incorrect = retain_rt(
            trial_flags(rt_work[correct_col]).astype("boolean").eq(1),
            "RT分析排除错误试次",
        )

    observed = _observed_response(rt_work)
    rt_excluded_no_response = 0
    if observed is not None:
        rt_excluded_no_response = retain_rt(observed, "反应时仅纳入有实际反应的试次")

    lower = numeric_setting(spec.get("min_rt", 200), "反应时下限")
    upper = numeric_setting(spec.get("max_rt", 2000), "反应时上限")
    if lower >= upper:
        raise ValueError("反应时上限必须大于下限。")
    unit = str(spec.get("unit", "ms"))
    rt_work[rt] = finite_times(rt_work[rt])
    rt_excluded_range = retain_rt(
        rt_work[rt].between(lower, upper) & np.isfinite(rt_work[rt]),
        f"RT范围 {lower:g}–{upper:g} {unit}",
    )

    trim = str(spec.get("trim", "none"))
    if trim not in {"none", "sd", "mad"}:
        raise ValueError("极端值规则应为 none、sd 或 mad。")
    keys = [subject] + ([condition] if condition else [])
    if trim != "none" and len(rt_work):
        threshold = numeric_setting(spec.get("threshold", 3), "截尾系数")
        rt_excluded_trimmed = retain_rt(
            trim_trials(rt_work, keys, rt, trim, threshold),
            f"RT 被试×条件 {trim.upper()} 截尾 ({threshold:g})",
        )

    metrics = spec.get("metrics") or [
        "rt_mean",
        "rt_median",
        "accuracy",
        "omission_rate",
        "valid_trials",
        "blur_count",
    ]
    if not isinstance(metrics, list):
        raise ValueError("输出指标应为列表。")
    metric_set = set(metrics)

    subjects = list(formal_work[subject].drop_duplicates())
    out = pd.DataFrame({subject: subjects})

    if condition:
        conditions = list(formal_work[condition].drop_duplicates())
    else:
        conditions = [None]

    if correct_col:
        formal_correct = trial_flags(formal_work[correct_col]).eq(1).astype(float)
    else:
        formal_correct = None
    if timeout_col:
        formal_timeout = trial_flags(formal_work[timeout_col]).eq(1).astype(float)
    else:
        formal_timeout = None

    for cond in conditions:
        prefix = f"{cond}_" if cond is not None else ""
        f_sub = (
            formal_work.loc[formal_work[condition].eq(cond)]
            if cond is not None
            else formal_work
        )
        r_sub = (
            rt_work.loc[rt_work[condition].eq(cond)]
            if cond is not None
            else rt_work
        )
        if "rt_mean" in metric_set:
            s = r_sub.groupby(subject, sort=False)[rt].mean()
            out[f"{prefix}平均RT"] = out[subject].map(s).astype(float)
        if "rt_median" in metric_set:
            s = r_sub.groupby(subject, sort=False)[rt].median()
            out[f"{prefix}中位RT"] = out[subject].map(s).astype(float)
        if "accuracy" in metric_set and formal_correct is not None:
            s = (
                f_sub.assign(_ok=formal_correct.loc[f_sub.index])
                .groupby(subject, sort=False)["_ok"]
                .mean()
            )
            out[f"{prefix}正确率"] = out[subject].map(s).astype(float)
        if "omission_rate" in metric_set and formal_timeout is not None:
            s = (
                f_sub.assign(_to=formal_timeout.loc[f_sub.index])
                .groupby(subject, sort=False)["_to"]
                .mean()
            )
            out[f"{prefix}遗漏率"] = out[subject].map(s).astype(float)
        if "valid_trials" in metric_set:
            s = r_sub.groupby(subject, sort=False)[rt].count()
            out[f"{prefix}有效RT试次数"] = out[subject].map(s).fillna(0).astype(int)

    computed_differences = []
    for diff in spec.get("differences") or []:
        if not isinstance(diff, dict):
            raise ValueError("条件差值需要名称和两个指标列。")
        name = str(diff.get("name", "")).strip()
        left = str(diff.get("left", "")).strip()
        right = str(diff.get("right", "")).strip()
        if (not name or name in out.columns or left == right or subject in (left, right)
                or left not in out.columns or right not in out.columns):
            warnings.append(f"未生成条件差值「{name}」，请核对名称与两列指标是否存在且不同。")
            continue
        out[name] = out[left] - out[right]
        computed_differences.append({"name": name, "left": left, "right": right})

    if "valid_trials" in metric_set:
        total_by_s = formal_work.groupby(subject, sort=False).size()
        out["总有效试次数"] = out[subject].map(total_by_s).fillna(0).astype(int)
    if "blur_count" in metric_set and blur_col:
        blur_by_s = (
            pd.to_numeric(formal_work[blur_col], errors="coerce")
            .groupby(formal_work[subject], sort=False)
            .max()
        )
        out["切屏次数"] = out[subject].map(blur_by_s).fillna(0).astype(int)

    outcome_col = opt_col("outcome", "outcome")
    sdt_computed = False
    if "sdt" in metric_set and outcome_col:
        from scipy.stats import norm

        sdt_outcomes = {"hit", "miss", "false_alarm", "correct_rejection"}
        observed_outcomes = set(formal_work[outcome_col].dropna().astype(str).unique())
        paradigms = formal_work.get("paradigm")
        known_sdt = paradigms is not None and paradigms.isin(["go_nogo", "n_back", "recognition"]).any()
        if observed_outcomes & sdt_outcomes or known_sdt:
            outcomes = formal_work[outcome_col].astype(str)
            if known_sdt and timeout_col:
                # Older two-key receipts labelled target timeouts as misses.
                two_choice = paradigms.eq("recognition")
                if {"condition", "correct_response"} <= set(formal_work):
                    negative_key = (paradigms.eq("n_back") & formal_work["condition"].eq("非目标")
                                    & observed_key(formal_work["correct_response"]))
                    two_choice |= paradigms.eq("n_back") & negative_key.groupby(formal_work[subject]).transform("any")
                outcomes = outcomes.mask(two_choice & trial_flags(formal_work[timeout_col]).eq(1), "timeout")
            hits, misses, fas, crs, hit_rates, fa_rates, d_primes, cs = [], [], [], [], [], [], [], []
            unavailable = 0
            observed_keys = _observed_response(formal_work) if known_sdt else None
            for subj in subjects:
                mask = formal_work[subject].eq(subj)
                sub_o = outcomes.loc[mask]
                h = int((sub_o == "hit").sum())
                m = int((sub_o == "miss").sum())
                fa = int((sub_o == "false_alarm").sum())
                cr = int((sub_o == "correct_rejection").sum())
                # Hautus (1995) log-linear correction: (count + 0.5) / (N + 1)
                hr = (h + 0.5) / (h + m + 1.0) if h + m else np.nan
                far = (fa + 0.5) / (fa + cr + 1.0) if fa + cr else np.nan
                if not (h + m and fa + cr) or (observed_keys is not None and not observed_keys.loc[mask].any()):
                    unavailable += 1
                    dp = crit = np.nan
                else:
                    z_hit, z_fa = norm.ppf(hr), norm.ppf(far)
                    dp = float(z_hit - z_fa)
                    crit = float(-0.5 * (z_hit + z_fa))
                hits.append(h)
                misses.append(m)
                fas.append(fa)
                crs.append(cr)
                # Preserve full precision for downstream t tests and exports.
                hit_rates.append(hr)
                fa_rates.append(far)
                d_primes.append(dp)
                cs.append(crit)
            if unavailable:
                warnings.append(f"{unavailable} 名被试缺少目标或非目标有效判断，或全程未按键，d′ 与 c 留空。")
            sdt_computed = True
            out["击中数"] = hits
            out["漏报数"] = misses
            out["虚报数"] = fas
            out["正确拒绝数"] = crs
            out["击中率"] = hit_rates
            out["虚报率"] = fa_rates
            out["灵敏度_d_prime"] = d_primes
            out["判断标准_c"] = cs
            warnings.append(
                "逐被试信号检测指标（灵敏度 d' 与判断标准 c）已采用 Hautus (1995) 对数线性校正（+0.5/+1）以避免极端 0/1 比率。"
            )

    if "sdt" in metric_set and not sdt_computed:
        warnings.append("未生成信号检测指标，请核对结果列及击中、漏报、虚报和正确拒绝编码。")

    audit.append(
        {
            "step": "多指标试次汇总（RT 与正确率分规则）",
            "retained_trials": len(rt_work),
            "remaining": len(out),
        }
    )
    details = {
        "applied": {
            "completed_only": completed_only,
            "status_recorded": bool(status_col),
            "repeat_policy": policy,
            "exclude_practice": exclude_practice,
            "excluded_study": excluded_study,
            "require_correct_for_rt": correct_only,
            "exclude_timeouts": bool(timeout_col),
            "observed_response": observed is not None,
            "min_rt": lower, "max_rt": upper, "unit": unit,
            "metrics": sorted(({"sdt"} if sdt_computed else set())
                              | ({"accuracy"} if "accuracy" in metric_set and correct_col else set())
                              | ({"omission_rate"} if "omission_rate" in metric_set and timeout_col else set())),
            "differences": computed_differences,
        },
        "collected_participants": collected_n,
        "completed_participants": completed_n,
        "interrupted_participants": collected_n - completed_n,
        "included_participants": len(out),
        "repeated_participants": repeated_n,
        **receipt_counts,
        "formal_trials_total": formal_total,
        "rt_retained_trials": int(len(rt_work)),
        "rt_excluded_no_response": int(rt_excluded_no_response),
        "rt_excluded_timeout": int(rt_excluded_timeout),
        "rt_excluded_incorrect": int(rt_excluded_incorrect),
        "rt_excluded_range": int(rt_excluded_range),
        "rt_excluded_trimmed": int(rt_excluded_trimmed),
    }
    return out.reset_index(drop=True), details


def _scale(work, scale, generated, warnings):
    name = str(scale.get("name", "")).strip()
    items = _names(work, scale.get("items") or [])
    if not name or not items:
        raise ValueError("维度名称和题目不能为空。")
    if name in work:
        raise ValueError(f"结果列 {name} 已存在，请使用新名称保留原始列。")
    vals = work[items].apply(pd.to_numeric, errors="coerce")
    if (work[items].notna() & vals.isna()).any().any():
        warnings.append(f"{name} 的非数值答案已在计分版本中记为缺失。")
    low, high = scale.get("min"), scale.get("max")
    if low is not None or high is not None:
        low, high = _number(low, "量尺最小值"), _number(high, "量尺最大值")
        if low >= high:
            raise ValueError("量尺最大值必须大于最小值。")
        invalid = vals.notna() & (~vals.ge(low) | ~vals.le(high) | ~np.isfinite(vals))
        if invalid.any().any():
            raise ValueError(f"{name} 的题目有超出量尺范围的值。")
    elif (vals.notna() & ~np.isfinite(vals)).any().any():
        raise ValueError(f"{name} 的题目包含无穷值。")
    reverse_items = scale.get("reverse") or []
    if not isinstance(reverse_items, list) or any(
        not isinstance(c, str) for c in reverse_items
    ):
        raise ValueError("反向题应为列名列表。")
    if len(set(reverse_items)) != len(reverse_items):
        raise ValueError("反向题重复。")
    if reverse_items:
        if low is None or high is None or any(c not in items for c in reverse_items):
            raise ValueError("反向题必须属于维度且明确量尺范围。")
        for c in reverse_items:
            vals[c] = low + high - vals[c]
    minimum = scale.get("min_answered", len(items))
    if (
        not isinstance(minimum, int)
        or isinstance(minimum, bool)
        or not 1 <= minimum <= len(items)
    ):
        raise ValueError("最低有效答题数应为 1 到该维度题目数之间的整数。")
    method = scale.get("method", "mean")
    if method not in {"mean", "sum"}:
        raise ValueError("计分方式应为 mean 或 sum。")
    count = vals.notna().sum(axis=1)
    score = vals.mean(axis=1) if method == "mean" else vals.sum(axis=1, min_count=1)
    work[name] = score.where(count >= minimum)
    generated.append(
        {
            "name": name,
            "items": items,
            "method": method,
            "min_answered": minimum,
            "insufficient": int((count < minimum).sum()),
        }
    )
    if method == "sum" and minimum < len(items):
        warnings.append(f"{name} 允许缺题直接求和，答题数不同的总分应谨慎比较。")
