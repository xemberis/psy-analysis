"""Dataset HTTP operations with read-only previews and versioned commits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from .service import find, selection
from .store import ConflictError

router = APIRouter()
STUDY = "/projects/{pid}/studies/{sid}"
MAX_UPLOAD = 50 * 1024 * 1024
MAX_OPTIONS = 64 * 1024
_META_KEYS = frozenset(
    {
        "source_type",
        "encoding",
        "filename",
        "row_count",
        "col_count",
        "sheet_name",
        "sheets",
        "mapping",
        "text_columns",
        "variable_labels",
        "n_tables",
        "table_index",
        "format",
        "n_trials",
        "skipped_rows",
        "source_columns",
    }
)


class TransformEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)
    dataset_id: str = Field(min_length=1, max_length=96)
    version_id: str = Field(min_length=1, max_length=96)
    rules: dict[str, Any]


class MappingEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)
    name: str = Field(min_length=1, max_length=100)
    options: dict[str, Any]
    source_columns: list[str] = Field(max_length=10000)


@router.post(STUDY + "/import-mappings")
def save_import_mapping(pid: str, sid: str, request: Request, body: MappingEdit):
    svc, _ = _project(request, pid, sid, body.revision)
    options = _json_object(json.dumps(body.options, allow_nan=False))
    columns = body.source_columns
    if not body.name.strip() or not columns or len(set(columns)) != len(columns):
        raise ValueError("请填写映射名称并先预览有效数据表。")
    rename = options.get("rename", {})
    if any(c not in columns for c in rename) or any(
        not isinstance(v, str) or not v.strip() for v in rename.values()
    ):
        raise ValueError("字段映射与原始列不一致。")
    renamed = [rename.get(c, c) for c in columns]
    if len(set(renamed)) != len(renamed):
        raise ValueError("映射会产生重复列名。")

    def change(project):
        study = find(project["studies"], sid)
        mappings = study.setdefault("import_mappings", [])
        previous = next((m for m in mappings if m["name"] == body.name.strip()), None)
        entry = {
            "id": previous["id"] if previous else uuid4().hex,
            "name": body.name.strip(),
            "source_columns": columns,
            "options": options,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if previous:
            mappings.remove(previous)
        mappings.append(entry)

    return svc.mutate(pid, body.revision, change)


def _project(
    request: Request, pid: str, sid: str, revision: int, dataset_id: str | None = None
):
    svc = request.app.state.service
    project = svc.get(pid)
    if project["revision"] != revision:
        raise ConflictError("项目版本已变化，请刷新并重新预览。")
    study = find(project["studies"], sid)
    if dataset_id:
        find(study["datasets"], dataset_id)
    return svc, project


def _json_object(value: str) -> dict:
    if len(value.encode("utf-8")) > MAX_OPTIONS:
        raise ValueError("导入设置过长，请减少字段映射。")
    try:
        options = json.loads(value)
        if not isinstance(options, dict):
            raise TypeError
        json.dumps(options, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("导入设置格式无效，请重新核对。") from exc
    extra = set(options) - {
        "sheet_name",
        "columns",
        "text_columns",
        "rename",
        "expected_columns",
        "jspsych_standard",
    }
    if extra:
        raise ValueError("导入设置含不支持的字段。")
    for key in ("columns", "text_columns", "expected_columns"):
        if key in options and options[key] is not None:
            values = options[key]
            if not isinstance(values, list) or any(
                not isinstance(c, str) for c in values
            ):
                raise ValueError("导入列应为列名列表。")
    if options.get("sheet_name") is not None and not isinstance(
        options["sheet_name"], (str, int)
    ):
        raise ValueError("请选择一个工作表。")
    if "rename" in options and not isinstance(options["rename"], dict):
        raise ValueError("字段映射应为对象。")
    return options


def _read(file: UploadFile, options: str):
    settings = _json_object(options)
    if file.size is not None and file.size > MAX_UPLOAD:
        raise ValueError("文件超过 50 MB，请拆分后导入。")
    payload = file.file.read(MAX_UPLOAD + 1)
    if not payload or len(payload) > MAX_UPLOAD:
        raise ValueError("文件为空或超过 50 MB，请检查文件。")
    filename = PurePosixPath((file.filename or "data.csv").replace("\\", "/")).name
    from . import tables

    frame, meta = tables.parse_upload(payload, filename, settings)
    return frame, meta, filename


def _persisted_meta(meta: dict) -> dict:
    # Parser previews and malformed-row examples belong only in the response.
    # They must never be copied into a project's metadata or audit summary.
    result = {key: value for key, value in meta.items() if key in _META_KEYS}
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


@router.post(STUDY + "/import-preview")
def import_preview(
    pid: str,
    sid: str,
    request: Request,
    file: Annotated[UploadFile, File(...)],
    revision: int = Form(..., ge=0),
    options: str = Form("{}"),
    name: str = Form(""),
    dataset_id: str | None = Form(None),
):
    _project(request, pid, sid, revision, dataset_id)
    frame, meta, _ = _read(file, options)
    from . import tables

    return {"preview": tables.preview(frame), "meta": meta}


@router.post(STUDY + "/import")
def import_data(
    pid: str,
    sid: str,
    request: Request,
    file: Annotated[UploadFile, File(...)],
    revision: int = Form(..., ge=0),
    options: str = Form("{}"),
    name: str = Form(""),
    dataset_id: str | None = Form(None),
):
    svc, project = _project(request, pid, sid, revision, dataset_id)
    frame, meta, filename = _read(file, options)
    safe_meta = _persisted_meta(meta)
    if dataset_id:
        _, dataset, version = selection(project, sid, dataset_id)
        summary = {
            "original_n": len(frame),
            "retained_n": len(frame),
            "output_n": len(frame),
            "excluded_n": 0,
            "kind": "import",
        }
        return svc.change_table(
            pid,
            revision,
            sid,
            dataset["id"],
            version["id"],
            frame,
            {},
            summary,
            safe_meta,
        )
    label = (name or PurePosixPath(filename).stem).strip()
    if not label or len(label) > 200:
        raise ValueError("数据集名称应为 1 到 200 个字符。")
    return svc.add_data(pid, revision, sid, label, frame, safe_meta)


def _prepared(
    pid: str,
    sid: str,
    request: Request,
    body: TransformEdit,
    *,
    exclusions=None,
    review=None,
):
    try:
        json.dumps(body.rules, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("处理规则含无效数值。") from exc
    svc, project = _project(request, pid, sid, body.revision, body.dataset_id)
    _, dataset, version = selection(project, sid, body.dataset_id, body.version_id)
    if dataset["active_version_id"] != version["id"]:
        raise ConflictError("预览所用的数据版本已变，请重新预览。")
    source = svc.store.frame(pid, version["asset"])
    from . import tables

    frame, summary = tables.transform(
        source, body.rules, exclusions=exclusions, review=review
    )
    return svc, frame, summary


@router.post(STUDY + "/preview-transform")
def preview_transform(pid: str, sid: str, request: Request, body: TransformEdit):
    exclusions = []
    review = {}
    _, frame, summary = _prepared(
        pid, sid, request, body, exclusions=exclusions, review=review
    )
    from . import tables

    return {
        "preview": tables.preview(frame),
        "summary": summary,
        **review,
        "exclusions": [
            {"step": label, "count": len(rows), "rows": rows[:50].tolist()}
            for label, rows in exclusions
        ],
    }


@router.post(STUDY + "/exclusions.csv")
def exclusion_report(pid: str, sid: str, request: Request, body: TransformEdit):
    exclusions = []
    _prepared(pid, sid, request, body, exclusions=exclusions)
    return _exclusion_file(exclusions)


@router.get(STUDY + "/datasets/{did}/versions/{vid}/exclusions.csv")
def saved_exclusions(pid: str, sid: str, did: str, vid: str, request: Request):
    """Reproduce on demand. No row-level trace is stored in the project document."""
    from . import tables

    svc = request.app.state.service
    _, dataset, version = selection(svc.get(pid), sid, did, vid)
    if not version.get("parent_id") or not version.get("rules"):
        raise ValueError("这份数据没有可复核的来源版本和处理规则。")
    parent = find(dataset["versions"], version["parent_id"])
    exclusions = []
    result, summary = tables.transform(
        svc.store.frame(pid, parent["asset"]), version["rules"], exclusions=exclusions
    )
    if summary["steps"] != version["summary"].get("steps") or not result.equals(
        svc.store.frame(pid, version["asset"])
    ):
        raise ValueError(
            "重新核对的结果与保存时不同，已停止导出。请对照来源版本检查处理规则。"
        )
    return _exclusion_file(exclusions)


def _exclusion_file(exclusions):
    from .table_download import csv_download

    def rows():
        from heapq import merge
        from itertools import repeat

        yield ("当前版本数据行号", "首次排除原因")
        yield from merge(
            *(zip(indices, repeat(label)) for label, indices in exclusions)
        )

    return csv_download(rows(), "exclusions.csv")


@router.get(STUDY + "/datasets/{did}/versions/{vid}/export")
def export_version(
    pid: str,
    sid: str,
    did: str,
    vid: str,
    request: Request,
    format: Literal["parquet", "xlsx", "csv"] = "parquet",
):
    from .table_download import attachment, export_table

    svc = request.app.state.service
    _, _, version = selection(svc.get(pid), sid, did, vid)
    if format == "parquet":
        return attachment(
            svc.store.export_frame(pid, version["asset"]),
            "data.parquet",
            "application/octet-stream",
        )
    return export_table(svc.store.frame(pid, version["asset"]), format)


@router.post(STUDY + "/transform")
def transform(pid: str, sid: str, request: Request, body: TransformEdit):
    svc, frame, summary = _prepared(pid, sid, request, body)
    return svc.change_table(
        pid,
        body.revision,
        sid,
        body.dataset_id,
        body.version_id,
        frame,
        body.rules,
        summary,
    )


@router.get(STUDY + "/datasets/{did}/versions/{vid}")
def version(
    pid: str,
    sid: str,
    did: str,
    vid: str,
    request: Request,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    svc = request.app.state.service
    _, _, selected = selection(svc.get(pid), sid, did, vid)
    from . import tables

    return tables.preview(
        svc.store.frame(pid, selected["asset"]), offset=offset, limit=limit
    )


class MergeEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)
    left_dataset_id: str = Field(min_length=1, max_length=96)
    left_version_id: str | None = None
    right_dataset_id: str = Field(min_length=1, max_length=96)
    right_version_id: str | None = None
    left_key: str = Field(min_length=1, max_length=200)
    right_key: str = Field(min_length=1, max_length=200)
    how: Literal["inner", "left", "outer"] = "inner"
    duplicate_policy: Literal["error", "first", "last"] = "error"
    name: str = Field(default="", max_length=200)


def _compute_merge(svc, project, pid: str, sid: str, body: MergeEdit):
    import pandas as pd

    if body.left_dataset_id == body.right_dataset_id:
        raise ValueError("请选择两份不同的数据集进行合并。")
    _, left_ds, left_ver = selection(
        project, sid, body.left_dataset_id, body.left_version_id
    )
    _, right_ds, right_ver = selection(
        project, sid, body.right_dataset_id, body.right_version_id
    )
    left_df = svc.store.frame(pid, left_ver["asset"]).copy()
    right_df = svc.store.frame(pid, right_ver["asset"]).copy()
    if body.left_key not in left_df.columns or body.right_key not in right_df.columns:
        raise ValueError("指定的关联编号列不存在，请重新核对。")

    left_keys = left_df[body.left_key].astype("string").str.strip()
    right_keys = right_df[body.right_key].astype("string").str.strip()
    left_df["_merge_key_"] = left_keys
    right_df["_merge_key_"] = right_keys
    left_df = left_df.loc[left_df["_merge_key_"].notna() & left_df["_merge_key_"].ne("")].copy()
    right_df = right_df.loc[right_df["_merge_key_"].notna() & right_df["_merge_key_"].ne("")].copy()

    left_dups = int(left_df["_merge_key_"].duplicated(keep=False).sum())
    right_dups = int(right_df["_merge_key_"].duplicated(keep=False).sum())
    if (left_dups or right_dups) and body.duplicate_policy == "error":
        raise ValueError(
            f"检测到重复编号（左表 {left_dups} 行，右表 {right_dups} 行）。请先汇总为每人一行，或选择保留首条/末条记录。"
        )
    if body.duplicate_policy in {"first", "last"}:
        left_df = left_df.drop_duplicates(subset=["_merge_key_"], keep=body.duplicate_policy)
        right_df = right_df.drop_duplicates(subset=["_merge_key_"], keep=body.duplicate_policy)

    left_set = set(left_df["_merge_key_"])
    right_set = set(right_df["_merge_key_"])
    matched_n = len(left_set & right_set)
    left_only_n = len(left_set - right_set)
    right_only_n = len(right_set - left_set)

    right_clean = right_df.drop(columns=[body.right_key]) if body.right_key == body.left_key else right_df
    merged = pd.merge(
        left_df,
        right_clean,
        on="_merge_key_",
        how=body.how,
        suffixes=("", "_右表"),
    ).drop(columns=["_merge_key_"])
    if merged.empty:
        raise ValueError("按当前编号合并后没有匹配到任何记录，请核对编号格式或改用左连接/全外连接。")

    stats = {
        "left_dataset": left_ds["name"],
        "right_dataset": right_ds["name"],
        "matched_n": matched_n,
        "left_only_n": left_only_n,
        "right_only_n": right_only_n,
        "left_duplicates": left_dups,
        "right_duplicates": right_dups,
        "output_rows": len(merged),
        "how": body.how,
        "left_key": body.left_key,
        "right_key": body.right_key,
    }
    return merged.convert_dtypes(), stats, left_ds, right_ds


@router.post(STUDY + "/datasets/merge-preview")
def merge_preview(pid: str, sid: str, request: Request, body: MergeEdit):
    svc, project = _project(request, pid, sid, body.revision)
    merged, stats, _, _ = _compute_merge(svc, project, pid, sid, body)
    from . import tables

    return {"stats": stats, "preview": tables.preview(merged, limit=20)}


@router.post(STUDY + "/datasets/merge")
def merge_datasets(pid: str, sid: str, request: Request, body: MergeEdit):
    svc, project = _project(request, pid, sid, body.revision)
    merged, stats, left_ds, right_ds = _compute_merge(svc, project, pid, sid, body)
    label = body.name.strip() or f"{left_ds['name']} + {right_ds['name']} · 联合表"
    meta = {
        "source_type": "dataset_merge",
        "row_count": len(merged),
        "col_count": len(merged.columns),
        "source_columns": list(merged.columns),
    }
    return svc.add_data(pid, body.revision, sid, label[:200], merged, meta)
