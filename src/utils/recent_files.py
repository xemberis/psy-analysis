"""最近数据集 — 保存 parquet 快照，支持一键恢复上次数据。

功能：
- 上传数据后自动保存快照（parquet 格式，高压缩比）
- 记录文件名、大小、列名、shape、上次分析方案
- 下次进入时可一键恢复数据集 + 变量选择
- 提供清除按钮（隐私保护）
- 最多保留 5 个快照，超出自动清理最旧的
"""
import io
import json
import hashlib
import logging
import os
import re
import stat
from threading import RLock
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
from src.utils.app_paths import RECENT_DATASETS_DIR
from src.utils.atomic_files import atomic_write_bytes as _atomic_write
from src.utils.cache_manager import _is_link
from src.utils.workspace_frame import pack_frame_bytes, unpack_frame_bytes

logger = logging.getLogger(__name__)

_DATA_DIR = RECENT_DATASETS_DIR
_INDEX_FILE = _DATA_DIR / "index.json"
_MAX_ENTRIES = 5
_MAX_SNAPSHOT_MB = 10
_MAX_INDEX_BYTES = 5 * 1024 * 1024
_MAX_SNAPSHOT_BYTES = 100 * 1024 * 1024
_LOCK = RLock()


def _read_bounded_regular(path: Path, limit: int) -> bytes:
    """读取常规本地文件并限制体积，拒绝符号链接、目录联接和非普通文件。"""
    if _is_link(path.parent) or _is_link(path):
        raise ValueError("最近数据路径不可为符号链接或目录联接")
    with open(path, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("最近数据文件必须为常规文件")
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("最近数据文件超过大小上限")
    return raw


def _dataset_id(name: str, df: pd.DataFrame) -> str:
    """根据文件名+全量内容哈希+列信息生成稳定 ID。"""
    content_hash = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    # 分隔符可以是列名的一部分。显式文本列也会改变分组含义，即使表内字面值相同。
    marked = set(df.attrs.get("text_columns", ()))
    columns = [(str(c), str(dtype), c in marked) for c, dtype in df.dtypes.items()]
    signature = json.dumps([name, df.shape, columns], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(signature + content_hash).hexdigest()[:12]


def _snapshot_path(entry: dict) -> Path:
    """仅允许由本模块写入、与该索引条目相符的本地文件名。兼容旧版无摘要文件。"""
    ds_id = entry.get("dataset_id")
    digest = entry.get("sha256")
    if not isinstance(ds_id, str) or not re.fullmatch("[0-9a-f]{12}", ds_id):
        raise ValueError("数据集编号无效")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("数据集摘要无效")
    stem = f"{ds_id}-{digest[:16]}" if digest else ds_id
    filename = entry.get("snapshot_file")
    if filename not in (f"{stem}.csv", f"{stem}.parquet"):
        raise ValueError("数据集文件名与索引不一致")
    if _is_link(_DATA_DIR):
        raise ValueError("最近数据目录不可为符号链接或目录联接")
    path = _DATA_DIR / filename
    if _is_link(path):
        raise ValueError("数据集文件不可为符号链接或目录联接")
    return path


def _read_index() -> list[dict]:
    """索引存在但不可用时拒绝覆盖。读取方可降级为空列表，写入方应保留原文件。"""
    if _is_link(_DATA_DIR) or _is_link(_INDEX_FILE):
        raise ValueError("最近数据索引不可为符号链接或目录联接")
    try:
        data = json.loads(_read_bounded_regular(_INDEX_FILE, _MAX_INDEX_BYTES).decode("utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(data, list) or len(data) > _MAX_ENTRIES:
        raise ValueError("最近数据索引格式无效")
    seen = set()
    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError("最近数据记录格式无效")
        _snapshot_path(entry)
        shape, columns = entry.get("shape"), entry.get("columns")
        if (entry["dataset_id"] in seen or not isinstance(entry.get("display_name"), str)
                or not isinstance(shape, list) or len(shape) != 2
                or not all(type(n) is int and n > 0 for n in shape)
                or not isinstance(columns, list) or not all(isinstance(c, str) for c in columns)):
            raise ValueError("最近数据记录字段无效")
        seen.add(entry["dataset_id"])
    return data


def load_index() -> list[dict]:
    with _LOCK:
        try:
            return _read_index()
        except (ValueError, OSError, RecursionError):
            logger.debug("recent_datasets: index 读取失败")
            return []


def _save_index(entries: list[dict]):
    if _is_link(_DATA_DIR) or _is_link(_INDEX_FILE):
        raise ValueError("最近数据索引不可为符号链接或目录联接")
    _atomic_write(_INDEX_FILE, json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8"))


def _snapshot_bytes(df: pd.DataFrame):
    try:
        data = df.to_parquet(engine="pyarrow", compression="snappy")
        return data, "parquet", None
    except Exception:
        # 备用格式必须能够保留文本编号、空串、NA 字面量、索引和缺失标记。
        data, schema = pack_frame_bytes(df)
        if any(t.get("text_fallback") for t in schema["types"]):
            raise ValueError("备用格式不能无损保存该列")
        return data, "csv", schema


def save_dataset(
    df: pd.DataFrame,
    display_name: str,
    last_plan: Optional[dict] = None,
) -> Optional[str]:
    """可选快照。新索引提交成功之后才清理被替换、超过保留数量的旧文件。"""
    if df is None or df.empty or not df.columns.is_unique or not isinstance(display_name, str):
        return None
    size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    if size_mb > _MAX_SNAPSHOT_MB:
        return None
    try:
        ds_id = _dataset_id(display_name, df)
        data, extension, schema = _snapshot_bytes(df)
        digest = hashlib.sha256(data).hexdigest()
        entry = {
            "dataset_id": ds_id, "display_name": display_name,
            "size_kb": round(size_mb * 1024, 1), "shape": list(df.shape),
            "columns": [str(c) for c in df.columns[:12]], "dtypes_summary": _dtypes_summary(df),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "snapshot_file": f"{ds_id}-{digest[:16]}.{extension}",
            "sha256": digest, "last_plan": last_plan,
        }
        if schema is not None:
            entry["df_schema"] = schema
        with _LOCK:
            entries = _read_index()
            updated = [entry] + [old for old in entries if old["dataset_id"] != ds_id][:_MAX_ENTRIES-1]
            retained = {item["snapshot_file"] for item in updated}
            path = _snapshot_path(entry)
            already_present = path.exists()
            _atomic_write(path, data)
            try:
                _save_index(updated)
            except Exception:
                if not already_present:
                    path.unlink(missing_ok=True)
                raise
            for old in entries:
                if old["snapshot_file"] not in retained:
                    _remove_snapshot(old)
        return ds_id
    except Exception:
        logger.debug("recent_datasets: 快照保存失败")
        return None


def restore_dataset(dataset_id: str) -> Optional[pd.DataFrame]:
    """读取同一份字节完成校验与反序列化。损坏或不完整的快照不提交到会话。"""
    try:
        with _LOCK:
            entry = get_entry(dataset_id)
            if entry is None:
                return None
            path = _snapshot_path(entry)
            data = _read_bounded_regular(path, _MAX_SNAPSHOT_BYTES)
        digest = entry.get("sha256")
        if digest and hashlib.sha256(data).hexdigest() != digest:
            return None
        if path.suffix == ".parquet":
            df = pd.read_parquet(io.BytesIO(data))
        elif digest:
            df = unpack_frame_bytes(data, entry["df_schema"])
        else:
            df = pd.read_csv(io.BytesIO(data), encoding="utf-8")
        if list(df.shape) != entry["shape"] or not df.columns.is_unique:
            return None
        if [str(c) for c in df.columns[:12]] != entry["columns"]:
            return None
        return df
    except Exception:
        logger.debug("recent_datasets: 最近数据恢复失败")
        return None


def get_entry(dataset_id: str) -> Optional[dict]:
    return next((e for e in load_index() if e["dataset_id"] == dataset_id), None)


def _remove_snapshot(entry: dict) -> bool:
    try:
        _snapshot_path(entry).unlink(missing_ok=True)
        return True
    except (OSError, ValueError):
        logger.warning("最近数据文件清除失败，请检查本地目录权限。")
        return False


def _remove_entries(dataset_id: Optional[str]) -> bool:
    with _LOCK:
        try:
            entries = _read_index()
            retained = []
            success = True
            for entry in entries:
                if dataset_id is not None and entry["dataset_id"] != dataset_id:
                    retained.append(entry)
                elif not _remove_snapshot(entry):
                    retained.append(entry)
                    success = False
            if len(retained) != len(entries):
                _save_index(retained)
            return success
        except (ValueError, OSError, RecursionError):
            return False


def clear_all() -> bool:
    """清除索引里列出的数据。删除失败的文件保留记录，方便用户重试。"""
    return _remove_entries(None)


def remove_one(dataset_id: str) -> bool:
    return isinstance(dataset_id, str) and _remove_entries(dataset_id)


def _dtypes_summary(df: pd.DataFrame) -> dict:
    """统计各数据类型的列数。"""
    counts = df.dtypes.apply(lambda x: x.name).value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


# Legacy compatibility — old API still works
def load_recent() -> list[dict]:
    """兼容旧接口：返回最近文件列表。"""
    return load_index()


def add_recent(name: str, size_kb: float, columns: list[str] | None = None):
    """兼容旧接口（仅记录元信息，不保存快照）。"""
    logger.debug("add_recent legacy API called without DataFrame; use save_dataset() instead")
