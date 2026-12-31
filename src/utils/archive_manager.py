"""个人研究档案系统

自动归档每次完整分析到 ./archive/ 目录，支持：
- 原始数据 CSV（姓名列自动哈希脱敏）
- 分析快照（复用 SHA256 机制）
- APA7 报告文本（Markdown）
- 参数配置（JSON）
- 时间戳 + 课程标签

历史检索面板：按时间倒序列出，点击可加载复现。
"""

import io
import json
import hashlib
import os
import re
import secrets
import stat
import tempfile
import time
from threading import RLock
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd

from src.utils.app_paths import ARCHIVE_ROOT
from src.utils.atomic_files import atomic_write_bytes
from src.utils.cache_manager import _is_link
from src.utils.workspace_frame import pack_frame_bytes, unpack_frame_bytes


_INDEX_LOCK = RLock()
_ARCHIVE_NAME = re.compile(r"[0-9]{8}_[0-9]{6}_([0-9a-f]{16})")
_BOM = b"\xef\xbb\xbf"
_MAX_META_BYTES = 5 * 1024 * 1024
_MAX_DATA_BYTES = 100 * 1024 * 1024


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _linked(path: Path) -> bool:
    return _is_link(path)


def _read_bounded_regular(path: Path, limit: int) -> bytes:
    with open(path, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("档案文件缺失或类型不正确。")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("档案文件超过大小上限。")
    return data


def _json_bytes(record):
    return json.dumps(record, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def _sanitize_tag(tag: str) -> str:
    """清理标签为安全目录名"""
    safe = "".join(c for c in tag if c.isalnum() or c in "._-（）()")
    safe = safe[:50].strip(".")
    return safe or "未分类"


def _rename_archive(source: Path, destination: Path) -> None:
    """Windows 刚关闭的文件仍可能被短暂占用。提交与撤回都不覆盖其他档案。"""
    delays = (0.02, 0.05, 0.10, 0.20)
    for attempt in range(len(delays) + 1):
        if destination.exists() or _linked(destination):
            raise FileExistsError("归档目录已存在。")
        try:
            source.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def archive_analysis(
    df: pd.DataFrame,
    analysis_output: Dict,
    report_md: str,
    params: Dict,
    tag: str = "",
    file_name: str = "",
) -> Dict:
    """
    保存一次完整分析到档案目录。

    返回: {"archive_id": ..., "path": ...}
    """
    from src.utils.guardrails import redact_dataframe_for_storage
    from src.utils.privacy_ethics import redact_sensitive_text

    now = datetime.now()
    archive_id = secrets.token_hex(8)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    # 旧档案不包含索引。新格式继续丢弃原始行标签，防止误存被试标识。
    source = df.reset_index(drop=True)
    saved, redaction_report = redact_dataframe_for_storage(source)
    if saved.empty or not saved.columns.is_unique:
        raise ValueError("脱敏后没有可归档的有效表格，请核对列名及数据。")
    payload, schema = pack_frame_bytes(saved)
    data = _BOM + payload
    del payload
    clean_report, report_matches = redact_sensitive_text(report_md or "")
    report = clean_report.encode("utf-8")
    if report_matches:
        redaction_report["redacted_report_matches"] = report_matches
    tag = redact_sensitive_text(tag or "")[0]
    file_name = redact_sensitive_text(file_name or "")[0]
    record = {
        "archive_id": archive_id, "timestamp": now.isoformat(), "tag": tag, "file_name": file_name,
        "test_type": analysis_output.get("test_type", ""),
        "test_name_zh": analysis_output.get("test_name_zh", ""),
        "n_rows": len(df), "n_cols": len(df.columns), "columns": list(df.columns),
        "privacy_redaction": redaction_report, "params": params,
        "df_schema": schema, "format_version": 2,
        "snapshot_id": analysis_output.get("snapshot_id"),
        "data_sha256": hashlib.sha256(data).hexdigest(),
        "report_sha256": hashlib.sha256(report).hexdigest() if report else None,
    }
    metadata = _json_bytes(record)
    parent = ARCHIVE_ROOT / _sanitize_tag(tag) if tag else ARCHIVE_ROOT
    if _linked(parent):
        raise ValueError("无法在链接目录中归档。")
    folder = _ensure_dir(parent) / f"{timestamp}_{archive_id}"
    with tempfile.TemporaryDirectory(dir=parent, prefix=".building-") as tmp:
        staged = Path(tmp) / "record"
        staged.mkdir()
        (staged / "data.csv").write_bytes(data)
        (staged / "params.json").write_bytes(metadata)
        if report:
            (staged / "report.md").write_bytes(report)
        with _INDEX_LOCK:
            _rename_archive(staged, folder)
            try:
                _update_index(archive_id, {**record, "params_sha256": hashlib.sha256(metadata).hexdigest()})
            except Exception:
                # 仅撤回本次新建的目录。原有归档及索引不作改动。
                _rename_archive(folder, staged)
                raise
    return {"archive_id": archive_id, "path": str(folder), "timestamp": timestamp}


def _index_record(record: Dict) -> Dict:
    entry = {key: record.get(key, "") for key in
             ("archive_id", "timestamp", "tag", "test_type", "test_name_zh", "file_name")}
    entry.update(n_rows=record.get("n_rows", 0), n_cols=record.get("n_cols", 0))
    if record.get("params_sha256"):
        entry["params_sha256"] = record["params_sha256"]
    return entry


def _folders():
    """仅在旧索引损坏或直接按旧编号查询时扫描固定两层，不递归扫描任意子目录。"""
    if not ARCHIVE_ROOT.is_dir():
        return
    for item in ARCHIVE_ROOT.iterdir():
        if _linked(item) or not item.is_dir():
            continue
        if _ARCHIVE_NAME.fullmatch(item.name):
            yield item
        elif item.name == _sanitize_tag(item.name):
            for candidate in item.iterdir():
                if _ARCHIVE_NAME.fullmatch(candidate.name) and not _linked(candidate) and candidate.is_dir():
                    yield candidate


def _valid_entry(item):
    return (isinstance(item, dict) and isinstance(item.get("archive_id"), str)
            and isinstance(item.get("timestamp"), str)
            and all(isinstance(item.get(k, ""), str) for k in ("file_name", "tag", "test_type", "test_name_zh")))


def _recover_entries():
    recovered = {}
    for folder in _folders():
        path = folder / "params.json"
        try:
            if _linked(path):
                continue
            data = _read_bounded_regular(path, _MAX_META_BYTES)
            record = json.loads(data)
            if _valid_entry(record) and folder.name.endswith("_" + record["archive_id"]):
                recovered[record["archive_id"]] = _index_record({
                    **record, "params_sha256": hashlib.sha256(data).hexdigest(),
                })
        except (OSError, ValueError, RecursionError):
            continue
    return sorted(recovered.values(), key=lambda item: item["timestamp"], reverse=True)[:200]


def _read_index() -> List[Dict]:
    path = ARCHIVE_ROOT / "index.json"
    if _linked(ARCHIVE_ROOT) or _linked(path):
        raise OSError("档案索引不可为链接。")
    try:
        entries = json.loads(_read_bounded_regular(path, _MAX_META_BYTES))
        if not isinstance(entries, list) or not all(_valid_entry(e) for e in entries):
            raise ValueError
        return entries
    except (FileNotFoundError, ValueError, RecursionError):
        return _recover_entries()


def _update_index(archive_id: str, record: Dict):
    """同进程内合并并发保存，整份替换索引，保留最近二百条。"""
    with _INDEX_LOCK:
        entries = [e for e in _read_index() if e["archive_id"] != archive_id]
        entries.append(_index_record(record))
        entries.sort(key=lambda x: x["timestamp"], reverse=True)
        atomic_write_bytes(ARCHIVE_ROOT / "index.json", _json_bytes(entries[:200]))


def list_archives(tag: str = "") -> List[Dict]:
    """列出所有档案，按时间倒序。可按标签过滤。"""
    with _INDEX_LOCK:
        try:
            entries = _read_index()
        except OSError:
            return []
    return [entry for entry in entries if not tag or entry.get("tag") == tag]


def list_tags() -> List[str]:
    """列出所有标签"""
    entries = list_archives()
    tags = set(e.get("tag", "") for e in entries if e.get("tag"))
    return sorted(tags)


def _archive_folder(archive_id, entry):
    if entry:
        try:
            timestamp = datetime.fromisoformat(entry["timestamp"]).strftime("%Y%m%d_%H%M%S")
        except ValueError:
            return None
        tag = entry.get("tag")
        base = ARCHIVE_ROOT / _sanitize_tag(tag) if tag else ARCHIVE_ROOT
        target = base / f"{timestamp}_{archive_id}"
        if _linked(base) or _linked(target):
            raise ValueError("档案目录不可为链接。")
        return target if target.is_dir() else None
    # 兼容已超出最近二百条的旧编号。
    matches = [folder for folder in _folders() if folder.name.endswith("_" + archive_id)]
    return matches[0] if len(matches) == 1 else None


def _read_checked(path, expected=None, max_bytes: Optional[int] = None):
    if _linked(path) or not path.is_file():
        raise ValueError("档案文件缺失或类型不正确。")
    if max_bytes is None:
        limit = _MAX_META_BYTES if path.name == "params.json" else _MAX_DATA_BYTES
    else:
        limit = max_bytes
    data = _read_bounded_regular(path, limit)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("档案内容与保存时不一致，请核对文件。")
    return data


def load_archive(archive_id: str, *, include_data: bool = True, include_report: bool = True) -> Optional[Dict]:
    """默认完整恢复。预览只读设置与报告，档案对照只读设置。"""
    if not isinstance(archive_id, str) or not re.fullmatch("[0-9a-f]{16}", archive_id):
        return None
    entry = next((e for e in list_archives() if e["archive_id"] == archive_id), None)
    folder = _archive_folder(archive_id, entry)
    if folder is None:
        return None
    digest = entry.get("params_sha256") if entry else None
    record = json.loads(_read_checked(folder / "params.json", digest))
    if not _valid_entry(record) or record["archive_id"] != archive_id:
        raise ValueError("归档记录与编号不匹配。")
    version = record.get("format_version", 1)
    if version not in (1, 2):
        raise ValueError("未知档案格式。")
    result = {"archive_id": archive_id, "params": record}
    report_path = folder / "report.md"
    if include_report and version == 2 and record.get("report_sha256"):
        result["report"] = _read_checked(report_path, record["report_sha256"]).decode("utf-8")
    elif include_report and version == 1 and report_path.is_file():
        result["report"] = _read_checked(report_path).decode("utf-8-sig")
    if include_data:
        data = _read_checked(folder / "data.csv", record.get("data_sha256"))
        if version == 2:
            if not data.startswith(_BOM) or not record.get("df_schema") or not record.get("data_sha256"):
                raise ValueError("档案缺少列信息或校验值。")
            frame = unpack_frame_bytes(data[len(_BOM):], record["df_schema"])
        else:
            frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
        if frame.empty or frame.shape[0] != record.get("n_rows") or not frame.columns.is_unique:
            raise ValueError("档案数据行数或列名与原记录不符。")
        result["df"] = frame
    return result


def get_archive_count() -> int:
    """获取档案总数"""
    return len(list_archives())


def get_tag_counts() -> Dict[str, int]:
    """获取各标签的档案数量"""
    entries = list_archives()
    counts = {}
    for e in entries:
        tag = e.get("tag", "未分类")
        counts[tag] = counts.get(tag, 0) + 1
    return counts
