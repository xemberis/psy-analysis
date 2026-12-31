"""缓存与临时文件管理 v5.1。

提供系统级的清理策略：
- 临时图表文件过期清理
- PDF 转换中间文件清理
- ZIP 导出缓存清理
- 诊断日志手动清理
- 本地数据留存说明
"""

from __future__ import annotations

import os
import stat
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class CacheEntry:
    path: Path
    category: str
    size_bytes: int
    created: datetime
    description: str


@dataclass
class CacheReport:
    entries: list[CacheEntry]
    total_size_bytes: int
    total_files: int
    categories: dict  # category -> size_bytes


CACHE_DIRS = {
    "temp_figures": Path("data/temp_figures"),
    "pdf_temp": Path("data/pdf_temp"),
    "zip_cache": Path("data/zip_cache"),
    "feedback_logs": Path("data/feedback_logs"),
    "perf_logs": Path("data"),
}


def _is_link(path: Path) -> bool:
    """判断路径是否为符号链接或 Windows 目录联接（junction）。"""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        st = path.lstat()
        return stat.S_ISLNK(st.st_mode) or bool(
            getattr(st, "st_file_attributes", 0) & 0x400
        )
    except OSError:
        return False


def _iter_regular_files(root: Path):
    """递归遍历常规文件，不跟随符号链接或目录联接，并复用单次 lstat 结果。"""
    if _is_link(root) or not root.is_dir():
        return
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            entry_path = Path(entry.path)
            try:
                if entry.is_symlink() or _is_link(entry_path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry_path)
                elif entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode):
                        yield entry_path, st
            except OSError:
                continue


def scan_cache() -> CacheReport:
    """扫描系统缓存和临时文件。"""
    entries = []
    categories = {}

    for category, dir_path in CACHE_DIRS.items():
        if _is_link(dir_path) or not dir_path.exists():
            continue

        if category == "perf_logs":
            perf_file = dir_path / "perf_log.jsonl"
            if not _is_link(perf_file):
                try:
                    st = perf_file.stat(follow_symlinks=False)
                except OSError:
                    st = None
                if st is not None and stat.S_ISREG(st.st_mode):
                    entries.append(CacheEntry(
                        path=perf_file, category="perf_logs",
                        size_bytes=st.st_size,
                        created=datetime.fromtimestamp(st.st_ctime),
                        description="性能事件日志",
                    ))
                    categories["perf_logs"] = st.st_size
            continue

        cat_size = 0
        for f, st in _iter_regular_files(dir_path):
            cat_size += st.st_size
            entries.append(CacheEntry(
                path=f, category=category,
                size_bytes=st.st_size,
                created=datetime.fromtimestamp(st.st_ctime),
                description=f"{category}/{f.name}",
            ))
        categories[category] = cat_size

    total_size = sum(categories.values())
    return CacheReport(
        entries=entries,
        total_size_bytes=total_size,
        total_files=len(entries),
        categories=categories,
    )


def clear_category(category: str) -> int:
    """清除指定类别的缓存。返回删除的文件数。"""
    if category not in CACHE_DIRS:
        return 0

    dir_path = CACHE_DIRS[category]
    if _is_link(dir_path):
        return 0

    if category == "perf_logs":
        perf_file = dir_path / "perf_log.jsonl"
        if _is_link(perf_file):
            return 0
        try:
            st = perf_file.stat(follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                perf_file.unlink()
                return 1
        except OSError:
            return 0
        return 0

    if not dir_path.exists():
        return 0

    count = 0
    for f, _ in _iter_regular_files(dir_path):
        try:
            f.unlink()
            count += 1
        except OSError:
            continue
    return count


def clear_all_cache() -> dict:
    """清除所有缓存。返回每类删除的文件数。"""
    result = {}
    for category in CACHE_DIRS:
        result[category] = clear_category(category)
    return result


def clear_expired(max_age_hours: int = 24) -> int:
    """清除超过指定小时数的临时文件。"""
    now = time.time()
    threshold = now - (max_age_hours * 3600)
    count = 0

    for category in ("temp_figures", "pdf_temp", "zip_cache"):
        dir_path = CACHE_DIRS.get(category)
        if not dir_path or _is_link(dir_path) or not dir_path.exists():
            continue
        for f, st in _iter_regular_files(dir_path):
            if st.st_mtime < threshold:
                try:
                    f.unlink()
                    count += 1
                except OSError:
                    continue
    return count


def format_size(size_bytes: int) -> str:
    """格式化文件大小。"""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
