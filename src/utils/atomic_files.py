"""最近数据和研究归档共用的单文件提交。"""
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile


def _is_link(path: Path) -> bool:
    """判断路径是否为符号链接或 Windows 目录联接（junction）。"""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        os_isjunction = getattr(os.path, "isjunction", None)
        if callable(os_isjunction) and os_isjunction(path):
            return True
        st = path.lstat()
        return stat.S_ISLNK(st.st_mode) or bool(
            getattr(st, "st_file_attributes", 0) & 0x400
        )
    except OSError:
        return False


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """同目录完整落盘后替换。失败时保留旧文件，拒绝符号链接或目录联接。"""
    path = Path(path)
    if _is_link(path.parent) or _is_link(path):
        raise OSError("目标路径不可为符号链接或目录联接。")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if _is_link(path.parent) or _is_link(path):
            raise OSError("目标路径不可为符号链接或目录联接。")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
