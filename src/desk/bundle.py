"""Keep desktop assets together. Only release checks require the editable sources."""

from hashlib import sha256
import json
import os
from pathlib import Path
import stat

from src.utils.cache_manager import _is_link


def _source_id(root: Path) -> str:
    names = [
        "index.html",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "vite.config.mjs",
    ]
    names.extend(
        path.relative_to(root).as_posix()
        for path in (root / "src").rglob("*")
        if path.is_file()
    )
    digest = sha256()
    for name in sorted(names):
        content = (root / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\0{sha256(content).hexdigest()}\n".encode("utf-8"))
    return digest.hexdigest()


def verify_bundle(dist: Path, *, check_sources: bool = False) -> dict:
    """Compare real files, without resolving any paths supplied by the manifest."""
    incomplete = "工作台界面安装不完整，请恢复整个 desktop/dist 目录。"
    if _is_link(dist) or not dist.is_dir():
        raise ValueError(incomplete)
    release_file = dist / "release.json"
    if _is_link(release_file):
        raise ValueError(incomplete)
    try:
        with open(release_file, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError(incomplete)
            manifest = json.loads(f.read().decode("utf-8"))
        files = {}
        stack = [dist]
        while stack:
            current = stack.pop()
            with os.scandir(current) as it:
                for entry in it:
                    entry_path = Path(entry.path)
                    if entry.is_symlink() or _is_link(entry_path):
                        raise ValueError(incomplete)
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry_path)
                    elif entry.is_file(follow_symlinks=False):
                        if entry_path == release_file:
                            continue
                        with open(entry_path, "rb") as f:
                            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                                raise ValueError(incomplete)
                            files[entry_path.relative_to(dist).as_posix()] = sha256(
                                f.read()
                            ).hexdigest()
                    else:
                        raise ValueError(incomplete)
    except (OSError, ValueError) as error:
        raise ValueError(incomplete) from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != 1
        or not isinstance(manifest.get("source"), str)
        or manifest.get("files") != files
        or "index.html" not in files
        or not any(name.endswith(".js") for name in files)
        or not any(name.endswith(".css") for name in files)
    ):
        raise ValueError(
            "工作台界面文件缺失或版本不一致，请恢复整个 desktop/dist 目录。"
        )
    if check_sources and manifest["source"] != _source_id(dist.parent):
        raise ValueError(
            "界面源码和发布文件不一致，请先运行 npm --prefix desktop run build。"
        )
    return manifest
