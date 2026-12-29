"""Keep desktop assets together. Only release checks require the editable sources."""

from hashlib import sha256
import json
from pathlib import Path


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
    try:
        manifest = json.loads((dist / "release.json").read_text(encoding="utf-8"))
        files = {
            path.relative_to(dist).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in dist.rglob("*")
            if path.is_file() and path != dist / "release.json"
        }
    except (OSError, ValueError) as error:
        raise ValueError(
            "工作台界面安装不完整，请恢复整个 desktop/dist 目录。"
        ) from error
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
