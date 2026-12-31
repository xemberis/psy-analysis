"""项目快照的 JSON 与校验压缩包。只读内存，不释放文件到磁盘。"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
import zlib


FORMAT = "psy-analysis.workspace.v1"
MAX_UNPACKED = 200 * 1024 * 1024
MAX_MANIFEST = 8192


class WorkspaceTransferError(ValueError):
    """可在项目面板直接展示的错误。不暴露文件内容或路径。"""


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise WorkspaceTransferError("项目快照存在同名 JSON 字段，无法确定应使用的值。请重新导出。")
    return data


def _decode(payload):
    data = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise WorkspaceTransferError("未识别项目快照，请选择工作区导出的 JSON 或 ZIP。")
    return data


def compress_snapshot(workspace: dict) -> bytes:
    """直接写入压缩流，避免同时留存缩进版 JSON 和未压缩字节副本。"""
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=str)
    checksum = hashlib.sha256()
    size = 0
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        with io.BufferedWriter(archive.open("workspace.json", "w"), buffer_size=65536) as stream:
            for chunk in encoder.iterencode(workspace):
                for start in range(0, len(chunk), 1024 * 1024):
                    part = chunk[start:start + 1024 * 1024].encode("utf-8")
                    size += len(part)
                    if size > MAX_UNPACKED:
                        raise WorkspaceTransferError("项目内容超过 200 MiB，无法生成压缩快照。可排除图表或改用 JSON。")
                    checksum.update(part)
                    stream.write(part)
        manifest = {
            "format": FORMAT, "filename": "workspace.json", "bytes": size,
            "sha256": checksum.hexdigest(),
        }
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return buffer.getvalue()


def _read_bounded(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    with archive.open(info) as stream:
        blob = stream.read(limit + 1)
    if len(blob) > limit:
        raise WorkspaceTransferError("项目清单过大或快照解压后超过 200 MiB，已停止导入。")
    return blob


def _read_archive(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != ["manifest.json", "workspace.json"]:
            raise WorkspaceTransferError("压缩包内容不符合项目快照格式。请勿上传图表 ZIP 或论文交付包。")
        header, body = (archive.getinfo(name) for name in ("manifest.json", "workspace.json"))
        if header.file_size > MAX_MANIFEST or body.file_size > MAX_UNPACKED:
            raise WorkspaceTransferError("项目清单过大或快照解压后超过 200 MiB，已停止导入。")
        if any(item.flag_bits & 1 or item.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
               for item in (header, body)):
            raise WorkspaceTransferError("项目快照压缩方式不受支持，请使用工作区导出的原始 ZIP。")
        manifest = _decode(_read_bounded(archive, header, MAX_MANIFEST))
        if (manifest.get("format") != FORMAT or manifest.get("filename") != body.filename
                or type(manifest.get("bytes")) is not int or manifest["bytes"] != body.file_size):
            raise WorkspaceTransferError("项目清单与快照格式或长度不符，请核对备份。")
        data = _read_bounded(archive, body, MAX_UNPACKED)
        if len(data) != body.file_size or len(data) != manifest["bytes"] or hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
            raise WorkspaceTransferError("快照内容与 SHA-256 校验值不符，请重新传输原始备份。")
        return _decode(data)


def read_snapshot(payload: bytes, *, compressed=None) -> dict:
    """兼容无签名的旧 JSON。压缩文件按成员、长度、CRC 和摘要依次核对。"""
    try:
        if compressed is None:
            compressed = payload.startswith(b"PK")
        return _read_archive(payload) if compressed else _decode(payload)
    except WorkspaceTransferError:
        raise
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError, ValueError, OverflowError, zlib.error) as exc:
        raise WorkspaceTransferError("快照损坏、编码异常或格式不符，请核对工作区导出的原文件。") from exc
