"""Synthetic project transfers. Never read a user's saved workspace."""

import hashlib
import io
import json
import zipfile

import pytest

from src.utils import workspace_transfer as transfer


def _zip(**files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()


def _files():
    data = transfer.compress_snapshot({"file_name": "original.csv", "analysis_history": []})
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_zip_roundtrips_unicode_with_large_fields_and_length_in_bytes():
    source = {"file_name": "问卷.csv", "data": "甲乙丙" * 400_000, "history": [{"x": True, "y": None}]}
    raw = json.dumps(source, ensure_ascii=False).encode("utf-8-sig")
    packed = transfer.compress_snapshot(source)
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        body = archive.read("workspace.json")
        assert manifest["bytes"] == len(body)
        assert manifest["sha256"] == hashlib.sha256(body).hexdigest()
    assert len(packed) < len(raw) // 20
    assert transfer.read_snapshot(packed) == transfer.read_snapshot(raw) == source


def test_valid_crc_does_not_replace_sha_or_length_checks():
    files = _files()
    files["workspace.json"] = files["workspace.json"].replace(b"original", b"modified")
    with pytest.raises(transfer.WorkspaceTransferError, match="SHA-256"):
        transfer.read_snapshot(_zip(**files))
    files["workspace.json"] += b" "
    with pytest.raises(transfer.WorkspaceTransferError, match="长度"):
        transfer.read_snapshot(_zip(**files))


@pytest.mark.parametrize(("key", "size"), [("MAX_UNPACKED", 4), ("MAX_MANIFEST", 8)])
def test_archive_size_limits_apply_before_reading(monkeypatch, key, size):
    packed = _zip(**_files())
    monkeypatch.setattr(transfer, key, size)
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda *_: pytest.fail("read before size check"))
    with pytest.raises(transfer.WorkspaceTransferError, match="过大"):
        transfer.read_snapshot(packed)
    if key == "MAX_UNPACKED":
        with pytest.raises(transfer.WorkspaceTransferError, match="超过"):
            transfer.compress_snapshot({"hello": "world"})


def test_reject_other_archives_bad_encoding_and_duplicate_fields_without_echoing_values():
    files = _files()
    files["../private-name"] = b""
    for payload in (
        _zip(**files), _zip(**{"private-name": b""}), b"PK", b"\xffprivate-name", b"[]",
        b'{"outer":{"private-name":"first","private-name":"second"}}',
        _zip(**_files())[:-10],
    ):
        with pytest.raises(transfer.WorkspaceTransferError) as failure:
            transfer.read_snapshot(payload)
        assert "private-name" not in str(failure.value)
    with pytest.raises(transfer.WorkspaceTransferError):
        transfer.read_snapshot(b'{"_schema":"v3.5"}', compressed=True)
    with pytest.raises(transfer.WorkspaceTransferError):
        transfer.read_snapshot(_zip(**_files()), compressed=False)


def _spoof_entry_size(payload: bytes, target_name: str, fake_size: int) -> bytes:
    """Patch 4-byte uncompressed size in both local file header and central directory."""
    import struct

    buf = bytearray(payload)
    name_bytes = target_name.encode("utf-8")
    # Patch local file header (PK\x03\x04): uncompressed size is at offset +22, filename at +30
    pos = 0
    while True:
        idx = buf.find(b"PK\x03\x04", pos)
        if idx < 0:
            break
        nlen = struct.unpack_from("<H", buf, idx + 26)[0]
        if buf[idx + 30 : idx + 30 + nlen] == name_bytes:
            struct.pack_into("<I", buf, idx + 22, fake_size)
        pos = idx + 4
    # Patch central directory header (PK\x01\x02): uncompressed size is at offset +24, filename at +46
    pos = 0
    while True:
        idx = buf.find(b"PK\x01\x02", pos)
        if idx < 0:
            break
        nlen = struct.unpack_from("<H", buf, idx + 28)[0]
        if buf[idx + 46 : idx + 46 + nlen] == name_bytes:
            struct.pack_into("<I", buf, idx + 24, fake_size)
        pos = idx + 4
    return bytes(buf)


def test_spoofed_zip_header_size_cannot_bypass_unpacked_limit(monkeypatch):
    body_bytes = json.dumps({"file_name": "bomb.csv", "payload": "A" * 512}).encode("utf-8")
    manifest_bytes = json.dumps({
        "format": transfer.FORMAT,
        "filename": "workspace.json",
        "bytes": 16,
        "sha256": hashlib.sha256(body_bytes).hexdigest(),
    }).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("workspace.json", body_bytes)
        archive.writestr("manifest.json", manifest_bytes)
    raw_zip = buf.getvalue()

    # 1. Directly verify _read_bounded enforces actual decompressed byte limit
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        with pytest.raises(transfer.WorkspaceTransferError, match="过大"):
            transfer._read_bounded(archive, archive.getinfo("workspace.json"), 64)

    # 2. Verify real spoofed ZIP header sizes on body and manifest are unconditionally rejected
    spoofed_body = _spoof_entry_size(raw_zip, "workspace.json", 16)
    monkeypatch.setattr(transfer, "MAX_UNPACKED", 64)
    with pytest.raises(transfer.WorkspaceTransferError):
        transfer.read_snapshot(spoofed_body)

    spoofed_manifest = _spoof_entry_size(raw_zip, "manifest.json", 16)
    monkeypatch.setattr(transfer, "MAX_UNPACKED", 200 * 1024 * 1024)
    monkeypatch.setattr(transfer, "MAX_MANIFEST", 32)
    with pytest.raises(transfer.WorkspaceTransferError):
        transfer.read_snapshot(spoofed_manifest)
