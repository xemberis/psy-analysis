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
