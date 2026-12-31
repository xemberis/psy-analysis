"""Regression tests for download filename sanitization across desk routes."""

from __future__ import annotations

from src.desk.table_download import attachment, safe_filename


def test_safe_filename_preserves_normal_names():
    assert safe_filename("data.csv") == "data.csv"
    assert safe_filename("data.xlsx") == "data.xlsx"
    assert safe_filename("manuscript.docx") == "manuscript.docx"
    assert safe_filename("study-abc123.html") == "study-abc123.html"
    assert safe_filename("references.bib") == "references.bib"


def test_safe_filename_strips_header_injection_and_path_traversal():
    assert safe_filename('a.csv"\r\nX-Injected: 1') == "a.csvX-Injected 1".replace(" ", "") or (
        "\r" not in safe_filename('a.csv"\r\nX-Injected: 1')
        and "\n" not in safe_filename('a.csv"\r\nX-Injected: 1')
        and '"' not in safe_filename('a.csv"\r\nX-Injected: 1')
    )
    assert safe_filename("../../secret.csv") == "secret.csv"
    assert safe_filename("..\\..\\evil.docx") == "evil.docx"
    assert safe_filename("bad\x00name.txt") == "badname.txt"
    assert safe_filename("   ...  ", fallback="study.html") == "study.html"
    assert safe_filename("", fallback="download") == "download"


def test_attachment_header_has_no_crlf_or_embedded_quotes():
    resp = attachment(b"hello", 'evil"\r\nSet-Cookie: a=1', "text/plain")
    disp = resp.headers["Content-Disposition"]
    assert disp.startswith('attachment; filename="')
    assert disp.endswith('"')
    assert disp.count('"') == 2
    assert "\r" not in disp and "\n" not in disp
    assert "/" not in disp and "\\" not in disp
    assert resp.headers["Cache-Control"] == "no-store"


def test_read_bounded_blocks_decompressed_zip_bomb():
    import io
    import zipfile
    import pytest
    from src.desk.store import _read_bounded

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bomb.txt", b"0" * 200_000)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        with pytest.raises(ValueError, match="超过大小限制"):
            _read_bounded(z, "bomb.txt", 1024)


def test_store_restore_rejects_oversized_decompressed_archive(tmp_path, monkeypatch):
    import io
    import json
    import zipfile
    import pytest
    import src.desk.store as store_mod

    buf = io.BytesIO()
    payload = b"A" * 5000
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", payload)
        z.writestr(
            "manifest.json",
            json.dumps(
                {"format": store_mod.FORMAT, "files": {"project.json": {"bytes": len(payload), "sha256": "0" * 64}}}
            ),
        )
    monkeypatch.setattr(store_mod, "MAX_ARCHIVE", 1024)
    desk_store = store_mod.Store(tmp_path / "desk")
    with pytest.raises(ValueError):
        desk_store.restore(buf.getvalue())
    assert desk_store.list_projects() == []


def test_dataset_upload_sanitizes_malicious_filename():
    import io
    from starlette.datastructures import UploadFile
    from src.desk.datasets import _read

    upload = UploadFile(
        filename='../../evil\x00"name.csv',
        file=io.BytesIO(b"x,y\n1,2\n3,4\n"),
    )
    frame, meta, filename = _read(upload, "{}")
    assert filename == "evilname.csv"
    assert meta["filename"] == "evilname.csv"
    assert len(frame) == 2


def test_legacy_filename_stem_sanitization():
    from pathlib import Path

    assert Path(safe_filename('../../evil\x00"legacy.zip', "旧版项目")).stem == "evillegacy"
    assert Path(safe_filename("   ...", "旧版项目")).stem == "旧版项目"


def test_external_jspsych_filename_sanitization():
    from src.desk.experiment.external_import import parse_external_jspsych

    df, meta = parse_external_jspsych(
        b"participant_id,rt\n001,450\n",
        '../../evil\x00"jspsych.csv',
    )
    assert meta["filename"] == "eviljspsych.csv"
    assert len(df) == 1


def test_manuscript_revision_validation():
    import pytest
    from src.desk.manuscript import _revision

    assert _revision({"revision": 0}) == 0
    assert _revision({"revision": 3}) == 3
    for bad in ({}, {"revision": True}, {"revision": "1"}, {"revision": -1}, {"revision": None}):
        with pytest.raises(ValueError):
            _revision(bad)


def test_desk_service_rejects_boolean_and_invalid_revisions(tmp_path):
    import pytest
    from src.desk.service import DeskService
    from src.desk.store import ConflictError

    svc = DeskService(tmp_path / "desk")
    try:
        proj = svc.store.create_project("revision-guard")
        pid = proj["id"]
        updated = svc.mutate(pid, 0, lambda p: p.update(name="rev-1"))
        assert updated["revision"] == 1
        for bad in (True, False, -1, None, "1"):
            with pytest.raises(ValueError) as exc_info:
                svc.mutate(pid, bad, lambda p: p.update(name="should-not-apply"))
            assert not isinstance(exc_info.value, ConflictError)
        assert svc.get(pid)["name"] == "rev-1"
    finally:
        svc.close()


def test_pydantic_edit_and_save_review_strict_revision_and_backup_nosniff(tmp_path):
    import pytest
    from fastapi.testclient import TestClient
    from pydantic import ValidationError

    from src.desk.api import Edit, create_app
    from src.desk.item_review import SaveReview

    assert Edit(revision=0).revision == 0
    assert SaveReview(design_id="d1", construct="c", revision=2, fingerprint="f").revision == 2
    for bad in (True, False, "0", 1.0, -1):
        with pytest.raises(ValidationError):
            Edit(revision=bad)
        with pytest.raises(ValidationError):
            SaveReview(design_id="d1", construct="c", revision=bad, fingerprint="f")

    origin = "http://127.0.0.1:4319"
    ticket = "test-ticket-wave16"
    headers = {"Origin": origin, "X-Psy-Client": "desktop"}
    app = create_app(tmp_path / "desk-http", origin=origin, ticket=ticket)
    with TestClient(app, base_url=origin) as client:
        sess = client.post("/v1/session", headers={**headers, "X-Psy-Ticket": ticket})
        assert sess.status_code == 200
        created = client.post("/v1/projects", json={"name": "strict-rev"}, headers=headers)
        assert created.status_code == 200
        pid = created.json()["id"]
        for bad_rev in (True, "0", 1.0):
            resp = client.post(
                f"/v1/projects/{pid}/mode",
                json={"revision": bad_rev, "mode": "auto"},
                headers=headers,
            )
            assert resp.status_code == 422
        ok = client.post(
            f"/v1/projects/{pid}/mode",
            json={"revision": 0, "mode": "auto"},
            headers=headers,
        )
        assert ok.status_code == 200
        assert ok.json()["revision"] == 1
        backup = client.get(f"/v1/projects/{pid}/backup", headers=headers)
        assert backup.status_code == 200
        assert backup.headers.get("x-content-type-options") == "nosniff"


def test_parse_upload_sanitizes_filename_and_preview_fast_paths():
    import math
    import pandas as pd

    from src.desk.tables import parse_upload, preview

    df_up, meta = parse_upload(b"a,b\n1,2\n", '../../evil\x00"raw.csv')
    assert len(df_up) == 1
    assert meta["filename"] == "evilraw.csv"

    df = pd.DataFrame(
        {
            "ints": pd.Series([1, 2, 2, 3], dtype="int64"),
            "floats": pd.Series([1.0, math.inf, None, 3.0], dtype="float64"),
            "strings": pd.Series(["x", "y", None, "x"], dtype="string"),
            "flags": pd.Series([True, False, True, False], dtype="bool"),
            "cats": pd.Categorical(["a", "b", "a", None]),
            "objs": pd.Series([{"k": 1}, {"k": 1}, math.inf, None], dtype="object"),
        }
    )
    out = preview(df)
    by_name = {p["name"]: p for p in out["profile"]}
    assert out["missing_cells"] == 4
    assert by_name["ints"]["unique"] == 3 and by_name["ints"]["min"] == 1 and by_name["ints"]["max"] == 3
    assert by_name["floats"]["min"] == 1.0 and by_name["floats"]["max"] == 3.0 and by_name["floats"]["mean"] == 2.0
    assert by_name["strings"]["unique"] == 2 and by_name["strings"]["missing"] == 1
    assert by_name["flags"]["unique"] == 2 and by_name["flags"]["kind"] == "text"
    assert by_name["cats"]["unique"] == 2 and by_name["cats"]["missing"] == 1
    assert by_name["objs"]["unique"] == 1 and by_name["objs"]["missing"] == 1


def test_store_asset_bytes_size_guard_and_legacy_original_strict_rev(tmp_path):
    import pandas as pd
    import pytest

    from src.desk.store import ConflictError, Store

    store = Store(tmp_path / "desk-store")
    proj = store.create_project("asset-guard")
    pid = proj["id"]
    asset = store.put_frame(pid, pd.DataFrame({"x": [1, 2, 3]}))
    # Tamper asset file size on disk -> rejected before reading full content.
    asset_path = store._asset_path(pid, asset)
    asset_path.write_bytes(asset_path.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="校验失败"):
        store._asset_bytes(pid, asset)

    # Boolean revision on legacy_original raises ValueError (not ConflictError).
    for bad in (True, False, -1, "0"):
        with pytest.raises(ValueError) as exc_info:
            store.legacy_original(pid, bad)
        assert not isinstance(exc_info.value, ConflictError)


def test_attachment_and_power_notebook_include_nosniff_and_project_zip_cache(tmp_path):
    import pandas as pd
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.desk.experiment.project_zip import export_jspsych_project_zip
    from src.desk.power import router as power_router
    from src.desk.store import Store
    from src.desk.table_download import export_table

    csv_resp = export_table(pd.DataFrame({"x": ["=1+1", "ok"]}), "csv")
    assert csv_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert csv_resp.headers["Cache-Control"] == "no-store"

    xlsx_resp = export_table(pd.DataFrame({"x": ["=1+1", "ok"], "n": [1, 2]}), "xlsx")
    assert xlsx_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert xlsx_resp.headers["Cache-Control"] == "no-store"

    store = Store(tmp_path / "desk-power")
    proj = store.create_project("power-nosniff")
    sid = proj["studies"][0]["id"]

    class _Svc:
        def get(self, pid):
            return store.get(pid)

    app = FastAPI()
    app.state.service = _Svc()
    app.include_router(power_router)
    client = TestClient(app)
    nb = client.post(
        f"/projects/{proj['id']}/studies/{sid}/power/notebook",
        json={"settings": {"method": "mediation_mc", "a": 0.3, "b": 0.4, "n": 120}},
    )
    assert nb.status_code == 200
    assert nb.headers.get("x-content-type-options") == "nosniff"
    assert nb.headers.get("cache-control") == "no-store"

    design = {"title": "Stroop 缓存核验", "paradigm": "stroop", "engine": "jspsych_v8"}
    z1 = export_jspsych_project_zip(proj["id"], sid, design)
    z2 = export_jspsych_project_zip(proj["id"], sid, design)
    assert z1 == z2 and len(z1) > 0
