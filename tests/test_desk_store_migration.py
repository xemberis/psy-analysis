"""Legacy bibliography editing/export and semantic validation of backup records."""

from contextlib import contextmanager
import hashlib
import io
import json
import zipfile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.desk.api import create_app
from src.desk.store import Store
from src.utils.workspace_transfer import compress_snapshot


@contextmanager
def client_for(root):
    origin = "http://127.0.0.1:8774"
    app = create_app(root, origin=origin, ticket="legacy-synthetic")
    with TestClient(
        app, base_url=origin, headers={"origin": origin, "x-psy-client": "desktop"}
    ) as client:
        assert (
            client.post(
                "/v1/session", json={}, headers={"x-psy-ticket": "legacy-synthetic"}
            ).status_code
            == 200
        )
        yield client


@pytest.mark.parametrize("compressed", [False, True], ids=["json", "zip"])
def test_migrated_literature_edit_add_reference_export_and_restore(
    tmp_path, compressed
):
    original = {
        "key": "smith2019",
        "title": "A synthetic study of learning",
        "authors": ["Smith J"],
        "year": 2019,
        "journal": "Synthetic Journal",
        "reading_status": "done",
        "notes": "本人阅读记录",
    }
    unknown = {"opaque": "未识别记录", "pages": [1, 2]}
    damaged_author = {
        "key": "unknownauthor",
        "title": "A known title",
        "authors": [{"family": "Person"}],
        "url": "javascript:bad",
    }
    raw = {
        "_schema": "v3.5",
        "literature_review_state": {
            "literature_items": [original, unknown, damaged_author]
        },
        "paper_engine_state": {
            "title_hint": "迁移研究",
            "generated_sections": {"discussion": "本人手稿。参考 [@smith2019]。"},
        },
    }
    payload = (
        compress_snapshot(raw)
        if compressed
        else json.dumps(raw, ensure_ascii=False).encode()
    )
    with client_for(tmp_path / "projects") as client:
        response = client.post(
            "/v1/legacy",
            files={
                "file": (
                    "legacy.zip" if compressed else "legacy.json",
                    payload,
                    "application/octet-stream",
                )
            },
        )
        assert response.status_code == 200, response.text
        p = response.json()
        pid = p["id"]
        entry = p["literature"][0]
        assert entry["id"] and entry["key"] == "smith2019"
        assert entry["authors"] == ["Smith J"] and entry["year"] == "2019"
        assert entry["source_level"] == "metadata" and entry["verified"] is False
        assert entry["note"] == "本人阅读记录"
        assert p["legacy_literature_unmapped"][0]["raw"] == unknown
        assert (
            p["studies"][0]["legacy_workspace"]["literature_review_state"][
                "literature_items"
            ]
            == raw["literature_review_state"]["literature_items"]
        )
        second = p["literature"][1]
        assert second["authors"] == [] and second["url"] == ""
        assert "作者字段" in second["note"] and "链接" in second["note"]
        # Exercise the same entry update route as the literature editor.
        edited = {**entry, "journal": "Updated Synthetic Journal"}
        reply = client.post(
            f"/v1/projects/{pid}/literature/add",
            json={"revision": p["revision"], "entry": edited},
        )
        assert reply.status_code == 200, reply.text
        p = reply.json()
        reply = client.post(
            f"/v1/projects/{pid}/literature/add",
            json={
                "revision": p["revision"],
                "entry": {
                    "title": "Additional known metadata",
                    "authors": ["Researcher A"],
                    "year": "2020",
                },
            },
        )
        assert reply.status_code == 200, reply.text
        p = reply.json()
        assert len(p["literature"]) == 3
        preview = client.get(f"/v1/projects/{pid}/literature/preview")
        assert preview.status_code == 200 and "2019" in preview.json()[0]["formatted"]
        acknowledged = client.post(
            f"/v1/projects/{pid}/paper/ack", json={"revision": p["revision"]}
        )
        assert acknowledged.status_code == 200, acknowledged.text
        p = acknowledged.json()
        exported = client.post(
            f"/v1/projects/{pid}/exports/markdown", json={"revision": p["revision"]}
        )
        assert exported.status_code == 200, exported.text
        assert (
            "Updated Synthetic Journal" in exported.text and "本人手稿" in exported.text
        )
        blob = client.get(f"/v1/projects/{pid}/backup").content
        restored = client.post(
            "/v1/restore", files={"file": ("research.zip", blob, "application/zip")}
        )
        assert restored.status_code == 200, restored.text
        assert restored.json()["literature"] == p["literature"]
        assert (
            restored.json()["legacy_literature_unmapped"]
            == p["legacy_literature_unmapped"]
        )
        assert restored.json()["paper"]["sections"] == p["paper"]["sections"]


def modified_backup(store, pid, change):
    source = zipfile.ZipFile(io.BytesIO(store.backup(pid)))
    files = {n: source.read(n) for n in source.namelist()}
    p = json.loads(files["project.json"])
    change(p)
    files["project.json"] = json.dumps(p, ensure_ascii=False).encode()
    manifest = json.loads(files["manifest.json"])
    manifest["files"]["project.json"] = {
        "bytes": len(files["project.json"]),
        "sha256": hashlib.sha256(files["project.json"]).hexdigest(),
    }
    files["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return output.getvalue()


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["paper"].update(sections=[]),
        lambda p: p["paper"].update(sections={"discussion": {"invalid": True}}),
        lambda p: p["paper"].update(refs={"analysis": "id"}),
        lambda p: p["paper"].update(reference_style="unsupported"),
        lambda p: p.update(literature=[{"title": "Missing ID"}]),
        lambda p: p.update(
            literature=[
                {"id": "entry", "title": "Known", "authors": [{"family": "Unknown"}]}
            ]
        ),
        lambda p: p.update(
            literature=[{"id": "entry", "title": "Known", "year": [2020]}]
        ),
        lambda p: p["studies"][0].update(designs={}),
        lambda p: p["studies"][0].update(recipes={}),
        lambda p: p.update(active_study_id=[]),
        lambda p: p["studies"][0].update(active_dataset_id=[]),
    ],
    ids=[
        "sections-list",
        "section-object",
        "refs-object",
        "reference-style",
        "missing-literature-id",
        "authors-object",
        "year-list",
        "designs-object",
        "recipes-object",
        "study-id-list",
        "dataset-id-list",
    ],
)
def test_checksum_valid_backup_with_invalid_nested_fields_is_rejected(tmp_path, change):
    store = Store(tmp_path / "store")
    p = store.create_project("有效项目")
    payload = modified_backup(store, p["id"], change)
    with pytest.raises(ValueError):
        store.restore(payload)
    assert store.get(p["id"]) == p
    assert len(store.list_projects()) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["runs"][0].update(plan=[]),
        lambda s: s["runs"][0].update(status="unrecognized"),
        lambda s: s["runs"][0].update(result=[]),
        lambda s: s["runs"][0]["result"].update(tables={}),
        lambda s: s["runs"][0]["result"]["tables"][0].update(rows=[[1, 2]]),
        lambda s: s["datasets"][0]["versions"][0].update(summary={"dictionary": []}),
        lambda s: s["recipes"][0].update(schema=["not-a-column-pair"]),
    ],
    ids=[
        "plan-array",
        "unknown-status",
        "result-array",
        "tables-object",
        "ragged-result",
        "dictionary-array",
        "schema-string",
    ],
)
def test_restored_analysis_and_dictionary_are_structurally_validated(tmp_path, change):
    store = Store(tmp_path / "store")
    p = store.create_project("分析")
    s = p["studies"][0]
    asset = store.put_frame(p["id"], pd.DataFrame({"x": [1, 2, 3]}))
    s["active_dataset_id"] = "data"
    s["datasets"] = [
        {
            "id": "data",
            "name": "数据",
            "active_version_id": "version",
            "versions": [
                {
                    "id": "version",
                    "asset": asset,
                    "rows": 3,
                    "columns": ["x"],
                    "summary": {"dictionary": {"x": {"label": "数值"}}},
                }
            ],
        }
    ]
    plan = {"method": "descriptive", "variables": ["x"], "groups": [], "options": {}}
    s["runs"] = [
        {
            "id": "run",
            "study_id": s["id"],
            "dataset_id": "data",
            "version_id": "version",
            "status": "success",
            "plan": plan,
            "result": {
                "title": "描述统计",
                "n": 3,
                "summary": "有效观测",
                "warnings": [],
                "tables": [{"title": "均值", "columns": ["均值"], "rows": [[2.0]]}],
            },
        }
    ]
    s["recipes"] = [
        {
            "id": "recipe",
            "dataset_id": "data",
            "plan": plan,
            "enabled": True,
            "rules": {},
            "schema": [["x", "int64"]],
        }
    ]
    p = store.save(p)
    blob = modified_backup(
        store, p["id"], lambda project: change(project["studies"][0])
    )
    with pytest.raises(ValueError):
        store.restore(blob)
    assert store.get(p["id"]) == p
    assert len(store.list_projects()) == 1
