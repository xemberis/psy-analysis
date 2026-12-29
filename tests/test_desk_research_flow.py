"""Two-project research acceptance through the authenticated local HTTP boundary."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import time

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.desk.api import create_app
from src.utils.workspace_frame import pack_frame
from src.utils.workspace_transfer import compress_snapshot


ORIGIN = "http://127.0.0.1:8769"
PLAN = {"method": "regression", "variables": ["y", "x"], "groups": [], "options": {}}


@contextmanager
def opened(root):
    app = create_app(root, origin=ORIGIN, ticket="synthetic-local-ticket")
    with TestClient(
        app, base_url=ORIGIN, headers={"x-psy-client": "desktop", "origin": ORIGIN}
    ) as client:
        reply = client.post(
            "/v1/session", headers={"x-psy-ticket": "synthetic-local-ticket"}, json={}
        )
        assert reply.status_code == 200
        yield client


def project(client, pid):
    reply = client.get(f"/v1/projects/{pid}")
    assert reply.status_code == 200, reply.text
    return reply.json()


def edit(client, pid, endpoint, **body):
    for _ in range(6):
        current = project(client, pid)
        reply = client.post(
            f"/v1/projects/{pid}/{endpoint}",
            json={"revision": current["revision"], **body},
        )
        if reply.status_code != 409:
            assert reply.status_code == 200, reply.text
            return reply.json()
    pytest.fail("界面更新一直与计算结果冲突。")


def upload(client, pid, sid, csv, name, dataset_id=None):
    for _ in range(6):
        current = project(client, pid)
        form = {
            "revision": str(current["revision"]),
            "name": name,
            "options": json.dumps({"text_columns": ["id"]}),
        }
        if dataset_id:
            form["dataset_id"] = dataset_id
        reply = client.post(
            f"/v1/projects/{pid}/studies/{sid}/import",
            files={"file": ("survey.csv", csv, "text/csv")},
            data=form,
        )
        if reply.status_code != 409:
            assert reply.status_code == 200, reply.text
            return reply.json()
    pytest.fail("导入一直与计算结果冲突。")


def wait_completed(client, records):
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        current = {pid: project(client, pid) for pid in {r[0] for r in records}}
        found = []
        for pid, sid, did, vid, rid in records:
            study = next(s for s in current[pid]["studies"] if s["id"] == sid)
            run = next(r for r in study["runs"] if r["id"] == rid)
            assert run["dataset_id"] == did and run["version_id"] == vid
            if run["status"] in ("queued", "running"):
                break
            assert run["status"] == "success", run.get("error")
            assert run["result"]["n"] == 5
            found.append(run)
        else:
            return copy.deepcopy(current), found
        time.sleep(0.04)
    pytest.fail("八项真实回归未在限定时间内完成。")


def test_two_projects_research_datasets_regressions_paper_and_recovery(tmp_path):
    root = tmp_path / "isolated"
    csv = b"id,x,y\n001,1,3\n002,2,4\n003,3,8\n004,4,8\n005,5,12\n"
    targets, projects = [], []
    with opened(root) as client:
        for label in ("问卷与实验 A", "问卷与实验 B"):
            reply = client.post("/v1/projects", json={"name": label})
            assert reply.status_code == 200
            p = reply.json()
            p = edit(client, p["id"], "studies", name="实验")
            projects.append(p["id"])
            for study in p["studies"]:
                for label_data in ("主数据", "补充数据"):
                    added = upload(client, p["id"], study["id"], csv, label_data)
                    s = next(s for s in added["studies"] if s["id"] == study["id"])
                    ds = s["datasets"][-1]
                    targets.append(
                        (p["id"], study["id"], ds["id"], ds["active_version_id"])
                    )
        # Alternate projects while calculations complete and commit in the background.
        targets = [target for pair in zip(targets[:4], targets[4:]) for target in pair]
        records = []
        for pid, sid, did, vid in targets:
            submitted = edit(
                client,
                pid,
                f"studies/{sid}/runs",
                dataset_id=did,
                version_id=vid,
                plan=PLAN,
                request_id="reg-" + did,
            )
            s = next(s for s in submitted["studies"] if s["id"] == sid)
            rid = next(r["id"] for r in s["runs"] if r["dataset_id"] == did)
            records.append((pid, sid, did, vid, rid))
        complete, runs = wait_completed(client, records)
        assert len({r["id"] for r in runs}) == 8
        assert len({r["result"]["title"] for r in runs}) == 1
        for pid in projects:
            for record in [r for r in records if r[0] == pid]:
                edit(client, pid, "paper/refs", run_id=record[-1], action="add")
            edit(
                client,
                pid,
                "paper/save",
                title="共同论文 " + pid[:6],
                sections={"discussion": "本人撰写，完整保留。"},
                reference_style="apa7",
            )
            edit(client, pid, "paper/ack")
            state = client.get(f"/v1/projects/{pid}/paper/status").json()
            assert state["can_export"] is True and len(state["refs"]) == 4
        before_b = project(client, projects[1])
        before_a = project(client, projects[0])
        old_revision = before_a["revision"]
        edit(
            client,
            projects[0],
            "paper/save",
            title="修改标题",
            sections=before_a["paper"]["sections"],
            reference_style="apa7",
        )
        conflict = client.post(
            f"/v1/projects/{projects[0]}/mode",
            json={"revision": old_revision, "mode": "auto"},
        )
        assert conflict.status_code == 409
        assert project(client, projects[1]) == before_b
        # Only one of the four referenced data versions changes.
        pid, sid, did, old_vid = next(t for t in targets if t[0] == projects[0])
        changed_csv = csv.replace(b"001,1,3", b"001,1,6")
        changed = upload(client, pid, sid, changed_csv, "主数据更新", dataset_id=did)
        status = client.get(f"/v1/projects/{pid}/paper/status").json()
        assert len(status["issues"]) == 1
        assert sum(r["stale"] for r in status["refs"]) == 1
        assert status["can_export"] is False
        assert changed["paper"]["sections"] == before_a["paper"]["sections"]
        denied = client.post(
            f"/v1/projects/{pid}/exports/docx", json={"revision": changed["revision"]}
        )
        assert denied.status_code == 422
        assert project(client, projects[1]) == before_b
        backup = client.get(f"/v1/projects/{pid}/backup")
        assert backup.status_code == 200
        restored = client.post(
            "/v1/restore",
            files={"file": ("research.zip", backup.content, "application/zip")},
        )
        assert restored.status_code == 200, restored.text
        restored = restored.json()
        copy_id = restored["id"]
        assert copy_id not in projects
        assert restored["studies"] == changed["studies"]
        assert restored["paper"] == changed["paper"]
        state = client.get(f"/v1/projects/{copy_id}/paper/status").json()
        assert len(state["issues"]) == 1 and state["can_export"] is False
        # Verify old and new table values through the API, including text IDs.
        dataset = next(
            d
            for s in changed["studies"]
            if s["id"] == sid
            for d in s["datasets"]
            if d["id"] == did
        )
        for version, expected in [(old_vid, 3), (dataset["active_version_id"], 6)]:
            table = client.get(
                f"/v1/projects/{copy_id}/studies/{sid}/datasets/{did}/versions/{version}"
            ).json()
            assert table["rows"][0] == ["001", 1, expected]
        saved = {p: project(client, p) for p in [*projects, copy_id]}
    with opened(root) as client:
        for pid, previous in saved.items():
            assert project(client, pid) == previous
        assert len(client.get("/v1/projects").json()["projects"]) == 3
        assert (
            client.get(f"/v1/projects/{projects[1]}/paper/status").json()["can_export"]
            is True
        )


@pytest.mark.parametrize("compressed", [False, True], ids=["legacy-json", "legacy-zip"])
def test_legacy_summary_remains_historical_after_select_backup_and_restart(
    tmp_path, compressed
):
    root = tmp_path / "legacy"
    encoded, schema = pack_frame(
        pd.DataFrame(
            {
                "id": pd.Series(["001", "002", "003"], dtype="string"),
                "x": [1, 2, 3],
                "y": [2, 3, 5],
            }
        )
    )
    raw = {
        "_schema": "v3.5",
        "df_b64": encoded,
        "df_schema": schema,
        "file_name": "old.csv",
        "plan": {
            "test_type": "multiple_regression",
            "dependent_vars": ["y"],
            "independent_vars": ["x"],
        },
        "analysis_output": {
            "test_type": "multiple_regression",
            "snapshot_id": "legacy-snapshot",
            "missing_meta": {"n_after": 3},
        },
        "paper_engine_state": {
            "generated_sections": {"discussion": "保留本人旧手稿。"},
            "analysis_ref": {
                "snapshot_id": "legacy-snapshot",
                "test_type": "multiple_regression",
            },
        },
    }
    payload = (
        compress_snapshot(raw)
        if compressed
        else json.dumps(raw, ensure_ascii=False).encode()
    )
    with opened(root) as client:
        reply = client.post(
            "/v1/legacy",
            files={
                "file": (
                    "old.zip" if compressed else "old.json",
                    payload,
                    "application/octet-stream",
                )
            },
        )
        assert reply.status_code == 200, reply.text
        p = reply.json()
        pid = p["id"]
        s = p["studies"][0]
        ds = s["datasets"][0]
        rid = s["runs"][0]["id"]
        assert s["runs"][0]["legacy_summary"] is True
        p = edit(
            client,
            pid,
            "select",
            study_id=s["id"],
            dataset_id=ds["id"],
            version_id=ds["active_version_id"],
        )
        assert p["studies"][0]["runs"][0]["stale"] is True, (
            "选回同一数据不能把旧版摘要升级为有效正式结果。"
        )
        syntax = client.get(
            f"/v1/projects/{pid}/studies/{s['id']}/runs/{rid}/syntax/python"
        )
        assert syntax.status_code == 422
        status = client.get(f"/v1/projects/{pid}/paper/status").json()
        assert status["issues"] and status["can_export"] is False
        blob = client.get(f"/v1/projects/{pid}/backup").content
        restored = client.post(
            "/v1/restore", files={"file": ("backup.zip", blob, "application/zip")}
        )
        assert restored.status_code == 200
        copy_id = restored.json()["id"]
    with opened(root) as client:
        for identifier in (pid, copy_id):
            p = project(client, identifier)
            r = p["studies"][0]["runs"][0]
            assert r["legacy_summary"] is True and r["stale"] is True
            assert p["paper"]["sections"]["discussion"] == "保留本人旧手稿。"
