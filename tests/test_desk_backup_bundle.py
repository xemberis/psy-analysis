"""Real save and restore routes on disposable, synthetic projects."""

import hashlib
import io
import json
import zipfile
from copy import deepcopy

import pandas as pd
import pytest

from src.desk.engine import analyze
from src.desk.service import _new_run
from tests.test_desk_integration import change, desk, project


def _ok(response):
    assert response.is_success, response.text[:250]
    return response


def _restore(client, payload):
    return client.post("/v1/restore", files={"file": ("copy.zip", payload)})


def _reopen(client, restored):
    return _ok(client.get("/v1/projects/" + restored["id"])).json()


def test_whole_and_single_study_backups_keep_the_expected_research_material(desk):
    store = desk.app.state.service.store
    p, base, first = project(desk)
    p = change(desk, base + "/studies", p, name="第二项合成研究")
    second = base + "/studies/" + p["studies"][1]["id"]
    p["literature"] = [
        {"id": "fixtureA", "key": "citeA", "title": "首项冻结文献", "authors": ["甲"], "year": "2020"},
        {"id": "fixtureB", "key": "citeB", "title": "第二项独有文献", "authors": ["乙"], "year": "2021"},
    ]
    p = store.save(p)
    for route, label, citation in [(first, "甲", "fixtureA"), (second, "乙", "fixtureB")]:
        p = change(desk, route + "/protocols", p, confirmed=True, protocol={
            "question": f"合成问题{label}", "literature_refs": [citation],
            "exclusion_criteria": f"合成排除决定{label}",
        })
        dataset_id = None
        for i in (0, 1):
            response = desk.post(route + "/import", data={
                "revision": str(p["revision"]), **({"dataset_id": dataset_id} if dataset_id else {}),
            }, files={"file": ("small.csv", f"id,score\n{label}1,{2+i}\n{label}2,{4+i}\n".encode())})
            p = _ok(response).json()
            study = next(s for s in p["studies"] if s["id"] == route.rsplit("/", 1)[-1])
            dataset_id = study["active_dataset_id"]

    # Keep an actual analysis result without starting a computation worker.
    picked = []
    for study in p["studies"]:
        dataset = study["datasets"][0]
        plan = {"method": "descriptive", "variables": ["score"]}
        for index, version in enumerate(dataset["versions"]):
            frame = store.frame(p["id"], version["asset"])
            run = _new_run(study, dataset, version, plan, f"synth-{index}")
            run.update(status="success", result=analyze(frame, plan), stale=index == 0)
        picked.append(study["runs"][-1]["id"])
    p["literature"][0]["title"] = "首项更新后的文献库"
    p = store.save(p)
    p = change(desk, base + "/mode", p, mode="manual")
    for run_id in picked:
        p = change(desk, base + "/paper/refs", p, run_id=run_id, role="primary")
    p = change(desk, base + "/paper/save", p, title="合成公用手稿",
               sections={"讨论": "首项引文 [@citeA] 与第二项引文 [@citeB]。"})
    p = change(desk, base + "/paper/ack", p)
    first_study, second_study = p["studies"]
    assert first_study["protocols"][0]["literature"][0]["title"] == "首项冻结文献"
    assert first_study["protocols"][0]["literature"][0]["title"] != p["literature"][0]["title"]
    assert [len(study["datasets"][0]["versions"]) for study in p["studies"]] == [2, 2]

    for route, studies in [(base, p["studies"]), (first, [first_study])]:
        payload = _ok(desk.get(route + "/backup")).content
        reopened = _reopen(desk, _ok(_restore(desk, payload)).json())
        assert reopened["id"] != p["id"]
        assert reopened["revision"] == 0 and reopened["studies"] == studies
        expected_assets = {v["asset"] for s in studies for ds in s["datasets"] for v in ds["versions"]}
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            assert {n for n in archive.namelist() if n.endswith(".parquet")} == {
                f"assets/{asset}.parquet" for asset in expected_assets
            }
            if route == first:
                assert second_study["id"] not in archive.read("project.json").decode()
        for asset in expected_assets:
            pd.testing.assert_frame_equal(store.frame(p["id"], asset), store.frame(reopened["id"], asset))
        if route == base:
            assert reopened["paper"] == p["paper"] and reopened["literature"] == p["literature"]
            assert reopened["mode"] == "manual"
            status = _ok(desk.get(f"/v1/projects/{reopened['id']}/paper/status")).json()
            assert status["review_required"] is False and not status["missing_citations"]
        else:
            assert reopened["mode"] == "confirm" and reopened["literature"] == []
            assert reopened["paper"]["refs"] == [] and reopened["paper"]["sections"] == {}
    assert _ok(desk.get(base)).json() == p


def _migrated(client):
    original = json.dumps({"_schema": "v3.5", "undergrad_wizard_data": {"title": "合成迁移原件"}}).encode()
    p = _ok(client.post("/v1/legacy", files={"file": ("old.json", original)})).json()
    return original, p, "/v1/projects/" + p["id"]


def _alter_archive(payload, *, remove_original=False, historical=False):
    with zipfile.ZipFile(io.BytesIO(payload)) as original:
        members = {name: original.read(name) for name in original.namelist()}
    key = "legacy-original.bin"
    if remove_original:
        members.pop(key)
    else:
        members[key] = b'{"_schema":"v3.5","undergrad_wizard_data":{"title":"another fixture"}}'
    if historical:
        doc = json.loads(members["project.json"])
        doc.pop("migration")
        members["project.json"] = json.dumps(doc).encode()
    manifest = json.loads(members.pop("manifest.json"))
    manifest["files"] = {k: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in members.items()}
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as rebuilt:
        for key, data in members.items():
            rebuilt.writestr(key, data)
        rebuilt.writestr("manifest.json", json.dumps(manifest))
    return payload.getvalue()


@pytest.mark.parametrize("removed", [False, True])
def test_full_restore_requires_the_original_claimed_by_migration_metadata(desk, removed):
    store = desk.app.state.service.store
    original, p, base = _migrated(desk)
    backup = _ok(desk.get(base + "/backup")).content
    good = _reopen(desk, _ok(_restore(desk, backup)).json())
    got = desk.post(f"/v1/projects/{good['id']}/legacy-original", json={"revision": good["revision"]})
    assert _ok(got).content == original

    before = {item["id"] for item in store.list_projects()}
    invalid = _restore(desk, _alter_archive(backup, remove_original=removed))
    assert invalid.status_code == 422 and "原件" in invalid.text
    assert {item["id"] for item in store.list_projects()} == before
    assert _ok(desk.get(base)).json() == p
    assert _ok(desk.post(base + "/legacy-original", json={"revision": p["revision"]})).content == original

    if removed:
        historic = _alter_archive(backup, remove_original=True, historical=True)
        assert "migration" not in _reopen(desk, _ok(_restore(desk, historic)).json())


@pytest.mark.parametrize("removed", [False, True])
def test_full_backup_stops_if_declared_original_is_missing_or_changed(desk, removed):
    store = desk.app.state.service.store
    original, p, base = _migrated(desk)
    source = store._dir(p["id"]) / "legacy-original.bin"
    if removed:
        source.rename(source.with_suffix(".retained"))
    else:
        source.write_bytes(original + b" ")
    before = deepcopy(store.get(p["id"]))
    failed = desk.get(base + "/backup")
    assert failed.status_code == 422 and "原件" in failed.text
    assert store.get(p["id"]) == before

    study = p["studies"][0]
    single = _ok(desk.get(base + f"/studies/{study['id']}/backup")).content
    with zipfile.ZipFile(io.BytesIO(single)) as archive:
        assert "legacy-original.bin" not in archive.namelist()
    restored = _ok(_restore(desk, single)).json()
    assert "migration" not in restored and "legacy_workspace" not in restored["studies"][0]
