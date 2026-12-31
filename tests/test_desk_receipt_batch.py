"""Offline receipt checks through the real routes and an isolated store."""

from copy import deepcopy

from tests.test_desk_identity_lineage import desk, record


def _bundle(project, i, *, interrupted=False):
    survey, task, bundle = project["studies"][0]["designs"]
    experiment = record(project["id"], project["active_study_id"], task, "SAME_01", i)
    if interrupted:
        experiment.update(status="interrupted", trials=experiment["trials"][:1])
    shared = {k: experiment[k] for k in ("project_id", "study_id", "participant_id")}
    return dict(
        shared, schema="psy-local-bundle-v1", bundle_id=bundle["id"],
        bundle_version=bundle["version"], experiment_receipt=experiment,
        survey_receipt=dict(
            shared, schema="psy-local-v1", receipt_id=f"survey_{i:03d}",
            design_id=survey["id"], design_version=survey["version"],
            status="completed", duration_ms=700, answers={"Q1": 1},
        ),
    )


def _preview(client, base, receipts):
    response = client.post(f"{base}/receipts/preview", json={"receipts": receipts})
    assert response.status_code == 200, response.text
    return response.json()


def test_bundle_preview_counts_the_whole_file_when_either_half_is_new(desk):
    client, store, project, base, edit = desk
    first = _bundle(project, 0)
    second = _bundle(project, 1, interrupted=True)
    edit("/receipts", receipts=[first["survey_receipt"]])
    edit("/receipts", receipts=[second["experiment_receipt"]])
    before = deepcopy(store.get(project["id"]))

    preview = _preview(client, base, [first, second, deepcopy(first)])
    assert preview == dict(
        bundle=True, accepted=2, duplicates=1, interrupted=1, rows=3,
        survey_rows=1, experiment_rows=2, reused_participants=1,
    )
    assert store.get(project["id"]) == before
    edit("/receipts", receipts=[first, second, first])
    assert len(project["collection_receipts"]) == 4
    assert [d["versions"][-1]["rows"] for d in project["studies"][0]["datasets"]] == [2, 3]
    preview = _preview(client, base, [first, second, first])
    assert (preview["accepted"], preview["duplicates"], preview["rows"]) == (0, 3, 0)


def test_bundle_second_asset_failure_leaves_project_retryable(desk, monkeypatch):
    client, store, project, base, edit = desk
    first = _bundle(project, 0)
    before = deepcopy(store.get(project["id"]))
    real_put = store.put_frame

    def fail_experiment(pid, frame):
        if "trial_index" in frame.columns:
            raise ValueError("测试用保存失败")
        return real_put(pid, frame)

    with monkeypatch.context() as patch:
        patch.setattr(store, "put_frame", fail_experiment)
        response = client.post(f"{base}/receipts", json={
            "receipts": [first], "revision": project["revision"],
        })
    assert response.status_code == 422
    assert store.get(project["id"]) == before
    assert _preview(client, base, [first])["accepted"] == 1
    edit("/receipts", receipts=[first])
    assert len(project["collection_receipts"]) == 2
    assert [len(d["versions"]) for d in project["studies"][0]["datasets"]] == [1, 1]


def test_same_revision_of_legacy_survey_cannot_change_an_answer(desk):
    client, store, project, base, edit = desk
    first = _bundle(project, 0)["survey_receipt"]
    conflict = dict(first, answers={"Q1": 2})
    copied = dict(first, duration_ms=700.0, exported_at="a new download timestamp")
    assert _preview(client, base, [first, copied])["duplicates"] == 1
    before = deepcopy(store.get(project["id"]))
    for suffix in ("/preview", ""):
        for files in ([first, conflict], [conflict, first]):
            response = client.post(f"{base}/receipts{suffix}", json={
                "receipts": files, "revision": project["revision"],
            })
            assert response.status_code == 422 and "冲突" in response.text
    assert store.get(project["id"]) == before
    edit("/receipts", receipts=[first])
    preview = _preview(client, base, [copied])
    assert (preview["accepted"], preview["duplicates"]) == (0, 1)
    before = deepcopy(store.get(project["id"]))
    for suffix in ("/preview", ""):
        response = client.post(f"{base}/receipts{suffix}", json={
            "receipts": [conflict], "revision": project["revision"],
        })
        assert response.status_code == 422 and "冲突" in response.text
    assert store.get(project["id"]) == before

    # Some early stores recorded receipt IDs but no corresponding revision metadata.
    before.pop("collection_versions")
    store.save(before)
    preview = _preview(client, base, [first])
    assert (preview["accepted"], preview["duplicates"]) == (0, 1)


def test_same_revision_of_legacy_experiment_cannot_change_a_trial(desk):
    client, store, project, base, edit = desk
    shared = _bundle(project, 0)["survey_receipt"]
    edit("/designs", design={
        "kind": "experiment", "title": "两条件任务", "timeout_ms": 600,
        "trials": [
            {"condition": "一致", "stimulus": "红", "key": "f"},
            {"condition": "不一致", "stimulus": "蓝", "key": "j"},
        ],
    })
    design = project["studies"][0]["designs"][-1]
    first = dict(
        shared, participant_id="SAME_001", design_id=design["id"],
        design_version=design["version"], trials=[
            {"index": 0, "response": "f", "rt_ms": 230},
            {"index": 1, "response": None, "rt_ms": 600},
        ],
    )
    before = deepcopy(store.get(project["id"]))
    altered = deepcopy(first)
    altered["trials"][0]["rt_ms"] = 450
    assert _preview(client, base, [first, deepcopy(first)])["duplicates"] == 1
    for suffix in ("/preview", ""):
        response = client.post(f"{base}/receipts{suffix}", json={
            "receipts": [first, altered], "revision": project["revision"],
        })
        assert response.status_code == 422 and "冲突" in response.text
    assert store.get(project["id"]) == before
    edit("/receipts", receipts=[first])
    preview = _preview(client, base, [first])
    assert (preview["accepted"], preview["duplicates"]) == (0, 1)
    conflict = client.post(f"{base}/receipts/preview", json={"receipts": [altered]})
    assert conflict.status_code == 422 and "冲突" in conflict.text
