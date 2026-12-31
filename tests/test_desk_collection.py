import json
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.desk.collection import router
from src.desk.offline import clean_design, export_page, receipt_frame
from src.desk.store import Store


def survey():
    return clean_design(
        {
            "title": "七点量表",
            "kind": "survey",
            "items": [
                {
                    "id": "Q1",
                    "text": "我能放松",
                    "min": 1,
                    "max": 7,
                    "reverse": True,
                    "dimension": "压力",
                },
                {
                    "id": "Q2",
                    "text": "我能入睡",
                    "min": 1,
                    "max": 7,
                    "dimension": "睡眠",
                },
            ],
        }
    )


def project():
    return {"id": "project1", "studies": [{"id": "study1", "designs": [survey()]}]}


def receipt(p, *, status="completed"):
    d = p["studies"][0]["designs"][0]
    return {
        "schema": "psy-local-v1",
        "project_id": p["id"],
        "study_id": "study1",
        "design_id": d["id"],
        "design_version": d["version"],
        "participant_id": "anonymous-123",
        "receipt_id": "response-123",
        "record_revision": 1,
        "status": status,
        "duration_ms": 1000,
        "answers": {"Q1": 7, "Q2": 1},
    }


def test_design_is_real_content_and_safe_offline_html():
    d = survey()
    d["items"][0]["text"] = "</script><img src=x onerror=alert(1)>"
    page = export_page("project1", "study1", d)
    assert 'src="https:' not in page and 'href="https:' not in page
    assert "connect-src 'none'" in page
    assert "</script><img" not in page
    config = json.loads(
        re.search(
            r'id="study-config" type="application/json">(.*?)</script>', page, re.S
        ).group(1)
    )
    assert config["design"]["items"][0]["max"] == 7
    assert config["design"]["items"][0]["reverse"] is True
    assert config["design"]["items"][0]["text"].startswith("</script>")


def test_anonymous_raw_answers_duplicates_and_origins():
    p = project()
    r = receipt(p)
    frame, accepted, summary = receipt_frame(p, "study1", [r, r])
    assert len(frame) == 1 and frame.iloc[0]["Q1"] == 7
    assert summary == {
        "accepted": 1,
        "duplicates": 1,
        "interrupted": 0,
        "rows": 1,
        "design_id": r["design_id"],
        "design_version": r["design_version"],
    }
    assert accepted[0]["participant_id"] == "anonymous-123"
    p["collection_receipts"] = [r["receipt_id"]]
    assert receipt_frame(p, "study1", [r])[2]["duplicates"] == 1
    r["project_id"] = "other-project"
    with pytest.raises(ValueError, match="其他项目"):
        receipt_frame(p, "study1", [r])
    p["collection_source_ids"] = ["other-project"]
    assert receipt_frame(p, "study1", [r])[2]["duplicates"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"answers": {"Q1": 8, "Q2": 1}},
        {"answers": {"Q1": True, "Q2": 1}},
        {"answers": {"Q1": 1}},
        {"answers": {"Q1": 1, "Q2": 1, "unexpected": 1}},
        {"duration_ms": float("inf")},
        {"status": "unknown"},
        {"participant_id": "姓名"},
        {"record_revision": -1},
        {"design_version": "wrong"},
    ],
)
def test_bad_receipts_rejected(change):
    p = project()
    r = {**receipt(p), **change}
    with pytest.raises(ValueError):
        receipt_frame(p, "study1", [r])


def test_interrupted_survey_preserves_missing_instead_of_imputation():
    p = project()
    r = receipt(p, status="interrupted")
    r["answers"] = {"Q1": 5}
    frame, _, summary = receipt_frame(p, "study1", [r])
    assert summary["interrupted"] == 1
    assert frame.iloc[0]["Q1"] == 5 and frame.iloc[0]["Q2"] is None


def test_newest_export_wins_in_same_batch_and_identity_cannot_change():
    p = project()
    complete = receipt(p)
    complete["record_revision"] = 2
    partial = {**receipt(p, status="interrupted"), "answers": {"Q1": 2}}
    frame, accepted, summary = receipt_frame(p, "study1", [partial, complete])
    assert frame.iloc[0]["Q1"] == 7 and summary["duplicates"] == 1
    assert summary["interrupted"] == 0
    p["collection_receipts"] = [complete["receipt_id"]]
    p["collection_versions"] = {complete["receipt_id"]: accepted[0]}
    altered = {**complete, "participant_id": "another-identity", "record_revision": 3}
    with pytest.raises(ValueError, match="不一致"):
        receipt_frame(p, "study1", [altered])


def test_trials_reconstruct_from_design_and_reject_incomplete_completed():
    d = clean_design(
        {
            "kind": "experiment",
            "title": "两条件任务",
            "timeout_ms": 600,
            "trials": [
                {"condition": "一致", "stimulus": "红", "key": "f", "practice": True},
                {"condition": "不一致", "stimulus": "蓝", "key": "j"},
            ],
        }
    )
    p = {"id": "project1", "studies": [{"id": "study1", "designs": [d]}]}
    r = receipt(p)
    r["trials"] = [
        {"index": 0, "response": "f", "rt_ms": 230},
        {"index": 1, "response": None, "rt_ms": 600},
    ]
    f, _, _ = receipt_frame(p, "study1", [r])
    assert f["practice"].tolist() == [True, False]
    assert f["correct"].tolist() == [True, False]
    assert f["timed_out"].tolist() == [False, True]
    assert f["condition"].tolist() == ["一致", "不一致"]
    r["trials"] = r["trials"][:1]
    with pytest.raises(ValueError, match="缺少试次"):
        receipt_frame(p, "study1", [r])
    r["status"] = "interrupted"
    assert len(receipt_frame(p, "study1", [r])[0]) == 1


def client(tmp_path):
    store = Store(tmp_path)
    p = store.create_project("回收测试")

    class Service:
        def __init__(self):
            self.store = store

        def get(self, pid):
            return store.get(pid)

        def mutate(self, pid, revision, fn):
            doc = store.get(pid)
            assert doc["revision"] == revision
            fn(doc)
            return store.save(doc)

    app = FastAPI()
    app.state.service = Service()
    app.include_router(router)
    return TestClient(app), store, p


def test_api_roundtrip_partial_then_complete_replaces_without_duplicate(tmp_path):
    c, store, p = client(tmp_path)
    sid = p["studies"][0]["id"]
    prefix = f"/projects/{p['id']}/studies/{sid}"
    d = survey()
    res = c.post(prefix + "/designs", json={"revision": p["revision"], "design": d})
    assert res.status_code == 200
    p = res.json()
    d = p["studies"][0]["designs"][0]
    page = c.get(prefix + f"/designs/{d['id']}/offline")
    assert page.status_code == 200 and "七点量表" in page.text
    r = receipt({"id": p["id"], "studies": [{"designs": [d]}]}, status="interrupted")
    r["study_id"] = sid
    r["answers"] = {"Q1": 7}
    preview = c.post(prefix + "/receipts/preview", json={"receipts": [r]}).json()
    assert preview["accepted"] == 1 and preview["interrupted"] == 1
    p = c.post(
        prefix + "/receipts", json={"revision": p["revision"], "receipts": [r]}
    ).json()
    r["answers"]["Q2"] = 1
    r["status"], r["record_revision"] = "completed", 2
    p = c.post(
        prefix + "/receipts", json={"revision": p["revision"], "receipts": [r]}
    ).json()
    datasets = p["studies"][0]["datasets"]
    assert len(datasets) == 1 and len(datasets[0]["versions"]) == 2
    frame = store.frame(p["id"], datasets[0]["versions"][-1]["asset"])
    assert len(frame) == 1 and frame.iloc[0]["Q2"] == 1
    assert frame.iloc[0]["collection_status"] == "completed"
    assert (
        c.post(prefix + "/receipts/preview", json={"receipts": [r]}).json()[
            "duplicates"
        ]
        == 1
    )
    ds = p["studies"][0]["datasets"][0]
    ds["versions"].append(
        {
            **ds["versions"][-1],
            "id": "filtered",
            "asset": store.put_frame(p["id"], frame.iloc[0:0]),
            "rows": 0,
        }
    )
    ds["active_version_id"] = "filtered"
    p = store.save(p)
    newer = {**r, "receipt_id": "response-456", "participant_id": "participant-456"}
    p = c.post(
        prefix + "/receipts", json={"revision": p["revision"], "receipts": [newer]}
    ).json()
    ds = p["studies"][0]["datasets"][0]
    combined = store.frame(p["id"], ds["versions"][-1]["asset"])
    assert len(combined) == 2
    assert set(combined["receipt_id"]) == {"response-123", "response-456"}


@pytest.mark.parametrize(
    "d",
    [
        {"title": "", "items": []},
        {"title": "x", "kind": "bad"},
        {"title": "x", "items": [{"text": "x", "id": "Q1", "min": 5, "max": 1}]},
        {"title": "x", "kind": "experiment", "trials": []},
    ],
)
def test_invalid_design(d):
    with pytest.raises(ValueError):
        clean_design(d)


def test_oversized_receipt_batch_rejected_fast(tmp_path):
    from src.desk.collection import _split_bundle_receipts

    oversized = [{"schema": "psy-local-bundle-v1"}] * 501
    with pytest.raises(ValueError, match="1 至 500"):
        _split_bundle_receipts({"id": "p", "studies": []}, "s", oversized)

    c, _, p = client(tmp_path)
    sid = p["studies"][0]["id"]
    prefix = f"/projects/{p['id']}/studies/{sid}"
    with pytest.raises(ValueError, match="1 至 500"):
        c.post(prefix + "/receipts/preview", json={"receipts": oversized})
    with pytest.raises(ValueError, match="1 至 500"):
        c.post(
            prefix + "/receipts",
            json={"revision": p["revision"], "receipts": oversized},
        )
