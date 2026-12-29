"""Protocol snapshots stay research-scoped and out of participant materials."""

import copy
import json
import re

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from src.desk.collection import router
from src.desk.store import ConflictError, Store, new_study


@pytest.fixture
def setup(tmp_path):
    store = Store(tmp_path)
    project = store.create_project("独立方案验证")
    project["studies"].append(new_study("第二项研究"))
    project["literature"] = [
        {
            "id": "paper-a",
            "title": "公开合成研究",
            "authors": ["Example Author"],
            "year": "2026",
            "evidence": "PRIVATE-EVIDENCE-SENTINEL",
            "locator": "表 2",
            "source_level": "fulltext",
            "verified": True,
        }
    ]
    project = store.save(project)

    class Service:
        def __init__(self):
            self.store = store

        def get(self, pid):
            return store.get(pid)

        def mutate(self, pid, revision, fn):
            doc = store.get(pid)
            if doc["revision"] != revision:
                raise ConflictError("项目已更新")
            fn(doc)
            return store.save(doc)

    app = FastAPI()
    app.state.service = Service()
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(_, exc):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def conflict(_, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    return TestClient(app), store, project


def payload(project):
    return {
        "revision": project["revision"],
        "confirmed": True,
        "protocol": {
            "title": "计划一",
            "question": "压力与反应时是否有关？",
            "hypotheses": "PRIVATE-HYPOTHESIS-SENTINEL",
            "sample_rationale": "依据合成先验效应和资源限制，待正式计算。",
            "preregistration": "尚未正式提交",
            "exclusion_criteria": "练习不纳入正式分析，错误与超时分开标记。",
            "variables": [
                {
                    "name": "RT",
                    "role": "因变量",
                    "unit": "毫秒",
                    "definition": "正确正式试次的被试内均值",
                }
            ],
            "literature_refs": ["paper-a"],
        },
    }


def path(p, study=0):
    return f"/projects/{p['id']}/studies/{p['studies'][study]['id']}"


def test_confirm_required_and_immutable_versions_snapshot_sources(setup):
    client, store, p = setup
    body = payload(p)
    body["confirmed"] = False
    assert client.post(path(p) + "/protocols", json=body).status_code == 400
    assert "protocols" not in store.get(p["id"])["studies"][0]
    body["confirmed"] = True
    result = client.post(path(p) + "/protocols", json=body)
    assert result.status_code == 200
    p = result.json()
    first = copy.deepcopy(p["studies"][0]["protocols"][0])
    assert (
        first["version"] == 1
        and first["literature"][0]["evidence"] == "PRIVATE-EVIDENCE-SENTINEL"
    )
    assert first["variables"][0]["unit"] == "毫秒"
    p["literature"][0]["evidence"] = "新的原文证据"
    p = store.save(p)
    body = payload(p)
    body["based_on"] = first["id"]
    body["protocol"]["question"] = "修订问题"
    body["protocol"]["id"] = first["id"]
    p = client.post(path(p) + "/protocols", json=body).json()
    versions = p["studies"][0]["protocols"]
    assert len(versions) == 2 and versions[0] == first
    assert versions[1]["id"] != first["id"] and versions[1]["version"] == 2
    assert versions[1]["based_on"] == first["id"]
    assert versions[1]["literature"][0]["evidence"] == "新的原文证据"
    assert p["studies"][0]["active_protocol_id"] == versions[1]["id"]
    assert "protocols" not in p["studies"][1]


def test_version_conflict_and_missing_literature_do_not_write(setup):
    client, store, p = setup
    body = payload(p)
    p = client.post(path(p) + "/protocols", json=body).json()
    assert client.post(path(p) + "/protocols", json=body).status_code == 409
    p["literature"] = []
    p = store.save(p)
    old = copy.deepcopy(p["studies"][0]["protocols"])
    result = client.post(path(p) + "/protocols", json=payload(p))
    assert result.status_code == 400 and "移除" in result.json()["detail"]
    assert store.get(p["id"])["studies"][0]["protocols"] == old


def test_internal_link_never_enters_participant_config_or_result_contract(setup):
    client, _, p = setup
    p = client.post(path(p) + "/protocols", json=payload(p)).json()
    internal = p["studies"][0]["protocols"][0]
    body = {
        "revision": p["revision"],
        "protocol_id": internal["id"],
        "design": {
            "title": "公开任务名称",
            "kind": "survey",
            "instructions": "请按实际感受作答。",
            "items": [{"id": "Q1", "text": "此刻能否放松？", "min": 1, "max": 5}],
        },
    }
    response = client.post(path(p) + "/designs", json=body)
    assert response.status_code == 200
    p = response.json()
    design = p["studies"][0]["designs"][0]
    assert design["protocol_id"] == internal["id"]
    page = client.get(path(p) + f"/designs/{design['id']}/offline")
    assert page.status_code == 200
    assert "PRIVATE-" not in page.text and internal["id"] not in page.text
    assert "protocol_id" not in page.text and "sample_rationale" not in page.text
    config = json.loads(
        re.search(
            r'id="study-config" type="application/json">(.*?)</script>', page.text, re.S
        ).group(1)
    )
    assert config["design"]["items"][0]["text"] == "此刻能否放松？"
    receipt = {
        "schema": "psy-local-v1",
        "project_id": p["id"],
        "study_id": p["studies"][0]["id"],
        "design_id": design["id"],
        "design_version": design["version"],
        "receipt_id": "receipt-001",
        "participant_id": "participant-001",
        "status": "completed",
        "duration_ms": 1000,
        "answers": {"Q1": 4},
    }
    preview = client.post(path(p) + "/receipts/preview", json={"receipts": [receipt]})
    assert preview.status_code == 200 and preview.json()["accepted"] == 1
    assert "protocol" not in json.dumps(preview.json())


def test_protocol_association_is_scoped_and_survives_backup(setup):
    client, store, p = setup
    p = client.post(path(p) + "/protocols", json=payload(p)).json()
    source = p["studies"][0]["protocols"][0]["id"]
    body = {
        "revision": p["revision"],
        "protocol_id": source,
        "design": {"title": "跨研究测试", "items": [{"id": "Q1", "text": "问题"}]},
    }
    assert client.post(path(p, 1) + "/designs", json=body).status_code == 400
    wrong = payload(p)
    wrong["based_on"] = source
    assert client.post(path(p, 1) + "/protocols", json=wrong).status_code == 400
    restored = store.restore(store.backup(p["id"]))
    assert restored["id"] != p["id"]
    assert restored["studies"][0]["protocols"] == p["studies"][0]["protocols"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", ""),
        ("question", {"not": "text"}),
        ("hypotheses", "x" * 12001),
        ("variables", [{"name": "RT"}, {"name": "RT"}]),
        ("variables", [{"name": "", "unit": "ms"}]),
        ("literature_refs", ["paper-a", "paper-a"]),
    ],
)
def test_invalid_protocol_preserves_project(setup, field, value):
    client, store, p = setup
    body = payload(p)
    body["protocol"][field] = value
    assert client.post(path(p) + "/protocols", json=body).status_code == 400
    assert store.get(p["id"])["revision"] == p["revision"]
