"""Worker preparation must not touch projects, claim tasks or cache results."""

import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import pytest
from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.store import Store
from src.desk.worker import ComputeQueue


def wait_for(predicate):
    limit = time.monotonic() + 60
    while time.monotonic() < limit:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("worker did not reach the expected state")


def test_result_waiter_wakes_on_commit_and_never_returns_another_project(
    tmp_path, monkeypatch
):
    store = Store(tmp_path)
    project, other = store.create_project("研究一"), store.create_project("研究二")
    waiting = Event()
    wait = store._committed.wait

    def observe_wait(timeout):
        waiting.set()
        return wait(timeout=timeout)

    monkeypatch.setattr(store._committed, "wait", observe_wait)
    args = (project["id"], project["revision"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(store.wait_for_change, *args)
        assert waiting.wait(timeout=2)
        store.save(other)
        assert first.result(timeout=1.5) is None
        waiting.clear()
        second = pool.submit(store.wait_for_change, *args)
        assert waiting.wait(timeout=2)
        saved = store.save({**project, "name": "已完成的研究"})
        assert second.result(timeout=1.5) == saved == store.get(project["id"])
    # Also catch a commit that landed before the browser subscribed.
    waiting.clear()
    assert store.wait_for_change(*args) == saved
    assert not waiting.is_set()


def test_ready_worker_reused_for_real_run(tmp_path):
    origin = "http://127.0.0.1:8158"
    app = create_app(tmp_path / "desk", origin=origin, ticket="synthetic")
    with TestClient(
        app, base_url=origin, headers={"X-Psy-Client": "desktop"}
    ) as client:
        assert client.post("/v1/compute/prepare").status_code == 401
        client.post(
            "/v1/session", headers={"X-Psy-Ticket": "synthetic"}, json={}
        ).raise_for_status()
        queue = app.state.service.queue
        assert client.get("/v1/compute/status").json() == {
            "state": "idle",
            "active": False,
        }
        assert client.post("/v1/compute/prepare").is_success
        wait_for(lambda: queue.status()["state"] == "ready")
        worker = queue.process
        assert worker and worker.is_alive()
        for _ in range(3):
            assert client.post("/v1/compute/prepare").is_success
        assert client.get("/v1/projects").json()["projects"] == []
        p = client.post("/v1/demo").json()
        study = p["studies"][0]
        ds = study["datasets"][0]
        assert not study["runs"]
        url = f"/v1/projects/{p['id']}"
        body = dict(
            revision=p["revision"],
            dataset_id=ds["id"],
            version_id=ds["active_version_id"],
            plan=dict(
                method="pearson",
                variables=["压力得分", "睡眠时长"],
                groups=[],
                options={},
            ),
            request_id="demo-ready-001",
        )
        response = client.post(url + f"/studies/{study['id']}/runs", json=body)
        assert response.is_success, response.text[:250]

        def result():
            return client.get(url).json()["studies"][0]["runs"][0]

        wait_for(lambda: result()["status"] not in ("queued", "running"))
        run = result()
        assert run["status"] == "success", run.get("error")
        assert run["result"]["n"] == 80
        assert "-0.626" in str(run["result"]["tables"])
        assert queue.process is worker and worker.is_alive()
    assert not queue.thread.is_alive() and queue.process is None


def test_close_during_preparation_never_claims_or_writes(tmp_path):
    events = []
    queue = ComputeQueue(
        tmp_path, lambda *args: events.append(args), lambda *args: events.append(args)
    )
    try:
        for _ in range(20):
            queue.prepare()
        wait_for(lambda: queue.process is not None)
    finally:
        queue.close()
    assert not events and not queue.thread.is_alive()
    assert queue.process is None and queue.status()["state"] == "idle"


@pytest.mark.parametrize("compressed", [False, True])
def test_original_is_verified_and_not_in_study_only_backup(tmp_path, compressed):
    from src.utils.workspace_transfer import compress_snapshot

    source = {
        "_schema": "v3.5",
        "undergrad_wizard_data": {"title": "实验一", "method_text": "手写方法段"},
    }
    payload = compress_snapshot(source) if compressed else json.dumps(source).encode()
    origin = "http://127.0.0.1:8158"
    app = create_app(tmp_path / "desk", origin=origin, ticket="demo")
    with TestClient(
        app, base_url=origin, headers={"X-Psy-Client": "desktop"}
    ) as client:
        client.post(
            "/v1/session", headers={"X-Psy-Ticket": "demo"}, json={}
        ).raise_for_status()
        response = client.post("/v1/legacy", files={"file": ("old", payload)})
        response.raise_for_status()
        p = response.json()
        base = "/v1/projects/" + p["id"]
        body = {"revision": p["revision"]}
        original = client.post(base + "/legacy-original", json=body)
        assert original.content == payload
        assert original.headers["content-type"] == (
            "application/zip" if compressed else "application/json"
        )
        assert (
            client.post(
                base + "/legacy-original", json={"revision": p["revision"] + 1}
            ).status_code
            == 409
        )
        assert (
            client.get(base, params={"known_revision": p["revision"]}).content
            == b"null"
        )
        assert (
            client.get(base, params={"known_revision": p["revision"] - 1}).json() == p
        )
        for suffix in ("", "/studies/" + p["studies"][0]["id"]):
            data = client.get(base + suffix + "/backup").content
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                doc = json.loads(z.read("project.json"))
                assert ("legacy_workspace" in doc["studies"][0]) == (not suffix)
                assert ("legacy-original.bin" in z.namelist()) == (not suffix)
                if suffix:
                    assert "手写方法段" not in str(doc)
                else:
                    assert z.read("legacy-original.bin") == payload
        f = tmp_path / "desk" / p["id"] / "legacy-original.bin"
        f.write_bytes(payload + b" ")
        assert client.post(base + "/legacy-original", json=body).status_code == 422


def test_end_escalates_to_kill_and_closes_pipe_when_worker_ignores_terminate():
    events = []

    class StubbornProcess:
        pid = 42424

        def __init__(self):
            self._alive = True

        def is_alive(self):
            return self._alive

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")
            self._alive = False

        def join(self, timeout=None):
            events.append(("join", timeout))

        def close(self):
            assert not self._alive, "close() must not be called while alive"
            events.append("close")

    class StubPipe:
        def close(self):
            events.append("pipe.close")

    queue = object.__new__(ComputeQueue)
    queue._ready = object()
    queue.process = StubbornProcess()
    queue.pipe = StubPipe()

    queue._end()

    assert events == [
        "terminate",
        ("join", 3),
        "kill",
        ("join", 1),
        "close",
        "pipe.close",
    ]
    assert queue.process is None
    assert queue.pipe is None
    assert queue._ready is None


def test_location_json_bounded_read_atomic_write_and_symlink_guard(tmp_path, monkeypatch):
    from src.desk import api as desk_api

    origin = "http://127.0.0.1:8159"
    root = tmp_path / "desk"
    app = create_app(root, origin=origin, ticket="loc")
    with TestClient(
        app, base_url=origin, headers={"X-Psy-Client": "desktop"}
    ) as client:
        client.post(
            "/v1/session", headers={"X-Psy-Ticket": "loc"}, json={}
        ).raise_for_status()

        # 1. Atomic write & normal read
        payload = {"pid": "proj_1", "sid": "study_1", "page": "data"}
        assert client.post("/v1/location", json=payload).status_code == 200
        assert client.get("/v1/projects").json()["location"] == payload

        # 2. Oversized location.json (> 4096 bytes) is ignored cleanly
        cursor = root / "location.json"
        cursor.write_bytes(b" " * 5000 + json.dumps(payload).encode("utf-8"))
        assert "location" not in client.get("/v1/projects").json()

        # 3. Symlinked location.json is ignored on read and rejected (503) on write
        cursor.write_text(json.dumps(payload), encoding="utf-8")
        monkeypatch.setattr(desk_api, "_is_link", lambda p: p == cursor)
        assert "location" not in client.get("/v1/projects").json()
        assert client.post("/v1/location", json=payload).status_code == 503
