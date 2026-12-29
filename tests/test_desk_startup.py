"""Launch-time preparation, with real subprocesses and no participant data."""

import time
from threading import Event

from src.desk import worker
from src.desk.launcher import local_app
from src.desk.store import Store


def wait_until(predicate, seconds=45):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("worker did not reach the expected state")


def test_local_launcher_prepares_before_navigation_and_releases_if_unused(
    tmp_path, monkeypatch
):
    queues = []
    init = worker.ComputeQueue.__init__

    def observe(self, *args, **kwargs):
        init(self, *args, **kwargs)
        queues.append(self)

    monkeypatch.setattr(worker.ComputeQueue, "__init__", observe)
    root = tmp_path / "desk"
    with local_app(root) as (_, server):
        (queue,) = queues
        assert queue.status()["state"] in {"preparing", "ready"}
        wait_until(lambda: queue.status()["state"] == "ready")
        assert queue.process.is_alive()
        assert not queue.status()["active"]
        assert Store(root).list_projects() == []
        monkeypatch.setattr(worker, "_STARTUP_IDLE_SECONDS", 0)
        wait_until(lambda: queue.process is None, seconds=8)
        assert queue.status() == {"state": "idle", "active": False}
        assert Store(root).list_projects() == []
    assert not server.is_alive() and not queue.thread.is_alive()


def test_opening_data_during_startup_keeps_the_same_worker(tmp_path, monkeypatch):
    starting, proceed, idle_checked = Event(), Event(), Event()
    queue = worker.ComputeQueue(tmp_path, None, None)
    start = queue._start
    expired = queue._expired

    def delay_start(**kwargs):
        starting.set()
        assert proceed.wait(10)
        start(**kwargs)

    def check_expiry():
        answer = expired()
        if queue.status()["state"] == "ready":
            idle_checked.set()
        return answer

    monkeypatch.setattr(worker, "_STARTUP_IDLE_SECONDS", 0)
    monkeypatch.setattr(queue, "_start", delay_start)
    monkeypatch.setattr(queue, "_expired", check_expiry)
    try:
        queue.prepare(startup=True)
        assert starting.wait(3)
        queue.prepare()
        proceed.set()
        wait_until(lambda: queue.status()["state"] == "ready")
        process = queue.process
        assert idle_checked.wait(5)
        assert process is queue.process and process.is_alive()
        assert queue.jobs.empty()
        monkeypatch.setattr(worker, "_IDLE_SECONDS", 0)
        wait_until(lambda: queue.process is None, seconds=8)
    finally:
        proceed.set()
        queue.close()
    assert not queue.thread.is_alive()
