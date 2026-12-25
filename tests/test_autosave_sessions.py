"""阻塞首项，确定性检查其他临时会话的排队、合并与回执。"""
from contextlib import contextmanager
import gc
import threading
import weakref

import pandas as pd

from src.utils import autosave, autosave_bg
from src.utils import project_manager as pm


def _state(project, tag):
    state = autosave.FakeSessionState({"meta": {"tag": tag}})
    pm.set_active_project(state, project)
    return state


def _submit(state):
    return autosave.trigger_autosave(state, lambda: {}, force=True)


@contextmanager
def _queue(monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def capture(project, ws):
        tag = ws["meta"]["tag"]
        calls.append((project, tag))
        if tag == "blocked":
            started.set()
            assert release.wait(timeout=10)
        return tag != "failed"

    assert autosave_bg.flush(10)[0]
    monkeypatch.setattr(pm, "save_workspace", capture)
    try:
        assert _submit(_state("first", "blocked"))
        assert started.wait(timeout=5)
        yield calls
    finally:
        release.set()
        assert autosave_bg.flush(10)[0]


def test_queued_projects_cannot_displace_each_other_or_receive_another_sessions_warning(monkeypatch):
    a, b = _state("a", "initial"), _state("b", "failed")
    with _queue(monkeypatch) as calls:
        assert _submit(a) and _submit(b)
        a["meta"] = {"tag": "latest"}
        assert _submit(a)
    assert calls == [("first", "blocked"), ("b", "failed"), ("a", "latest")]
    autosave._drain_background_result(b)
    autosave._drain_background_result(a)
    assert a.get(autosave.SESSION_LAST_SAVED_LABEL_KEY) and not a.get(autosave.SESSION_LAST_ERROR_KEY)
    assert b.get(autosave.SESSION_LAST_ERROR_KEY) and not b.get(autosave.SESSION_LAST_SAVED_LABEL_KEY)
    assert b.get(autosave.SESSION_LAST_SAVE_KEY) is None


def test_same_project_different_tabs_keep_distinct_save_status(monkeypatch):
    a, b = _state("project", "failed"), _state("project", "saved")
    with _queue(monkeypatch) as calls:
        assert _submit(a) and _submit(b)
    assert calls[-2:] == [("project", "failed"), ("project", "saved")]
    autosave._drain_background_result(a)
    autosave._drain_background_result(b)
    assert a.get(autosave.SESSION_LAST_ERROR_KEY)
    assert b.get(autosave.SESSION_LAST_SAVED_LABEL_KEY)


def test_project_flush_waits_only_for_its_active_and_pending_writes(monkeypatch):
    pending = _state("second", "queued")
    with _queue(monkeypatch):
        assert _submit(pending)
        assert not autosave.flush_background(timeout=0, project_id="first")[0]
        assert not autosave.flush_background(timeout=0, project_id="second")[0]
        assert autosave.flush_background(timeout=0, project_id="other")[0]
        assert not autosave.flush_background(timeout=0)[0]
    assert autosave.flush_background(timeout=0, project_id="second")[0]


def test_full_queue_rejects_new_work_without_discarding_accepted_saves(monkeypatch):
    a, b = _state("a", "accepted"), _state("b", "rejected")
    monkeypatch.setattr(autosave_bg, "MAX_PENDING_SAVES", 1)
    with _queue(monkeypatch) as calls:
        assert _submit(a)
        assert not _submit(b)
        a["meta"] = {"tag": "newest"}
        assert _submit(a)
    assert calls == [("first", "blocked"), ("a", "newest")]
    assert "队列已满" in b.get(autosave.SESSION_LAST_ERROR_KEY)
    assert b.get(autosave.SESSION_LAST_SAVE_KEY) is None


def test_worker_releases_data_during_idle_and_ignores_foreign_result(monkeypatch):
    a = _state("a", "failed")
    a["df"] = pd.DataFrame({"score": [2, 4, 5]})
    original = weakref.ref(a["df"])
    with _queue(monkeypatch):
        assert _submit(a)
        a.pop("df")
        assert original() is not None
    gc.collect()
    assert original() is None
    pm.set_active_project(a, "b")
    autosave._drain_background_result(a)
    assert not a.get(autosave.SESSION_LAST_ERROR_KEY)


def test_unsafe_switch_is_not_reported_as_flushed_when_worker_is_unavailable(monkeypatch):
    def failure(timeout):
        raise OSError("synthetic")
    monkeypatch.setattr(autosave_bg, "flush", failure)
    assert autosave.flush_background() == (False, 0.0)
