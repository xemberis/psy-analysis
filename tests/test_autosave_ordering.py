"""用事件控制后台提交顺序，所有工作区都在独立临时目录下。"""
from threading import Event
from types import SimpleNamespace

import pytest

from src.ui import project_panel
from src.utils import autosave, autosave_bg, project_manager as pm


@pytest.fixture
def active(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(pm, "INDEX_FILE", pm.PROJECTS_DIR / "index.json")
    project = pm.create_project("A", initial_workspace={"file_name": "original.csv"})
    state = autosave.FakeSessionState({"file_name": "queued.csv", "questionnaire_design": {"title": "A"}})
    pm.set_active_project(state, project.id)
    return project, state


@pytest.fixture
def paused(active, monkeypatch):
    project, state = active
    started, release = Event(), Event()
    save = autosave_bg._save
    flush = autosave_bg.flush

    def blocked(pid, refs):
        started.set()
        assert release.wait(10)
        return save(pid, refs)

    def finish_on_wait(timeout, *, project_id):
        assert project_id == project.id
        release.set()
        return flush(timeout, project_id=project_id)

    monkeypatch.setattr(autosave_bg, "_save", blocked)
    monkeypatch.setattr(autosave_bg, "flush", finish_on_wait)
    try:
        assert autosave.trigger_autosave(state, lambda: {}, force=True)
        assert started.wait(5)
        yield project, state, release
    finally:
        release.set()
        assert flush(10)[0]


def test_sync_fallback_cannot_be_overwritten_by_earlier_background_save(paused, monkeypatch):
    project, state, release = paused
    monkeypatch.setattr(autosave, "_capture_refs", lambda state: None)
    assert autosave.trigger_autosave(state, lambda: {"file_name": "latest.csv"}, force=True)
    release.set()
    assert autosave.flush_background(project_id=project.id)[0]
    assert pm.load_workspace(project.id)["file_name"] == "latest.csv"
    assert state.get(autosave.SESSION_RECEIPT_KEY) is None


def test_new_session_waits_for_previous_window_before_reading(paused, monkeypatch):
    project, _, _ = paused
    session = {}
    monkeypatch.setattr(project_panel, "st", SimpleNamespace(session_state=session))
    project_panel.ensure_active_project_on_first_visit()
    assert pm.get_active_project_id(session) == project.id
    assert session["file_name"] == "queued.csv"


def test_delete_before_worker_publishes_does_not_recreate_or_report_success(paused):
    project, state, release = paused
    assert pm.delete_project(project.id)
    release.set()
    assert autosave.flush_background(project_id=project.id)[0]
    autosave._drain_background_result(state)
    assert not project.file_path.exists() and pm.get_project(project.id) is None
    assert state.get(autosave.SESSION_LAST_ERROR_KEY)


def test_wait_timeout_neither_restores_old_disk_nor_marks_new_save_successful(paused, monkeypatch):
    project, state, release = paused
    errors = []
    session = {}
    monkeypatch.setattr(project_panel, "st", SimpleNamespace(session_state=session, error=errors.append))
    monkeypatch.setattr(autosave, "_capture_refs", lambda state: None)
    with monkeypatch.context() as patch:
        patch.setattr(autosave_bg, "flush", lambda *a, **kw: (False, 0))
        project_panel.ensure_active_project_on_first_visit()
        assert errors and not session
        assert not autosave.trigger_autosave(state, lambda: {"file_name": "unsaved.csv"}, force=True)
    release.set()
    assert autosave.flush_background(project_id=project.id)[0]
    autosave._drain_background_result(state)
    assert state.get(autosave.SESSION_LAST_ERROR_KEY)
    assert not state.get(autosave.SESSION_LAST_SAVED_LABEL_KEY)
    assert pm.load_workspace(project.id)["file_name"] == "queued.csv"


def test_queued_save_captures_questionnaire_title_and_cannot_settle_new_project(paused):
    project, state, release = paused
    state["questionnaire_design"]["title"] = "B"
    state[autosave.SESSION_LAST_SAVED_LABEL_KEY] = "earlier save in A"
    other = pm.create_project("B", initial_workspace={"file_name": "B.csv"})
    pm.set_active_project(state, other.id)
    assert not state.get(autosave.SESSION_RECEIPT_KEY)
    release.set()
    assert autosave.flush_background(project_id=project.id)[0]
    autosave._drain_background_result(state)
    assert not state.get(autosave.SESSION_LAST_SAVED_LABEL_KEY)
    assert pm.load_workspace(project.id)["questionnaire_design"]["title"] == "A"
    assert pm.load_workspace(other.id)["file_name"] == "B.csv"


def test_failed_submit_is_not_left_pending(active, monkeypatch):
    _, state = active

    def unavailable(*args, **kwargs):
        raise RuntimeError("worker unavailable")

    monkeypatch.setattr(autosave_bg, "submit", unavailable)
    assert not autosave.trigger_autosave(state, lambda: {})
    assert state.get(autosave.SESSION_LAST_ERROR_KEY)
    assert not state.get(autosave.SESSION_RECEIPT_KEY)


@pytest.mark.parametrize("status, expected", [
    ({autosave.SESSION_RECEIPT_KEY: {"ticket": 2}}, "正在保存"),
    ({autosave.SESSION_LAST_ERROR_KEY: "failed"}, "保存失败"),
    ({}, "上次保存"),
])
def test_wizard_badge_prioritizes_current_attempt_over_earlier_success(monkeypatch, status, expected):
    from src.ui import undergrad_wizard

    messages = []
    state = {autosave.SESSION_LAST_SAVED_LABEL_KEY: "earlier", **status}
    column = SimpleNamespace(metric=lambda *args: None, caption=messages.append)
    monkeypatch.setattr(undergrad_wizard, "st", SimpleNamespace(session_state=state, columns=lambda n: [column] * n))
    undergrad_wizard._render_status_badges()
    assert expected in messages[0]
    assert ("earlier" in messages[0]) == (not status)


def test_failed_sync_save_can_be_retried_without_throttling(active, monkeypatch):
    project, state = active
    monkeypatch.setattr(autosave, "BACKGROUND_AUTOSAVE_ENABLED", False)
    assert autosave.trigger_autosave(state, lambda: {"file_name": "old.csv"})
    with monkeypatch.context() as patch:
        patch.setattr(pm, "save_workspace", lambda *args: False)
        assert not autosave.trigger_autosave(state, lambda: {}, force=True)
    assert state.get(autosave.SESSION_LAST_ERROR_KEY)
    assert autosave.trigger_autosave(state, lambda: {"file_name": "retry.csv"})
    assert pm.load_workspace(project.id)["file_name"] == "retry.csv"


def test_missing_project_cannot_transfer_questionnaire_to_another_project(active, monkeypatch):
    project, _ = active
    other = pm.create_project("B")
    session = {pm.ACTIVE_PROJECT_KEY: project.id, "questionnaire_design": {"title": "A"}}
    warnings = []
    monkeypatch.setattr(project_panel, "st", SimpleNamespace(session_state=session, warning=warnings.append))
    assert pm.delete_project(project.id)
    project_panel.ensure_active_project_on_first_visit()
    assert warnings and pm.get_active_project_id(session) == project.id
    assert pm.get_active_project_id(session) != other.id
    assert session["questionnaire_design"] == {"title": "A"}


def test_questionnaire_switch_import_retry_and_recovery_after_deletion(active, monkeypatch):
    """两轮失败分别指向各自的源项目，删除后从下载的快照恢复成独立项目。"""
    from src.utils import workspace
    from src.utils.workspace_transfer import compress_snapshot

    source, _ = active
    other = pm.create_project("乙研究")
    errors, warnings = [], []
    session = {pm.ACTIVE_PROJECT_KEY: source.id, "questionnaire_design": {"title": "问卷初稿"}}
    ui = SimpleNamespace(session_state=session, error=errors.append, warning=warnings.append)
    monkeypatch.setattr(project_panel, "st", ui)
    monkeypatch.setattr(workspace, "st", ui)
    assert pm.rename_project(source.id, "甲研究")
    project_panel.ensure_active_project_on_first_visit()
    payload = compress_snapshot(workspace.build_workspace_snapshot())
    session["questionnaire_design"]["title"] = "甲研究编辑中"
    targets = []
    save = pm.save_workspace

    def fail_once_per_source(pid, ws):
        targets.append(pid)
        return targets.count(pid) > 1 and save(pid, ws)

    monkeypatch.setattr(pm, "save_workspace", fail_once_per_source)
    assert not project_panel._save_active_then_load(other.id)
    assert "甲研究" in errors[-1] and "乙研究" not in errors[-1]
    assert session["questionnaire_design"]["title"] == "甲研究编辑中"
    assert project_panel._save_active_then_load(other.id)
    assert "questionnaire_design" not in session
    session["questionnaire_design"] = {"title": "乙研究编辑中"}
    assert not project_panel.import_as_project(payload, "导入研究")
    assert "乙研究" in errors[-1] and "甲研究" not in errors[-1]
    assert len(pm.list_projects()) == 2
    assert project_panel.import_as_project(payload, "导入研究")
    imported_id = pm.get_active_project_id(session)
    assert targets == [source.id, source.id, other.id, other.id]
    assert session["questionnaire_design"]["title"] == "问卷初稿"
    monkeypatch.setattr(pm, "save_workspace", save)
    for project, title in [(source, "甲研究编辑中"), (other, "乙研究编辑中"), (source, "甲研究编辑中")]:
        assert project_panel._save_active_then_load(project.id)
        assert session["questionnaire_design"]["title"] == title
        assert not session.get(autosave.SESSION_LAST_ERROR_KEY)

    project_panel.ensure_active_project_on_first_visit()
    session["questionnaire_design"]["title"] = "仅在内存的修改"
    backup = compress_snapshot(workspace.build_workspace_snapshot())
    assert pm.delete_project(source.id)
    project_panel.ensure_active_project_on_first_visit()
    assert "甲研究" in warnings[-1]
    assert not project_panel._save_active_then_load(other.id)
    assert "甲研究" in errors[-1] and not source.file_path.exists()
    assert session["questionnaire_design"]["title"] == "仅在内存的修改"

    ui.session_state = {}
    project_panel.ensure_active_project_on_first_visit()
    assert project_panel.import_as_project(backup, "恢复研究")
    assert pm.get_active_project_id(ui.session_state) not in (source.id, imported_id, other.id)
    assert ui.session_state["questionnaire_design"]["title"] == "仅在内存的修改"
    assert pm.load_workspace(other.id)["questionnaire_design"]["title"] == "乙研究编辑中"
    assert pm.load_workspace(imported_id)["questionnaire_design"]["title"] == "问卷初稿"
    assert not source.file_path.exists()
