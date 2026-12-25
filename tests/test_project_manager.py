"""项目管理核心测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils import project_manager as pm


@pytest.fixture
def temp_projects(tmp_path, monkeypatch):
    """重定向 PROJECTS_DIR 到 tmp_path，测试隔离。"""
    monkeypatch.setattr(pm, "PROJECTS_DIR", tmp_path)
    monkeypatch.setattr(pm, "INDEX_FILE", tmp_path / "index.json")
    yield tmp_path


def test_list_empty_when_no_index(temp_projects):
    assert pm.list_projects() == []


def test_overlapping_sidebar_read_and_save_release_process_lock(temp_projects, monkeypatch):
    """让保存先退出、后来的读操作再退出，复现页面重绘撞上后台保存的顺序。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident
    from src.utils import instance_lock

    project = pm.create_project("project")
    writer = get_ident()
    reader_waiting, saved = Event(), Event()
    lock, write = pm._IO_LOCK, pm._atomic_write_json

    class ReadGate:
        def __enter__(self):
            if get_ident() != writer:
                reader_waiting.set()
                assert saved.wait(5)
            return lock.__enter__()

        def __exit__(self, *args):
            return lock.__exit__(*args)

    readers = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        def overlap(path, data, **options):
            if path == project.file_path and not readers:
                readers.append(pool.submit(pm.list_projects))
                assert reader_waiting.wait(5)
            return write(path, data, **options)

        monkeypatch.setattr(pm, "_IO_LOCK", ReadGate())
        monkeypatch.setattr(pm, "_atomic_write_json", overlap)
        try:
            assert pm.save_workspace(project.id, {"version": 1})
        finally:
            saved.set()
        assert readers[0].result(timeout=5)[0].id == project.id
    lock_path = temp_projects / instance_lock.LOCK_FILENAME
    assert not lock_path.exists()
    assert str(lock_path) not in instance_lock._depth_by_path
    assert pm.save_workspace(project.id, {"version": 2})
    assert pm.load_workspace(project.id) == {"version": 2}


def test_create_project_returns_with_id_and_files(temp_projects):
    proj = pm.create_project("毕业论文")
    assert proj.id
    assert proj.name == "毕业论文"
    assert proj.created_at != ""
    assert proj.file_path.exists()  # 工作区文件已创建
    assert (temp_projects / "index.json").exists()


def test_create_empty_name_falls_back_to_default(temp_projects):
    proj = pm.create_project("   ")
    assert proj.name == "未命名项目"


def test_create_multiple_projects_listed_in_recency_order(temp_projects, monkeypatch):
    monkeypatch.setattr(pm, "_now_str", lambda: "2026-12-12 08:12:15")
    p1 = pm.create_project("项目1")
    p2 = pm.create_project("项目2")
    assert [p.id for p in pm.list_projects()] == [p2.id, p1.id]
    pm.touch_project(p1.id)  # p1 重新成为最近访问

    listed = pm.list_projects()
    assert len(listed) == 2
    assert listed[0].id == p1.id  # 最近访问在前


def test_missing_index_recovers_only_native_ids_without_modifying_workspaces(temp_projects):
    original = pm.create_project("找回", initial_workspace={"proof": "retained", "_schema": "v3.5"})
    before = original.file_path.read_bytes()
    pm.INDEX_FILE.unlink()
    (temp_projects / "user-settings.json").write_text("{}")
    projects = pm.list_projects()
    assert len(projects) == 1 and projects[0].id == original.id
    assert pm.load_workspace(original.id)["proof"] == "retained"
    assert original.file_path.read_bytes() == before
    assert not list(temp_projects.glob("index.corrupt*"))


def test_transient_index_read_failure_never_quarantines_or_rewrites_index(temp_projects, monkeypatch):
    import builtins

    project = pm.create_project("保留名称")
    before = pm.INDEX_FILE.read_bytes()
    real_open = builtins.open

    def locked(path, *args, **kwargs):
        if path == pm.INDEX_FILE:
            raise PermissionError("occupied")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", locked)
        with pytest.raises(PermissionError):
            pm.list_projects()
    assert pm.INDEX_FILE.read_bytes() == before and not list(temp_projects.glob("index.corrupt*"))
    assert pm.get_project(project.id).name == "保留名称"


def test_renaming_and_updating_note_are_a_single_index_change(temp_projects, monkeypatch):
    original = pm.create_project("原名")
    before = original.file_path.read_bytes()
    write, updates = pm._write_index, []
    monkeypatch.setattr(pm, "_write_index", lambda data: updates.append(data) or write(data))
    assert pm.update_project_details(original.id, "  新研究 ", "第一组")
    assert len(updates) == 1
    assert pm.get_project(original.id).name == "新研究"
    assert pm.get_project(original.id).note == "第一组"
    assert original.file_path.read_bytes() == before


@pytest.mark.parametrize("stage", ["index", "workspace"])
def test_interrupted_delete_keeps_original_and_index(temp_projects, monkeypatch, stage):
    original = pm.create_project("不可丢失")
    before = original.file_path.read_bytes()
    metadata = pm.INDEX_FILE.read_bytes()
    unlink = Path.unlink

    def failure(*args, **kwargs):
        raise PermissionError("occupied")

    if stage == "index":
        monkeypatch.setattr(pm, "_write_index", failure)
    else:
        def blocked(path, *args, **kwargs):
            if path == original.file_path:
                failure()
            return unlink(path, *args, **kwargs)
        monkeypatch.setattr(Path, "unlink", blocked)
    with pytest.raises(PermissionError):
        pm.delete_project(original.id)
    assert original.file_path.read_bytes() == before and pm.INDEX_FILE.read_bytes() == metadata
    assert pm.get_project(original.id).name == "不可丢失"


def test_abnormal_index_entries_cannot_become_workspace_paths(temp_projects):
    project = pm.create_project("仍可恢复")
    pm.INDEX_FILE.write_text(json.dumps([project.to_dict(), {"id": "../other", "name": "坏条目"}]))
    assert [p.id for p in pm.list_projects()] == [project.id]
    assert pm.get_project(project.id).name == "仍可恢复"
    assert len(list(temp_projects.glob("index.corrupt.*.bak"))) == 1
    assert pm.get_project("../other") is None


def test_get_project_returns_none_for_unknown_id(temp_projects):
    assert pm.get_project("nonexistent") is None


def test_rename_project(temp_projects):
    p = pm.create_project("原名")
    assert pm.rename_project(p.id, "新名")
    assert pm.get_project(p.id).name == "新名"


def test_rename_with_empty_name_fails(temp_projects):
    p = pm.create_project("原名")
    assert not pm.rename_project(p.id, "  ")


def test_delete_project_removes_index_and_file(temp_projects):
    p = pm.create_project("待删")
    assert p.file_path.exists()
    assert pm.delete_project(p.id)
    assert pm.get_project(p.id) is None
    assert not p.file_path.exists()


def test_copy_project_duplicates_workspace_data(temp_projects):
    p1 = pm.create_project("原始")
    pm.save_workspace(p1.id, {"_schema": "v2.9", "file_name": "data.csv", "marker": "abc"})

    p2 = pm.copy_project(p1.id)
    assert p2 is not None
    assert p2.id != p1.id
    assert "副本" in p2.name

    ws = pm.load_workspace(p2.id)
    assert ws["marker"] == "abc"


def test_save_and_load_workspace_round_trip(temp_projects):
    p = pm.create_project("RT")
    ws = {
        "_schema": "v2.9",
        "df_b64": "abc",
        "figure_collection": [{"figure_id": "x"}],
    }
    assert pm.save_workspace(p.id, ws)
    loaded = pm.load_workspace(p.id)
    assert loaded["df_b64"] == "abc"
    assert loaded["figure_collection"][0]["figure_id"] == "x"


def test_save_workspace_to_nonexistent_project_fails(temp_projects):
    assert not pm.save_workspace("nonexistent", {"x": 1})


def test_failed_atomic_save_keeps_previous_workspace(temp_projects, monkeypatch):
    p = pm.create_project("atomic")
    assert pm.save_workspace(p.id, {"marker": "before"})

    def fail_replace(_src, _dst):
        raise OSError("disk interrupted")

    monkeypatch.setattr(pm.os, "replace", fail_replace)
    assert not pm.save_workspace(p.id, {"marker": "after"})
    assert pm.load_workspace(p.id)["marker"] == "before"
    assert list(temp_projects.glob(".*.tmp")) == []


@pytest.mark.parametrize("blocked", ["index", "workspace"])
def test_partial_save_failure_keeps_data_and_project_order(temp_projects, monkeypatch, blocked):
    project = pm.create_project("研究", initial_workspace={"rows": [1]})
    pm.create_project("另一个")
    before = {p: p.read_bytes() for p in (project.file_path, pm.INDEX_FILE)}
    replace = pm.os.replace

    def block_one(source, target):
        if target == (pm.INDEX_FILE if blocked == "index" else project.file_path):
            raise PermissionError("locked")
        replace(source, target)

    monkeypatch.setattr(pm.os, "replace", block_one)
    assert not pm.save_workspace(project.id, {"rows": [2]})
    assert {p: p.read_bytes() for p in before} == before
    assert not list(temp_projects.glob(".*.tmp"))


def test_corrupt_index_is_quarantined_and_workspaces_are_recovered(temp_projects):
    first = pm.create_project("项目一")
    second = pm.create_project("项目二")
    pm.save_workspace(first.id, {"marker": "first"})
    pm.save_workspace(second.id, {"marker": "second"})
    (temp_projects / "index.json").write_text("{broken", encoding="utf-8")

    recovered = pm.list_projects()

    assert {project.id for project in recovered} == {first.id, second.id}
    assert all("恢复的项目" in project.name for project in recovered)
    assert len(list(temp_projects.glob("index.corrupt.*.bak"))) == 1
    assert pm.load_workspace(first.id)["marker"] == "first"

    third = pm.create_project("项目三")
    assert {project.id for project in pm.list_projects()} == {first.id, second.id, third.id}


def test_update_note(temp_projects):
    p = pm.create_project("p", note="原备注")
    assert pm.update_note(p.id, "新备注")
    assert pm.get_project(p.id).note == "新备注"


def test_session_state_active_project(temp_projects):
    fake_state = {}
    p = pm.create_project("active")
    pm.set_active_project(fake_state, p.id)
    assert pm.get_active_project_id(fake_state) == p.id
    assert pm.get_active_project(fake_state).id == p.id


def test_active_project_returns_none_when_unset(temp_projects):
    assert pm.get_active_project_id({}) is None
    assert pm.get_active_project({}) is None


def test_migrate_legacy_autosave_creates_project(tmp_path, monkeypatch):
    """v3.0 autosave.json → v3.1 项目。"""
    # 设置自定义 home
    home = tmp_path / "fake_home"
    psy_dir = home / ".psy_analysis"
    psy_dir.mkdir(parents=True)

    # 模拟旧 autosave 文件
    legacy = psy_dir / "autosave.json"
    legacy.write_text(
        json.dumps({"_schema": "v2.9", "file_name": "old.csv"}, ensure_ascii=False),
        encoding="utf-8",
    )
    legacy_meta = psy_dir / "autosave_meta.json"
    legacy_meta.write_text("{}", encoding="utf-8")

    # 重定向所有路径到自定义 home
    monkeypatch.setattr(pm.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(pm, "PROJECTS_DIR", psy_dir / "projects")
    monkeypatch.setattr(pm, "INDEX_FILE", psy_dir / "projects" / "index.json")

    proj = pm.migrate_legacy_autosave()
    assert proj is not None
    assert "自动恢复" in proj.name or "未命名" in proj.name
    # 旧文件应已清除
    assert not legacy.exists()
    # 工作区数据应能加载
    ws = pm.load_workspace(proj.id)
    assert ws["file_name"] == "old.csv"


@pytest.mark.parametrize("stage", ["workspace", "index"])
def test_import_and_migration_fail_without_publishing_a_blank_project(tmp_path, monkeypatch, stage):
    root = tmp_path / "projects"
    monkeypatch.setattr(pm, "PROJECTS_DIR", root)
    monkeypatch.setattr(pm, "INDEX_FILE", root / "index.json")
    existing = pm.create_project("已有项目")
    payload = {"_schema": "v2.9", "file_name": "synthetic.csv"}
    legacy = tmp_path / "autosave.json"
    legacy.write_text(json.dumps(payload))
    before = {p.name: p.read_bytes() for p in root.glob("*.json")}
    original = pm._atomic_write_json

    def broken(path, data, **options):
        if (path == pm.INDEX_FILE) == (stage == "index"):
            raise OSError("simulated write failure")
        return original(path, data, **options)

    monkeypatch.setattr(pm, "_atomic_write_json", broken)
    with pytest.raises(OSError, match="simulated write failure"):
        pm.migrate_legacy_autosave()
    assert json.loads(legacy.read_text()) == payload
    with pytest.raises(OSError, match="simulated write failure"):
        pm.create_project("手动导入", initial_workspace=payload)
    assert [p.id for p in pm.list_projects()] == [existing.id]
    assert {p.name: p.read_bytes() for p in root.glob("*.json")} == before


def test_copy_corrupt_project_does_not_create_a_blank_placeholder(temp_projects):
    source = pm.create_project("源项目")
    source.file_path.write_bytes(b"{broken")
    with pytest.raises(ValueError, match="未创建副本"):
        pm.copy_project(source.id)
    assert source.file_path.read_bytes() == b"{broken"
    assert [p.id for p in pm.list_projects()] == [source.id]


def test_migrate_legacy_returns_none_when_no_legacy(tmp_path, monkeypatch):
    home = tmp_path / "no_legacy"
    home.mkdir()
    monkeypatch.setattr(pm.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(pm, "PROJECTS_DIR", home / "projects")
    monkeypatch.setattr(pm, "INDEX_FILE", home / "projects" / "index.json")
    assert pm.migrate_legacy_autosave() is None
