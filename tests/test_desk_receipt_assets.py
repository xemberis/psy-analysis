"""Failure containment for files written by one offline receipt request."""

import os
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from src.desk.store import Store
from tests.test_desk_identity_lineage import desk
from tests.test_desk_receipt_batch import _bundle


def _references(project):
    return {
        v["asset"] for study in project["studies"] for dataset in study["datasets"]
        for v in dataset["versions"]
    }


def _setup(desk):
    client, store, project, base, edit = desk
    edit("/receipts", receipts=[_bundle(project, 8)["experiment_receipt"]])
    pid = project["id"]
    adjacent = store.put_frame(pid, pd.DataFrame({"other": [17]}))
    originals = _references(project) | {adjacent}
    contents = {aid: store._asset_path(pid, aid).read_bytes() for aid in originals}
    request = dict(revision=project["revision"], receipts=[_bundle(project, 0)])
    return client, store, pid, base, request, contents


def _assert_unrelated_intact(store, pid, contents):
    assert {aid: store._asset_path(pid, aid).read_bytes() for aid in contents} == contents


def _assert_unindexed(store, pid, paths):
    con = store._db(pid)
    try:
        for path in paths:
            assert con.execute("SELECT 1 FROM assets WHERE id=?", (path.stem,)).fetchone() is None
    finally:
        con.close()


@pytest.mark.parametrize("fault", ["write-1", "write-2", "before-save", "after-save"])
def test_receipt_fault_cleans_uncommitted_assets_and_preserves_committed_files(desk, monkeypatch, fault):
    client, store, pid, base, request, contents = _setup(desk)
    before = deepcopy(store.get(pid))
    directory = store._asset_path(pid, next(iter(contents))).parent
    parquet, save, replace, open_path = pd.DataFrame.to_parquet, store.save, os.replace, Path.open
    published, temporary = set(), []

    def write_frame(frame, path, *args, **kwargs):
        temporary.append(Path(path) if isinstance(path, (str, os.PathLike)) else path)
        parquet(frame, path, *args, **kwargs)
        if fault == f"write-{len(temporary)}":
            raise OSError("synthetic parquet write failure")

    def capture_replace(src, dest):
        replace(src, dest)
        path = Path(dest)
        if path.parent == directory and path.suffix == ".parquet":
            published.add(path)

    def capture_exclusive(path, mode="r", *args, **kwargs):
        result = open_path(path, mode, *args, **kwargs)
        if mode == "xb" and path.parent == directory and path.suffix == ".parquet":
            published.add(path)
        return result

    def save_project(value):
        if fault == "before-save":
            raise ValueError("synthetic failure before project save")
        result = save(value)
        if fault == "after-save":
            raise ValueError("synthetic failure after project save")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", write_frame)
        patch.setattr(os, "replace", capture_replace)
        patch.setattr(Path, "open", capture_exclusive)
        patch.setattr(store, "save", save_project)
        response = client.post(base + "/receipts", json=request)
    assert response.status_code == 422
    assert all(
        (not stream.exists() or stream in published) if isinstance(stream, Path) else stream.closed
        for stream in temporary
    )
    _assert_unrelated_intact(store, pid, contents)
    if fault == "after-save":
        assert len(published) == 2 and all(path.is_file() for path in published)
        assert _references(store.get(pid)) - _references(before) == {path.stem for path in published}
        assert client.post(base + "/receipts", json=request).status_code == 409
        preview = client.post(base + "/receipts/preview", json=request).json()
        assert (preview["accepted"], preview["duplicates"]) == (0, 1)
    else:
        assert store.get(pid) == before
        assert all(not path.exists() for path in published)
        _assert_unindexed(store, pid, published)
        assert client.post(base + "/receipts", json=request).status_code == 200
        assert len(_references(store.get(pid)) - _references(before)) == 2
        _assert_unrelated_intact(store, pid, contents)


@pytest.mark.parametrize("slot", [1, 2])
def test_receipt_publication_failure_rolls_back_files_and_index(desk, monkeypatch, slot):
    client, store, pid, base, request, contents = _setup(desk)
    before = store.get(pid)
    published = []
    sync, open_path = os.fsync, Path.open

    def track_open(path, mode="r", *args, **kwargs):
        file = open_path(path, mode, *args, **kwargs)
        if mode == "xb" and path.suffix == ".parquet":
            published.append(path)
        return file

    def fail_sync(fd):
        if len(published) == slot:
            raise OSError("synthetic failure while publishing a receipt file")
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track_open)
        patch.setattr(os, "fsync", fail_sync)
        response = client.post(base + "/receipts", json=request)
    assert response.status_code == 422
    assert len(published) == slot
    assert all(not path.exists() for path in published)
    _assert_unindexed(store, pid, published)
    assert store.get(pid) == before
    _assert_unrelated_intact(store, pid, contents)
    assert client.post(base + "/receipts", json=request).status_code == 200


def test_receipt_does_not_remove_a_replaced_file(desk, monkeypatch):
    client, store, pid, base, request, contents = _setup(desk)
    before = store.get(pid)
    publish = store._publish_receipt_file
    published = []
    replacement = b"synthetic file installed by another writer"

    def replace_second(project_id, asset, stream, metadata, owned):
        publish(project_id, asset, stream, metadata, owned)
        path = store._asset_path(pid, asset)
        published.append(path)
        if len(published) == 2:
            path.rename(path.with_suffix(".moved"))
            path.write_bytes(replacement)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_publish_receipt_file", replace_second)
        response = client.post(base + "/receipts", json=request)
    assert response.status_code == 422
    assert store.get(pid) == before
    first, second = published
    assert not first.exists()
    assert second.read_bytes() == replacement and second.with_suffix(".moved").is_file()
    _assert_unindexed(store, pid, published)
    _assert_unrelated_intact(store, pid, contents)


def test_receipt_revision_conflict_preserves_an_adjacent_store_write(desk, monkeypatch):
    client, store, pid, base, request, contents = _setup(desk)
    original = store.get(pid)
    save = store.save
    adjacent_store = Store(store.root)
    adjacent = []

    def save_with_interleaved_write(project):
        aid = adjacent_store.put_frame(pid, pd.DataFrame({"concurrent": [19]}))
        adjacent.append(aid)
        latest = adjacent_store.get(pid)
        latest["name"] = "相邻写入"
        adjacent_store.save(latest)
        return save(project)

    with monkeypatch.context() as patch:
        patch.setattr(store, "save", save_with_interleaved_write)
        response = client.post(base + "/receipts", json=request)
    assert response.status_code == 409
    current = store.get(pid)
    assert current["name"] == "相邻写入" and current["collection_receipts"] == original["collection_receipts"]
    assert _references(current) == _references(original)
    assert store.frame(pid, adjacent[0])["concurrent"].tolist() == [19]
    _assert_unrelated_intact(store, pid, contents)
    request["revision"] = current["revision"]
    assert client.post(base + "/receipts", json=request).status_code == 200
    assert store.frame(pid, adjacent[0])["concurrent"].tolist() == [19]


@pytest.mark.parametrize("sqlite_committed", [False, True])
def test_receipt_keeps_files_when_the_commit_outcome_is_unknown(desk, monkeypatch, sqlite_committed):
    client, store, pid, base, request, contents = _setup(desk)
    before = store.get(pid)
    publish, save, db = store._publish_receipt_file, store.save, store._db
    paths = []

    class UncertainCommit:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, attr):
            return getattr(self.connection, attr)

        def commit(self):
            if sqlite_committed:
                self.connection.commit()
            raise OSError("synthetic error on commit")

    def track_publish(project_id, asset, stream, metadata, owned):
        publish(project_id, asset, stream, metadata, owned)
        paths.append(store._asset_path(pid, asset))

    def save_with_uncertain_commit(project):
        with monkeypatch.context() as patch:
            patch.setattr(store, "_db", lambda project_id: UncertainCommit(db(project_id)))
            return save(project)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_publish_receipt_file", track_publish)
        patch.setattr(store, "save", save_with_uncertain_commit)
        response = client.post(base + "/receipts", json=request)
    assert response.status_code == 503
    assert len(paths) == 2 and all(path.is_file() for path in paths)
    current = store.get(pid)
    if sqlite_committed:
        assert _references(current) - _references(before) == {path.stem for path in paths}
        assert client.post(base + "/receipts", json=request).status_code == 409
    else:
        assert current == before
        _assert_unindexed(store, pid, paths)
        assert client.post(base + "/receipts", json=request).status_code == 200
    _assert_unrelated_intact(store, pid, contents)


def test_receipt_auto_recipe_can_read_the_pending_asset(desk):
    client, store, project, base, edit = desk
    edit("/receipts", receipts=[_bundle(project, 8)["experiment_receipt"]])
    dataset = project["studies"][0]["datasets"][0]
    edit("/recipes", dataset_id=dataset["id"], version_id=dataset["active_version_id"],
         name="反应时摘要", plan={"method": "descriptive", "variables": ["rt_ms"]})
    response = client.post(f"/v1/projects/{project['id']}/mode", json={
        "revision": project["revision"], "mode": "auto",
    })
    assert response.status_code == 200, response.text
    project.update(response.json())
    interrupted = _bundle(project, 0, interrupted=True)["experiment_receipt"]
    edit("/receipts", receipts=[interrupted])
    saved = project["studies"][0]
    assert not saved["runs"]
    assert saved["recipes"][0]["notice"].startswith(("本次回收含中断记录", "字段类型或处理规则发生变化"))
    assert store.frame(project["id"], saved["datasets"][0]["versions"][-1]["asset"])[
        "collection_status"
    ].eq("interrupted").sum() == 1
