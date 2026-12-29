"""Public application flows with synthetic data and isolated spawned workers."""

from __future__ import annotations

import copy
import math
import threading
import time

import pandas as pd
import pytest

from src.desk.service import DeskService
from src.desk.store import ConflictError, Store, stamp


PLAN = {"method": "pearson", "variables": ["x", "y"], "groups": [], "options": {}}


@pytest.fixture
def desk(tmp_path):
    service = DeskService(tmp_path / "projects")
    yield service
    service.close()
    assert not service.queue.thread.is_alive()


def data(service):
    p = service.store.create_project("两项研究")
    sid = p["active_study_id"]
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 1.0, 4.0, 3.0, 5.0]})
    p = service.add_data(p["id"], p["revision"], sid, "问卷.csv", df, {})
    ds = p["studies"][0]["datasets"][0]
    return p, sid, ds["id"], ds["active_version_id"], df


def get_run(service, pid, sid, rid):
    p = service.get(pid)
    study = next(s for s in p["studies"] if s["id"] == sid)
    return next(r for r in study["runs"] if r["id"] == rid)


def wait_run(service, pid, sid, rid, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = get_run(service, pid, sid, rid)
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.03)
    pytest.fail("真实计算进程未在限定时间内返回。")


def test_identical_answer_three_modes_and_same_worker(desk):
    p, sid, did, vid, frame = data(desk)
    pid = p["id"]
    p = desk.recipe(pid, p["revision"], sid, did, vid, "核对", PLAN)
    outputs = []
    for mode in ("manual", "confirm", "auto"):
        p = desk.mutate(pid, p["revision"], lambda item: item.update(mode=mode))
        if mode == "auto":
            p = desk.change_table(
                pid, p["revision"], sid, did, vid, frame.copy(), {}, {}
            )
        else:
            p = desk.run(pid, p["revision"], sid, did, vid, PLAN, "same-" + mode)
        rid = p["studies"][0]["runs"][-1]["id"]
        run = wait_run(desk, pid, sid, rid)
        assert run["status"] == "success"
        pairs = next(t for t in run["result"]["tables"] if "相关系数" in t["columns"])
        assert pairs["rows"][0][pairs["columns"].index("相关系数")] == pytest.approx(
            0.8
        )
        outputs.append(run["result"]["tables"])
        p = desk.get(pid)
    assert outputs[0] == outputs[1] == outputs[2]


def test_opt_in_replays_two_steps_and_keeps_raw_and_manuscript(desk):
    from src.desk.tables import transform

    p, sid, did, vid, df = data(desk)
    pid = p["id"]
    prepared = df.copy()
    for rule in [
        {"filters": [{"column": "x", "op": "gte", "value": 1}]},
        {"reverse": [{"column": "y", "min": 1, "max": 5}]},
    ]:
        prepared, audit = transform(prepared, rule)
        p = desk.change_table(pid, p["revision"], sid, did, vid, prepared, rule, audit)
        vid = p["studies"][0]["datasets"][0]["active_version_id"]
    p = desk.recipe(pid, p["revision"], sid, did, vid, "反向", PLAN, reapply=True)
    p = desk.mutate(pid, p["revision"], lambda item: item.update(mode="auto"))
    original_paper = copy.deepcopy(p["paper"])
    p = desk.change_table(
        pid, p["revision"], sid, did, vid, df, {}, {"kind": "import"}, {}
    )
    s = p["studies"][0]
    versions = s["datasets"][0]["versions"]
    assert len(versions) == 6 and len(s["runs"]) == 1
    assert versions[-1]["summary"]["automatic"]
    assert versions[-2]["parent_id"] == versions[-3]["id"]
    pd.testing.assert_frame_equal(desk.store.frame(pid, versions[-3]["asset"]), df)
    run = wait_run(desk, pid, sid, s["runs"][0]["id"])
    assert run["status"] == "success" and "-0.8" in run["suggestion"]
    p = desk.get(pid)
    assert p["paper"] == original_paper
    changed = desk.change_table(
        pid,
        p["revision"],
        sid,
        did,
        versions[-1]["id"],
        df,
        {},
        {"kind": "import"},
        {"mapping": {"z": "x"}},
    )
    study = changed["studies"][0]
    assert len(study["runs"]) == 1 and "已变" in study["recipes"][0]["notice"]
    assert len(study["datasets"][0]["versions"]) == 7


def test_real_worker_result_duplicate_request_and_switch_study(desk):
    p, sid, did, vid, _ = data(desk)
    p = desk.add_study(p["id"], p["revision"], "实验")
    other = p["active_study_id"]
    p = desk.run(p["id"], p["revision"], sid, did, vid, PLAN, "same-click")
    rid = p["studies"][0]["runs"][0]["id"]
    original_revision = p["revision"]
    repeated = desk.run(p["id"], original_revision, sid, did, vid, PLAN, "same-click")
    assert len(repeated["studies"][0]["runs"]) == 1
    assert repeated["studies"][0]["runs"][0]["id"] == rid
    with pytest.raises(ConflictError):
        desk.run(
            p["id"],
            original_revision,
            sid,
            did,
            vid,
            {**PLAN, "method": "spearman"},
            "same-click",
        )
    run = wait_run(desk, p["id"], sid, rid)
    assert run["status"] == "success", run.get("error")
    assert run["result"]["n"] == 5
    # Hand-computed covariance is 8, and both centered sums of squares are 10.
    numeric = [
        c
        for t in run["result"]["tables"]
        for row in t["rows"]
        for c in row
        if type(c) is float
    ]
    assert any(math.isclose(c, 0.8, rel_tol=1e-12) for c in numeric)
    assert desk.get(p["id"])["active_study_id"] == other
    assert desk.get(p["id"])["studies"][1]["runs"] == []
    process = desk.queue.process
    assert process is not None and process.pid is not None
    assert process.pid != __import__("os").getpid()


def test_change_version_marks_only_same_dataset_and_reselect_clears_stale(desk):
    p, sid, did, vid, frame = data(desk)
    p = desk.run(p["id"], p["revision"], sid, did, vid, PLAN, "first")
    rid = p["studies"][0]["runs"][0]["id"]
    assert wait_run(desk, p["id"], sid, rid)["status"] == "success"
    p = desk.get(p["id"])
    p = desk.add_study(p["id"], p["revision"], "实验")
    second_sid = p["active_study_id"]
    p = desk.add_data(p["id"], p["revision"], second_sid, "实验", frame, {})
    other = p["studies"][1]["datasets"][0]
    p = desk.run(
        p["id"],
        p["revision"],
        second_sid,
        other["id"],
        other["active_version_id"],
        PLAN,
        "experiment",
    )
    other_rid = p["studies"][1]["runs"][0]["id"]
    assert wait_run(desk, p["id"], second_sid, other_rid)["status"] == "success"
    p = desk.get(p["id"])
    changed = frame.assign(y=[5.0, 4.0, 3.0, 2.0, 1.0])
    p = desk.change_table(
        p["id"], p["revision"], sid, did, vid, changed, {"rule": "new"}, {}
    )
    assert get_run(desk, p["id"], sid, rid)["stale"] is True
    assert get_run(desk, p["id"], second_sid, other_rid)["stale"] is False
    assert desk.store.frame(
        p["id"], p["studies"][0]["datasets"][0]["versions"][0]["asset"]
    ).equals(frame)
    p = desk.select(p["id"], p["revision"], sid, did, vid)
    assert get_run(desk, p["id"], sid, rid)["stale"] is False
    assert get_run(desk, p["id"], second_sid, other_rid)["stale"] is False


def test_auto_recipe_runs_matching_data_and_pauses_changed_rules(desk):
    p, sid, did, vid, frame = data(desk)
    p = desk.recipe(p["id"], p["revision"], sid, did, vid, "已核对的相关", PLAN)
    with pytest.raises(ValueError, match="相同"):
        desk.recipe(p["id"], p["revision"], sid, did, vid, "重复规则", PLAN)
    p = desk.mutate(p["id"], p["revision"], lambda item: item.update(mode="auto"))
    p = desk.change_table(
        p["id"], p["revision"], sid, did, vid, frame.assign(y=frame.y * 2), {}, {}
    )
    run = p["studies"][0]["runs"][0]
    assert run.get("recipe_id") == p["studies"][0]["recipes"][0]["id"]
    assert wait_run(desk, p["id"], sid, run["id"])["status"] == "success"
    p = desk.get(p["id"])
    active = p["studies"][0]["datasets"][0]["active_version_id"]
    p = desk.change_table(
        p["id"],
        p["revision"],
        sid,
        did,
        active,
        frame,
        {"missing_values": {"x": [99]}},
        {},
    )
    assert len(p["studies"][0]["runs"]) == 1
    assert "处理规则" in p["studies"][0]["recipes"][0]["notice"]
    assert p["studies"][0]["runs"][0]["stale"] is True


def test_cancel_claimed_real_process_never_commits_success(desk):
    p, sid, did, vid, _ = data(desk)
    claimed = threading.Event()
    release = threading.Event()
    original = desk.queue.claim

    def delayed_claim(*args):
        job = original(*args)
        claimed.set()
        assert release.wait(5)
        return job

    desk.queue.claim = delayed_claim
    try:
        p = desk.run(p["id"], p["revision"], sid, did, vid, PLAN, "cancel")
        rid = p["studies"][0]["runs"][0]["id"]
        assert claimed.wait(5)
        p = desk.cancel(p["id"], sid, rid)
        release.set()
        assert get_run(desk, p["id"], sid, rid)["status"] == "cancelled"
        deadline = time.monotonic() + 6
        while desk.queue.current is not None and time.monotonic() < deadline:
            time.sleep(0.03)
        assert desk.queue.current is None
        final = get_run(desk, p["id"], sid, rid)
        assert final["status"] == "cancelled" and final["result"] is None
        assert desk.queue.process is None
    finally:
        release.set()


def test_restart_recovers_jobs_modes_handwriting_and_other_projects(tmp_path):
    root = tmp_path / "recovery"
    store = Store(root)
    a = store.create_project("自动项目")
    b = store.create_project("手动项目")
    a["mode"] = "auto"
    b["mode"] = "manual"
    asset = store.put_frame(a["id"], pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 3.0]}))
    sid = a["active_study_id"]
    a["studies"][0].update(
        active_dataset_id="ds",
        datasets=[
            {
                "id": "ds",
                "name": "数据",
                "active_version_id": "v",
                "versions": [
                    {"id": "v", "asset": asset, "rows": 2, "columns": ["x", "y"]}
                ],
            }
        ],
        runs=[
            {
                "id": "late",
                "study_id": sid,
                "dataset_id": "ds",
                "version_id": "v",
                "status": "running",
                "plan": PLAN,
                "result": None,
                "created_at": stamp(),
            }
        ],
    )
    a["paper"]["sections"]["讨论"] = "手工文字"
    a = store.save(a)
    b = store.save(b)
    desk = DeskService(root)
    try:
        restored = desk.get(a["id"])
        assert (
            restored["mode"] == "auto"
            and restored["paper"]["sections"]["讨论"] == "手工文字"
        )
        assert restored["studies"][0]["runs"][0]["status"] == "interrupted"
        assert desk.get(b["id"]) == b
        assert desk.queue.process is None
    finally:
        desk.close()


def test_conflict_does_not_write_extra_asset_or_replace_current_table(desk):
    p, sid, did, vid, frame = data(desk)
    old = copy.deepcopy(p)
    p = desk.mutate(p["id"], p["revision"], lambda item: item.update(name="已改名"))
    assets = set((desk.store.root / p["id"] / "assets").iterdir())
    with pytest.raises(ConflictError):
        desk.change_table(
            p["id"], old["revision"], sid, did, vid, frame.assign(x=9.0), {}, {}
        )
    assert set((desk.store.root / p["id"] / "assets").iterdir()) == assets
    assert desk.get(p["id"]) == p


def test_late_result_remains_historical_after_new_version(desk):
    p, sid, did, vid, frame = data(desk)
    entered, release = threading.Event(), threading.Event()
    original = desk.queue.claim

    def gate(*args):
        job = original(*args)
        entered.set()
        assert release.wait(5)
        return job

    desk.queue.claim = gate
    try:
        p = desk.run(p["id"], p["revision"], sid, did, vid, PLAN, "late-result")
        rid = p["studies"][0]["runs"][0]["id"]
        assert entered.wait(5)
        p = desk.get(p["id"])
        p = desk.change_table(
            p["id"],
            p["revision"],
            sid,
            did,
            vid,
            frame.assign(y=[5.0, 4.0, 3.0, 2.0, 1.0]),
            {},
            {},
        )
        new_vid = p["studies"][0]["datasets"][0]["active_version_id"]
        release.set()
        run = wait_run(desk, p["id"], sid, rid)
        assert run["status"] == "success" and run["stale"] is True
        assert run["version_id"] == vid and new_vid != vid
        assert (
            desk.get(p["id"])["studies"][0]["datasets"][0]["active_version_id"]
            == new_vid
        )
    finally:
        release.set()


def test_manual_recipe_never_auto_runs_and_changed_schema_requires_review(desk):
    p, sid, did, vid, frame = data(desk)
    p = desk.recipe(p["id"], p["revision"], sid, did, vid, "相关", PLAN)
    p = desk.mutate(p["id"], p["revision"], lambda item: item.update(mode="manual"))
    p = desk.change_table(p["id"], p["revision"], sid, did, vid, frame, {}, {})
    assert p["studies"][0]["runs"] == []
    new_vid = p["studies"][0]["datasets"][0]["active_version_id"]
    p = desk.mutate(p["id"], p["revision"], lambda item: item.update(mode="auto"))
    p = desk.change_table(
        p["id"], p["revision"], sid, did, new_vid, frame.astype({"x": "int64"}), {}, {}
    )
    assert p["studies"][0]["runs"] == []
    assert "字段类型" in p["studies"][0]["recipes"][0]["notice"]
    assert desk.queue.process is None


def test_failed_attempt_preserves_previous_success_and_its_input(desk):
    p, sid, did, vid, frame = data(desk)
    p = desk.run(p["id"], p["revision"], sid, did, vid, PLAN, "success")
    rid = p["studies"][0]["runs"][0]["id"]
    success = wait_run(desk, p["id"], sid, rid)
    assert success["status"] == "success"
    p = desk.get(p["id"])
    p = desk.add_data(
        p["id"], p["revision"], sid, "不合适的数据", frame.assign(y="非数值"), {}
    )
    ds = p["studies"][0]["datasets"][-1]
    p = desk.run(
        p["id"], p["revision"], sid, ds["id"], ds["active_version_id"], PLAN, "failed"
    )
    failed_id = p["studies"][0]["runs"][-1]["id"]
    failed = wait_run(desk, p["id"], sid, failed_id)
    assert failed["status"] == "failed" and failed["result"] is None
    assert get_run(desk, p["id"], sid, rid) == success
