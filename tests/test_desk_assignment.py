"""Independent equal-probability assignments keep immutable local provenance."""

import copy

import pytest

from src.desk.offline import clean_design, receipt_frame


def design(mode="random", **extra):
    return clean_design(
        {
            "kind": "experiment",
            "title": "三组独立分配",
            "timeout_ms": 600,
            "assignment": {"mode": mode, "groups": ["A", "B", "C"], **extra},
            "trials": [
                {"stimulus": "练习", "condition": "练习", "key": "f", "practice": True},
                {"stimulus": "甲", "condition": "处理甲", "key": "f", "group": "A"},
                {"stimulus": "乙", "condition": "处理乙", "key": "j", "group": "B"},
                {"stimulus": "丙", "condition": "处理丙", "key": "f", "group": "C"},
            ],
        }
    )


def project(d):
    return {"id": "project1", "studies": [{"id": "study1", "designs": [d]}]}


def receipt(d, draw=1):
    return {
        "schema": "psy-local-v1",
        "project_id": "project1",
        "study_id": "study1",
        "design_id": d["id"],
        "design_version": d["version"],
        "participant_id": "participant1",
        "receipt_id": "receipt001",
        "record_revision": 1,
        "status": "interrupted",
        "duration_ms": 200,
        "assignment_method": "random",
        "assignment_algorithm": "uint32-rejection-v1",
        "assignment_draw": draw,
        "assigned_group": d["assignment"]["groups"][
            draw % len(d["assignment"]["groups"])
        ],
        "trials": [{"index": 0, "response": "f", "rt_ms": 90}],
    }


def test_random_mode_is_optional_and_conflicts_with_fixed_group():
    assert design()["assignment"]["mode"] == "random"
    assert design()["assignment"]["algorithm"] == "uint32-rejection-v1"
    with pytest.raises(ValueError, match="不能同时"):
        design(fixed_group="A")


@pytest.mark.parametrize(
    "draw,group", [(0, "A"), (1, "B"), (2, "C"), (3, "A"), (4294967294, "C")]
)
def test_draw_mapping_preserves_each_group_and_excludes_biased_tail(draw, group):
    d = design()
    f, accepted, summary = receipt_frame(project(d), "study1", [receipt(d, draw)])
    assert f.iloc[0]["assigned_group"] == group
    assert f.iloc[0]["assignment_draw"] == draw
    assert f.iloc[0]["assignment_method"] == "random"
    assert accepted[0]["assignment_algorithm"] == "uint32-rejection-v1"
    assert summary["interrupted"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"assignment_draw": None},
        {"assignment_draw": -1},
        {"assignment_draw": True},
        {"assignment_draw": 1.0},
        {"assignment_draw": 4294967295},
        {"assignment_draw": 4294967296},
        {"assignment_algorithm": "modulo-only"},
        {"assigned_group": "A"},
        {"assignment_method": "fixed"},
        {"assigned_group": "unknown"},
    ],
)
def test_missing_or_inconsistent_random_assignment_is_rejected(change):
    d = design()
    with pytest.raises(ValueError):
        receipt_frame(project(d), "study1", [{**receipt(d), **change}])


def test_resumed_and_duplicate_records_cannot_change_draw_even_in_same_group():
    d, p = design(), None
    p = project(d)
    original = receipt(d, 1)
    _, accepted, _ = receipt_frame(p, "study1", [original])
    p["collection_receipts"] = [original["receipt_id"]]
    p["collection_versions"] = {original["receipt_id"]: accepted[0]}
    changed = {**original, "record_revision": 2, "assignment_draw": 4}
    with pytest.raises(ValueError, match="不能更换"):
        receipt_frame(p, "study1", [changed])
    complete = copy.deepcopy(original)
    complete.update(status="completed", record_revision=2)
    complete["trials"].append({"index": 1, "response": "j", "rt_ms": 180})
    frame, accepted, _ = receipt_frame(p, "study1", [complete])
    assert frame["condition"].tolist() == ["练习", "处理乙"]
    p["collection_versions"][complete["receipt_id"]] = accepted[0]
    assert receipt_frame(p, "study1", [complete])[2]["duplicates"] == 1
    inconsistent_duplicate = {**complete, "assignment_draw": 4}
    with pytest.raises(ValueError, match="不能更换"):
        receipt_frame(p, "study1", [inconsistent_duplicate])


def test_one_batch_rejects_two_draws_for_one_submission():
    d = design()
    first = receipt(d)
    second = {**first, "assignment_draw": 4, "record_revision": 2}
    with pytest.raises(ValueError, match="分组记录不一致"):
        receipt_frame(project(d), "study1", [first, second])


def test_old_chosen_and_fixed_assignments_need_no_random_fields():
    for mode, extra in [("participant", {}), ("fixed", {"fixed_group": "B"})]:
        d = design(mode, **extra)
        old = receipt(d)
        old.pop("assignment_draw")
        old.pop("assignment_algorithm")
        old["assignment_method"] = mode
        assert len(receipt_frame(project(d), "study1", [old])[0]) == 1
        wrong = {**old, "assigned_group": "A"}
        if mode == "fixed":
            with pytest.raises(ValueError, match="固定指定"):
                receipt_frame(project(d), "study1", [wrong])


def test_nonrandom_design_rejects_random_provenance():
    d = design("participant")
    r = receipt(d)
    r["assignment_method"] = "participant"
    with pytest.raises(ValueError, match="非随机设计"):
        receipt_frame(project(d), "study1", [r])


@pytest.mark.parametrize("count", range(2, 13))
def test_mapping_covers_each_supported_group_with_exact_equal_residue_space(count):
    groups = [f"group-{n}" for n in range(count)]
    d = clean_design(
        {
            "kind": "experiment",
            "title": "分组边界",
            "assignment": {"mode": "random", "groups": groups},
            "trials": [
                {"stimulus": "共用一", "key": "f"},
                {"stimulus": "共用二", "key": "j"},
            ],
        }
    )
    limit = (2**32 // count) * count
    assert limit % count == 0
    for draw in [*range(count), limit - 1]:
        f, _, _ = receipt_frame(project(d), "study1", [receipt(d, draw)])
        assert f.iloc[0]["assigned_group"] == groups[draw % count]
    with pytest.raises(ValueError, match="抽取记录"):
        receipt_frame(project(d), "study1", [receipt(d, limit)])
