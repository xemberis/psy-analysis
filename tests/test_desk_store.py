"""Storage tests use only synthetic tables and temporary project directories."""

from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
import zipfile

import pandas as pd
import pytest

from src.desk.store import ConflictError, Store, new_study
from src.utils.workspace_frame import pack_frame
from src.utils.workspace_transfer import compress_snapshot


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "desk")


def attach(store, project, df):
    a = store.put_frame(project["id"], df)
    study = project["studies"][0]
    study["datasets"].append(
        {
            "id": "data_one",
            "name": "答卷",
            "active_version_id": "v1",
            "versions": [
                {
                    "id": "v1",
                    "asset": a,
                    "rows": len(df),
                    "columns": list(df.columns),
                    "rules": {},
                    "summary": {},
                }
            ],
        }
    )
    study["active_dataset_id"] = "data_one"
    return store.save(project), a


def test_revision_conflict_and_unknown_fields(store):
    p = store.create_project("研究")
    stale = copy.deepcopy(p)
    p["custom"] = {"notes": ["一", "二"]}
    saved = store.save(p)
    assert saved["revision"] == 1 and p["revision"] == 0
    assert store.get(p["id"])["custom"] == p["custom"]
    stale["name"] = "不应覆盖"
    with pytest.raises(ConflictError):
        store.save(stale)
    assert store.get(p["id"])["name"] == "研究"


def test_concurrent_writers_only_one_wins(store):
    p = store.create_project("并发")
    other = Store(store.root)

    def write(s):
        try:
            return s.save(copy.deepcopy(p))["revision"]
        except ConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(write, [store, other]))
    assert sorted(map(str, results)) == ["1", "conflict"]


def test_frame_roundtrip_types_index_missing_and_immutability(store):
    p = store.create_project("数据")
    df = pd.DataFrame(
        {
            "id": pd.Series(["001", "NA", ""], dtype="string"),
            "答题": pd.Series([1, None, 7], dtype="Int64"),
            "分组": pd.Categorical(
                ["甲", "乙", None], categories=["乙", "甲"], ordered=True
            ),
            "时间": pd.to_datetime(["2024-01-01", None, "2024-01-03"], utc=True),
        }
    )
    df.index = pd.Index([11, 15, 21], name="索引")
    p, asset = attach(store, p, df)
    pd.testing.assert_frame_equal(store.frame(p["id"], asset), df)
    changed = store.frame(p["id"], asset)
    changed.loc[11, "答题"] = 5
    new = store.put_frame(p["id"], changed)
    assert new != asset
    assert store.frame(p["id"], asset).loc[11, "答题"] == 1


def test_mixed_type_rejected_without_loss(store):
    p = store.create_project("混合")
    with pytest.raises(ValueError, match="无损"):
        store.put_frame(p["id"], pd.DataFrame({"混合": [1, "01"]}))
    assert not list((store.root / p["id"] / "assets").glob("*.parquet"))


def test_tamper_detection(store):
    p, asset = attach(
        store, store.create_project("完整性"), pd.DataFrame({"x": [1, 3]})
    )
    path = store.root / p["id"] / "assets" / (asset + ".parquet")
    pd.DataFrame({"x": [5, 7]}).to_parquet(path)
    with pytest.raises(ValueError, match="校验"):
        store.frame(p["id"], asset)
    with pytest.raises(ValueError, match="校验"):
        store.backup(p["id"])


def test_backup_restore_two_studies_and_references(store):
    p, asset = attach(
        store,
        store.create_project("完整"),
        pd.DataFrame({"编号": ["001", "002"], "分数": [2.0, 3.0]}),
    )
    s = p["studies"][0]
    s["runs"].append(
        {
            "id": "run_one",
            "study_id": s["id"],
            "dataset_id": "data_one",
            "version_id": "v1",
            "status": "running",
        }
    )
    p["studies"].append(new_study("实验"))
    p["paper"]["sections"] = {"讨论": "手工正文不覆盖"}
    p["paper"]["refs"] = ["run_one"]
    p["collection_receipts"] = ["answer1"]
    p = store.save(p)
    copy_p = store.restore(store.backup(p["id"]))
    assert copy_p["id"] != p["id"] and copy_p["revision"] == 0
    assert copy_p["paper"] == p["paper"]
    assert len(copy_p["studies"]) == 2
    assert copy_p["studies"][0]["runs"][0]["status"] == "interrupted"
    assert copy_p["collection_source_ids"] == [p["id"]]
    assert copy_p["collection_receipts"] == ["answer1"]
    pd.testing.assert_frame_equal(
        store.frame(copy_p["id"], asset), store.frame(p["id"], asset)
    )


@pytest.mark.parametrize(
    "member", ["../escape", "/absolute", "assets/../../file", "assets\\escape"]
)
def test_restore_rejects_traversal_without_new_project(store, member):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(member, b"bad")
        z.writestr("manifest.json", b"{}")
    with pytest.raises(ValueError):
        store.restore(buffer.getvalue())
    assert store.list_projects() == []


def test_backup_modified_member_rejected(store):
    p = store.create_project("清单")
    source = zipfile.ZipFile(io.BytesIO(store.backup(p["id"])))
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name in source.namelist():
            z.writestr(
                name, source.read(name) + (b" " if name == "project.json" else b"")
            )
    with pytest.raises(ValueError, match="校验"):
        store.restore(data.getvalue())
    assert len(store.list_projects()) == 1


def test_path_and_cross_dataset_references_rejected(store):
    with pytest.raises(ValueError):
        store.get("../escape")
    p, a = attach(store, store.create_project("引用"), pd.DataFrame({"x": [1]}))
    s = p["studies"][0]
    s["datasets"].append(
        {
            "id": "data_two",
            "name": "另一份",
            "active_version_id": "v2",
            "versions": [{"id": "v2", "asset": a, "rows": 1, "columns": ["x"]}],
        }
    )
    s["runs"].append(
        {"id": "bad", "study_id": s["id"], "dataset_id": "data_one", "version_id": "v2"}
    )
    with pytest.raises(ValueError, match="引用"):
        store.save(p)


@pytest.mark.parametrize("compressed", [False, True])
def test_legacy_preserves_data_handwriting_literature_and_source(store, compressed):
    df = pd.DataFrame(
        {
            "编号": pd.Series(["001", "NA"], dtype="string"),
            "得分": pd.Series([3, None], dtype="Int64"),
        }
    )
    encoded, schema = pack_frame(df)
    raw = {
        "_schema": "v3.5",
        "df_b64": encoded,
        "df_schema": schema,
        "file_name": "旧问卷.csv",
        "plan": {"test_type": "pearson_corr", "dependent_vars": ["得分"]},
        "analysis_output": {
            "test_type": "pearson_corr",
            "test_name_zh": "历史相关",
            "missing_meta": {"n_after": 1},
        },
        "paper_engine_state": {
            "title_hint": "论文",
            "generated_sections": {"讨论": "本人手稿"},
        },
        "literature_review_state": {"literature_items": [{"title": "参考文献"}]},
        "undergrad_wizard_data": {"step": 3},
    }
    blob = (
        compress_snapshot(raw)
        if compressed
        else json.dumps(raw, ensure_ascii=False).encode()
    )
    p = store.import_legacy(blob, "升级副本")
    s = p["studies"][0]
    ver = s["datasets"][0]["versions"][0]
    pd.testing.assert_frame_equal(store.frame(p["id"], ver["asset"]), df)
    assert p["paper"]["sections"]["讨论"] == "本人手稿"
    assert p["literature"][0]["title"] == "参考文献"
    assert p["literature"][0]["id"]
    assert s["legacy_workspace"]["literature_review_state"]["literature_items"] == [
        {"title": "参考文献"}
    ]
    assert s["runs"][0]["stale"] is True
    assert s["legacy_workspace"]["undergrad_wizard_data"] == {"step": 3}
    assert (store.root / p["id"] / "legacy-original.bin").read_bytes() == blob
    restored = store.restore(store.backup(p["id"]))
    assert restored["paper"] == p["paper"]
    assert (store.root / restored["id"] / "legacy-original.bin").read_bytes() == blob


def test_invalid_legacy_does_not_leave_empty_project(store):
    with pytest.raises(ValueError):
        store.import_legacy(b'{"_schema":"v3.5","df_b64":"not base64"}', "坏项目")
    assert store.list_projects() == []


def test_save_rejects_frame_shape_forgery(store):
    p, asset = attach(store, store.create_project("结构"), pd.DataFrame({"x": [1, 2]}))
    p["studies"][0]["datasets"][0]["versions"][0]["rows"] = 500
    with pytest.raises(ValueError, match="不一致"):
        store.save(p)
    assert store.get(p["id"])["revision"] == 1


@pytest.mark.parametrize(
    "raw",
    [
        {"_schema": "v99"},
        {"_schema": "v3.5", "plan": []},
        {"_schema": "v3.5", "paper_engine_state": {"generated_sections": []}},
        {"_schema": "v3.5", "analysis_output": {"missing_meta": [1]}},
    ],
)
def test_malformed_legacy_keeps_store_empty(store, raw):
    with pytest.raises(ValueError):
        store.import_legacy(json.dumps(raw).encode(), "无效")
    assert not store.list_projects()


def test_bad_archive_manifest_type(store):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("manifest.json", "[]")
    with pytest.raises(ValueError):
        store.restore(data.getvalue())
    assert not store.list_projects()


def test_backup_checksum_rejects_duplicate_members(store):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("manifest.json", "{}")
        with pytest.warns(UserWarning):
            z.writestr("manifest.json", "{}")
    with pytest.raises(ValueError):
        store.restore(data.getvalue())


def test_unknown_and_nonfinite_json_values_are_rejected(store):
    p = store.create_project("精度")
    p["custom"] = float("nan")
    with pytest.raises(ValueError):
        store.save(p)
    assert store.get(p["id"])["revision"] == 0
