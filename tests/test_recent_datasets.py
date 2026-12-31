"""最近数据集快照系统增强测试。

覆盖：
- 保存并恢复 DataFrame（内容一致）
- 内容哈希：同名同 shape 不同内容产生不同 ID
- 超过 5 条清理最旧
- 超过 10MB 不保存
- parquet 不可用时 fallback 到 csv
- clear_all 能清理索引和文件
- remove_one 删除单条
- legacy API 不崩溃
"""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.utils.recent_files import (
    _DATA_DIR,
    _dataset_id,
    add_recent,
    clear_all,
    get_entry,
    load_index,
    load_recent,
    remove_one,
    restore_dataset,
    save_dataset,
)


@pytest.fixture(autouse=True)
def _clean_data_dir(tmp_path):
    """每个测试用独立的数据目录。"""
    test_dir = tmp_path / "recent_datasets"
    test_dir.mkdir()
    with patch("src.utils.recent_files._DATA_DIR", test_dir), \
         patch("src.utils.recent_files._INDEX_FILE", test_dir / "index.json"):
        yield test_dir


def _make_df(rows=100, seed=42):
    np.random.seed(seed)
    return pd.DataFrame({
        "x": np.random.normal(0, 1, rows),
        "y": np.random.normal(5, 2, rows),
        "group": np.random.choice(["A", "B"], rows),
    })


class TestSaveAndRestore:
    def test_basic_save_restore(self):
        df = _make_df()
        ds_id = save_dataset(df, "test_data.csv")
        assert ds_id is not None

        restored = restore_dataset(ds_id)
        assert restored is not None
        pd.testing.assert_frame_equal(df, restored)

    def test_index_updated(self):
        df = _make_df()
        save_dataset(df, "my_file.csv")
        entries = load_index()
        assert len(entries) == 1
        assert entries[0]["display_name"] == "my_file.csv"
        assert entries[0]["shape"] == [100, 3]

    def test_restore_nonexistent_returns_none(self):
        assert restore_dataset("nonexistent_id") is None


class TestContentHash:
    def test_same_values_with_different_text_selection_keep_both_versions(self):
        automatic = pd.DataFrame({"group": ["01", "02"]})
        as_text = automatic.copy()
        as_text.attrs["text_columns"] = ["group"]
        first = save_dataset(automatic, "same.csv")
        second = save_dataset(as_text, "same.csv")
        assert first and second and first != second
        assert not restore_dataset(first).attrs.get("text_columns")
        assert restore_dataset(second).attrs["text_columns"] == ["group"]

    def test_renaming_columns_that_include_separators_keeps_both_versions(self):
        first = pd.DataFrame({"x": [1], "y:int64|z": [2]})
        renamed = first.set_axis(["x:int64|y", "z"], axis=1)
        original_id = save_dataset(first, "same.csv")
        renamed_id = save_dataset(renamed, "same.csv")
        assert original_id and renamed_id and original_id != renamed_id
        pd.testing.assert_frame_equal(restore_dataset(original_id), first)
        pd.testing.assert_frame_equal(restore_dataset(renamed_id), renamed)

    def test_same_name_same_shape_different_content_different_id(self):
        """同名同 shape 但内容不同 → 不同 ID。"""
        df1 = _make_df(seed=1)
        df2 = _make_df(seed=2)
        assert df1.shape == df2.shape

        id1 = _dataset_id("data.csv", df1)
        id2 = _dataset_id("data.csv", df2)
        assert id1 != id2

    def test_same_content_same_id(self):
        """完全相同的数据 → 相同 ID。"""
        df1 = _make_df(seed=42)
        df2 = _make_df(seed=42)
        id1 = _dataset_id("data.csv", df1)
        id2 = _dataset_id("data.csv", df2)
        assert id1 == id2

    def test_different_name_different_id(self):
        """不同文件名 → 不同 ID。"""
        df = _make_df()
        id1 = _dataset_id("file_a.csv", df)
        id2 = _dataset_id("file_b.csv", df)
        assert id1 != id2


class TestCapacity:
    def test_max_5_entries(self):
        """超过 5 条自动清理最旧。"""
        for i in range(7):
            df = _make_df(seed=i)
            save_dataset(df, f"file_{i}.csv")

        entries = load_index()
        assert len(entries) == 5
        # 最新的应该在前面
        assert entries[0]["display_name"] == "file_6.csv"

    def test_oversized_rejected(self):
        """超过 10MB 不保存。"""
        big_df = pd.DataFrame({
            "x": np.random.normal(0, 1, 500_000),
            "y": np.random.normal(0, 1, 500_000),
            "z": ["long_string_" * 10] * 500_000,
        })
        ds_id = save_dataset(big_df, "huge.csv")
        assert ds_id is None


class TestFallback:
    def test_csv_fallback_when_parquet_fails(self):
        """parquet 写入失败时 fallback 到 csv。"""
        df = _make_df()
        with patch("pandas.DataFrame.to_parquet", side_effect=ImportError("no pyarrow")):
            ds_id = save_dataset(df, "fallback_test.csv")

        assert ds_id is not None
        entry = get_entry(ds_id)
        assert entry["snapshot_file"].endswith(".csv")

        restored = restore_dataset(ds_id)
        assert restored is not None
        assert restored.shape == df.shape

    def test_csv_fallback_preserves_identifiers_text_and_missing_positions(self):
        df = pd.DataFrame({
            "id": ["0001", "003", "NA", None],
            "note": ["NULL", "", None, "备注,\n多行"],
            "score": pd.Series([pd.NA, 3, 4, 5], dtype="Int64"),
        })
        df.index = pd.Index([2, 4, 5, 7], name="原始行")
        with patch("pandas.DataFrame.to_parquet", side_effect=ImportError):
            ds_id = save_dataset(df, "case.csv")
        pd.testing.assert_frame_equal(df, restore_dataset(ds_id))


def test_atomic_index_failure_does_not_remove_previous_five_snapshots(_clean_data_dir, monkeypatch):
    from src.utils import atomic_files, recent_files
    for i in range(5):
        assert save_dataset(_make_df(seed=i), f"data_{i}.csv")
    before = {p.name: p.read_bytes() for p in _clean_data_dir.iterdir()}
    old = load_index()
    replace = atomic_files.os.replace

    def interrupted(a, b):
        if b == recent_files._INDEX_FILE:
            raise PermissionError("index locked")
        replace(a, b)

    monkeypatch.setattr(atomic_files.os, "replace", interrupted)
    assert save_dataset(_make_df(seed=6), "new.csv") is None
    assert {p.name: p.read_bytes() for p in _clean_data_dir.iterdir()} == before
    assert load_index() == old
    for entry in old:
        assert restore_dataset(entry["dataset_id"]) is not None


def test_modified_content_rejected_before_parsing(_clean_data_dir):
    ds_id = save_dataset(_make_df(), "source.csv")
    path = _clean_data_dir / get_entry(ds_id)["snapshot_file"]
    path.write_bytes(path.read_bytes() + b"\n")
    with patch("pandas.read_parquet") as parquet, patch("pandas.read_csv") as csv:
        assert restore_dataset(ds_id) is None
        parquet.assert_not_called()
        csv.assert_not_called()


def test_old_csv_entry_is_still_readable(_clean_data_dir):
    entry = {
        "dataset_id": "a" * 12, "snapshot_file": "a" * 12 + ".csv",
        "display_name": "old.csv", "columns": ["x"], "shape": [2, 1],
    }
    (_clean_data_dir / "index.json").write_text(json.dumps([entry]), encoding="utf-8")
    (_clean_data_dir / entry["snapshot_file"]).write_bytes(b"x\n23\n24\n")
    assert restore_dataset(entry["dataset_id"]).x.tolist() == [23, 24]


@pytest.mark.parametrize("change", ["wrong_name", "path", "invalid_json", "duplicate", "shape"])
def test_unusable_index_is_not_followed_or_silently_overwritten(_clean_data_dir, change):
    ds_id = save_dataset(_make_df(), "source.csv")
    entry = get_entry(ds_id)
    outside = _clean_data_dir.parent / "unrelated.csv"
    outside.write_bytes(b"x\n1\n2\n")
    if change == "wrong_name":
        entry["snapshot_file"] = "f" * 12 + ".csv"
    elif change == "path":
        entry["snapshot_file"] = "../unrelated.csv"
    elif change == "shape":
        entry["shape"] = [10]
    index = _clean_data_dir / "index.json"
    raw = "{" if change == "invalid_json" else json.dumps([entry] * (2 if change == "duplicate" else 1))
    index.write_text(raw, encoding="utf-8")
    assert load_index() == [] and restore_dataset(ds_id) is None
    assert not clear_all() and not remove_one(ds_id)
    assert save_dataset(_make_df(), "new.csv") is None
    assert index.read_text(encoding="utf-8") == raw
    assert outside.read_bytes() == b"x\n1\n2\n"


def test_threaded_saves_leave_only_five_complete_files(_clean_data_dir):
    data = [_make_df(seed=i) for i in range(10)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda i: save_dataset(data[i], "study.csv"), range(10)))
    entries = load_index()
    assert len(entries) == 5 and None not in ids
    assert {p.name for p in _clean_data_dir.iterdir()} == {"index.json", *(e["snapshot_file"] for e in entries)}
    for entry in entries:
        ds_id = entry["dataset_id"]
        pd.testing.assert_frame_equal(restore_dataset(ds_id), data[ids.index(ds_id)])


class TestCleanup:
    def test_clear_all(self):
        for i in range(3):
            save_dataset(_make_df(seed=i), f"file_{i}.csv")

        assert len(load_index()) == 3
        clear_all()
        assert len(load_index()) == 0

    def test_remove_one(self):
        df = _make_df()
        ds_id = save_dataset(df, "to_remove.csv")
        assert len(load_index()) == 1

        remove_one(ds_id)
        assert len(load_index()) == 0
        assert restore_dataset(ds_id) is None


class TestLegacyAPI:
    def test_load_recent_returns_list(self):
        save_dataset(_make_df(), "legacy.csv")
        result = load_recent()
        assert isinstance(result, list)
        assert len(result) == 1

    def test_add_recent_does_not_crash(self):
        add_recent("test.csv", 100.0, ["col1", "col2"])


def test_wave45_recent_files_rejects_links_and_oversized(_clean_data_dir, monkeypatch):
    from src.utils import recent_files

    df = _make_df()
    ds_id = save_dataset(df, "ok.csv")
    assert ds_id is not None

    # Linked _DATA_DIR rejected on load, restore, and save
    monkeypatch.setattr(recent_files, "_is_link", lambda p: p == _clean_data_dir)
    assert load_index() == []
    assert restore_dataset(ds_id) is None
    assert save_dataset(df, "blocked.csv") is None

    # Oversized index rejected cleanly
    monkeypatch.setattr(recent_files, "_is_link", lambda p: False)
    monkeypatch.setattr(recent_files, "_MAX_INDEX_BYTES", 8)
    assert load_index() == []
    monkeypatch.setattr(recent_files, "_MAX_INDEX_BYTES", 5 * 1024 * 1024)

    # Oversized snapshot rejected cleanly
    monkeypatch.setattr(recent_files, "_MAX_SNAPSHOT_BYTES", 8)
    assert restore_dataset(ds_id) is None
