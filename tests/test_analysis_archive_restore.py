"""Local, synthetic archive tests, with no dependency on existing project data."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.utils import archive_manager as archives


@pytest.fixture(autouse=True)
def root(monkeypatch, tmp_path):
    folder = tmp_path / "archive"
    monkeypatch.setattr(archives, "ARCHIVE_ROOT", folder)
    return folder


def _save(name="study.csv", tag=""):
    frame = pd.DataFrame({"score": [1, 7, 3], "group": ["A", "A", "B"]})
    return archives.archive_analysis(
        frame, {"test_type": "independent_ttest", "test_name_zh": "分组检验", "snapshot_id": "sample"},
        "合成报告", {"dependent_vars": ["score"], "independent_vars": ["group"], "confidence_level": .9},
        tag=tag, file_name=name,
    )


def test_types_survive_archive_without_saving_row_labels_or_unobserved_categories(root):
    frame = pd.DataFrame({
        "label": ["0001", "NA", None, ""],
        "score": pd.Series([1, pd.NA, 3, 2], dtype="Int64"),
        "category": pd.Categorical(["甲", "甲", "乙", "乙"], categories=["甲", "乙", "private-category"]),
    })
    frame.index = pd.Index(["private-row-" + str(i) for i in range(4)])
    record = archives.archive_analysis(frame, {"test_type": "descriptive"}, "请联系 13800138000", {})
    path = Path(record["path"])
    for f in path.iterdir():
        content = f.read_bytes()
        assert b"private-row" not in content and b"private-category" not in content
        assert b"13800138000" not in content
    data = archives.load_archive(record["archive_id"])
    assert "[REDACTED_PHONE]" in data["report"]
    assert data["df"]["label"].iloc[:2].tolist() == ["0001", "NA"]
    assert data["df"]["label"].iloc[3] == "" and pd.isna(data["df"]["label"].iloc[2])
    assert str(data["df"]["score"].dtype) == "Int64"
    assert "private-category" in frame.category.cat.categories


def test_preview_skips_data_and_direct_loading_does_not_scan(root, monkeypatch):
    stored = _save(tag="course/unsafe")
    monkeypatch.setattr(archives, "_folders", lambda: pytest.fail("归档索引可用时不扫描目录"))
    accessed = []
    original = archives._read_checked
    monkeypatch.setattr(archives, "_read_checked", lambda path, *arg: accessed.append(path.name) or original(path, *arg))
    report = archives.load_archive(stored["archive_id"], include_data=False)
    assert "df" not in report and report["report"] == "合成报告"
    assert accessed == ["params.json", "report.md"]
    assert len(archives.load_archive(stored["archive_id"])["df"]) == 3


def test_archive_comparison_reads_settings_only_and_does_not_infer_missing_counts(root, monkeypatch):
    from src.ui.archive_panel import _comparison_rows

    original = _save()
    frame = pd.DataFrame({"x": [1, 2, 3]})
    newer = archives.archive_analysis(frame, {"test_type": "one_sample_ttest"}, "private report", {
        "test_value": 0, "missing_strategy": "mean_imputation",
        "missing_meta": {"original_n": 3, "imputed_cells": {"x": 2}, "unfilled_cells": {}},
    })
    accessed = []
    read = archives._read_checked
    monkeypatch.setattr(archives, "_read_checked", lambda f, *args: accessed.append(f.name) or read(f, *args))
    rows = _comparison_rows([original["archive_id"], newer["archive_id"]])
    assert accessed == ["params.json", "params.json"]
    values = {item["项目"]: (item["档案一"], item["档案二"]) for item in rows}
    assert values["归档设置的置信水平"] == ("90%", "未记录")
    assert values["检验值"] == ("未记录", "0")
    assert values["原始行数"] == ("未记录", "3")
    assert values["已插补"] == ("未记录", "2 个单元格")
    assert values["无法插补"] == ("未记录", "0 个单元格")
    assert "private report" not in str(rows)

@pytest.mark.parametrize("filename", ["data.csv", "params.json", "report.md"])
def test_mixed_or_damaged_archive_rejected(root, filename):
    stored = _save()
    target = Path(stored["path"]) / filename
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="不一致"):
        archives.load_archive(stored["archive_id"])


@pytest.mark.parametrize("locks", [2, 100])
def test_short_windows_locks_and_persistent_failure_leave_previous_archive_intact(root, monkeypatch, locks):
    first = _save()
    index = (root / "index.json").read_bytes()
    calls, waits, system_locks = [], [], []
    real_rename = Path.rename
    real_sleep = archives.time.sleep

    def temporarily_locked(source, destination):
        calls.append(source)
        if len(calls) <= locks:
            err = PermissionError("briefly held")
            err.winerror = 5
            raise err
        try:
            return real_rename(source, destination)
        except PermissionError as exc:
            # Windows indexing can briefly keep the freshly written directory
            # open even after the two simulated lock failures.
            system_locks.append(exc.winerror)
            raise

    def record_wait(delay):
        waits.append(delay)
        if locks == 2:
            real_sleep(delay)

    monkeypatch.setattr(Path, "rename", temporarily_locked)
    monkeypatch.setattr(archives.time, "sleep", record_wait)
    if locks == 2:
        second = _save()
        assert all(code in (5, 32, 33) for code in system_locks)
        assert len(calls) == 3 + len(system_locks) <= 5
        assert waits == [0.02, 0.05, 0.10, 0.20][:len(calls) - 1]
        assert archives.load_archive(second["archive_id"])
    else:
        with pytest.raises(PermissionError):
            _save()
        assert len(calls) == 5 and sum(waits) < 0.4
        assert (root / "index.json").read_bytes() == index
    assert not list(root.glob(".building-*"))
    assert archives.load_archive(first["archive_id"])["report"] == "合成报告"


def test_index_failure_does_not_overwrite_or_leave_an_incomplete_archive(root, monkeypatch):
    initial = _save()
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    def broken(*_):
        raise PermissionError("locked")
    monkeypatch.setattr(archives, "atomic_write_bytes", broken)
    with pytest.raises(PermissionError):
        _save(name="different.csv")
    assert before == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert archives.load_archive(initial["archive_id"])["report"] == "合成报告"


def test_rebuild_broken_index_with_valid_entries_and_skip_unrelated_folders(root):
    previous = _save(tag="tag A")
    (root / "index.json").write_text("[", encoding="utf-8")
    extra = root / "unrelated"
    extra.mkdir()
    (extra / "params.json").write_bytes(b"invalid")
    assert [e["archive_id"] for e in archives.list_archives()] == [previous["archive_id"]]
    current = _save()
    assert {e["archive_id"] for e in archives.list_archives()} == {previous["archive_id"], current["archive_id"]}
    assert archives.load_archive(previous["archive_id"])["report"] == "合成报告"
    assert archives.load_archive("../*") is None


def test_legacy_entry_round_trip(root):
    stored = _save()
    folder = Path(stored["path"])
    metadata = json.loads((folder / "params.json").read_text(encoding="utf-8"))
    for key in ("format_version", "df_schema", "data_sha256", "report_sha256"):
        metadata.pop(key)
    (folder / "params.json").write_text(json.dumps(metadata), encoding="utf-8")
    entries = archives.list_archives()
    entries[0].pop("params_sha256")
    (root / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    assert archives.load_archive(stored["archive_id"])["df"].score.tolist() == [1, 7, 3]


def test_parallel_saves_and_paged_read_only_history(root):
    with ThreadPoolExecutor(max_workers=4) as pool:
        saved = list(pool.map(lambda i: _save(f"Study-{i:02}.csv", "课程 A"), range(21)))
    assert len({item["archive_id"] for item in saved}) == len(archives.list_archives()) == 21
    ui = AppTest.from_string("""
import streamlit as st
import pandas as pd
from src.ui.archive_panel import render_archive_panel
st.session_state.setdefault("df", pd.DataFrame({"working": [1]}))
st.session_state.setdefault("analysis_output", {"test_type": "descriptive"})
render_archive_panel()
""", default_timeout=35).run()
    assert not ui.exception and len(ui.button) == 20
    ui.selectbox(key="archive_page").select(2).run()
    assert not ui.exception and len(ui.button) == 1
    ui.text_input(key="archive_search").set_value("study-03.csv 分组").run()
    assert not ui.exception and len(ui.button) == 1
    ui.toggle(key="archive_preview_only").set_value(True).run()
    ui.button[0].click().run()
    assert not ui.exception and "合成报告" in [el.value for el in ui.text]
    assert any("90%" in el.value for el in ui.text)
    assert ui.session_state["df"].columns.tolist() == ["working"]
    assert ui.session_state["analysis_output"]["test_type"] == "descriptive"
    ui.toggle(key="archive_preview_only").set_value(False).run()
    ui.button[0].click().run()
    assert not ui.exception and ui.session_state["file_name"] == "Study-03.csv"
    assert ui.session_state["analysis_output"] is None
    assert "df_schema" not in ui.session_state["_loaded_params"]


@pytest.mark.parametrize("dtype", ["object", "string", "Int64", "category"])
def test_hashing_preserves_missing_positions_and_duplicates(dtype):
    from src.utils.guardrails import hash_column
    frame = pd.DataFrame({"姓名": pd.Series([1, None, 1, 2], dtype=dtype)})
    result = hash_column(frame, "姓名")
    assert result.isna().equals(frame["姓名"].isna())
    assert result.iloc[0] == result.iloc[2] and result.nunique() == 2
    assert len(result.iloc[0]) == 12
    record = archives.archive_analysis(frame, {"test_type": "descriptive"}, "", {})
    restored = archives.load_archive(record["archive_id"])["df"]
    assert restored["姓名"].isna().tolist() == [False, True, False, False]
    assert restored["姓名"].nunique() == 2


def test_legacy_report_is_redacted_without_rewriting_source():
    app = AppTest.from_string("""
from src.ui.renderers import render_archived_report
render_archived_report("合成报告 13800138000", "sample")
""", default_timeout=20).run()
    assert not app.exception and "REDACTED_PHONE" in app.text[0].value
    assert "13800138000" not in app.text[0].value and app.get("download_button")


def test_comparison_preflight_blocks_a_sensitive_value_left_in_final_csv():
    app = AppTest.from_string("""
from src.ui.renderers import render_archived_comparison
render_archived_comparison(
    [{"项目": "来源文件", "档案一": "user@example.com", "档案二": "public.csv"}],
    ["sample1", "sample2"],
)
""", default_timeout=20).run()
    assert not app.exception and "敏感信息" in app.warning[0].value
    assert not app.dataframe and not app.get("download_button")
