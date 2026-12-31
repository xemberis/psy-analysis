import json
from pathlib import Path

import pandas as pd
import pytest

from src.utils import archive_manager, privacy_ethics, usage_logger


def test_sensitive_text_scan_detects_each_pattern_and_masks_samples():
    text = (
        "id 11010519491231002X phone 13800138000 mail user@example.com "
        "key sk-abcdefghijklmnopqrstuvwxyz password=secret"
    )

    findings = privacy_ethics.scan_text_for_sensitive(text, source="fixture")

    assert {finding.pattern_type for finding in findings} == {
        "id_card",
        "phone",
        "email",
        "api_key",
        "password",
    }
    assert all(finding.location == "fixture" for finding in findings)
    assert all("***" in finding.masked_sample for finding in findings)
    assert sum(finding.severity == "high" for finding in findings) == 3


def test_dataframe_scan_can_limit_itself_to_column_names():
    df = pd.DataFrame(
        {
            "email_address": ["person@example.com"],
            "notes": ["call 13800138000"],
        }
    )

    names_only = privacy_ethics.scan_dataframe_for_sensitive(df, column_names_only=True)
    full = privacy_ethics.scan_dataframe_for_sensitive(df)

    assert [finding.pattern_type for finding in names_only] == ["column_name"]
    assert {finding.pattern_type for finding in full} >= {"column_name", "email", "phone"}


def test_scan_does_not_miss_a_late_row_or_duplicate_header():
    df = pd.DataFrame([["正常", "正常"]] * 120 + [["正常", "student@example.com"]],
                      columns=["备注", "备注"])
    assert not privacy_ethics.scan_dataframe_for_sensitive(df, column_names_only=True)
    findings = privacy_ethics.scan_dataframe_for_sensitive(df)
    assert [item.pattern_type for item in findings] == ["email"]


@pytest.mark.parametrize("raw, kind, secret", [
    ("联系student@example.com请保密", "email", "student@example.com"),
    ('{"password": "synthetic token", "method": "anova"}', "password", "synthetic token"),
    ("密码：仅供回归测试", "password", "仅供回归测试"),
])
def test_embedded_private_fields_are_blocked_and_redacted(raw, kind, secret):
    assert not privacy_ethics.export_pre_check(raw)["safe"]
    clean, counts = privacy_ethics.redact_sensitive_text(raw)
    assert counts == {kind: 1} and secret not in clean
    if "anova" in raw:
        assert "anova" in clean


def test_qq_plot_keys_are_not_accounts_but_messenger_values_stay_blocked():
    chart = json.dumps({"qq_show_test": False, "qq_col": "score", "qq_normality_test": True})
    assert privacy_ethics.export_pre_check(chart)["safe"]
    for raw in ("QQ123456789", "QQ：123456789", "QQ号liulab_2023", '{"qq": "liulab_2023"}'):
        assert not privacy_ethics.export_pre_check(raw)["safe"]


def test_export_pre_check_distinguishes_medium_from_high_severity():
    """pd01 / 20260922-1830 后口径：档位仍分 medium／high，但 email 这类 medium **也纳入拦截**。

    改前这条断言 `medium == {"safe": True, ...}`（检出但不拦）——正是卷宗点名的
    "导出预检漏放行 email／password" 现状桩，随判据收紧一并翻正；键集合也钉住，
    少返回一个计数键不会报错，只会让交付摘要里的中风险数静默变 0。
    """
    medium = privacy_ethics.export_pre_check("contact person@example.com")
    high = privacy_ethics.export_pre_check("contact 13800138000")

    assert medium["safe"] is False                      # 扩判据后 email 也拦
    assert [f.severity for f in medium["findings"]] == ["medium"]
    assert (medium["high_count"], medium["medium_count"], medium["blocking_count"],
            medium["total_count"]) == (0, 1, 1, 1)
    assert high["safe"] is False
    assert high["high_count"] == high["total_count"] == 1
    assert (high["medium_count"], high["blocking_count"]) == (0, 1)


def test_cache_discovery_size_and_selective_clear(tmp_path):
    cache = tmp_path / "data" / "cache"
    other = tmp_path / "data" / "tmp"
    cache.mkdir(parents=True)
    other.mkdir(parents=True)
    (cache / "payload.bin").write_bytes(b"x" * 20_000)
    (other / "keep.txt").write_text("keep", encoding="utf-8")

    discovered = privacy_ethics.get_cache_dirs(str(tmp_path))
    result = privacy_ethics.clear_cache(str(tmp_path), targets=["data/cache"])

    by_path = {item["path"]: item for item in discovered}
    assert by_path["data/cache"]["size_mb"] > 0
    assert set(by_path) == {"data/cache", "data/tmp"}
    assert result == {"cleared": ["data/cache"], "errors": []}
    assert cache.is_dir() and list(cache.iterdir()) == []
    assert (other / "keep.txt").exists()


def test_cache_clear_reports_os_errors(tmp_path, monkeypatch):
    cache = tmp_path / "data" / "cache"
    cache.mkdir(parents=True)

    def fail(_path):
        raise OSError("locked")

    monkeypatch.setattr(privacy_ethics.shutil, "rmtree", fail)
    result = privacy_ethics.clear_cache(str(tmp_path))

    assert result["cleared"] == []
    assert "locked" in result["errors"][0]


def test_cache_clear_and_dir_size_skip_symlink_or_junction(tmp_path, monkeypatch):
    import os

    outside = tmp_path / "outside_secret"
    outside.mkdir()
    secret = outside / "important.txt"
    secret.write_bytes(b"x" * 1024)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    linked_cache = data_dir / "cache"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(linked_cache))
    else:
        os.symlink(outside, linked_cache, target_is_directory=True)

    rmtree_called = []
    monkeypatch.setattr(
        privacy_ethics.shutil,
        "rmtree",
        lambda p, *a, **kw: rmtree_called.append(p),
    )

    try:
        assert privacy_ethics._dir_size(str(linked_cache)) == 0
        result = privacy_ethics.clear_cache(str(tmp_path), targets=["data/cache"])
        assert result["cleared"] == []
        assert len(result["errors"]) == 1
        assert "data/cache" in result["errors"][0]
        assert rmtree_called == []
        assert secret.exists()
    finally:
        if linked_cache.exists() or linked_cache.is_symlink():
            os.rmdir(linked_cache) if os.name == "nt" else linked_cache.unlink()


def test_dir_size_skips_linked_child_entries(tmp_path, monkeypatch):
    cache = tmp_path / "data" / "cache"
    nested = cache / "linked_sub"
    nested.mkdir(parents=True)
    real_file = cache / "real.bin"
    linked_file = cache / "alias.bin"
    hidden_file = nested / "nested.bin"
    real_file.write_bytes(b"a" * 100)
    linked_file.write_bytes(b"b" * 500)
    hidden_file.write_bytes(b"c" * 700)

    monkeypatch.setattr(
        privacy_ethics,
        "_is_link",
        lambda p: Path(p) in {nested, linked_file},
    )
    assert privacy_ethics._dir_size(str(cache)) == 100


@pytest.fixture
def isolated_archive(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    monkeypatch.setattr(archive_manager, "ARCHIVE_ROOT", root)
    return root


def test_archive_round_trip_index_and_tag_queries(isolated_archive):
    df = pd.DataFrame({"score": [1, 2], "group": ["a", "b"]})

    saved = archive_manager.archive_analysis(
        df,
        {"test_type": "ttest", "test_name_zh": "T"},
        "# report",
        {"alpha": 0.05},
        tag="course/unsafe",
        file_name="input.csv",
    )

    archive_dir = Path(saved["path"])
    assert archive_dir.is_dir()
    assert {p.name for p in archive_dir.iterdir()} == {"data.csv", "params.json", "report.md"}
    entries = archive_manager.list_archives()
    assert len(entries) == archive_manager.get_archive_count() == 1
    assert entries[0]["archive_id"] == saved["archive_id"]
    assert archive_manager.list_archives("course/unsafe") == entries
    assert archive_manager.list_tags() == ["course/unsafe"]
    assert archive_manager.get_tag_counts() == {"course/unsafe": 1}

    loaded = archive_manager.load_archive(saved["archive_id"])
    pd.testing.assert_frame_equal(loaded["df"], df)
    assert loaded["params"]["params"] == {"alpha": 0.05}
    assert loaded["report"] == "# report"


def test_archive_removes_high_pii_and_records_redaction(isolated_archive):
    df = pd.DataFrame({
        "手机号": ["13800138000", "13900139000"],
        "姓名": ["张三", "李四"],
        "score": [1, 2],
    })
    saved = archive_manager.archive_analysis(df, {"test_type": "descriptive"}, "", {})

    loaded = archive_manager.load_archive(saved["archive_id"])
    assert "手机号" not in loaded["df"].columns
    assert loaded["df"]["姓名"].tolist() != df["姓名"].tolist()
    redaction = loaded["params"]["privacy_redaction"]
    assert redaction["dropped_high_risk_columns"] == ["手机号"]
    assert redaction["hashed_identifier_columns"] == ["姓名"]


def test_archive_redacts_phone_hidden_in_neutral_text_column(isolated_archive):
    df = pd.DataFrame({"备注": ["请联系13800138000"], "score": [1]})

    saved = archive_manager.archive_analysis(df, {"test_type": "descriptive"}, "", {})
    loaded = archive_manager.load_archive(saved["archive_id"])

    assert loaded["df"].loc[0, "备注"] == "请联系[REDACTED_PHONE]"
    report = loaded["params"]["privacy_redaction"]
    assert report["redacted_content_matches"] == {"备注:phone": 1}


def test_archive_without_report_and_invalid_or_missing_index(isolated_archive):
    assert archive_manager.list_archives() == []
    isolated_archive.mkdir(parents=True)
    (isolated_archive / "index.json").write_text("not json", encoding="utf-8")
    assert archive_manager.list_archives() == []
    assert archive_manager.load_archive("missing") is None

    saved = archive_manager.archive_analysis(
        pd.DataFrame({"x": [1]}), {}, "", {}, tag=""
    )
    assert not (Path(saved["path"]) / "report.md").exists()


def test_archive_index_deduplicates_and_limits_history(isolated_archive):
    for index in range(205):
        archive_manager._update_index(
            str(index),
            {
                "archive_id": str(index),
                "timestamp": f"2026-01-01T00:{index:03d}:00",
            },
        )
    archive_manager._update_index(
        "204", {"archive_id": "204", "timestamp": "9999-01-01T00:00:00"}
    )

    entries = archive_manager.list_archives()
    assert len(entries) == 200
    assert entries[0]["archive_id"] == "204"
    assert sum(entry["archive_id"] == "204" for entry in entries) == 1


def test_sanitize_tag_has_safe_fallback_and_length_limit():
    assert archive_manager._sanitize_tag("../../course name") == "coursename"
    assert len(archive_manager._sanitize_tag("a" * 100)) == 50
    assert archive_manager._sanitize_tag("../..") not in {"", ".", ".."}


@pytest.fixture
def isolated_usage_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(usage_logger, "_LOG_DIR", tmp_path / "logs")
    usage_logger.set_enabled(True)
    yield tmp_path / "logs"
    usage_logger.set_enabled(True)


def test_usage_and_error_logging_can_be_disabled_and_summarized(isolated_usage_logs):
    usage_logger.log_event("page_visit", page="home")
    usage_logger.log_event("page_visit")
    usage_logger.log_error("export_failed", severity="warning")
    usage_logger.set_enabled(False)
    usage_logger.log_event("ignored")

    usage = usage_logger.get_usage_summary()
    errors = usage_logger.get_error_summary()

    assert usage_logger.is_enabled() is False
    assert usage["total_events"] == 2
    assert usage["events_by_type"] == {"page_visit": 2}
    assert errors["total_errors"] == 1
    assert errors["errors_by_type"] == {"export_failed": 1}


def test_usage_summaries_ignore_invalid_files(isolated_usage_logs):
    isolated_usage_logs.mkdir(parents=True)
    (isolated_usage_logs / "usage_events_20260101.jsonl").write_text("not json", encoding="utf-8")
    (isolated_usage_logs / "error_events_20260101.jsonl").write_text("{", encoding="utf-8")

    assert usage_logger.get_usage_summary(days=1)["total_events"] == 0
    assert usage_logger.get_error_summary(days=1)["total_errors"] == 0


def test_feedback_package_and_log_cleanup(isolated_usage_logs, tmp_path, monkeypatch):
    class Diagnosis:
        def to_dict(self):
            return {"status": "ok"}

    from src.utils import environment_diagnosis

    monkeypatch.setattr(environment_diagnosis, "run_full_diagnosis", lambda: Diagnosis())
    usage_logger.log_event("visit")
    usage_logger.log_error("failure")

    output = usage_logger.export_feedback_package(tmp_path / "feedback")

    assert json.loads((output / "usage_summary.json").read_text(encoding="utf-8"))["total_events"] == 1
    assert json.loads((output / "error_summary.json").read_text(encoding="utf-8"))["total_errors"] == 1
    assert json.loads((output / "environment_diagnosis.json").read_text(encoding="utf-8")) == {"status": "ok"}
    assert (output / "README.md").exists()

    usage_logger.clear_logs()
    assert list(isolated_usage_logs.glob("*.jsonl")) == []


def test_usage_logger_clear_logs_skips_linked_dir_and_files(tmp_path, monkeypatch):
    import os

    outside = tmp_path / "outside_logs"
    outside.mkdir()
    secret = outside / "usage_events_20260101.jsonl"
    secret.write_text('{"event":"keep"}\n', encoding="utf-8")

    linked_dir = tmp_path / "linked_logs"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(linked_dir))
    else:
        os.symlink(outside, linked_dir, target_is_directory=True)

    monkeypatch.setattr(usage_logger, "_log_dir", lambda: linked_dir)
    try:
        usage_logger.clear_logs()
        assert secret.exists()
    finally:
        if linked_dir.exists() or linked_dir.is_symlink():
            os.rmdir(linked_dir) if os.name == "nt" else linked_dir.unlink()

    real_dir = tmp_path / "real_logs"
    real_dir.mkdir()
    real_log = real_dir / "usage_events_20260101.jsonl"
    linked_log = real_dir / "alias.jsonl"
    real_log.write_text('{"event":"rm"}\n', encoding="utf-8")
    linked_log.write_text('{"event":"keep"}\n', encoding="utf-8")

    monkeypatch.setattr(usage_logger, "_log_dir", lambda: real_dir)
    monkeypatch.setattr(usage_logger, "_is_link", lambda p: Path(p) == linked_log)
    usage_logger.clear_logs()
    assert not real_log.exists()
    assert linked_log.exists()


def test_feedback_logger_clear_skips_linked_dir_and_files(tmp_path, monkeypatch):
    import os
    from src.utils import feedback_logger

    outside = tmp_path / "outside_fb"
    outside.mkdir()
    secret = outside / "fb.jsonl"
    secret.write_text('{"a":1}\n', encoding="utf-8")

    linked_dir = tmp_path / "linked_fb"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(linked_dir))
    else:
        os.symlink(outside, linked_dir, target_is_directory=True)

    try:
        assert feedback_logger.clear_feedback_logs(linked_dir) == 0
        assert secret.exists()
    finally:
        if linked_dir.exists() or linked_dir.is_symlink():
            os.rmdir(linked_dir) if os.name == "nt" else linked_dir.unlink()

    real_dir = tmp_path / "real_fb"
    real_dir.mkdir()
    real_f = real_dir / "one.jsonl"
    linked_f = real_dir / "alias.jsonl"
    real_f.write_text('{"x":1}\n', encoding="utf-8")
    linked_f.write_text('{"y":2}\n', encoding="utf-8")
    monkeypatch.setattr(feedback_logger, "_is_link", lambda p: Path(p) == linked_f)
    assert feedback_logger.clear_feedback_logs(real_dir) == 1
    assert not real_f.exists()
    assert linked_f.exists()


def test_usage_logger_days_le_zero_non_dict_jsonl_and_symlink_guards(tmp_path, monkeypatch):
    from datetime import date

    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(usage_logger, "_LOG_DIR", missing_dir)
    # Readers must not create missing dir
    assert usage_logger.get_usage_summary(days=7)["total_events"] == 0
    assert not missing_dir.exists()

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setattr(usage_logger, "_LOG_DIR", log_dir)
    monkeypatch.setattr(usage_logger, "_ALERTED", set())
    day = date.today().strftime("%Y%m%d")
    ufile = log_dir / f"usage_events_{day}.jsonl"
    efile = log_dir / f"error_events_{day}.jsonl"
    ufile.write_text('123\n["arr"]\n{"event":"ok"}\n', encoding="utf-8")
    efile.write_text('true\n{"error":"boom"}\n', encoding="utf-8")

    # Non-dict JSONL lines skipped cleanly; dict lines counted
    assert usage_logger.get_usage_summary(days=7)["total_events"] == 1
    assert usage_logger.get_error_summary(days=7)["total_errors"] == 1
    # days <= 0 returns empty summary instead of all files
    assert usage_logger.get_usage_summary(days=0)["total_events"] == 0
    assert usage_logger.get_error_summary(days=-1)["total_errors"] == 0

    # Linked dir rejected on both read and write
    monkeypatch.setattr(usage_logger, "_is_link", lambda p: Path(p) == log_dir)
    before = ufile.read_text(encoding="utf-8")
    usage_logger.log_event("should_skip")
    assert ufile.read_text(encoding="utf-8") == before
    assert usage_logger.get_usage_summary(days=7)["total_events"] == 0


def test_feedback_logger_save_session_atomic_and_rejects_links(tmp_path, monkeypatch):
    from src.utils import feedback_logger

    fb_dir = tmp_path / "fb"
    logger = feedback_logger.FeedbackLogger(log_dir=fb_dir)
    logger.log_page_visit("home")
    saved = logger.save_session()
    assert saved.exists()
    assert json.loads(saved.read_text(encoding="utf-8").strip())["page"] == "home"

    monkeypatch.setattr(feedback_logger, "_is_link", lambda p: Path(p) == fb_dir)
    with pytest.raises(OSError, match="符号链接"):
        logger.save_session()


def test_export_feedback_package_rejects_linked_dir_and_files(tmp_path, monkeypatch):
    out_dir = tmp_path / "pkg"
    monkeypatch.setattr(usage_logger, "_is_link", lambda p: Path(p) == out_dir)
    with pytest.raises(OSError, match="符号链接"):
        usage_logger.export_feedback_package(out_dir)

    out_dir.mkdir()
    target = out_dir / "README.md"
    monkeypatch.setattr(usage_logger, "_is_link", lambda p: Path(p) == target)
    with pytest.raises(OSError, match="符号链接"):
        usage_logger.export_feedback_package(out_dir)


def test_wave46_archive_manager_rejects_oversized_files(isolated_archive, monkeypatch):
    df = pd.DataFrame({"score": [1, 2], "group": ["a", "b"]})
    saved = archive_manager.archive_analysis(
        df, {"test_type": "ttest", "test_name_zh": "T"}, "# report", {"alpha": 0.05}
    )
    aid = saved["archive_id"]

    # Oversized data file rejected by _read_checked
    monkeypatch.setattr(archive_manager, "_MAX_DATA_BYTES", 8)
    with pytest.raises(ValueError, match="大小上限"):
        archive_manager.load_archive(aid, include_data=True, include_report=False)

    # Oversized index / params handled cleanly via _MAX_META_BYTES
    monkeypatch.setattr(archive_manager, "_MAX_DATA_BYTES", 100 * 1024 * 1024)
    monkeypatch.setattr(archive_manager, "_MAX_META_BYTES", 8)
    assert archive_manager.list_archives() == []
