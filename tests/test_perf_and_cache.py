"""P0-7: 性能日志和缓存管理测试。"""

import pytest
import json
import time
from pathlib import Path
from unittest.mock import patch
from src.utils.perf_logger import (
    log_perf_event,
    read_perf_log,
    clear_perf_log,
    perf_summary,
    perf_timer,
    PERF_LOG_PATH,
)
from src.utils.cache_manager import (
    scan_cache,
    clear_category,
    clear_all_cache,
    clear_expired,
    format_size,
    CacheReport,
)


class TestPerfLogger:
    @pytest.fixture(autouse=True)
    def setup_teardown(self, tmp_path, monkeypatch):
        test_log = tmp_path / "perf_log.jsonl"
        monkeypatch.setattr("src.utils.perf_logger.PERF_LOG_PATH", test_log)
        monkeypatch.setattr("src.utils.perf_logger._ENABLED", True)
        self.log_path = test_log
        yield
        if test_log.exists():
            test_log.unlink()

    def test_log_event_creates_file(self):
        log_perf_event("test_event", duration_ms=100)
        assert self.log_path.exists()

    def test_log_event_jsonl_format(self):
        log_perf_event("zip_export", duration_ms=1500, project_id="demo")
        lines = self.log_path.read_text(encoding="utf-8").strip().split("\n")
        entry = json.loads(lines[0])
        assert entry["event"] == "zip_export"
        assert entry["duration_ms"] == 1500
        assert entry["project_id"] == "demo"
        assert "timestamp" in entry

    def test_read_perf_log(self):
        log_perf_event("a", duration_ms=10)
        log_perf_event("b", duration_ms=20)
        entries = read_perf_log()
        assert len(entries) == 2

    def test_clear_perf_log(self):
        log_perf_event("x", duration_ms=5)
        count = clear_perf_log()
        assert count >= 1
        assert not self.log_path.exists()

    def test_perf_summary(self):
        log_perf_event("export", duration_ms=100)
        log_perf_event("export", duration_ms=200)
        log_perf_event("analysis", duration_ms=50)
        summary = perf_summary()
        assert summary["total_events"] == 3
        assert summary["by_event"]["export"]["count"] == 2
        assert summary["by_event"]["export"]["avg_ms"] == 150

    def test_perf_timer_context(self):
        with perf_timer("test_op", project="demo"):
            time.sleep(0.01)
        entries = read_perf_log()
        assert len(entries) == 1
        assert entries[0]["event"] == "test_op"
        assert entries[0]["duration_ms"] >= 10

    def test_perf_timer_error(self):
        with pytest.raises(ValueError):
            with perf_timer("failing_op"):
                raise ValueError("test error")
        entries = read_perf_log()
        assert entries[0]["status"] == "error"
        assert entries[0]["error_type"] == "ValueError"

    def test_perf_log_empty_clear_tail_and_symlink_guards(self, monkeypatch):
        from src.utils import perf_logger

        # Empty file -> clear returns 0 (not 1)
        self.log_path.write_text("", encoding="utf-8")
        assert clear_perf_log() == 0
        assert not self.log_path.exists()

        # Tail read with last_n and last_n <= 0
        for i in range(5):
            log_perf_event(f"evt_{i}", duration_ms=i)
        tail = read_perf_log(last_n=2)
        assert [e["event"] for e in tail] == ["evt_3", "evt_4"]
        assert read_perf_log(last_n=0) == []

        # Symlinked log file -> log/read/clear all refuse without touching file
        monkeypatch.setattr(perf_logger, "_is_link", lambda p: Path(p) == self.log_path)
        before = self.log_path.read_text(encoding="utf-8")
        log_perf_event("should_skip", duration_ms=1)
        assert self.log_path.read_text(encoding="utf-8") == before
        assert read_perf_log() == []
        assert clear_perf_log() == 0
        assert self.log_path.exists()


class TestCacheManager:
    def test_scan_empty_cache(self):
        report = scan_cache()
        assert isinstance(report, CacheReport)

    def test_format_size_bytes(self):
        assert format_size(500) == "500 B"

    def test_format_size_kb(self):
        assert "KB" in format_size(2048)

    def test_format_size_mb(self):
        assert "MB" in format_size(2 * 1024 * 1024)

    def test_clear_nonexistent_category(self):
        count = clear_category("nonexistent_category")
        assert count == 0

    def test_clear_expired_no_crash(self):
        count = clear_expired(max_age_hours=0)
        assert isinstance(count, int)

    def test_junction_or_symlink_dir_not_traversed_or_deleted(self, tmp_path, monkeypatch):
        import os
        from src.utils import cache_manager

        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "keep.txt"
        secret.write_text("do-not-delete", encoding="utf-8")

        cache_dir = tmp_path / "temp_figures"
        cache_dir.mkdir()
        regular = cache_dir / "ok.png"
        regular.write_bytes(b"1234")
        old_time = time.time() - 7200
        os.utime(regular, (old_time, old_time))
        os.utime(secret, (old_time, old_time))

        linked = cache_dir / "linked_dir"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(linked))
        else:
            os.symlink(outside, linked, target_is_directory=True)

        monkeypatch.setattr(cache_manager, "CACHE_DIRS", {"temp_figures": cache_dir})
        try:
            report = scan_cache()
            assert [e.path for e in report.entries] == [regular]
            assert report.total_size_bytes == 4

            expired = clear_expired(max_age_hours=1)
            assert expired == 1
            assert not regular.exists()
            assert secret.exists()

            # Recreate regular file and verify clear_category also skips junction
            regular.write_bytes(b"abcd")
            removed = clear_category("temp_figures")
            assert removed == 1
            assert not regular.exists()
            assert secret.exists()
        finally:
            if linked.exists() or linked.is_symlink():
                os.rmdir(linked) if os.name == "nt" else linked.unlink()

    def test_linked_root_and_perf_log_skipped(self, tmp_path, monkeypatch):
        from src.utils import cache_manager

        cache_dir = tmp_path / "zip_cache"
        cache_dir.mkdir()
        (cache_dir / "a.zip").write_bytes(b"zip")
        perf_dir = tmp_path / "data"
        perf_dir.mkdir()
        perf_file = perf_dir / "perf_log.jsonl"
        perf_file.write_text('{"event":"x"}\n', encoding="utf-8")

        monkeypatch.setattr(
            cache_manager,
            "CACHE_DIRS",
            {"zip_cache": cache_dir, "perf_logs": perf_dir},
        )
        monkeypatch.setattr(
            cache_manager,
            "_is_link",
            lambda p: Path(p) in {cache_dir, perf_file},
        )

        report = scan_cache()
        assert report.total_files == 0
        assert clear_category("zip_cache") == 0
        assert clear_category("perf_logs") == 0
        assert (cache_dir / "a.zip").exists()
        assert perf_file.exists()

    def test_clear_category_ignores_per_file_oserror(self, tmp_path, monkeypatch):
        from src.utils import cache_manager

        cache_dir = tmp_path / "pdf_temp"
        cache_dir.mkdir()
        locked = cache_dir / "locked.pdf"
        removable = cache_dir / "ok.pdf"
        locked.write_bytes(b"1")
        removable.write_bytes(b"2")

        monkeypatch.setattr(cache_manager, "CACHE_DIRS", {"pdf_temp": cache_dir})
        orig_unlink = Path.unlink

        def flaky_unlink(self, *args, **kwargs):
            if self.name == "locked.pdf":
                raise PermissionError("locked")
            return orig_unlink(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", flaky_unlink)
        assert clear_category("pdf_temp") == 1
        assert locked.exists()
        assert not removable.exists()

    def test_literature_cache_skips_linked_dir_and_files(self, tmp_path, monkeypatch):
        import os
        from src.utils import memory_manager

        outside = tmp_path / "outside_lit"
        outside.mkdir()
        secret = outside / "keep.json"
        secret.write_text('{"a": 1}', encoding="utf-8")
        old_time = time.time() - 30 * 86400
        os.utime(secret, (old_time, old_time))

        linked_dir = tmp_path / "linked_lit_cache"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(linked_dir))
        else:
            os.symlink(outside, linked_dir, target_is_directory=True)

        monkeypatch.setattr(memory_manager, "_literature_cache_dir", lambda: linked_dir)
        try:
            assert memory_manager.get_cache_stats() == {"file_count": 0, "total_mb": 0.0}
            assert memory_manager.cleanup_literature_cache(older_than_days=1) == {
                "cleaned": 0,
                "freed_mb": 0.0,
            }
            assert secret.exists()
        finally:
            if linked_dir.exists() or linked_dir.is_symlink():
                os.rmdir(linked_dir) if os.name == "nt" else linked_dir.unlink()

        # Regular dir with one real old json and one linked json
        real_dir = tmp_path / "real_lit_cache"
        real_dir.mkdir()
        old_real = real_dir / "old.json"
        linked_file = real_dir / "alias.json"
        old_real.write_text('{"x": 1}', encoding="utf-8")
        linked_file.write_text('{"y": 2}', encoding="utf-8")
        os.utime(old_real, (old_time, old_time))
        os.utime(linked_file, (old_time, old_time))

        monkeypatch.setattr(memory_manager, "_literature_cache_dir", lambda: real_dir)
        monkeypatch.setattr(
            memory_manager,
            "_is_link",
            lambda p: Path(p) == linked_file,
        )
        stats = memory_manager.get_cache_stats()
        assert stats["file_count"] == 1
        res = memory_manager.cleanup_literature_cache(older_than_days=1)
        assert res["cleaned"] == 1
        assert not old_real.exists()
        assert linked_file.exists()

    def test_crawler_clear_cache_skips_linked_dir_and_files(self, tmp_path, monkeypatch):
        import os
        from src.paper_writer import literature_crawler

        outside = tmp_path / "outside_crawler"
        outside.mkdir()
        secret = outside / "keep.json"
        secret.write_text('{"a": 1}', encoding="utf-8")
        old_time = time.time() - 72 * 3600
        os.utime(secret, (old_time, old_time))

        linked_dir = tmp_path / "linked_crawler_cache"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(linked_dir))
        else:
            os.symlink(outside, linked_dir, target_is_directory=True)

        monkeypatch.setattr(literature_crawler, "_CACHE_DIR", linked_dir)
        try:
            literature_crawler.clear_cache(older_than_hours=1)
            assert secret.exists()
        finally:
            if linked_dir.exists() or linked_dir.is_symlink():
                os.rmdir(linked_dir) if os.name == "nt" else linked_dir.unlink()

        real_dir = tmp_path / "real_crawler_cache"
        real_dir.mkdir()
        old_real = real_dir / "old.json"
        linked_file = real_dir / "alias.json"
        old_real.write_text('{"x": 1}', encoding="utf-8")
        linked_file.write_text('{"y": 2}', encoding="utf-8")
        os.utime(old_real, (old_time, old_time))
        os.utime(linked_file, (old_time, old_time))

        monkeypatch.setattr(literature_crawler, "_CACHE_DIR", real_dir)
        monkeypatch.setattr(
            literature_crawler,
            "_is_link",
            lambda p: Path(p) == linked_file,
        )
        literature_crawler.clear_cache(older_than_hours=1)
        assert not old_real.exists()
        assert linked_file.exists()

    def test_crawler_load_and_save_cache_hardening(self, tmp_path, monkeypatch):
        from datetime import datetime
        from src.paper_writer import literature_crawler

        # 1. _load_cache must not create missing cache dir
        missing_dir = tmp_path / "does_not_exist"
        monkeypatch.setattr(literature_crawler, "_CACHE_DIR", missing_dir)
        assert literature_crawler._load_cache("q", "crossref") is None
        assert not missing_dir.exists()

        # 2. _save_cache writes atomically and _load_cache reads back
        cache_dir = tmp_path / "crawler_cache"
        monkeypatch.setattr(literature_crawler, "_CACHE_DIR", cache_dir)
        res = literature_crawler.CrawlResult(
            query="anxiety",
            total_found=1,
            references=[
                literature_crawler.CrawledReference(
                    title="Test", authors=["A"], year=2025, journal="J"
                )
            ],
            source="crossref",
            search_time=datetime.now().isoformat(),
        )
        literature_crawler._save_cache("anxiety", "crossref", res)
        loaded = literature_crawler._load_cache("anxiety", "crossref")
        assert loaded is not None and loaded.cached is True and len(loaded.references) == 1

        # 3. Malformed search_time returns None instead of raising ValueError
        cache_files = list(cache_dir.glob("*.json"))
        assert len(cache_files) == 1
        cache_files[0].write_text(
            json.dumps({"search_time": "not-a-timestamp", "references": []}),
            encoding="utf-8",
        )
        assert literature_crawler._load_cache("anxiety", "crossref") is None

        # 4. Linked _CACHE_DIR is skipped on both save and load
        monkeypatch.setattr(literature_crawler, "_is_link", lambda p: Path(p) == cache_dir)
        literature_crawler._save_cache("other", "crossref", res)
        assert len(list(cache_dir.glob("*.json"))) == 1
        assert literature_crawler._load_cache("anxiety", "crossref") is None

        # 5. Oversized crawler cache file returns None
        monkeypatch.setattr(literature_crawler, "_is_link", lambda p: False)
        monkeypatch.setattr(literature_crawler, "_MAX_CACHE_BYTES", 8)
        assert literature_crawler._load_cache("anxiety", "crossref") is None
