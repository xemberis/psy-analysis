"""发布门禁输出与完整模式覆盖契约。"""

from scripts import release_gate


def test_changed_implementation_or_replaced_frontend_invalidates_run(monkeypatch):
    before = {"frontend": {"source": "original"}, "files": {"run.bat": "v1"}}
    for snapshot in (
        {**before, "frontend": {"source": "replaced"}},
        {**before, "files": {}},
        {**before, "files": {"run.bat": "v2"}},
        {**before, "files": {"run.bat": "v1", "tests/test_new.py": "new"}},
    ):
        monkeypatch.setattr(release_gate, "_release_snapshot", lambda: snapshot)
        assert not release_gate._check_release_snapshot(before)[0]


def test_isolated_feed_has_only_weights_and_preserves_the_source(tmp_path, monkeypatch):
    source = tmp_path / "data" / "literature_feed"
    source.mkdir(parents=True)
    for name in ("domain_weights.yaml", "method_weights.yaml", "trending_weights.yaml"):
        (source / name).write_text("weights: {}\n", encoding="utf-8")
    for name in ("feed.sqlite", "llm_budget.json", "private.yaml"):
        (source / name).write_text("excluded", encoding="utf-8")
    monkeypatch.setattr(release_gate, "ROOT", tmp_path)
    monkeypatch.setenv("LITERATURE_FEED_DATA_ROOT", str(source))
    target = release_gate._prepare_feed(tmp_path)
    assert {f.name for f in target.iterdir()} == {
        "domain_weights.yaml",
        "method_weights.yaml",
        "trending_weights.yaml",
    }
    (target / "method_weights.yaml").write_text("modified", encoding="utf-8")
    assert (source / "method_weights.yaml").read_text(
        encoding="utf-8"
    ) == "weights: {}\n"


def test_feed_preflight_rejects_missing_configuration(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(release_gate, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        release_gate._prepare_feed(tmp_path)


def test_real_child_failure_preserves_stdout_stderr_and_code():
    code, text = release_gate.run_cmd(
        [
            release_gate.PYTHON,
            "-c",
            "import sys;print('before');print('problem',file=sys.stderr);sys.exit(7)",
        ],
        timeout=20,
    )
    assert code == 7 and "before" in text and "problem" in text


def test_pytest_summary_ignores_trailing_docs_link():
    output = "100 passed, 2 skipped in 3.0s\n-- Docs: https://docs.pytest.org/"
    assert release_gate._pytest_summary(output) == "100 passed, 2 skipped in 3.0s"


def test_full_gate_exposes_required_system_level_contracts():
    required = {
        release_gate.check_statistics_and_evidence,
        release_gate.check_privacy_ai_integrity,
        release_gate.check_workspace_compatibility,
        release_gate.check_accessible_ui_flow,
        release_gate.check_performance_budget,
    }
    assert all(callable(check) for check in required)


def test_unit_gate_partitions_without_losing_failures(monkeypatch):
    calls = []

    def run(cmd, timeout):
        calls.append((cmd, timeout))
        return (-1, "TIMEOUT after 600s") if len(calls) == 1 else (0, "8 passed in 4s")

    monkeypatch.setattr(release_gate, "run_cmd", run)
    passed, evidence = release_gate.check_unit_tests()
    assert not passed and "TIMEOUT" in evidence and "8 passed" in evidence
    regular, *special = calls
    excluded = {
        entry.removeprefix("--ignore=")
        for entry in regular[0]
        if entry.startswith("--ignore=")
    }
    targets = [
        entry
        for cmd, _ in special
        for entry in cmd
        if entry.startswith("tests/") and entry.endswith(".py")
    ]
    assert len(set(targets)) == len(targets)
    assert set(targets) == excluded
    assert "tests/test_e2e_v52_paths.py" in targets
    assert "tests/test_playwright_golden_research_flow.py" in targets


def test_full_gate_discovers_all_tests_once():
    offline, *parts = release_gate._groups(True)
    assigned = [name for _, _, files, _ in parts for name in files]
    ignored = [arg.removeprefix("--ignore=") for arg in offline[2]]
    assert set(ignored) == set(assigned) and len(assigned) == len(set(assigned))
    assert all((release_gate.ROOT / name).is_file() for name in assigned)
    desk = {
        path.relative_to(release_gate.ROOT).as_posix()
        for path in (release_gate.ROOT / "tests").glob("test_desk_*.py")
    }
    assert desk == set(next(group[2] for group in parts if group[0] == "desk"))
    assert {
        "tests/test_browser_analysis_flow.py",
        "tests/test_apa_tables.py",
        "tests/test_playwright_e2e.py",
        "tests/test_desk_browser.py",
    } <= set(assigned)


def test_full_check_rejects_empty_or_skipped_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(release_gate, "run_cmd", lambda *a, **kw: (0, "ok"))
    for raw in (
        "<testsuite/>",
        "<testsuite><testcase><skipped/></testcase></testsuite>",
        "<testsuite><testcase><error/></testcase></testsuite>",
        "<testsuite>",
    ):
        (tmp_path / "probe.xml").write_text(raw, encoding="utf-8")
        assert not release_gate._run_group("probe", "probe", [], 5, tmp_path)[0]
