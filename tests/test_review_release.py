"""Review a failed release without overwriting its status or changing coverage."""

import json

import pytest

from scripts import review_release


def xml(path, name="browser", outcome=""):
    path.write_text(
        f'<testsuite><testcase classname="tests.test_flow" name="{name}">{outcome}</testcase>'
        '<testcase classname="tests.test_flow" name="control"/></testsuite>',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(
        review_release, "_groups", lambda full: [("ui", "浏览器", [], 5)]
    )
    checks = {
        key: {"ok": True} for key in ("ZIP 导出", "Word 导出", "模板完整性", "性能预算")
    }
    checks["测试"] = {"ok": False, "message": "未通过 浏览器"}
    (tmp_path / "summary.json").write_text(
        json.dumps({"full": True, "ok": False, "checks": checks}), encoding="utf-8"
    )
    xml(tmp_path / "ui.xml", outcome="<failure/>")
    return tmp_path


def test_case_identity_and_original_gate_are_preserved(report):
    old = (report / "summary.json").read_bytes()
    other = xml(report / "other.xml", "other")
    skipped = xml(report / "skipped.xml", outcome="<skipped/>")
    passed = xml(report / "passed.xml")
    for sample in ([], [other], [skipped], [passed, skipped]):
        assert review_release.review(report, sample)["unresolved"] == [
            "tests.test_flow::browser"
        ]
    result = review_release.review(report, [other, passed])
    assert not result["original_gate_ok"] and not result["unresolved"]
    assert result["after_rechecks"] == {"passed": 2} and result["additional"] == {
        "passed": 1
    }
    assert (report / "summary.json").read_bytes() == old


def test_no_approval_from_interrupted_or_duplicated_evidence(report):
    xml(report / "ui.xml")
    with pytest.raises(ValueError, match="原始退出状态"):
        review_release.review(report, [])
    xml(report / "ui.xml", name="control", outcome="<error/>")
    with pytest.raises(ValueError, match="重复"):
        review_release.review(report, [])
    (report / "ui.xml").unlink()
    with pytest.raises(FileNotFoundError):
        review_release.review(report, [])


def test_export_failure_cannot_be_repaired_by_pytest(report):
    path = report / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["checks"]["Word 导出"]["ok"] = False
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Word 导出"):
        review_release.review(report, [xml(report / "passed.xml")])
