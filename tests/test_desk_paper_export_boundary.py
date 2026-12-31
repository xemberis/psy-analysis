"""Pin publication decisions through real routes and tiny disposable projects."""

import io
import json
import zipfile
from copy import deepcopy

import pytest

from src.desk.engine import analyze
from src.desk.service import _new_run
from tests.test_desk_integration import change, desk, project


FORMATS = ("docx", "html", "markdown", "zip")
PLAN = {"method": "descriptive", "variables": ["score"]}
COMPUTE = object()


def _upload(client, p, route, data, dataset_id=None):
    response = client.post(
        route + "/import",
        data={"revision": str(p["revision"]), **({"dataset_id": dataset_id} if dataset_id else {})},
        files={"file": ("small.csv", data)},
    )
    assert response.is_success, response.text
    return response.json()


def _completed(client, p, index, result=COMPUTE):
    store = client.app.state.service.store
    study = p["studies"][index]
    dataset = study["datasets"][0]
    version = dataset["versions"][-1]
    run = _new_run(study, dataset, version, PLAN, f"fixture-{p['revision']}-{index}")
    if result is COMPUTE:
        result = analyze(store.frame(p["id"], version["asset"]), PLAN)
    run.update(status="success", result=result)
    return store.save(p), run


def _export(client, base, p, fmt):
    return client.post(f"{base}/exports/{fmt}", json={"revision": p["revision"]})


@pytest.fixture
def no_heavy_render(monkeypatch):
    from src.desk import publication, publication_figures

    rendered = []

    def word(parts):
        rendered.append([r["id"] for r in parts["runs"]])
        return b"hollow document fixture"

    monkeypatch.setattr(publication, "as_docx", word)
    monkeypatch.setattr(publication_figures, "figures", lambda _parts: [])
    return rendered


def test_all_formal_formats_follow_the_same_review_after_an_analysis_is_replaced(desk, no_heavy_render):
    store = desk.app.state.service.store
    p, base, first = project(desk)
    p = change(desk, base + "/studies", p, name="另一项合成研究")
    second = base + "/studies/" + p["studies"][1]["id"]
    p = _upload(desk, p, first, b"score\n2\n4\n6\n")
    p = _upload(desk, p, second, b"score\n10\n11\n12\n")
    p, old = _completed(desk, p, 0)
    p, supplemental = _completed(desk, p, 1)
    refs = base + "/paper/refs"
    p = change(desk, refs, p, run_id=old["id"], action="add", role="primary")
    p = change(desk, refs, p, run_id=supplemental["id"], action="add", role="supplementary")
    sections = {"讨论": "这里是一段未替换的合成手稿。"}
    p = change(desk, base + "/paper/save", p, title="合成手稿", sections=sections)

    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 422 and "核对手稿" in response.text
    assert not no_heavy_render
    p = change(desk, base + "/paper/ack", p)
    assert desk.get(base + "/paper/status").json()["can_export"]
    p = change(desk, base + "/paper/save", p, title="合成手稿",
               sections={"讨论": "引用暂缺 [@fixtureMissing]。"})
    assert desk.get(base + "/paper/status").json()["missing_citations"] == ["fixtureMissing"]
    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 422 and "未找到的文献" in response.text
    assert not no_heavy_render
    p = change(desk, base + "/paper/save", p, title="合成手稿", sections=sections)

    dataset = p["studies"][0]["datasets"][0]
    p = _upload(desk, p, first, b"score\n3\n5\n8\n", dataset_id=dataset["id"])
    status = desk.get(base + "/paper/status").json()
    assert not status["can_export"]
    assert [issue["id"] for issue in status["analysis_issues"]] == [old["id"]]
    assert status["refs"][1]["id"] == supplemental["id"] and not status["refs"][1]["stale"]
    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 422 and "失效结果" in response.text
    assert not no_heavy_render

    p, new = _completed(desk, p, 0)
    assert new["plan"] == old["plan"] and new["version_id"] != old["version_id"]
    p = change(desk, refs, p, run_id=new["id"], action="replace", replace_id=old["id"])
    assert p["paper"]["sections"] == sections
    status = desk.get(base + "/paper/status").json()
    assert status["review_required"] and not status["analysis_issues"]
    assert [r["citation_role"] for r in status["refs"]] == ["primary", "supplementary"]
    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 422 and "核对手稿" in response.text
    assert not no_heavy_render

    p = change(desk, base + "/paper/ack", p)
    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 200, response.text
        if fmt == "zip":
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                records = json.loads(archive.read("analysis-records.json"))
            assert [(r["id"], r["version_id"], r["citation_role"]) for r in records] == [
                (new["id"], new["version_id"], "primary"),
                (supplemental["id"], supplemental["version_id"], "supplementary"),
            ]
    assert no_heavy_render == [[new["id"], supplemental["id"]]] * 2

    # A historical archive can contain a paper reference whose analysis disappeared.
    p["studies"][1]["runs"] = []
    p = store.save(p)
    status = desk.get(base + "/paper/status").json()
    assert [issue["id"] for issue in status["analysis_issues"]] == [supplemental["id"]]
    for fmt in FORMATS:
        response = _export(desk, base, p, fmt)
        assert response.status_code == 422 and "失效结果" in response.text
    assert len(no_heavy_render) == 2


@pytest.mark.parametrize("missing_result", [None, {}])
@pytest.mark.parametrize("action", ["add", "replace"])
def test_missing_result_cannot_be_added_or_replace_a_valid_text_result(desk, no_heavy_render, missing_result, action):
    p, base, study = project(desk)
    p = _upload(desk, p, study, b"score\n2\n4\n6\n")
    p, valid = _completed(desk, p, 0, {"title": "文字结果", "summary": "这是合成文字结果。"})
    p, unavailable = _completed(desk, p, 0, missing_result)
    refs = base + "/paper/refs"
    p = change(desk, refs, p, run_id=valid["id"], action="add")
    p = change(desk, base + "/paper/save", p, title="合成测试", sections={"结果": "正文。"})
    p = change(desk, base + "/paper/ack", p)
    report = _export(desk, base, p, "zip")
    assert report.status_code == 200, report.text
    with zipfile.ZipFile(io.BytesIO(report.content)) as archive:
        records = json.loads(archive.read("analysis-records.json"))
    assert records[0]["id"] == valid["id"] and records[0]["result"]["summary"] == "这是合成文字结果。"
    snapshot = deepcopy(p)
    response = desk.post(refs, json={"revision": p["revision"], "run_id": unavailable["id"],
                                    "action": action, "replace_id": valid["id"]})
    assert response.status_code == 422 and "结果" in response.text
    assert desk.get(base).json() == snapshot
