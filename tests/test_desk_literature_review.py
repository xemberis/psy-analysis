"""Local import decisions preserve old evidence and separate different works."""

import copy
import json

import pytest

from src.desk.literature_review import append_selected, canonical_doi, review_import
from src.desk.publication import clean_entry


def record(**changes):
    return clean_entry(
        {
            "title": "Fictional sleep study",
            "authors": ["Example, A"],
            "year": "2026",
            "doi": "10.1234/example",
            "evidence": "Old verified evidence.",
            "locator": "p. 4",
            "key": "sleep26",
            **changes,
        }
    )


def review(entries, incoming):
    p = {"id": "p", "revision": 3, "literature": copy.deepcopy(entries)}
    report = review_import(p, json.dumps(incoming, ensure_ascii=False), "json")
    return p, report


def test_doi_normalization_explains_duplicates_and_does_not_write():
    old = record(doi="https://doi.org/10.1234/Example?download=1")
    p, report = review(
        [old],
        [
            {
                **old,
                "doi": "DOI: 10.1234/EXAMPLE",
                "evidence": "Different incoming evidence.",
            }
        ],
    )
    assert canonical_doi("https://dx.doi.org/10.1234%2FExample") == "10.1234/example"
    row = report["rows"][0]
    assert row["state"] == "duplicate" and not row["selected_default"]
    assert "DOI" in row["matches"][0]["reason"]
    assert row["matches"][0]["has_evidence"]
    assert p["literature"] == [old] and p["revision"] == 3
    assert append_selected(p, report) == 0
    assert p["literature"][0]["evidence"] == "Old verified evidence."


def test_homonymous_different_years_and_authors_stay_separate():
    old = record(doi="")
    p, report = review(
        [old],
        [
            {**old, "year": "2025", "key": "earlier"},
            {**old, "authors": ["Another, B"], "key": "other"},
        ],
    )
    assert [r["state"] for r in report["rows"]] == ["new", "new"]
    assert "年份不同" in report["rows"][0]["matches"][0]["reason"]
    assert "作者记录不同" in report["rows"][1]["matches"][0]["reason"]
    append_selected(p, report)
    assert len(p["literature"]) == 3
    assert len({e["id"] for e in p["literature"]}) == 3
    assert p["literature"][0] == old


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"doi": "10.1234/different"}, "DOI 不同"),
        ({"title": "A different work with a reused DOI"}, "标题不同"),
        ({"year": "2024"}, "年份不同"),
    ],
)
def test_identifier_and_metadata_conflicts_require_review(changes, reason):
    old = record()
    p, report = review([old], [{**old, **changes}])
    assert report["rows"][0]["state"] == "review"
    assert reason in report["rows"][0]["matches"][0]["reason"]
    assert append_selected(p, report) == 0
    append_selected(p, report, [0])
    assert p["literature"][0] == old
    assert p["literature"][1]["id"] != old["id"]


def test_missing_metadata_does_not_count_title_only_as_a_duplicate():
    old = record(doi="", year="")
    p, report = review([old], [{"title": old["title"]}])
    assert report["rows"][0]["state"] == "review"
    assert "信息不足" in report["rows"][0]["matches"][0]["reason"]
    assert not report["rows"][0]["selected_default"]
    append_selected(p, report, [0])
    assert len(p["literature"]) == 2


def test_same_title_author_year_with_different_publication_is_not_auto_deduplicated():
    old = record(doi="", journal="Journal A", pages="1–9")
    p, report = review([old], [{**old, "journal": "Journal B", "pages": "100–108"}])
    assert report["rows"][0]["state"] == "review"
    assert "刊物不同" in report["rows"][0]["matches"][0]["reason"]
    assert "页码不同" in report["rows"][0]["matches"][0]["reason"]
    append_selected(p, report, [0])
    assert [e["journal"] for e in p["literature"]] == ["Journal A", "Journal B"]


def test_full_title_year_author_match_and_file_internal_duplicates_are_visible():
    old = record(doi="")
    p, report = review(
        [old],
        [
            {
                **old,
                "title": "Ｆｉｃｔｉｏｎａｌ sleep-study",
                "evidence": "Incoming notes.",
            },
            {
                "title": "Another synthetic paper",
                "year": "2025",
                "authors": ["Test, C"],
                "key": "sleep26",
            },
            {
                "title": "Another synthetic paper",
                "year": "2025",
                "authors": ["Test, C"],
            },
        ],
    )
    assert [r["state"] for r in report["rows"]] == ["duplicate", "new", "duplicate"]
    assert "完整作者" in report["rows"][0]["matches"][0]["reason"]
    assert report["rows"][2]["matches"][0]["source"] == "incoming"
    assert report["rows"][2]["matches"][0]["position"] == 1
    assert report["rows"][1]["key_change"]
    append_selected(p, report, [1])
    assert len(p["literature"]) == 2
    assert p["literature"][0] == old
    assert p["literature"][1]["key"] == report["rows"][1]["entry"]["key"]


@pytest.mark.parametrize("selected", [[-1], [1], [True], [0, 0], "0"])
def test_invalid_selection_is_rejected_without_mutation(selected):
    p, report = review([], [{"title": "One fictional work"}])
    before = copy.deepcopy(p)
    with pytest.raises(ValueError, match="选择"):
        append_selected(p, report, selected)
    assert p == before


def test_review_and_selected_import_use_current_revision_and_source_digest(tmp_path):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from src.desk.manuscript import router
    from src.desk.service import DeskService

    svc = DeskService(tmp_path / "isolated-literature")
    app = FastAPI()
    app.state.service = svc
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    try:
        p = svc.store.create_project("文献预览合成项目")
        old = record()
        p["literature"] = [old]
        p = svc.store.save(p)
        path = f"/projects/{p['id']}/literature"
        text = json.dumps(
            [
                {**old, "evidence": "Incoming note must not overwrite."},
                {"title": "Different work", "year": "2024", "authors": ["Other, B"]},
            ]
        )
        with TestClient(app) as client:
            payload = {"revision": p["revision"], "format": "json", "text": text}
            preview = client.post(path + "/review", json=payload)
            assert preview.status_code == 200, preview.text
            report = preview.json()
            assert report["counts"] == {"new": 1, "duplicate": 1, "review": 0}
            assert svc.get(p["id"])["revision"] == p["revision"]
            invalid_hash = client.post(
                path + "/import",
                json={**payload, "source_hash": "different", "selected": [1]},
            )
            assert invalid_hash.status_code == 400
            result = client.post(
                path + "/import",
                json={**payload, "source_hash": report["source_hash"], "selected": [1]},
            )
            assert result.status_code == 200, result.text
            after = result.json()
            assert len(after["literature"]) == 2 and after["literature"][0] == old
            assert after["literature"][1]["title"] == "Different work"
            stale = client.post(path + "/review", json=payload)
            assert stale.status_code == 400
            assert svc.get(p["id"])["literature"][0]["evidence"] == old["evidence"]
    finally:
        svc.close()
