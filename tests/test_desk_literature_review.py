"""Local import decisions preserve old evidence and separate different works."""

import copy
import json

import pytest

from src.desk.literature_review import append_selected, canonical_doi, review_import
from src.desk.publication import clean_entry
from tests.test_desk_integration import change, desk, project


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


def batch_text(fmt, rows):
    if fmt == "json":
        return json.dumps(rows)
    if fmt == "bibtex":
        return "\n".join(
            f"@article{{batch{i}, title={{{row['title']}}}, "
            f"author={{{row['authors'][0]}}}, year={{{row['year']}}}, "
            f"doi={{{row.get('doi', '')}}}}}"
            for i, row in enumerate(rows)
        )
    return "\n".join(
        f"TY  - JOUR\nTI  - {row['title']}\nAU  - {row['authors'][0]}\n"
        f"PY  - {row['year']}\nDO  - {row.get('doi', '')}\nER  -"
        for row in rows
    )


@pytest.mark.parametrize(
    "fmt,doi",
    [
        ("ris", "DOI: 10.99999/EXAMPLE"),
        ("bibtex", "https://dx.doi.org/10.99999%2FExample?view=one"),
        ("json", "https://doi.org/10.99999/example#notes"),
    ],
)
def test_batch_review_and_manual_selection_keep_prior_and_cross_window_evidence(
    desk, fmt, doi
):
    p, base, _ = project(desk)
    path = base + "/literature"
    old = record(doi="10.99999/example", note="Existing reading note", verified=True)
    p = change(desk, path + "/add", p, entry=old)
    source = {k: old[k] for k in ("title", "authors", "year")}
    different_author = {**source, "authors": ["Another, B"]}
    rows = [
        {**source, "doi": doi},
        different_author,
        different_author,
        {**source, "year": "2025"},
    ]
    if fmt == "json":
        rows[0].update(id=old["id"], evidence="Imported evidence")
    text = batch_text(fmt, rows)
    preview = change(desk, path + "/review", p, format=fmt, text=text)
    assert [row["state"] for row in preview["rows"]] == [
        "duplicate",
        "new",
        "duplicate",
        "new",
    ]
    assert [row["index"] for row in preview["rows"] if row["selected_default"]] == [1, 3]
    assert preview["rows"][0]["matches"][0]["has_evidence"]
    assert any(
        match["source"] == "incoming" and match["position"] == 1
        and match["state"] == "duplicate"
        for match in preview["rows"][2]["matches"]
    )

    updated = {**old, "evidence": "Window B reading evidence", "locator": "p. 9"}
    latest = change(desk, path + "/add", p, entry=updated)
    payload = {"format": fmt, "text": text, "selected": [0, 2]}
    stale = desk.post(
        path + "/import",
        json={**payload, "revision": p["revision"], "source_hash": preview["source_hash"]},
    )
    assert stale.status_code == 409
    assert desk.get(base).json()["literature"] == [updated]
    refreshed = change(desk, path + "/review", latest, format=fmt, text=text)
    saved = change(
        desk, path + "/import", latest, **payload, source_hash=refreshed["source_hash"]
    )
    original, kept_library_duplicate, kept_incoming_duplicate = saved["literature"]
    assert original == updated
    assert len({e["id"] for e in saved["literature"]}) == 3
    assert kept_library_duplicate["doi"] == doi
    assert kept_incoming_duplicate["authors"] == ["Another, B"]
    assert all(e["year"] == old["year"] for e in saved["literature"])


def test_null_json_metadata_does_not_turn_into_a_shared_doi_or_evidence(desk):
    p, base, _ = project(desk)
    path = base + "/literature"
    rows = [
        {"title": "Synthetic work A", "doi": None, "year": None, "evidence": None},
        {"title": "Synthetic work B", "doi": None, "key": None, "note": None},
    ]
    text = batch_text("json", rows)
    report = change(desk, path + "/review", p, format="json", text=text)
    assert report["counts"] == {"new": 2, "duplicate": 0, "review": 0}
    saved = change(
        desk, path + "/import", p, format="json", text=text,
        source_hash=report["source_hash"], selected=[0, 1],
    )
    assert [e["title"] for e in saved["literature"]] == [r["title"] for r in rows]
    for entry in saved["literature"]:
        assert all(
            entry[field] == "" for field in ("doi", "year", "evidence", "key", "note")
        )


def test_null_json_title_is_rejected_instead_of_creating_a_literal_none(desk):
    p, base, _ = project(desk)
    response = desk.post(
        base + "/literature/review",
        json={"revision": p["revision"], "format": "json", "text": '[{"title": null}]'},
    )
    assert response.status_code == 422
    assert "文献标题" in response.json()["detail"]
