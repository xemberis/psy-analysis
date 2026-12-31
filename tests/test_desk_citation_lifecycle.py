"""Exercise literature citation changes through the real local workbench API."""

import pytest

from tests.test_desk_integration import change, desk, project


def record(identifier, key, surname, title, year):
    return {
        "id": identifier,
        "key": key,
        "authors": [f"{surname}, A."],
        "title": title,
        "year": year,
        "evidence": "Synthetic verified passage",
        "locator": "p. 4",
        "note": "Only a synthetic example",
        "source_level": "fulltext",
        "verified": True,
    }


def markdown(desk, base, p):
    return desk.post(base + "/exports/markdown", json={"revision": p["revision"]})


@pytest.mark.parametrize("operation", ["rename", "remove"])
def test_literature_mutation_cannot_free_a_saved_citation_for_another_article(
    desk, operation
):
    p, base, _ = project(desk)
    path = base + "/literature"
    original = record("alpha-id", "fixture-key", "Nebulor", "Fictional Alpha", "2094")
    p = change(desk, path + "/add", p, entry=original)
    sections = {"discussion": "Original claim [@fixture-key]."}
    p = change(desk, base + "/paper/save", p, sections=sections)
    p = change(desk, base + "/paper/ack", p)
    assert "Original claim （Nebulor，2094）" in markdown(desk, base, p).text

    route, fields = (
        ("/add", {"entry": {**original, "key": "renamed-key"}})
        if operation == "rename"
        else ("/remove", {"id": original["id"]})
    )
    response = desk.post(path + route, json={"revision": p["revision"], **fields})
    if response.is_success:
        changed = response.json()
        assert desk.get(base + "/paper/status").json()["missing_citations"] == ["fixture-key"]
        replacement = record("beta-id", "fixture-key", "Quasivo", "Fictional Beta", "2095")
        changed = change(desk, path + "/add", changed, entry=replacement)
        changed = change(desk, base + "/paper/ack", changed)
        result = markdown(desk, base, changed)
        assert result.status_code == 200 and changed["paper"]["sections"] == sections
        pytest.fail(f"Unchanged manuscript exported as {result.text.splitlines()[6]}")
    assert response.status_code == 422
    assert "[@fixture-key]" in response.json()["detail"]
    saved = desk.get(base).json()
    assert saved["revision"] == p["revision"] and saved["paper"]["sections"] == sections
    assert saved["literature"] == p["literature"]

    replacement_text = "Original claim [@alpha-id]." if operation == "rename" else "Original claim."
    saved = change(desk, base + "/paper/save", saved, sections={"discussion": replacement_text})
    saved = change(desk, path + route, saved, **fields)
    saved = change(desk, base + "/paper/ack", saved)
    exported = markdown(desk, base, saved)
    assert exported.status_code == 200
    assert ("Original claim （Nebulor，2094）" in exported.text) == (operation == "rename")
    assert "Quasivo" not in exported.text


def test_metadata_edits_and_removal_of_uncited_duplicates_keep_the_cited_article(desk):
    p, base, _ = project(desk)
    path = base + "/literature"
    original = record("alpha-id", "fixture-key", "Nebulor", "Fictional Alpha", "2094")
    p = change(desk, path + "/add", p, entry=original)
    duplicate = {**original, "id": "dupe-id", "key": "fixture-key-alt", "note": "Copy"}
    p = change(desk, path + "/add", p, entry=duplicate)
    sections = {"discussion": "Claim [@alpha-id]. Unmarked text: fixture-key-alt."}
    p = change(desk, base + "/paper/save", p, sections=sections)
    p = change(desk, base + "/paper/ack", p)
    p = change(desk, path + "/add", p, entry={
        **original, "title": "Fictional Alpha revised", "key": "fixture-key-similar"
    })
    p = change(desk, path + "/remove", p, id=duplicate["id"])
    status = desk.get(base + "/paper/status").json()
    assert status["review_required"] and not status["missing_citations"]
    assert markdown(desk, base, p).status_code == 422
    saved = change(desk, base + "/paper/ack", p)
    exported = markdown(desk, base, saved)
    assert exported.status_code == 200
    assert "Claim （Nebulor，2094）" in exported.text
    assert "Fictional Alpha revised" in exported.text
    assert saved["paper"]["sections"] == sections
    for field in ("id", "evidence", "locator", "note", "verified", "source_level"):
        assert saved["literature"][0][field] == original[field]


def test_an_initially_missing_citation_can_still_be_repaired(desk):
    p, base, _ = project(desk)
    p = change(desk, base + "/paper/save", p,
               sections={"discussion": "Draft evidence [@fixture-key]."})
    assert desk.get(base + "/paper/status").json()["missing_citations"] == ["fixture-key"]
    p = change(desk, base + "/literature/add", p,
               entry=record("alpha-id", "fixture-key", "Nebulor", "Fictional Alpha", "2094"))
    p = change(desk, base + "/paper/ack", p)
    assert "Draft evidence （Nebulor，2094）" in markdown(desk, base, p).text
