"""Small questionnaire checks through cleaning, alpha and shareable provenance."""

import io
import json
import zipfile
from statistics import variance

import pandas as pd
import pytest

from src.desk import tables
from src.desk.engine import analyze
from src.desk.publication import export_file
from tests.test_desk_datasets import desk, upload
from tests.test_desk_experiment_statistics import manuscript


CSV = b"a,b,c,answer\n1,5,1,agree\n2,4,2,agree\n3,3,4,agree\n4,2,4,agree\n5,1,5,agree\n2,oops,3,agree\n"


def _rules(global_reverse=False):
    return {
        "missing_values": {"b": ["synthetic-sentinel"]},
        "questionnaire": {"items": ["a", "b", "c", "answer"], "max_missing": 0},
        "reverse": [{"column": "b", "min": 1, "max": 5}] if global_reverse else [],
        "scales": [{
            "name": "score", "items": ["a", "b", "c"], "min": 1, "max": 5,
            "reverse": [] if global_reverse else ["b"], "min_answered": 3,
        }],
    }


def _alpha(columns):
    totals = [sum(row) for row in zip(*columns, strict=True)]
    k = len(columns)
    return k / (k - 1) * (1 - sum(map(variance, columns)) / variance(totals))


@pytest.mark.parametrize("global_reverse", [False, True], ids=["subscale", "item"])
def test_scored_invalid_answer_counts_as_missing_in_new_revision(desk, global_reverse):
    client, svc, empty, prefix = desk
    original = upload(client, prefix, empty, data=CSV)
    assert original.status_code == 200, original.text
    project = original.json()
    ds = project["studies"][0]["datasets"][0]
    body = dict(revision=project["revision"], dataset_id=ds["id"],
                version_id=ds["active_version_id"], rules=_rules(global_reverse))

    preview = client.post(prefix + "/preview-transform", json=body)
    assert preview.status_code == 200, preview.text
    assert preview.json()["preview"]["total"] == 5
    assert preview.json()["exclusions"][0]["rows"] == [6]
    saved = client.post(prefix + "/transform", json=body)
    assert saved.status_code == 200, saved.text
    version = saved.json()["studies"][0]["datasets"][0]["versions"][-1]
    assert version["summary"]["retained_n"] == 5
    frame = svc.store.frame(project["id"], version["asset"])
    assert frame["answer"].tolist() == ["agree"] * 5
    assert frame["score"].tolist() == pytest.approx([1, 2, 10 / 3, 4, 5])
    assert frame["b"].tolist() == (
        [1, 2, 3, 4, 5] if global_reverse else list("54321")
    )
    if global_reverse:
        expected = ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 4, 4, 5])
        fit = analyze(frame, {"method": "reliability", "variables": ["a", "b", "c"]})
        assert fit["n"] == 5
        assert fit["statistics"]["estimate"] == pytest.approx(_alpha(expected))
        stats = next(table["rows"] for table in fit["tables"] if table["title"] == "题目分析")
        for i, row in enumerate(stats):
            assert row[4] == pytest.approx(_alpha(expected[:i] + expected[i+1:]))
    replay = client.get(f"{prefix}/datasets/{ds['id']}/versions/{version['id']}/exclusions.csv")
    assert replay.status_code == 200, replay.text
    assert "6,所选 4 题中缺失 ≤ 0 题" in replay.content.decode("utf-8-sig")


def test_saved_older_revision_keeps_the_original_exclusion_replay(desk):
    client, svc, empty, prefix = desk
    project = upload(client, prefix, empty, data=CSV).json()
    study = project["studies"][0]
    ds = study["datasets"][0]
    parent = ds["versions"][0]
    rules = _rules(global_reverse=True)
    source = svc.store.frame(project["id"], parent["asset"])
    old, summary = tables.transform(source, rules, scoring_missing_as_empty=False)
    assert len(old) == 6 and pd.isna(old.loc[5, "b"])
    saved = svc.change_table(project["id"], project["revision"], study["id"],
                             ds["id"], parent["id"], old, rules, summary)
    version = saved["studies"][0]["datasets"][0]["versions"][-1]
    report = client.get(f"{prefix}/datasets/{ds['id']}/versions/{version['id']}/exclusions.csv")
    assert report.status_code == 200, report.text
    assert len(report.content.decode("utf-8-sig").splitlines()) == 1


def test_one_allowed_missing_answer_keeps_the_row_but_not_in_complete_case_alpha():
    source, _ = tables.parse_upload(CSV, "survey.csv")
    rules = _rules(global_reverse=True)
    rules["questionnaire"]["max_missing"] = 1
    frame, summary = tables.transform(source, rules)
    assert summary["retained_n"] == 6
    assert pd.isna(frame.loc[5, "score"])
    assert analyze(frame, {"method": "reliability", "variables": ["a", "b", "c"]})["n"] == 5

    rules["questionnaire"]["max_missing"] = 0
    source.loc[5, "b"] = "99"
    with pytest.raises(ValueError, match="越界值"):
        tables.transform(source, rules)


def test_paper_rules_keep_subscale_keying_and_missing_limit_without_raw_values():
    source, _ = tables.parse_upload(CSV, "survey.csv")
    rules = _rules()
    frame, summary = tables.transform(source, rules)
    plan = {"method": "reliability", "variables": ["a", "c"]}
    fit = analyze(frame, plan)
    version = dict(id="v", rows=len(frame), columns=list(frame), rules=rules, summary=summary)
    project = manuscript(plan, fit, versions=[version])
    payload, _, _ = export_file(project, "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as paper:
        encoded = paper.read("analysis-records.json")
        assert b"synthetic-sentinel" not in encoded and b"oops" not in encoded and b"agree" not in encoded
        assert not any(name.endswith(".parquet") for name in paper.namelist())
        record = json.loads(encoded)[0]
    saved_rules = record["provenance"]["chain"][-1]["rules"]
    assert saved_rules["scales"][0]["reverse"] == ["b"]
    assert saved_rules["questionnaire"]["max_missing"] == 0
    assert record["provenance"]["chain"][-1]["scoring_missing_as_empty"] is True
