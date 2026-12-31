"""HTTP regressions against real, isolated project and table services."""

from io import BytesIO
import json

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.desk import datasets, tables
from src.desk.service import DeskService
from src.desk.store import ConflictError

CSV = b"id,Q1,Q2\n001,1,4\n002,2,3\n003,3,2\n"


@pytest.fixture
def desk(tmp_path):
    service = DeskService(tmp_path / "projects")
    app = FastAPI()
    app.state.service = service

    @app.exception_handler(ValueError)
    def invalid(request, exc):
        return JSONResponse(
            {"detail": str(exc)},
            status_code=409 if isinstance(exc, ConflictError) else 422,
        )

    @app.exception_handler(KeyError)
    def absent(request, exc):
        return JSONResponse({"detail": "not found"}, status_code=404)

    app.include_router(datasets.router, prefix="/v1")
    project = service.store.create_project("合成问卷")
    prefix = f"/v1/projects/{project['id']}/studies/{project['studies'][0]['id']}"
    with TestClient(app) as client:
        yield client, service, project, prefix
    service.close()


def upload(
    client,
    prefix,
    project,
    *,
    endpoint="import",
    filename="survey.csv",
    data=CSV,
    options=None,
    **fields,
):
    return client.post(
        prefix + "/" + endpoint,
        files={"file": (filename, data, "application/octet-stream")},
        data={
            "revision": project["revision"],
            "options": json.dumps(options or {}),
            **fields,
        },
    )


def imported(desk):
    client, _, project, prefix = desk
    response = upload(client, prefix, project, options={"text_columns": ["id"]})
    assert response.status_code == 200, response.text
    result = response.json()
    dataset = result["studies"][0]["datasets"][0]
    return result, dataset, dataset["versions"][0]


def test_preview_is_read_only_and_preserves_text_identifiers(desk):
    client, svc, project, prefix = desk
    response = upload(
        client,
        prefix,
        project,
        endpoint="import-preview",
        options={"text_columns": ["id"]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["preview"]["rows"] == [
        ["001", 1, 4],
        ["002", 2, 3],
        ["003", 3, 2],
    ]
    assert svc.get(project["id"])["revision"] == project["revision"]
    assert not list((svc.store.root / project["id"] / "assets").iterdir())


def test_transform_creates_version_and_leaves_original_unchanged(desk):
    client, svc, _, prefix = desk
    project, dataset, original = imported(desk)
    body = {
        "revision": project["revision"],
        "dataset_id": dataset["id"],
        "version_id": original["id"],
        "rules": {"reverse": [{"column": "Q2", "min": 1, "max": 5}]},
    }
    preview = client.post(prefix + "/preview-transform", json=body)
    assert preview.status_code == 200, preview.text
    assert preview.json()["preview"]["rows"] == [
        ["001", 1, 2],
        ["002", 2, 3],
        ["003", 3, 4],
    ]
    assert svc.get(project["id"])["revision"] == project["revision"]
    response = client.post(prefix + "/transform", json=body)
    assert response.status_code == 200, response.text
    updated = response.json()["studies"][0]["datasets"][0]
    assert (
        len(updated["versions"]) == 2 and updated["active_version_id"] != original["id"]
    )
    assert svc.store.frame(project["id"], original["asset"])["Q2"].tolist() == [4, 3, 2]
    current = client.get(
        prefix
        + f"/datasets/{dataset['id']}/versions/{updated['active_version_id']}?offset=1&limit=1"
    )
    assert current.status_code == 200
    assert current.json()["rows"] == [["002", 2, 3]] and current.json()["total"] == 3
    body["revision"] = response.json()["revision"]
    assert client.post(prefix + "/transform", json=body).status_code == 409


def test_existing_dataset_import_creates_version_and_rejects_stale_revision(desk):
    client, svc, prior, prefix = desk
    project, dataset, original = imported(desk)
    assert upload(client, prefix, prior).status_code == 409
    response = upload(
        client,
        prefix,
        project,
        dataset_id=dataset["id"],
        data=b"id,Q1,Q2\n004,4,1\n",
        options={"text_columns": ["id"]},
    )
    assert response.status_code == 200, response.text
    result = response.json()["studies"][0]["datasets"]
    assert len(result) == 1 and len(result[0]["versions"]) == 2
    assert svc.store.frame(project["id"], original["asset"])["id"].tolist() == [
        "001",
        "002",
        "003",
    ]


def test_other_research_cannot_read_dataset(desk):
    client, svc, _, prefix = desk
    project, dataset, original = imported(desk)
    updated = svc.add_study(project["id"], project["revision"], "另一研究")
    url = f"/v1/projects/{project['id']}/studies/{updated['active_study_id']}/datasets/{dataset['id']}/versions/{original['id']}"
    assert client.get(url).status_code == 404


def test_persisted_metadata_excludes_preview_rows(desk, monkeypatch):
    client, svc, project, prefix = desk
    parser = tables.parse_upload

    def injected(*args, **kwargs):
        frame, meta = parser(*args, **kwargs)
        meta.update(
            preview={"rows": [["PRIVATE_ANSWER"]]},
            skipped_row_examples=["PRIVATE_LINE"],
        )
        return frame, meta

    monkeypatch.setattr(tables, "parse_upload", injected)
    response = upload(client, prefix, project)
    assert response.status_code == 200
    persisted = json.dumps(svc.get(project["id"]), ensure_ascii=False)
    assert "PRIVATE_ANSWER" not in persisted and "PRIVATE_LINE" not in persisted


def test_excel_preview_selects_sheet(desk):
    client, _, project, prefix = desk
    output = BytesIO()
    with pd.ExcelWriter(output) as writer:
        pd.DataFrame({"value": [1]}).to_excel(writer, sheet_name="第一表", index=False)
        pd.DataFrame({"value": [7, 8]}).to_excel(
            writer, sheet_name="第二表", index=False
        )
    response = upload(
        client,
        prefix,
        project,
        endpoint="import-preview",
        filename="book.xlsx",
        data=output.getvalue(),
        options={"sheet_name": "第二表"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["preview"]["rows"] == [[7], [8]]
    assert response.json()["meta"]["sheets"] == ["第一表", "第二表"]


@pytest.mark.parametrize(
    "options",
    [
        "[]",
        "{",
        '{"columns":"Q1"}',
        '{"sheet_name":[]}',
        '{"sheet_name":true}',
        '{"sheet_name":false}',
        '{"unknown":true}',
    ],
)
def test_bad_settings_preserve_project(desk, options):
    client, svc, project, prefix = desk
    response = client.post(
        prefix + "/import",
        files={"file": ("a.csv", CSV)},
        data={"revision": project["revision"], "options": options},
    )
    assert response.status_code == 422
    assert svc.get(project["id"])["revision"] == project["revision"]


def test_empty_oversized_and_unsupported_files_are_rejected(desk, monkeypatch):
    client, svc, project, prefix = desk
    assert upload(client, prefix, project, data=b"").status_code == 422
    assert upload(client, prefix, project, filename="a.exe").status_code == 422
    monkeypatch.setattr(datasets, "MAX_UPLOAD", 16)
    assert upload(client, prefix, project).status_code == 422
    assert svc.get(project["id"])["studies"][0]["datasets"] == []


def test_no_data_after_filter_is_preview_only(desk):
    client, svc, _, prefix = desk
    project, ds, version = imported(desk)
    body = dict(
        revision=project["revision"],
        dataset_id=ds["id"],
        version_id=version["id"],
        rules={"filters": [{"column": "Q1", "op": "gte", "value": 10}]},
    )
    preview = client.post(prefix + "/preview-transform", json=body)
    assert preview.json()["summary"]["output_n"] == 0
    assert preview.json()["exclusions"][0]["rows"] == [1, 2, 3]
    blocked = client.post(prefix + "/transform", json=body)
    assert blocked.status_code == 422 and "没有保留" in blocked.text
    assert svc.get(project["id"]) == project


def test_review_row_numbers_are_from_source_and_only_in_preview(desk):
    import csv

    client, svc, empty, prefix = desk
    data = b"id,q1,q2,done\n001,1,2,0\n001,2,3,1\n001,99,4,1\n002,99,99,1\n003,1,1,1\n"
    project = upload(
        client, prefix, empty, data=data, options={"text_columns": ["id"]}
    ).json()
    ds = project["studies"][0]["datasets"][0]
    body = dict(
        revision=project["revision"],
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        rules={
            "missing_values": {"q1": [99], "q2": [99]},
            "questionnaire": {
                "completed_only": True,
                "completed_column": "done",
                "completed_value": 1,
                "items": ["q1", "q2"],
                "max_missing": 1,
                "id_column": "id",
                "duplicate_policy": "first",
            },
        },
    )
    preview = client.post(prefix + "/preview-transform", json=body).json()
    assert preview["preview"]["rows"] == [["001", 2, 3, 1], ["003", 1, 1, 1]]
    assert [s["rows"] for s in preview["exclusions"]] == [[1], [4], [3]]
    assert preview["duplicate_rows"] == [2, 3]
    assert "duplicate_rows" not in preview["summary"]
    download = client.post(prefix + "/exclusions.csv", json=body)
    rows = list(csv.reader(download.content.decode("utf-8-sig").splitlines()))
    assert rows[0] == ["处理前输入版本数据行号", "首次排除原因"]
    assert [r[0] for r in rows[1:]] == ["1", "3", "4"]
    assert all(len(r) == 2 for r in rows) and "001" not in download.text
    assert svc.get(project["id"]) == project
    saved = client.post(prefix + "/transform", json=body).json()
    summary = saved["studies"][0]["datasets"][0]["versions"][-1]["summary"]
    assert summary == preview["summary"] and "exclusions" not in summary
    assert client.post(prefix + "/exclusions.csv", json=body).status_code == 409
    active = saved["studies"][0]["datasets"][0]["active_version_id"]
    path = f"{prefix}/datasets/{ds['id']}/versions"
    assert client.get(f"{path}/{active}/exclusions.csv").content == download.content
    assert (
        client.get(f"{path}/{ds['active_version_id']}/exclusions.csv").status_code
        == 422
    )
    assert svc.get(project["id"]) == saved


@pytest.mark.parametrize(
    "policy,maximum,forced_text,kept,missing,duplicates",
    [
        ("review", None, False, [1, 2, 3, 4, 5, 6, 8, 9], [], []),
        ("first", 0, False, [3, 4, 5, 6], [1, 2, 9], [8]),
        ("last", 0, True, [4, 5, 6, 8], [1, 2, 9], [3]),
        ("review", 0, True, [3, 4, 5, 6, 8], [1, 2, 9], []),
    ],
)
def test_questionnaire_whitespace_missing_and_duplicate_order_through_saved_exclusions(
    desk, policy, maximum, forced_text, kept, missing, duplicates
):
    import csv

    client, svc, empty, prefix = desk
    data = (
        b'id,q1,q2,done,source_position\n001," \t ",5,1,1\n001,99,4,1,2\n'
        b'" 001 ",3,4,1,3\n1,2,4,1,4\n,2,4,1,5\n" ",2,4,1,6\n'
        b'001,4,4,0,7\n001,5,1,1,8\n001,,4,1,9\n'
    )
    response = upload(client, prefix, empty, data=data,
                      options={"text_columns": ["id", "q1"] if forced_text else ["id"]})
    assert response.status_code == 200, response.text
    p = response.json()
    ds = p["studies"][0]["datasets"][0]
    source = ds["versions"][0]
    questionnaire = {
        "items": ["q1", "q2"],
        "completed_only": True,
        "completed_column": "done",
        "completed_value": 1,
        "id_column": "id",
        "duplicate_policy": policy,
    }
    if maximum is not None:
        questionnaire["max_missing"] = maximum
    body = dict(revision=p["revision"], dataset_id=ds["id"], version_id=source["id"],
                rules={"missing_values": {"q1": ["99"]}, "questionnaire": questionnaire})
    endpoint = prefix + "/preview-transform"
    response = client.post(endpoint, json=body)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert [row[-1] for row in preview["preview"]["rows"]] == kept
    assert "1" in [row[0] for row in preview["preview"]["rows"]]
    assert [step["rows"] for step in preview["exclusions"]] == (
        [[7]] + ([missing] if missing else []) + ([duplicates] if duplicates else [])
    )
    assert preview["duplicate_rows"] == ([1, 2, 3, 8, 9] if maximum is None else [3, 8])
    assert preview["summary"]["id_check"]["blank"] == 2
    if maximum is None:
        assert preview["preview"]["rows"][0][1] == " \t "
        assert preview["preview"]["rows"][1][1] is None
    download = client.post(prefix + "/exclusions.csv", json=body)
    assert download.status_code == 200
    rows = list(csv.reader(download.content.decode("utf-8-sig").splitlines()))
    assert [int(row[0]) for row in rows[1:]] == sorted([7] + missing + duplicates)
    assert all(len(row) == 2 for row in rows) and "001" not in download.text
    result = client.post(prefix + "/transform", json=body)
    assert result.status_code == 200, result.text
    saved = result.json()["studies"][0]["datasets"][0]["versions"][-1]
    assert saved["summary"] == preview["summary"]
    assert saved["rules"]["questionnaire"].get("blank_answers_as_missing") is (
        True if maximum is not None else None
    )
    base = f"{prefix}/datasets/{ds['id']}/versions/{saved['id']}"
    assert client.get(base + "/exclusions.csv").content == download.content
    assert svc.store.frame(p["id"], source["asset"])["q1"].iloc[0] == " \t "


def test_whitespace_limit_replays_according_to_the_reviewed_version_rules(desk):
    from src.desk.automation import lineage, replay, source_signature

    client, svc, empty, prefix = desk
    data = 'q,source_position\n" \t ",1\n"　",2\n" 99 ",3\nanswer,4\n99,5\n'.encode()
    p = upload(client, prefix, empty, data=data).json()
    study = p["studies"][0]
    ds = study["datasets"][0]
    source = ds["versions"][0]
    frame = svc.store.frame(p["id"], source["asset"])
    rules = {"missing_values": {"q": ["99"]},
             "questionnaire": {"items": ["q"], "max_missing": 0}}

    old, summary = tables.transform(frame, rules)
    assert old["source_position"].tolist() == [1, 2, 3, 4]
    previously_saved = svc.change_table(
        p["id"], p["revision"], study["id"], ds["id"], source["id"], old, rules, summary
    )
    historical = previously_saved["studies"][0]["datasets"][0]
    old_version = historical["versions"][-1]
    base = f"{prefix}/datasets/{ds['id']}/versions"
    report = client.get(f"{base}/{old_version['id']}/exclusions.csv")
    assert report.status_code == 200, report.text
    assert [row[0] for row in report.content.decode("utf-8-sig").splitlines()[1:]] == ["5"]

    active = svc.select(p["id"], previously_saved["revision"], study["id"], ds["id"], source["id"])
    body = {"revision": active["revision"], "dataset_id": ds["id"],
            "version_id": source["id"], "rules": rules}
    permitted = {**rules, "questionnaire": {"items": ["q"], "max_missing": 1}}
    preview = client.post(prefix + "/preview-transform", json={**body, "rules": permitted})
    assert preview.status_code == 200 and preview.json()["summary"]["retained_n"] == 5

    result = client.post(prefix + "/transform", json=body)
    assert result.status_code == 200, result.text
    current = result.json()["studies"][0]["datasets"][0]
    new_version = current["versions"][-1]
    assert svc.store.frame(p["id"], new_version["asset"])["q"].tolist() == [" 99 ", "answer"]
    assert client.get(f"{base}/{old_version['id']}/exclusions.csv").content == report.content

    for dataset, version, expected in [(historical, old_version, [1, 2, 3, 4]),
                                       (current, new_version, [3, 4])]:
        parent, steps = lineage(dataset, version)
        recipe = {"steps": steps, "source_signature": source_signature(parent, frame)}
        (restored, _rules, _summary), = replay(frame, parent, [recipe])
        assert restored["source_position"].tolist() == expected


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("review", [1, 2, 3, 4, 5, 6]),
        ("first", [1, 3, 4, 5, 6]),
        ("last", [2, 3, 4, 5, 6]),
    ],
)
def test_duplicate_ids_do_not_merge_missing_or_distinct_text_ids(policy, expected):
    frame = pd.DataFrame(
        {"id": [" 001", "001", "1", None, "", " "], "order": range(1, 7)}
    )
    result, summary = tables.transform(
        frame, {"questionnaire": {"id_column": "id", "duplicate_policy": policy}}
    )
    assert result["order"].tolist() == expected
    assert summary["id_check"] == {"groups": 1, "rows": 2, "blank": 3}
    assert summary["warnings"]
    assert frame.iloc[0, 0] == " 001"


@pytest.mark.parametrize(
    "rule",
    [
        {"items": ["Q1"], "max_missing": -1},
        {"items": ["Q1"], "max_missing": True},
        {"items": [], "max_missing": 0},
        {"id_column": "id", "duplicate_policy": "guess"},
        {"duplicate_policy": "last"},
    ],
)
def test_bad_questionnaire_filters_are_rejected(rule):
    with pytest.raises(ValueError):
        tables.transform(pd.DataFrame({"id": [1], "Q1": [2]}), {"questionnaire": rule})


def test_full_exclusion_csv_is_not_limited_to_visible_rows(desk):
    client, _, empty, prefix = desk
    data = b"id,q\n" + b"1,0\n" * 129 + b"2,1\n"
    project = upload(client, prefix, empty, data=data).json()
    ds = project["studies"][0]["datasets"][0]
    body = dict(
        revision=project["revision"],
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        rules={"filters": [{"column": "q", "op": "gte", "value": 1}]},
    )
    preview = client.post(prefix + "/preview-transform", json=body).json()
    assert preview["exclusions"][0]["count"] == 129
    assert len(preview["exclusions"][0]["rows"]) <= 50
    records = (
        client.post(prefix + "/exclusions.csv", json=body)
        .content.decode("utf-8-sig")
        .splitlines()
    )
    assert len(records) == 130 and records[-1].startswith("129,")


def test_active_and_historical_version_downloads_are_faithful(desk):
    import csv
    from openpyxl import load_workbook

    client, svc, empty, prefix = desk
    data = b'id,score,=label\n001,-3,=2+3\n002,,@test\n003,5,"abc,def"\n'
    project = upload(
        client, prefix, empty, data=data, options={"text_columns": ["id"]}
    ).json()
    ds = project["studies"][0]["datasets"][0]
    original = ds["active_version_id"]
    body = dict(
        revision=project["revision"],
        dataset_id=ds["id"],
        version_id=original,
        rules={"filters": [{"column": "score", "op": "notna"}]},
    )
    saved = client.post(prefix + "/transform", json=body).json()
    active = saved["studies"][0]["datasets"][0]["active_version_id"]

    def path(vid):
        return f"{prefix}/datasets/{ds['id']}/versions/{vid}/export"

    book = client.get(path(original) + "?format=xlsx")
    assert (
        book.status_code == 200 and "data.xlsx" in book.headers["content-disposition"]
    )
    ws = load_workbook(BytesIO(book.content)).active
    assert list(ws.values) == [
        ("id", "score", "=label"),
        ("001", -3, "=2+3"),
        ("002", None, "@test"),
        ("003", 5, "abc,def"),
    ]
    assert ws["C1"].data_type == ws["C2"].data_type == "s"
    csv_data = client.get(path(active) + "?format=csv")
    assert csv_data.content.startswith(b"\xef\xbb\xbf")
    parsed = list(csv.reader(csv_data.content.decode("utf-8-sig").splitlines()))
    assert len(parsed) == 3 and parsed[1][0] == "001" and float(parsed[1][1]) == -3
    assert (
        parsed[0][2] == "'=label"
        and parsed[1][2] == "'=2+3"
        and parsed[2][2] == "abc,def"
    )
    assert client.get(path(original)).content == svc.store.export_frame(
        project["id"], ds["versions"][0]["asset"]
    )
    assert client.get(path(active) + "?format=xml").status_code == 422
    assert svc.get(project["id"]) == saved


@pytest.mark.parametrize(
    "text", ["原" * 32768, "控制\x05符"], ids=["overlong", "control"]
)
def test_excel_limits_never_silently_clip_answers(text):
    from src.desk.table_download import export_table

    frame = pd.DataFrame({"题目": [text]})
    with pytest.raises(ValueError, match="Excel"):
        export_table(frame, "xlsx")
    assert text in export_table(frame, "csv").body.decode("utf-8-sig")


def test_excel_preserves_long_ids_error_like_text_and_line_breaks():
    from openpyxl import load_workbook
    from src.desk.table_download import export_table

    frame = pd.DataFrame(
        {
            "编号": [123456789012345678],
            "反馈": ["#N/A"],
            "换行": ["甲\n乙"],
            "值": [-2.5],
        }
    )
    book = load_workbook(BytesIO(export_table(frame, "xlsx").body))
    sheet = book.active
    assert list(sheet.values)[1] == ("123456789012345678", "#N/A", "甲\n乙", -2.5)
    assert sheet["B2"].data_type == "s"
    assert sheet.freeze_panes == "A2"


def test_trial_exclusions_keep_original_positions_across_multiple_filters():
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "rt": [300, 300, 50, 400],
            "practice": [0, 1, 0, 0],
            "ok": [1, 1, 1, 0],
        }
    )
    rules = {
        "filters": [{"column": "ok", "op": "eq", "value": 1}],
        "trials": {"subject": "id", "rt": "rt", "min_rt": 100, "max_rt": 800},
    }
    excluded = []
    kept, summary = tables.transform(frame, rules, exclusions=excluded)
    assert kept["id"].tolist() == ["a"]
    assert [rows.tolist() for _, rows in excluded] == [[4], [2], [3]]
    assert summary["excluded_n"] == 3
    assert "exclusions" not in summary


def test_pivot_first_keeps_missing_first_trial_in_saved_paired_data(desk):
    from src.desk.engine import analyze

    client, svc, empty, prefix = desk
    data = (
        b"id,condition,rt\n001,A,\n001,A,410\n001,B,430\n"
        b"002,A,380\n002,B,440\n003,A,420\n003,B,410\n004,A,460\n004,B,450\n"
    )
    project = upload(
        client, prefix, empty, data=data, options={"text_columns": ["id"]}
    ).json()
    ds = project["studies"][0]["datasets"][0]
    body = dict(
        revision=project["revision"],
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        rules={
            "pivot": {
                "subject": "id", "condition": "condition", "value": "rt",
                "aggregation": "first",
            }
        },
    )

    preview = client.post(prefix + "/preview-transform", json=body)
    assert preview.status_code == 200, preview.text
    assert preview.json()["preview"]["rows"][0] == ["001", None, 430]
    assert preview.json()["summary"]["steps"][-1]["incomplete_subjects"] == 1
    saved = client.post(prefix + "/transform", json=body)
    assert saved.status_code == 200, saved.text
    version = saved.json()["studies"][0]["datasets"][0]["versions"][-1]
    assert version["summary"] == preview.json()["summary"]
    frame = svc.store.frame(project["id"], version["asset"])
    assert pd.isna(frame.loc[0, "A"])
    fit = analyze(frame, {"method": "paired_ttest", "variables": ["A", "B"]})
    assert fit["n"] == 3 and "p = 0.6254" in fit["summary"]


@pytest.mark.parametrize("method,expected", [("mean", 500), ("median", 200)])
def test_pivot_aggregates_repeats_and_keeps_only_observed_keys(method, expected):
    frame = pd.DataFrame(
        {
            "id": pd.Categorical(["002", "002", "002", "001"], ["001", "002", "unused"]),
            "condition": pd.Categorical(["B", "B", "B", "A"], ["A", "B", "unused"]),
            "rt": [100, 200, 1200, None],
        }
    )
    result, _ = tables.transform(
        frame,
        {"pivot": {"subject": "id", "condition": "condition", "value": "rt",
                   "aggregation": method}},
    )
    assert result.columns.tolist() == ["id", "B", "A"]
    assert result["id"].tolist() == ["002", "001"]
    assert result.loc[0, "B"] == expected and result["A"].isna().all()
    assert pd.isna(result.loc[1, "B"])


@pytest.mark.parametrize("column,blank", [("id", " "), ("condition", "")])
def test_pivot_rejects_blank_subject_or_condition(column, blank):
    frame = pd.DataFrame({"id": ["001"], "condition": ["A"], "rt": [410]})
    frame.loc[0, column] = blank
    with pytest.raises(ValueError, match="非缺失的被试编号与条件"):
        tables.transform(
            frame, {"pivot": {"subject": "id", "condition": "condition", "value": "rt"}}
        )


@pytest.mark.parametrize("filename", ["task.json", "task.jsonl"])
@pytest.mark.parametrize("nested", [False, True], ids=["top", "nested"])
def test_standard_jspsych_preserves_numeric_ids_through_join(desk, filename, nested):
    client, svc, empty, prefix = desk
    ids = [1, 9007199254740992, 9007199254740993]
    survey = "id,score\n" + "".join(f"{code},9\n" for code in ids)
    first = upload(
        client, prefix, empty, data=survey.encode(), options={"text_columns": ["id"]}
    )
    assert first.status_code == 200, first.text
    trials = []
    for index, code in enumerate([*ids, None]):
        row = {"trial_index": index, "rt": 400 + index, "score_task": index / 2}
        if code is not None:
            if nested:
                row["data"] = {"subject_id": code}
            else:
                row[" subject_id "] = code
        trials.append(row)
    payload = (
        "\n".join(map(json.dumps, trials)) if filename.endswith(".jsonl")
        else json.dumps(trials)
    )
    second = upload(
        client, prefix, first.json(), filename=filename, data=payload.encode(),
        options={"jspsych_standard": True},
    )
    assert second.status_code == 200, second.text
    project = second.json()
    left, right = project["studies"][0]["datasets"]
    frame = svc.store.frame(project["id"], right["versions"][0]["asset"])
    assert frame["participant_id"].iloc[:3].tolist() == list(map(str, ids))
    assert pd.isna(frame["participant_id"].iloc[3])
    assert frame["rt_ms"].tolist() == [400, 401, 402, 403]
    assert frame["score_task"].tolist() == [0, .5, 1, 1.5]
    merged = client.post(
        prefix + "/datasets/merge-preview",
        json={
            "revision": project["revision"], "left_dataset_id": left["id"],
            "right_dataset_id": right["id"], "left_key": "id",
            "right_key": "participant_id", "how": "outer",
        },
    )
    assert merged.status_code == 200, merged.text
    stats = merged.json()["stats"]
    assert (stats["matched_n"], stats["right_missing_n"], stats["output_rows"]) == (3, 1, 4)


@pytest.mark.parametrize("filename", ["task.json", "task.jsonl"])
@pytest.mark.parametrize("standard", [False, True], ids=["general", "standard"])
def test_jspsych_keeps_both_identifiers_when_nested_column_conflicts(filename, standard):
    ids = [9007199254740993, 9007199254740995]
    rows = [
        {"participant_id": ids[0], "worker_id": 2.5, "rt": 37.5, "score": 4.5,
         "data": {"participant_id": ids[1]}},
        {"rt": 0, "score": 1},
    ]
    payload = (
        "\n".join(map(json.dumps, rows)) if filename.endswith(".jsonl")
        else json.dumps(rows)
    )
    frame, _ = tables.parse_upload(
        payload.encode(), filename, {"jspsych_standard": standard}
    )
    for column, expected in zip(["participant_id", "data_participant_id"], ids):
        assert pd.isna(frame[column].iloc[1])
        if standard:
            assert frame[column].iloc[0] == str(expected)
        else:
            assert pd.api.types.is_integer_dtype(frame[column])
            assert int(frame[column].iloc[0]) == expected
    assert frame["worker_id"].iloc[0] == 2.5
    assert frame["rt_ms" if standard else "反应时_ms"].tolist() == [37.5, 0]
    assert frame["score"].tolist() == [4.5, 1]


def test_json_preview_sends_unsafe_integer_ids_exactly_without_changing_saved_values(desk):
    client, svc, empty, prefix = desk
    large = 9007199254740993
    source = json.dumps(
        [
            {"participant_id": large, "data": {"participant_id": large + 2},
             "worker_id": -large, "subject": 9007199254740991, "rt": 37.5,
             "score": large},
            {"rt": 0, "score": 1},
        ]
    ).encode()
    preview = upload(
        client, prefix, empty, endpoint="import-preview", filename="trial.json", data=source
    )
    assert preview.status_code == 200, preview.text
    summary = preview.json()["preview"]
    displayed = dict(zip(summary["columns"], summary["rows"][0], strict=True))
    assert displayed["participant_id"] == str(large)
    assert displayed["data_participant_id"] == str(large + 2)
    assert displayed["worker_id"] == str(-large)
    assert displayed["subject"] == 9007199254740991
    assert displayed["反应时_ms"] == 37.5 and displayed["score"] == large
    profile = {col["name"]: col for col in summary["profile"]}
    for name in ("participant_id", "data_participant_id", "worker_id"):
        assert profile[name]["kind"] == "number" and profile[name]["dtype"] == "Int64"
        assert profile[name]["identifier"] is True
        assert profile[name]["min"] == profile[name]["max"] == displayed[name]
        assert profile[name]["unique"] == profile[name]["missing"] == 1
    assert profile["subject"]["min"] == 9007199254740991
    assert profile["subject"]["identifier"] is True
    assert profile["score"]["max"] == large
    assert "identifier" not in profile["score"]

    saved = upload(client, prefix, empty, filename="trial.json", data=source)
    assert saved.status_code == 200, saved.text
    ds = saved.json()["studies"][0]["datasets"][0]
    version = ds["versions"][0]
    frame = svc.store.frame(empty["id"], version["asset"])
    assert int(frame["participant_id"].iloc[0]) == large
    assert int(frame["data_participant_id"].iloc[0]) == large + 2
    assert int(frame["worker_id"].iloc[0]) == -large and frame["反应时_ms"].iloc[0] == 37.5
    saved_preview = client.get(f"{prefix}/datasets/{ds['id']}/versions/{version['id']}")
    assert saved_preview.status_code == 200, saved_preview.text
    assert saved_preview.json() == summary
