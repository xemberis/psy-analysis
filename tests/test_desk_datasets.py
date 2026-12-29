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
    "options", ["[]", "{", '{"columns":"Q1"}', '{"sheet_name":[]}', '{"unknown":true}']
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
