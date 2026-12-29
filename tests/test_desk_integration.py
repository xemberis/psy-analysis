"""Research task acceptance with disposable projects and no network services."""

import io
import zipfile
import json
import time

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.desk.api import create_app


ORIGIN = "http://127.0.0.1:8120"


@pytest.fixture
def desk(tmp_path):
    app = create_app(tmp_path / "desk", origin=ORIGIN, ticket="synthetic")
    with TestClient(
        app, base_url=ORIGIN, headers={"X-Psy-Client": "desktop"}
    ) as client:
        assert client.get("/v1/projects").status_code == 401
        assert client.post(
            "/v1/session", headers={"X-Psy-Ticket": "synthetic"}, json={}
        ).is_success
        yield client


def project(client):
    p = client.post("/v1/projects", json={"name": "测试研究"}).json()
    base = "/v1/projects/" + p["id"]
    return p, base, base + "/studies/" + p["active_study_id"]


def change(client, path, p, **data):
    result = client.post(path, json={"revision": p["revision"], **data})
    assert result.is_success, result.text[:200]
    return result.json()


def test_handshake_and_desktop_position(desk):
    assert (
        desk.post(
            "/v1/session", headers={"X-Psy-Ticket": "synthetic"}, json={}
        ).status_code
        == 401
    )
    for key, value in [
        ("Origin", "https://outside.invalid"),
        ("Host", "other.invalid"),
        ("Sec-Fetch-Site", "cross-site"),
        ("X-Psy-Client", ""),
    ]:
        assert desk.get("/v1/projects", headers={key: value}).status_code == 403
    p, _, _ = project(desk)
    pos = dict(pid=p["id"], sid=p["active_study_id"], page="analysis")
    assert desk.post("/v1/location", json=pos).is_success
    assert desk.get("/v1/projects").json()["location"] == pos
    assert desk.post("/v1/location", json={**pos, "page": "bad"}).status_code == 422


def test_second_service_cannot_recover_live_work(desk, tmp_path):
    second = create_app(tmp_path / "desk", origin=ORIGIN, ticket="second")
    with pytest.raises(RuntimeError, match="已经"):
        with TestClient(second):
            pytest.fail("Both servers acquired the same project root")
    assert desk.get("/v1/projects").is_success


def test_local_collection_new_version_triggers_once_and_incomplete_pauses(desk):
    p, base, study = project(desk)
    p = change(desk, base + "/mode", p, mode="auto")
    p = change(
        desk,
        study + "/designs",
        p,
        design=dict(
            title="本地采集",
            kind="survey",
            items=[
                dict(
                    id="Q1", text="第一题", min=1, max=7, reverse=True, dimension="压力"
                ),
                dict(id="Q2", text="第二题", min=1, max=7, dimension="压力"),
            ],
        ),
    )
    design = p["studies"][0]["designs"][0]

    def answer(i, x, y, status="completed"):
        return dict(
            schema="psy-local-v1",
            project_id=p["id"],
            study_id=p["active_study_id"],
            design_id=design["id"],
            design_version=design["version"],
            participant_id=f"person-{i:04}",
            receipt_id=f"response-{i:04}",
            record_revision=1,
            status=status,
            duration_ms=900,
            answers=dict(Q1=x, Q2=y),
        )

    p = change(
        desk,
        study + "/receipts",
        p,
        receipts=[
            answer(i + 1, x, y)
            for i, (x, y) in enumerate([(1, 2), (2, 1), (3, 4), (4, 3)])
        ],
    )
    ds = p["studies"][0]["datasets"][0]
    p = change(
        desk,
        study + "/recipes",
        p,
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        plan={"method": "pearson", "variables": ["Q1", "Q2"]},
        name="相关",
    )
    p = change(desk, study + "/receipts", p, receipts=[answer(5, 5, 5)])
    stop = time.monotonic() + 25
    while time.monotonic() < stop:
        runs = p["studies"][0]["runs"]
        assert len(runs) == 1, p["studies"][0]["recipes"]
        if runs[0]["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
        p = desk.get(base).json()
    run = runs[0]
    assert run["status"] == "success", run.get("error")
    assert run["result"]["n"] == 5
    pairs = next(t for t in run["result"]["tables"] if "相关系数" in t["columns"])
    assert pairs["rows"][0][pairs["columns"].index("相关系数")] == pytest.approx(0.8)
    p = change(desk, study + "/receipts", p, receipts=[answer(6, 6, 3, "interrupted")])
    s = p["studies"][0]
    assert len(s["runs"]) == 1 and s["runs"][0]["stale"]
    assert "中断" in s["recipes"][0]["notice"]
    ds = s["datasets"][0]
    p = change(
        desk,
        study + "/transform",
        p,
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        rules={
            "rename": {"Q1": "反向一"},
            "reverse": [{"column": "反向一", "min": 1, "max": 7}],
        },
    )
    d = p["studies"][0]["datasets"][0]["versions"][-1]["summary"]["dictionary"]
    assert (
        not d["反向一"]["reverse"]
        and d["反向一"]["dimension"] == "压力"
        and "Q1" not in d
    )


def test_500_forms_multisheet_special_missing_reverse_score_and_exclusion(desk):
    p, base, study = project(desk)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"说明": ["请读取另一张工作表"]}).to_excel(
            writer, index=False, sheet_name="介绍"
        )
        df = pd.DataFrame(
            {
                "编号": [f"{i:04}" for i in range(500)],
                "题一": [1, 2, 3, 4, 5] * 100,
                "反向题": [5, 4, 3, 2, 1] * 100,
                "用时": [10] * 5 + [60] * 495,
            }
        )
        df.loc[6, "反向题"] = -99
        df.to_excel(writer, index=False, sheet_name="问卷")
    opts = {"sheet_name": "问卷", "text_columns": ["编号"]}
    data = {"revision": p["revision"], "options": json.dumps(opts)}
    files = {"file": ("survey.xlsx", buf.getvalue())}
    prev = desk.post(study + "/import-preview", data=data, files=files).json()
    assert prev["preview"]["rows"][0][0] == "0000"
    assert prev["preview"]["total"] == 500
    assert not desk.get(base).json()["studies"][0]["datasets"]
    p = desk.post(study + "/import", data=data, files=files).json()
    ds = p["studies"][0]["datasets"][0]
    r = {
        "filters": [{"column": "用时", "op": "gte", "value": 30}],
        "missing_values": {"反向题": [-99]},
        "scales": [
            dict(
                name="均分",
                items=["题一", "反向题"],
                reverse=["反向题"],
                min=1,
                max=5,
                min_answered=2,
                method="mean",
            )
        ],
    }
    fields = dict(rules=r, dataset_id=ds["id"], version_id=ds["active_version_id"])
    check = change(desk, study + "/preview-transform", p, **fields)
    assert check["summary"]["excluded_n"] == 5
    assert [row[-1] for row in check["preview"]["rows"][:5]] == [1, None, 3, 4, 5]
    saved = change(desk, study + "/transform", p, **fields)
    versions = saved["studies"][0]["datasets"][0]["versions"]
    assert [v["rows"] for v in versions] == [500, 495]
    assert versions[1]["parent_id"] == versions[0]["id"]


def test_changed_group_codes_pause_auto_rule(desk):
    p, base, study = project(desk)
    p = change(desk, base + "/mode", p, mode="auto")

    def upload(p, label, **fields):
        csv = ("group,score\nA,1\nA,3\n" + label + ",4\n" + label + ",7\n").encode()
        return desk.post(
            study + "/import",
            data={"revision": p["revision"], **fields},
            files={"file": ("x.csv", csv)},
        ).json()

    p = upload(p, "B")
    ds = p["studies"][0]["datasets"][0]
    p = change(
        desk,
        study + "/recipes",
        p,
        dataset_id=ds["id"],
        version_id=ds["active_version_id"],
        plan={"method": "ttest", "variables": ["score"], "groups": ["group"]},
        name="比较",
    )
    p = upload(p, "C", dataset_id=ds["id"])
    s = p["studies"][0]
    assert not s["runs"]
    assert "类别编码变化" in s["recipes"][0]["notice"]


def test_separate_study_backup_and_exact_parquet_download(desk):
    p = desk.post("/v1/demo", json={}).json()
    first, second = p["studies"]
    d = first["datasets"][0]
    base = "/v1/projects/" + p["id"] + "/studies/"
    version = "/datasets/" + d["id"] + "/versions/" + d["active_version_id"] + "/export"
    exact = desk.get(base + first["id"] + version)
    frame = pd.read_parquet(io.BytesIO(exact.content))
    assert frame.iloc[0, 0] == "S001" and len(frame) == 80
    assert desk.get(base + second["id"] + version).status_code == 404
    bundle = desk.get(base + first["id"] + "/backup")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as z:
        assert len([f for f in z.namelist() if f.endswith(".parquet")]) == 1
        assert second["id"] not in z.read("project.json").decode()
    restored = desk.post(
        "/v1/restore", files={"file": ("study.zip", bundle.content)}
    ).json()
    assert len(restored["studies"]) == 1
    assert restored["studies"][0] == first and restored["paper"]["refs"] == []
    assert restored["id"] != p["id"]


def test_platform_style_tables_agree_without_modifying_sources(desk):
    p, _, base = project(desk)
    variants = [
        (
            "编号,时长,题一,题二\n001,61,2,4\n002,80,1,-99\n003,12,2,3\n",
            "编号",
            {},
            "s",
            -99,
        ),
        (
            "code,duration_ms,A,B\n001,61000,2,4\n002,80000,1,999\n003,12000,2,3\n",
            "code",
            {"code": "编号", "duration_ms": "时长", "A": "题一", "B": "题二"},
            "ms",
            999,
        ),
    ]
    for text, identifier, rename, unit, missing in variants:
        options = json.dumps({"text_columns": [identifier], "rename": rename})
        p = desk.post(
            base + "/import",
            data={"revision": p["revision"], "options": options},
            files={"file": ("survey.csv", text.encode())},
        ).json()
        ds = p["studies"][0]["datasets"][-1]
        rules = {
            "missing_values": {"题二": [missing]},
            "questionnaire": {
                "duration": "时长",
                "duration_unit": unit,
                "min_seconds": 60,
            },
            "scales": [
                dict(
                    name="均分",
                    items=["题一", "题二"],
                    reverse=["题二"],
                    min=1,
                    max=5,
                    min_answered=2,
                    method="mean",
                )
            ],
        }
        result = change(
            desk,
            base + "/preview-transform",
            p,
            rules=rules,
            dataset_id=ds["id"],
            version_id=ds["active_version_id"],
        )
        assert [(r[0], r[-1]) for r in result["preview"]["rows"]] == [
            ("001", 2),
            ("002", None),
        ]
        assert result["summary"]["excluded_n"] == 1
        assert len(ds["versions"]) == 1 and ds["versions"][0]["rows"] == 3


def test_category_export_retains_numeric_order_and_drops_unselected_columns(desk, tmp_path):
    """Use a real temporary project and run the stored plan through both downloads."""
    p, base, study = project(desk)
    csv = b"arm,response,private\n" + b"".join(
        f"{arm},{label},SECRET\n".encode()
        for arm, label, n in [(2, "Z", 8), (2, "A", 2), (10, "Z", 3), (10, "A", 7)]
        for _ in range(n)
    )
    uploaded = desk.post(
        study + "/import", data={"revision": p["revision"]}, files={"file": ("test.csv", csv)}
    )
    assert uploaded.is_success, uploaded.text[:100]
    p = uploaded.json()
    ds = p["studies"][0]["datasets"][0]
    p = change(
        desk, study + "/runs", p, request_id="fisher-export-1",
        dataset_id=ds["id"], version_id=ds["active_version_id"],
        plan={"method": "fisher_exact", "variables": ["arm", "response"],
              "groups": [], "options": {"alternative": "less"}},
    )
    stop = time.monotonic() + 20
    run = p["studies"][0]["runs"][0]
    while run["status"] in {"queued", "running"} and time.monotonic() < stop:
        time.sleep(.05)
        run = desk.get(base).json()["studies"][0]["runs"][0]
    assert run["status"] == "success", run.get("error")
    assert run["result"]["settings"]["row_order"] == [2, 10]
    url = study + "/runs/" + run["id"]
    script = desk.get(url + "/syntax/r")
    data = desk.post(url + "/r-input")
    assert script.is_success and data.is_success
    code = script.json()["code"]
    assert '"less", c("number","text")' in code
    assert "SECRET" not in code and b"SECRET" not in data.content
    assert list(pd.read_csv(io.BytesIO(data.content)).columns) == ["arm", "response"]
    assert run["result"]["statistics"]["p"] == pytest.approx(.03488925934746368)

    from tests.test_desk_categorical_reference import _run

    _run(tmp_path, code, data.content,
         'stopifnot(tab[1,1]==2); near(fit$p.value,.03488925934746368); near(answer$sample_OR,3/28)')
