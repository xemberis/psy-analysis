"""Participant identity, custom inhibition and source boundaries in the research desk."""

import io
import json
import os
import time
import zipfile
from copy import deepcopy

import pytest
from docx import Document
from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.experiment import export_jspsych_offline_html, verify_v2_receipts
from src.desk.offline import clean_design, export_page, receipt_frame
from src.desk.publication import draft_sections, fingerprint, paper_status
from src.desk.publication_lineage import run_lineage

CODES = ["01", "001", "0001", "PID_0001"]
SURVEY = {
    "kind": "survey",
    "title": "量表",
    "items": [{"id": "Q1", "text": "紧张程度"}],
}
TASK = {
    "kind": "experiment",
    "engine": "jspsych_v8",
    "paradigm": "custom_blocks",
    "title": "圆形辨别",
    "instructions": "圆形按 J，三角不按键。",
    "stages": [
        {
            "id": "block",
            "kind": "trial_block",
            "randomize": False,
            "timeout_ms": 1400,
            "fixation_ms": 160,
            "iti_ms": 120,
            "trials": [
                {"stimulus": "圆形", "condition": "按键", "correct_key": "j"},
                {"stimulus": "三角", "condition": "抑制", "correct_key": None},
            ],
        }
    ],
}


def record(pid, sid, ed, code, i=0):
    return {
        "project_id": pid,
        "study_id": sid,
        "schema": "psy-local-v2",
        "receipt_id": f"answer_{i:03d}",
        "participant_id": code,
        "seed": 3,
        "design_id": ed["id"],
        "design_version": ed["version"],
        "record_revision": 1,
        "status": "completed",
        "duration_ms": 2100,
        "trials": [
            {
                "trial_index": 0,
                "trial_id": "B1_T001",
                "stimulus_id": "cb_1_001",
                "response": "j",
                "rt_ms": 300 + i * 40,
            },
            {
                "trial_index": 1,
                "trial_id": "B1_T002",
                "stimulus_id": "cb_1_002",
                "response": None,
                "rt_ms": None,
            },
        ],
    }


@pytest.fixture
def desk(tmp_path):
    origin = "http://127.0.0.1:8766"
    app = create_app(tmp_path / "desk", origin=origin, ticket="local-check")
    with TestClient(
        app, base_url=origin, headers={"Origin": origin, "X-Psy-Client": "desktop"}
    ) as c:
        c.post(
            "/v1/session", headers={"X-Psy-Ticket": "local-check"}, json={}
        ).raise_for_status()
        p = c.post("/v1/projects", json={"name": "隔离研究"}).json()
        pid, sid = p["id"], p["active_study_id"]
        base = f"/v1/projects/{pid}/studies/{sid}"

        def edit(path, **kw):
            r = c.post(base + path, json={"revision": p["revision"], **kw})
            assert r.status_code == 200, r.text[:300]
            p.update(r.json())

        edit("/designs", design=SURVEY)
        edit("/designs", design=TASK)
        sd, ed = p["studies"][0]["designs"]
        edit(
            "/bundles",
            title="连测",
            survey_design_id=sd["id"],
            experiment_design_id=ed["id"],
        )
        yield c, app.state.service.store, p, base, edit


@pytest.mark.parametrize(
    "key",
    [
        "participant_id",
        "receipt_id",
        "collection_status",
        "duration_ms",
        "design_id",
        "design_version",
    ],
)
def test_question_code_never_replaces_metadata(key):
    bad = {"id": key, "text": "评分"}
    with pytest.raises(ValueError, match=key):
        clean_design({**SURVEY, "items": [bad]})
    old = clean_design(SURVEY)
    old["items"][0]["id"] = key
    before = deepcopy(old)
    project = {"id": "p", "studies": [{"id": "s", "designs": [old]}]}
    rec = {
        "schema": "psy-local-v1",
        "project_id": "p",
        "study_id": "s",
        "design_id": old["id"],
        "design_version": old["version"],
        "receipt_id": "receipt_01",
        "participant_id": "Subject_A",
        "duration_ms": 4900,
        "status": "completed",
        "answers": {key: 1},
    }
    with pytest.raises(ValueError, match=key):
        receipt_frame(project, "s", [rec])
    with pytest.raises(ValueError, match=key):
        export_page("p", "s", old)
    with pytest.raises(ValueError, match=key):
        export_jspsych_offline_html(
            "p",
            "s",
            {"kind": "bundle", "survey_design": old, "experiment_design": TASK},
        )
    assert old == before


def test_historical_reserved_question_refused_before_writing_either_table(desk):
    c, store, p, base, _ = desk
    sd, ed, bd = p["studies"][0]["designs"]
    sd["items"][0]["id"] = "participant_id"
    p = store.save(p)
    pid, sid = p["id"], p["active_study_id"]
    sr = {
        "schema": "psy-local-v1",
        "project_id": pid,
        "study_id": sid,
        "design_id": sd["id"],
        "design_version": sd["version"],
        "receipt_id": "survey_01",
        "participant_id": "Subject_A",
        "duration_ms": 4900,
        "status": "completed",
        "answers": {"participant_id": 1},
    }
    pair = {
        "schema": "psy-local-bundle-v1",
        "project_id": pid,
        "study_id": sid,
        "bundle_id": bd["id"],
        "participant_id": "Subject_A",
        "survey_receipt": sr,
        "experiment_receipt": record(pid, sid, ed, "Subject_A"),
    }
    for item in [sr, pair]:
        for route in ["/receipts/preview", "/receipts"]:
            r = c.post(
                base + route, json={"revision": p["revision"], "receipts": [item]}
            )
            assert r.status_code == 422 and "participant_id" in r.text
    r = c.post(
        base + "/bundles",
        json={
            "revision": p["revision"],
            "title": "新连测",
            "survey_design_id": sd["id"],
            "experiment_design_id": ed["id"],
        },
    )
    assert r.status_code == 422 and "participant_id" in r.text
    assert not store.get(pid)["studies"][0]["datasets"]


def test_non_task_key_placeholder_only_on_inhibition(desk):
    c, _, p, base, edit = desk
    _, ed, _ = p["studies"][0]["designs"]
    sid = p["active_study_id"]
    er = record(p["id"], sid, ed, "01")
    er["trials"][1].update(response="other", rt_ms=280)
    df, _, _ = verify_v2_receipts(p, sid, [er])
    assert df["outcome"].tolist() == ["correct", "false_alarm"]
    assert df["correct"].tolist() == [True, False]
    r = c.post(
        base + f"/designs/{ed['id']}/pilot-receipt",
        json={"receipt": {**er, "pilot": True}},
    )
    assert r.json()["formal_accuracy"] == 0.5
    for index, key in [(0, "other"), (1, "x")]:
        bad = deepcopy(er)
        bad["trials"][index]["response"] = key
        with pytest.raises(ValueError, match="按键"):
            verify_v2_receipts(p, sid, [bad])
    edit("/receipts", receipts=[er])
    alt = dict(er, receipt_id="another001")
    preview = c.post(base + "/receipts/preview", json={"receipts": [er, alt]}).json()
    assert preview["duplicates"] == 1 and preview["reused_participants"] == 1


@pytest.fixture
def offline_browser():
    if os.environ.get("PSY_DESK_BROWSER") != "1":
        pytest.skip("opt-in local Chromium")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        yield browser
        browser.close()


def start(page):
    page.locator("#psy-consent-check").check()
    page.locator("#psy-start-btn").click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.wait_for_timeout(215)
    page.keyboard.press("j")
    page.get_by_text("三角", exact=True).wait_for()


def finish(page, key):
    with page.expect_download() as dl:
        if key:
            page.wait_for_timeout(190)
            page.keyboard.press(key)
    return json.loads(dl.value.path().read_text(encoding="utf-8-sig"))


def exported_page(c, base, design, tmp_path):
    r = c.get(base + f"/designs/{design['id']}/offline")
    assert r.status_code == 200
    path = tmp_path / (design["kind"] + ".html")
    path.write_bytes(r.content)
    return path.as_uri()


def test_codes_survive_actual_browser_submission_and_saved_merge(
    desk, offline_browser, tmp_path
):
    c, store, p, base, edit = desk
    _, ed, bd = p["studies"][0]["designs"]
    pairs, observed = [], []
    page = offline_browser.new_page(offline=True, accept_downloads=True)
    page.set_default_timeout(10000)
    for design in [ed, bd]:
        uri = exported_page(c, base, design, tmp_path)
        for i, code in enumerate(CODES):
            page.goto(uri)
            if design == bd:
                page.locator("#psy-bundle-pid").fill(code)
                page.locator(f'input[value="{i + 1}"]').check()
                page.locator("#psy-bundle-next").click()
            else:
                page.locator("#psy-pid-input").fill(code)
            start(page)
            key = ["x", "j", None, "k"][i]
            saved = finish(page, key)
            assert saved["participant_id"] == code
            if design == bd:
                assert saved["survey_receipt"]["participant_id"] == code
                pairs.append(saved)
            er = saved.get("experiment_receipt", saved)
            assert er["participant_id"] == code
            assert er["trials"][1]["response"] == ["other", "j", None, "other"][i]
            result, _, _ = verify_v2_receipts(p, p["active_study_id"], [er])
            final = result.iloc[1]
            assert final["outcome"] == ("false_alarm" if key else "correct_rejection")
            assert bool(final["correct"]) == (key is None)
            observed.append(
                [design["kind"], code, key, er["trials"][1]["response"], final["outcome"]]
            )
    page.close()
    preview = c.post(base + "/receipts/preview", json={"receipts": pairs}).json()
    assert preview["accepted"] == 4 and not preview.get("reused_participants")
    edit("/receipts", receipts=pairs)
    left, right = p["studies"][0]["datasets"]
    edit(
        "/transform",
        dataset_id=right["id"],
        version_id=right["active_version_id"],
        rules={"trial_metrics": ed["design_contract"]["recommended_cleaning"]},
    )
    edit(
        "/datasets/merge",
        left_dataset_id=left["id"],
        right_dataset_id=right["id"],
        left_key="participant_id",
        right_key="participant_id",
        how="inner",
        duplicate_policy="error",
    )
    ds = store.get(p["id"])["studies"][0]["datasets"]
    frames = [store.frame(p["id"], d["versions"][-1]["asset"]) for d in ds]
    for f in frames:
        assert sorted(f["participant_id"]) == sorted(CODES)
    merged = frames[-1].set_index("participant_id").loc[CODES]
    assert merged["Q1"].tolist() == [1, 2, 3, 4]
    assert merged["抑制_正确率"].tolist() == [0, 0, 1, 0]
    (tmp_path / "codes.json").write_text(
        json.dumps(observed, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    merged[["Q1", "抑制_正确率"]].to_csv(tmp_path / "merged.csv", encoding="utf-8-sig")


def test_checkpoint_matches_current_person_and_requires_consent(
    desk, offline_browser, tmp_path
):
    c, _, p, base, _ = desk
    ed = p["studies"][0]["designs"][1]
    uri = exported_page(c, base, ed, tmp_path)
    page = offline_browser.new_page(offline=True, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_default_timeout(10000)
    code = page.locator("#psy-pid-input")
    consent = page.locator("#psy-consent-check")
    resume = page.locator("#psy-resume-btn")
    page.goto(uri + "?pid=Subject_A")
    start(page)
    page.goto(uri + "?pid=Subject_B")
    assert code.input_value() == "Subject_B"
    assert "Subject_A" not in page.locator("body").inner_text()
    assert not consent.is_checked() and not resume.count()
    page.locator("#psy-start-btn").click()
    assert "知情同意" in page.locator("#psy-intro-error").inner_text()
    page.screenshot(path=tmp_path / "B.png")
    start(page)
    page.goto(uri)
    assert not resume.count()
    code.fill("Subject_A")
    assert resume.count() == 1
    consent.check()
    code.fill("Subject_C")
    assert not resume.count() and not consent.is_checked()
    for who in ["Subject_A", "Subject_B"]:
        page.goto(uri + "?pid=" + who)
        assert resume.is_visible()
        resume.click()
        assert "知情同意" in page.locator("#psy-intro-error").inner_text()
        assert not consent.is_checked()
        if who == "Subject_A":
            for width in [1440, 768, 375]:
                page.set_viewport_size({"width": width, "height": 940})
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                page.screenshot(path=tmp_path / f"resume-{width}.png")
        consent.check()
        resume.click()
        page.get_by_text("三角", exact=True).wait_for()
        rec = finish(page, None)
        assert (rec["participant_id"], rec["record_revision"], len(rec["trials"])) == (
            who,
            2,
            2,
        )
        assert (
            c.post(base + "/receipts/preview", json={"receipts": [rec]}).json()[
                "accepted"
            ]
            == 1
        )
        page.reload()
        assert not resume.count()
    assert not errors
    page.close()


def test_external_source_boundary_survives_transform_and_paper_exports(desk, tmp_path):
    c, store, p, base, edit = desk
    ed = p["studies"][0]["designs"][1]
    pid, sid = p["id"], p["active_study_id"]
    project = f"/v1/projects/{pid}"
    edit(
        "/receipts", receipts=[record(pid, sid, ed, f"Sample_{i}", i) for i in range(6)]
    )
    raw = p["studies"][0]["datasets"][0]
    edit(
        "/transform",
        dataset_id=raw["id"],
        version_id=raw["active_version_id"],
        rules={"trial_metrics": ed["design_contract"]["recommended_cleaning"]},
    )
    wide = p["studies"][0]["datasets"][0]

    def paper(route, **params):
        r = c.post(
            f"{project}/paper/{route}", json={"revision": p["revision"], **params}
        )
        assert r.status_code == 200, r.text[:220]
        p.update(r.json())

    def publish(ds, method, variables, expected_n, label):
        plan = {"method": method, "variables": variables, "groups": [], "options": {}}
        edit(
            "/runs",
            dataset_id=ds["id"],
            version_id=ds["active_version_id"],
            plan=plan,
            request_id="check-" + ds["active_version_id"],
        )
        deadline = time.monotonic() + 65
        while time.monotonic() < deadline:
            p.update(c.get(project).json())
            run = p["studies"][0]["runs"][-1]
            if run["status"] not in {"queued", "running"}:
                break
            time.sleep(0.08)
        assert run["status"] == "success", run.get("error")
        assert run["result"]["n"] == expected_n
        paper("refs", run_id=run["id"], action="add")
        draft = c.get(project + "/paper/suggestions").json()["sections"]
        paper(
            "save",
            title="合成数据验证",
            sections={k: draft[k] for k in ("methods", "results")},
        )
        paper("ack")
        outputs = [draft["methods"]]

        def word(doc):
            return "\n".join(x.text for x in Document(io.BytesIO(doc)).paragraphs)

        for fmt in ["markdown", "docx", "zip"]:
            r = c.post(project + "/exports/" + fmt, json={"revision": p["revision"]})
            assert r.status_code == 200, r.text[:180]
            (tmp_path / f"{label}.{fmt}").write_bytes(r.content)
            if fmt == "markdown":
                outputs.append(r.content.decode())
            elif fmt == "docx":
                outputs.append(word(r.content))
            else:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    outputs.extend(
                        [
                            z.read("manuscript.md").decode(),
                            word(z.read("manuscript.docx")),
                        ]
                    )
                    source = json.loads(z.read("processing-records.json"))[0]
                    chain = source["chain"]
                    assert source["dataset_id"] == ds["id"]
                    assert source["dataset_name"] == (
                        ds["name"] if label == "same" else "外部导入数据"
                    )
        for document in outputs[1:]:
            assert ("圆形辨别" in document) == (label == "same")
            assert ("外部导入数据" in document) == (label == "external")
        for text in outputs:
            assert ("自定义阶段" in text) == (label == "same")
            assert ("共回收 6 份" in text) == (label == "same")
            assert ("反应时保留范围" in text) == (label == "same")
            assert f"{expected_n} 个有效观测" in text
        return run, chain

    r1, chain = publish(wide, "descriptive", ["按键_平均RT"], 6, "same")
    assert [x["version_id"] for x in chain] == [
        raw["active_version_id"],
        wide["active_version_id"],
    ]
    paper("refs", run_id=r1["id"], action="remove")
    csv = b"x,y\n1,2\n2,5\n3,4\n4,6\n5,5\n6,10\n7,13\n"
    r = c.post(
        base + "/import",
        data={"revision": p["revision"], "dataset_id": raw["id"]},
        files={"file": ("independent.csv", csv, "text/csv")},
    )
    assert r.status_code == 200, r.text[:220]
    p.update(r.json())
    imported = p["studies"][0]["datasets"][0]
    fresh = imported["versions"][-1]
    assert imported["name"] == wide["name"]
    assert not fresh.get("parent_id") and "design_contract" not in fresh["summary"]
    assert fresh["columns"] == ["x", "y"]
    assert imported["versions"][:2] == wide["versions"]
    assert len(store.frame(pid, wide["versions"][-1]["asset"])) == 6
    r2, chain = publish(imported, "regression", ["y", "x"], 7, "external")
    assert (
        len(chain) == 1
        and not chain[0].get("design_id")
        and chain[0]["external_import"]
    )

    # An older saved project can contain obsolete ancestry and design tags.
    legacy = deepcopy(p)
    v = legacy["studies"][0]["datasets"][0]["versions"][-1]
    v["parent_id"] = wide["active_version_id"]
    v["summary"].update(design_id=ed["id"], design_contract=ed["design_contract"])
    original = deepcopy(legacy)
    assert run_lineage(legacy, r2)["chain"] == chain
    assert "自定义阶段" not in draft_sections(legacy)["methods"]
    assert legacy == original
    # A review made under the former source assumptions cannot silently pass.
    previous = deepcopy(legacy)
    previous["studies"][0]["datasets"][0]["versions"][-1]["summary"].pop("kind")
    legacy["paper"]["review_fingerprint"] = fingerprint(previous)
    assert paper_status(legacy)["review_required"]
    edit(
        "/transform",
        dataset_id=raw["id"],
        version_id=fresh["id"],
        rules={"rename": {"x": "X"}},
    )
    revised = p["studies"][0]["datasets"][0]["versions"][-1]
    assert not revised["summary"].get("design_id")
    chain = run_lineage(p, {**r2, "version_id": revised["id"]})["chain"]
    assert [x["version_id"] for x in chain] == [fresh["id"], revised["id"]]


def test_actual_studio_pilot_three_inhibition_outcomes(
    offline_browser, tmp_path, monkeypatch
):
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "desk"
    store = Store(root)
    p = store.create_project("抑制按键验收")
    task = deepcopy(TASK)
    trials = task["stages"][0]["trials"]
    trials.extend([{**trials[-1], "stimulus": label} for label in ["正方形", "菱形"]])
    p["studies"][0]["designs"] = [clean_design(task)]
    store.save(p)
    with local_app(root) as (url, _):
        page = offline_browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(20000)
        page.goto(url)
        page.get_by_role("button", name="抑制按键验收").click()
        page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
        page.get_by_role("tab", name="行为实验").click()
        page.get_by_role("button", name="试跑预览", exact=True).click()
        page.get_by_role("checkbox", name="快速试跑").uncheck()
        start(page)
        page.wait_for_timeout(160)
        page.keyboard.press("x")
        page.get_by_text("正方形", exact=True).wait_for()
        page.wait_for_timeout(160)
        page.keyboard.press("j")
        with page.expect_response("**/pilot-receipt") as response:
            page.get_by_text("菱形", exact=True).wait_for()
        report = response.value.json()
        assert report["verified"] and report["formal_accuracy"] == 0.5
        items = [(t["response"], t["outcome"]) for t in report["trials"]]
        assert items == [
            ("j", "correct"),
            ("other", "false_alarm"),
            ("j", "false_alarm"),
            (None, "correct_rejection"),
        ]
        assert not store.get(p["id"])["studies"][0]["datasets"]
        (tmp_path / "pilot.json").write_text(
            json.dumps(report["trials"], ensure_ascii=False), encoding="utf-8"
        )
        page.get_by_text("试跑已通过服务端真值核验", exact=True).wait_for()
        page.screenshot(path=tmp_path / "pilot.png")
        page.close()


def test_legacy_checkpoint_needs_exact_id_and_anonymous_tab_stays_separate(
    desk, offline_browser, tmp_path
):
    c, _, p, base, _ = desk
    ed = p["studies"][0]["designs"][1]
    uri = exported_page(c, base, ed, tmp_path)
    context = offline_browser.new_context(offline=True)
    page = context.new_page()
    key = f"psy-v2-ckpt:{p['id']}:{p['active_study_id']}:{ed['version']}"
    page.goto(uri)
    er = record(p["id"], p["active_study_id"], ed, "001")
    old = dict(
        er, trials=er["trials"][:1], stage_events=[], finished=False, elapsed_ms=600
    )
    page.evaluate("([k, v]) => localStorage.setItem(k, JSON.stringify(v))", [key, old])
    page.reload()
    assert not page.locator("#psy-resume-btn").count()
    page.locator("#psy-pid-input").fill("01")
    assert not page.locator("#psy-resume-btn").count()
    page.locator("#psy-pid-input").fill("001")
    page.locator("#psy-consent-check").check()
    page.locator("#psy-resume-btn").click()
    page.get_by_text("三角", exact=True).wait_for()
    result = finish(page, "x")
    assert (
        result["receipt_id"] == er["receipt_id"] and result["participant_id"] == "001"
    )
    assert result["record_revision"] == 2
    assert page.evaluate("k => localStorage.getItem(k)", key) is None
    page.goto(uri)
    start(page)
    another = context.new_page()
    another.goto(uri)
    assert not another.locator("#psy-resume-btn").count()
    another.close()
    page.reload()
    assert page.locator("#psy-resume-btn").is_visible()
    assert not page.locator("#psy-consent-check").is_checked()
    context.close()


def test_no_configured_keys_does_not_record_fallback_key_identities(
    offline_browser, tmp_path
):
    task = deepcopy(TASK)
    task["instructions"] = "全程不按键。"
    task["stages"][0]["trials"][0]["correct_key"] = None
    ed = clean_design(task)
    path = tmp_path / "inhibition.html"
    path.write_text(export_jspsych_offline_html("p", "s", ed), encoding="utf-8")
    page = offline_browser.new_page(offline=True)
    page.goto(path.as_uri())
    assert page.locator(".psy-key-legend").inner_text() == "不按键"
    page.locator("#psy-consent-check").check()
    page.locator("#psy-start-btn").click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.wait_for_timeout(150)
    page.keyboard.press("f")
    page.get_by_text("三角", exact=True).wait_for()
    er = finish(page, "j")
    page.close()
    df, _, _ = verify_v2_receipts(
        {"id": "p", "studies": [{"id": "s", "designs": [ed]}]}, "s", [er]
    )
    assert df["response"].tolist() == ["other", "other"]
    assert df["outcome"].tolist() == ["false_alarm", "false_alarm"]
