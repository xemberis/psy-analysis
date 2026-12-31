"""Regression cases for custom stage order and the standard jsPsych import path."""

import json
import os

import pandas as pd
import pytest

from src.desk.experiment import (
    clean_jspsych_design,
    export_jspsych_offline_html,
    export_jspsych_project_zip,
)
from src.desk.tables import parse_upload

END = {"id": "end", "kind": "ending", "title": "实验结束"}
BLOCK = {
    "id": "block",
    "kind": "trial_block",
    "title": "词组",
    "repetitions": 2,
    "trials": [{"stimulus": "茶", "correct_key": "j", "condition": "词"}],
}
CSV = b"subject,trial_index,rt,response,condition\n001,0,450,j,Go\n001,1,,,No-Go\n"
ROWS = [
    {"subject": "001", "trial_index": index, "rt": rt, "response": key, "condition": cond}
    for index, rt, key, cond in [(0, 450, "j", "Go"), (1, None, None, "No-Go")]
]


def custom(stages):
    return {
        "title": "词语判断",
        "engine": "jspsych_v8",
        "kind": "experiment",
        "paradigm": "custom_blocks",
        "stages": stages,
    }


@pytest.mark.parametrize("tail", [BLOCK, {"kind": "rest"}, {**END, "id": "again"}])
def test_end_is_optional_but_must_be_last(tail):
    assert clean_jspsych_design(custom([BLOCK]))["formal_trials"] == 2
    with pytest.raises(ValueError, match="结束页"):
        clean_jspsych_design(custom([BLOCK, END, {**tail, "id": "next"}]))


def test_old_misordered_design_cannot_be_redistributed_or_silently_reordered():
    old = clean_jspsych_design(custom([BLOCK, END]))
    old["stages"].reverse()
    snapshot = json.dumps(old)
    for exporter in [export_jspsych_offline_html, export_jspsych_project_zip]:
        with pytest.raises(ValueError, match="结束页"):
            exporter("p", "s", old)
    with pytest.raises(ValueError, match="结束页"):
        export_jspsych_offline_html("p", "s", {"kind": "bundle", "experiment_design": old})
    assert json.dumps(old) == snapshot


@pytest.mark.parametrize(
    "name,data",
    [
        ("test.csv", CSV),
        ("test.tsv", CSV.replace(b",", b"\t")),
        ("test.json", json.dumps(ROWS).encode()),
        ("test.jsonl", b"\n".join(json.dumps(x).encode() for x in ROWS)),
    ],
)
def test_standard_preserves_ids_missing_rows_and_mapping(name, data):
    options = {"jspsych_standard": True, "rename": {"condition": "条件"}}
    df, meta = parse_upload(data, name, options)
    assert meta["source_type"].startswith("jspsych_standard_")
    assert meta["source_columns"] == ["participant_id", "trial_index", "rt_ms", "response", "condition"]
    assert df["participant_id"].tolist() == ["001", "001"]
    assert df["条件"].tolist() == ["Go", "No-Go"]
    assert df.iloc[0]["rt_ms"] == 450 and pd.isna(df.iloc[1]["rt_ms"]) and pd.isna(df.iloc[1]["response"])
    with pytest.raises(ValueError, match="映射"):
        parse_upload(data, name, {**options, "expected_columns": ["participant_id", "rt_ms"]})


def test_standard_never_silently_falls_back():
    with pytest.raises(ValueError, match="仅支持"):
        parse_upload(CSV, "other.xlsx", {"jspsych_standard": True})
    frame, meta = parse_upload(CSV, "other.csv", {"text_columns": ["subject"]})
    assert meta["source_type"] == "csv" and "rt" in frame and "participant_id" not in frame


@pytest.mark.parametrize("schema", ["psy-local-v1", "psy-local-v2", "psy-local-bundle-v1"])
def test_local_receipt_is_not_an_external_trial(schema):
    payload = json.dumps([{"schema": schema, "trials": ROWS}]).encode()
    with pytest.raises(ValueError, match="数据回收"):
        parse_upload(payload, "local.json", {"jspsych_standard": True})


@pytest.mark.parametrize("field", ["repetitions", "iti_ms", "timeout_ms", "fixation_ms"])
def test_reject_non_integer_trial_settings(field):
    with pytest.raises(ValueError, match="整数"):
        clean_jspsych_design(custom([{**BLOCK, field: 2.5}, END]))


def test_check_uses_block_specific_times():
    from src.desk.experiment import check_experiment_design

    design = clean_jspsych_design(
        custom([{**BLOCK, "repetitions": 10, "iti_ms": 5000, "fixation_ms": 1000, "timeout_ms": 2000}, END])
    )
    check = check_experiment_design(design)
    assert check["estimated_minutes"] == round((10 * (1000 + 850 + 5000) + 30000) / 60000, 1)


@pytest.mark.parametrize("desktop_ui", ["misordered"], indirect=True)
def test_legacy_end_repair_requires_separate_save(desktop_ui, tmp_path):
    from playwright.sync_api import expect

    page, store, pid = desktop_ui

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    original = store.get(pid)["studies"][0]["designs"][0]
    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    page.get_by_role("tab", name="行为实验").click()
    button("试跑预览").click()
    expect(
        page.get_by_text("结束页后还有任务。请编辑实验，将结束页移至末尾并保存新版本。", exact=True)
    ).to_be_visible()
    button("编辑实验").click()
    expect(button("保存实验版本")).to_be_disabled()
    repair = button("结束页移至末尾")
    expect(repair).to_be_visible()
    repair.scroll_into_view_if_needed()
    page.screenshot(path=tmp_path / "legacy.png")
    repair.click()
    expect(button("保存实验版本")).to_be_enabled()
    assert store.get(pid)["studies"][0]["designs"] == [original]
    with page.expect_response("**/designs") as response:
        button("保存实验版本").click()
    assert response.value.ok
    old, new = store.get(pid)["studies"][0]["designs"]
    assert old == original and old["version"] != new["version"]
    assert [s["kind"] for s in new["stages"]] == ["trial_block", "ending"]


def test_jspsych_preview_mapping_and_persistence(desktop_ui, tmp_path):
    from playwright.sync_api import expect

    page, store, pid = desktop_ui
    page.locator(".main-nav").get_by_text("数据与计分", exact=True).click()
    page.get_by_role("button", name="导入数据", exact=True).click()
    dialog = page.locator(".dt-import-dialog")
    file = dialog.locator("input[type=file]")
    mode = dialog.get_by_role("checkbox", name="标准 jsPsych 7/8 格式")
    preview = dialog.get_by_role("button", name="预览文件")
    submit = dialog.get_by_role("button", name="确认导入", exact=True)

    def choose(name, blob):
        file.set_input_files({"name": name, "buffer": blob, "mimeType": "application/octet-stream"})

    def check_preview():
        with page.expect_response("**/import-preview") as res:
            preview.click()
        assert res.value.ok
        expect(submit).to_be_enabled()
        return res.value.json()

    choose("trials.json", json.dumps(ROWS).encode())
    expect(mode).not_to_be_checked()
    assert "反应时_ms" in check_preview()["preview"]["columns"]
    mode.check()
    expect(submit).to_be_disabled()
    expect(dialog.locator(".dt-import-preview")).to_have_count(0)
    data = check_preview()
    assert data["meta"]["source_type"].startswith("jspsych_standard_")
    assert data["preview"]["columns"] == ["participant_id", "trial_index", "rt_ms", "response", "condition"]
    assert data["preview"]["total"] == 2
    _check_widths(page, dialog.locator(".dt-dialog-body"), tmp_path, "import")
    page.set_viewport_size({"width": 375, "height": 960})
    expect(dialog.get_by_text("左右滑动表格可查看其余字段。")).to_be_visible()
    table = dialog.locator(".dt-table-wrap")
    table.scroll_into_view_if_needed()
    table.evaluate("el=>{el.scrollLeft=el.scrollWidth}")
    expect(table.get_by_role("columnheader", name="condition")).to_be_in_viewport()
    page.screenshot(path=tmp_path / "import-swipe.png")
    page.set_viewport_size({"width": 1440, "height": 960})
    dialog.locator(".dt-import-preview summary").click()
    dialog.get_by_label("condition 的新列名").fill("实验条件")
    expect(submit).to_be_disabled()
    assert "实验条件" in check_preview()["preview"]["columns"]
    dialog.get_by_label("保存为本研究的导入映射").fill("外部试次")
    with page.expect_response("**/import-mappings") as mapping:
        dialog.get_by_role("button", name="保存字段映射").click()
    assert mapping.value.ok
    saved = store.get(pid)["studies"][0]["import_mappings"][0]
    assert saved["options"]["jspsych_standard"] is True
    reuse = dialog.get_by_label("复用导入映射")
    reuse.select_option(saved["id"])
    choose("bad.csv", CSV.replace(b"trial_index", b"index"))
    expect(mode).to_be_checked()
    preview.click()
    expect(dialog.get_by_role("alert")).to_contain_text("文件字段与保存的导入映射不一致")
    expect(submit).to_be_disabled()
    choose("trials.csv", CSV)
    data = check_preview()
    assert "实验条件" in data["preview"]["columns"]
    page.screenshot(path=tmp_path / "import-mapped.png")
    with page.expect_response("**/import") as imported:
        submit.click()
    assert imported.value.ok
    ds = store.get(pid)["studies"][0]["datasets"][-1]
    version = ds["versions"][-1]
    assert version["meta"]["source_type"] == "jspsych_standard_csv"
    assert "collection_engine" not in ds
    df = store.frame(pid, version["asset"])
    assert df["participant_id"].tolist() == ["001", "001"]
    assert df["实验条件"].tolist() == ["Go", "No-Go"]
    assert df["rt_ms"].iloc[0] == 450 and pd.isna(df["rt_ms"].iloc[1])
    assert pd.isna(df["response"].iloc[1])
    (tmp_path / "imported.json").write_text(
        df.to_json(force_ascii=False, orient="records", indent=2), encoding="utf8"
    )


@pytest.fixture
def desktop_ui(tmp_path, monkeypatch, request):
    if os.environ.get("PSY_DESK_BROWSER") != "1":
        pytest.skip("opt-in local Chromium")
    from playwright.sync_api import sync_playwright

    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "desk"
    store = Store(root)
    project = store.create_project("自定义与导入验收")
    if getattr(request, "param", None) == "misordered":
        old = clean_jspsych_design(custom([BLOCK, END]))
        old["stages"].reverse()
        project["studies"][0]["designs"] = [old]
        project = store.save(project)
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("PSY_CHROME"))
        page = browser.new_page(
            viewport={"width": 1440, "height": 960}, locale="zh-CN", reduced_motion="reduce"
        )
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        origin = url.split("/#")[0]

        def local(route):
            if route.request.url.startswith(origin + "/"):
                route.continue_()
            else:
                errors.append(route.request.resource_type)
                route.abort()

        page.route("**/*", local)
        page.goto(url)
        page.get_by_role("button", name="自定义与导入验收").click()
        try:
            yield page, store, project["id"]
            assert not errors
        finally:
            page.screenshot(path=tmp_path / "last.png")
            browser.close()


def _check_widths(page, panel, tmp_path, name):
    for width in (1440, 768, 375):
        page.set_viewport_size({"width": width, "height": 960})
        panel.scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert panel.evaluate("el=>el.scrollWidth<=el.clientWidth+1")
        assert page.get_by_role("dialog").evaluate("el=>el.scrollWidth<=el.clientWidth+1")
        page.screenshot(path=tmp_path / f"{name}-{width}.png")
    page.set_viewport_size({"width": 1440, "height": 960})


def test_edit_trial_keys_order_run_and_recover(desktop_ui, tmp_path):
    from playwright.sync_api import expect

    from src.desk.experiment import verify_v2_receipts

    page, store, pid = desktop_ui

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    page.get_by_role("tab", name="行为实验").click()
    button("新建行为实验").click()
    button("自定义积木编排").click()
    panel = page.locator(".exp-stage-editor")
    stages = panel.locator(".design-version")
    button("添加试次区组").click()
    expect(stages.last).to_contain_text("实验结束")
    expect(stages.nth(2).get_by_text("下移", exact=True)).to_have_count(0)
    button("添加休息页").click()
    expect(stages.nth(3)).to_contain_text("区组休息")
    expect(stages.last).to_contain_text("实验结束")
    stages.nth(3).get_by_role("button", name="上移").click()
    stages.nth(2).get_by_role("button", name="删除阶段", exact=False).click()
    expect(stages).to_have_count(4)
    group = stages.nth(2)
    group.locator("summary").click()
    group.get_by_label("区组名称").fill("词汇分类")
    group.get_by_label("随机呈现").uncheck()
    rows = group.locator(".exp-trial-row")
    group.get_by_role("button", name="添加刺激").click()
    expect(rows).to_have_count(3)
    rows.last.get_by_role("button").click()
    for i, (word, cond, key) in enumerate([("书桌", "家具", "K"), ("草莓", "水果", "")]):
        rows.nth(i).get_by_label("刺激内容").fill(word)
        rows.nth(i).get_by_label("条件").fill(cond)
        rows.nth(i).get_by_label("正确键").fill(key)
    save = button("保存实验版本")
    rows.first.get_by_label("正确键").fill("!")
    expect(page.get_by_role("alert").filter(has_text="正确按键无效")).to_be_visible()
    expect(save).to_be_disabled()
    rows.first.get_by_label("正确键").fill("K")
    group.get_by_label("注视点").fill("150")
    group.get_by_label("试次间隔").fill("100")
    group.get_by_label("最长反应时").fill("2000")
    expect(save).to_be_enabled()
    expect(page.locator(".exp-table-wrap").get_by_text("书桌")).to_be_visible()
    page.set_viewport_size({"width": 375, "height": 960})
    rows.first.get_by_label("刺激内容").fill("长" * 120)
    expect(save).to_be_enabled()
    assert page.locator(".exp-studio-body").evaluate("el=>el.scrollWidth<=el.clientWidth+1")
    rows.first.get_by_label("刺激内容").fill("书桌")
    expect(save).to_be_enabled()
    _check_widths(page, group.locator(".exp-trials"), tmp_path, "editor")
    with page.expect_response("**/designs") as created:
        save.click()
    assert created.value.ok
    project = store.get(pid)
    study = project["studies"][0]
    design = study["designs"][-1]
    assert [s["kind"] for s in design["stages"]] == ["instructions", "trial_block", "trial_block", "ending"]
    assert [r["correct_key"] for r in design["stages"][2]["trials"]] == ["k", None]
    assert design["stages"][2]["fixation_ms"] == 150
    page.locator(".design-extras summary").click()
    with page.expect_download() as archive:
        button("导出工程 ZIP").click()
    import zipfile

    with zipfile.ZipFile(archive.value.path()) as z:
        archived = json.loads(z.read("design.json"))["design"]
        assert archived["stages"] == design["stages"]
        assert "标准 jsPsych 7/8 格式" in z.read("README.md").decode()
    page.locator(".design-extras summary").click()
    with page.expect_download() as downloaded:
        button("导出离线程序").click()
    path = tmp_path / "offline.html"
    downloaded.value.save_as(path)
    participant = page.context.browser.new_page(offline=True)
    participant.set_default_timeout(18000)
    participant.goto(path.as_uri())
    participant.locator("#psy-consent-check").check()
    participant.locator("#psy-start-btn").click()
    participant.locator(".jspsych-btn").click()
    word = participant.locator(".psy-stroop-word").first
    for i in range(4):
        word.wait_for()
        text = word.inner_text()
        assert text in ("积极词", "消极词")
        participant.keyboard.press("f" if text == "积极词" else "j")
        word.wait_for(state="hidden")
    participant.get_by_text("书桌", exact=True).wait_for()
    participant.screenshot(path=tmp_path / "trial5.png")
    participant.keyboard.press("k")
    participant.get_by_text("草莓", exact=True).wait_for()
    participant.get_by_text("感谢参与！", exact=True).wait_for()
    with participant.expect_download() as result:
        participant.locator(".jspsych-btn").click()
    receipt = json.loads(result.value.path().read_text(encoding="utf-8-sig"))
    result.value.save_as(tmp_path / "answer.json")
    participant.close()
    assert receipt["status"] == "completed"
    assert [(e["kind"], e["after_trials"]) for e in receipt["stage_events"]] == [
        ("instructions", 0),
        ("ending", 6),
    ]
    df, _, _ = verify_v2_receipts(project, study["id"], [receipt])
    assert df["correct"].tolist() == [True] * 6
    assert df["condition"].tolist()[-2:] == ["家具", "水果"]
    assert df["word_label"].tolist()[-2:] == ["书桌", "草莓"]
    assert df["outcome"].tolist()[-2:] == ["correct", "correct_rejection"]
    assert pd.isna(df["rt_ms"].iloc[-1])
    (tmp_path / "observed.json").write_text(
        json.dumps(
            {
                "events": [[e["kind"], e["after_trials"]] for e in receipt["stage_events"]],
                "rows": json.loads(
                    df[
                        [
                            "word_label",
                            "condition",
                            "correct_response",
                            "response",
                            "correct",
                            "outcome",
                            "rt_ms",
                        ]
                    ].to_json(orient="records")
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    button("编辑实验").click()
    group.locator("summary").click()
    expect(rows.first.get_by_label("正确键")).to_have_value("k")
    expect(rows.last.get_by_label("正确键")).to_have_value("")
    expect(rows.first.get_by_label("刺激内容")).to_have_value("书桌")
    button("返回研究").click()
    page.get_by_role("tab", name="数据回收").click()
    page.get_by_label("选择本地结果文件").set_input_files(tmp_path / "answer.json")
    with page.expect_response("**/receipts") as response:
        button("确认导入 1 份").click()
    assert response.value.ok
    dataset = store.get(pid)["studies"][0]["datasets"][-1]
    stored = store.frame(pid, dataset["versions"][-1]["asset"])
    assert stored["word_label"].tolist() == df["word_label"].tolist()
    assert stored["correct"].tolist() == [True] * 6
    assert pd.isna(stored.iloc[-1]["rt_ms"])


def test_default_custom_block_full_pilot_ends_after_six_trials(desktop_ui, tmp_path):
    from playwright.sync_api import expect

    page, store, pid = desktop_ui

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    page.get_by_role("tab", name="行为实验").click()
    button("新建行为实验").click()
    button("自定义积木编排").click()
    button("添加试次区组").click()
    expect(button("保存并试跑")).to_be_enabled()
    page.locator(".exp-stage-editor").scroll_into_view_if_needed()
    page.screenshot(path=tmp_path / "order.png")
    button("保存并试跑").click()
    page.get_by_role("checkbox", name="快速试跑").uncheck()
    page.locator("#psy-consent-check").check()
    page.locator("#psy-start-btn").click()
    page.locator(".jspsych-btn").click()
    word = page.locator(".psy-stroop-word").first
    keys = {"积极词": "f", "消极词": "j", "刺激A": "f", "刺激B": "j"}
    for i in range(6):
        word.wait_for()
        text = word.inner_text()
        assert text in ({"积极词", "消极词"} if i < 4 else {"刺激A", "刺激B"})
        page.keyboard.press(keys[text])
        word.wait_for(state="hidden")
    expect(page.get_by_text("感谢参与！", exact=True)).to_be_visible()
    with page.expect_response("**/pilot-receipt") as res:
        page.locator(".jspsych-btn").click()
    assert res.value.ok
    report = res.value.json()
    assert report["verified"] and not report["quick_pilot"]
    assert report["formal_trials"] == 6 and report["formal_accuracy"] == 1
    assert not store.get(pid)["studies"][0]["datasets"]
    expect(page.get_by_text("试跑已通过服务端真值核验", exact=True)).to_be_visible()
    page.screenshot(path=tmp_path / "pilot.png")
