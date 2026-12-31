"""Exercise authored custom stages, first-trial cancellation and the published catalog."""

import json
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest

from src.desk.engine import catalog, compatibility
from src.desk.experiment import verify_v2_receipts
from src.desk.offline import clean_design, export_page
from tests.test_desk_identity_lineage import TASK
from tests.test_desk_identity_lineage import (
    offline_browser as offline_browser,  # noqa: PLC0414 -- fixture
)
from tests.test_desk_stage_import import (
    desktop_ui as desktop_ui,  # noqa: PLC0414 -- fixture
)

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_and_workflow_guide(tmp_path):
    doc = (ROOT / "docs/RESEARCH_DESK_METHODS.md").read_text(encoding="utf-8")
    rows = [
        line.split("|")[1:5]
        for line in doc.splitlines()
        if line.startswith("| ") and "`" in line.split("|")[1]
    ]
    current = catalog()
    ids = [item["id"] for item in current]
    assert len(rows) == len(set(ids)) == len(current)
    assert f"共 {len(ids)} 个统计入口" in doc
    marked = []
    listing = []
    for item, row in zip(current, rows, strict=True):
        name, aliases, hint, status = map(str.strip, row)
        assert name == item["label"] + " `" + item["id"] + "`"
        assert hint
        old = {k for k, v in compatibility().items() if v == item["id"]}
        assert set(re.findall(r"`([^`]+)`", aliases)) == old
        if "已运行" in status:
            marked.append(item["id"])
        listing.append([item["id"], item["label"], len(old), "已运行" in status])
    assert len(marked) == 27 and "two_way_rm_anova" in marked
    assert f"{len(marked)} 个入口" in doc and f"{len(ids) - len(marked)} 个入口" in doc
    guide = (ROOT / "docs/RESEARCH_DESK.md").read_text(encoding="utf-8")
    for token in (
        "行为实验工作室",
        "标准 jsPsych 7/8 格式",
        "数据回收",
        "基础反应实验",
        "简短问卷",
        "同号多份作答",
        "迁移旧项目",
        "双因素重复测量方差分析",
    ):
        assert token in guide
    for markdown in [doc, guide]:
        for link in re.findall(r"\]\(([^)]+)\)", markdown):
            if "://" not in link and not link.startswith("#"):
                assert (ROOT / "docs" / link.split("#")[0]).is_file(), link
    (tmp_path / "catalog.json").write_text(
        json.dumps(listing, ensure_ascii=False), encoding="utf-8"
    )


@pytest.mark.parametrize("value", [1.5, True, None, "3", 11, -1])
def test_mini_scale_integer_bounds(value):
    task = deepcopy(TASK)
    task["stages"].append(
        {
            "id": "q",
            "kind": "survey_mini",
            "items": [{"text": "精力", "min": 0, "max": value}],
        }
    )
    with pytest.raises(ValueError, match="整数|量尺"):
        clean_design(task)


def test_mini_page_text_and_limits():
    page = {
        "id": "mini",
        "kind": "survey_mini",
        "title": "再确认",
        "body": "按当前状态选择",
        "button_text": "提交自评",
        "items": [{"text": f"题目 {i}", "min": 0, "max": 10} for i in range(10)],
    }
    task = deepcopy(TASK)
    task["stages"].append(page)
    saved = clean_design(task)["stages"][-1]
    assert saved["body"] == page["body"] and saved["button_text"] == page["button_text"]
    assert len({i["id"] for i in saved["items"]}) == 10
    for items in [[], page["items"] + [{"text": "第 11 题"}]]:
        with pytest.raises(ValueError, match="1 至 10"):
            clean_design(
                {**task, "stages": [TASK["stages"][0], dict(page, items=items)]}
            )


def _width(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def _open_early(offline_browser, tmp_path):
    task = deepcopy(TASK)
    task["stages"][0]["timeout_ms"] = 2200
    design = clean_design(task)
    html = tmp_path / "check.html"
    html.write_text(export_page("p", "s", design), encoding="utf-8")
    page = offline_browser.new_page(offline=True, accept_downloads=True)
    page.set_default_timeout(5000)
    page.goto(html.as_uri())
    return page


def test_intro_hides_stage(offline_browser, tmp_path):
    page = _open_early(offline_browser, tmp_path)
    for width in (1366, 375, 768, 1440):
        page.set_viewport_size({"width": width, "height": 900})
        page.screenshot(path=tmp_path / f"intro-{width}.png", full_page=True)
        assert not page.locator("#psy-stage-wrap").is_visible()
        assert not page.locator("#psy-abort-btn").is_visible()
        assert page.locator("#psy-start-btn").is_visible()
        assert page.get_by_text("请勿填写姓名、学号或手机号。", exact=True).is_visible()
        _width(page)
    page.close()


def test_abort_first_trial_then_restart(offline_browser, tmp_path):
    page = _open_early(offline_browser, tmp_path)
    page.set_viewport_size({"width": 375, "height": 900})
    files = []
    errors = []
    page.on("download", lambda d: files.append(d))
    page.on("pageerror", lambda e: errors.append(str(e)))
    consent = page.locator("#psy-consent-check")
    start = page.locator("#psy-start-btn")
    consent.check()
    start.click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.locator("#psy-abort-btn").click()
    page.wait_for_timeout(150)
    page.screenshot(path=tmp_path / "stop.png", full_page=True)
    assert "尚未完成首个试次" in page.locator("body").inner_text()
    assert start.is_visible() and not consent.is_checked()
    assert not page.locator("#psy-stage-wrap").is_visible()
    page.wait_for_timeout(2400)
    assert not files and not errors and not page.locator("#psy-resume-btn").count()
    _width(page)
    consent.check()
    start.click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.keyboard.press("j")
    page.get_by_text("三角", exact=True).wait_for()
    with page.expect_download() as dl:
        page.locator("#psy-abort-btn").click()
    rec = json.loads(dl.value.path().read_text(encoding="utf-8-sig"))
    assert (
        rec["status"] == "interrupted"
        and len(rec["trials"]) == 1
        and rec["trials"][0]["response"] == "j"
    )
    assert not errors and len(files) == 1
    (tmp_path / "one.json").write_text(json.dumps(rec), encoding="utf-8")
    page.close()


def test_pretrial_checkpoint_preserves_answers(offline_browser, tmp_path):
    task = deepcopy(TASK)
    task["stages"].insert(
        0,
        {
            "id": "before",
            "kind": "survey_mini",
            "items": [{"id": "M1", "text": "紧张程度", "min": 0, "max": 3}],
        },
    )
    design = clean_design(task)
    html = tmp_path / "pretrial.html"
    html.write_text(export_page("p", "s", design), encoding="utf-8")
    page = offline_browser.new_page(offline=True, accept_downloads=True)
    page.set_default_timeout(5000)
    page.goto(html.as_uri())
    files = []
    page.on("download", lambda d: files.append(d))
    consent = page.locator("#psy-consent-check")
    consent.check()
    page.locator("#psy-start-btn").click()
    page.get_by_label("紧张程度").select_option("0")
    page.locator(".jspsych-btn").click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.locator("#psy-abort-btn").click()
    resume = page.locator("#psy-resume-btn")
    assert resume.is_visible() and not consent.is_checked() and not files
    page.screenshot(path=tmp_path / "resume.png", full_page=True)
    consent.check()
    resume.click()
    page.get_by_text("圆形", exact=True).wait_for()
    page.keyboard.press("j")
    page.get_by_text("三角", exact=True).wait_for()
    with page.expect_download() as dl:
        page.keyboard.press("x")
    rec = json.loads(dl.value.path().read_text(encoding="utf-8-sig"))
    assert len(files) == 1 and len(rec["stage_events"]) == 1
    assert rec["stage_events"][0]["answers"] == {"M1": 0}
    project = {"id": "p", "studies": [{"id": "s", "designs": [design]}]}
    frame, _, _ = verify_v2_receipts(project, "s", [rec])
    assert frame["survey_before_M1"].tolist() == [0, 0]
    page.close()


def test_editor_stage_and_item_limits(desktop_ui):
    page, _, _ = desktop_ui
    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    page.get_by_role("tab", name="行为实验").click()
    page.get_by_role("button", name="新建行为实验").click()
    page.get_by_role("button", name="自定义积木编排").click()
    panel = page.locator(".exp-stage-editor")
    menu = panel.get_by_label("添加其他阶段")
    menu.select_option("survey_mini")
    panel.get_by_text("编辑简短问卷", exact=False).click()
    assert panel.get_by_role("button", name="删除第 1 题").is_disabled()
    add_question = panel.get_by_role("button", name="添加题目")
    for _ in range(9):
        add_question.click()
    assert panel.get_by_label("题干").count() == 10 and add_question.is_disabled()
    add_rest = panel.get_by_role("button", name="添加休息页")
    for _ in range(8):
        add_rest.click()
    assert panel.locator(".design-version").count() == 12
    assert menu.is_disabled() and add_rest.is_disabled()
    assert panel.get_by_role("button", name="添加试次区组").is_disabled()
    panel.get_by_role("button", name="删除阶段").last.click()
    assert menu.is_enabled() and add_rest.is_enabled()
    panel.get_by_role("button", name="撤销删除").click()
    assert menu.is_disabled() and panel.locator(".design-version").count() == 12


def test_editor_pages_and_survey_roundtrip(desktop_ui, tmp_path):
    from playwright.sync_api import expect

    page, store, pid = desktop_ui

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    page.get_by_role("tab", name="行为实验").click()
    button("新建行为实验").click()
    button("自定义积木编排").click()
    panel = page.locator(".exp-stage-editor")
    stages = panel.locator(".design-version")
    menu = panel.get_by_label("添加其他阶段")
    assert menu.count() == 1

    def delete(stage):
        stage.get_by_role("button", name="删除阶段").click()

    def edit(stage, title, body, caption):
        stage.locator("summary").click()
        stage.get_by_label("页面标题").fill(title)
        stage.get_by_label("页面说明").fill(body)
        stage.get_by_label("按钮文字").fill(caption)

    delete(stages.first)
    delete(stages.last)
    expect(stages).to_have_count(1)
    menu.select_option("instructions")
    menu.select_option("ending")
    assert menu.locator('option[value="ending"]').is_disabled()
    edit(stages.first, "按键练习说明", "按 F 或 J。\n请看清文字再作答。", "进入任务")
    edit(stages.last, "到这里结束", "已完成全部任务。", "提交记录")
    delete(stages.last)
    button("撤销删除").click()
    expect(stages.last).to_contain_text("到这里结束")
    group = stages.nth(1)
    group.locator("summary").click()
    group.get_by_label("重复轮数").fill("1")
    group.get_by_label("随机呈现").uncheck()
    group.get_by_label("注视点").fill("150")
    group.get_by_label("试次间隔").fill("100")
    group.locator("summary").click()
    button("添加休息页").click()
    edit(stages.nth(2), "作答后休息", "准备好再继续。", "开始自评")
    menu.select_option("survey_mini")
    mini = stages.nth(3)
    edit(mini, "当前状态", "0 表示完全不累，10 表示非常累。", "交回自评")
    mini.get_by_label("题干").first.fill("疲倦程度")
    mini.get_by_label("量尺下限").first.fill("0")
    mini.get_by_label("量尺上限").first.fill("10")
    mini.get_by_role("button", name="添加题目").click()
    mini.get_by_role("button", name="删除第 2 题").click()
    mini.get_by_role("button", name="添加题目").click()
    mini.get_by_label("题干").last.fill("当前专注程度")
    save = button("保存实验版本")
    mini.get_by_label("量尺上限").last.fill("1")
    expect(save).to_be_disabled()
    expect(page.get_by_role("alert").filter(has_text="量尺")).to_be_visible()
    mini.get_by_label("量尺上限").last.fill("7")
    expect(save).to_be_enabled()
    for width in (1440, 768, 375):
        page.set_viewport_size({"width": width, "height": 1024})
        mini.scroll_into_view_if_needed()
        _width(page)
        for el in [mini, panel, page.locator(".exp-studio-body")]:
            assert el.evaluate("el=>el.scrollWidth<=el.clientWidth+1")
        page.screenshot(path=tmp_path / f"editor-{width}.png")
    page.set_viewport_size({"width": 1440, "height": 1024})
    with page.expect_response("**/designs") as created:
        save.click()
    assert created.value.ok
    project = store.get(pid)
    study = project["studies"][0]
    design = study["designs"][-1]
    pages = design["stages"]
    assert [s["kind"] for s in pages] == [
        "instructions",
        "trial_block",
        "rest",
        "survey_mini",
        "ending",
    ]
    assert pages[3]["button_text"] == "交回自评" and pages[3]["items"][0]["min"] == 0
    assert pages[-1]["body"] == "已完成全部任务。"
    button("编辑实验").click()
    for idx in (0, 2, 3, 4):
        stage = stages.nth(idx)
        stage.locator("summary").click()
        assert stage.get_by_label("页面标题").input_value() == pages[idx]["title"]
        assert stage.get_by_label("页面说明").input_value() == pages[idx]["body"]
        assert stage.get_by_label("按钮文字").input_value() == pages[idx]["button_text"]
    assert [item.input_value() for item in mini.get_by_label("题干").all()] == [
        "疲倦程度",
        "当前专注程度",
    ]
    button("返回研究").click()
    page.locator(".design-extras summary").click()
    with page.expect_download() as archive:
        button("导出工程 ZIP").click()
    with zipfile.ZipFile(archive.value.path()) as z:
        assert json.loads(z.read("design.json"))["design"]["stages"] == pages
        assert "问卷与实验 → 数据回收" in z.read("README.md").decode()
    page.locator(".design-extras summary").click()
    with page.expect_download() as dl:
        button("导出离线程序").click()
    html = tmp_path / "authored.html"
    dl.value.save_as(html)
    run = page.context.browser.new_page(
        offline=True, viewport={"width": 375, "height": 910}
    )
    run.set_default_timeout(7500)
    errors = []
    run.on("pageerror", lambda e: errors.append(str(e)))
    run.goto(html.as_uri())
    run.locator("#psy-consent-check").check()
    run.locator("#psy-start-btn").click()

    def verify(idx):
        content = pages[idx]
        expect(run.locator(".psy-custom-page h2")).to_have_text(content["title"])
        expect(run.locator(".psy-custom-page p")).to_have_text(content["body"])
        expect(run.locator(".jspsych-btn")).to_have_text(content["button_text"])
        _width(run)

    verify(0)
    run.locator(".jspsych-btn").click()
    for text, key in [("积极词", "f"), ("消极词", "j")]:
        run.get_by_text(text, exact=True).wait_for()
        run.keyboard.press(key)
    verify(2)
    run.locator(".jspsych-btn").click()
    verify(3)
    go = run.locator(".jspsych-btn")
    expect(go).to_be_disabled()
    run.get_by_label("疲倦程度").select_option("0")
    expect(go).to_be_disabled()
    run.get_by_label("当前专注程度").select_option("6")
    expect(go).to_be_enabled()
    run.screenshot(path=tmp_path / "mini.png", full_page=True)
    go.click()
    verify(4)
    run.screenshot(path=tmp_path / "end.png", full_page=True)
    with run.expect_download() as answer:
        go.click()
    rec = json.loads(answer.value.path().read_text(encoding="utf-8-sig"))
    assert not errors
    run.close()
    assert rec["status"] == "completed" and len(rec["trials"]) == 2
    frame, _, _ = verify_v2_receipts(project, study["id"], [rec])
    assert frame["correct"].tolist() == [True, True]
    for item, value in zip(pages[3]["items"], [0, 6], strict=True):
        assert frame[f"survey_{pages[3]['id']}_{item['id']}"].tolist() == [value, value]
    (tmp_path / "saved.json").write_text(
        json.dumps(
            {"stages": pages, "events": rec["stage_events"]}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
