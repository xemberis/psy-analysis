"""Exercise the four task views in the released desktop, with disposable studies."""

import json
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium")
TASKS = ("研究方案", "问卷设计", "行为实验", "数据回收")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "desk"
    project = Store(root).create_project("设计流程验收")
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("PSY_CHROME"))
        page = browser.new_page(
            viewport={"width": 1440, "height": 900}, locale="zh-CN", reduced_motion="reduce"
        )
        page.set_default_timeout(12000)
        errors, requests = [], []
        origin = url.split("/#")[0]

        def local(route):
            if route.request.url.startswith(origin + "/"):
                requests.append(route.request.url)
                route.continue_()
            else:
                errors.append(route.request.resource_type)
                route.abort()

        page.route("**/*", local)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        page.get_by_role("button", name="设计流程验收").click()
        page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
        page.get_by_role("tab", name=TASKS[0]).wait_for()
        try:
            yield page, requests, project
            assert not errors
        finally:
            page.screenshot(path=tmp_path / "last.png")
            browser.close()


def select_task(page, name):
    from playwright.sync_api import expect

    tab = page.get_by_role("tab", name=name, exact=True)
    tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")
    panel = page.get_by_role("tabpanel", name=name)
    expect(panel).to_be_visible()
    expect(page.locator(".design-view:visible > [role=tabpanel]:visible")).to_have_count(1)
    assert tab.get_attribute("aria-controls") == panel.get_attribute("id")
    return panel


def test_task_layout_and_keyboard(workspace, tmp_path):
    from playwright.sync_api import expect

    page, requests, _ = workspace
    tabs = page.get_by_role("tablist", name="设计与采集").get_by_role("tab")
    assert tabs.all_inner_texts() == list(TASKS)
    tabs.first.focus()
    for key, index in [("ArrowRight", 1), ("End", 3), ("ArrowRight", 0), ("ArrowLeft", 3), ("Home", 0)]:
        page.keyboard.press(key)
        expect(tabs.nth(index)).to_be_focused()
        expect(tabs.nth(index)).to_have_attribute("aria-selected", "true")
    targets = (".protocol-panel", ".design-editor", ".design-experiments", ".design-return")
    readings = []
    for width in [1440, 768, 375]:
        page.set_viewport_size({"width": width, "height": 900})
        for i, name in enumerate(TASKS):
            panel = select_task(page, name)
            element = panel.locator(targets[i]).first
            expect(element).to_be_in_viewport()
            top = element.bounding_box()["y"]
            assert top < 260
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert tabs.evaluate_all("els=>els.every(e=>e.scrollWidth<=e.clientWidth+1)")
            if name == "问卷设计":
                expect(page.get_by_role("button", name="新建行为实验")).to_have_count(0)
                expect(panel.get_by_label("设计名称")).to_be_in_viewport()
            if name == "数据回收":
                expect(panel.get_by_label("选择本地结果文件")).to_be_in_viewport()
            readings.append(
                {
                    "width": width,
                    "task": name,
                    "top": top,
                    "height": page.evaluate("document.documentElement.scrollHeight"),
                }
            )
            page.screenshot(path=tmp_path / f"view-{width}-{i}.png")
    (tmp_path / "positions.json").write_text(
        json.dumps(readings, ensure_ascii=False, indent=2), encoding="utf8"
    )
    assert not any(("ExperimentStudio-" in url or "PilotRunner-" in url) for url in requests)


def test_separate_editors_and_restore_old_reaction(workspace, tmp_path):
    from playwright.sync_api import expect

    page, _, project = workspace
    key = "psy-design-draft-" + project["id"] + "-" + project["active_study_id"]
    old = {
        "kind": "experiment",
        "title": "旧版分组实验",
        "text": "A | 红 | f | 正式\nB | 蓝 | j | 正式",
        "instructions": "请按键",
        "low": 1,
        "high": 5,
        "images": [],
        "timeout": 2100,
        "groupsText": "甲\n乙",
        "assignment": {"mode": "within", "groups": []},
        "linkedProtocol": "",
    }
    page.evaluate("([k,v])=>sessionStorage.setItem(k,JSON.stringify(v))", [key, old])
    page.reload()
    page.get_by_role("tab", name=TASKS[0]).wait_for()
    protocol = page.get_by_label("研究问题", exact=True)
    protocol.fill("压力会影响注意吗？")
    survey = select_task(page, "问卷设计")
    title = survey.get_by_label("设计名称")
    expect(title).to_have_value("")
    title.fill("量表草稿")
    survey.locator(".design-lines").fill("Q1 | 题一 | 维度 | 正向\nQ2 | 题二 | 维度 | 反向")
    exp = select_task(page, "行为实验")
    exp.locator(".design-reaction summary").click()
    simple = exp.get_by_label("反应实验名称")
    expect(simple).to_have_value(old["title"])
    expect(exp.locator(".design-lines")).to_have_value(old["text"])
    simple.fill("新的基础实验")
    page.reload()
    expect(page.get_by_role("tab", name="行为实验")).to_have_attribute("aria-selected", "true")
    exp.locator(".design-reaction summary").click()
    expect(simple).to_have_value("新的基础实验")
    exp.get_by_role("button", name="保存新设计版本").click()
    expect(exp.locator(".design-version")).to_contain_text("新的基础实验")
    select_task(page, "问卷设计")
    expect(title).to_have_value("量表草稿")
    expect(survey.locator(".design-version")).to_have_count(0)
    select_task(page, "研究方案")
    expect(protocol).to_have_value("压力会影响注意吗？")
    assert not page.evaluate("k=>sessionStorage.getItem(k)", key)


def test_survey_export_recovery_and_duplicate_guard(workspace, tmp_path):
    from playwright.sync_api import expect

    page, _, _ = workspace
    panel = select_task(page, "问卷设计")
    title = "压力与注意问卷"
    panel.get_by_label("设计名称").fill(title)
    questions = panel.get_by_label("题目，每行一道")
    questions.fill("Q1 | 我难以放松 | 压力 | 正向")
    add = panel.get_by_role("button", name="添加题目")
    add.click()
    add.click()
    expect(questions).to_have_value("Q1 | 我难以放松 | 压力 | 正向\nQ2 |  | 总分 | 正向")
    expect(questions).to_be_focused()
    panel.get_by_role("button", name="保存新设计版本").click()
    expect(page.get_by_text("请填写第 2 道题的题干")).to_be_visible()
    add.click()
    page.wait_for_function(
        "() => document.activeElement.value?.slice(document.activeElement.selectionStart).startsWith(' | 总分')"
    )
    page.keyboard.insert_text("我能集中注意")
    expect(questions).to_have_value("Q1 | 我难以放松 | 压力 | 正向\nQ2 | 我能集中注意 | 总分 | 正向")
    panel.get_by_role("button", name="保存新设计版本").click()
    expect(panel.locator(".design-version")).to_contain_text(title)
    with page.expect_download() as download:
        panel.get_by_role("button", name="离线程序", exact=True).click()
    offline = tmp_path / "study.html"
    download.value.save_as(offline)
    participant = page.context.browser.new_page(offline=True)
    participant.goto(offline.as_uri())
    participant.locator("#consent").check()
    participant.locator("#start").click()
    participant.locator("input[name=Q1][value='3']").check()
    participant.locator("input[name=Q2][value='4']").check()
    with participant.expect_download() as answered:
        participant.locator("#submit").click()
    receipt = tmp_path / "result.json"
    answered.value.save_as(receipt)
    participant.close()
    receive = select_task(page, "数据回收")
    upload = receive.get_by_label("选择本地结果文件")
    upload.set_input_files(receipt)
    commit = receive.get_by_role("button", name="确认导入 1 份")
    expect(commit).to_be_enabled()
    select_task(page, "问卷设计")
    select_task(page, "数据回收")
    expect(commit).to_be_enabled()
    upload.set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"{"})
    expect(page.get_by_text("bad.json 不是有效的 JSON 结果文件")).to_be_visible()
    expect(receive.locator(".design-preview")).to_have_count(0)
    expect(receive.get_by_text("已选择 1 份文件")).to_have_count(0)
    upload.set_input_files(receipt)
    expect(commit).to_be_enabled()
    receive.get_by_role("button", name="清除选择").click()
    expect(commit).to_have_count(0)
    expect(receive.locator(".design-preview")).to_have_count(0)
    upload.set_input_files(receipt)
    expect(commit).to_be_enabled()
    page.screenshot(path=tmp_path / "preview.png")
    with page.expect_response("**/receipts") as response:
        commit.click()
    assert response.value.ok
    assert response.value.json()["studies"][0]["datasets"][-1]["versions"][-1]["rows"] == 1
    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    expect(receive).to_be_visible()
    upload.set_input_files(receipt)
    expect(receive.get_by_role("button", name="确认导入 0 份")).to_be_disabled()
    expect(receive.locator(".design-preview-numbers span").nth(1).locator("strong")).to_have_text("1")
    page.screenshot(path=tmp_path / "duplicate.png")


def test_saved_studio_and_bundle_shortcuts(workspace, tmp_path):
    from playwright.sync_api import expect

    page, _, _ = workspace
    panel = select_task(page, "问卷设计")
    survey_name = "研究前测" + "Q" * 80
    panel.get_by_label("设计名称").fill(survey_name)
    panel.locator(".design-lines").fill("Q1 | 感到困倦 | 睡眠 | 正向\nQ2 | 一觉醒来精力充沛 | 睡眠 | 反向")
    panel.get_by_role("button", name="保存新设计版本").click()
    expect(panel.locator(".design-version")).to_contain_text(survey_name)
    exp = select_task(page, "行为实验")
    bundle = exp.get_by_role("button", name="创建问卷+实验连测包")
    expect(bundle).to_have_count(0)
    exp.get_by_role("button", name="新建行为实验").click()
    page.get_by_label("实验名称", exact=True).fill("注意控制实验")
    page.get_by_role("button", name="保存实验版本").click()
    expect(bundle).to_be_visible()
    expect(exp.get_by_text("注意控制实验", exact=True)).to_be_visible()
    export_code = exp.get_by_role("button", name="导出工程 ZIP")
    expect(export_code).to_be_hidden()
    exp.locator(".design-extras summary").click()
    expect(export_code).to_be_visible()
    exp.locator(".design-extras summary").click()
    bundle.click()
    page.get_by_label("连测包名称").fill("注意与睡眠连测")
    page.get_by_role("button", name="保存连测包").click()
    export = exp.get_by_role("button", name="导出连测离线程序")
    expect(export).to_be_visible()
    with page.expect_download() as program:
        export.click()
    assert program.value.suggested_filename.endswith(".html")
    assert "注意与睡眠连测" in program.value.path().read_text(encoding="utf8")
    page.screenshot(path=tmp_path / "saved-1440.png")
    page.set_viewport_size({"width": 375, "height": 900})
    for name in ("行为实验", "问卷设计"):
        select_task(page, name)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=tmp_path / f"saved-375-{name}.png")
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator(".main-nav").get_by_text("研究概览", exact=True).click()
    page.get_by_role("button", name="前往实验与采集").click()
    expect(exp).to_be_visible()
    expect(export).to_be_visible()


def test_study_task_and_draft_are_independent(workspace):
    from playwright.sync_api import expect

    page, _, _ = workspace
    first = select_task(page, "问卷设计")
    first.get_by_label("设计名称").fill("仅属于研究一")
    page.locator(".contextbar").get_by_role("button", name="添加研究", exact=True).click()
    page.get_by_label("研究名称", exact=True).fill("追踪研究")
    page.get_by_role("button", name="创建研究", exact=True).click()
    active = page.locator(".study-nav-list .active")
    expect(active).to_contain_text("追踪研究")
    page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
    expect(page.get_by_role("tabpanel", name="研究方案")).to_be_visible()
    second = select_task(page, "问卷设计")
    expect(second.get_by_label("设计名称")).to_have_value("")
    second.get_by_label("设计名称").fill("随访问卷")
    select_task(page, "数据回收")
    studies = page.locator(".study-nav-list")
    studies.get_by_text("研究一", exact=True).click()
    expect(active).to_contain_text("研究一")
    expect(first.get_by_label("设计名称")).to_have_value("仅属于研究一")
    studies.get_by_text("追踪研究", exact=True).click()
    expect(page.get_by_role("tabpanel", name="数据回收")).to_be_visible()
    expect(select_task(page, "问卷设计").get_by_label("设计名称")).to_have_value("随访问卷")
