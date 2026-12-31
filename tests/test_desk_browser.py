"""Small opt-in desktop workflow, real HTTP, worker and local Chromium. No live data."""

import os
import re
import json
import time
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)


def test_complete_workflow(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright, expect
    from src.desk.launcher import local_app
    from docx import Document

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    artifacts = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    artifacts.mkdir(exist_ok=True, parents=True)
    external, faults = [], []
    with local_app(tmp_path / "desk") as (url, thread), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        page = browser.new_page(viewport={"width": 1366, "height": 768}, locale="zh-CN")
        page.set_default_timeout(12000)
        origin = url.split("/#")[0]
        page.on("pageerror", lambda err: faults.append(str(err)))

        def offline(route):
            if route.request.url.startswith(origin + "/"):
                route.continue_()
            else:
                external.append(route.request.resource_type)
                route.abort()

        page.route("**/*", offline)
        page.goto(url)

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        def shot(name):
            page.screenshot(path=artifacts / (name + ".png"))

        try:
            expect(button("体验示例项目")).to_be_enabled()
            assert "#" not in page.url
            shot("start")
            button("体验示例项目").click()
            page.locator(".main-nav").wait_for()
            expect(page.get_by_role("dialog")).to_have_count(0)
            shot("home")
            page.locator(".main-nav").get_by_text("统计分析").click()
            expect(button("确认并运行")).to_be_enabled()
            button("专业设置").click()
            expect(page.locator(".an-options")).to_be_visible()
            button("引导操作").click()
            expect(page.locator(".an-vars input:checked")).to_have_count(2)
            shot("setup")
            button("确认并运行").click()
            expect(button("加入论文")).to_be_visible(timeout=30000)
            expect(page.locator(".an-scope")).to_contain_text("80")
            expect(page.locator(".an-pair").first).to_contain_text("压力得分")
            expect(page.locator(".toast.ok")).to_have_count(0)
            expect(page.get_by_text("当前为建议设置", exact=False)).to_have_count(0)
            shot("result")
            button("加入论文").click()
            expect(button("已加入论文")).to_be_visible()
            button("查看论文与交付 →").click()
            expect(page.locator(".paper-run")).to_have_count(1)
            button("补充方法与结果").click()
            expect(page.locator(".paper-editor textarea").first).to_have_value(
                re.compile(r"-0\.626"), timeout=5000
            )
            expect(page.locator(".paper-run")).to_contain_text("-0.626")
            expect(page.locator(".paper-run")).to_contain_text("-0.744")
            button("显示记录精度").click()
            expect(page.locator(".paper-run")).to_contain_text("-0.74350")
            button("简洁显示").click()
            expect(page.locator(".paper-run")).to_contain_text("-0.744")
            original = page.locator(".paper-writing textarea").input_value()
            page.locator(".paper-writing textarea").fill("保留这段手工文字")
            button("对照当前引用").click()
            expect(page.locator(".draft-compare")).to_contain_text("-0.626")
            button("替换当前段落草稿").click()
            expect(page.locator(".paper-writing textarea")).to_have_value(original)
            button("撤回本段替换").click()
            expect(page.locator(".paper-writing textarea")).to_have_value(
                "保留这段手工文字"
            )
            button("替换当前段落草稿").click()
            button("保存手稿").click()
            button("已核对手稿与当前引用").click()
            expect(button("Word 论文")).to_be_enabled(timeout=8000)
            shot("paper")
            for name, filename in [
                ("Word 论文", "paper.docx"),
                ("研究交付包", "delivery.zip"),
                ("备份项目", "backup.zip"),
            ]:
                with page.expect_download(timeout=20000) as d:
                    button(name).click()
                d.value.save_as(artifacts / filename)
            doc = Document(artifacts / "paper.docx")
            assert len(doc.tables) >= 2
            assert len(doc.inline_shapes) == 1
            assert any(
                "压力得分" in c.text
                for table in doc.tables
                for row in table.rows
                for c in row.cells
            )
            with zipfile.ZipFile(artifacts / "delivery.zip") as z:
                assert not any(n.endswith(".parquet") for n in z.namelist())
            with zipfile.ZipFile(artifacts / "backup.zip") as z:
                assert any(n.endswith(".parquet") for n in z.namelist())
            page.locator(".sidebar-studies").get_by_text("研究二 · 行为实验").click()
            expect(page.locator(".sidebar-studies .active")).to_contain_text("研究二")
            page.locator(".main-nav").get_by_text("统计分析").click()
            expect(page.locator(".an:visible")).to_contain_text("模拟实验")
            page.locator(".sidebar-studies").get_by_text("研究一 · 问卷").click()
            page.locator(".main-nav").get_by_text("统计分析").click()
            expect(button("已加入论文")).to_be_visible()
            timings = []
            for iteration in range(20):
                name = "研究二 · 行为实验" if iteration % 2 == 0 else "研究一 · 问卷"
                start = time.perf_counter()
                page.locator(".sidebar-studies").get_by_text(name).click()
                expect(page.locator(".sidebar-studies .active")).to_contain_text(name)
                timings.append(round((time.perf_counter() - start) * 1000, 1))
            (artifacts / "switch-ms.json").write_text(json.dumps(timings))
            assert max(timings) < 1000, timings
            for size in [(1920, 1080), (390, 844)]:
                page.set_viewport_size({"width": size[0], "height": size[1]})
                if size[0] < 900:
                    expect(page.locator(".sidebar")).not_to_be_in_viewport()
                shot("analysis-" + str(size[0]))
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
            page.set_viewport_size({"width": 1366, "height": 768})
            page.reload()
            page.locator(".main-nav, .project-entry").first.wait_for()
            if button("体验示例项目").is_visible():
                page.locator(".project-entry").first.click()
            page.locator(".main-nav").get_by_text("统计分析").click()
            expect(button("已加入论文")).to_be_visible()
            page.locator(".main-nav").get_by_text("数据与计分").click()
            button("导入数据").click()
            page.locator(".dt-import-dialog input[type=file]").set_input_files(
                {
                    "name": "sample.csv",
                    "mimeType": "text/csv",
                    "buffer": b"x,y\n1,2\n2,1\n3,4\n4,3\n5,5\n",
                }
            )
            button("预览文件").click()
            expect(button("确认导入")).to_be_enabled()
            button("确认导入").click()
            expect(page.locator(".dt-import-dialog")).to_have_count(0)
            button("开始分析").click()
            expect(page.locator(".an:visible")).to_contain_text("sample")
            button("确认并运行").click()
            expect(page.locator(".an-pair b").first).to_have_text("0.8")
            page.locator(".main-nav").get_by_text("论文与交付").click()
            button("查看来源").click()
            expect(page.locator(".an:visible")).to_contain_text("压力与睡眠")
            expect(page.locator(".an-pair b").first).to_have_text("-0.626")
            page.locator(".main-nav").get_by_text("研究概览").click()
            with page.expect_file_chooser() as chooser:
                button("两列 CSV 快捷相关").click()
            chooser.value.set_files(
                {
                    "name": "corr.csv",
                    "mimeType": "text/csv",
                    "buffer": b"x,y\n1,1\n2,3\n3,2\n4,5\n5,4\n6,6\n",
                }
            )
            button("确认导入并运行").click()
            expect(page.locator(".an:visible")).to_contain_text("corr")
            expect(page.locator(".an-pair b").first).to_have_text("0.886")
            expect(page.locator(".an-scope")).to_contain_text("有效 N = 6")
            page.locator(".main-nav").get_by_text("数据与计分").click()
            button("导出此版数据").click()
            with page.expect_download() as d:
                button("确认另存逐行数据").click()
            d.value.save_as(artifacts / "data.parquet")
            page.locator(".main-nav").get_by_text("统计分析").click()
            page.get_by_text("复现脚本", exact=True).click()
            button("查看 Python").click()
            script = page.locator(".an-output pre:visible").last
            expect(script).to_contain_text("pd.read_parquet")
            (artifacts / "replay.py").write_text(script.inner_text(), encoding="utf-8")
            assert not external and not faults
        except Exception:
            shot("error")
            print(page.locator("body").inner_text()[:1700], faults, external)
            raise
        finally:
            browser.close()
    assert not thread.is_alive()


def test_go_nogo_pilot_survives_save_notice_and_excludes_nonresponses(tmp_path, monkeypatch):
    """One start only, no participant keypresses. Run longer than the 4.5s notice."""
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "desk"
    Store(root).create_project("试跑连续性测试")
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("PSY_CHROME"))
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        page.set_default_timeout(12000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("**/*", lambda route: route.continue_()
                   if route.request.url.startswith(url.split("/#")[0] + "/") else route.abort())
        page.goto(url)
        page.get_by_role("button", name="试跑连续性测试").click()
        page.locator(".main-nav").get_by_text("问卷与实验").click()
        page.get_by_role("tab", name="行为实验", exact=True).click()
        for name in ("新建行为实验", "Go/No-Go 反应抑制"):
            page.get_by_role("button", name=name, exact=True).click()
        for name, value in [
            ("练习试次数", 0), ("正式试次数", 8), ("正式区组数", 1),
            ("注视点（ms）", 100), ("最长反应时（ms）", 600),
            ("试次间隔下限（ms）", 0), ("试次间隔上限（ms）", 0),
        ]:
            page.get_by_label(name, exact=True).fill(str(value))
        page.get_by_role("button", name="保存并试跑", exact=True).click()
        page.locator("#psy-consent-check").check()
        page.locator("#psy-start-btn").click()
        expect(page.get_by_text("试跑已通过服务端真值核验", exact=True)).to_be_visible(timeout=16000)
        rows = page.locator(".exp-pilot-report table").first.locator("tbody tr")
        assert rows.filter(has_text="No-Go").locator("td").all_text_contents() == [
            "No-Go", "2", "100.0%", "—", "0"
        ]
        expect(page.locator("#psy-stage-wrap")).to_have_count(0)
        expect(rows.filter(has_text="No-Go")).to_be_in_viewport()
        page.screenshot(path=tmp_path / "verified-pilot.png")
        assert not errors
        browser.close()



@pytest.mark.parametrize("width", [1366, 375])
def test_power_roundtrip_keeps_experiment_and_protocol_drafts(tmp_path, monkeypatch, width):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "desk"
    Store(root).create_project("规划往返验收")
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("PSY_CHROME"))
        page = browser.new_page(viewport={"width": width, "height": 820})
        page.set_default_timeout(6500)
        errors, saved = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: saved.append(r.post_data_json) if
                r.method == "POST" and r.url.endswith("/designs") else None)
        page.route("**/*", lambda route: route.continue_()
                   if route.request.url.startswith(url.split("/#")[0] + "/") else route.abort())
        page.goto(url)
        page.get_by_role("button", name="规划往返验收").click()
        if width == 375:
            page.get_by_label("打开导航").click()
        page.locator(".main-nav").get_by_text("问卷与实验").click()
        planner = page.locator(".power-planner").first
        planner.locator("summary").click()
        planner.get_by_label("显著性水平 α").fill("0.02")
        page.get_by_role("tab", name="行为实验", exact=True).click()
        button = lambda name: page.get_by_role("button", name=name, exact=True)
        button("新建行为实验").click()
        dialog = page.get_by_role("dialog", name="实验样本量规划")
        method = dialog.get_by_label("规划方法", exact=True)
        calculate = dialog.get_by_role("button", name="计算并查看曲线")
        title = page.get_by_label("实验名称", exact=True)
        trials = page.get_by_label("正式试次数", exact=True)

        def plan(expected):
            button("顺手算样本量").click()
            expect(dialog).to_be_visible()
            expect(method.locator("option")).not_to_have_count(0)
            expect(method).to_have_value(expected)
            assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth + 1 && d.getBoundingClientRect().right <= innerWidth")
            expect(button("返回实验编辑")).to_be_in_viewport()

        try:
            button("Go/No-Go 反应抑制").click()
            title.fill("未保存的Go研究")
            trials.fill("120")
            plan("")
            expect(calculate).to_be_disabled()
            expect(dialog.get_by_text("若主要指标", exact=False)).to_be_visible()
            method.select_option("independent_t")
            calculate.click()
            expect(dialog.locator(".power-result")).to_be_visible()
            button("返回实验编辑").click()
            expect(title).to_have_value("未保存的Go研究")
            expect(trials).to_have_value("120")
            page.screenshot(path=tmp_path / "go-return.png")

            button("Stroop 色词/情绪词").click()
            plan("paired_t")
            page.keyboard.press("Escape")
            expect(dialog).to_have_count(0)
            title.fill("自编词表草稿")
            page.locator(".exp-studio-body input[type=file]").set_input_files({
                "name": "stim.csv", "mimeType": "text/csv",
                "buffer": "word,condition\n焦虑,消极\n压力,消极\n桌椅,中性\n快乐,积极\n".encode(),
            })
            badge = page.locator(".exp-badge-ok").filter(has_text="已载入 4 条自定义刺激词")
            expect(badge).to_be_visible()
            plan("rm_anova")
            expect(dialog.get_by_label("每人测量次数")).to_have_value("3")
            expect(dialog.get_by_label("Cohen's f", exact=True)).to_have_value("0.25")
            calculate.click()
            expect(dialog.locator(".power-result")).to_be_visible()
            page.screenshot(path=tmp_path / "power.png")
            basis = dialog.locator(".power-basis").inner_text()
            button("保存并加入样本量依据").click()
            expect(dialog.get_by_role("button", name="已保存", exact=True)).to_be_visible()
            button("返回实验编辑").click()
            expect(badge).to_be_visible()
            expect(title).to_have_value("自编词表草稿")
            expect(page.get_by_label("样本量依据", exact=True)).to_have_value(basis)
            assert not saved
            expect(planner.get_by_label("显著性水平 α")).to_have_value("0.02")
            button("保存实验版本").click()
            expect(page.locator(".exp-studio-body")).to_have_count(0)
            assert len(saved) == 1 and [v["word"] for v in saved[0]["design"]["custom_stimuli"]] == [
                "焦虑", "压力", "桌椅", "快乐",
            ]
            button("新建行为实验").click()
            button("Flanker 侧翼冲突").click()
            page.get_by_label("包含中性条件").check()
            plan("rm_anova")
            expect(dialog.get_by_label("每人测量次数")).to_have_value("3")
            button("返回实验编辑").click()
            button("N-back 工作记忆").click()
            page.get_by_label("刺激呈现时长").fill("300")
            plan("")
            button("返回实验编辑").click()
            expect(page.get_by_label("刺激呈现时长")).to_have_value("300")
            page.get_by_label("练习试次数", exact=True).fill("0")
            button("保存并试跑").click()
            expect(page.locator(".exp-studio-body")).to_have_count(0)
            assert len(saved) == 2 and saved[-1]["design"]["stimulus_ms"] == 300
            if width == 1366:
                page.get_by_label("快速试跑").uncheck()
                page.locator("#psy-consent-check").check()
                page.locator("#psy-start-btn").click()
                word = page.locator(".psy-stroop-word")
                # Retrying a locator can miss a short stimulus and catch the next one.
                page.wait_for_function("""() => {
                    const el = document.querySelector('.psy-stroop-word')
                    return el && getComputedStyle(el).visibility === 'visible'
                }""", polling="raf")
                page.wait_for_timeout(850)
                assert "进度 1 / 60" in page.locator("#psy-stage-progress").inner_text()
                assert word.count() == 1 and not word.is_visible()
                page.keyboard.press("f")
                expect(page.locator("#psy-stage-progress")).to_contain_text("进度 2 / 60")
                with page.expect_response("**/pilot-receipt") as response:
                    page.locator("#psy-abort-btn").click()
                assert response.value.ok and response.value.json()["formal_trials"] == 1
                receipt = response.value.request.post_data_json["receipt"]
                assert receipt["pilot"] is True and receipt["quick_pilot"] is False
                assert receipt["trials"][0]["rt_ms"] >= 800
            assert not errors
        finally:
            page.screenshot(path=tmp_path / "last-view.png")
            browser.close()
