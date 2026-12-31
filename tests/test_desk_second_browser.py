"""Small opt-in desktop workflow, real HTTP, worker and local Chromium. No live data."""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)


def test_new_paths(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    from src.desk.launcher import local_app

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

            def nav(name):
                page.locator(".main-nav").get_by_text(name, exact=True).click()

            button("体验示例项目").click()
            nav("问卷与实验")
            page.locator(".power-planner summary").first.click()
            button("计算并查看曲线").click()
            expect(page.locator(".power-charts")).to_be_visible()
            button("保存本次规划").click()
            expect(page.locator(".power-planner")).to_contain_text("1 份已保存规划")
            shot("power")
            page.get_by_role("tab", name="问卷设计", exact=True).click()
            page.get_by_label("设计名称").fill("压力问卷")
            page.locator(".design-lines:visible").first.fill(
                "Q1 | 我总是紧张 | 压力 | 正向\nQ2 | 我总是紧张 | 压力 | 正向"
            )
            button("保存新设计版本").click()
            page.locator(".desk-review summary").first.click()
            button("本地检查题项").click()
            expect(page.locator(".review-list")).to_contain_text("与第 1 题表述相同")
            shot("review")
            button("保存检查记录").click()
            expect(page.locator(".desk-review")).to_contain_text("1 份记录")
            nav("统计分析")
            search = page.get_by_label("搜索统计方法")
            search.fill("正态性")
            page.locator(".an-match button").first.click()
            button("专业设置").click()
            expect(page.locator(".an-options")).to_contain_text("Shapiro")
            button("确认并运行").click()
            expect(page.locator(".an-output h2")).to_contain_text(
                "正态性", timeout=30000
            )
            shot("normality")
            page.get_by_text("复现脚本", exact=True).click()
            button("查看 R").click()
            expect(page.locator(".an-output pre:visible").last).to_contain_text(
                "shapiro.test"
            )
            page.get_by_text("另存本次分析用到的数据列", exact=True).click()
            with page.expect_download() as d:
                button("确认另存 data.csv").click()
            d.value.save_as(artifacts / "data.csv")
            csv = (artifacts / "data.csv").read_text(encoding="utf-8")
            assert "编号" not in csv and "Q1" not in csv and "压力得分" in csv
            search.fill("mgcfa")
            page.locator(".an-match button").first.click()
            expect(page.locator(".an-options")).to_contain_text("因子")
            button("前移 睡眠时长").click()
            expect(page.locator(".an-chips span").first).to_contain_text("睡眠时长")
            shot("roles")
            search.fill("正态性")
            page.locator(".an-match button").first.click()
            expect(page.locator(".an-chips span").first).to_contain_text("压力得分")
            for width in (1093, 390):
                page.set_viewport_size({"width": width, "height": 737})
                if width < 900:
                    expect(page.locator(".sidebar")).not_to_be_in_viewport()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                shot("new-" + str(width))
            assert not faults and not external
            (artifacts / "new-browser.json").write_text(
                json.dumps(dict(errors=faults, rows=len(csv.splitlines()) - 1))
            )
        except Exception:
            shot("new-error")
            print(page.locator("body").inner_text()[-1000:], faults, external)
            raise
        finally:
            browser.close()
    assert not thread.is_alive()


def test_legacy_manuscript_and_interactive_import(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    artifacts = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    artifacts.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(
        {
            "_schema": "v3.5",
            "undergrad_wizard_data": {
                "title": "合成向导稿",
                "research_q": "如何核对学习材料？",
                "method_text": "旧稿方法段落",
                "result_text": "旧稿结论需复核",
            },
            "experiment_design": {
                "title": "模拟学习实验",
                "background": "内部研究背景",
                "hypotheses": ["内部研究假设"],
                "n_subjects": 32,
            },
            "questionnaire_design": {
                "construct_name": "模拟学习问卷",
                "scale_config": {"points": 7, "n_items": 1},
                "instructions": "请根据本周情况选择。",
                "items": [{"index": 2, "text": "我会分心", "dimension": "注意", "reverse": True}],
            },
        },
        ensure_ascii=False,
    ).encode()
    with local_app(tmp_path / "desk") as (url, thread), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        page = browser.new_page(viewport={"width": 1366, "height": 768}, locale="zh-CN")
        page.set_default_timeout(12000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        origin = url.split("/#")[0]

        def offline(route):
            if route.request.url.startswith(origin + "/"):
                route.continue_()
            else:
                errors.append(route.request.resource_type)
                route.abort()

        page.route("**/*", offline)

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        try:
            page.goto(url)
            with page.expect_file_chooser() as event:
                button("迁移旧项目").click()
            event.value.set_files(
                {"name": "old.json", "mimeType": "application/json", "buffer": payload}
            )
            page.locator(".legacy-archive summary").click()
            expect(page.locator(".legacy-body")).to_contain_text("旧稿方法段落")
            page.locator(".legacy-archive").screenshot(path=artifacts / "legacy.png")
            page.once("dialog", lambda dialog: dialog.accept())
            with page.expect_download() as saved:
                button("下载旧项目原件").click()
            assert saved.value.path().read_bytes() == payload
            page.locator(".main-nav").get_by_text("问卷与实验", exact=True).click()
            page.locator(".legacy-design summary").click()
            button("沿用实验方案").click()
            expect(page.get_by_role("textbox", name="研究假设", exact=True)).to_have_value("内部研究假设")
            question = page.get_by_label("研究问题", exact=True)
            expect(question).to_have_value("")
            question.fill("练习能否改善回忆？")
            page.locator(".protocol-confirm input").check()
            button("确认保存方案版本").click()
            expect(page.locator(".protocol-snapshot")).to_contain_text("练习能否改善回忆？")
            page.get_by_role("tab", name="问卷设计", exact=True).click()
            button("载入旧问卷草稿").click()
            expect(page.locator(".design-lines:visible")).to_have_value("Q2 | 我会分心 | 注意 | 反向 | 1 | 7")
            expect(page.get_by_role("tabpanel", name="问卷设计").get_by_label("关联研究方案版本")).to_have_value("")
            page.set_viewport_size({"width": 390, "height": 810})
            expect(page.locator(".sidebar")).not_to_be_in_viewport()
            page.locator(".toast .icon-btn").last.click()
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.locator(".design-editor:visible").screenshot(path=artifacts / "legacy-survey.png")
            page.set_viewport_size({"width": 1366, "height": 768})
            button("保存新设计版本").click()
            expect(page.locator(".design-version")).to_contain_text("模拟学习问卷")
            with page.expect_download() as survey:
                button("离线程序").click()
            html = survey.value.path().read_text(encoding="utf-8")
            assert "我会分心" in html and "内部研究" not in html and "旧稿方法段落" not in html
            page.locator(".main-nav").get_by_text("文献与证据", exact=True).click()
            expect(page.locator(".toast.ok")).to_have_count(0)
            ris = b"TY  - JOUR\nTI  - Memory study\nAU  - Alpha, A\nPY  - 2024\nDO  - 10.1234/abc\nER  - \n"
            page.get_by_label("导入 RIS、BibTeX 或 JSON 文献").set_input_files(
                {
                    "name": "two.ris",
                    "mimeType": "text/plain",
                    "buffer": ris + b"\n" + ris,
                }
            )
            review = page.locator(".lit-review")
            expect(review.locator(".lit-review-entry")).to_have_count(2)
            expect(page.locator(".literature-summary b").first).to_have_text("0")
            expect(review.locator("input:checked")).to_have_count(1)
            button("全不选").click()
            expect(button("新增所选 0 条")).to_be_disabled()
            review.locator("input[type=checkbox]").first.check()
            for width in (1366, 390):
                page.set_viewport_size({"width": width, "height": 810})
                if width < 900:
                    expect(page.locator(".sidebar")).not_to_be_in_viewport()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                review.screenshot(path=artifacts / f"literature-{width}.png")
            button("新增所选 1 条").click()
            expect(page.locator(".literature-summary b").first).to_have_text("1")
            page.reload()
            expect(page.locator(".literature-summary b").first).to_have_text("1")
            assert not errors
        except Exception:
            page.screenshot(path=artifacts / "legacy-failure.png")
            print(page.locator("body").inner_text()[-700:], errors)
            raise
        finally:
            browser.close()
    assert not thread.is_alive()
