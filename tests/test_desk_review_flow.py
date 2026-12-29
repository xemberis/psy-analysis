"""Exercise native data versions, browser review, and the bytes actually downloaded."""

from io import BytesIO
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)
def test_check_source_rows_and_download_clean_version(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    import pandas as pd
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.service import DeskService

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "work"
    proof = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    proof.mkdir(exist_ok=True, parents=True)
    svc = DeskService(root)
    try:
        base = svc.store.create_project("问卷核对练习")
        source = pd.DataFrame(
            {
                "编号": ["001", "001", "002", "003", "004"],
                "Q1": [1, 2, 99, 4, 5],
                "Q2": [3, 4, 4, 4, 2],
                "用时": [91, 126, 120, 35, 93],
                "备注": ["甲", "=2+3", "空题", "太快", "答卷乙"],
            }
        )
        base = svc.add_data(
            base["id"],
            base["revision"],
            base["studies"][0]["id"],
            "对照资料",
            source.iloc[:2],
            {},
        )
        project = svc.add_data(
            base["id"],
            base["revision"],
            base["studies"][0]["id"],
            "睡眠问卷",
            source,
            {},
        )
    finally:
        svc.close()
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        page = browser.new_page(
            viewport={"width": 1366, "height": 900},
            locale="zh-CN",
            reduced_motion="reduce",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(url.split("/#")[0] + "/")
                else route.abort()
            ),
        )
        page.set_default_timeout(9500)

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        def capture(name, width):
            page.set_viewport_size({"width": width, "height": 880})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=proof / f"{name}-{width}.png")

        try:
            page.goto(url)
            page.get_by_role("button", name="问卷核对练习").click()
            page.locator(".main-nav").get_by_text("数据与计分").click()
            button("问卷清洗").click()
            page.get_by_label("问卷编号列", exact=True).select_option("编号")
            dialogs = []

            def cancel(dialog):
                dialogs.append(dialog.message)
                dialog.dismiss()

            page.once("dialog", cancel)
            page.locator(".dataset-context select").select_option(label="对照资料")
            assert len(dialogs) == 1 and "清除" in dialogs[0]
            expect(page.get_by_label("问卷编号列", exact=True)).to_have_value("编号")
            expect(page.locator(".dt-id-result")).to_contain_text("1 组重复编号")
            expect(page.locator(".dt-live-preview")).to_contain_text("保留 5 / 5 条")
            page.get_by_label("重复编号处理").select_option("last")
            page.get_by_label("作答时长列", exact=True).select_option("用时")
            threshold = page.get_by_role("spinbutton", name="最短作答时间（秒）")
            threshold.fill("200")
            expect(page.locator(".dt-live-preview")).to_contain_text("保留 0 / 5 条")
            expect(button("保存为新版本")).to_be_disabled()
            threshold.fill("60")
            page.locator(".dt-questionnaire").get_by_role(
                "checkbox", name="Q1", exact=True
            ).check()
            page.get_by_placeholder("例如：99, 999, 未作答").fill("99")
            page.get_by_placeholder("留空不限制").fill("0")
            expect(page.locator(".dt-live-preview")).to_contain_text("保留 2 / 5 条")
            button("查看排除明细").click()
            group = page.locator(".dt-review-group").filter(has_text="作答时长")
            group.locator("summary").click()
            group.get_by_role("button", name="查看第 4 行").click()
            expect(page.locator(".dt-original-row")).to_contain_text("太快")
            for width in (1366, 768, 375):
                page.set_viewport_size({"width": width, "height": 880})
                page.locator(".dt-row-review").evaluate(
                    "e=>e.scrollIntoView({block:'center'})"
                )
                capture("rows", width)
            with page.expect_download() as dl:
                button("下载排除明细 CSV").click()
            report = dl.value.path().read_bytes()
            assert [
                row.split(",")[0] for row in report.decode("utf-8-sig").splitlines()[1:]
            ] == ["1", "3", "4"]
            assert "太快" not in report.decode("utf-8-sig")
            expect(button("保存为新版本")).to_be_enabled()
            button("保存为新版本").click()
            expect(page.locator(".dt-stats")).to_contain_text("2 条记录")
            button("导出此版数据").click()
            page.get_by_role("radio", name="Excel 工作簿").check()
            for width in (375, 768, 1366):
                capture("formats", width)
            with page.expect_download() as xlsx:
                button("确认另存逐行数据").click()
            assert xlsx.value.suggested_filename == "睡眠问卷-第2版.xlsx"
            data = load_workbook(BytesIO(xlsx.value.path().read_bytes())).active
            assert (
                data["A2"].value == "001"
                and data["E2"].value == "=2+3"
                and data["E2"].data_type == "s"
            )
            assert data["A3"].value == "004" and data.max_row == 3
            page.locator(".dt-version-audit summary").click()
            with page.expect_download() as history:
                button("下载本版排除明细").click()
            assert history.value.path().read_bytes() == report
            button("切回来源版本（第 1 版）").click()
            expect(page.locator(".dt-stats")).to_contain_text("5 条记录")
            expect(page.get_by_label("当前数据版本")).to_have_value(
                project["studies"][0]["datasets"][-1]["active_version_id"]
            )
            assert not errors
        except Exception:
            page.screenshot(path=proof / "review-failure.png")
            raise
        finally:
            browser.close()


@pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)
def test_home_finds_a_citation_after_data_changes_in_another_study(
    tmp_path, monkeypatch
):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    root = tmp_path / "work"
    proof = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    proof.mkdir(exist_ok=True, parents=True)
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        page = browser.new_page(
            viewport={"width": 1366, "height": 880},
            locale="zh-CN",
            reduced_motion="reduce",
        )
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(url.split("/#")[0] + "/")
                else route.abort()
            ),
        )
        page.set_default_timeout(12000)

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        def go(name):
            page.locator(".main-nav").get_by_text(name, exact=True).click()

        try:
            page.goto(url)
            button("体验示例项目").click()
            button("开始统计分析").click()
            button("确认并运行").click()
            button("加入论文").click(timeout=30000)
            expect(button("已加入论文")).to_be_visible()
            go("数据与计分")
            button("问卷清洗").click()
            page.get_by_label("作答时长列", exact=True).select_option("用时")
            page.get_by_role("spinbutton", name="最短作答时间（秒）").fill("120")
            expect(page.locator(".dt-live-preview")).not_to_contain_text("保留 80 / 80")
            expect(page.locator(".dt-row-review")).to_be_visible()
            button("保存为新版本").click()
            expect(page.locator(".dt-version-audit")).to_be_visible()
            store = Store(root)
            pid = store.list_projects()[0]["id"]
            before = store.get(pid)
            cited = before["paper"]["refs"][0]
            go("研究概览")
            button("核对分析记录").click()
            expect(page.get_by_label("分析记录", exact=True)).to_have_value(cited)
            expect(page.locator(".an-output")).to_contain_text("历史结果")
            go("研究概览")
            page.locator(".sidebar-studies").get_by_text("研究二 · 行为实验").click()
            expect(page.locator(".sidebar-studies .active")).to_contain_text("研究二")
            go("研究概览")
            page.locator(".home-reference-check:visible summary").click()
            entry = page.locator(".home-reference-check:visible .activity-item")
            expect(entry).to_contain_text("研究一 · 问卷")
            page.screenshot(path=proof / "citation-review.png")
            entry.click()
            expect(page.locator(".sidebar-studies .active")).to_contain_text("研究一")
            expect(page.get_by_label("分析记录", exact=True)).to_have_value(cited)
            expect(button("载入此设置")).to_be_visible()
            assert store.get(pid) == before
        except Exception:
            page.screenshot(path=proof / "citation-failure.png")
            raise
        finally:
            browser.close()
