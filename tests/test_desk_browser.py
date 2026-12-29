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
