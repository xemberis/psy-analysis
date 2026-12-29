"""A window can browse another study while reviewing an uncommitted questionnaire."""

import os
from pathlib import Path

import pytest


@pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)
def test_study_navigation_preserves_preview_and_revision(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    artifacts = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    artifacts.mkdir(exist_ok=True, parents=True)
    root = tmp_path / "work"
    with local_app(root) as (url, thread), sync_playwright() as pw:
        store = Store(root)
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        page = browser.new_page(viewport={"width": 1366, "height": 810}, locale="zh-CN")
        origin = url.split("/#")[0]
        requests, errors = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))

        def local(route):
            if not route.request.url.startswith(origin + "/"):
                errors.append(route.request.resource_type)
                route.abort()
                return
            if route.request.method == "POST":
                requests.append(route.request.url.split("/")[-1])
            route.continue_()

        page.route("**/*", local)
        page.set_default_timeout(12000)

        def button(name):
            return page.get_by_role("button", name=name, exact=True)

        def switch(name):
            page.locator(".sidebar-studies").get_by_text(name, exact=True).click()
            expect(page.locator(".sidebar-studies .active")).to_contain_text(name)

        try:
            page.goto(url)
            button("体验示例项目").click()
            page.locator(".main-nav").get_by_text("数据与计分").click()
            button("问卷清洗").click()
            page.get_by_label("作答时长列", exact=True).select_option("用时")
            page.get_by_role("spinbutton", name="最短作答时间（秒）").fill("120")
            before = store.list_projects()[0]
            pid = before["id"]
            project = store.get(pid)
            version = project["studies"][0]["datasets"][0]["versions"][0]
            original = store.frame(pid, version["asset"])
            expected = int((original["用时"] >= 120).sum())
            assert 0 < expected < len(original)
            numbers = page.locator(".dt-impact-numbers strong")
            expect(numbers.nth(1)).to_have_text(str(expected))
            page.get_by_label("设置变化后自动预览").uncheck()
            requests.clear()
            switch("研究二 · 行为实验")
            switch("研究一 · 问卷")
            assert store.list_projects()[0] == before, requests
            assert "select" not in requests and "preview-transform" not in requests
            expect(numbers.nth(1)).to_have_text(str(expected))
            button("问卷清洗").click()
            page.get_by_role("tab", name="问卷清洗").click()
            expect(page.locator(".dt-live-preview")).to_contain_text(
                f"保留 {expected} / 80 条"
            )
            for width in (390, 1366):
                page.set_viewport_size({"width": width, "height": 810})
                if width < 900:
                    expect(page.locator(".sidebar")).not_to_be_in_viewport()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.locator(".dt-live-preview").screenshot(
                    path=artifacts / f"clean-{width}.png"
                )
            button("查看排除明细").click()
            expect(
                page.get_by_role("region", name="处理影响和排除明细")
            ).to_be_focused()
            expect(button("保存为新版本")).to_be_enabled()
            button("保存为新版本").click()
            expect(page.locator(".dt-stats").first).to_contain_text(
                f"{expected} 条记录"
            )
            saved = store.get(pid)
            versions = saved["studies"][0]["datasets"][0]["versions"]
            assert len(versions) == 2 and versions[0]["asset"] == version["asset"]
            assert store.frame(pid, version["asset"]).equals(original)
            assert store.frame(pid, versions[1]["asset"])["用时"].min() >= 120
            switch("研究二 · 行为实验")
            page.reload()
            expect(page.locator(".sidebar-studies .active")).to_contain_text("研究二")
            expect(page.locator(".sidebar-studies .active")).to_contain_text("行为实验")
            assert not errors
        except Exception:
            page.screenshot(path=artifacts / "navigation-error.png")
            print(page.locator("body").inner_text()[:500], errors, requests[-10:])
            raise
        finally:
            browser.close()
    assert not thread.is_alive()
