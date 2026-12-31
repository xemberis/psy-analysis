"""Check the installed desktop files independently of the running web service."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from src.desk.bundle import verify_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def desktop(tmp_path):
    folder = tmp_path / "desktop"
    source = ROOT / "desktop"
    for name in ("dist", "src"):
        shutil.copytree(source / name, folder / name)
    for name in (
        "index.html",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "vite.config.mjs",
    ):
        shutil.copyfile(source / name, folder / name)
    return folder


def test_published_frontend_matches_sources_and_starts_without_build_tools(desktop):
    bundle = verify_bundle(desktop / "dist", check_sources=True)
    assert "index.html" in bundle["files"]
    assert any(name.endswith(".js") for name in bundle["files"])
    assert any(name.endswith(".css") for name in bundle["files"])
    shutil.rmtree(desktop / "src")
    assert verify_bundle(desktop / "dist") == bundle


def test_release_rejects_stale_sources_but_local_app_uses_stable_assets(desktop):
    page = desktop / "src" / "Home.tsx"
    page.write_text(
        page.read_text(encoding="utf-8") + "\n// pending edit", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="源码"):
        verify_bundle(desktop / "dist", check_sources=True)
    verify_bundle(desktop / "dist")


@pytest.mark.parametrize("fault", ["missing", "modified", "invalid"])
def test_never_serves_an_incomplete_build(desktop, fault):
    dist = desktop / "dist"
    script = next((dist / "assets").glob("*.js"))
    if fault == "missing":
        script.unlink()
    elif fault == "modified":
        script.write_text("void 0", encoding="utf-8")
    else:
        (dist / "release.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_bundle(dist)


@pytest.mark.parametrize("target", ["dist", "release", "asset"])
def test_verify_bundle_rejects_symlinks_or_junctions(desktop, monkeypatch, target):
    from src.desk import bundle as desk_bundle

    dist = desktop / "dist"
    release_file = dist / "release.json"
    script = next((dist / "assets").glob("*.js"))
    flagged = {"dist": dist, "release": release_file, "asset": script}[target]

    monkeypatch.setattr(desk_bundle, "_is_link", lambda p: Path(p) == flagged)
    with pytest.raises(ValueError, match="安装不完整"):
        verify_bundle(dist)


@pytest.mark.skipif(os.name != "nt", reason="Windows desktop shortcuts")
def test_both_windows_commands_forward_arguments_to_the_same_application(tmp_path):
    def launch(filename):
        result = subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", str(ROOT / filename), "--help"],
            cwd=tmp_path,
            capture_output=True,
            timeout=20,
            env={**os.environ, "PYTHONUTF8": "1", "PSY_ANALYSIS_HOME": str(tmp_path)},
        )
        assert result.returncode == 0, result.stderr
        assert b"--browser" in result.stdout and b"--smoke" in result.stdout
        return result.stdout

    assert launch("run.bat") == launch("run-desk.bat")
    assert not (tmp_path / "desk").exists()


@pytest.mark.skipif(
    os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in local Chromium"
)
def test_first_screen_keyboard_and_responsive_layout(tmp_path, monkeypatch):
    from playwright.sync_api import expect, sync_playwright
    from src.desk.launcher import local_app
    from src.desk.store import Store

    monkeypatch.setenv("PSY_ANALYSIS_HOME", str(tmp_path))
    proof = Path(os.environ.get("PSY_DESK_PROOF", str(tmp_path)))
    proof.mkdir(parents=True, exist_ok=True)
    root = tmp_path / "workspace"
    name = "追踪研究 · " + "Questionnaire-2026" * 5
    Store(root).create_project(name)
    with local_app(root) as (url, _), sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=os.environ.get("PSY_CHROME")
        )
        try:
            page = browser.new_page(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.startswith(url.split("/#")[0] + "/")
                    else route.abort()
                ),
            )
            page.goto(url)
            expect(page.get_by_text(name, exact=True)).to_be_visible()
            page.keyboard.press("Tab")
            expect(page.get_by_role("link", name="跳至主要内容")).to_be_focused()
            page.keyboard.press("Enter")
            expect(page.get_by_role("main")).to_be_focused()
            for width in (1440, 768, 375):
                page.set_viewport_size({"width": width, "height": 880})
                page.evaluate("window.scrollTo(0, 0)")
                expect(page.get_by_text(name, exact=True)).to_be_visible()
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                page.screenshot(path=proof / f"entry-{width}.png", full_page=True)
                search = page.get_by_role("textbox", name="查找项目")
                search.fill("空列表核对")
                expect(page.get_by_text("没有找到这个项目。")).to_be_visible()
                search.fill("")
                page.get_by_role("button", name="了解工作台").click()
                dialog = page.get_by_role("dialog")
                expect(dialog).to_contain_text("正式版")
                assert dialog.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
                page.keyboard.press("Escape")
                expect(dialog).not_to_be_visible()
            page.get_by_role("button", name=name).click()
            expect(page.locator(".desk-app")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors
        finally:
            browser.close()
