"""Isolated legacy browser fixtures and state-based Streamlit interactions."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = b"score,other\n1,2\n2,1\n3,5\n4,3\n5,6\n6,4\n"


@dataclass
class LegacyServer:
    url: str
    folder: Path
    process: subprocess.Popen

    def preferences(self, *, first_visit=False):
        home = self.folder / "home"
        home.mkdir(exist_ok=True)
        (home / "user_prefs.json").write_text(
            json.dumps(
                {
                    "privacy_accepted": not first_visit,
                    "onboarding_completed": not first_visit,
                    "_onboarding_skipped": not first_visit,
                    "language": "zh",
                    "output_language": "zh",
                }
            ),
            encoding="utf-8",
        )


@pytest.fixture(scope="session")
def legacy_server():
    base = Path(os.environ.get("PSY_LEGACY_PROOF", ROOT / "tmp" / "legacy-browser"))
    folder = base / ("server-" + uuid4().hex)
    folder.mkdir(parents=True)
    env = dict(os.environ)
    for key, suffix in (
        ("PSY_ANALYSIS_HOME", "home"),
        ("PSY_ANALYSIS_ARCHIVE_DIR", "archive"),
        ("PSY_ANALYSIS_LOG_DIR", "logs"),
        ("LITERATURE_FEED_DATA_ROOT", "feed"),
    ):
        env[key] = str(folder / suffix)
    env.update(
        PYTHON_DOTENV_DISABLED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
    )
    for key in list(env):
        if key.endswith("_API_KEY") or key in {"API_KEY", "OPENAI_ACCESS_TOKEN"}:
            env.pop(key)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    # Avoid automatic cleanup of the real legacy cache; the test cache and all
    # stores are isolated. Each browser session starts a separate real project.
    bootstrap = folder / "browser_app.py"
    bootstrap.write_text(
        "import sys, socket, runpy\n"
        + f"sys.path.insert(0, {str(ROOT)!r})\n"
        + "if not hasattr(socket, '_legacy_browser_connect'):\n"
        + "    socket._legacy_browser_connect = socket.socket.connect\n"
        + "def local_only(self, address):\n"
        + "    if isinstance(address, tuple) and address[0] not in ('127.0.0.1', 'localhost', '::1'):\n"
        + "        raise OSError('External networking is disabled in legacy browser tests')\n"
        + "    return socket._legacy_browser_connect(self, address)\n"
        + "socket.socket.connect = local_only\n"
        + "import streamlit as st\n"
        + "from src.utils import project_manager, memory_manager\n"
        + f"memory_manager.__file__ = {str(folder / 'isolated-src' / 'utils' / 'memory_manager.py')!r}\n"
        + "if '_browser_test_project' not in st.session_state:\n"
        + "    project = project_manager.create_project('隔离浏览器研究')\n"
        + "    project_manager.set_active_project(st.session_state, project.id)\n"
        + "    st.session_state['_browser_test_project'] = True\n"
        + "st.session_state.setdefault('has_auto_cleaned', True)\n"
        + "st.session_state.setdefault('_heavy_preload_started', True)\n"
        + f"runpy.run_path({str(ROOT / 'app.py')!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    log_path = folder / "streamlit.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "streamlit",
                "run",
                str(bootstrap),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        server = LegacyServer(f"http://127.0.0.1:{port}", folder, process)
        server.preferences()
        try:
            deadline = time.monotonic() + 25
            while True:
                if process.poll() is not None:
                    pytest.fail(
                        "隔离 Streamlit 提前退出。"
                        + log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    )
                try:
                    with urlopen(
                        server.url + "/_stcore/health", timeout=0.4
                    ) as response:
                        if response.status == 200 and response.read() == b"ok":
                            break
                except (URLError, OSError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    pytest.fail(
                        "Streamlit 未达到健康状态。"
                        + log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    )
                threading.Event().wait(0.05)
            yield server
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            assert process.poll() is not None, "本次测试的 Streamlit 子进程未退出。"
            (folder / "shutdown.json").write_text(
                json.dumps({"pid": process.pid, "returncode": process.returncode}),
                encoding="utf-8",
            )


@pytest.fixture(scope="session")
def legacy_browser(legacy_server):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        executable = os.environ.get("PSY_TEST_CHROMIUM")
        if executable and not Path(executable).is_file():
            pytest.fail("PSY_TEST_CHROMIUM 指定的浏览器不存在。")
        browser = playwright.chromium.launch(
            headless=True, **({"executable_path": executable} if executable else {})
        )
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def legacy_page(legacy_browser, legacy_server, request):
    legacy_server.preferences()
    context = legacy_browser.new_context(
        viewport={"width": 1440, "height": 960}, accept_downloads=True
    )
    external = []

    def local_request(route):
        address = urlsplit(route.request.url)
        if (
            address.scheme in {"http", "https"}
            and address.netloc != urlsplit(legacy_server.url).netloc
        ):
            external.append(address.hostname)
            route.abort()
        else:
            route.continue_()

    context.route("**/*", local_request)
    context.tracing.start(screenshots=True, snapshots=True)
    page = context.new_page()
    page.set_default_timeout(8_000)
    page.set_default_navigation_timeout(15_000)
    page._legacy_external_requests = external
    try:
        yield page
    finally:
        report = getattr(request.node, "rep_call", None)
        if report is not None and report.failed:
            evidence = legacy_server.folder / request.node.name
            evidence.mkdir(exist_ok=True)
            if not page.is_closed():
                page.screenshot(path=str(evidence / "failure.png"))
                (evidence / "page.html").write_text(page.content(), encoding="utf-8")
            context.tracing.stop(path=str(evidence / "trace.zip"))
        else:
            context.tracing.stop()
        context.close()


@pytest.fixture
def app_url(legacy_server):
    return legacy_server.url


def settled(page):
    from playwright.sync_api import expect

    expect(page.get_by_test_id("stApp")).to_have_attribute(
        "data-test-script-state", "notRunning"
    )
    expect(page.locator('.stException, [data-testid="stException"]')).to_have_count(0)


def enter_app(page, url):
    from playwright.sync_api import expect

    page.goto(url, wait_until="domcontentloaded")
    agree = page.get_by_role("button", name="✅ 我已阅读并同意", exact=True)
    welcome = page.get_by_role("button", name="直接开始我的研究", exact=False)
    nav = page.get_by_test_id("stSidebar").get_by_text("按阶段进入", exact=True)
    agree.or_(welcome).or_(nav).first.wait_for(state="visible")
    if agree.is_visible():
        agree.click()
        expect(agree).to_be_hidden()
    welcome.or_(nav).first.wait_for(state="visible")
    if welcome.is_visible():
        welcome.click()
    expect(nav).to_be_visible()
    settled(page)


def navigate(page, label, heading):
    from playwright.sync_api import expect

    page.get_by_test_id("stSidebar").get_by_text(label, exact=True).click()
    expect(page.get_by_role("heading", name=heading, exact=True).first).to_be_visible()
    settled(page)


def upload_data(page, *, name="browser-synthetic.csv", payload=SAMPLE_CSV):
    from playwright.sync_api import expect

    uploader = page.get_by_test_id("stMain").locator('input[type="file"]').first
    uploader.set_input_files({"name": name, "mimeType": "text/csv", "buffer": payload})
    expect(page.locator(".psy-dataset-strip")).to_contain_text(name)
    expect(
        page.get_by_role("textbox", name="请输入您的分析需求：", exact=True)
    ).to_be_visible()
    settled(page)


def run_descriptive(page):
    from playwright.sync_api import expect

    page.get_by_role("textbox", name="请输入您的分析需求：", exact=True).fill(
        "对 score 做描述统计"
    )
    page.get_by_role("button", name="🔍 开始分析", exact=True).click()
    expect(page.get_by_role("tab", name="📊 结果与 APA 表", exact=True)).to_be_visible()
    settled(page)


def workspace_panel(page):
    summary = (
        page.get_by_test_id("stSidebar")
        .locator("summary")
        .filter(has_text="📁 项目 · 工作区")
    )
    summary.wait_for(state="visible")
    if not summary.evaluate("el => el.parentElement.open"):
        summary.click()


def download_snapshot(page, *, compressed=False):
    from playwright.sync_api import expect

    workspace_panel(page)
    checkbox = page.get_by_role("checkbox", name="压缩项目快照（ZIP）", exact=True)
    if checkbox.is_checked() != compressed:
        page.get_by_test_id("stSidebar").get_by_text(
            "压缩项目快照（ZIP）", exact=True
        ).click()
    if compressed:
        expect(checkbox).to_be_checked()
    else:
        expect(checkbox).not_to_be_checked()
    page.get_by_role("button", name="📥 导出项目快照", exact=True).click()
    button = page.get_by_role("button", name="💾 下载快照文件", exact=True)
    expect(button).to_be_visible()
    with page.expect_download() as download:
        button.click()
    return download.value


def restore_snapshot(page, payload, *, name="restored-browser.json"):
    from playwright.sync_api import expect

    workspace_panel(page)
    page.get_by_test_id("stSidebar").locator(
        'input[type="file"]'
    ).first.set_input_files(
        {"name": name, "mimeType": "application/json", "buffer": payload}
    )
    button = page.get_by_role("button", name="导入为新项目", exact=True)
    expect(button).to_be_visible()
    button.click()
    expect(page.get_by_text("已将快照导入新项目", exact=False)).to_be_visible()
    settled(page)
