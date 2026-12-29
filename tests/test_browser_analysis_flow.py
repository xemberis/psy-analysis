"""真实 Chromium，临时源码副本、独立工作区、随机本机端口和合成文件。

设置 PSY_BROWSER_TEST=1 后单独执行本文件。无需预先启动应用。
也可直接运行 python scripts/browser_smoke.py，离线核验分析与工作区。
"""

from contextlib import contextmanager, suppress
import csv
from http.client import HTTPException
import io
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

import pytest

from tests.legacy_browser import settled


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("PSY_BROWSER_TEST") != "1", reason="需显式启用本机浏览器回归"),
]


@contextmanager
def isolated_server(tmp_path):
    """不连接现有实例，也不在原源码树触发启动时的缓存清理。"""
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "code"
    root.mkdir(parents=True)
    for package in ("src", "config"):
        for path in (repo / package).rglob("*.py"):
            target = root / path.relative_to(repo)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(repo / "app.py", root / "app.py")
    (root / ".streamlit").mkdir()
    shutil.copyfile(repo / ".streamlit" / "config.toml", root / ".streamlit" / "config.toml")
    (root / ".env.local").write_text("# Browser test, no model keys\n", encoding="utf-8")
    env = {name: value for name, value in os.environ.items() if name.upper() in {
        "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "LANG", "LC_ALL",
    }}
    env.update({
        "PSY_ANALYSIS_HOME": str(tmp_path / "workspace"),
        "PSY_ANALYSIS_ARCHIVE_DIR": str(tmp_path / "archive"),
        "PSY_ANALYSIS_LOG_DIR": str(tmp_path / "logs"),
        "LITERATURE_FEED_DATA_ROOT": str(tmp_path / "feed"),
        "MPLCONFIGDIR": str(tmp_path / "mpl"),
        "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PYTHONUTF8": "1",
        "TEMP": str(tmp_path), "TMP": str(tmp_path), "TMPDIR": str(tmp_path),
        "LOCALAPPDATA": str(tmp_path), "APPDATA": str(tmp_path), "PYTHONNOUSERSITE": "1",
        "NO_PROXY": "localhost,127.0.0.1", "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    # 在应用导入前拒绝远程 DNS、直连和外部配置文件，代理设置只能覆盖部分 HTTP 库。
    (root / "_offline.py").write_text("""
import sys
from pathlib import Path

def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"}:
        host = args[1][0] if event in {"socket.connect", "socket.sendto"} else args[0]
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise PermissionError("offline browser test")
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0])
        if path.name.lower().startswith(".env") and not path.resolve().is_relative_to(Path.cwd()):
            raise PermissionError("external environment file")

sys.addaudithook(offline)
from streamlit.web.cli import main
main()
""", encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (tmp_path / "streamlit.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([
            sys.executable, "_offline.py", "run", "app.py",
            "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true",
        ], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 35
            opener = build_opener(ProxyHandler({}))
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    pytest.fail("临时应用提前退出，请检查测试目录的 streamlit.log")
                try:
                    with opener.open(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, HTTPException):
                    time.sleep(0.2)
            else:
                pytest.fail("临时应用启动超时")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


@contextmanager
def analysis_page(tmp_path, width, height):
    playwright = pytest.importorskip("playwright.sync_api")
    with isolated_server(tmp_path) as url, playwright.sync_playwright() as api:
        browser = api.chromium.launch(
            executable_path=os.environ.get("PSY_TEST_CHROMIUM") or api.chromium.executable_path,
            headless=True, args=["--disable-background-networking", "--disable-component-update",
                                 "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                                 "--proxy-server=http://127.0.0.1:1"],
        )
        try:
            context = browser.new_context(viewport={"width": width, "height": height}, locale="zh-CN",
                                          reduced_motion="reduce", accept_downloads=True)
            context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/")
                          else route.abort())
            page = context.new_page()
            page.set_default_timeout(30000)
            page.goto(url)
            try:
                yield page
            except Exception:
                # 后面的测试组会轮换 pytest 临时目录。发布检查在自己的报告目录保留现场。
                proof = os.environ.get("PSY_LEGACY_PROOF")
                folder = Path(proof) / "analysis" / tmp_path.name if proof else tmp_path
                with suppress(OSError, playwright.Error):
                    folder.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=folder / "failure.png", animations="disabled")
                raise
        finally:
            browser.close()


def _button(page, label):
    return page.get_by_role("button", name=re.compile(re.escape(label)))


def _download(page, folder, label):
    with page.expect_download() as event:
        _button(page, label).click()
    saved = folder / event.value.suggested_filename
    event.value.save_as(saved)
    return saved


def _download_workbook(page, folder):
    from playwright.sync_api import expect

    # 结果摘要早于整页渲染完成。重绘时上一轮的控件可能仍在页面上。
    settled(page)
    tab = page.get_by_role("tab", name=re.compile("解读与导出"))
    if tab.get_attribute("aria-selected") != "true":
        tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")
    _button(page, "导出 Excel 工作簿").click()
    _button(page, "下载 Excel 工作簿").wait_for()
    settled(page)
    expect(tab).to_have_attribute("aria-selected", "true")
    return _download(page, folder, "下载 Excel 工作簿")


def _start(page):
    page.get_by_role("heading", name=re.compile("隐私声明"), level=1).wait_for()
    _button(page, "我已阅读并同意").click()
    page.get_by_role("heading", name="欢迎使用心理学研究工具", level=1).wait_for()
    assert page.locator("[data-testid=stToast]").count() == 0


@pytest.mark.parametrize("width,height", [(1366, 820), (360, 800)])
def test_keyboard_upload_preview_analyze_and_read_back_downloads(
    tmp_path, width, height
):
    import json
    from openpyxl import load_workbook

    with analysis_page(tmp_path, width, height) as page:

        def collect_bar_chart():
            page.get_by_role("tab", name=re.compile("论文图表")).click()
            panel = page.locator("summary").filter(has_text="加入论文图表集").first
            panel.wait_for()
            save = (
                page.locator('[data-testid="stButton"] button')
                .filter(has_text="加入论文图表集")
                .first
            )
            if not save.is_visible():
                panel.click()
            save.click()
            page.locator("summary").filter(has_text="已加入论文图表集").first.wait_for()

        _start(page)
        _button(page, "直接开始").click()
        page.locator(".psy-analysis-hero").wait_for()
        assert page.get_by_role("heading", level=1).all_text_contents() == ["数据分析"]
        link = page.get_by_role("link", name="跳至主要内容")
        link.focus()
        assert link.evaluate("el => getComputedStyle(el).outlineWidth") == "3px"
        page.keyboard.press("Enter")
        page.wait_for_function("document.activeElement.id === 'psy-main-content'")
        upload = page.locator('input[type="file"][accept*=".csv"]')
        dropzone = page.locator('[data-testid="stFileUploaderDropzone"]').filter(
            has=upload
        )
        assert "50MB" in dropzone.inner_text().replace(" ", "")
        input_file = "合成数据-" + "long-label-" * 8 + ".csv"
        upload.set_input_files(
            {
                "name": input_file,
                "mimeType": "text/csv",
                "buffer": b"group,score,other\nA,10,1\nA,13,2\nA,16,\nB,18,4\nB,15,5\nB,12,6\n",
            }
        )
        status = page.get_by_role("status", name="当前数据")
        status.wait_for()
        assert input_file in status.inner_text()
        assert status.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        page.get_by_role("textbox", name=re.compile("输入您的分析需求")).fill(
            "对 score 做描述统计"
        )
        _button(page, "预览缺失影响").click()
        page.get_by_text("预处理后保留", exact=True).first.wait_for()
        analyze = _button(page, "开始分析")
        assert analyze.bounding_box()["height"] >= 44
        analyze.focus()
        page.keyboard.press("Enter")
        page.get_by_role("tab", name=re.compile("解读与导出")).click()
        _button(page, "导出 Excel 工作簿").wait_for()
        assert (
            "核对结果"
            in page.locator(".psy-analysis-flow [aria-current=step]").inner_text()
        )
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert page.locator("[data-testid=stMain]").evaluate(
            "el => el.scrollWidth <= el.clientWidth + 1"
        )
        page.screenshot(path=tmp_path / f"analysis-{width}.png", animations="disabled")
        workbook = load_workbook(_download_workbook(page, tmp_path))
        record = list(workbook["分析记录"].values)
        assert list(record[1][-3:]) == [6, 1, 5]
        assert list(workbook["逐列缺失记录"].values)[1] == (3, "否", 1, 1, 0)
        assert list(workbook["列表删除汇总"].values)[1] == (2, 1, 1, 0, 0, 1, 0)
        snapshot = record[1][0]
        assert snapshot.startswith("snap_")
        _button(page, "导出报告 (HTML)").click()
        report = _download(page, tmp_path, "下载 HTML 报告").read_text(encoding="utf-8")
        assert snapshot in report and "预处理后保留：5 行" in report
        assert "1 行仅因计划未列出的数值列缺失" in report
        _button(page, "导出数据 (CSV)").click()
        raw_csv = _download(page, tmp_path, "下载汇总 CSV").read_text(
            encoding="utf-8-sig"
        )
        rows = list(csv.reader(io.StringIO(raw_csv)))
        assert rows[2][0] == snapshot and rows[2][-3:] == ["6", "1", "5"]
        assert ["3", "否", "1", "1", "0"] in rows
        if width > 1000:
            collect_bar_chart()
        page.get_by_text("选择导入列", exact=True).click()
        pick = page.get_by_role("combobox", name=re.compile("选择需要加载的列"))
        pick.fill("score")
        page.get_by_role("option", name="score", exact=True).click()
        pick.press("Escape")
        _button(page, "按列设置重新加载").click()
        page.get_by_text(re.compile("从原表 3 列中选取了 1 列")).wait_for()
        _button(page, "下载汇总 CSV").wait_for(state="hidden")
        analyze.click()
        page.get_by_role("tab", name=re.compile("解读与导出")).click()
        _button(page, "导出数据 (CSV)").click()
        updated = _download(page, tmp_path, "下载汇总 CSV").read_text(
            encoding="utf-8-sig"
        )
        new_rows = list(csv.reader(io.StringIO(updated)))
        assert new_rows[2][0] != snapshot and new_rows[2][-3:] == ["6", "0", "6"]
        assert "逐列缺失记录" not in updated
        if width > 1000:
            collect_bar_chart()
            sidebar = page.locator("[data-testid=stSidebar]")
            if not sidebar.get_by_text(re.compile("导入项目快照")).first.is_visible():
                sidebar.locator("summary").filter(has_text="项目 · 工作区").click()
            _button(page, "导出项目快照").click()
            saved = json.loads(
                _download(page, tmp_path, "下载快照文件").read_text(encoding="utf-8")
            )
            figures = saved["figure_collection"]
            assert [f["snapshot_id"] for f in figures] == [snapshot, new_rows[2][0]]
            assert [f["test_type"] for f in figures] == ["descriptive", "descriptive"]
            assert [json.loads(f["fig_json"])["data"][0]["y"][0] for f in figures] == [
                13.6,
                14.0,
            ]
            from src.utils.workspace_transfer import read_snapshot

            sidebar.get_by_text(re.compile("快照包含收藏图表")).first.click()
            _button(page, "下载快照文件").wait_for(state="hidden")
            sidebar.get_by_text("压缩项目快照（ZIP）", exact=True).click()
            _button(page, "导出项目快照").click()
            archive = _download(page, tmp_path, "下载快照文件")
            assert archive.suffix == ".zip"
            packed = read_snapshot(archive.read_bytes())
            assert "figure_collection" not in packed
            assert (
                packed["df_schema"] == saved["df_schema"]
                and packed["df_b64"] == saved["df_b64"]
            )
            sidebar.locator(
                'input[type="file"][accept*=".json"]'
            ).first.set_input_files(archive)
            _button(page, "导入为新项目").click()
            page.get_by_text(re.compile("已核对快照编号中的数据")).wait_for()
            _button(page, "导出已存汇总 CSV").click()
            assert (
                _download(page, tmp_path, "下载汇总 CSV").read_text(
                    encoding="utf-8-sig"
                )
                == updated
            )
        assert not page.locator("[data-testid=stException]").count()

def test_paper_methods_to_verified_draft_and_preview_downloads(tmp_path):
    from docx import Document
    expect = pytest.importorskip("playwright.sync_api").expect

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        sidebar = page.locator("[data-testid=stSidebar]")
        sidebar.get_by_text("📝 论文写作", exact=True).click()
        title = page.get_by_role("textbox", name="研究主题", exact=True)
        title.fill("合成问卷")
        page.get_by_role("textbox", name=re.compile("论文标题")).fill("合成报告")
        _button(page, "保存研究主题").click()
        page.get_by_text("研究主题已更新。", exact=True).wait_for()
        page.locator("summary").filter(has_text="从文件导入方法信息").click()
        area = page.locator("[data-testid=stMain]")
        area.locator('input[type="file"][accept*=".xlsx"]').first.set_input_files({
            "name": "methods.json", "mimeType": "application/json",
            "buffer": b'{"participants_n":73,"procedure":"Demo A < B & C","age_mean":20.5}',
        })
        confirm = _button(page, "确认导入方法信息")
        confirm.wait_for()
        count = page.get_by_role("spinbutton", name="被试人数")
        expect(count).to_have_value("0")
        confirm.click()
        expect(count).to_have_value("73")
        page.get_by_role("tab", name=re.compile("确认问题")).click()
        _button(page, "生成确认问题").click()
        response = page.get_by_role("textbox", name=re.compile("您的回答")).first
        response.fill("合成补充说明")
        response.press("Tab")
        _button(page, "保存回答").click()
        page.get_by_text(re.compile("已更新 1 条回答")).wait_for()
        page.get_by_role("tab", name=re.compile("生成论文")).click()
        _button(page, "生成完整论文初稿").click()
        page.get_by_text("论文初稿生成完毕。", exact=True).wait_for()
        page.get_by_role("tab", name=re.compile("预览与导出")).click()
        panel = page.get_by_role("tabpanel").filter(has_text="写作页初稿").last
        panel.get_by_text("📕 Word (.docx)", exact=True).click()
        _button(page, "导出论文").click()
        word = Document(_download(page, tmp_path, "下载论文初稿（.docx）"))
        text = "\n".join(p.text for p in word.paragraphs)
        assert "73名被试" in text and "合成补充说明" in text and "尚未导入分析结果" in text
        assert "显著关系" not in text and "已获得伦理审批" not in text
        panel.get_by_text("🌐 HTML (.html)", exact=True).click()
        _button(page, "导出论文").click()
        html = _download(page, tmp_path, "下载论文初稿（.html）").read_text(encoding="utf-8")
        assert "Demo A &lt; B &amp; C" in html and "合成补充说明" in html
        assert "<h2>2 方法</h2>" in html and "73名被试" in html
        page.set_viewport_size({"width": 360, "height": 800})
        assert area.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        assert not page.locator("[data-testid=stException]").count()


def test_first_visit_demo_reaches_wizard_with_the_actual_input_count(tmp_path):
    from docx import Document
    expect = pytest.importorskip("playwright.sync_api").expect

    with analysis_page(tmp_path, 1280, 800) as page:
        _start(page)
        _button(page, "5 分钟体验").click()
        _button(page, "加载演示数据并继续").click()
        page.get_by_text(re.compile("将保留 183 行")).wait_for()
        _button(page, "一键运行 t 检验").click()
        page.get_by_text(re.compile("演示完成")).first.wait_for()
        page.locator('[data-testid="stMarkdownContainer"] p:visible').filter(
            has_text="输入 200 行数据，预处理后保留 183 行"
        ).first.wait_for()
        main = page.locator("[data-testid=stMain]")
        assert "第7步" in main.inner_text()
        steps = page.get_by_role("list", name="论文助手步骤")
        assert "写入论文" in steps.locator('[aria-current="step"]').inner_text()
        assert steps.locator("li:visible").count() == 7
        assert _button(page, "回到选题漏斗").bounding_box()["height"] < 70
        page.set_viewport_size({"width": 360, "height": 800})
        page.wait_for_function("document.querySelector('.psy-wizard-steps li').offsetHeight === 0")
        assert steps.locator("li:visible").count() == 1
        assert main.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        page.set_viewport_size({"width": 1280, "height": 800})
        assert "SPSS 26.0" not in main.inner_text()
        assert "招募 183 名" not in main.inner_text()
        # 未安装图表渲染器也能走完整的 Word → ZIP 路径。
        page.get_by_text(re.compile("嵌入论文版图表")).first.click()
        page.get_by_text(re.compile("演示完成")).first.wait_for(state="hidden")
        # Streamlit 在重绘标签页时可能短暂同时保留两棵 DOM，等旧控件卸载后再点击。
        expect(_button(page, "生成 Word 初稿")).to_have_count(1, timeout=30000)
        _button(page, "生成 Word 初稿").click()
        _button(page, "下载 Word 文档").wait_for()
        word = _download(page, tmp_path, "下载 Word 文档")
        text = "\n".join(p.text for p in Document(word).paragraphs)
        assert "输入 200 行数据，预处理后保留 183 行" in text
        assert "独立样本t检验" in text and "Cohen's d" in text and "SPSS 26.0" not in text

        page.get_by_text(re.compile("配置并下载交付包")).first.click()
        checkbox = page.get_by_role("checkbox", name=re.compile("包含论文初稿"))
        checkbox.wait_for(state="attached")
        if not checkbox.is_checked():
            page.get_by_text(re.compile("包含论文初稿")).first.click()
        _button(page, "生成论文交付包 ZIP").click()
        _button(page, "下载论文交付包 ZIP").wait_for()
        with ZipFile(_download(page, tmp_path, "下载论文交付包 ZIP")) as package:
            docs = [name for name in package.namelist() if name.endswith(".docx")]
            assert len(docs) == 1 and package.read(docs[0]) == word.read_bytes()

        title = page.get_by_role("textbox", name="论文题目", exact=True)
        title.fill("新的测试题目")
        title.press("Enter")
        page.get_by_text(re.compile("请重新生成 Word 初稿")).wait_for()
        _button(page, "下载 Word 文档").wait_for(state="hidden")
        _button(page, "下载论文交付包 ZIP").wait_for(state="hidden")
        toggle = page.locator(".st-key-undergrad_mode_toggle").get_by_text(re.compile("一键全流程引导"))
        toggle.click()
        page.locator(".psy-analysis-hero").wait_for()
        toggle.click()
        page.locator('[data-testid="stMarkdownContainer"] p:visible').filter(
            has_text="输入 200 行数据，预处理后保留 183 行"
        ).first.wait_for()
        assert "写入论文" in steps.locator('[aria-current="step"]').inner_text()
        assert title.input_value() == "新的测试题目"
        expect(_button(page, "生成 Word 初稿")).to_have_count(1, timeout=30000)
        _button(page, "生成 Word 初稿").click()
        regenerated = _download(page, tmp_path, "下载 Word 文档")
        updated = "\n".join(p.text for p in Document(regenerated).paragraphs)
        assert "新的测试题目" in updated and "输入 200 行数据，预处理后保留 183 行" in updated
        assert not page.locator("[data-testid=stException]").count()


def test_rename_and_duplicate_project_then_switch_back_with_the_original_table(tmp_path):
    expect = pytest.importorskip("playwright.sync_api").expect
    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        _button(page, "t 检验数据").click()
        status = page.get_by_role("status", name="当前数据")
        status.get_by_text("sample_ttest.csv").wait_for()
        page.get_by_text(re.compile("当前使用模拟练习数据")).first.wait_for()
        sidebar = page.locator("[data-testid=stSidebar]")
        panel = sidebar.locator("summary").filter(has_text="项目 · 工作区")
        panel.click()
        sidebar.get_by_text("更名或另存副本", exact=True).click()
        sidebar.get_by_role("textbox", name="项目名称").fill("原始练习")
        sidebar.get_by_role("textbox", name="项目备注").fill("只用合成数据")
        _button(page, "保存名称和备注").click()
        sidebar.get_by_text("当前项目 · 原始练习", exact=True).wait_for()
        _button(page, "另存为独立副本").click()
        sidebar.get_by_text("当前项目 · 原始练习 (副本)", exact=True).wait_for()
        expect(page.get_by_test_id("stApp")).to_have_attribute(
            "data-test-script-state", "notRunning", timeout=30000
        )
        status.get_by_text("sample_ttest.csv").wait_for()
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "second.csv", "mimeType": "text/csv", "buffer": b"score\n1\n2\n3\n",
        })
        status.get_by_text("second.csv").wait_for()
        if not _button(page, "保存当前项目并切换").is_visible():
            panel.click()
        _button(page, "保存当前项目并切换").click()
        status.get_by_text("sample_ttest.csv").wait_for()
        sidebar.get_by_text("当前项目 · 原始练习", exact=True).wait_for()
        page.get_by_text(re.compile("当前使用模拟练习数据")).first.wait_for()
        assert not page.locator("[data-testid=stException]").count()


def test_read_only_archive_comparison_csv_does_not_replace_data(tmp_path, monkeypatch):
    import pandas as pd
    from src.analysis.runner import analysis_record_settings, run_analysis
    from src.parser.intent_resolver import AnalysisPlan
    from src.utils import archive_manager

    root = tmp_path / "archive"
    monkeypatch.setattr(archive_manager, "ARCHIVE_ROOT", root)
    frame = pd.DataFrame({"score": list(range(12)), "other": [1] * 11 + [None]})
    for strategy, name in (("listwise", "old.csv"), ("mean_imputation", "new.csv")):
        plan = AnalysisPlan("one_sample_ttest", dependent_vars=["score"], test_value=0,
                            confidence_level=.9, missing_strategy=strategy)
        output = run_analysis(frame, plan)
        archive_manager.archive_analysis(frame, output, "合成报告", analysis_record_settings(output), file_name=name)

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "current.csv", "mimeType": "text/csv", "buffer": b"a,b\n1,2\n3,4\n",
        })
        status = page.get_by_role("status", name="当前数据")
        status.get_by_text("current.csv").wait_for()
        sidebar = page.locator("[data-testid=stSidebar]")
        sidebar.locator("summary").filter(has_text="项目 · 工作区").click()
        sidebar.get_by_text("仅查看归档报告和设置", exact=True).click()
        combo = sidebar.get_by_role("combobox", name="选择两份档案对照设置")
        for name in ("old.csv", "new.csv"):
            combo.fill(name)
            page.get_by_role("option", name=re.compile(name)).first.click()
        file = _download(page, tmp_path, "下载设置对照 CSV")
        rows = list(csv.reader(io.StringIO(file.read_text(encoding="utf-8-sig"))))
        assert rows[0] == ["项目", "档案一", "档案二"]
        assert ["来源文件", "old.csv", "new.csv"] in rows
        assert ["预处理后保留行数", "11", "12"] in rows
        assert ["仅其他列缺失行数", "1", "未记录"] in rows
        assert ["检验阶段实际使用", "11 行", "12 行"] in rows
        assert "current.csv" in status.inner_text()
        assert not page.locator("[data-testid=stException]").count()


def test_import_snapshot_and_return_to_project_with_current_csv(tmp_path):
    import base64
    import json
    expect = pytest.importorskip("playwright.sync_api").expect

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        rows = [f"{i},{(i * 13) % 37}" for i in range(1, 36)] + ["36,"]
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "original.csv", "mimeType": "text/csv",
            "buffer": ("score,other\n" + "\n".join(rows)).encode(),
        })
        status = page.get_by_role("status", name="当前数据")
        status.get_by_text("original.csv").wait_for()
        request = page.get_by_role("textbox", name=re.compile("输入您的分析需求"))
        instruction = "分析 score 与 other 的 Pearson 相关"
        request.fill(instruction)
        _button(page, "开始分析").click()
        page.get_by_role("tab", name=re.compile("解读与导出")).click()
        _button(page, "导出数据 (CSV)").click()
        before = _download(page, tmp_path, "下载汇总 CSV").read_bytes()
        tables = before.decode("utf-8-sig")
        assert "逐对相关结果" in tables and "逐对样本量" in tables and "36,1,35" in tables
        request.fill("对 score 做描述统计")
        request.press("Tab")
        page.get_by_text(re.compile("分析需求已修改")).wait_for()
        _button(page, "恢复上次分析需求").click()
        page.get_by_text(re.compile("分析需求已修改")).wait_for(state="hidden")
        expect(request).to_have_value(instruction)
        sidebar = page.locator("[data-testid=stSidebar]")
        panel = sidebar.locator("summary").filter(has_text="项目 · 工作区")

        def open_workspace():
            if not sidebar.get_by_text(re.compile("导入项目快照")).first.is_visible():
                panel.click()
            sidebar.get_by_text(re.compile("导入项目快照")).first.wait_for()

        open_workspace()
        archive_search = sidebar.get_by_role("textbox", name="搜索档案")
        archive_search.fill("original.csv")
        archive_search.press("Enter")
        sidebar.get_by_text("仅查看归档报告和设置", exact=True).click()
        sidebar.get_by_text(re.compile("预览不会读取数据表")).wait_for()
        sidebar.get_by_role("button", name=re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")).first.click()
        report = _download(page, tmp_path, "下载此份归档报告").read_bytes()
        assert report == next((tmp_path / "archive").glob("*/report.md")).read_bytes()
        assert "original.csv" in status.inner_text()
        expect(request).to_have_value(instruction)
        page.get_by_role("tab", name=re.compile("解读与导出")).click()
        _button(page, "导出数据 (CSV)").click()
        assert _download(page, tmp_path, "下载汇总 CSV").read_bytes() == before
        snapshot = {
            "_schema": "v3.5", "file_name": "other.csv", "analysis_history": [], "inspector": {},
            "meta": {"source_type": "csv", "row_count": 4, "col_count": 1},
            "df_b64": base64.b64encode(b"score\n10\n12\n15\n17\n").decode(),
        }
        sidebar.locator('input[type="file"][accept*=".json"]').first.set_input_files({
            "name": "second.json", "mimeType": "application/json", "buffer": json.dumps(snapshot).encode(),
        })
        _button(page, "导入为新项目").click()
        status.get_by_text("other.csv").wait_for()
        assert "original.csv" not in status.inner_text()
        expect(request).to_have_value("")
        _button(page, "预览缺失影响").click()
        page.get_by_text("预处理后保留", exact=True).first.wait_for()
        assert "other.csv" in status.inner_text()
        assert _button(page, "导入为新项目").count() == 0
        open_workspace()
        _button(page, "保存当前项目并切换").click()
        status.get_by_text("original.csv").wait_for()
        assert "other.csv" not in status.inner_text()
        page.get_by_text(re.compile("已核对快照编号中的数据")).wait_for()
        expect(request).to_have_value(instruction)
        _button(page, "导出已存汇总 CSV").click()
        assert _download(page, tmp_path, "下载汇总 CSV").read_bytes() == before
        _button(page, "清空分析结果").click()
        _button(page, "导出已存汇总 CSV").wait_for(state="hidden")
        open_workspace()
        _button(page, "导出项目快照").click()
        cleared = json.loads(_download(page, tmp_path, "下载快照文件").read_text(encoding="utf-8"))
        assert "analysis_output" not in cleared and "plan" not in cleared
        assert len(cleared["analysis_history"]) == 1
        assert not page.locator("[data-testid=stException]").count()


def test_ttest_confidence_change_invalidates_previous_interval_and_download(tmp_path):
    from openpyxl import load_workbook
    expect = pytest.importorskip("playwright.sync_api").expect

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        rows = [f"{'A' if i < 5 else 'B'},{x}" for i, x in enumerate([0, 1, 5, 8, 9, 2, 3, 4, 5, 6])]
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "groups.csv", "mimeType": "text/csv",
            "buffer": ("group,score\n" + "\n".join(rows) + "\n,10\n").encode(),
        })
        page.get_by_role("status", name="当前数据").get_by_text("groups.csv").wait_for()
        settled(page)
        page.get_by_role("textbox", name=re.compile("输入您的分析需求")).fill(
            "对 score 进行独立样本t检验，分组变量为 group"
        )
        page.get_by_text("t 检验区间设置", exact=True).click()
        choice = page.locator(".st-key-ttest_confidence")
        snapshots = set()
        # A − B = 0.6，合并方差 9.4，df=8。工作簿保留底层精度。
        for level, critical in [("90%", 1.85954803752), ("99%", 3.35538733133)]:
            choice.get_by_text(level, exact=True).click()
            expect(choice.get_by_role("radio", name=level, exact=True)).to_be_checked()
            if level == "99%":
                page.get_by_text(re.compile("置信水平已修改")).wait_for()
            settled(page)
            _button(page, "开始分析").click()
            page.get_by_text(re.compile(f"均值差（A − B）的 {level} 置信区间")).wait_for()
            page.get_by_text(re.compile("进入检验 11 行，实际使用 10 行")).wait_for()
            book = load_workbook(_download_workbook(page, tmp_path))
            snapshot = book["分析记录"]["A2"].value
            assert snapshot.startswith("snap_") and snapshot not in snapshots
            snapshots.add(snapshot)
            table = list(book["t 检验结果"].values)
            margin = critical * (9.4 * (1 / 5 + 1 / 5)) ** 0.5
            assert table[1][table[0].index("均值差区间下限")] == pytest.approx(0.6 - margin, abs=1e-9)
            assert table[1][table[0].index("均值差区间上限")] == pytest.approx(0.6 + margin, abs=1e-9)
            assert table[1][table[0].index("置信水平")] == level
            assert tuple(list(book["检验样本记录"].values)[1][:4]) == (11, 1, 0, 10)
        assert not page.locator("[data-testid=stException]").count()


def test_keep_csv_ids_then_export_snapshot_and_restore_inference(tmp_path):
    import base64
    import json

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "sample.csv", "mimeType": "text/csv",
            "buffer": b"code,score\n001,1\n002,2\n0003,3\nNA,4\n,5\n",
        })
        status = page.get_by_role("status", name="当前数据")
        status.get_by_text("sample.csv").wait_for()
        request = page.get_by_role("textbox", name=re.compile("输入您的分析需求"))
        request.fill("对 score 做描述统计")
        _button(page, "开始分析").click()
        page.get_by_role("tab", name=re.compile("解读与导出")).click()
        _button(page, "导出 Excel 工作簿").wait_for()
        option = page.get_by_text("按文本保留编号等列", exact=True)
        option.click()
        select = page.locator('[data-testid="stMultiSelect"]').filter(
            has_text="选择按文本读取的列"
        ).get_by_role("combobox")
        select.fill("code")
        page.get_by_role("option", name="code", exact=True).click()
        select.press("Escape")
        _button(page, "按列设置重新加载").wait_for()
        _button(page, "导出 Excel 工作簿").wait_for()
        _button(page, "按列设置重新加载").click()
        marker = page.get_by_text("已按文本保留 · code", exact=True)
        marker.wait_for()
        _button(page, "导出 Excel 工作簿").wait_for(state="hidden")
        sidebar = page.locator("[data-testid=stSidebar]")
        if not sidebar.get_by_text(re.compile("导入项目快照")).first.is_visible():
            sidebar.locator("summary").filter(has_text="项目 · 工作区").click()
        _button(page, "导出项目快照").click()
        saved = json.loads(_download(page, tmp_path, "下载快照文件").read_text(encoding="utf-8"))
        rows = csv.reader(io.StringIO(base64.b64decode(saved["df_b64"]).decode("utf-8")))
        assert [r[0] for r in rows] == ["code", "001", "002", "0003", "NA", ""]
        assert saved["df_schema"]["text_columns"] == ["code"]
        assert saved["inspector"]["code"]["n_missing"] == 1
        option.click()
        _button(page, "按列设置重新加载").wait_for()
        assert marker.is_visible()
        _button(page, "按列设置重新加载").click()
        marker.wait_for(state="hidden")
        _button(page, "下载快照文件").wait_for(state="hidden")
        assert "sample.csv" in status.inner_text()
        page.locator('input[type="file"][accept*=".csv"]').set_input_files({
            "name": "names.csv", "mimeType": "text/csv",
            "buffer": "姓名,分数\n合成甲,5\n合成乙,6\n合成甲,8\n,2\n".encode("utf-8"),
        })
        status.get_by_text("names.csv").wait_for()
        _button(page, "一键脱敏").click()
        page.get_by_text(re.compile("已处理本会话当前表格的标识列")).wait_for()
        _button(page, "一键脱敏").wait_for(state="hidden")
        _button(page, "导出项目快照").click()
        masked = json.loads(_download(page, tmp_path, "下载快照文件").read_text(encoding="utf-8"))
        table = base64.b64decode(masked["df_b64"]).decode("utf-8")
        labels = [row[0] for row in csv.reader(io.StringIO(table))]
        assert labels[1] == labels[3] != labels[2] and labels[4] == ""
        assert "合成甲" not in table and "合成乙" not in table
        assert "合成甲" not in str(masked["inspector"]) and masked["inspector"]["姓名"]["n_missing"] == 1
        assert not page.locator("[data-testid=stException]").count()


def test_real_large_csv_column_selection_and_failed_replacement(tmp_path):
    # 使用生产阈值。第三列只为达到文件大小，始终不导入。
    path = tmp_path / "large.csv"
    with path.open("wb") as stream:
        stream.write(b"score,other,note\n")
        for i in range(2100):
            stream.write(f"{i},{i + 1},".encode("ascii") + b"x" * 10240 + b"\n")
    assert path.stat().st_size > 20 * 1024 * 1024

    with analysis_page(tmp_path, 1366, 820) as page:
        _start(page)
        _button(page, "直接开始").click()
        upload = page.locator('input[type="file"][accept*=".csv"]')
        upload.set_input_files(path)
        status = page.get_by_role("status", name="当前数据")
        selector = page.locator('[data-testid="stMultiSelect"]').filter(
            has_text="选择需要加载的列"
        ).get_by_role("combobox")

        def select_column(name):
            selector.fill(name)
            page.get_by_role("option", name=name, exact=True).click()
            selector.press("Escape")

        selector.wait_for()
        assert not status.count()
        select_column("score")
        _button(page, "加载所选列").click()
        page.get_by_text("重新选择导入列", exact=True).wait_for()
        assert status.locator("dd").all_text_contents()[:2] == ["2,100", "1"]
        page.get_by_text("重新选择导入列", exact=True).click()
        page.get_by_text(re.compile("导入列没有变化")).wait_for()
        select_column("other")
        _button(page, "加载所选列").click()
        status.locator("dd").nth(1).filter(has_text=re.compile("^2$")).wait_for()
        upload.set_input_files({
            "name": "invalid.csv", "mimeType": "text/csv",
            "buffer": b"id,text\n" + b"1,ok\n" * 15000 + b"2,sensitive\x00answer\n",
        })
        page.get_by_text(re.compile("含空字节")).first.wait_for()
        assert "sensitive" not in page.locator('[data-testid="stMain"]').inner_text()
        assert "large.csv" in status.inner_text()
        assert status.locator("dd").all_text_contents()[:2] == ["2,100", "2"]
        assert not page.locator("[data-testid=stException]").count()
