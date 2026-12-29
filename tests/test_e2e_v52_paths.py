"""Legacy browser contracts for navigation, privacy, exports and recovery.

Every browser starts from an isolated project. UI assertions wait for actual
Streamlit state and exported files are read back, without fixed delays.
"""

import io
import json
import zipfile

import pandas as pd
import pytest
from playwright.sync_api import expect

pytest.register_assert_rewrite("tests.legacy_browser")

from tests.legacy_browser import (
    download_snapshot,
    enter_app,
    navigate,
    restore_snapshot,
    run_descriptive,
    settled,
    upload_data,
)

pytest_plugins = ["tests.legacy_browser"]
pytestmark = [pytest.mark.playwright, pytest.mark.e2e]


def _playwright_available():
    """Only an unavailable Playwright import means this environment lacks it."""
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.fixture
def page(legacy_page):
    return legacy_page


class TestV52PageLoading:
    def test_homepage_no_exception(self, page, app_url):
        enter_app(page, app_url)
        expect(page.get_by_role("heading", name="数据分析", exact=True)).to_be_visible()
        settled(page)

    def test_privacy_disclaimer_visible(self, page, app_url):
        enter_app(page, app_url)
        expect(page.get_by_test_id("stSidebar")).to_contain_text("不具备临床诊断功能")

    def test_no_streamlit_error_text(self, page, app_url):
        enter_app(page, app_url)
        expect(page.locator("body")).not_to_contain_text(
            "Traceback (most recent call last)"
        )


class TestV52NextStepRecommendation:
    def test_recommendation_cards_visible(self, page, app_url):
        enter_app(page, app_url)
        expect(page.locator(".psy-next-step")).to_contain_text("下一步")
        expect(
            page.get_by_test_id("stMain").locator('input[type="file"]').first
        ).to_be_attached()


class TestV52PrivacyPrecheck:
    def test_export_page_has_precheck(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        run_descriptive(page)
        navigate(page, "📦 交付包导出", "📦 研究交付包导出中心")
        expect(
            page.get_by_role("status").filter(has_text="隐私预检通过，未发现高风险敏感信息。")
        ).to_be_visible()

    def test_sensitive_info_warning(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        run_descriptive(page)
        snapshot = download_snapshot(page)
        data = json.loads(snapshot.path().read_bytes())
        token = "sk-" + "SYNTHETIC00000000000000000000000000"
        data["analysis_output"].setdefault("warnings", []).append(token)
        restore_snapshot(page, json.dumps(data).encode("utf-8"))
        navigate(page, "📦 交付包导出", "📦 研究交付包导出中心")
        expect(page.get_by_text("正式交付已阻止", exact=False)).to_be_visible()
        expect(page.locator("body")).not_to_contain_text(token)
        expect(
            page.get_by_role("button", name="📥 生成标准版交付包", exact=True)
        ).to_have_count(0)


class TestV52ExportButtons:
    def test_word_export_button_present(self, page, app_url):
        from docx import Document

        enter_app(page, app_url)
        navigate(page, "🧪 实验设计", "🧪 实验设计")
        page.get_by_role(
            "textbox", name="请输入您想研究的方向或论题：", exact=True
        ).fill("合成情绪实验：情绪状态对反应时的影响")
        page.get_by_label("目标人群", exact=True).fill("合成大学生样本")
        page.locator("summary").filter(has_text="⚙ 高级选项").click()
        page.get_by_label("指定样本量（0=自动计算）", exact=True).fill("24")
        page.get_by_role("button", name="🔬 设计实验", exact=True).click()
        report_tab = page.get_by_role("tab", name="📄 完整报告", exact=True)
        expect(report_tab).to_be_visible()
        report_tab.click()
        page.get_by_role("button", name="📄 生成实验程序文档", exact=True).click()
        button = page.get_by_role(
            "button", name="⬇ 下载实验程序文档（Word）", exact=True
        )
        expect(button).to_be_visible()
        with page.expect_download() as event:
            button.click()
        download = event.value
        assert download.suggested_filename.endswith(".docx")
        document = Document(io.BytesIO(download.path().read_bytes()))
        content = "\n".join(p.text for p in document.paragraphs)
        assert "伦理与保密" in content and "补充说明" in content and "情绪" in content
        settled(page)

    def test_zip_export_button_present(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        run_descriptive(page)
        snapshot = download_snapshot(page, compressed=True)
        assert snapshot.suggested_filename.endswith(".zip")
        with zipfile.ZipFile(io.BytesIO(snapshot.path().read_bytes())) as archive:
            assert {"workspace.json", "manifest.json"} <= set(archive.namelist())
            from hashlib import sha256

            workspace = archive.read("workspace.json")
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["bytes"] == len(workspace)
            assert manifest["sha256"] == sha256(workspace).hexdigest()
            data = json.loads(workspace)
            assert data["file_name"] == "browser-synthetic.csv"
            assert data["analysis_output"]["test_type"] == "descriptive"


class TestV52CacheManagement:
    def test_sidebar_cache_button(self, page, app_url):
        enter_app(page, app_url)
        page.get_by_test_id("stSidebar").locator("summary").filter(
            has_text="🧹 缓存清理"
        ).click()
        expect(
            page.get_by_test_id("stSidebar").get_by_role(
                "button", name="🗑️ 一键清理所有缓存", exact=True
            )
        ).to_be_visible()
        expect(page.get_by_test_id("stSidebar")).to_contain_text("MB")


def _zip_exporter_importable() -> bool:
    """s1004-33：真环境判据——importlib.util.find_spec 失败才 skip。

    旧判据「src/output/zip_exporter.py 文件在不在」不是环境判据：模块被改名/删除
    这类回归会被吞成静默 skip（6784 遗留）。find_spec 检验「模块可否导入」，
    与用例体内 `from src.output.zip_exporter import …` 的真实依赖同源。
    """
    import importlib.util

    return importlib.util.find_spec("src.output.zip_exporter") is not None


class TestV52ZipStructure:
    """ZIP 导出结构验证（离线验证，不需要真实 Streamlit）。"""

    @pytest.mark.skipif(
        not _zip_exporter_importable(),
        reason="src.output.zip_exporter import failed (environment, s1004-33)",
    )
    def test_zip_contains_tables_directory(self, tmp_path):
        """验证导出 ZIP 包含 tables/ 目录。"""
        from src.output.zip_exporter import build_deliverable_zip
        from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
        from src.paper_writer.research_deliverable import ResearchDeliverableBundle

        paper = PaperDraftBundle(
            title="测试论文",
            sections={
                "result": PaperSection(
                    name="结果", markdown="r = .42, p < .001", source="test"
                )
            },
            source="test",
        )
        bundle = ResearchDeliverableBundle(
            project_id="test_zip",
            title="测试项目",
            paper_bundle=paper,
            analysis_cards=[
                {
                    "method": "pearson_correlation",
                    "apa_text": "r = .42, p < .001",
                    "variables": ["x", "y"],
                    # s1114：generate_tables_from_card 的输入契约要原始 df（v5.x 起从 matrix 直传演进为 df 重算），
                    # 旧形状只传 matrix 时静默 0 表——补 df 使 tables/ 导出链恢复被测语义。
                    "df": pd.DataFrame(
                        {"x": range(100), "y": [i * 0.42 for i in range(100)]}
                    ),
                    "correlation_matrix": [[1.0, 0.42], [0.42, 1.0]],
                    "p_matrix": [[0.0, 0.001], [0.001, 0.0]],
                    "n": 100,
                }
            ],
        )
        zip_bytes = build_deliverable_zip(bundle, mode="standard")

        zip_path = tmp_path / "test.zip"
        zip_path.write_bytes(zip_bytes)

        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            # 验证 tables/ 目录存在
            table_files = [n for n in names if n.startswith("tables/")]
            assert len(table_files) > 0, (
                f"ZIP should contain tables/ directory, got: {names}"
            )
            # 验证 manifest（s1114：v5.x 起 manifest 从 list 演进为带元信息头的 dict——
            # project_id/title/mode/created_at/file_count/files/pdf_status，files 为条目表）
            assert "manifest.json" in names
            manifest = json.loads(zf.read("manifest.json"))
            assert isinstance(manifest, dict)
            assert {"project_id", "files"} <= set(manifest)

    @pytest.mark.skipif(
        not _zip_exporter_importable(),
        reason="src.output.zip_exporter import failed (environment, s1004-33)",
    )
    def test_zip_tables_have_csv_and_md(self, tmp_path):
        """验证 tables/ 中有 CSV 和 MD 格式。"""
        from src.output.zip_exporter import build_deliverable_zip
        from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
        from src.paper_writer.research_deliverable import ResearchDeliverableBundle

        paper = PaperDraftBundle(
            title="测试",
            sections={"r": PaperSection(name="结果", markdown="t=2.5", source="t")},
            source="test",
        )
        bundle = ResearchDeliverableBundle(
            project_id="t2",
            title="测试",
            paper_bundle=paper,
            analysis_cards=[
                {
                    "method": "descriptive",
                    "apa_text": "M=3.5, SD=1.2",
                    "stats": {"mean": 3.5, "std": 1.2, "n": 50, "min": 1, "max": 5},
                    # s1114：同上，descriptive 分支的契约是 df+variables（descriptive_stats_table 输入）。
                    "df": pd.DataFrame({"score": [3.5] * 50}),
                    "variables": ["score"],
                }
            ],
        )
        zip_bytes = build_deliverable_zip(bundle, mode="standard")
        zip_path = tmp_path / "test2.zip"
        zip_path.write_bytes(zip_bytes)

        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            csv_files = [
                n for n in names if n.endswith(".csv") and "table" in n.lower()
            ]
            md_files = [n for n in names if n.endswith(".md") and "table" in n.lower()]
            assert len(csv_files) > 0, f"No CSV table files found in: {names}"
            assert len(md_files) > 0, f"No MD table files found in: {names}"


# ---------------------------------------------------------------------------
# 7. 一致性检查 v3 覆盖
# ---------------------------------------------------------------------------


class TestV52ConsistencyV3:
    """一致性检查 v3 覆盖。"""

    def test_consistency_includes_table_checks(self):
        """验证一致性检查包含表格/隐私相关检查项。"""
        from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
        from src.paper_writer.research_deliverable import ResearchDeliverableBundle
        from src.utils.professional_consistency import check_consistency

        paper = PaperDraftBundle(
            title="测试",
            sections={"r": PaperSection(name="结果", markdown="如表1所示", source="t")},
            source="test",
        )
        bundle = ResearchDeliverableBundle(
            project_id="t3",
            title="测试",
            paper_bundle=paper,
            analysis_cards=[{"method": "pearson_correlation", "apa_text": "r=.5"}],
        )
        issues = check_consistency(bundle)
        check_ids = [i.check_id for i in issues]
        # 应该能找到表格或隐私相关检查
        assert any("table" in cid or "privacy" in cid for cid in check_ids), (
            f"Expected table/privacy check_id in: {check_ids}"
        )
