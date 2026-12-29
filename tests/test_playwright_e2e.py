"""Real legacy browser paths with isolated storage and observable completion."""

import json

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
    workspace_panel,
)

pytest_plugins = ["tests.legacy_browser"]
pytestmark = pytest.mark.e2e


@pytest.fixture
def page(legacy_page):
    return legacy_page


class TestPrivacyAndUpload:
    def test_privacy_modal_dismissible(self, page, app_url, legacy_server):
        legacy_server.preferences(first_visit=True)
        enter_app(page, app_url)
        expect(
            page.get_by_role("heading", name="🔒 隐私声明", exact=True)
        ).to_have_count(0)
        prefs = json.loads(
            (legacy_server.folder / "home" / "user_prefs.json").read_text(
                encoding="utf-8"
            )
        )
        assert prefs["privacy_accepted"] is True
        expect(
            page.get_by_test_id("stSidebar").get_by_text("按阶段进入", exact=True)
        ).to_be_visible()

    def test_upload_csv_and_see_column_selector(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        expect(
            page.get_by_role("textbox", name="请输入您的分析需求：", exact=True)
        ).to_be_visible()
        expect(
            page.get_by_role("tab", name="🧭 可视化建模 (JASP / jamovi)", exact=True)
        ).to_be_visible()

    def test_sidebar_navigation(self, page, app_url):
        enter_app(page, app_url)
        navigate(page, "📋 问卷设计", "📋 问卷设计工具")
        navigate(page, "📈 数据分析", "数据分析")
        expect(
            page.get_by_test_id("stMain").locator('input[type="file"]').first
        ).to_be_attached()


class TestQuestionnaireLLM:
    def test_questionnaire_mode_accessible(self, page, app_url):
        enter_app(page, app_url)
        navigate(page, "📋 问卷设计", "📋 问卷设计工具")
        expect(
            page.get_by_role("button", name="🔍 开始设计", exact=True)
        ).to_be_visible()

    def test_text_area_visible_in_questionnaire(self, page, app_url):
        enter_app(page, app_url)
        navigate(page, "📋 问卷设计", "📋 问卷设计工具")
        field = page.get_by_role(
            "textbox", name="请输入您想测量的心理学构念或研究问题：", exact=True
        )
        field.fill("合成问卷：大学生的学习满意度")
        expect(field).to_have_value("合成问卷：大学生的学习满意度")
        expect(page.get_by_label("⭐ 高质量模式", exact=True)).not_to_be_checked()
        # No paid model request is required to verify the input and launch control.
        expect(
            page.get_by_role("button", name="🔍 开始设计", exact=True)
        ).to_be_enabled()


class TestWorkspaceSaveLoad:
    def test_workspace_save_button_exists(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        run_descriptive(page)
        download = download_snapshot(page)
        assert download.suggested_filename.endswith(".json")
        snapshot = json.loads(download.path().read_bytes())
        assert snapshot["file_name"] == "browser-synthetic.csv"
        assert snapshot["analysis_output"]["test_type"] == "descriptive"
        assert snapshot["meta"]["row_count"] == 6

    def test_workspace_load_button_exists(self, page, app_url):
        enter_app(page, app_url)
        workspace_panel(page)
        expect(
            page.get_by_test_id("stSidebar").get_by_text("📤 导入项目快照", exact=True)
        ).to_be_visible()
        expect(
            page.get_by_test_id("stSidebar").locator('input[type="file"]').first
        ).to_be_attached()

    def test_full_save_load_cycle(self, page, app_url):
        enter_app(page, app_url)
        upload_data(page)
        run_descriptive(page)
        download = download_snapshot(page)
        snapshot_bytes = download.path().read_bytes()
        snapshot = json.loads(snapshot_bytes)
        assert snapshot["analysis_output"]["test_type"] == "descriptive"
        assert snapshot["analysis_history"]
        enter_app(page, app_url)
        expect(page.locator(".psy-dataset-strip")).to_have_count(0)
        restore_snapshot(page, snapshot_bytes)
        expect(page.locator(".psy-dataset-strip")).to_contain_text(
            "browser-synthetic.csv"
        )
        expect(page.get_by_text("这些汇总表来自项目快照", exact=False)).to_be_visible()
        settled(page)


class TestStreamlitHealth:
    def test_health_endpoint(self, page, app_url):
        response = page.request.get(app_url + "/_stcore/health")
        assert response.status == 200 and response.text() == "ok"

    def test_main_page_loads(self, page, app_url):
        enter_app(page, app_url)
        expect(page).to_have_title("心理学研究工具")
        expect(page.get_by_role("heading", name="数据分析", exact=True)).to_be_visible()

    def test_no_critical_error(self, page, app_url):
        enter_app(page, app_url)
        settled(page)
        expect(page.locator("body")).not_to_contain_text(
            "Traceback (most recent call last)"
        )
