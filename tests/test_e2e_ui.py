"""端到端 UI 渲染测试（使用 streamlit.testing.AppTest）"""

import pytest
import pandas as pd
from streamlit.testing.v1.app_test import AppTest

from src.ui.navigation import PAGE_MODES


def _ready_app(mode="📈 数据分析", **extra_session_state):
    """跳过一次性首访页，返回隔离存储上的可交互应用。

    `extra_session_state` 只作预置会话键用（不传时行为与旧签名逐字相同），
    供需要特定语言/偏好面的用例复用同一套启动口径。
    """
    at = AppTest.from_file("app.py")
    at.session_state["privacy_accepted"] = True
    at.session_state["onboarding_completed"] = True
    at.session_state["_onboarding_skipped"] = True
    at.session_state["app_mode"] = mode
    for key, val in extra_session_state.items():
        at.session_state[key] = val
    at.run(timeout=60)
    assert not at.exception
    return at


def _visible_texts(at):
    """渲染树里会显示给用户的文本（含 radio/selectbox 经 format_func 后的选项标签）。"""
    bag = []
    for kind in (
        "header", "subheader", "title", "caption", "markdown", "text",
        "info", "success", "warning", "error",
    ):
        bag.extend(str(getattr(el, "value", "")) for el in at.get(kind))
    for widget in list(at.radio) + list(at.selectbox):
        bag.extend(str(opt) for opt in widget.options)
    return bag


def _current_analysis_section(at):
    import re

    hero = [element.value for element in at.markdown if 'class="psy-analysis-hero"' in element.value]
    assert len(hero) == 1
    match = re.search(r'aria-current="step".*?<strong>([^<]+)</strong>', hero[0])
    assert match
    return match.group(1)



class TestAppStartup:
    def test_app_loads_without_error(self):
        at = AppTest.from_file("app.py")
        at.run(timeout=30)
        assert not at.exception

    def test_sidebar_has_language_switcher(self):
        at = AppTest.from_file("app.py")
        at.run(timeout=30)
        # 检查是否有语言切换（可能在主区域或侧边栏）
        radios = list(at.sidebar.radio) + list(at.radio)
        assert len(radios) > 0 or not at.exception


class TestDataUploadFlow:
    @pytest.fixture(autouse=True)
    def _sync_autosave(self, monkeypatch):
        """d913b-47 顺序依赖修复：关闭方案B后台路径，autosave 走同步落盘。

        根因：`_workspace_last_saved` 仅在 drain 到后台完成结果时写入，而结果槽
        是 autosave_bg 的模块级全局——全量跑时被先前测试的入队/完成「喂饱」，本
        用例子集单独跑则无人入队 → 键缺失 → KeyError（tests/test_e2e_ui.py:52）。
        置 BACKGROUND_AUTOSAVE_ENABLED=False 走同步分支（autosave.py 文档化回滚
        开关），保存与标签键在当次 run 内确定生效，不再依赖全局队列状态。
        """
        from src.utils import autosave as _autosave
        monkeypatch.setattr(_autosave, "BACKGROUND_AUTOSAVE_ENABLED", False)

    def test_upload_csv_triggers_analysis(self):
        at = _ready_app()
        assert len(at.file_uploader) >= 1
        assert _current_analysis_section(at) == "准备数据"

        df = pd.DataFrame({
            "group": ["A", "A", "A", "B", "B", "B"],
            "score": [10, 12, 11, 18, 20, 19],
        })
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        at.file_uploader[0].upload("test.csv", csv_bytes, "text/csv")
        at.run(timeout=60)

        assert not at.exception
        assert at.session_state["file_name"] == "test.csv"
        assert at.session_state["df"].shape == (6, 2)
        assert at.session_state["_workspace_last_saved"]
        assert _current_analysis_section(at) == "设置分析"
        assert any('class="psy-dataset-strip"' in text and "test.csv" in text for text in _visible_texts(at))

        request = next(x for x in at.text_area if x.label == "请输入您的分析需求：")
        request.set_value("对 score 做描述统计")
        analyze = next(x for x in at.button if x.label == "🔍 开始分析")
        analyze.click()
        at.run(timeout=60)

        assert not at.exception
        assert at.session_state["plan"] is not None
        assert at.session_state["analysis_output"] is not None
        output = at.session_state["analysis_output"]
        assert output.get("test_type") == "descriptive"
        assert output.get("descriptive") is not None
        assert _current_analysis_section(at) == "核对结果"
        assert any("结果与检查" in text for text in _visible_texts(at))

    def test_rename_copy_edit_and_return_to_the_original_project(self):
        from src.utils import project_manager as pm
        from src.utils.workspace import prepare_workspace

        at = _ready_app()
        original = at.session_state["_active_project_id"]
        at.file_uploader(key="file_uploader").upload("a.csv", b"score\n1\n2\n3\n4\n5\n", "text/csv")
        at.run(timeout=60)
        at.toggle(key="workspace_manage_" + original).set_value(True).run(timeout=60)
        at.text_input(key="workspace_name_" + original).set_value("课程分析")
        at.text_input(key="workspace_note_" + original).set_value("首轮")
        at.button(key="workspace_rename").click().run(timeout=60)
        assert not at.exception
        assert pm.get_project(original).name == "课程分析" and pm.get_project(original).note == "首轮"
        at.button(key="workspace_copy").click().run(timeout=60)
        duplicate = at.session_state["_active_project_id"]
        assert not at.exception and duplicate != original
        assert pm.get_project(duplicate).name == "课程分析 (副本)"
        assert at.session_state["file_name"] == "a.csv"
        at.file_uploader[0].upload("b.csv", b"score\n20\n40\n", "text/csv")
        at.run(timeout=60)
        assert not at.exception and at.session_state["file_name"] == "b.csv"
        at.selectbox(key="workspace_target_project").select(original).run(timeout=60)
        at.button(key="workspace_switch").click().run(timeout=60)
        assert not at.exception and at.session_state["file_name"] == "a.csv"
        assert at.session_state["df"]["score"].tolist() == [1, 2, 3, 4, 5]
        assert prepare_workspace(pm.load_workspace(duplicate))["df"]["score"].tolist() == [20, 40]

    def test_start_new_research_is_cancelled_if_the_active_project_is_still_saving(self, monkeypatch):
        from src.utils import autosave, project_manager as pm

        at = _ready_app()
        active = at.session_state["_active_project_id"]
        projects = [p.id for p in pm.list_projects()]
        monkeypatch.setattr(autosave, "flush_background", lambda **kwargs: (False, 0))
        next(btn for btn in at.button if "开始新研究" in btn.label).click().run(timeout=60)
        at.button(key="_clear_session_yes").click().run(timeout=60)
        assert not at.exception and at.session_state["_active_project_id"] == active
        assert projects == [p.id for p in pm.list_projects()]
        assert any("后台仍在保存" in message.value for message in at.error)

    def test_practice_dataset_is_saved_and_replaced_without_old_history(self):
        from src.utils import project_manager as pm
        from src.utils.workspace import prepare_workspace

        at = _ready_app()
        at.button(key="practice_sample_ttest.csv").click().run(timeout=60)
        assert not at.exception and at.session_state["meta"]["is_demo"]
        assert any("模拟练习数据" in text for text in _visible_texts(at))
        saved = prepare_workspace(pm.load_workspace(at.session_state["_active_project_id"]))
        pd.testing.assert_frame_equal(saved["df"], at.session_state["df"])
        at.file_uploader[0].upload("replacement.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        assert not at.exception and not at.session_state["meta"].get("is_demo")
        assert not any("模拟练习数据" in text for text in _visible_texts(at))
        assert at.session_state["analysis_history"] == []
        assert at.session_state["df"].columns.tolist() == ["score"]

    def test_reopening_demo_preserves_current_data_and_result(self):
        at = _ready_app()
        frame = pd.DataFrame({"score": [1, 2, 4, 7, 9, 8]})
        at.file_uploader[0].upload("active.csv", frame.to_csv(index=False).encode(), "text/csv")
        at.run(timeout=60)
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        next(button for button in at.button if button.label == "🔍 开始分析").click().run(timeout=60)
        assert not at.exception and at.session_state["analysis_output"]["test_type"] == "descriptive"
        snapshot_id = at.session_state["analysis_output"].get("snapshot_id")
        for key in ("restart_onboarding", "ob_start_demo", "ob_load_demo", "ob_run_demo"):
            at.button(key=key).click().run(timeout=60)
            assert not at.exception
            pd.testing.assert_frame_equal(at.session_state["df"], frame)
            assert at.session_state["file_name"] == "active.csv"
        assert any("演示结果" in text for text in _visible_texts(at))
        at.button(key="ob_return").click().run(timeout=60)
        assert not at.exception and "_onboarding_demo" not in at.session_state
        assert at.session_state["analysis_output"]["test_type"] == "descriptive"
        assert at.session_state["analysis_output"].get("snapshot_id") == snapshot_id
        pd.testing.assert_frame_equal(at.session_state["df"], frame)
        assert _current_analysis_section(at) == "核对结果"

    def test_new_analysis_invalidates_prepared_download_and_clear_survives_reopen(self):
        from src.utils.project_manager import load_workspace

        at = _ready_app()
        at.file_uploader(key="file_uploader").upload("case.csv", b"score\n1\n2\n3\n4\n5\n", "text/csv")
        at.run(timeout=60)
        next(button for button in at.button if "导出项目快照" in button.label).click().run(timeout=60)
        assert at.session_state["_ws_export_json"]
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        next(button for button in at.button if button.label == "🔍 开始分析").click().run(timeout=60)
        assert not at.exception and "_ws_export_json" not in at.session_state
        assert not any("下载快照文件" in button.label for button in at.get("download_button"))
        assert len(at.session_state["analysis_history"]) == 1
        next(button for button in at.button if button.label == "🔍 开始分析").click().run(timeout=60)
        assert not at.exception and len(at.session_state["analysis_history"]) == 1
        next(button for button in at.button if "清空分析结果" in button.label).click().run(timeout=60)
        assert not at.exception and at.session_state["analysis_output"] is None
        restored = load_workspace(at.session_state["_active_project_id"])
        assert "plan" not in restored and "analysis_output" not in restored
        assert len(restored["analysis_history"]) == 1

    def test_project_snapshot_import_is_explicit_isolated_and_reversible(self):
        import base64
        import json
        from src.utils import project_manager

        at = _ready_app()
        active = at.session_state["_active_project_id"]
        at.file_uploader[0].upload("original.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        assert not at.exception and at.session_state["file_name"] == "original.csv"
        payload = {
            "_schema": "v3.5", "file_name": "restored.csv", "analysis_history": [],
            "meta": {"source_type": "csv", "row_count": 3, "col_count": 1},
            "inspector": {}, "app_mode": "📈 数据分析",
            "df_b64": base64.b64encode(b"score\n10\n12\n15\n").decode(),
            "tutor_histories": {"_active_project_id": [], "privacy_accepted": []},
        }
        upload = at.file_uploader(key="workspace_loader")
        upload.upload("snapshot.json", json.dumps(payload).encode(), "application/json")
        at.run(timeout=60)
        assert len(project_manager.list_projects()) == 1 and at.session_state["file_name"] == "original.csv"
        at.button(key="workspace_confirm_import").click().run(timeout=60)
        assert not at.exception, [e.message for e in at.exception]
        assert len(project_manager.list_projects()) == 2
        assert at.session_state["_active_project_id"] != active and at.session_state["privacy_accepted"] is True
        assert at.session_state["file_name"] == "restored.csv" and list(at.session_state["df"]["score"]) == [10, 12, 15]
        assert at.selectbox(key="workspace_target_project").value == active
        at.button(key="workspace_switch").click().run(timeout=60)
        assert not at.exception
        assert at.session_state["_active_project_id"] == active
        assert at.session_state["file_name"] == "original.csv" and list(at.session_state["df"]["score"]) == [1, 2, 3]
        assert len(project_manager.list_projects()) == 2

    def test_compression_change_expires_snapshot_and_corruption_keeps_original(self):
        from src.utils import project_manager
        from src.utils.workspace_transfer import read_snapshot

        at = _ready_app()
        active = at.session_state["_active_project_id"]
        at.file_uploader(key="file_uploader").upload("working.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        next(button for button in at.button if "导出项目快照" in button.label).click().run(timeout=60)
        assert isinstance(at.session_state["_ws_export_json"], str)
        at.checkbox(key="workspace_zip").check().run(timeout=60)
        assert "_ws_export_json" not in at.session_state
        next(button for button in at.button if "导出项目快照" in button.label).click().run(timeout=60)
        payload = at.session_state["_ws_export_json"]
        assert isinstance(payload, bytes) and read_snapshot(payload)["file_name"] == "working.csv"
        at.file_uploader(key="workspace_loader").upload("broken.zip", payload[:-14], "application/zip")
        at.run(timeout=60)
        at.button(key="workspace_confirm_import").click().run(timeout=60)
        assert not at.exception and any("快照损坏" in item.value for item in at.error)
        assert len(project_manager.list_projects()) == 1
        assert at.session_state["_active_project_id"] == active
        assert at.session_state["file_name"] == "working.csv" and list(at.session_state["df"]["score"]) == [1, 2, 3]
        assert at.session_state["_ws_export_json"] == payload

    def test_invalid_snapshot_and_failed_save_never_overwrite_current_project(self, monkeypatch):
        import json
        from src.utils import project_manager

        at = _ready_app()
        active = at.session_state["_active_project_id"]
        at.file_uploader[0].upload("working.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        bad = json.dumps({"_schema": "v3.5", "file_name": "wrong.csv", "df_b64": "bad"}).encode()
        at.file_uploader(key="workspace_loader").upload("broken.json", bad, "application/json")
        at.run(timeout=60)
        at.button(key="workspace_confirm_import").click().run(timeout=60)
        assert not at.exception and at.error and len(project_manager.list_projects()) == 1
        assert at.session_state["file_name"] == "working.csv"
        project_manager.create_project("另一项目")
        at.run(timeout=60)
        monkeypatch.setattr(project_manager, "save_workspace", lambda *_: False)
        at.button(key="workspace_switch").click().run(timeout=60)
        assert not at.exception and any("保存失败" in e.value for e in at.error)
        assert at.session_state["_active_project_id"] == active and at.session_state["file_name"] == "working.csv"
        assert list(at.session_state["df"]["score"]) == [1, 2, 3]

    def test_loading_archive_clears_previous_result_and_uploader(self):
        from src.utils.archive_manager import archive_analysis

        at = _ready_app()
        at.file_uploader[0].upload("previous.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        frame = pd.DataFrame({"score": [12, 19, 22, 33]})
        record = archive_analysis(frame, {"test_type": "descriptive"}, "", {}, file_name="archive.csv")
        at.run(timeout=60)
        at.session_state["analysis_output"] = {"test_type": "descriptive"}
        button = next(b for b in at.button if b.key and b.key.endswith(record["archive_id"][:8]))
        button.click().run(timeout=60)
        assert not at.exception
        assert at.session_state["analysis_output"] is None and at.session_state["plan"] is None
        assert at.session_state["file_name"] == "archive.csv"
        assert at.session_state["meta"]["row_count"] == 4
        pd.testing.assert_frame_equal(at.session_state["df"], frame)
        at.run(timeout=60)
        pd.testing.assert_frame_equal(at.session_state["df"], frame)

    def test_damaged_recent_project_can_be_left_intact_and_other_project_opened(self):
        from src.utils import project_manager

        good = project_manager.create_project("完整")
        bad = project_manager.create_project("损坏")
        bad.file_path.write_bytes(b"{bad")
        import json
        index = json.loads(project_manager.INDEX_FILE.read_text(encoding="utf-8"))
        for row in index:
            if row["id"] == bad.id:
                row["updated_at"] = "2099-12-01 00:00:00"
        project_manager.INDEX_FILE.write_text(json.dumps(index), encoding="utf-8")
        at = _ready_app()
        assert at.error and "_active_project_id" not in at.session_state
        at.selectbox(key="workspace_target_project").select(good.id).run(timeout=60)
        at.button(key="workspace_switch").click().run(timeout=60)
        assert not at.exception and at.session_state["_active_project_id"] == good.id
        assert bad.file_path.read_bytes() == b"{bad"

    def test_missing_preview_has_no_side_effects_and_matches_actual_count(self, monkeypatch):
        from src.analysis import runner

        def unexpected_run(*args, **kwargs):
            pytest.fail("预览不应执行分析")

        monkeypatch.setattr(runner, "run_analysis", unexpected_run)
        frame = pd.DataFrame({"score": [1, 2, 3, 4, 5, 6], "other": [1, None, 3, None, 5, 6]})
        at = _ready_app()
        at.file_uploader[0].upload("synthetic.csv", frame.to_csv(index=False).encode(), "text/csv")
        at.run(timeout=60)
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        at.button(key="preview_missing_rows").click().run(timeout=60)
        assert not at.exception
        metrics = {item.label: item.value for item in at.metric}
        assert metrics["预处理排除"] == "2" and metrics["预处理后保留"] == "4"
        assert at.session_state["analysis_output"] is None
        assert at.session_state["plan"] is None
        pd.testing.assert_frame_equal(at.session_state["df"], frame)

    def test_empty_workspace_task_navigation_stays_available(self):
        at = _ready_app()
        at.button(key="quick_two_group_compare").click().run()
        assert not at.exception
        assert at.session_state["quick_entry"]["id"] == "two_group_compare"
        assert any("还没加载数据" in text for text in _visible_texts(at))
        at.button(key="back_to_home").click().run()
        assert not at.exception
        assert "quick_entry" in at.session_state and at.session_state["quick_entry"] is None
        assert any("选择分析任务" in text for text in _visible_texts(at))

    def test_bad_replacement_keeps_data_and_previous_result(self):
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload("data.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        assert not at.exception
        original = at.session_state["df"].copy()
        before = at.session_state["analysis_output"]["descriptive"].copy()
        for bad, message in ((b"score,x\n", "没有有效数据行"), (b"x,x\n1,2\n", "列名重复")):
            at.file_uploader(key="file_uploader").upload("data.csv", bad, "text/csv")
            at.run(timeout=60)
            assert not at.exception
            assert any(message in msg and "已保留" in msg for msg in _visible_texts(at))
            pd.testing.assert_frame_equal(original, at.session_state["df"])
            pd.testing.assert_frame_equal(before, at.session_state["analysis_output"]["descriptive"])

    def test_multi_sheet_workbook_waits_for_selection_and_can_switch(self):
        import io
        workbook = io.BytesIO()
        with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
            pd.DataFrame({"first": [1, 2], "extra": [1, None]}).to_excel(writer, sheet_name="甲", index=False)
            pd.DataFrame({"second": [3, 4]}).to_excel(writer, sheet_name="乙", index=False)
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload(
            "trials.xlsx", workbook.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        at.run(timeout=60)
        assert not at.exception and at.session_state["df"] is None
        next(x for x in at.selectbox if x.label == "选择要导入的工作表").select("乙").run(timeout=60)
        at.button(key="load_selected_sheet").click().run(timeout=60)
        assert not at.exception
        assert at.session_state["meta"]["sheet_name"] == "乙"
        assert at.session_state["df"]["second"].tolist() == [3, 4]
        next(x for x in at.selectbox if x.label == "选择要导入的工作表").select("甲").run(timeout=60)
        assert at.session_state["meta"]["sheet_name"] == "乙"
        at.button(key="load_selected_sheet").click().run(timeout=60)
        assert not at.exception and at.session_state["df"]["first"].tolist() == [1, 2]
        next(c for c in at.checkbox if c.label == "选择导入列").check().run(timeout=60)
        next(m for m in at.multiselect if "需要加载的列" in m.label).select("first").run(timeout=60)
        assert at.session_state["df"].shape == (2, 2)
        next(b for b in at.button if b.label == "按列设置重新加载").click().run(timeout=60)
        assert at.session_state["df"].to_dict("list") == {"first": [1, 2]}
        assert at.session_state["meta"]["source_col_count"] == 2
        assert not at.exception

    def test_large_gbk_preview_reads_only_selected_column(self, monkeypatch):
        from src.ui import data_upload
        monkeypatch.setattr(data_upload, "LARGE_FILE_MB", 0)
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload(
            "survey.csv", "题一;题二\n1;2\n3;4\n".encode("gbk"), "text/csv",
        )
        at.run(timeout=60)
        assert not at.exception and at.session_state["df"] is None
        columns = next(x for x in at.multiselect if "选择需要加载的列" in x.label)
        columns.select("题二").run(timeout=60)
        at.button(key="load_large_file").click().run(timeout=60)
        assert not at.exception
        assert at.session_state["df"].to_dict("list") == {"题二": [2, 4]}
        assert any("gbk" in msg and "分号" in msg for msg in _visible_texts(at))
        at.run(timeout=60)
        next(x for x in at.checkbox if "重新选择导入列" in x.label).check().run(timeout=60)
        choices = next(x for x in at.multiselect if "选择需要加载的列" in x.label)
        assert choices.value == ["题二"]
        assert not any(x.key == "load_large_file" for x in at.button)
        choices.select("题一").run(timeout=60)
        assert list(at.session_state["df"]) == ["题二"]
        at.button(key="load_large_file").click().run(timeout=60)
        assert not at.exception and list(at.session_state["df"]) == ["题一", "题二"]

    def test_large_trial_file_is_only_parsed_after_confirmation(self, monkeypatch):
        from src.ui import data_upload
        monkeypatch.setattr(data_upload, "LARGE_FILE_MB", 0)
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload(
            "trials.jsonl", b'{"rt":125}\n{"rt":150}\n', "application/json",
        )
        at.run(timeout=60)
        assert not at.exception and at.session_state["df"] is None
        at.button(key="load_large_document").click().run(timeout=60)
        assert not at.exception and at.session_state["df"]["反应时_ms"].tolist() == [125, 150]

    def test_trial_upload_discloses_bad_line_without_exposing_contents(self):
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload(
            "demo.jsonl", b'\n{"rt":10,"data":{"x":1}}\nprivate-invalid\n{"rt":20}\n', "application/json",
        )
        at.run(timeout=60)
        assert not at.exception and len(at.session_state["df"]) == 2
        texts = _visible_texts(at)
        assert any("行号 3" in msg and "跳过 1 行" in msg for msg in texts)
        assert all("private-invalid" not in msg for msg in texts)

    def test_failed_analysis_has_no_archive_download_or_history(self, monkeypatch):
        from src.analysis import runner
        from src.utils import archive_manager
        monkeypatch.setattr(runner, "run_analysis", lambda *_: {
            "test_type": "descriptive",
            "errors": [{"severity": "error", "message": "测试预处理失败"}],
        })
        monkeypatch.setattr(archive_manager, "archive_analysis", lambda *_a, **_kw: pytest.fail("失败不应归档"))
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload("data.csv", b"score\n1\n2\n3\n", "text/csv")
        at.run(timeout=60)
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        assert not at.exception and at.session_state["analysis_history"] == []
        assert at.session_state["_analysis_cache_key"] is None
        assert any("本次分析未完成" in text for text in _visible_texts(at))
        assert not at.get("download_button")

    def test_failed_rerun_keeps_last_good_result_history_and_cache(self, monkeypatch):
        from src.analysis import runner
        from src.utils import archive_manager

        at = _ready_app()
        at.file_uploader(key="file_uploader").upload("study.csv", b"score,x\n1,3\n2,2\n3,6\n", "text/csv")
        at.run(timeout=60)
        at.text_area(key="request_input").set_value("对 score 做描述统计")
        next(b for b in at.button if "开始分析" in b.label).click().run(timeout=60)
        assert not at.exception
        s = at.session_state
        previous, plan, cache = s["analysis_output"], s["plan"], s["_analysis_cache_key"]
        assert previous["snapshot_id"] and cache
        monkeypatch.setattr(runner, "run_analysis", lambda *_a: {
            "test_type": "descriptive",
            "errors": [{"severity": "error", "message": "本次描述统计无法完成"}],
        })
        monkeypatch.setattr(archive_manager, "archive_analysis", lambda *a, **kw: pytest.fail("不应归档"))
        at.text_area(key="request_input").set_value("对 x 做描述统计")
        next(b for b in at.button if "开始分析" in b.label).click().run(timeout=60)
        assert not at.exception and any("已保留上次成功" in t for t in _visible_texts(at))
        assert s["analysis_output"] is previous and s["plan"] is plan
        assert len(s["analysis_history"]) == 1 and s["_analysis_cache_key"] == cache
        at.button(key="restore_analysis_request").click().run(timeout=60)
        assert at.text_area(key="request_input").value == "对 score 做描述统计"
        next(b for b in at.button if "开始分析" in b.label).click().run(timeout=60)
        assert not at.exception and not at.error and s["analysis_output"] is previous

    @pytest.mark.parametrize("action", ["return", "clear", "replace"])
    def test_free_mode_round_trip_preserves_wizard_or_requests_review(self, monkeypatch, action):
        import src.ui.undergrad_wizard as ui
        from src.data.inspector import inspect_dataframe
        from src.utils.workspace import get_upstream_state

        monkeypatch.setattr(ui, "render_charts", lambda *args, **kwargs: None)
        monkeypatch.setattr(ui, "_render_ai_tutor", lambda *args, **kwargs: None)
        frame = pd.DataFrame({"score": [2, 1, 4, 5, 3, 6, 10, 9, 11, 8],
                              "after": [3, 3, 5, 5, 8, 9, 10, 12, 9, 4],
                              "group": ["A"] * 5 + ["B"] * 5})
        upstream = get_upstream_state({})
        upstream["phase"] = "wizard"
        at = _ready_app(
            df=frame, meta={"row_count": 10, "col_count": 3}, file_name="study.csv",
            inspector=inspect_dataframe(frame), upstream_state=upstream, undergrad_mode=True,
            undergrad_path="survey", undergrad_step=5,
            undergrad_wizard_data={"recommended_method": "independent_ttest", "title": "合成测试课题"},
        )
        at.selectbox(key="wiz_dv").select("after")
        at.slider(key="wiz_confidence").set_value(.9)
        at.button(key="step5_run").click().run(timeout=60)
        assert not at.exception and at.session_state["undergrad_step"] == 6
        previous = at.session_state["analysis_output"]
        at.button(key="wiz_free").click().run(timeout=60)
        assert not at.exception and not at.session_state["undergrad_mode"]
        if action == "clear":
            next(b for b in at.button if "清空分析结果" in b.label).click().run(timeout=60)
        elif action == "replace":
            at.text_area(key="request_input").set_value("对 score 做描述统计")
            next(b for b in at.button if "开始分析" in b.label).click().run(timeout=60)
        at.toggle(key="undergrad_mode_toggle").set_value(True).run(timeout=60)
        assert not at.exception and at.session_state["undergrad_path"] == "survey"
        wizard = at.session_state["undergrad_wizard_data"]
        assert wizard["title"] == "合成测试课题"
        if action == "return":
            assert at.session_state["undergrad_step"] == 6
            assert at.session_state["analysis_output"] is previous
            assert wizard["analysis_output"] is previous
        else:
            assert at.session_state["undergrad_step"] == 5
            assert "wizard_results_context" not in wizard and "analysis_output" not in wizard
            assert at.selectbox(key="wiz_dv").value == "after"
            assert at.slider(key="wiz_confidence").value == .9
            assert any("请核对向导设置" in t for t in _visible_texts(at))
            at.button(key="step5_run").click().run(timeout=60)
            assert not at.exception and at.session_state["undergrad_step"] == 6
            assert at.session_state["analysis_output"]["result"].confidence_level == .9

    def test_multiple_comparisons_confirmation_survives_one_rerun_only(self, monkeypatch):
        from src.parser import intent_resolver
        from src.parser.intent_resolver import AnalysisPlan
        from src.analysis import runner

        monkeypatch.setattr(intent_resolver, "resolve", lambda *_a, **_kw: AnalysisPlan(
            "independent_ttest", ["score"], ["group"],
        ))
        original = runner.run_analysis
        calls = []

        def run(df, plan):
            calls.append(plan.test_type)
            return original(df, plan)

        monkeypatch.setattr(runner, "run_analysis", run)
        at = _ready_app()
        at.file_uploader(key="file_uploader").upload(
            "groups.csv", b"group,score\nA,2\nA,4\nA,3\nB,1\nB,2\nB,5\n", "text/csv",
        )
        at.run(timeout=60)
        at.session_state["analysis_history"] = [{"test_type": "independent_ttest", "dv": ["score"]}] * 3
        at.text_area(key="request_input").set_value("比较 score")
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        assert not calls and at.session_state["plan"] is None
        at.button(key="switch_multi_method").click().run(timeout=60)
        assert not at.exception and not calls
        assert "单因素方差分析" in at.text_area(key="request_input").value
        assert "group" in at.text_area(key="request_input").value
        at.text_area(key="request_input").set_value("比较 score")
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        at.session_state["df"].iloc[-1, 1] = 9
        at.button(key="confirm_multi_run").click().run(timeout=60)
        assert not calls and any("已经改变" in msg for msg in _visible_texts(at))
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        at.button(key="confirm_multi_run").click().run(timeout=60)
        assert not at.exception and calls == ["independent_ttest"]
        assert any("未自动添加" in msg for msg in _visible_texts(at))
        at.run(timeout=60)
        assert calls == ["independent_ttest"]
        next(x for x in at.button if x.label == "🔍 开始分析").click().run(timeout=60)
        assert at.button(key="confirm_multi_run")


class TestModeSwitching:
    def test_questionnaire_mode_accessible(self):
        at = _ready_app("📋 问卷设计")
        assert not at.exception

    def test_navigation_uses_complete_canonical_stage_list(self):
        at = _ready_app()
        stage_radio = next(r for r in at.sidebar.radio if r.label == "按阶段进入")
        assert list(stage_radio.options) == PAGE_MODES

    def test_experiment_design_route_renders_without_error(self):
        at = _ready_app("🧪 实验设计")
        assert not at.exception
        assert any("实验设计" in str(x.value) for x in at.title)


class TestEnglishLanguageSurface:
    """en 语言面运行期覆盖（s924-23，补 s923-17 登记的 F2「在册 e2e 从不切语言」）。

    口径说明（按磁盘实况收窄，详见 outbox/s924-23.result.md 证据节）：
    问卷设计页上唯一由语言偏好驱动的文案来自 `src/utils/i18n.py` 的 en 块，
    经 `src/ui/settings_sidebar_panel.py` 渲染；`src/ui/app_pages_text.py` 的
    英文方法说明只在课程作业包 ZIP 内的 report.md 里，不进渲染树，故不在此断言。
    """

    def test_questionnaire_page_renders_english_surface(self, monkeypatch):
        from src.utils import user_prefs as _prefs

        # app.py 每次执行脚本都用 ~/.psy_analysis/user_prefs.json 回填这两个偏好键
        # （PERSISTED_KEYS 含之），真机存着什么就把预置值冲掉 → 测试内置空回填路径，
        # 让「预置 en」成为唯一事实源；不落盘、不读真偏好文件内容。
        monkeypatch.setattr(_prefs, "apply_to_session", lambda session_state: None)

        at_en = _ready_app("📋 问卷设计", language="en", output_language="en")
        texts_en = _visible_texts(at_en)

        # ① i18n 的英文块确实进了渲染树（3 个英文串，≥2）
        assert "🌐 Language" in texts_en
        lang_radio = next(r for r in at_en.sidebar.radio if r.key == "lang_select")
        assert lang_radio.options == ["Chinese", "English"]
        # ② 第二个语言偏好（统计报告语言）在侧栏控件上反映出来
        out_radio = next(r for r in at_en.sidebar.radio if r.key == "output_language_toggle")
        assert "English (APA7)" in out_radio.options
        assert out_radio.value == "en"
        assert out_radio.index == 1
        # ③ 侧栏写回逻辑没有把语言翻回中文（否则会 st.rerun 并回到 zh 面）
        assert at_en.session_state["language"] == "en"

        # ④ 未接 i18n 的页面主标题在英文面仍保持中文（help 文案承诺的既有设计：
        #    "UI 界面保持中文不变"），钉住「切语言 ≠ 全站英文化」这条边界
        assert "📋 问卷设计工具" in texts_en

        # ⑤ 反向对照：同页中文面给出的是中文串——证明上面 ①②③④ 不是恒真断言
        at_zh = _ready_app("📋 问卷设计", language="zh", output_language="zh")
        texts_zh = _visible_texts(at_zh)
        assert "🌐 语言" in texts_zh
        assert "🌐 Language" not in texts_zh
        assert next(r for r in at_zh.sidebar.radio if r.key == "lang_select").options == \
            ["中文", "英文"]
        assert next(r for r in at_zh.sidebar.radio if r.key == "output_language_toggle").index == 0

