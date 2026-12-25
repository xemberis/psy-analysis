"""Portable local-analysis recipes and the production Streamlit load flow."""

import json
import re

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.analysis import runner
from src.parser.intent_resolver import AnalysisPlan
from src.utils.pipeline_recipe import MAX_RECIPE_SIZE, bind_recipe_columns, decode_recipe, encode_recipe


_PANEL = """
import pandas as pd
import streamlit as st
from src.parser.intent_resolver import AnalysisPlan
from src.utils.pipeline_manager import AnalysisPipeline, PipelineStep, render_pipeline_ui

st.session_state.project_name = "PRIVATE_PROJECT"
st.session_state.df = pd.DataFrame({"score": [2., 4., 7., 8.], "other": [5., 4., 3., 1.]})
if "analysis_pipeline" not in st.session_state:
    st.session_state.analysis_pipeline = AnalysisPipeline(
        steps=[PipelineStep(AnalysisPlan("descriptive", raw_request="PRIVATE_RECIPE_NOTE"))]
    )
render_pipeline_ui()
"""


def test_pipeline_workbook_keeps_successful_steps_after_missing_column(monkeypatch):
    import io
    from openpyxl import load_workbook

    downloads = {}
    original = st.download_button

    def capture(label, data, **options):
        if label == "下载复跑工作簿":
            assert re.fullmatch(r"导出_复跑结果_\d{8}\.xlsx", options["file_name"])
        downloads[label] = data
        return original(label, data, **options)

    monkeypatch.setattr(st, "download_button", capture)
    script = _PANEL.replace(
        'steps=[PipelineStep(AnalysisPlan("descriptive", raw_request="PRIVATE_RECIPE_NOTE"))]',
        '''imported_recipe=True, steps=[
            PipelineStep(AnalysisPlan("one_sample_ttest", ["absent"])),
            PipelineStep(AnalysisPlan("descriptive", ["score"], raw_request="PRIVATE_RECIPE_NOTE")),
        ]''',
    )
    at = AppTest.from_string(script, default_timeout=30).run()
    assert "下载复跑工作簿" not in downloads
    at.checkbox(key="pipe_workbook").check().run()
    at.button(key="pipe_replay").click().run()
    assert not at.exception
    book = load_workbook(io.BytesIO(downloads["下载复跑工作簿"]))
    assert book.sheetnames == ["复跑汇总", "02 分析记录", "02 描述性统计"]
    assert book["复跑汇总"]["C2"].value == "未完成"
    assert book["复跑汇总"]["C3"].value == "完成"
    assert book["02 分析记录"]["A2"].value.startswith("snap_")
    assert all("PRIVATE_RECIPE_NOTE" not in str(row) for sheet in book for row in sheet.values)


def test_portable_roundtrip_keeps_local_settings_not_raw_notes():
    plan = AnalysisPlan("one_sample_ttest", ["score"], test_value=5, raw_request="private")
    plan.missing_strategy = "mean_imputation"
    plan.item_ranges = {"score": (1, 9)}
    payload = encode_recipe([plan])
    assert "private" not in payload
    assert "result_summary" not in payload
    loaded = decode_recipe(payload)[0]
    assert loaded.test_type == "one_sample_ttest"
    assert loaded.test_value == 5
    assert loaded.missing_strategy == "mean_imputation"
    assert loaded.item_ranges == {"score": (1, 9)}


def test_portable_roundtrip_preserves_group_and_variable_role_metadata():
    plan = AnalysisPlan(
        "independent_ttest", ["score"], ["group"], grouping_var="group",
        covariates=["age"], scale_items=["q1", "q2"], blocks=[["age"]],
    )
    assert decode_recipe(encode_recipe([plan])) == [plan]
    plan.blocks = ["not-a-column-list"]
    with pytest.raises(ValueError, match="变量块"):
        encode_recipe([plan])


def test_recipe_binding_copies_shared_configuration_and_rejects_conflicts():
    plan = AnalysisPlan(
        "independent_ttest", ["old_score"], ["old_group"], grouping_var="old_group",
        covariates=["old_score"], scale_items=["old_score"], blocks=[["old_score"]],
        item_ranges={"old_score": (1, 9)},
    )
    plan.missing_strategy = "mean_imputation"
    another = AnalysisPlan("one_sample_ttest", ["old_score"], test_value=5)
    a, b = bind_recipe_columns(
        [plan, another], {"old_score": "score", "old_group": "condition"}, ["score", "condition"]
    )
    assert a.dependent_vars == b.dependent_vars == ["score"]
    assert a.independent_vars == ["condition"] and a.grouping_var == "condition"
    assert a.covariates == a.scale_items == ["score"] and a.blocks == [["score"]]
    assert a.item_ranges == {"score": (1, 9)} and a.missing_strategy == "mean_imputation"
    assert plan.dependent_vars == ["old_score"] and plan.item_ranges == {"old_score": (1, 9)}
    assert b.test_value == 5
    conflicts = AnalysisPlan("pearson_corr", ["old_score", "score"])
    with pytest.raises(ValueError, match="同一个目标列"):
        bind_recipe_columns([conflicts], {"old_score": "score"}, ["score"])
    with pytest.raises(ValueError, match="列名唯一"):
        bind_recipe_columns([plan], {"old_score": "score"}, ["score", "score"])


@pytest.mark.parametrize("payload", [
    b"a" * (MAX_RECIPE_SIZE + 1),
    b"[]",
    b"{fail",
    b'{"format":"psy-analysis-pipeline","version":2,"steps":[]}',
], ids=["oversized", "wrong-root", "invalid-json", "future-version"])
def test_rejects_bad_size_format_and_version(payload):
    with pytest.raises(ValueError):
        decode_recipe(payload)


def test_portable_upload_previews_then_loads_then_runs_on_separate_click(monkeypatch):
    actual = runner.run_analysis
    calls = []
    downloads = {}
    original_download = st.download_button

    def record_download(label, data, **kwargs):
        if label == "📤 下载可交换方案":
            assert re.fullmatch(r"导出_可交换方案_\d{8}\.json", kwargs["file_name"])
        if label == "旧版导出（个人归档）":
            assert re.fullmatch(r"个人归档_分析流程_\d{8}\.json", kwargs["file_name"])
        downloads[label] = data
        return original_download(label, data, **kwargs)

    def record_run(df, plan):
        calls.append(plan)
        return actual(df, plan)

    monkeypatch.setattr(st, "download_button", record_download)
    monkeypatch.setattr(runner, "run_analysis", record_run)
    at = AppTest.from_string(_PANEL, default_timeout=30).run()
    assert not at.exception
    assert b"PRIVATE_RECIPE_NOTE" not in downloads["📤 下载可交换方案"]
    assert b"PRIVATE_RECIPE_NOTE" in downloads["旧版导出（个人归档）"]

    valid = encode_recipe([AnalysisPlan("one_sample_ttest", ["score"], test_value=5)]).encode()
    at.file_uploader(key="pipe_upload").set_value(("valid.json", valid, "application/json")).run()
    assert not at.exception
    assert at.dataframe[0].value.loc[0, "所需列"] == "score"
    assert at.session_state.analysis_pipeline.steps[0].plan.test_type == "descriptive"
    assert not calls

    missing = encode_recipe([AnalysisPlan("one_sample_ttest", ["absent"])]).encode()
    at.file_uploader(key="pipe_upload").set_value(("missing.json", missing, "application/json")).run()
    assert at.dataframe[0].value.loc[0, "缺少列"] == "absent"
    assert at.session_state.analysis_pipeline.steps[0].plan.test_type == "descriptive"
    assert not calls

    invalid_data = json.loads(valid)
    invalid_data["steps"].append({"plan": {"test_type": "ai_item_review"}})
    invalid = json.dumps(invalid_data).encode()
    at.file_uploader(key="pipe_upload").set_value(("bad.json", invalid, "application/json")).run()
    assert any("第 2 步" in err.value for err in at.error)
    assert at.session_state.analysis_pipeline.steps[0].plan.test_type == "descriptive"
    assert not calls

    at.file_uploader(key="pipe_upload").set_value(("valid.json", valid, "application/json")).run()
    at.button(key="pipe_load").click().run()
    assert at.session_state.analysis_pipeline.steps[0].plan.test_type == "one_sample_ttest"
    assert not calls

    at.button(key="pipe_replay").click().run()
    assert any("1/1 步成功" in item.value for item in at.success)
    assert len(calls) == 1 and calls[0].test_value == 5


def test_imported_recipe_can_map_renamed_columns_without_running(monkeypatch):
    actual = runner.run_analysis
    calls = []

    def record_run(df, plan):
        calls.append(list(plan.dependent_vars))
        return actual(df, plan)

    monkeypatch.setattr(runner, "run_analysis", record_run)
    at = AppTest.from_string(_PANEL, default_timeout=30).run()
    recipe = encode_recipe([
        AnalysisPlan("pearson_corr", ["old_score", "old_other"]),
    ]).encode()
    at.file_uploader(key="pipe_upload").set_value(("rename.json", recipe, "application/json")).run()
    assert not at.exception
    assert at.dataframe[0].value.loc[0, "缺少列"] == "old_score、old_other"
    assert not calls

    at.selectbox[0].select("score")
    at.selectbox[1].select("score")
    at.run()
    assert any("同一个目标列" in err.value for err in at.error)
    assert at.button(key="pipe_load").disabled
    assert at.session_state.analysis_pipeline.steps[0].plan.test_type == "descriptive"

    at.selectbox[1].select("other").run()
    assert at.dataframe[0].value.loc[0, "映射后列"] == "score、other"
    assert not at.dataframe[0].value.loc[0, "缺少列"]
    at.button(key="pipe_load").click().run()
    assert not calls
    assert at.session_state.analysis_pipeline.steps[0].plan.dependent_vars == ["score", "other"]

    at.button(key="pipe_replay").click().run()
    assert any("1/1 步成功" in item.value for item in at.success)
    assert calls == [["score", "other"]]


def test_replay_compares_full_saved_data_and_displays_step_counts_without_replacing_output():
    script = """
import pandas as pd
import streamlit as st
from src.parser.intent_resolver import AnalysisPlan
from src.utils.pipeline_manager import render_pipeline_ui
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame({"q": [1, 2, 3, 4, 5, 6]})
    st.session_state.plan = AnalysisPlan("descriptive", ["q"])
    st.session_state.analysis_output = {"test_type": "descriptive", "test_name_zh": "描述统计"}
if st.button("改动末行", key="change"):
    st.session_state.df.loc[5, "q"] = 99
    st.session_state.plan.dependent_vars[0] = "other"
render_pipeline_ui()
"""
    at = AppTest.from_string(script, default_timeout=30).run()
    at.button(key="pipe_save").click().run()
    at.button(key="change").click().run()
    assert at.session_state.analysis_pipeline.steps[0].plan.dependent_vars == ["q"]
    at.button(key="pipe_replay").click().run()
    assert not at.exception
    assert any("首次保存步骤时不同" in item.value for item in at.warning)
    assert at.dataframe[0].value.loc[0, "预处理保留"] == 6
    assert at.dataframe[1].value.loc[0, "Max"] == 99
    assert at.session_state.analysis_output == {"test_type": "descriptive", "test_name_zh": "描述统计"}


def test_preprocessing_audit_renderer_shows_saved_counts_and_escapes_variable_text():
    script = """
import pandas as pd
from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.ui.renderers import render_preprocessing_record
plan = AnalysisPlan("descriptive", ["<q>"], item_ranges={"<q>": (1, 5)}, missing_strategy="mean_imputation")
result = run_analysis(pd.DataFrame({"<q>":[1, 999, 2, None]}), plan)
render_preprocessing_record(result)
"""
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception
    assert at.dataframe[0].value.to_dict("records") == [
        {"变量": "<q>", "原缺失": 1, "越界转缺失": 1, "已插补": 2, "仍缺失": 0}
    ]


def test_retry_only_failed_steps_and_export_afterwards_without_rerunning(monkeypatch):
    from src.ui import renderers

    script = _PANEL.replace(
        'steps=[PipelineStep(AnalysisPlan("descriptive", raw_request="PRIVATE_RECIPE_NOTE"))]',
        '''steps=[
            PipelineStep(AnalysisPlan("descriptive", ["score"], raw_request="PRIVATE_RECIPE_NOTE")),
            PipelineStep(AnalysisPlan("descriptive", ["other"])),
        ]''',
    )
    original = runner.run_analysis
    excel = renderers.excel_tables
    calls, builds = [], []

    def flaky(frame, plan):
        col = plan.dependent_vars[0]
        calls.append(col)
        if col == "other" and calls.count(col) == 1:
            raise ValueError("临时错误")
        return original(frame, plan)

    def count(tables):
        builds.append(list(tables))
        return excel(tables)

    monkeypatch.setattr(runner, "run_analysis", flaky)
    monkeypatch.setattr(renderers, "excel_tables", count)
    ui = AppTest.from_string(script, default_timeout=30).run()
    ui.button(key="pipe_replay").click().run()
    assert not ui.exception and calls == ["score", "other"]
    assert any("1/2 步成功" in warning.value for warning in ui.warning)
    checkpoint = ui.session_state["_pipeline_checkpoint"]
    assert "PRIVATE_RECIPE_NOTE" not in repr(checkpoint)
    assert "output" not in checkpoint.rows[1] and "plan" not in checkpoint.rows[1]
    first = checkpoint.rows[1]["snapshot_id"]
    ui.checkbox(key="pipe_workbook").check().run()
    ui.run()
    assert calls == ["score", "other"] and len(builds) == 1
    ui.button(key="pipe_resume").click().run()
    assert not ui.exception and calls == ["score", "other", "other"]
    assert any("2/2 步成功" in item.value for item in ui.success)
    assert not any(item.key == "pipe_resume" for item in ui.button)
    assert len(builds) == 2 and "02 描述性统计" in builds[-1]
    assert ui.session_state["_pipeline_checkpoint"].rows[1]["snapshot_id"] == first
    ui.button(key="pipe_discard").click().run()
    assert "_pipeline_checkpoint" not in ui.session_state and not ui.dataframe
    assert len(ui.session_state.analysis_pipeline.steps) == 2


@pytest.mark.parametrize("change", ["data", "plan", "project"])
def test_replay_checkpoint_invalidated_on_any_input_change(change):
    ui = AppTest.from_string(_PANEL.replace(
        "render_pipeline_ui()\n",
        '''
if st.session_state.get("change") == "data":
    st.session_state.df.iloc[-1, 1] = 123
if st.session_state.get("change") == "plan":
    st.session_state.analysis_pipeline.steps[0].plan.missing_strategy = "pairwise"
if st.session_state.get("change") == "project":
    st.session_state["_active_project_id"] = "new"
render_pipeline_ui()
'''), default_timeout=30).run()
    ui.button(key="pipe_replay").click().run()
    assert not ui.exception and "_pipeline_checkpoint" in ui.session_state
    ui.session_state["change"] = change
    ui.run()
    assert not ui.exception and "_pipeline_checkpoint" not in ui.session_state
    assert not ui.dataframe and any("撤下" in c.value for c in ui.caption)


def test_interrupted_at_step_boundary_keeps_only_finished_summaries_and_can_resume(monkeypatch):
    import pandas as pd
    from src.utils import pipeline_manager as manager

    df = pd.DataFrame({"q": range(12)})
    pipeline = manager.AnalysisPipeline(steps=[
        manager.PipelineStep(AnalysisPlan("descriptive", ["q"])) for _ in range(3)
    ])
    checkpoint = manager.ReplayCheckpoint("same")
    events = []

    def interrupt(step, total):
        events.append(step)
        if step == 2:
            raise InterruptedError("用户切换页面")

    with pytest.raises(InterruptedError):
        manager._run_remaining(df, pipeline, checkpoint, interrupt)
    assert list(checkpoint.rows) == [1]
    manager._run_remaining(df, pipeline, checkpoint, lambda i, n: events.append(i))
    assert events == [1, 2, 2, 3] and all(row["success"] for row in checkpoint.rows.values())


def test_large_summaries_only_live_for_current_display(monkeypatch):
    from src.utils import pipeline_manager

    monkeypatch.setattr(pipeline_manager, "_MAX_SAVED_TABLE_BYTES", 1)
    ui = AppTest.from_string(_PANEL, default_timeout=30).run()
    ui.button(key="pipe_replay").click().run()
    assert not ui.exception and ui.dataframe and "_pipeline_checkpoint" not in ui.session_state
    assert any("仅在本页展示" in c.value for c in ui.caption)
    ui.run()
    assert not ui.dataframe


def test_batch_never_calls_model_or_falls_back_to_an_unrequested_method(monkeypatch):
    import pandas as pd
    from src.utils import pipeline_manager as manager

    monkeypatch.setattr(runner, "run_analysis", lambda *args: pytest.fail("不可执行未注册方法和模型调用"))
    for name in ("ai_item_review", "not_registered"):
        outcome = manager._run_step(pd.DataFrame({"x": [1, 2]}), manager.PipelineStep(AnalysisPlan(name)), 1)
        assert not outcome["success"] and outcome["error"]
