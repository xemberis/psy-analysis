"""Synthetic uploads and Streamlit interaction. All local persistence is stubbed."""
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.cleaning_wizard import impute_mean, impute_median, winsorize_outliers


_APP = """
import streamlit as st
from src.ui.undergrad_wizard import render_undergrad_wizard
for key, val in dict(undergrad_path="survey", undergrad_step=2, undergrad_wizard_data={},
                     df=None, inspector={}, meta={}, analysis_history=[], file_name=None,
                     plan=None, analysis_output=None).items():
    st.session_state.setdefault(key, val)
render_undergrad_wizard()
"""


@pytest.fixture
def app(monkeypatch):
    from src.utils import autosave, recent_files
    import src.ui.undergrad_wizard as ui

    monkeypatch.setattr(autosave, "trigger_autosave", lambda *args, **kwargs: True)
    monkeypatch.setattr(ui, "render_charts", lambda *args, **kwargs: None)
    monkeypatch.setattr(ui, "_render_ai_tutor", lambda *args, **kwargs: None)
    monkeypatch.setattr(recent_files, "load_index", lambda: [])
    monkeypatch.setattr(recent_files, "save_dataset", lambda *args, **kwargs: "temp")
    at = AppTest.from_string(_APP, default_timeout=45).run()
    assert not at.exception
    return at


def upload(app, data):
    app.file_uploader[0].upload("study.csv", data, "text/csv")
    app.run()
    assert not app.exception


def next_page(app):
    next(b for b in app.button if "下一步" in b.label).click().run()
    assert not app.exception


def test_opt_out_of_recent_uploads_lasts_for_this_session(app, monkeypatch):
    from src.utils import recent_files
    writes = []
    monkeypatch.setattr(recent_files, "save_dataset", lambda _, name: writes.append(name))
    app.checkbox(key="wizard_keep_recent").uncheck().run()
    upload(app, b"x\n1\n2\n")
    next_page(app)
    app.button(key="step3_back").click().run()
    assert app.checkbox(key="wizard_keep_recent").value is False
    upload(app, b"x\n3\n4\n")
    assert writes == [] and app.session_state["df"].x.tolist() == [3, 4]


def test_choose_text_column_then_return_and_replace_with_same_name(app):
    next_page(app)
    assert any("先上传" in msg.value for msg in app.error)
    upload(app, b"code,score\n001,3\n002,2\n003,4\n")
    s = app.session_state
    assert s["df"]["code"].tolist() == [1, 2, 3]
    s["analysis_output"] = {"snapshot_id": "done"}
    next(c for c in app.checkbox if "保留编号" in c.label).check().run()
    next(m for m in app.multiselect if "按文本读取" in m.label).select("code").run()
    assert s["analysis_output"] == {"snapshot_id": "done"}
    next(b for b in app.button if "按列设置" in b.label).click().run()
    assert s["analysis_output"] is None and s["inspector"]["code"]["type"] == "text_free"
    next_page(app)
    assert s["df"]["code"].tolist() == ["001", "002", "003"]
    app.button(key="step3_back").click().run()
    assert not app.exception and s["meta"]["text_columns"] == ["code"]
    upload(app, b"code,score\n004,5\n005,6\n006,7\n")
    assert s["df"]["code"].tolist() == [4, 5, 6] and "text_columns" not in s["meta"]


def test_text_setting_alone_keeps_previously_selected_csv_columns(app):
    upload(app, b"code,extra,score\n001,1,3\n002,,2\n003,3,4\n")
    s = app.session_state
    next(c for c in app.checkbox if c.label == "选择导入列").check().run()
    selector = next(m for m in app.multiselect if "需要加载的列" in m.label)
    selector.select("score").select("code").run()
    next(b for b in app.button if "按列设置" in b.label).click().run()
    assert s["df"].columns.tolist() == ["code", "score"]
    next(c for c in app.checkbox if c.label == "选择导入列").uncheck().run()
    next(c for c in app.checkbox if "保留编号" in c.label).check().run()
    next(m for m in app.multiselect if "按文本读取" in m.label).select("code").run()
    next(b for b in app.button if "按列设置" in b.label).click().run()
    assert not app.exception and s["df"].columns.tolist() == ["code", "score"]
    assert s["df"].code.tolist() == ["001", "002", "003"]
    assert s["meta"]["source_col_count"] == 3 and s["meta"]["selected_col_count"] == 2
    next(c for c in app.checkbox if c.label == "选择导入列").check().run()
    selector = next(m for m in app.multiselect if "需要加载的列" in m.label)
    selector.set_value([]).run()
    next(b for b in app.button if "按列设置" in b.label).click().run()
    assert s["df"].columns.tolist() == ["code", "extra", "score"]
    assert s["df"].code.tolist() == ["001", "002", "003"]
    assert "source_col_count" not in s["meta"]


def test_failed_upload_keeps_prior_then_same_name_new_content_replaces_it(app):
    upload(app, b"group,score\nA,1\nB,2\nA,3\nB,4\n")
    s = app.session_state
    first = s["df"].copy()
    before = s["_file_uploader_suffix"]
    s["analysis_output"] = {"snapshot_id": "done"}
    s["analysis_history"] = [{"dv": ["score"]}]
    s["undergrad_wizard_data"].update(analysis_output=s["analysis_output"], is_demo=True)
    s["_docx_bytes"] = b"original"
    upload(app, b"x,x\n1,1\n")
    assert any("列名重复" in err.value and "已保留" in err.value for err in app.error)
    pd.testing.assert_frame_equal(s["df"], first)
    assert s["_docx_bytes"] == b"original" and s["analysis_output"]["snapshot_id"] == "done"
    upload(app, b"group,score\nA,3\nB,1\nA,2\nB,6\n")
    assert s["df"].score.tolist() == [3, 1, 2, 6] and s["analysis_output"] is None
    assert not s["analysis_history"] and "_docx_bytes" not in s
    assert "analysis_output" not in s["undergrad_wizard_data"]
    assert "is_demo" not in s["undergrad_wizard_data"] and before != s["_file_uploader_suffix"]


def test_clean_undo_and_replace_synchronize_data_metadata_and_logs(app):
    upload(app, b"group,score,k\nA,1,4\nB,,4\nA,3,4\nB,4,4\n")
    next_page(app)
    s = app.session_state
    original = s["df"].copy()
    s["_delivery_zip"] = b"old"
    s["analysis_output"] = {"snapshot_id": "done"}
    app.button(key="wiz_clean_drop_const").click().run()
    assert not app.exception
    assert s["meta"]["col_count"] == 2 and "k" not in s["inspector"]
    assert "_delivery_zip" not in s and s["analysis_output"] is None
    app.button(key="wiz_clean_drop_miss").click().run()
    assert not app.exception
    assert s["meta"]["row_count"] == len(s["df"]) == 3
    assert s["inspector"]["score"]["n_missing"] == 0
    assert "删除 1 行" in s["undergrad_wizard_data"]["cleaning_log_md"]
    app.button(key="wiz_clean_reset").click().run()
    assert not app.exception
    pd.testing.assert_frame_equal(original, s["df"])
    assert "cleaning_log_md" not in s["undergrad_wizard_data"]
    assert s["meta"]["row_count"] == 4 and s["meta"]["col_count"] == 3
    assert s["inspector"]["score"]["n_missing"] == 1
    app.button(key="wiz_clean_auto").click().run()
    app.button(key="step3_back").click().run()
    upload(app, b"new,second\n2,1\n3,3\n4,4\n5,6\n6,7\n")
    next_page(app)
    assert s["df"].columns.tolist() == ["new", "second"] and len(s["df"]) == 5
    assert s["wiz_clean_log"] == [] and "cleaning_log_md" not in s["undergrad_wizard_data"]


def test_auto_clean_would_remove_all_rows_has_no_partial_side_effects(app):
    upload(app, b"x,y,k\n1,,3\n2,,3\n,4,3\n,5,3\n")
    next_page(app)
    s = app.session_state
    before = s["df"].copy()
    app.button(key="wiz_clean_auto").click().run()
    assert not app.exception and any("移除所有" in x.value for x in app.warning)
    assert s["wiz_clean_log"] == [] and "cleaning_log_md" not in s["undergrad_wizard_data"]
    pd.testing.assert_frame_equal(before, s["df"])


def test_jspsych_pivot_can_revert_even_after_metadata_type_changed(app):
    upload(app, b"subject,condition,rt\ns1,A,111\ns2,A,213\ns1,B,123\ns2,B,230\n")
    s = app.session_state
    original = s["df"].copy()
    s["meta"]["source_type"] = "jspsych_json"
    app.run()
    app.button(key="_jspsych_pivot_run").click().run()
    assert not app.exception and s["meta"]["source_type"] == "jspsych_pivoted"
    assert len(s["df"]) == 2
    app.button(key="_jspsych_pivot_revert").click().run()
    assert not app.exception and s["meta"]["source_type"] == "jspsych_json"
    pd.testing.assert_frame_equal(s["df"], original)


def test_upload_clean_run_save_and_restore_one_authoritative_table(app, monkeypatch):
    from src.utils import workspace
    from src.output.result_tables import analysis_tables, excel_tables

    upload(app, b"score,group,k\n3,A,1\n2,A,1\n1,A,1\n6,A,1\n9,A,1\n"
                b"10,B,1\n8,B,1\n13,B,1\n6,B,1\n3,B,1\n,A,1\n7,,1\n")
    next_page(app)
    app.button(key="wiz_clean_auto").click().run()
    app.button(key="step3_next").click().run()
    app.button(key="step4_next").click().run()
    app.slider(key="wiz_confidence").set_value(.9)
    app.button(key="step5_run").click().run()
    s = app.session_state
    assert not app.exception and s["undergrad_step"] == 6
    assert len(s["df"]) == 11 and s["analysis_output"]["result"].n_used == 10
    monkeypatch.setattr(workspace.st, "session_state", s.filtered_state)
    snapshot = json.loads(json.dumps(workspace.build_workspace_snapshot(), default=str))
    wd = snapshot["undergrad_wizard_data"]
    for key in ("df", "inspector", "plan", "analysis_output"):
        assert wd[key] == {"__type__": "workspace_ref"}
    wd["file_name"] = {"__type__": "workspace_ref"}
    reopened = workspace.prepare_workspace(snapshot)
    wizard = reopened["undergrad_wizard_data"]
    assert "file_name" not in wizard
    for key in ("df", "inspector", "plan", "analysis_output"):
        assert reopened[key] is wizard[key]
    assert wizard["plan"].confidence_level == .9
    assert "删除 1 行" in wizard["cleaning_log_md"]
    assert wizard["wizard_results_context"]["sample_size"] == 10
    assert wizard["analysis_output"]["_input_verified"]
    assert excel_tables(analysis_tables(wizard["analysis_output"])).startswith(b"PK")


@pytest.mark.parametrize("impute", [impute_mean, impute_median])
def test_integer_imputation_handles_fraction_and_rejects_empty(impute):
    df = pd.DataFrame({"x": pd.Series([pd.NA, 1, 2], dtype="Int64"), "empty": [float("nan")] * 3})
    assert impute(df, ["x"])[0]["x"].iloc[0] == 1.5
    with pytest.raises(ValueError, match="全空"):
        impute(df, ["x", "empty"])
    assert df["x"].isna().sum() == 1


def test_nullable_integer_winsorization_supports_fractional_boundary():
    df = pd.DataFrame({"x": pd.Series([1, 2, 3, 4, 100], dtype="Int64")})
    assert winsorize_outliers(df, ["x"], k=1.25)[0]["x"].iloc[-1] == 6.5


def test_handbook_and_package_are_invalidated_on_metadata_or_mastery_change(monkeypatch):
    import src.ui.undergrad_wizard as ui
    from src.llm_gateway import active_config
    monkeypatch.setattr(active_config, "is_llm_active", lambda: False)
    monkeypatch.setattr(ui, "export_defense_handbook_pdf", lambda *a, **kw: b"synthetic-pdf")
    at = AppTest.from_string("""
import streamlit as st
from src.ui.undergrad_wizard import _render_defense_qa_section, _render_delivery_package_top_card
from src.paper_writer.defense_qa import QAItem
import pandas as pd
st.session_state.setdefault("df", pd.DataFrame({"value": [1, 2, 3]}))
st.session_state.setdefault("meta", {"row_count": 3, "col_count": 1})
st.session_state.setdefault("_defense_qa_items", [QAItem("问题", "回答", "data", "方法")])
_render_defense_qa_section(plan=None, output={}, ctx={"test_name_zh": "合成测试"})
_render_delivery_package_top_card()
""", default_timeout=30).run()
    assert not at.exception
    at.button(key="handbook_gen").click().run()
    state = at.session_state
    assert state["_handbook_pdf"] == b"synthetic-pdf"
    at.checkbox(key="delivery_include_handbook").check().run()
    at.button(key="delivery_gen").click().run()
    assert not at.exception and state["_delivery_zip"].startswith(b"PK")
    at.text_input(key="handbook_advisor").set_value("合成姓名").run()
    assert not at.exception and "_handbook_pdf" not in state and "_delivery_zip" not in state
    at.button(key="handbook_gen").click().run()
    assert "_handbook_pdf" in state
    next(c for c in at.checkbox if c.key.startswith("qa_mastered_")).check().run()
    assert not at.exception and "_handbook_pdf" not in state
    assert any("掌握进度：1/1" in m.value for m in at.markdown)


def test_stale_position_cannot_jump_back_to_previous_wizard_exports():
    from src.ui.analysis_state import resume_wizard
    s = {"undergrad_path": "survey", "undergrad_step": 7, "df": pd.DataFrame({"x": [1]}),
         "inspector": {"x": {}}, "analysis_output": {"test_type": "descriptive"},
         "undergrad_wizard_data": {"review_required": True, "recommended_method": "paired_ttest"}}
    resume_wizard(s)
    assert s["undergrad_step"] == 5
    s.update(undergrad_step=7, df=None)
    resume_wizard(s)
    assert s["undergrad_step"] == 2


def test_masking_current_frame_replaces_analysis_undo_and_cached_downloads(app):
    upload(app, "姓名,学号,score\n甲,11,2\n乙,12,5\n甲,11,4\n,,3\n".encode())
    s = app.session_state
    original = s["df"]
    s["wiz_clean_df"] = s["_wiz_clean_origin"] = s["_jspsych_long_df"] = original
    s["analysis_output"] = {"snapshot_id": "old"}
    s["_docx_bytes"] = b"old"
    s["_ws_export_json"] = "previous"
    app.button(key="_pii_hash_all").click().run()
    assert not app.exception
    assert s["df"] is not original and original.loc[0, "姓名"] == "甲"
    assert s["df"].loc[0, "姓名"] == s["df"].loc[2, "姓名"] != "甲"
    assert s["df"]["姓名"].isna().sum() == s["inspector"]["姓名"]["n_missing"] == 1
    assert "甲" not in s["inspector"]["姓名"]["unique_values"]
    assert s["analysis_output"] is None and s["_pending_table_save"]
    assert not {"_ws_export_json", "_docx_bytes", "_jspsych_long_df", "wiz_clean_df", "_wiz_clean_origin"}.intersection(
        s.filtered_state
    )
    assert not any(b.key == "_pii_hash_all" for b in app.button)
    assert all("甲" not in preview.value.astype(str).values for preview in app.dataframe)
    assert any("已处理本会话" in msg.value for msg in app.success)
    upload(app, "姓名,学号,score\n新甲,14,2\n新乙,15,5\n".encode())
    assert app.button(key="_pii_hash_all")


def test_failed_second_hash_does_not_modify_first_column_or_prior_result(app, monkeypatch):
    from src.utils import guardrails
    upload(app, "姓名,学号,score\n甲,11,2\n乙,12,5\n".encode())
    s = app.session_state
    s["analysis_output"] = {"snapshot_id": "intact"}
    before = s["df"].copy()
    original = guardrails.hash_column

    def broken(df, column):
        if column == "学号":
            raise ValueError("合成失败")
        return original(df, column)

    monkeypatch.setattr(guardrails, "hash_column", broken)
    app.button(key="_pii_hash_all").click().run()
    assert not app.exception and any("脱敏失败" in err.value for err in app.error)
    assert not any("合成失败" in err.value for err in app.error)
    pd.testing.assert_frame_equal(before, s["df"])
    assert s["analysis_output"]["snapshot_id"] == "intact" and "_pending_table_save" not in s
