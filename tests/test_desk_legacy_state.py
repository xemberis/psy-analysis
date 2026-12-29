"""Synthetic regression cases for stale questionnaire and workbench results."""

from __future__ import annotations

import ast
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


CSV_A = b"Q1,Q2,duration\n1,3,100\n2,4,120\n3,1,140\n4,2,160\n"
CSV_B = b"Q1,Q2,duration\n4,2,100\n3,1,120\n2,4,140\n1,3,160\n"
KEY = "questionnaire_cleaned_result"


@pytest.fixture
def panel(tmp_path, monkeypatch):
    for env, folder in (
        ("PSY_ANALYSIS_HOME", "home"),
        ("PSY_ANALYSIS_ARCHIVE_DIR", "archive"),
        ("PSY_ANALYSIS_LOG_DIR", "logs"),
        ("LITERATURE_FEED_DATA_ROOT", "feed"),
    ):
        monkeypatch.setenv(env, str(tmp_path / folder))
    for key in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    root = str(Path(__file__).resolve().parents[1])
    app = AppTest.from_string(
        "import sys\nsys.path.insert(0, " + json.dumps(root) + ")\n"
        "from src.ui.questionnaire_import_panel import render_questionnaire_import_panel\n"
        "render_questionnaire_import_panel()\n",
        default_timeout=20,
    ).run()
    assert not app.exception
    return app


def click(app, label):
    button = next(item for item in app.button if item.label == label)
    button.click().run()
    assert not app.exception
    return app


def clean(app):
    app.file_uploader[0].set_value(("answers.csv", CSV_A, "text/csv")).run()
    assert not app.exception
    app.text_input(key="dim_items_0").set_value("Q1,Q2").run()
    click(app, "保存维度配置")
    click(app, "执行清洗与计分")
    assert app.session_state[KEY].summary["valid_n"] == 4
    return app


def test_replacing_same_name_and_size_questionnaire_removes_old_cleaning(panel):
    app = clean(panel)
    app.file_uploader[0].set_value(("answers.csv", CSV_B, "text/csv")).run()
    assert not app.exception
    assert KEY not in app.session_state
    assert app.session_state["questionnaire_raw_df"]["Q1"].tolist() == [4, 3, 2, 1]
    assert not any(b.label == "🚀 一键送入数据分析工作台" for b in app.button)


def test_saving_changed_reverse_scoring_removes_old_cleaning(panel):
    app = clean(panel)
    app.text_input(key="dim_reverse_0").set_value("Q2").run()
    click(app, "保存维度配置")
    assert KEY not in app.session_state
    click(app, "执行清洗与计分")
    # Hand calculation for row 1, mean(Q1=1, reverse(Q2=3)=3) = 2.
    assert app.session_state[KEY].df_scored["维度1_mean"].iloc[0] == 2.0


def test_changed_exclusion_threshold_removes_result_until_recomputed(panel):
    app = clean(panel)
    next(x for x in app.number_input if x.label == "最短作答时长（秒）").set_value(
        150
    ).run()
    assert not app.exception
    assert KEY not in app.session_state


def test_unchanged_rerun_and_dimension_save_preserve_cleaning(panel):
    app = clean(panel)
    original = app.session_state[KEY]
    app.run()
    click(app, "保存维度配置")
    assert app.session_state[KEY] is original


def test_invalid_replacement_preserves_last_successful_raw_table_and_cleaning(panel):
    app = clean(panel)
    original = app.session_state[KEY]
    app.file_uploader[0].set_value(("bad.csv", b"", "text/csv")).run()
    assert not app.exception
    assert app.session_state[KEY] is original
    assert app.session_state["questionnaire_raw_df"]["Q1"].tolist() == [1, 2, 3, 4]


def test_excel_upload_uses_first_sheet_instead_of_the_filename(panel):
    output = BytesIO()
    pd.DataFrame({"Q1": [1, 3], "Q2": [2, 4]}).to_excel(
        output, index=False, sheet_name="数据"
    )
    panel.file_uploader[0].set_value(
        (
            "answers.xlsx",
            output.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    ).run()
    assert not panel.exception and not panel.error
    assert panel.session_state["questionnaire_raw_df"]["Q2"].tolist() == [2, 4]


def test_external_change_of_raw_answers_invalidates_bound_result(panel):
    app = clean(panel)
    app.session_state["questionnaire_raw_df"].loc[0, "Q1"] = 5
    app.run()
    assert not app.exception
    assert KEY not in app.session_state


class AttrState(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_actual_workbench_callback_clears_old_statistics_and_downloads():
    """Execute app.py's real callback without starting unrelated app services."""
    tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
    callback = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_on_wb_df_updated"
    )
    source = ast.Module(body=[callback], type_ignores=[])
    old = pd.DataFrame({"Q1": [1, 2, 3], "Q2": [2, 4, 3]})
    state = AttrState(
        df=old,
        meta={"row_count": 3, "col_count": 2},
        analysis_output={"snapshot_id": "old"},
        plan=object(),
        analysis_history=[{"old": True}],
        _docx_bytes=b"old",
        _ws_export_json=b"old",
        _pipeline_checkpoint=object(),
        undergrad_wizard_data={"analysis_output": {"old": True}},
    )
    scope = {"st": SimpleNamespace(session_state=state)}
    exec(compile(ast.fix_missing_locations(source), "app.py", "exec"), scope)
    new = old.copy()
    new["Q1"] = [5, 4, 3]
    scope["_on_wb_df_updated"](new, "反向计分 Q1")
    assert state.df is new
    assert state.analysis_output is None
    assert state.plan is None
    assert state.analysis_history == []
    assert "_docx_bytes" not in state and "_ws_export_json" not in state
    assert "_pipeline_checkpoint" not in state
    assert "analysis_output" not in state.undergrad_wizard_data
    assert state["_pending_table_save"] is True
    pd.testing.assert_frame_equal(old, pd.DataFrame({"Q1": [1, 2, 3], "Q2": [2, 4, 3]}))
