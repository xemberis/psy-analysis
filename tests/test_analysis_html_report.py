"""Verify the actual HTML export control and the standalone artifact."""

import re

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.output.html_report import build_analysis_html


_SCRIPT = r"""
import pandas as pd
import streamlit as st
from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.ui.renderers import export_html

frame = pd.DataFrame({
    "X<标记>": [1, 2, 5, 7, 9, 12],
    "Y": [2, 3, 4, 8, 6, 10],
    "另一个数值列": [1, None, 3, 4, None, 6],
})
plan = AnalysisPlan("pearson_corr", dependent_vars=["X<标记>", "Y"], raw_request="<b>中文请求</b>")
saved = run_analysis(frame, plan)
st.session_state.project_name = "PRIVATE_PROJECT"
st.session_state.file_name = chr(92).join(["C:", "protected-dir", "例表<实验>.csv"])
live = pd.DataFrame({"当前工作区": ["LIVE_ROW_MUST_NOT_BE_EXPORTED"] * 40})
if st.button("导出分析报告", key="export"):
    export_html(saved, live)
"""


def test_clicking_export_downloads_saved_analysis_counts_and_method(monkeypatch):
    original = st.download_button
    captured = {}

    def capture(label, data, **kwargs):
        captured[label] = (data, kwargs)
        return original(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app = AppTest.from_string(_SCRIPT, default_timeout=30).run()
    assert "下载 HTML 报告" not in captured
    app.button(key="export").click().run()
    assert not app.exception

    data, options = captured["下载 HTML 报告"]
    assert re.fullmatch(r"导出_分析报告_\d{8}\.html", options["file_name"])
    assert options["mime"].startswith("text/html")
    report = data.decode("utf-8")
    assert "原始输入：6 行；预处理排除：2 行；预处理后保留：4 行。" in report
    assert "预处理保留行数不等于检验最终 N" in report
    assert "分析快照编号</dt><dd>snap_" in report
    assert "因变量 / 分析变量</dt><dd>X&lt;标记&gt;、Y" in report
    assert "中文请求" not in report
    assert "例表" not in report
    assert "protected-dir" not in report
    assert "LIVE_ROW_MUST_NOT_BE_EXPORTED" not in report


def test_legacy_html_report_admits_missing_preprocessing_record():
    report = build_analysis_html({"test_name_zh": "旧报告"})
    assert "未记录完整的预处理行数" in report
    assert "原始输入：0" not in report
