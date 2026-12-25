"""Run the production correlation result renderer in Streamlit with synthetic data."""

import io

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest


_RENDER_SCRIPT = """
import pandas as pd
from src.analysis.runner import run_analysis
from src.parser.intent_resolver import AnalysisPlan
from src.ui.renderers import render_result_table

df = pd.DataFrame({data})
plan = AnalysisPlan({method!r}, dependent_vars=list(df.columns))
plan.missing_strategy = "pairwise"
result = run_analysis(df, plan)["result"]
render_result_table(result)
"""


def _render(data, method):
    return AppTest.from_string(
        _RENDER_SCRIPT.format(data=repr(data), method=method),
        default_timeout=30,
    ).run()


def test_pairwise_audit_reports_missingness_and_exports_one_row_per_pair(monkeypatch):
    download = st.download_button
    captured = {}

    def capture(label, data, **kwargs):
        captured[label] = data
        return download(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    at = _render({
        "=量表 A": [1, 2, 3, 4, 5, 6, 7, 8],
        "量表 B": [1, 3, 2, 4, 6, 5, None, None],
        "量表 C": [1, None, 2, None, None, None, 7, 8],
    }, "pearson_corr")

    assert not at.exception
    assert any("N = 2–6" in x.value for x in at.caption)
    assert any("Holm 校正后的 p" in x.value for x in at.caption)
    assert at.dataframe[0].value.shape == (3, 3)
    audit = at.dataframe[1].value
    assert list(audit["使用 N"]) == [6, 4, 2]
    assert audit.loc[0, "变量 1"] == "=量表 A"
    assert audit.loc[2, "原始 p（未校正）"] == "—"
    assert pd.isna(audit.loc[2, "95% CI 下限"])

    csv = pd.read_csv(io.BytesIO(captured["下载逐对明细 CSV"]), encoding="utf-8-sig")
    assert list(csv["使用 N"]) == [6, 4, 2]
    assert csv.loc[0, "变量 1"] == "'=量表 A"
    assert "显著性标记（Holm 校正）" in csv.columns


def test_partial_audit_shows_controls_and_actual_n():
    at = _render({
        "X": [1, 3, 2, 5, 4, 8, 7, 6],
        "Y": [2, 1, 5, 7, 2, 6, 4, 9],
        "Z": [1, 1, 4, 3, 2, 3, 5, 4],
    }, "partial_corr")

    assert not at.exception
    assert any("N = 8" in x.value for x in at.caption)
    audit = at.dataframe[1].value
    assert list(audit["控制变量"]) == ["Z", "Y", "X"]
    assert audit["原始 p（未校正）"].ne("—").all()
