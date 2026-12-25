"""根据合成数据和已保存的结果生成向导草稿。"""
import io

import numpy as np
import pandas as pd
import pytest
from docx import Document

from src.analysis.anova import one_way_anova
from src.analysis.correlation import correlation_matrix
from src.analysis.ttest import independent_ttest
from src.output.docx_exporter import ThesisMeta, build_thesis_with_custom_cover
from src.output.formatter import check_effect_size_required
from src.output.wizard_draft import result_paragraph, sample_note
from src.ui.session_reset import clear_research_session
from src.ui.wizard_artifacts import (
    DELIVERY_KEYS, WIZARD_EXPORT_KEYS, WORD_KEYS, bind_inputs, bind_output,
)


def test_sample_note_only_reports_recorded_numbers_and_test_fields():
    frame = pd.DataFrame({"g": list("AAAABBBB"), "y": [1, 2, 3, 4, 6, 7, 9, 10]})
    result = independent_ttest(frame, "y", "g")
    output = {"test_name_zh": "独立样本 t 检验", "result": result}
    assert sample_note(output) == ""
    output["missing_meta"] = {"original_n": 9, "n_after": 8}
    assert sample_note(output) == "本次分析输入 9 行数据，预处理后保留 8 行。"
    draft = result_paragraph(output)
    assert f"t({result.df}) = {result.t_statistic:.3f}" in draft
    assert f"均值差为 {result.mean_diff:.3f}" in draft
    result.p_value = np.nan
    assert "p 未计算" in result_paragraph(output)
    result.p_value = .00001
    assert "p < .0001" in result_paragraph(output)


def test_one_way_f_uses_both_recorded_degrees_of_freedom():
    frame = pd.DataFrame({"g": list("AAAABBBBCCCC"), "y": [1, 5, 3, 4, 6, 2, 7, 1, 5, 7, 1, 6]})
    result = one_way_anova(frame, "y", "g")
    output = {"test_name_zh": "单因素方差分析", "result": result}
    assert "F(2, 9)" in result_paragraph(output)
    result.table = result.table.iloc[:1]
    assert "补充并核对" in result_paragraph(output)


def test_corr_reports_pairwise_counts_and_holm_stars_without_inventing_missing_p():
    frame = pd.DataFrame({
        "甲": range(8), "乙": [1, 2, 3, 4, 5, 6, None, None],
        "丙": [1, 2, None, None, None, None, 4, 7],
    })
    result = correlation_matrix(frame, list(frame.columns))
    output = {"test_type": "pearson_corr", "result": result}
    draft = result_paragraph(output)
    assert "Holm" in draft and "甲与乙，N = 6" in draft and "乙与丙，N = 2" in draft
    assert "1.000***" in draft and "p <0.0001" in draft and "p 未计算" in draft
    assert "nan" not in draft.lower() and "p = 0.0000" not in draft
    assert check_effect_size_required(output)[0]
    for invalid in (np.nan, np.inf, 1.2):
        result.corr_matrix.iloc[:, :] = invalid
        for index in range(len(result.corr_matrix)):
            result.corr_matrix.iat[index, index] = 1.0
        assert not check_effect_size_required(output)[0]
    assert not check_effect_size_required({"test_type": "t", "result": object(), "effect_size": True})[0]


def test_cover_bytes_round_trip_without_leaving_a_template_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    template = Document()
    template.add_paragraph("仅为合成封面")
    stream = io.BytesIO()
    template.save(stream)
    docx = build_thesis_with_custom_cover(
        io.BytesIO(stream.getvalue()), ThesisMeta(title="测试"), method_md="演示方法", result_md="演示结果",
    )
    text = "\n".join(p.text for p in Document(io.BytesIO(docx)).paragraphs)
    assert "仅为合成封面" in text and "演示方法" in text and "演示结果" in text
    with pytest.raises(ValueError, match="无法读取封面"):
        build_thesis_with_custom_cover(io.BytesIO(b"bad"), ThesisMeta(title="测试"))
    assert not list(tmp_path.iterdir())


def test_changing_a_file_or_snapshot_invalidates_only_old_generated_downloads():
    state = {"_active_project_id": "a", "figure_collection": ["selected"]}
    output = {"snapshot_id": "snap_first"}
    bind_output(state, output)
    assert not bind_inputs(state, "_wizard_word_inputs", WORD_KEYS, "甲", memoryview(b"abc"))
    state.update(_docx_bytes=b"docx", _docx_filename="a.docx", _ai_method_md="只属于甲")
    assert not bind_inputs(state, "_wizard_word_inputs", WORD_KEYS, "甲", memoryview(b"abc"))
    bind_output(state, output)
    assert state["_docx_bytes"] == b"docx"
    bind_inputs(state, "_wizard_delivery_inputs", DELIVERY_KEYS, b"docx")
    state.update(_delivery_zip=b"zip", _delivery_filename="a.zip")
    assert bind_inputs(state, "_wizard_word_inputs", WORD_KEYS, "甲", memoryview(b"xyz"))
    assert bind_inputs(state, "_wizard_delivery_inputs", DELIVERY_KEYS, state.get("_docx_bytes"))
    assert not (WORD_KEYS | DELIVERY_KEYS).intersection(state)
    bind_output(state, {"snapshot_id": "snap_new"})
    assert "_ai_method_md" not in state and state["figure_collection"] == ["selected"]
    state.update(_handbook_pdf=b"old", _figures_zip=b"old", _docx_bytes=b"old")
    clear_research_session(state)
    assert not WIZARD_EXPORT_KEYS.intersection(state)
    assert "docx_cover_template" in state["_pending_widget_resets"]
