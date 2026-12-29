# -*- coding: utf-8 -*-
"""实验设计 Word 导出回归，真实回读伦理、方案和备注的列表段落。

旧 notes TypeError 已修复，原先等待修复的失败断言全部改为正常产物验收。
保留字符串备注兼容、详情页分支和 ZIP 成员检查，并确认列表不丢项、不写成 repr。
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_experiment_design_ui_detail_branch import (  # 兄弟件手桩复用
    DESIGN_KWARGS,
    STATE_KEY,
    _FakeSessionState,
    _FakeST,
)

WORD_BUTTON_LABEL = "📄 生成实验程序文档"
ARTIFACT_KEY = "_exp_protocol_docx"


def _paragraphs(blob):
    from docx import Document

    return [paragraph.text for paragraph in Document(io.BytesIO(blob)).paragraphs]


@pytest.fixture(scope="module")
def real_design():
    from src.experiment_design import ExperimentDesignEngine

    eng = ExperimentDesignEngine()
    return eng.design_experiment(**DESIGN_KWARGS)


# ---------- ① ethics 侧修复面回归钉（s930-06 已修，防回退） ----------


def test_real_design_preserves_ethics_plan_and_notes_as_separate_paragraphs(
    real_design,
):
    """实际引擎对象的三个列表都逐条保留，顺序与标题归属不变。"""
    from src.output.docx_exporter import build_experiment_protocol_docx

    design = replace(
        real_design,
        ethics=["合成伦理第一条", "合成伦理第二条"],
        analysis_plan=["合成方案第一项", "合成方案第二项"],
        analysis_plan_detailed="",
        notes=["合成备注第一条", "合成备注第二条"],
    )
    paragraphs = _paragraphs(build_experiment_protocol_docx(design))
    for heading, items in [
        ("（一）伦理与保密", design.ethics),
        ("（三）数据分析方案", design.analysis_plan),
        ("（四）补充说明", design.notes),
    ]:
        start = paragraphs.index(heading)
        assert paragraphs[start + 1 : start + 3] == items
        assert all(paragraphs.count(item) == 1 for item in items)
        assert str(items) not in paragraphs


# ---------- ② 实际引擎生成的真实设计整链导出 ----------


def test_real_design_exports_with_all_original_notes(real_design):
    from src.output.docx_exporter import build_experiment_protocol_docx

    blob = build_experiment_protocol_docx(real_design)
    assert blob[:4] == b"PK\x03\x04"
    paragraphs = _paragraphs(blob)
    assert real_design.title in paragraphs
    assert real_design.notes and real_design.ethics
    for text in real_design.notes + real_design.ethics:
        assert text.replace("**", "") in "\n".join(paragraphs)


# ---------- ③ 产物级断言（SimpleNamespace 最小桩直调导出器） ----------


def _minimal_design():
    return SimpleNamespace(
        title="合成实验",
        target_population="大学生",
        design_type="between_subjects",
        design_type_zh="单因素被试间",
        independent_vars=[{"name": "光照", "levels": ["亮", "暗"]}],
        dependent_vars=[{"name": "反应时"}],
        control_vars=["时段"],
        n_subjects=60,
        n_per_group=30,
        n_groups=2,
        inclusion_criteria=["视力正常"],
        exclusion_criteria=[],
        ethics=["合成伦理句一。", "合成伦理句二。"],
        materials=[{"name": "合成材料", "description": "描述"}],
        apparatus=["显示器"],
        procedure="1. 知情同意；2. 实验。",
        analysis_plan="t 检验",
        analysis_plan_detailed="独立样本 t 检验（合成描述）。",
        hypotheses=["光照影响反应时"],
        research_questions=["光照如何影响反应时？"],
        # 兼容旧版字符串备注。
        notes="合成注记（str 态）",
    )


def test_exporter_produces_valid_docx_bytes_and_zip_members():
    from src.output.docx_exporter import build_experiment_protocol_docx

    blob = build_experiment_protocol_docx(_minimal_design())
    assert isinstance(blob, (bytes, bytearray)) and blob[:4] == b"PK\x03\x04"
    with zipfile.ZipFile(io.BytesIO(bytes(blob))) as zf:
        names = zf.namelist()
        assert "word/document.xml" in names, f"docx 成员异常：{names[:6]}"
        body = zf.read("word/document.xml").decode("utf-8")
        assert "合成实验" in body and "合成伦理句一。" in body


# ---------- ④ UI 侧：design 置 None 变异刀（默认路径 vs 详情页路径） ----------


def _render(monkeypatch, design, pressed=()):
    from src.ui import experiment_design_ui

    real_engine_cls = experiment_design_ui.ExperimentDesignEngine

    class _Engine(real_engine_cls):
        def __init__(self):
            super().__init__()
            self.design = design

    fake_st = _FakeST(
        session_state=_FakeSessionState({STATE_KEY: None}), pressed=pressed
    )
    monkeypatch.setattr(experiment_design_ui, "st", fake_st)
    monkeypatch.setattr(experiment_design_ui, "ExperimentDesignEngine", _Engine)
    experiment_design_ui.render_experiment_design_ui()
    return fake_st


def test_design_none_mutation_hides_word_export_region(monkeypatch, real_design):
    """变异刀：design 置 None ⇒ 详情页/Word 导出区整个消失（默认路径），断言转红形态演示。"""
    fake_st = _render(monkeypatch, None, pressed=(WORD_BUTTON_LABEL,))
    assert fake_st.of("download_button") == []
    assert ARTIFACT_KEY not in fake_st.session_state
    # 详情页 det 区（design 非空才有）：材料标题不该出现在任何 tab 体内
    assert not any(
        "实验材料" in str(b)
        for b in [w.args[0] for w in fake_st.widgets if w.api == "markdown"]
    ), "design=None 却渲染了详情内容——变异无效，本件对分支无判别力"


@pytest.mark.parametrize(
    "notes",
    [["合成注记甲", "合成注记乙"], ("合成注记甲", "合成注记乙"), "合成字符串注记"],
)
def test_notes_list_tuple_and_legacy_string_survive_docx_roundtrip(notes):
    from src.output.docx_exporter import build_experiment_protocol_docx

    d = _minimal_design()
    d.notes = notes
    paragraphs = _paragraphs(build_experiment_protocol_docx(d))
    expected = list(notes) if isinstance(notes, (list, tuple)) else [notes]
    start = paragraphs.index("（四）补充说明")
    assert paragraphs[start + 1 : start + 1 + len(expected)] == expected
    assert all(paragraphs.count(item) == 1 for item in expected)


def test_custom_colab_download_has_shared_name_and_the_selected_parameters(monkeypatch):
    import json
    import re
    from src.ui import experiment_design_ui

    fake_st = _FakeST(session_state=_FakeSessionState({STATE_KEY: None}))
    values = {"gp_mc_a": 0.31, "gp_mc_b": 0.27, "gp_mc_n": 147}
    monkeypatch.setattr(fake_st, "number_input", lambda *args, **kw: values[kw["key"]])
    monkeypatch.setattr(experiment_design_ui, "st", fake_st)
    experiment_design_ui._render_mediation_planner(0.05, 0.8)
    downloads = fake_st.of("download_button")
    assert len(downloads) == 1
    button = downloads[0]
    assert button.kwargs["file_name"].startswith("a0.31_b0.27_N147_中介样本量计算单_")
    assert re.search(r"_\d{8}\.ipynb$", button.kwargs["file_name"])
    assert button.kwargs["mime"] == "application/x-ipynb+json"
    notebook = json.loads(button.args[1])
    assert notebook["nbformat"] == 4
    code = "".join(notebook["cells"][1]["source"])
    assert "estimate_mediation_power_mc(0.31, 0.27, 147, alpha=0.05" in code
    assert notebook["cells"][1]["execution_count"] is None
