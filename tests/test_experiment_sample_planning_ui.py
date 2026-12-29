"""Use the real Streamlit experiment page with disposable research topics."""

from streamlit.testing.v1 import AppTest

from src.experiment_design import design_engine
from src.experiment_design.power_analysis import PowerResult
from src.llm_gateway import active_config


_SCRIPT = """
import streamlit as st
from src.ui.experiment_design_ui import render_experiment_design_ui

st.session_state.setdefault("experiment_engine", None)
render_experiment_design_ui()
"""


def test_oneway_report_and_sensitivity_table_agree_on_total():
    at = AppTest.from_string(_SCRIPT, default_timeout=30).run()
    at.selectbox(key="gp_test_type").select("oneway_anova").run()
    at.number_input(key="gp_es").set_value(0.25)
    at.number_input(key="gp_k").set_value(3)
    at.button(key="gp_run").click().run()
    assert not at.exception
    report = next(m.value for m in at.markdown if "所需总样本量" in m.value)
    assert "N = **159**" in report and "n = **53**" in report
    table = next(d.value for d in at.dataframe if "所需总样本量 N" in d.value)
    assert table.loc[table["效应量"] == 0.25, "所需总样本量 N"].tolist() == [159]


def _draft(design_hint="被试内设计"):
    at = AppTest.from_string(_SCRIPT, default_timeout=30).run()
    at.text_area(key="exp_topic").set_value("声音提示对大学生视觉任务反应时的影响")
    at.selectbox(key="exp_design_hint").select(design_hint)
    return at


def _generate(at):
    next(button for button in at.button if button.label == "🔬 设计实验").click().run()
    assert not at.exception
    return at.session_state["experiment_engine"].design


def _sample_value(at):
    return next(metric.value for metric in at.metric if metric.label == "样本量")


def test_local_sample_planning_separates_last_result_from_edited_draft(monkeypatch):
    def fail_if_queried():
        raise AssertionError("local template must not consult provider configuration")

    monkeypatch.setattr(active_config, "get_active_llm_config", fail_if_queried)
    at = _draft("被试内设计")
    design = _generate(at)
    estimate = design.power_result
    assert estimate is not None and estimate.solved
    assert _sample_value(at) == f"N = {design.n_subjects}"
    assert any(estimate.effect_size_name in x.value and "目标检验力 80%" in x.value for x in at.info)
    assert all("d=" not in label for label in at.selectbox(key="exp_effect").options)

    at.slider(key="exp_power").set_value(0.90).run()
    assert _sample_value(at) == f"N = {design.n_subjects}"
    assert any("下方仍是上次生成" in x.value for x in at.warning)
    updated = _generate(at)
    assert updated.power_result.power == 0.90
    assert any("目标检验力 90%" in x.value for x in at.info)
    assert not any("下方仍是上次生成" in x.value for x in at.warning)

    at.number_input(key="exp_n_hint").set_value(48)
    manual = _generate(at)
    assert manual.power_result is None and _sample_value(at) == "N = 48"
    assert any("未运行自动检验力计算" in x.value for x in at.info)
    participants = next(tab for tab in at.tabs if tab.label == "👥 被试与效力")
    assert not any("每组48人" in str(x.value) for x in participants.markdown)
    report = at.session_state["experiment_engine"].format_design_report()
    sample_section = report.split("## 6. 被试", 1)[1].split("### 纳入标准", 1)[0]
    assert "N = 48" in sample_section and "手动填写" in sample_section
    assert "每组" not in sample_section


def test_unsolved_sample_planning_does_not_render_zero_people(monkeypatch):
    monkeypatch.setattr(
        design_engine, "_auto_power_analysis",
        lambda *_: PowerResult(solved=False, n_groups=2, failure_reason="人造测试：未求解"),
    )
    at = _draft("被试间设计")
    design = _generate(at)
    assert not design.power_solved
    assert _sample_value(at) == "未算出"
    assert any("总样本量：未算出" in str(x.value) for x in at.markdown)
    assert not any("N = 0" in str(x.value) or "每组0人" in str(x.value) for x in at.markdown)



def test_word_export_is_withheld_until_updated_design_and_document():
    import io
    from docx import Document

    def word_text(at):
        payload = at.session_state["_exp_protocol_docx"]
        return "\n".join(p.text for p in Document(io.BytesIO(payload)).paragraphs)

    at = _draft()
    _generate(at)
    at.button(key="exp_protocol_gen").click().run()
    assert not at.exception and not at.error and len(at.get("download_button")) == 1
    assert "目标检验力 80%" in word_text(at)

    at.slider(key="exp_power").set_value(0.90).run()
    assert at.button(key="exp_protocol_gen").disabled
    assert not at.get("download_button")

    _generate(at)
    assert not at.button(key="exp_protocol_gen").disabled
    assert not at.get("download_button"), "The previous document must not be offered"
    at.button(key="exp_protocol_gen").click().run()
    assert not at.exception and len(at.get("download_button")) == 1
    assert "目标检验力 90%" in word_text(at)
    assert "目标检验力 80%" not in word_text(at)

    at.text_input(key="exp_protocol_researcher").set_value("测试研究者").run()
    assert not at.get("download_button")
    at.button(key="exp_protocol_gen").click().run()
    assert "测试研究者" in word_text(at)

