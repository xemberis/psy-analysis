"""仅使用临时项目及合成论文材料，不做文献检索或外部推理。"""

from datetime import datetime, timezone
import json

import pandas as pd
import pytest

from src.paper_writer import PaperEngine
from src.paper_writer.import_data import PaperDataError
from src.paper_writer.workspace_io import paper_snapshot, restore_paper
from src.utils import project_manager as pm
from src.utils.workspace import (
    build_workspace_snapshot, get_last_position, humanize_elapsed,
    is_at_last_position, prepare_workspace, update_last_position,
)
from tests.test_e2e_ui import _ready_app


@pytest.mark.parametrize("bad", [
    {"participants_n": 2.5}, {"male_ratio": 1.15}, {"age_sd": "NaN"},
    {"participants_n": True}, {"unrelated": []}, {"materials": [None]},
    {"theoretical": "private text"}, {"age_mean": -3},
])
def test_bad_methods_are_rejected_before_overwriting_input(tmp_path, bad):
    engine = PaperEngine()
    engine.set_methods(participants_n=60, participants_desc="synthetic")
    original = paper_snapshot(engine)
    path = tmp_path / "methods.json"
    path.write_text(json.dumps({**bad, "participants_desc": "overwrite"} if "unrelated" not in bad else bad))
    with pytest.raises(PaperDataError) as failure:
        engine.import_methods_from_file(path)
    assert "private text" not in str(failure.value)
    assert paper_snapshot(engine) == original


def test_excel_blanks_do_not_clear_existing_methods(tmp_path):
    engine = PaperEngine()
    engine.set_methods(participants_n=60, age_mean=18.5, participants_desc="synthetic")
    path = tmp_path / "methods.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame([{"participants_n": 100, "age_mean": None, "participants_desc": None,
                       "control_vars": "A， B"}]).to_excel(writer, sheet_name="基本信息", index=False)
        pd.DataFrame([{"名称": "量表", "题数": 4, "信度": None}]).to_excel(writer, sheet_name="量表", index=False)
    engine.import_methods_from_file(path)
    assert engine.state.participants_n == 100 and engine.state.age_mean == 18.5
    assert engine.state.participants_desc == "synthetic" and engine.state.control_vars == ["A", "B"]
    assert engine.state.materials == [{"name": "量表", "items": "4", "alpha": "", "source": ""}]


def test_bibliography_import_is_atomic_and_preserves_key_collisions(tmp_path):
    engine = PaperEngine()
    bib = tmp_path / "a.bib"
    bib.write_text('@article{a,title={A {nested} test},author="One and Two",year=2000,doi={x/y}}',
                   encoding="utf-8-sig")
    engine.import_literature_from_file(bib)
    source = engine.lit_manager.get_entry("a")
    assert source.title == "A nested test" and source.authors == ["One", "Two"]
    assert source.year == "2000" and source.doi == "x/y"
    csv = tmp_path / "b.csv"
    csv.write_text("key,title,is_chinese,year,journal\na,Two,false,2001,\n", encoding="utf-8-sig")
    engine.import_literature_from_file(csv)
    other = engine.lit_manager.get_entry("a_2")
    assert other.journal == "" and other.is_chinese is False and other.year == "2001"
    with pytest.raises(PaperDataError, match="第 2 条"):
        engine.add_user_literature([{"title": "valid", "key": "third"}, {"title": ""}])
    assert "third" not in engine.lit_manager.entries
    assert len(engine.state.user_literature) == 2


def test_paper_state_roundtrip_retains_writing_not_runtime_objects():
    engine = PaperEngine()
    engine.set_topic("Synthetic", ["Q"], ["H"], "Title")
    engine.add_user_literature([{"key": "one", "title": "Synthetic paper", "authors": ["A"]}])
    engine.lit_manager.cite("one")
    engine.set_methods(participants_n=3, materials=[{"name": "A", "items": "4"}])
    engine.set_discussion(theoretical=["first"], limitations=["second"])
    questions = engine.generate_questions()
    engine.answer_questions({questions[0].id: "回答 A"})
    engine.state.analysis_results = {"something": {"object": object()}}
    engine.state.chart_files = {"original": "private-path"}
    engine.state.generated_sections = {"title": "Synthetic", "results": "saved text"}
    raw = json.dumps(paper_snapshot(engine))
    assert "private-path" not in raw
    saved = restore_paper(json.loads(raw))
    assert saved.state.results_omitted and saved.state.analysis_results == {}
    assert saved.state.generated_sections == engine.state.generated_sections
    assert saved.lit_manager.citation_order == ["one"]
    assert saved.lit_manager.get_entry("one").title == "Synthetic paper"
    assert saved.state.theoretical_contributions == ["first"] and saved.state.limitations == ["second"]
    assert saved.qa_engine.questions[0].answered and saved.state.qa_answers[questions[0].id] == "回答 A"
    saved.answer_questions({questions[1].id: "回答 B"})
    assert saved.state.qa_answers[questions[1].id] == "回答 B"
    assert restore_paper({"topic": "Legacy", "participants_n": 7}).state.participants_n == 7


def test_last_position_survives_project_switch_and_irrelevant_stage_is_ignored(monkeypatch):
    import src.utils.workspace as ws
    from types import SimpleNamespace
    state = {}
    update_last_position("literature_review", session_state=state)
    state["upstream_state"]["phase"] = "literature_review"
    state["upstream_state"]["current_stage"] = 4
    monkeypatch.setattr(ws, "st", SimpleNamespace(session_state=state))
    restored = prepare_workspace(json.loads(json.dumps(build_workspace_snapshot())))
    assert get_last_position(restored) == get_last_position(state)
    assert is_at_last_position(restored)
    assert humanize_elapsed(datetime.now(timezone.utc).isoformat()) == "刚刚"
    restored["upstream_state"]["last_position"] = {"phase": "wizard", "step": 99}
    assert get_last_position(restored) is None


def test_method_and_literature_upload_wait_for_confirmation_then_project_switch(monkeypatch):
    from src.utils import autosave
    monkeypatch.setattr(autosave, "BACKGROUND_AUTOSAVE_ENABLED", False)
    at = _ready_app(mode="📝 论文写作")
    from src.ui.paper_actions import paper_widget_key

    def field(name):
        return paper_widget_key(at.session_state.filtered_state, name)

    source = at.session_state["_active_project_id"]
    at.text_input(key=field("paper_topic")).set_value("合成主题")
    at.button(key="save_topic").click().run(timeout=60)
    assert not at.exception
    assert pm.load_workspace(source)["paper_engine_state"]["topic"] == "合成主题"
    at.file_uploader(key="methods_file_upload").upload(
        "demo.json", b'{"participants_n":42,"materials":[{"name":"Test","items":4}]}', "application/json",
    )
    at.run(timeout=60)
    assert at.number_input(key=field("paper_n")).value == 0
    at.button(key="paper_apply_methods").click().run(timeout=60)
    assert not at.exception and at.number_input(key=field("paper_n")).value == 42
    assert at.text_input(key=field("mat_items_0")).value == "4"
    at.file_uploader(key="lit_file_upload").upload("lit.csv", b"title,year\nSynthetic,2000\n", "text/csv")
    at.run(timeout=60)
    assert not at.session_state["paper_engine"].state.user_literature
    at.button(key="paper_apply_literature").click().run(timeout=60)
    at.run(timeout=60)
    assert not at.exception and len(at.session_state["paper_engine"].state.user_literature) == 1
    at.button(key="gen_qa").click().run(timeout=60)
    assert not at.exception
    at.text_area(key=field("qa_q1")).set_value("合成说明")
    at.run(timeout=60)
    at.button(key="save_qa").click().run(timeout=60)
    at.button(key="gen_paper").click().run(timeout=60)
    assert not at.exception, [item.message for item in at.exception]
    manuscript = at.session_state["paper_engine"].assemble_manuscript()
    assert "合成说明" in manuscript and "42名被试" in manuscript
    assert not any("暂无论文草稿" in item.value for item in at.info)
    at.radio(key="paper_panel_export_fmt").set_value("📕 Word (.docx)")
    at.button(key="panel_export_paper").click().run(timeout=60)
    assert at.session_state["_paper_download"][1]["data"].startswith(b"PK")
    at.number_input(key=field("paper_n")).set_value(46)
    at.button(key="save_methods").click().run(timeout=60)
    assert "_paper_download" not in at.session_state and at.session_state["paper_engine"].state.draft_outdated
    assert any("上次生成" in item.value for item in at.warning)
    other = pm.create_project("空白", initial_workspace={"_schema": "v3.5", "app_mode": "📝 论文写作"})
    at.run(timeout=60)
    at.selectbox(key="workspace_target_project").select(other.id).run(timeout=60)
    at.button(key="workspace_switch").click().run(timeout=60)
    assert not at.exception and at.number_input(key=field("paper_n")).value == 0
    assert at.text_input(key=field("paper_topic")).value == ""
    assert not any(button.key == "paper_apply_methods" for button in at.button)
    at.button(key="workspace_switch").click().run(timeout=60)
    assert not at.exception and at.session_state["_active_project_id"] == source
    assert at.number_input(key=field("paper_n")).value == 46 and at.text_input(key=field("paper_topic")).value == "合成主题"
    assert len(at.session_state["paper_engine"].state.user_literature) == 1
    assert at.text_area(key=field("qa_q1")).value == "合成说明"
    assert at.session_state["paper_engine"].assemble_manuscript() == manuscript


@pytest.mark.parametrize("kind", ["paired_ttest", "pearson_corr", "descriptive"])
def test_draft_uses_same_saved_table_and_analysis_reference_after_reopen(kind):
    from src.analysis.runner import run_analysis
    from src.parser.intent_resolver import AnalysisPlan
    from src.utils.workspace import _serialize_analysis_output, _deserialize_analysis_output
    from src.paper_writer.section_writers import write_results

    data = pd.DataFrame({"a": [1, 2, 5, 4, 2, 3, 0, 5], "b": [0, 1, 2, 3, 2, 4, 5, 4]})
    result = run_analysis(data, AnalysisPlan(kind, ["a", "b"], confidence_level=0.9))
    engine = PaperEngine()
    engine.set_topic("合成研究", hypotheses=["H1", "H2"])
    engine.import_analysis_results({kind: result})
    before = write_results(engine._build_context())
    assert result["snapshot_id"] in before and "预处理后保留 8 行" in before
    assert "待指定对应分析" in before and "显著关系" not in before
    if kind == "paired_ttest":
        assert before.count("t 检验结果") == 1 and "90%" in before
    if kind == "pearson_corr":
        assert "原始 p（未校正）" in before and "使用 N = 8" in before
    packed = json.loads(json.dumps(paper_snapshot(engine)))
    saved = _deserialize_analysis_output(_serialize_analysis_output(result))
    saved["_input_verified"] = True
    restored = restore_paper(packed, saved)
    assert write_results(restored._build_context()) == before
    for mismatch in ({"_input_verified": False}, {"snapshot_id": "other"}, {"test_type": "other"}):
        different = restore_paper(packed, {**saved, **mismatch})
        assert not different.state.analysis_results and different.state.results_omitted


def test_draft_without_results_never_claims_approval_significance_or_a_method():
    engine = PaperEngine()
    engine.set_topic("Synthetic", hypotheses=["猜想"])
    engine.set_methods(participants_n=7, male_ratio=0.0)
    engine.generate_questions()
    engine.answer_questions({"q1": "confirmed note"})
    questions = engine.generate_questions()
    assert questions[0].answered and questions[0].user_answer == "confirmed note"
    manuscript = engine.assemble_manuscript()
    assert "男性比例为 0.0%" in manuscript and "男性3人" not in manuscript
    assert "confirmed note" in manuscript and "尚未导入分析结果" in manuscript
    for word in ("获得伦理审批", "显著关系", "得到了验证", "支持了研究假设", "Bootstrap", "Harman", "SPSS"):
        assert word not in manuscript


def test_draft_export_preserves_headings_and_text_without_rendering_html():
    from io import BytesIO
    from docx import Document
    from src.paper_writer.manuscript_export import draft_download, DraftPrivacyError
    from src.paper_writer.literature_manager import LiteratureEntry

    engine = PaperEngine()
    engine.set_topic("Synthetic", title_hint='A <x> "test"')
    engine.set_methods(participants_n=7, procedure="Line # not a heading <sample> & more")
    engine.generate_full_paper()
    markup = draft_download(engine, "🌐 HTML (.html)")
    html = markup["data"].decode()
    assert "<sample>" not in html and "&lt;sample&gt; &amp; more" in html
    assert "<h2>2 方法</h2>" in html and "<h3>2.1 被试</h3>" in html
    assert html.count("<h1>") == html.count("</h1>") == 1 and '"' not in markup["file_name"]
    docx = draft_download(engine, "📕 Word (.docx)")
    items = [p.text for p in Document(BytesIO(docx["data"])).paragraphs]
    assert items.count("2 方法") == items.count("参考文献") == 1
    assert not any("## " in line for line in items)
    assert "Line # not a heading <sample> & more" in items
    assert "作者待核对" in LiteratureEntry("a", [], "", "title", "", is_chinese=False).format_reference()
    engine.state.generated_sections["methods"] = "test@example.invalid"
    with pytest.raises(DraftPrivacyError) as error:
        draft_download(engine, "📄 Markdown (.md)")
    assert "test@example.invalid" not in str(error.value)
