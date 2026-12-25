"""论文写作会话的可迁移字段。分析对象、文件路径和运行中的任务不写入快照。"""

from __future__ import annotations

from .import_data import METHOD_ALIASES, PaperDataError, literature_rows, normalize_methods, text_list
from .interactive_qa import InteractiveQA, Question
from .paper_engine import PaperEngine


_TEXT = ("topic", "title_hint", "current_step")
_LIST = ("research_questions", "hypotheses", "reference_list", "keywords", "suggested_citations")
_METHODS = (
    "participants_n", "participants_desc", "male_ratio", "age_mean", "age_sd", "materials",
    "procedure", "ethics", *METHOD_ALIASES.values(),
)
_MAPPING = ("generated_sections", "qa_answers")
_LIST_OF_RECORDS = ("qa_questions", "user_literature", "suggested_literature")


def paper_snapshot(engine):
    state = engine.state
    saved = {
        field: getattr(state, field)
        for field in (*_TEXT, *_LIST, *_METHODS, *_MAPPING, *_LIST_OF_RECORDS)
    }
    saved["citation_order"] = list(engine.lit_manager.citation_order)
    saved["results_omitted"] = bool(state.analysis_results or state.results_omitted)
    if len(state.analysis_results) == 1:
        key, output = next(iter(state.analysis_results.items()))
        if isinstance(output, dict) and output.get("snapshot_id"):
            saved["analysis_ref"] = {"test_type": key, "snapshot_id": output["snapshot_id"]}
    saved["draft_outdated"] = state.draft_outdated
    return saved


def _strings(data, key):
    source = data.get(key, {})
    if not isinstance(source, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in source.items()
    ):
        raise PaperDataError(f"论文的 {key} 不是有效的文本记录。")
    return dict(source)


def restore_paper(saved, analysis_output=None):
    """只重建本地编辑状态，不重新生成章节、查询文献或运行统计分析。"""
    if not isinstance(saved, dict):
        raise PaperDataError("论文工作区格式错误。")
    engine = PaperEngine()
    state = engine.state
    for name in _TEXT:
        value = saved.get(name, getattr(state, name))
        if not isinstance(value, str):
            raise PaperDataError(f"论文的 {name} 应为文本。")
        setattr(state, name, value)
    for name in _LIST:
        setattr(state, name, text_list(saved.get(name, []), name))
    methods = {key: saved[key] for key in _METHODS if key in saved
               and not (key == "male_ratio" and saved[key] is None)}
    if methods:
        for name, value in normalize_methods(methods).items():
            setattr(state, METHOD_ALIASES.get(name, name), value)
    for name in _MAPPING:
        setattr(state, name, _strings(saved, name))
    for name in _LIST_OF_RECORDS:
        value = saved.get(name, [])
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise PaperDataError(f"论文的 {name} 应为记录列表。")
    if saved.get("user_literature"):
        engine.add_user_literature(saved["user_literature"])
    if saved.get("suggested_literature"):
        state.suggested_literature = literature_rows(saved["suggested_literature"])
    order = text_list(saved.get("citation_order", []), "citation_order")
    engine.lit_manager.citation_order = [k for k in order if k in engine.lit_manager.entries]
    if saved.get("qa_questions"):
        seen = set()
        for question in saved["qa_questions"]:
            record = {key: question.get(key, "") for key in (
                "id", "category", "question", "hint", "importance", "default_answer",
            )}
            if (not all(isinstance(val, str) for val in record.values())
                    or not record["id"] or not record["question"] or record["id"] in seen):
                raise PaperDataError("论文确认问题缺少编号、文字或存在重复编号。")
            seen.add(record["id"])
            state.qa_questions.append(record)
        engine.qa_engine = InteractiveQA(engine._build_context())
        engine.qa_engine.questions = [Question(**record) for record in state.qa_questions]
        for key, value in state.qa_answers.items():
            engine.qa_engine.answer_question(key, value)
    state.results_omitted = saved.get("results_omitted") is True
    link = saved.get("analysis_ref")
    if (isinstance(link, dict) and isinstance(analysis_output, dict)
            and analysis_output.get("_input_verified") is True
            and isinstance(link.get("test_type"), str) and link.get("snapshot_id")
            and link.get("test_type") == analysis_output.get("test_type")
            and link.get("snapshot_id") == analysis_output.get("snapshot_id")
            and (analysis_output.get("_saved_tables") or link["test_type"] == "descriptive")):
        state.analysis_results = {link["test_type"]: analysis_output}
        state.results_omitted = False
    state.draft_outdated = saved.get("draft_outdated") is True
    state.logs = ["已从项目快照恢复论文工作区。"]
    return engine
