"""论文向导的生成物只能用于同一份数据、分析结果和导出设置。"""

from hashlib import sha256


WORD_KEYS = {"_docx_bytes", "_docx_filename"}
HANDBOOK_KEYS = {"_handbook_pdf", "_handbook_filename"}
DELIVERY_KEYS = {"_delivery_zip", "_delivery_filename", "_delivery_zip_count", "_delivery_zip_requested"}
PAPER_KEYS = {"_ai_method_md", "_ai_result_md", "polished_draft"}
FIGURE_ZIP_KEYS = {"_figures_zip", "_figures_zip_count", "_figures_zip_requested"}
COLLECTION_ZIP_KEYS = {"_collection_zip", "_collection_zip_count", "_collection_zip_requested"}
GENERATED_KEYS = WORD_KEYS | DELIVERY_KEYS | PAPER_KEYS | HANDBOOK_KEYS | FIGURE_ZIP_KEYS | COLLECTION_ZIP_KEYS | {
    "_paper_png",
    "_defense_qa_items", "_defense_qa_md", "_defense_qa_paper_aware_meta", "_wizard_handbook_inputs",
    "_wizard_figures_inputs", "_wizard_collection_inputs",
    "_wizard_word_inputs", "_wizard_delivery_inputs", "_wizard_draft_inputs",
}
WIZARD_EXPORT_KEYS = GENERATED_KEYS | {"_wizard_output_id"}
WIZARD_EXPORT_WIDGETS = {
    "docx_title", "docx_author", "docx_affil", "docx_date", "docx_cover_template",
    "docx_include_chart", "docx_include_qa", "docx_palette",
    "handbook_title", "handbook_author", "handbook_advisor", "handbook_version",
    "delivery_title", "delivery_author", "delivery_notes", "delivery_palette",
    "delivery_include_thesis", "delivery_include_handbook", "delivery_include_figs",
    "zip_palette", "coll_zip_palette", "collection_all_selected", "_coll_clear_confirm",
    "coll_search", "coll_scope",
}


def clear_generated(state, keys):
    for key in keys:
        state.pop(key, None)


def collection_changed(state):
    """收藏变动后移除旧包，并在重绘时按项目的自动保存设置写入。"""
    clear_generated(state, COLLECTION_ZIP_KEYS | DELIVERY_KEYS | {"_ws_export_json", "_ws_export_ts"})
    state["_pending_table_save"] = True


def bind_output(state, output):
    """重跑或切换项目时撤下旧下载，保留用户保存的收藏、文件和设置。"""
    snapshot = output.get("snapshot_id") if output else None
    identity = (state.get("_active_project_id"), snapshot or id(output))
    if state.get("_wizard_output_id") != identity:
        clear_generated(state, GENERATED_KEYS)
        state["_wizard_output_id"] = identity


def bind_inputs(state, key, generated_keys, *parts):
    """只在会话里保存摘要，避免复制或长期留存封面、文稿和生成物。"""
    digest = sha256()
    for part in parts:
        value = part if isinstance(part, (bytes, memoryview)) else repr(part).encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    current = digest.hexdigest()
    if current == state.get(key):
        return False
    stale = any(item in state for item in generated_keys)
    clear_generated(state, generated_keys)
    state[key] = current
    return stale
