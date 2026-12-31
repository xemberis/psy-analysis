"""论文写作页显式导入与保存。页面重绘不会再次消费上传文件。"""

from pathlib import Path
from tempfile import TemporaryDirectory

_MAX_IMPORT_BYTES = 10 * 1024 * 1024

METHOD_KEYS = {
    "paper_n", "paper_male", "paper_age_m", "paper_age_sd", "paper_p_desc",
    "paper_proc", "paper_ethics", "paper_theo", "paper_limit", "paper_pract",
    "paper_future", "paper_cvars", "n_materials",
}
PAPER_FIELDS = METHOD_KEYS | {
    "paper_topic", "paper_title_hint", "paper_rq", "paper_hyp", "methods_file_upload",
    "lit_file_upload", "ua_authors", "ua_year", "ua_title", "ua_journal", "ua_relevance",
    "ua_is_chinese", "paper_export_fmt", "lit_search_kw",
    "paper_panel_export_fmt",
}


def paper_widget_key(state, key):
    """Streamlit 会保留同键控件的浏览器值。导入或换项目后，让相应控件重新取已保存的数据。"""
    methods = key in METHOD_KEYS or key.startswith("mat_")
    return key + state.get("_paper_methods_suffix" if methods else "_paper_form_suffix", "")


def paper_changed(state, message="", *, reset_methods=False, reset=False, generated=False):
    """在下一次重绘前清除过期下载并在工作区自动保存。"""
    state.pop("_ws_export_json", None)
    state.pop("_ws_export_ts", None)
    state.pop("_paper_download", None)
    state["_pending_table_save"] = True
    if not generated and state["paper_engine"].state.generated_sections:
        state["paper_engine"].state.draft_outdated = True
    if message:
        state["_paper_notice"] = message
    if reset_methods or reset:
        keys = set(PAPER_FIELDS if reset else METHOD_KEYS)
        keys.update(k for k in state if k.startswith("mat_") or (reset and k.startswith("qa_")))
        state["_pending_widget_resets"] = sorted(keys | set(state.get("_pending_widget_resets", [])))


def confirm_paper_file(ui, upload, engine, *, methods):
    if upload is None:
        return
    from src.paper_writer.import_data import PaperDataError
    label = "方法信息" if methods else "文献"
    key = "paper_apply_methods" if methods else "paper_apply_literature"
    if methods:
        ui.caption("确认后按文件中的字段更新已保存的方法。未保存的表单修改会被替换。")
    if not ui.button(f"确认导入{label}", key=key):
        return
    suffix = Path(upload.name).suffix.lower()
    allowed = (".json", ".xls", ".xlsx") if methods else (".json", ".csv", ".bib")
    if suffix not in allowed:
        ui.error("文件格式不支持，请核对扩展名。")
        return
    raw = upload.getvalue()
    if not raw or len(raw) > _MAX_IMPORT_BYTES:
        ui.error(f"导入失败。{label}文件为空或超过 10 MB 上限。")
        return
    try:
        # 保持引擎对路径的兼容性。只使用固定名称及允许的后缀，成功与失败都清理。
        with TemporaryDirectory(prefix="psy-paper-") as directory:
            path = Path(directory) / ("upload" + suffix)
            path.write_bytes(raw)
            if methods:
                engine.import_methods_from_file(str(path))
            else:
                before = len(engine.state.user_literature)
                engine.import_literature_from_file(str(path))
    except PaperDataError as exc:
        ui.error(f"导入失败。{exc}")
        return
    except Exception:
        ui.error(f"导入失败。请核对{label}文件的编码、内容与格式。")
        return
    message = "已导入方法信息。" if methods else f"已导入文献 {len(engine.state.user_literature) - before} 条。"
    ui.success(message)
    paper_changed(ui.session_state, message, reset_methods=methods)
    reset = ui.session_state.setdefault("_pending_widget_resets", [])
    reset.append("methods_file_upload" if methods else "lit_file_upload")
    ui.rerun()


def render_draft_download(ui, engine, *, panel=False):
    """编辑区和预览页使用同一份已生成初稿，正式交付仍走独立检查。"""
    from src.paper_writer.manuscript_export import DraftPrivacyError, FORMATS, draft_download

    ui.caption("初稿包含待核对的位置。请核实数据、文献和伦理信息，完成编辑后再用于正式提交。")
    selected = ui.radio("选择导出格式", list(FORMATS), horizontal=True,
                        key="paper_panel_export_fmt" if panel else "paper_export_fmt")
    if ui.button("📥 导出论文", type="primary", key="panel_export_paper" if panel else "export_paper"):
        ui.session_state.pop("_paper_download", None)
        try:
            payload = draft_download(engine, selected)
        except DraftPrivacyError as exc:
            ui.error(str(exc))
            return
        except Exception:
            if FORMATS[selected][0] != "docx":
                ui.error("初稿导出失败。请核对章节内容，或切换到其他格式。")
                return
            try:
                payload = draft_download(engine, next(iter(FORMATS)))
            except Exception:
                ui.error("未能生成初稿，请核对章节和敏感信息。")
                return
            ui.warning("Word 生成失败，已为您准备同一份 Markdown 初稿。")
        ui.session_state["_paper_download"] = (selected, payload)
    prepared = ui.session_state.get("_paper_download")
    if prepared and prepared[0] == selected:
        payload = prepared[1]
        ext = payload["file_name"].rsplit(".", 1)[-1]
        ui.download_button(f"下载论文初稿（.{ext}）", key="paper_panel_download" if panel else "paper_download",
                           on_click="ignore", **payload)


def render_draft_preview(ui, text):
    """保留初稿的标题和强调格式，不把导入内容中的 HTML、图片或链接渲染成外部资源。"""
    from html import escape
    safe = escape(text, quote=False).replace("[", "&#91;").replace("]", "&#93;")
    ui.markdown(safe)
