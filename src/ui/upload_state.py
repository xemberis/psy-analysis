"""上传文件身份与数据状态提交工具。"""

from __future__ import annotations

import hashlib
from uuid import uuid4
from collections.abc import MutableMapping
from typing import Any
from src.ui.wizard_artifacts import WIZARD_EXPORT_KEYS, clear_generated


def uploaded_file_identity(uploaded_file: Any) -> tuple[str, int, str]:
    """返回能区分同名替换文件的稳定身份；优先使用 Streamlit file_id。"""
    name = str(getattr(uploaded_file, "name", ""))
    size = getattr(uploaded_file, "size", None)
    file_id = getattr(uploaded_file, "file_id", None)
    if size is None:
        size = len(uploaded_file.getbuffer())
    if file_id is None:
        file_id = hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
    return name, int(size), str(file_id)


def commit_loaded_dataset(
    session_state: MutableMapping,
    *,
    dataframe: Any,
    meta: Any,
    inspector: Any,
    file_name: str,
    identity: tuple[str, int, str],
    source: str = "main",
) -> None:
    """仅在解析与检查全部成功后一次性替换主数据状态。"""
    session_state["df"] = dataframe
    session_state["meta"] = meta
    session_state["inspector"] = inspector
    session_state["file_name"] = file_name
    session_state["_uploaded_file_identity"] = identity
    session_state.pop("_upload_error", None)
    session_state.pop("_loaded_params", None)
    session_state.pop("_masked_identifier_columns", None)
    session_state.pop("_mask_identifier_error", None)
    # 两种分析入口共享当前表格。另一个入口的旧上传不能在切换时重新提交。
    if source != "wizard":
        session_state["_wizard_file_uploader_suffix"] = "_" + uuid4().hex
    if source != "main":
        session_state["_file_uploader_suffix"] = "_" + uuid4().hex
    for key in ("_jspsych_long_df", "_jspsych_long_meta", "_jspsych_long_log",
                "wiz_clean_df", "wiz_clean_log", "_wiz_clean_prior_log",
                "_wiz_clean_origin", "_wiz_clean_applied"):
        session_state.pop(key, None)
    wizard = session_state.get("undergrad_wizard_data")
    if isinstance(wizard, dict):
        for key in ("analysis_output", "plan", "wizard_results_context", "recommended_method",
                    "is_demo", "is_hr_demo", "cleaning_log_md", "df", "inspector"):
            wizard.pop(key, None)
        wizard["data_loaded"] = True
        if (session_state.get("undergrad_step") or 0) > 3:
            session_state["undergrad_step"] = 3
    clear_analysis_for_table(session_state)


def commit_masked_table(state, frame, inspector, columns):
    """将已通过检查的脱敏表作为新数据源。撤销和长表恢复均不能带回原始标识。"""
    wizard = state.get("undergrad_wizard_data")
    carry = {k: wizard[k] for k in ("cleaning_log_md", "is_demo", "is_hr_demo") if isinstance(wizard, dict) and k in wizard}
    name = state.get("file_name") or "当前数据"
    metadata = {**(state.get("meta") or {}), "row_count": len(frame), "col_count": len(frame.columns)}
    commit_loaded_dataset(
        state, dataframe=frame, inspector=inspector, file_name=name, meta=metadata,
        identity=(name, len(frame), uuid4().hex), source="masked",
    )
    if isinstance(wizard, dict):
        wizard.update(carry)
    if "uploaded_df" in state:
        state["uploaded_df"] = frame
    state.pop("_upload_preview", None)
    state["_masked_identifier_columns"] = list(columns)
    state["_pending_table_save"] = True


def clear_analysis_for_table(session_state):
    """表格变化后，失效的分析、下载与复跑缓存一起清除。"""
    if session_state.get("uploaded_df") is not session_state.get("df"):
        # 旧模板对象仅对原始样例有效。新上传和清洗表不传入旧入口。
        session_state.pop("uploaded_df", None)
        session_state.pop("current_file_name", None)
    session_state["analysis_output"] = None
    session_state["plan"] = None
    session_state["analysis_history"] = []
    session_state.pop("_pipeline_checkpoint", None)
    clear_generated(session_state, WIZARD_EXPORT_KEYS)
    wizard = session_state.get("undergrad_wizard_data")
    if isinstance(wizard, dict):
        for key in ("analysis_output", "plan", "wizard_results_context", "last_wizard_settings",
                    "review_required", "method_text", "result_text"):
            wizard.pop(key, None)
    for key in ("_analysis_cache_key", "_df_hash_memo", "_ws_export_json", "_ws_export_ts", "_confirmed_multi_run"):
        session_state.pop(key, None)

