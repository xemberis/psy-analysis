"""项目管理 UI — 侧边栏的「📂 我的项目」面板。

提供：
- 当前项目名显示 + 切换下拉
- 新建 / 重命名 / 复制 / 删除 / 导出 / 备注
- 切换时自动保存当前 + 加载目标
"""

from __future__ import annotations

import json
from datetime import datetime

import logging
import streamlit as st

from src.utils import project_manager as pm
from src.utils.instance_lock import ProjectLockedError, locked_user_prompt

logger = logging.getLogger(__name__)


def _show_locked_banner(exc: ProjectLockedError) -> None:
    """v5.10 P1 接线：ProjectLockedError → 用户可读的错误横幅（k321/pu1k）。
    4acb 同源化：文案改走 locked_user_prompt（与文献面板共用），不再自拼。
    s1023-05（锁粒度/回退设计稿回退节 2a）：补持有起始时间，落「另一实例（PID x）自 HH:MM 持有」语义。"""
    pid = exc.args[1] if len(exc.args) > 1 else None
    holder = f"pid={pid}" if isinstance(pid, int) and pid > 0 else ""
    since = getattr(exc, "holder_since", "") or ""
    st.sidebar.error(locked_user_prompt("项目", holder, since=since))


# --------------------------------------------------------------------------- #
# 切换项目
# --------------------------------------------------------------------------- #

def _source_label(source):
    """仅当编号匹配时使用最后一次读到的名称，避免失联后误报另一个项目。"""
    cached = st.session_state.get("_last_open_project")
    if cached and cached[0] == source:
        name = cached[1]
    else:
        try:
            project = pm.get_project(source)
        except (OSError, ProjectLockedError, ValueError):
            project = None
        name = project.name if project else source
    # 错误提示支持 Markdown，项目名只作为文本显示。
    return "「`" + " ".join(name.split()).replace("`", "｀") + "`」"


def save_active_workspace() -> bool:
    """在更换工作区前等待当前项目的后台任务，并同步保存最新会话。"""
    from src.utils.autosave import _save_failed, _save_succeeded, flush_background
    from src.utils.workspace import build_workspace_snapshot

    source = pm.get_active_project_id(st.session_state)
    if not source:
        return True
    try:
        flushed, _ = flush_background(timeout=5, project_id=source)
        if not flushed:
            message = f"{_source_label(source)}后台仍在保存，请稍后重试。当前项目已保留。"
            st.error(message)
            return _save_failed(st.session_state, message)
        if not pm.save_workspace(source, build_workspace_snapshot()):
            message = f"{_source_label(source)}保存失败，未切换项目。可先下载快照备份，再重试保存。"
            st.error(message)
            return _save_failed(st.session_state, message)
    except ProjectLockedError as exc:
        _show_locked_banner(exc)
        return _save_failed(st.session_state, f"{_source_label(source)}被占用，未保存。请稍后重试。")
    except Exception as exc:
        logger.warning("保存当前项目失败：%s", type(exc).__name__)
        message = f"{_source_label(source)}未保存，仍保留在本页。请先导出快照再重试。"
        st.error(message)
        return _save_failed(st.session_state, message)
    _save_succeeded(st.session_state, datetime.now().strftime("%Y-%m-%d %H:%M"))
    return True


def _activate_staged(target_id, staged):
    # 先确认目标仍然可访问，再替换会话。与本轮已实例化的导航控件分开处理。
    try:
        if not pm.touch_project(target_id):
            st.error("目标项目已不存在，当前项目未变更。")
            return False
    except ProjectLockedError as exc:
        _show_locked_banner(exc)
        return False
    except OSError:
        st.error("目标项目无法打开，当前项目未变更。")
        return False
    preserved = {
        key: st.session_state[key] for key in (
            "quick_model_id", "language", "output_language", "interactive_charts",
            "privacy_accepted", "onboarding_completed", "_onboarding_skipped",
            "startup_check_done", "env_status", "has_auto_cleaned",
            "_workspace_dismissed", "_autosave_dismissed",
        ) if key in st.session_state
    }
    if "app_mode" in staged:
        staged["_pending_app_mode"] = staged.pop("app_mode")
    staged.pop("quick_model_id", None)
    staged[pm.ACTIVE_PROJECT_KEY] = target_id
    from src.ui.session_reset import clear_research_session
    clear_research_session(st.session_state)
    resets = st.session_state.pop("_pending_widget_resets", [])
    st.session_state.clear()
    st.session_state.update(preserved)
    st.session_state.update(staged)
    st.session_state["_pending_widget_resets"] = resets + ["undergrad_mode_toggle", "app_mode"]
    return True


def _save_active_then_load(target_id: str, *, source_saved=False):
    """先验证目标可恢复、确认来源保存成功，再整体替换当前项目。"""
    from src.utils.autosave import flush_background
    from src.utils.workspace import prepare_workspace

    if pm.get_active_project_id(st.session_state) == target_id:
        return True
    if not flush_background(timeout=5, project_id=target_id)[0]:
        st.error("目标项目仍在后台保存，请稍后重试。当前项目未变更。")
        return False
    try:
        staged = prepare_workspace(pm.load_workspace(target_id))
    except Exception as exc:
        logger.debug("_save_active_then_load: 目标项目未载入 %s", exc)
        # s1002-16：恢复失败必须可见。
        # 所有反序列化发生在独立映射中。
        # 失败时现有的数据、计划和下载都保留。
        st.error(f"项目工作区恢复失败（{type(exc).__name__}）。请核对目标文件，当前项目未变更。")
        return False
    if not source_saved and not save_active_workspace():
        return False
    return _activate_staged(target_id, staged)


def _project_actions(project):
    """主入口只在用户主动管理项目时显示编辑控件，另存前先保存已有工作。"""
    if not st.toggle("更名或另存副本", key=f"workspace_manage_{project.id}"):
        return
    # 同次提交带上两栏内容，避免换焦点触发的重绘吞掉紧接着的点击。
    with st.form(f"workspace_details_{project.id}", border=False):
        name = st.text_input("项目名称", value=project.name, key=f"workspace_name_{project.id}").strip()
        note = st.text_input("项目备注", value=project.note, key=f"workspace_note_{project.id}")
        st.caption("保存名称和备注只更新当前项目。另存会先保存原项目，再打开带有现有数据和结果的独立副本。")
        rename = st.form_submit_button("保存名称和备注", key="workspace_rename", width="stretch")
        duplicate_requested = st.form_submit_button("另存为独立副本", key="workspace_copy", width="stretch")
    if not name:
        st.info("请填写项目名称。")
        return
    try:
        if rename:
            if not pm.update_project_details(project.id, name, note):
                st.warning("项目当前不可用，名称和备注未保存。")
                return
            st.session_state["_project_restore_notice"] = "项目名称和备注已保存。"
            st.rerun()
        if duplicate_requested:
            if not save_active_workspace():
                return
            copy_name = f"{name} (副本)" if name == project.name else name
            duplicate = pm.copy_project(project.id, copy_name, note=note)
            if duplicate is None:
                st.warning("未能复制项目，请核对项目目录。")
                return
            if _save_active_then_load(duplicate.id, source_saved=True):
                st.session_state["_project_restore_notice"] = "已打开独立副本。后续修改将保存在副本中。"
                st.rerun()
            else:
                st.warning("副本已保存，但暂时无法切换。请稍后从项目列表打开。")
    except ProjectLockedError as exc:
        _show_locked_banner(exc)
    except (OSError, ValueError):
        st.error("项目操作未完成。请先下载当前快照，再核对项目目录。")


def render_project_switcher():
    """工作区内的轻量入口，不在每次重绘时序列化整份研究数据。"""
    try:
        projects = pm.list_projects()
    except OSError:
        st.warning("项目索引暂不可读。仍可下载当前快照，请检查项目目录后重试。")
        return
    active = pm.get_active_project_id(st.session_state)
    indexed = {project.id: project for project in projects}
    if active in indexed:
        st.text("当前项目 · " + indexed[active].name)
        _project_actions(indexed[active])
    choices = {p.id: f"{p.name} · {p.updated_at[:10]} · {p.id[:6]}" for p in projects if p.id != active}
    if not choices:
        return
    target = st.selectbox(
        "打开其他项目", list(choices), format_func=choices.get, key="workspace_target_project",
    )
    label = "保存当前项目并切换" if active else "打开所选项目"
    if st.button(label, key="workspace_switch", width="stretch"):
        if _save_active_then_load(target):
            st.session_state["_project_restore_notice"] = f"已切换到「{indexed[target].name}」。"
            st.rerun()


def render_project_recovery():
    """工作区未恢复时不自动覆盖源文件，可直接另选项目或新建。"""
    st.warning("暂时无法打开原项目，文件已保留。可以重试、打开其他项目或新建空白研究。")
    if st.button("再次尝试打开", key="workspace_retry"):
        st.rerun()
    if st.button("新建空白研究", key="workspace_recovery_new"):
        try:
            project = pm.create_project("新研究")
            if _activate_staged(project.id, {}):
                st.rerun()
        except (OSError, ProjectLockedError) as exc:
            st.error(f"新研究创建失败（{type(exc).__name__}），请先核对项目目录或关闭另一个实例。")
    try:
        render_project_switcher()
    except (OSError, ProjectLockedError):
        st.error("项目列表暂时不可用。")


def _discard_snapshot():
    st.session_state.pop("_ws_export_json", None)
    st.session_state.pop("_ws_export_ts", None)


def render_snapshot_download():
    """点击后才读取和打包项目。导出范围只影响本次下载，不影响项目的自动保存。"""
    from src.utils.workspace import build_workspace_snapshot
    from src.utils.workspace_transfer import compress_snapshot, WorkspaceTransferError

    st.caption("项目快照包含表格和研究记录，请妥善保管。压缩不提供加密。")
    compressed = st.checkbox("压缩项目快照（ZIP）", key="workspace_zip", on_change=_discard_snapshot,
                             help="含项目 JSON 与 SHA-256 校验清单。可直接导入本版本。旧版请使用 JSON。")
    collection = st.session_state.get("figure_collection")
    include_figures = True
    if collection:
        include_figures = st.checkbox(
            f"快照包含收藏图表（{len(collection)} 张）", value=True, key="workspace_include_figures",
            help="收藏可能来自旧数据，图中可能保留逐条观测。取消仅从本次下载中排除收藏图，不影响项目和自动保存。",
            on_change=_discard_snapshot,
        )
        if not include_figures:
            st.caption("已排除图表收藏夹。快照仍可能包含个人信息，不适合作为匿名报告。")

    if st.button("📥 导出项目快照", width="stretch",
                 help="生成当前数据、分析结果及向导状态的备份文件。"):
        _discard_snapshot()
        with st.spinner("正在打包工作区快照..."):
            try:
                workspace = build_workspace_snapshot(include_figures=include_figures)
                data = compress_snapshot(workspace) if compressed else json.dumps(
                    workspace, ensure_ascii=False, default=str, indent=2,
                )
                st.session_state["_ws_export_json"] = data
                st.session_state["_ws_export_ts"] = datetime.now().strftime("%Y%m%d_%H%M%S")
            except WorkspaceTransferError as exc:
                st.error(str(exc))
            except Exception:
                st.error("快照生成失败。请检查项目内容和图表，或取消包含收藏图表后重试。")

    data = st.session_state.get("_ws_export_json")
    if data:
        ext = "zip" if isinstance(data, bytes) else "json"
        timestamp = st.session_state.get("_ws_export_ts", "")
        st.caption("已生成含校验清单的压缩快照。" if ext == "zip" else "已生成 JSON 快照。")
        st.download_button(
            "💾 下载快照文件", data=data, file_name=f"psy_workspace_{timestamp}.{ext}",
            mime=f"application/{ext}", width="stretch", on_click="ignore",
        )
        st.button("🗑 丢弃快照（释放内存）", key="_ws_export_discard", on_click=_discard_snapshot)


def import_as_project(payload: bytes, name: str, *, compressed=None):
    """只在用户确认后导入为新项目，原项目独立保留。"""
    from src.utils.workspace import prepare_workspace
    from src.utils.workspace_transfer import read_snapshot

    loaded = read_snapshot(payload, compressed=compressed)
    staged = prepare_workspace(loaded)
    if not save_active_workspace():
        return False
    project = pm.create_project(name, note="从项目快照导入", initial_workspace=loaded)
    if not _activate_staged(project.id, staged):
        return False
    st.session_state["_project_restore_notice"] = f"已将快照导入新项目「{project.name}」。"
    return True


def _has_research_content(session):
    """项目失联时，只有真正空白的会话才可自动认领另一项目。"""
    from src.ui.session_reset import RESEARCH_SESSION_KEYS

    for key in session.keys():
        if key not in RESEARCH_SESSION_KEYS and not str(key).startswith("_tutor_history_"):
            continue
        value = session.get(key)
        # 不对 DataFrame、图形或其他研究对象做布尔求值。
        if value is None or (isinstance(value, (list, dict, str, int)) and not value):
            continue
        return True
    return False


def ensure_active_project_on_first_visit():
    """首次访问时：检查 active_project_id，没有则做迁移或新建。

    在主入口（app.py）调用，确保任何时候都有一个"当前项目"。
    """
    active_id = pm.get_active_project_id(st.session_state)
    if active_id:
        active = pm.get_project(active_id)
        if active:
            st.session_state["_last_open_project"] = (active_id, active.name)
            return
        if _has_research_content(st.session_state):
            # 短时锁占用使读取接口返回空值时，不能拿另一项目的内容覆盖现有研究。
            st.warning(f"{_source_label(active_id)}暂不可读，本页保留未保存数据。请先下载快照，"
                       "若原项目已删除，可在新窗口将快照导入为新项目。")
            return
        st.session_state.pop(pm.ACTIVE_PROJECT_KEY, None)
    from src.utils.workspace import prepare_workspace

    # 1. 尝试迁移 v3.0 的 autosave.json
    migrated = pm.migrate_legacy_autosave()
    if migrated:
        ws = pm.load_workspace(migrated.id)
        if ws is not None:
            try:
                st.session_state.update(prepare_workspace(ws))
            except Exception as exc:
                logger.debug("ensure_active_project_on_first_visit: 静默回退 %s", exc)
                # s1002-16（s924-62 遗留1）：静默 pass 改可观测横幅——
                # 恢复失败（如 FutureSchemaError 拒载）必须让用户看见，不再静默降级成空态。
                # 非重抛：维持「主流程不炸」的既有口径（拒载硬闸属人工裁决面）。
                st.error(f"旧版 autosave 迁移：工作区恢复失败（{type(exc).__name__}），已跳过恢复。")
                return
        else:
            st.error("旧版工作区暂不可读，未启用自动保存。")
            return
        pm.set_active_project(st.session_state, migrated.id)
        return

    # 2. 找最近访问的现有项目
    projects = pm.list_projects()
    if projects:
        target = projects[0]
        from src.utils.autosave import flush_background
        if not flush_background(timeout=5, project_id=target.id)[0]:
            st.error("最近项目仍在后台保存，请稍后重试。未载入旧版本。")
            return
        ws = pm.load_workspace(target.id)
        if ws is not None:
            try:
                st.session_state.update(prepare_workspace(ws))
            except Exception as exc:
                logger.debug("ensure_active_project_on_first_visit: 静默回退 %s", exc)
                # s1002-16（s924-62 遗留1）：静默 pass 改可观测横幅——
                # 恢复失败（如 FutureSchemaError 拒载）必须让用户看见，不再静默降级成空态。
                # 非重抛：维持「主流程不炸」的既有口径（拒载硬闸属人工裁决面）。
                st.error(f"最近项目工作区恢复失败（{type(exc).__name__}），已跳过恢复。")
                return
        else:
            st.error("最近项目工作区暂不可读，未启用自动保存。")
            return
        pm.set_active_project(st.session_state, target.id)
        return

    # 3. 全新用户：创建默认项目
    new_proj = pm.create_project(name="我的研究")
    pm.set_active_project(st.session_state, new_proj.id)


# --------------------------------------------------------------------------- #
# 侧边栏面板渲染
# --------------------------------------------------------------------------- #

def render_project_panel():
    """渲染侧边栏「📂 我的项目」面板。"""
    st.sidebar.divider()
    st.sidebar.header("📂 我的项目")

    active = pm.get_active_project(st.session_state)
    projects = pm.list_projects()

    if not active:
        st.sidebar.warning("⚠ 当前无活跃项目")
        if st.sidebar.button("➕ 新建项目", width="stretch", key="proj_new_empty"):
            try:
                new_proj = pm.create_project("我的研究")
            except ProjectLockedError as exc:
                _show_locked_banner(exc)
                return
            pm.set_active_project(st.session_state, new_proj.id)
            st.rerun()
        return

    st.sidebar.caption(f"**当前**：{active.name}")
    if active.note:
        st.sidebar.caption(f"📝 {active.note}")

    # 项目切换下拉
    if len(projects) > 1:
        names = [
            f"{p.name}（{p.updated_at[:10]}）"
            for p in projects
        ]
        ids = [p.id for p in projects]
        try:
            current_idx = ids.index(active.id)
        except ValueError:
            current_idx = 0
        chosen = st.sidebar.selectbox(
            "切换项目",
            options=ids,
            format_func=lambda i: names[ids.index(i)],
            index=current_idx,
            key="proj_switch_select",
        )
        if chosen != active.id:
            if _save_active_then_load(chosen):
                st.rerun()
            return

    # 操作按钮
    cols = st.sidebar.columns(2)
    if cols[0].button("➕ 新建", width="stretch", key="proj_new"):
        st.session_state["_proj_show_new"] = True
    if cols[1].button("✏️ 重命名", width="stretch", key="proj_rename"):
        st.session_state["_proj_show_rename"] = True

    cols2 = st.sidebar.columns(2)
    if cols2[0].button("📋 复制", width="stretch", key="proj_copy"):
        if not save_active_workspace():
            return
        try:
            new_proj = pm.copy_project(active.id)
        except ProjectLockedError as exc:
            _show_locked_banner(exc)
            return
        except (OSError, ValueError) as exc:
            st.sidebar.error(f"项目复制失败，原项目未变更。{exc}")
            return
        if new_proj and _save_active_then_load(new_proj.id, source_saved=True):
            st.sidebar.success(f"已复制为「{new_proj.name}」")
            st.rerun()
    if cols2[1].button("🗑 删除", width="stretch", key="proj_delete"):
        st.session_state["_proj_show_delete"] = True

    # ------- 新建对话框 -------
    if st.session_state.get("_proj_show_new"):
        with st.sidebar.form("proj_new_form", clear_on_submit=True):
            new_name = st.text_input("新项目名", key="_new_proj_name")
            new_note = st.text_input("备注（可选）", key="_new_proj_note")
            cols3 = st.columns(2)
            confirm = cols3[0].form_submit_button("创建", type="primary")
            cancel = cols3[1].form_submit_button("取消")
            if confirm and new_name.strip():
                try:
                    new_proj = pm.create_project(new_name, note=new_note)
                except ProjectLockedError as exc:
                    _show_locked_banner(exc)
                    st.rerun()
                    return
                if not _save_active_then_load(new_proj.id):
                    return
                st.session_state["_proj_show_new"] = False
                st.rerun()
            if cancel:
                st.session_state["_proj_show_new"] = False
                st.rerun()

    # ------- 重命名对话框 -------
    if st.session_state.get("_proj_show_rename"):
        with st.sidebar.form("proj_rename_form", clear_on_submit=True):
            renamed = st.text_input("新名称", value=active.name, key="_rename_input")
            new_note = st.text_input("备注", value=active.note, key="_rename_note")
            cols4 = st.columns(2)
            confirm = cols4[0].form_submit_button("保存", type="primary")
            cancel = cols4[1].form_submit_button("取消")
            if confirm:
                try:
                    if renamed.strip() and renamed.strip() != active.name:
                        pm.rename_project(active.id, renamed.strip())
                    if new_note != active.note:
                        pm.update_note(active.id, new_note)
                except ProjectLockedError as exc:
                    _show_locked_banner(exc)
                    st.rerun()
                    return
                st.session_state["_proj_show_rename"] = False
                st.rerun()
            if cancel:
                st.session_state["_proj_show_rename"] = False
                st.rerun()

    # ------- 删除确认 -------
    if st.session_state.get("_proj_show_delete"):
        st.sidebar.warning(f"⚠ 确认删除「{active.name}」？此操作不可恢复。")
        cols5 = st.sidebar.columns(2)
        if cols5[0].button("✅ 确认删除", type="primary", key="proj_del_confirm"):
            target_id = active.id
            # 先切到另一个项目（或新建空的）
            others = [p for p in projects if p.id != target_id]
            try:
                if others:
                    if not _save_active_then_load(others[0].id):
                        return
                else:
                    # 删除最后一个项目，新建空项目
                    new_proj = pm.create_project("我的研究")
                    if not _save_active_then_load(new_proj.id):
                        return
                pm.delete_project(target_id)
            except ProjectLockedError as exc:
                _show_locked_banner(exc)
                st.rerun()
                return
            except OSError:
                st.session_state["_proj_show_delete"] = False
                st.sidebar.error("未能删除原项目，请检查文件是否仍在使用。")
                return
            st.session_state["_proj_show_delete"] = False
            st.rerun()
        if cols5[1].button("取消", key="proj_del_cancel"):
            st.session_state["_proj_show_delete"] = False
            st.rerun()

    # ------- 导出当前项目 -------
    with st.sidebar.expander("📤 导出 / 导入项目", expanded=False):
        from src.utils.workspace import FutureSchemaError
        from src.utils.workspace_transfer import WorkspaceTransferError
        render_snapshot_download()

        # 导入
        uploaded = st.file_uploader(
            "导入项目 JSON 或 ZIP（创建为新项目）",
            type=["json", "zip"], key="proj_import_uploader",
        )
        if uploaded is not None and st.button("导入为新项目", key="project_panel_import"):
            try:
                imported_name = (
                    uploaded.name.rsplit(".", 1)[0]
                    .replace("_", " ")[:40]
                ) or "导入的项目"
                if import_as_project(uploaded.getvalue(), imported_name,
                                     compressed=uploaded.name.lower().endswith(".zip")):
                    st.rerun()
            except (FutureSchemaError, WorkspaceTransferError) as exc:
                st.error(str(exc))
            except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as exc:
                st.error(f"快照恢复失败（{type(exc).__name__}），已保留当前研究。请检查文件及项目目录。")

    st.sidebar.caption(f"共 {len(projects)} 个项目")
