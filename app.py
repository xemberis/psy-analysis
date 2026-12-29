"""心理学研究工具 — 研究全流程辅助、统计分析与交付。"""

import sys
import os
import inspect as _inspect
import time
import io
import html
import threading
import zipfile
import base64
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict


logger = logging.getLogger(__name__)


class _DummyContext:
    """v3.7: progress 不存在时的 noop context manager（避免 with None 崩）。"""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd

from config.settings import TEST_NAMES_ZH, VAR_ROLE_LABELS, get_test_name
from src.data.loader import MAX_FILE_SIZE_MB, validate_data
from src.utils.memory_manager import (
    render_memory_manager_ui, cleanup_literature_cache, get_system_status,
)
from src.utils.pipeline_manager import render_pipeline_ui
from src.utils.i18n import t, DEFAULT_LANG
from src.utils.guardrails import (
    check_sample_size, check_multiple_comparisons,
    check_variable_type_match,
)
from src.utils.archive_manager import archive_analysis
from src.ui.archive_panel import render_archive_panel, render_archive_settings
from src.utils.env_check import (
    render_env_health_banner, render_env_status_toasts, run_startup_check,
)
from src.ui.quick_entries import render_quick_entry_homepage, render_quick_entry_detail
from src.ui.navigation import PAGE_MODES
from src.utils.usage_hooks import (
    on_page_visit, on_template_select, on_data_upload, on_method_recommend,
    on_analysis_execute, on_table_generate, on_consistency_check,
    on_privacy_precheck, on_export, on_error_display, on_diagnosis_run,
    on_next_step_show, on_next_step_click, AnalysisTimer,
)

# ============================================================
st.set_page_config(
    page_title="心理学研究工具",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

# s1004-14（s930-26 普查档案 2 落地）：数据面模块审计日志装配——幂等（重复装配跳过）、
# propagate=False（审计行只落盘不上控制台）。失败不阻断 Streamlit 启动。
try:
    from src.utils.data_audit_logging import attach_to_data_modules

    attach_to_data_modules()
except Exception:  # noqa: BLE001
    pass

from src.ui.accessibility import render_accessibility_support
from src.ui.design_system import render_design_system
from src.ui.workspace_chrome import (
    render_analysis_header, render_analysis_section, render_dataset_strip, render_workspace_identity,
)
render_design_system()
render_accessibility_support()



# ============================================================
# 片 1-3（三函数）拆分至 src/ui/app_pages_text.py
# —— s922-18 迁移（行为零变更，原名 re-export）
# ============================================================
from src.ui.app_pages_text import (
    _get_onboarding_text,
    _build_homework_package,
    _generate_method_description,
)


# ============================================================
# 会话状态
# ============================================================
_defaults = {
    "df": None, "meta": None, "inspector": None,
    "analysis_output": None, "plan": None, "file_name": None,
    "questionnaire_design": None,
    "paper_engine": None,
    "experiment_engine": None,
    # s1002-14（s922-04 普查遗留 2）：属性式读点的两键升级为全局补种
    # （undergrad_wizard.py:3571 读 polished_draft；pipeline_manager.py:65 查 analysis_pipeline），
    # 必置从函数局部不变量升级为全局不变量。
    "analysis_pipeline": None,
    "polished_draft": None,
    # v4.4: LLM 配置统一走顶部「🤖 AI 模型」selectbox + D:\code\.env.local
    "quick_model_id": "",
    "onboarding_completed": False,
    "privacy_accepted": False,
    "undergrad_mode": False,
    "undergrad_path": None,
    "undergrad_step": 0,
    "undergrad_wizard_data": {},
    "analysis_history": [],
    "_wizard_return": None,
    "workspace_saved": None,
    "language": "zh",
    "output_language": "zh",
    "interactive_charts": False,
    "archive_tag": "",  # 档案标签
    "quick_entry": None,  # 快捷入口
    "show_quick_detail": False,
    "startup_check_done": False,  # 启动检查标记
    "env_status": None,  # 环境检查结果
}
for key, val in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# v3.7: 应用持久化的用户偏好（隐私声明/新手指引等关掉浏览器后还记得）
try:
    from src.utils.user_prefs import apply_to_session
    apply_to_session(st.session_state)
except Exception:
    pass

# “开始新研究”发生在控件实例化之后；延迟到下一轮、控件创建前清理上传框。
for _widget_key in st.session_state.pop("_pending_widget_resets", []):
    st.session_state.pop(_widget_key, None)
    if _widget_key in ("paper_n", "paper_topic"):
        from uuid import uuid4
        _suffix_key = "_paper_methods_suffix" if _widget_key == "paper_n" else "_paper_form_suffix"
        st.session_state[_suffix_key] = "_" + uuid4().hex
    if _widget_key in ("file_uploader", "wizard_file_uploader", "workspace_loader",
                       "methods_file_upload", "lit_file_upload"):
        # 浏览器可在下一次交互时重新提交同键的旧文件。跨项目/载入档案后换控件实例，
        # 否则刚恢复的数据会在首次点击导出时被原上传内容静默替换。
        from uuid import uuid4
        st.session_state[f"_{_widget_key}_suffix"] = "_" + uuid4().hex

# ============================================================
# 隐私声明（首次使用时弹出）—— h912-12 拆分至 src/ui/pages/privacy_gate.py（行为零变更）
# ============================================================
from src.ui.pages.privacy_gate import render_privacy_gate

render_privacy_gate()

# ============================================================
# 启动时自动清理（文献缓存 7 天过期 + cancel_id 清理）
# —— d913a-43 拆分至 src/ui/startup_checks.py（行为零变更）
# ============================================================
from src.ui.startup_checks import run_once_env_check, run_once_startup_cleanup

run_once_startup_cleanup()

# ============================================================
# 启动时一键环境检查（v5.8：毫秒级 find_spec 自检，toast 弹出，不阻塞）
# —— d913a-43 同上拆分（行为零变更）
# ============================================================
run_once_env_check()

# v5.8: 后台预热重型统计依赖（daemon 线程，不阻塞渲染）—— d914-23 拆分至 src/ui/heavy_preload.py
from src.ui.heavy_preload import start_heavy_preload_once

start_heavy_preload_once()

# v2.9: 顶部环境健康提示条（仅在有问题时显示）
render_env_health_banner()

# v3.1: 项目管理 — 确保有活跃项目（首次访问会迁移 v3.0 autosave 或新建默认项目）
from src.ui.project_panel import ensure_active_project_on_first_visit, render_project_recovery
from src.utils.instance_lock import ProjectLockedError
try:
    ensure_active_project_on_first_visit()
except (OSError, ProjectLockedError) as exc:
    st.error(f"项目目录暂不可用（{type(exc).__name__}），请检查目录权限或其他运行实例。")
if not st.session_state.get("_active_project_id"):
    render_project_recovery()
    st.stop()
if _project_notice := st.session_state.pop("_project_restore_notice", None):
    st.success(_project_notice)

# v3.0: 自动恢复提示（仅在首次访问 + 有 autosave 时）
from src.utils.autosave import _drain_background_result, render_restore_prompt, trigger_autosave
_drain_background_result(st.session_state)
render_restore_prompt(st)


def _autosave_current_workspace(*, force: bool = False) -> bool:
    """保存当前项目；所有失败由 autosave 状态统一反馈，不阻断主流程。

    d914-23 注：autosave 已收敛于本单点函数，调用点对照＝app.py:1015（强制）与
    app.py:1319（强制）——调用方无需改动。

    返回值契约（h912-06「返回＝受理」）：True＝受理——方案 B 后台路径下仅代表
    已入队（落盘由 worker 异步完成，atexit flush 兜底），调用方不得据 True 断言
    已落盘；同步路径（dict 会话态/回滚开关关闭）下 True＝已落盘。是否真正落盘
    以 session_state['_workspace_last_saved'] / '_autosave_last_error' 为准。
    """
    try:
        from src.utils.workspace import build_workspace_snapshot
        return trigger_autosave(
            st.session_state, build_workspace_snapshot, force=force
        )
    except Exception:
        logger.exception("自动保存入口失败")
        st.session_state["_autosave_last_error"] = "自动保存失败，请手动导出项目快照"
        return False

_pending_table_save = st.session_state.pop("_pending_table_save", False)
if st.session_state.pop("_pending_quick_save", False) or _pending_table_save:
    _autosave_current_workspace(force=True)
if _quick_notice := st.session_state.pop("_quick_archive_notice", None):
    st.warning(_quick_notice)
if _quick_failure := st.session_state.pop("_quick_analysis_error", None):
    st.error(_quick_failure)
if _column_notice := st.session_state.pop("_workspace_column_notice", None):
    st.warning(_column_notice)

# v3.0: 5 分钟引导路径（首次访问无任何数据时显示）
from src.ui.onboarding import render_onboarding_card
if render_onboarding_card():
    # 引导卡片显示中，不渲染主界面，避免重复内容
    st.stop()

# v6: 顶栏统一研究状态条 + 全局本硕模式切换 + 论文就绪度雷达（#N20）
try:
    from src.ui.research_topbar import render_research_topbar
    render_research_topbar(st.session_state)
except Exception:
    pass

# ============================================================
# 侧边栏 — 模式选择
# ============================================================
with st.sidebar:
    render_workspace_identity()

    # s1114：非诊断免责声明恢复常驻（v5.x IA 重组后 NON_DIAGNOSTIC_DISCLAIMER 一度零渲染方；
    # 研究工具合规元素，侧栏常驻使任意页可见——e2e_v52 隐私声明确权口径）。
    from src.utils.privacy_ethics import NON_DIAGNOSTIC_DISCLAIMER

    # ── 一键全流程开关（v3.7 改名：原「📚 本科论文模式」）──
    _pending_undergrad_mode = st.session_state.pop("_pending_undergrad_mode", None)
    if isinstance(_pending_undergrad_mode, bool):
        st.session_state.undergrad_mode = _pending_undergrad_mode
        st.session_state["undergrad_mode_toggle"] = _pending_undergrad_mode
    if "undergrad_mode_toggle" not in st.session_state:
        st.session_state["undergrad_mode_toggle"] = bool(st.session_state.undergrad_mode)
    undergrad_mode = st.toggle(
        "🎯 一键全流程引导",
        key="undergrad_mode_toggle",
        help="开启后从选题→文献→设计→分析→写作→答辩按真实科研顺序引导（共 13+ 步）。"
              "关闭后可单独进入任一阶段。建议第一次使用时开启。",
    )
    if undergrad_mode != st.session_state.undergrad_mode:
        st.session_state.undergrad_mode = undergrad_mode
        # 切换入口保留本项目断点。新项目和“开始新研究”由会话重置统一清空。
        st.rerun()

    if not st.session_state.undergrad_mode:
        _pending_mode = st.session_state.pop("_pending_app_mode", None)
        if _pending_mode in PAGE_MODES:
            st.session_state.app_mode = _pending_mode
        if st.session_state.get("app_mode") not in PAGE_MODES:
            st.session_state.app_mode = "📈 数据分析"
        mode = st.radio(
            "按阶段进入",
            PAGE_MODES,
            key="app_mode",
            help="每个阶段可独立使用；阶段间数据自动共享。",
        )
        try:
            from src.ui.next_step_panel import render_next_step_panel
            render_next_step_panel(mode)
        except Exception:
            pass
    else:
        mode = "📈 数据分析"  # 全流程模式下隐藏，但保持变量存在

    # v5.4: 页面访问事件日志
    _prev_mode = st.session_state.get("_last_logged_mode")
    if mode != _prev_mode:
        on_page_visit(mode)
        st.session_state["_last_logged_mode"] = mode

    st.divider()

    # ── 📁 项目 · 工作区（导出/导入/研究档案/清除会话）──
    # 上传后侧栏的“下一步”提示可能改变组件顺序。等待确认的文件要始终可见。
    _panel_key = {"key": "workspace_panel"} if "key" in _inspect.signature(st.expander).parameters else {}
    with st.expander("📁 项目 · 工作区", expanded=st.session_state.get("workspace_loader") is not None,
                     **_panel_key):
        from src.utils.workspace import FutureSchemaError
        from src.utils.workspace_transfer import WorkspaceTransferError
        from src.ui.project_panel import import_as_project, render_project_switcher, render_snapshot_download
        render_project_switcher()
        st.caption("工作区自动保存。可在这里导出快照，用于备份或迁移。")
        _autosave_error = st.session_state.get("_autosave_last_error")
        _autosave_saved = st.session_state.get("_workspace_last_saved")
        if _autosave_error:
            st.warning(f"⚠️ {_autosave_error}")
        elif st.session_state.get("_autosave_receipt") is not None:
            st.caption("正在保存当前项目，下次操作时更新保存状态。")
        elif _autosave_saved:
            st.caption(f"✅ 当前项目上次保存：{_autosave_saved}")
        render_snapshot_download()
        snapshot_was_visible = bool(st.session_state.get("_ws_export_json"))

        st.markdown(
            '<p style="font-size:0.85em; font-weight:600; margin-top:8px;">📤 导入项目快照</p>',
            unsafe_allow_html=True,
        )
        workspace_file = st.file_uploader(
            "选择工作区文件",
            type=["json", "zip"],
            help="支持 JSON 和工作区生成的 ZIP 快照。ZIP 导入时会核对完整性，不验证作者身份。",
            key="workspace_loader" + st.session_state.get("_workspace_loader_suffix", ""),
            label_visibility="collapsed",
        )
        if workspace_file is not None:
            st.caption("将保存当前研究，再把快照导入独立的新项目。")
            if st.button("导入为新项目", key="workspace_confirm_import", width="stretch"):
                try:
                    name = workspace_file.name.rsplit(".", 1)[0][:60].strip() or "导入的项目"
                    if import_as_project(workspace_file.getvalue(), name,
                                         compressed=workspace_file.name.lower().endswith(".zip")):
                        st.rerun()
                except (FutureSchemaError, WorkspaceTransferError) as exc:
                    st.error(str(exc))
                except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as exc:
                    st.error(f"快照恢复失败（{type(exc).__name__}），已保留当前研究。请检查文件及项目目录。")

        st.divider()
        st.markdown(
            '<p style="font-size:0.85em; font-weight:600;">🗂 我的研究档案</p>',
            unsafe_allow_html=True,
        )
        render_archive_panel()

        st.divider()
        # 清空前先保存当前项目，再切换到新的空白项目，避免研究资产交叉污染。
        if st.session_state.get("_clear_session_confirm"):
            st.warning("⚠️ 将保存当前项目并创建一个新的空白项目；当前研究不会被删除。")
            _cc1, _cc2 = st.columns(2)
            if _cc1.button("✅ 保存并开始新研究", type="primary", width="stretch", key="_clear_session_yes"):
                import gc
                try:
                    from src.ui.session_reset import clear_research_session
                    from src.utils import project_manager as _pm
                    from src.utils.instance_lock import ProjectLockedError
                    from src.ui.project_panel import save_active_workspace

                    if not save_active_workspace():
                        st.stop()
                    try:
                        _new_project = _pm.create_project(
                            f"新研究 {datetime.now().strftime('%Y-%m-%d %H%M')}"
                        )
                    except ProjectLockedError as _ple:
                        pid = _ple.args[1] if len(_ple.args) > 1 else None
                        holder = f"（持有者 pid={pid}）" if isinstance(pid, int) and pid > 0 else ""
                        st.error(f"🔒 项目正被另一实例占用{holder}，未能开始新研究；请关闭对方后重试。")
                        st.stop()
                    _pm.set_active_project(st.session_state, _new_project.id)
                    clear_research_session(st.session_state)
                    st.session_state["_clear_session_confirm"] = False
                    st.session_state["_project_restore_notice"] = "已保存原项目，并进入新的空白研究。"
                    gc.collect()
                    st.rerun()
                except Exception as _reset_err:
                    st.error(f"无法开始新研究：{_reset_err}")
            if _cc2.button("取消", width="stretch", key="_clear_session_no"):
                st.session_state["_clear_session_confirm"] = False
                st.rerun()
        elif st.button("➕ 开始新研究", type="secondary", width="stretch",
                       help="保存当前项目后创建空白项目，避免不同研究的数据混用"):
            st.session_state["_clear_session_confirm"] = True
            st.rerun()

    # ── 💡 帮助 · 入门（向导 + 术语速查）──
    with st.expander("💡 帮助 · 入门", expanded=not st.session_state.onboarding_completed):
        st.markdown(_get_onboarding_text(mode))
        if st.button("🎯 重新打开 5 分钟新手引导", key="restart_onboarding"):
            from src.ui.onboarding import restart_onboarding
            restart_onboarding()
            st.rerun()
        if st.button("✓ 知道了", key="dismiss_onboarding"):
            st.session_state.onboarding_completed = True
            try:
                from src.utils.user_prefs import update_pref
                update_pref("onboarding_completed", True)
            except Exception:
                pass
            st.rerun()

        st.divider()
        st.markdown(
            '<p style="font-size:0.85em; font-weight:600;">📖 统计术语速查</p>',
            unsafe_allow_html=True,
        )
        st.markdown("""
        <div style="font-size:0.75em; line-height:1.6;">
        <p><strong>p 值</strong> — 零假设为真时观察到当前或更极端结果的概率，p &lt; .05 通常视为"显著"。</p>
        <p><strong>效应量</strong> — 衡量效应大小，不受样本量影响，比 p 值更反映实际意义。</p>
        <p><strong>Cohen's d</strong> — 两组均值差异的效应量。0.2=小, 0.5=中, 0.8=大。</p>
        <p><strong>η²</strong> — 方差分析效应量，自变量解释因变量方差的比例。</p>
        <p><strong>r</strong> — 皮尔逊相关。.1=弱, .3=中, .5=强。</p>
        <p><strong>95% CI</strong> — 95% 置信区间，真实效应量有 95% 概率落在该范围。</p>
        <p><strong>α</strong> — 显著性水平/一类错误率，通常 .05。</p>
        <p><strong>检验力 (1-β)</strong> — 正确拒绝错误零假设的概率，通常要 &gt; .80。</p>
        <p><strong>正态性</strong> — 是否符合正态分布，常用 Shapiro-Wilk / K-S 检验。</p>
        <p><strong>方差齐性</strong> — 各组方差是否相等，常用 Levene 检验。</p>
        <p><strong>I²</strong> — 元分析异质性指标，由真实差异（非抽样误差）引起的变异比例。</p>
        </div>
        """, unsafe_allow_html=True)

    # ── 向导返回检测（从问卷/实验模块返回）──
    if st.session_state.get("_wizard_return") is not None:
        st.divider()
        ret = st.session_state._wizard_return
        st.success("✅ 模块操作已完成！")
        if st.button("🔙 返回向导继续", type="primary", width="stretch",
                     key="sidebar_return_wizard"):
            wiz_data = ret["data"]
            design = st.session_state.get("questionnaire_design")
            if design is not None and isinstance(design, dict) and design.get("items"):
                items = design.get("items", [])
                rev_count = sum(1 for it in items if it.get("reverse"))
                wiz_data["module_context"] = {
                    "module": "questionnaire",
                    "construct_name": design.get("construct_name", ""),
                    "dimensions": design.get("dimensions_used", []),
                    "item_count": len(items),
                    "reverse_count": rev_count,
                    "reverse_ratio": round(rev_count / len(items), 2) if items else 0,
                }
            st.session_state["_pending_undergrad_mode"] = True
            st.session_state.undergrad_path = ret["path"]
            st.session_state.undergrad_step = 2
            st.session_state.undergrad_wizard_data = wiz_data
            st.session_state._wizard_return = None
            st.rerun()

    # ── ⚙️ 设置 · 状态（语言 / 系统状态 / LLM 调用 / 环境）──
    with st.expander("⚙️ 设置 · 状态", expanded=False):
        # ── v4.3 快捷模型选择器（一键切换 4 个预设模型）──
        try:
            from src.llm_gateway.quick_models import list_available_quick_models
            _quick_models = list_available_quick_models()
            _qm_options = [("", "📌 默认（手动设置）")] + [
                (q["id"], q["label"] if q["available"] else f"{q['label']} ⚠️未配置")
                for q in _quick_models
            ]
            _qm_ids = [o[0] for o in _qm_options]
            _qm_labels = [o[1] for o in _qm_options]
            _qm_current = st.session_state.get("quick_model_id", "")
            try:
                _qm_idx = _qm_ids.index(_qm_current)
            except ValueError:
                _qm_idx = 0
            _qm_picked_label = st.selectbox(
                "🤖 AI 模型",
                _qm_labels,
                index=_qm_idx,
                key="_quick_model_picker",
                help="选了之后所有 AI 调用都走这个模型；选「默认」则按下方「LLM 设置」里手填的走。",
            )
            _qm_picked_id = _qm_ids[_qm_labels.index(_qm_picked_label)]
            if _qm_picked_id != _qm_current:
                # v4.6: 切换模型前取消 in-flight LLM 任务，避免旧模型响应回到新模型上下文
                for _pkey in ("_q_design_pending", "_exp_design_pending"):
                    _pending = st.session_state.get(_pkey)
                    if not _pending:
                        continue
                    _cid = _pending.get("cancel_id")
                    if _cid is not None:
                        try:
                            if _pkey == "_q_design_pending":
                                from src.questionnaire.llm_engine import (
                                    cancel_design_request as _cancel_pending_design,
                                )
                            else:
                                from src.experiment_design import (
                                    cancel_design_request as _cancel_pending_design,
                                )
                            _cancel_pending_design(_cid)
                        except Exception:
                            pass
                    _fut = _pending.get("future")
                    if _fut is not None:
                        try:
                            _fut.cancel()
                        except Exception:
                            pass
                    st.session_state.pop(_pkey, None)
                st.session_state.quick_model_id = _qm_picked_id
                st.rerun()
            if _qm_current:
                _qm_meta = next((q for q in _quick_models if q["id"] == _qm_current), None)
                if _qm_meta:
                    if _qm_meta["available"]:
                        st.caption(f"✅ `{_qm_meta['model']}` · {_qm_meta['description']}")
                    else:
                        st.warning("⚠️ 该模型在 `D:\\code\\.env.local` 中未配置完整 BASE_URL/API_KEY/MODEL")
        except Exception as _qm_exc:
            st.caption(f"⚠️ 快捷模型加载失败：{_qm_exc}")
        st.divider()
        output_lang = st.radio(
            "📝 统计报告语言",
            ["zh", "en"],
            format_func=lambda x: "中文 (APA7)" if x == "zh" else "English (APA7)",
            index=0 if st.session_state.get("output_language", "zh") == "zh" else 1,
            key="output_language_toggle",
            horizontal=True,
            help="切换统计报告和论文生成的语言（APA7 格式）。UI 界面保持中文不变。",
        )
        if output_lang != st.session_state.get("output_language"):
            st.session_state.output_language = output_lang
            st.rerun()

        st.divider()
        st.markdown(
            '<p style="font-size:0.85em; font-weight:600;">📊 系统状态</p>',
            unsafe_allow_html=True,
        )
        st.markdown(f"```\n{get_system_status()}\n```")

        st.divider()
        st.markdown(
            '<p style="font-size:0.85em; font-weight:600;">🔍 LLM 调用统计（本会话）</p>',
            unsafe_allow_html=True,
        )
        try:
            from src.llm_gateway import clear_traces, get_trace_summary
            summary = get_trace_summary()
            if summary["total_calls"] == 0:
                st.caption("尚无 LLM 调用")
            else:
                cost = summary.get("total_cost_cny", 0.0)
                cost_str = f"¥{cost:.4f}" if cost > 0 else "¥0（本地/缓存）"
                st.markdown(
                    f"**总调用**：{summary['total_calls']} 次　"
                    f"**总 token**：~{summary['total_tokens']}　"
                    f"**估算成本**：{cost_str}　"
                    f"**平均耗时**：{summary['avg_elapsed_ms']:.0f}ms"
                )
                st.caption(f"按模块：{summary.get('by_module', {})}")
                st.caption(f"按状态：{summary.get('by_status', {})}")
                by_model_cost = summary.get("by_model_cost", {})
                if by_model_cost:
                    cost_lines = "　".join(
                        f"{m}: ¥{c:.4f}" for m, c in by_model_cost.items() if c > 0
                    )
                    if cost_lines:
                        st.caption(f"按模型：{cost_lines}")
                st.caption("ℹ️ 成本=估算 token×公开价格表，仅供参考；本地 ollama 计 0")
                if st.button("🗑 清空统计", key="_clear_llm_traces"):
                    clear_traces()
                    st.rerun()
        except Exception:
            st.caption("（统计模块异常）")

        if st.session_state.env_status:
            es = st.session_state.env_status
            st.divider()
            st.markdown(
                '<p style="font-size:0.85em; font-weight:600;">🩺 环境状态</p>',
                unsafe_allow_html=True,
            )
            semopy_icon = "✅" if es["semopy_ok"] else "⚠️"
            fa_icon = "✅" if es["factor_analyzer_ok"] else "⚠️"
            llm_icon = "✅" if es["llm_ok"] else "💡"
            st.caption(f"{semopy_icon} CFA/SEM  |  {fa_icon} EFA  |  {llm_icon} LLM")

        st.divider()
        if st.button("🔧 运行系统诊断", key="_sidebar_diag", width="stretch"):
            from src.utils.environment_diagnosis import run_full_diagnosis, format_diagnosis_for_streamlit
            _diag = run_full_diagnosis(project_root=Path("."))
            _diag_results = format_diagnosis_for_streamlit(_diag)
            _s = _diag.summary
            on_diagnosis_run(_s["ok"], _s["warning"], _s["missing"] + _s["error"])
            for _r in _diag_results:
                st.write(f"{_r['icon']} {_r['name']}: {_r['detail']}")
            if _diag.all_ok:
                st.success("✅ 系统正常")
            else:
                st.error("部分组件异常，见上方详情")

    # ── 🧹 缓存清理（隐私伦理模块）──
    with st.expander("🧹 缓存清理", expanded=False):
        from src.utils.privacy_ethics import get_cache_dirs, clear_cache
        _cache_dirs = get_cache_dirs()
        if _cache_dirs:
            for _cd in _cache_dirs:
                st.caption(f"• {_cd['label']}：{_cd['size_mb']} MB")
            if st.button("🗑️ 一键清理所有缓存", key="_privacy_clear_cache", width="stretch"):
                _clear_result = clear_cache()
                if _clear_result["cleared"]:
                    st.success(f"✅ 已清理：{', '.join(_clear_result['cleared'])}")
                if _clear_result["errors"]:
                    st.error(f"部分失败：{'; '.join(_clear_result['errors'])}")
        else:
            st.caption("当前无可清理的缓存目录。")

    from src.version import APP_VERSION_LABEL
    st.caption(NON_DIAGNOSTIC_DISCLAIMER)
    st.caption(f"{APP_VERSION_LABEL} · 本地项目存储 · 云端 AI 按需调用")

# ============================================================
# 本科论文向导模式覆盖（v3.3：路由配置表查表分发）
# ============================================================
if st.session_state.undergrad_mode:
    from src.utils.workspace import get_upstream_state as _get_upstream
    from src.upstream.routing import (
        RouteNotFoundError as _RouteNotFoundError,
        resolve_route as _resolve_route,
    )
    _upstream = _get_upstream(st.session_state)
    _phase = _upstream.get("phase", "funnel")
    _tier = _upstream.get("tier", "beginner")

    # v3.7 N6: 断点续读 banner — 仅在当前位置 ≠ 上次位置时显示
    try:
        from src.utils.workspace import (
            get_last_position as _get_last_pos,
            humanize_elapsed as _humanize,
            is_at_last_position as _is_at_last,
        )
        if not _is_at_last(st.session_state):
            _last = _get_last_pos(st.session_state)
            if _last and _last.get("phase"):
                _elapsed = _humanize(_last.get("timestamp", ""))
                _label = _last.get("label", "")
                _bcols = st.columns([5, 1, 1])
                with _bcols[0]:
                    st.info(f"⏯ **上次到这里：{_label}**" + (f" · {_elapsed}" if _elapsed else ""))
                if _bcols[1].button("跳转", key="_resume_jump", type="primary"):
                    _upstream["phase"] = _last["phase"]
                    if _last["phase"] == "funnel":
                        _upstream["current_stage"] = int(_last["step"])
                    if _last["phase"] == "wizard":
                        st.session_state["undergrad_step"] = int(_last["step"])
                    st.rerun()
                if _bcols[2].button("忽略", key="_resume_dismiss"):
                    # 把当前位置写成新 bookmark，下次就对齐了
                    from src.utils.workspace import update_last_position as _ulp
                    _cur_step = int(_upstream.get("current_stage", 1)) if _phase == "funnel" else int(st.session_state.get("undergrad_step", 1) or 1)
                    _ulp(_phase, step=_cur_step, session_state=st.session_state)
                    st.rerun()
    except Exception:
        pass

    try:
        _handler_id = _resolve_route(True, _phase, _tier)
    except _RouteNotFoundError as exc:
        st.error(f"❌ 不支持的路由组合：{exc}")
        st.info("请重置项目或在侧边栏切换设置。")
        st.stop()

    if _handler_id == "funnel_beginner":
        from src.ui.upstream_panel import render_funnel
        render_funnel()
        st.stop()
    elif _handler_id == "funnel_advanced":
        from src.ui.upstream_panel import render_advanced_skip_form
        render_advanced_skip_form()
        st.stop()
    elif _handler_id in ("literature_review_beginner", "literature_review_advanced"):
        from src.ui.literature_review_panel import render_literature_review
        render_literature_review(tier=_tier)
        st.stop()
    elif _handler_id == "wizard":
        from src.ui.undergrad_wizard import render_undergrad_wizard
        render_undergrad_wizard()
        st.stop()
    else:
        st.error(f"❌ 未知 handler_id：{_handler_id}")
        st.stop()

# ============================================================
# 模式1: 数据分析
# ============================================================
if mode == "📈 数据分析":
    # Lazy imports — these modules are heavy (~4s total: scipy, jieba, statsmodels)
    from src.parser.intent_resolver import resolve as resolve_intent
    from src.analysis.runner import run_analysis
    from src.output.formatter import format_result_summary, build_apa7_report, check_effect_size_required
    from src.output.interpretation import generate_interpretation
    from src.ui.renderers import (
        render_assumption, render_result_table, render_charts, prepare_chart_frame,
        render_preprocessing_record, render_missingness_preflight,
        export_html, export_csv, export_excel,
    )
    from src.data.demo_datasets import (
        generate_demo_questionnaire_data,
        generate_demo_experiment_data,
        generate_demo_repeated_measures_data,
        generate_demo_multi_group_data,
        generate_demo_mediation_data,
    )
    from src.ui.undergrad_wizard import (
        render_undergrad_wizard,
        render_common_mistake_warnings,
        render_assumption_failure_guidance,
        render_pii_warning,
    )
    _has_df = st.session_state.df is not None
    _analysis_heading = st.empty()

    def _refresh_analysis_heading():
        render_analysis_header(
            has_data=st.session_state.df is not None,
            has_output=st.session_state.analysis_output is not None, target=_analysis_heading,
        )

    _refresh_analysis_heading()

    # ── 数据上传与状态信息（页面顶部，路由 stop() 前必须先渲染） ──
    # 之前在 sidebar；v3.7.x 移到主区，因为只有数据分析页才需要上传，
    # 也腾出 sidebar 空间留给工作区/语言/全局设置。
    render_analysis_section(
        "01", "数据上传",
        "替换文件前可先查看当前数据。" if _has_df else "导入自己的研究数据，或者先用下方示例熟悉流程。",
    )
    # 兼容尚未提供单控件大小限制的 Streamlit，后端仍会检查文件大小。
    _size_limit = {"max_upload_size": MAX_FILE_SIZE_MB} if "max_upload_size" in _inspect.signature(
        st.file_uploader
    ).parameters else {}
    uploaded_file = st.file_uploader(
        "拖拽文件到此处或点击上传",
        type=["csv", "tsv", "xlsx", "xls", "sav", "json", "jsonl", "docx", "md", "markdown"],
        help=f"单个文件上限 {MAX_FILE_SIZE_MB} MB。支持 CSV / TSV、Excel (.xlsx/.xls)、SPSS (.sav)、jsPsych (.json/.jsonl)、Word 表格 (.docx)、Markdown 表格 (.md)",
        key="file_uploader" + st.session_state.get("_file_uploader_suffix", ""),
        label_visibility="collapsed" if _has_df else "visible",
        **_size_limit,
    )

    from src.ui.data_upload import LARGE_FILE_MB, prepare_upload, render_import_details, upload_error_message
    from src.ui.upload_state import commit_loaded_dataset

    if uploaded_file is not None:
        try:
            candidate = prepare_upload(uploaded_file)
        except Exception as exc:
            reason = upload_error_message(exc, uploaded_file.name)
            st.session_state["_upload_error"] = reason
            suffix = " 已保留当前数据和分析结果。" if _has_df else ""
            st.error(f"❌ 数据加载失败：{reason}{suffix}")
            on_error_display("data_load_failed", "error")
        else:
            if candidate is not None:
                reloading = st.session_state.get("_uploaded_file_identity") == candidate["identity"]
                if reloading and (st.session_state.get("meta") or {}).get("sheet_name") == candidate["meta"].get("sheet_name"):
                    # 本轮提前 rerun 会卸载下方输入控件。只在同一文件同一工作表重新选列时带回草稿。
                    from src.analysis.data_quality import plan_columns
                    old_plan = st.session_state.get("plan")
                    missing = [c for c in plan_columns(old_plan) if c not in candidate["dataframe"].columns]
                    st.session_state["_upload_preview"]["draft"] = (
                        st.session_state.get("request_input", ""), st.session_state.get("ttest_confidence", 0.95), missing,
                    )
                commit_loaded_dataset(st.session_state, **candidate)
                _refresh_analysis_heading()
                try:
                    _autosave_current_workspace(force=True)
                except Exception:
                    st.warning("文件已导入，但工作区自动保存失败。请手动保存工作区。")
                on_data_upload(*candidate["dataframe"].shape, uploaded_file.name.rsplit(".", 1)[-1])
                if snapshot_was_visible or reloading or candidate["identity"][1] > LARGE_FILE_MB * 1024 * 1024:
                    # 移除旧快照和一次性加载按钮。大表导入后立即提供重新选列入口。
                    st.rerun()
    else:
        st.session_state.pop("_upload_preview", None)
        st.session_state.pop("_upload_error", None)

    if not _has_df and st.session_state.df is None:
        st.caption("还没有数据？以下示例为内置练习数据。")
        from src.ui.data_upload import prepare_practice_table

        _practice_tables = [
            ("📋 问卷数据", "sample_survey.csv", "问卷练习数据"),
            ("📊 t 检验数据", "sample_ttest.csv", "两组对比数据"),
            ("🔬 方差分析数据", "sample_anova.csv", "多组对比数据"),
        ]
        for _col, (_label, _name, _description) in zip(st.columns(3), _practice_tables):
            if _col.button(_label, width="stretch", help=_description, key=f"practice_{_name}"):
                try:
                    candidate = prepare_practice_table(_name)
                except Exception as exc:
                    st.error(f"无法载入示例。{upload_error_message(exc, _name)}")
                else:
                    commit_loaded_dataset(st.session_state, **candidate)
                    st.session_state["_pending_table_save"] = True
                    st.rerun()

    if st.session_state.df is not None:
        df = st.session_state.df
        meta = st.session_state.meta or {}
        inspector = st.session_state.inspector

        # ── 数据状态条 ──
        n_rows = df.shape[0] if hasattr(df, "shape") else len(df)
        render_dataset_strip(
            st.session_state.file_name, str(meta.get("source_type") or "").upper(),
            n_rows, df.shape[1],
        )
        render_import_details(meta, df)
        if meta.get("source_type") == "存档" and st.session_state.get("_loaded_params"):
            with st.expander("核对归档时的分析设置", expanded=True):
                render_archive_settings(st.session_state["_loaded_params"])
                st.caption("以上为原档案记录。新分析请在下方重新指定方法和变量。")

        # ── 数据细节（折叠） ──
        info_cols = st.columns(2)
        with info_cols[0]:
            with st.expander("📋 数据预览（前10行）"):
                st.dataframe(df.head(10), width="stretch")
        with info_cols[1]:
            with st.expander("🔤 变量列表"):
                for col, info in inspector.items():
                    type_label = VAR_ROLE_LABELS.get(info["type"], info["type"])
                    missing_info = f" | 缺失: {info['n_missing']}" if info["n_missing"] > 0 else ""
                    st.text(f"[{type_label}] {col} (唯一值: {info.get('n_unique', '?')}{missing_info})")

        # ── SPSS / jamovi 变量属性、值域与计算变量工作台 ──
        from src.ui.data_workbench import render_data_workbench

        def _on_wb_df_updated(new_df, _log_msg):
            from src.data.inspector import inspect_dataframe
            from src.ui.upload_state import clear_analysis_for_table
            st.session_state.df = new_df
            st.session_state.inspector = inspect_dataframe(new_df)
            if isinstance(st.session_state.meta, dict):
                st.session_state.meta = {**st.session_state.meta, "row_count": len(new_df), "col_count": len(new_df.columns)}
            clear_analysis_for_table(st.session_state)
            st.session_state["_pending_table_save"] = True

        render_data_workbench(df, inspector, st.session_state, on_df_updated=_on_wb_df_updated)

        issues = validate_data(df)
        for issue in issues[:3]:
            st.warning(issue)
        if len(issues) > 3:
            with st.expander(f"查看其余 {len(issues) - 3} 条数据检查提示"):
                st.text("\n".join(issues[3:]))

        render_pii_warning(df)

        # ── 交互式图表开关 ──
        has_plotly = True
        try:
            import plotly
        except Exception:
            has_plotly = False
        interactive = st.toggle(
            "✨ 交互式图表",
            value=st.session_state.interactive_charts,
            key="interactive_charts_toggle",
            disabled=not has_plotly,
            help="开启后图表支持缩放、悬停提示和数据筛选。关闭后渲染为静态图，加载更快。",
        )
        if interactive != st.session_state.interactive_charts:
            st.session_state.interactive_charts = interactive
            st.rerun()
        if not has_plotly:
            st.caption("⚠️ 未检测到 Plotly，交互式图表已禁用。")

    if not _has_df and st.session_state.df is not None:
        _refresh_analysis_heading()
    # Keep the method recommender reachable before either quick-entry branch stops rendering.
    with st.expander("🎯 不知道用什么方法？点击这里（方法推荐向导）", expanded=False):
        from src.ui.method_recommender_panel import render_method_recommender_panel
        render_method_recommender_panel()

    # ── 快捷入口路由（上传组件已渲染，此时 stop 不会切断上传入口）──
    quick_entry = st.session_state.get("quick_entry")
    # 路径 B/C：用户进了 quick_entry detail，无论有没有数据都展示 detail
    # （detail 内部会按 df 是否存在切换"参数预填 vs 提示先上传"）
    if quick_entry:
        render_quick_entry_detail()
        st.stop()

    # ── 智能首页：无数据时显示三大快捷入口 ──
    if st.session_state.df is None:
        render_quick_entry_homepage()
        st.stop()

    # ── 方法选择助手 ──
    with st.expander("按研究目的查找方法", expanded=False):
        st.markdown("#### 根据你的研究目的选择")
        helper_q1 = st.selectbox(
            "你的研究目的是什么？",
            ["", "比较两组均值差异", "比较多组均值差异", "分析两个变量的关系",
             "控制第三变量后的相关", "检验前后变化", "检验分布差异（非正态数据）",
             "检验中介/间接效应", "检验调节效应", "探索潜在维度（因素分析）",
             "检验量表信度", "检验类别变量关联"],
            key="helper_goal",
        )
        if helper_q1:
            recommendations = {
                "比较两组均值差异": ("independent_ttest", "独立样本 t 检验"),
                "比较多组均值差异": ("one_way_anova", "单因素方差分析 (One-Way ANOVA)"),
                "分析两个变量的关系": ("pearson_corr", "Pearson 相关分析"),
                "控制第三变量后的相关": ("partial_corr", "偏相关分析"),
                "检验前后变化": ("paired_ttest", "配对样本 t 检验"),
                "检验分布差异（非正态数据）": ("mann_whitney", "Mann-Whitney U 检验"),
                "检验中介/间接效应": ("mediation", "中介效应分析"),
                "检验调节效应": ("moderation", "调节效应分析"),
                "探索潜在维度（因素分析）": ("efa", "探索性因素分析 (EFA)"),
                "检验量表信度": ("cronbach_alpha", "Cronbach's α 信度分析"),
                "检验类别变量关联": ("chi_square", "卡方检验 (χ²)"),
            }
            if helper_q1 in recommendations:
                method_key, method_name = recommendations[helper_q1]
                st.success(f"🎯 推荐：**{method_name}**")
                if st.session_state.df is not None and st.session_state.inspector is not None:
                    inspector = st.session_state.inspector
                    numeric_cols = [c for c, info in inspector.items()
                                   if info.get("type") in ("continuous", "numeric", "float", "int")]
                    cat_cols = [c for c, info in inspector.items()
                                if info.get("type") in ("categorical", "object", "string", "str")]
                    st.caption(f"📊 可用的数值变量：{', '.join(numeric_cols) if numeric_cols else '未检测到'}")
                    st.caption(f"📁 可用的分类变量：{', '.join(cat_cols) if cat_cols else '未检测到'}")

    # ── 推荐方案预填 ──
    from src.ui.state_keys import ANALYSIS_RECIPE_KEY, RECIPE_EXECUTED_KEY
    _recipe = st.session_state.get(ANALYSIS_RECIPE_KEY)
    _recipe_used = False
    if _recipe and not st.session_state.get(RECIPE_EXECUTED_KEY):
        st.info(
            f"🚀 **来自方法推荐的分析方案**: {_recipe.method_zh}\n\n"
            f"变量角色: {', '.join(f'{k}={v}' for k, v in _recipe.variable_roles.items())}\n\n"
            f"置信度: {_recipe.confidence} | 前提检查: {', '.join(_recipe.assumption_checks[:3]) or '无'}"
        )
        _rcol1, _rcol2, _rcol3 = st.columns([2, 2, 2])
        with _rcol1:
            _recipe_used = st.button("✅ 填入推荐方案", type="primary", key="use_recipe_prefill")
        with _rcol2:
            if st.button("✏️ 修改后使用", key="modify_recipe"):
                st.session_state["_recipe_prefill_text"] = f"使用{_recipe.method_zh}分析"
        with _rcol3:
            if st.button("❌ 忽略推荐", key="dismiss_recipe"):
                st.session_state[RECIPE_EXECUTED_KEY] = "dismissed"
                st.rerun()

    if _recipe_used and _recipe:
        # recipe 中的 variable_roles 是角色说明，不是用户数据的真实列名。
        # 只预填方法，让用户明确变量后再走统一的解析与防呆检查。
        st.session_state["_recipe_prefill_text"] = (
            f"使用{_recipe.method_zh}分析；请在这里补充因变量、自变量或分组变量的列名"
        )
    _prefill_text = st.session_state.pop("_recipe_prefill_text", "")
    _upload_draft = st.session_state.get("_upload_preview", {}).pop("draft", None)
    if _prefill_text:
        st.session_state["request_input"] = _prefill_text
    elif _upload_draft:
        _text, _level, _missing = _upload_draft
        st.session_state["request_input"] = "" if _missing else _text
        if _missing:
            st.warning("新表缺少上次分析使用的变量，请重新指定分析需求。")
            st.text("已移除的变量 · " + "、".join(map(str, _missing)))
        elif _text:
            st.caption("已保留同一工作表的分析需求，尚未重新运行。请核对变量和导入范围。")
    elif "request_input" not in st.session_state:
        st.session_state["request_input"] = getattr(st.session_state.get("plan"), "raw_request", "")

    def _invalidate_prepared_snapshot():
        # 下载区在本轮分析之前渲染，在按钮回调中清掉上次准备的旧文件。
        st.session_state.pop("_ws_export_json", None)
        st.session_state.pop("_ws_export_ts", None)

    _ttest_methods = ("independent_ttest", "paired_ttest", "one_sample_ttest")
    _previous_plan = st.session_state.get("plan")
    _previous_ttest = getattr(_previous_plan, "test_type", None) in _ttest_methods
    _previous_level = _previous_plan.confidence_level if _previous_ttest else (_upload_draft[1] if _upload_draft else 0.95)
    _levels = sorted({0.90, 0.95, 0.99, _previous_level})

    def _restore_settings(text, level):
        st.session_state["request_input"] = text
        if level is not None:
            st.session_state["ttest_confidence"] = level

    render_analysis_section("02", "设置分析", "支持「自然语言快查」与「JASP/jamovi 可视化建模」双模态。")
    from src.ui.analysis_studio import render_structured_modeler, render_analysis_results_tabs
    _studio_plan = None
    _tab_nlp, _tab_visual = st.tabs(["💬 自然语言快查", "🧭 可视化建模 (JASP / jamovi)"])
    with _tab_nlp:
        with st.container(border=True, key="psy_analysis_input"):
            request = st.text_area(
                "请输入您的分析需求：",
                placeholder='例如："比较男女生在焦虑量表得分上的差异"\n'
                            '"分析焦虑得分与抑郁得分的相关性"\n'
                            '"比较三个年级在学业成绩上是否存在差异"',
                height=100,
                key="request_input",
            )
            with st.expander("t 检验区间设置"):
                confidence = st.radio(
                    "t 检验置信水平", _levels, index=_levels.index(_previous_level),
                    format_func=lambda value: f"{value * 100:.10g}%", key="ttest_confidence", horizontal=True,
                    help="用于独立样本、配对和单样本 t 检验的均值差与效应量区间。显著性判定阈值不变。",
                )
            action_col, preview_col, clear_col = st.columns(3)
            with action_col:
                analyze_btn = st.button("🔍 开始分析", type="primary", width="stretch",
                                        on_click=_invalidate_prepared_snapshot)
            with preview_col:
                preview_btn = st.button("预览缺失影响", key="preview_missing_rows", width="stretch")
            with clear_col:
                clear_btn = st.button("🗑 清空分析结果", width="stretch", on_click=_invalidate_prepared_snapshot)
            if preview_btn:
                preview_columns = None
                if request.strip():
                    preview_plan = resolve_intent(st.session_state.df, request, col_info=st.session_state.inspector)
                    from src.analysis.data_quality import plan_columns
                    preview_columns = plan_columns(preview_plan)
                    if preview_columns:
                        st.text("当前识别的变量为 " + "、".join(map(str, preview_columns)))
                render_missingness_preflight(st.session_state.df, preview_columns)
    with _tab_visual:
        _studio_plan = render_structured_modeler(st.session_state.df, st.session_state.inspector, session_state=st.session_state)

    if clear_btn:
        from src.ui.analysis_state import detach_wizard_output
        detach_wizard_output(st.session_state)
        st.session_state.analysis_output = None
        st.session_state.plan = None
        st.session_state.pop("_analysis_cache_key", None)
        st.session_state.pop("_confirmed_multi_run", None)
        _autosave_current_workspace(force=True)
        st.rerun()

    # 分析执行（含防呆检查；支持自然语言与可视化建模双入口）
    # 嵌套按钮点击时「开始分析」已复位。仅消费一次针对同一数据、需求和历史的确认。
    _confirmed_multi_run = st.session_state.pop("_confirmed_multi_run", None)
    if (_studio_plan is not None or ((analyze_btn or _confirmed_multi_run) and request.strip())) and st.session_state.df is not None:
        if _studio_plan is not None:
            plan = _studio_plan
        else:
            with st.spinner("正在解析分析需求..."):
                plan = resolve_intent(st.session_state.df, request, col_info=st.session_state.inspector)
                if plan.test_type in _ttest_methods:
                    plan.confidence_level = confidence
                stored_ranges = st.session_state.get("_workspace_item_ranges")
                if isinstance(stored_ranges, dict) and stored_ranges:
                    valid_ranges = {k: v for k, v in stored_ranges.items() if k in st.session_state.df.columns}
                    if valid_ranges and not getattr(plan, "item_ranges", None):
                        plan.item_ranges = valid_ranges

        if plan.ambiguity_score > 0.5 and plan.suggested_followups:
            st.warning("⚠ 分析需求不够明确，请确认以下解析结果：")

        # ── 防呆检查1: 变量类型匹配 ──
        if st.session_state.inspector:
            dv_types = []
            for dv in (plan.dependent_vars or []):
                info = st.session_state.inspector.get(dv, {})
                dv_types.append(info.get("type", "unknown"))
            iv_types = []
            for iv in (plan.independent_vars or []):
                info = st.session_state.inspector.get(iv, {})
                iv_types.append(info.get("type", "unknown"))

            type_check = check_variable_type_match(plan.test_type, dv_types, iv_types)
            if not type_check.passed:
                st.error(f"{type_check.title}\n\n{type_check.message}")
                if type_check.suggested_test_type:
                    st.info(
                        f"💡 建议改用：**{type_check.suggested_test_name}** — "
                        f"在分析需求框中输入相关描述即可自动切换。"
                    )
                st.stop()

        # ── 防呆检查2: 样本量警告 ──
        n_rows = st.session_state.df.shape[0]
        sample_check = check_sample_size(n_rows, plan.test_type)
        if sample_check.severity == "warn":
            st.warning(f"{sample_check.title}\n\n{sample_check.message}")

        # ── 防呆检查3: 多重比较拦截 ──
        from src.analysis.fingerprint import analysis_cache_key
        _cache_key = analysis_cache_key(st.session_state.df, plan)
        _request_key = (_cache_key, request, repr(st.session_state.analysis_history[-10:]))
        if _confirmed_multi_run and _confirmed_multi_run != _request_key:
            st.warning("数据、需求或分析记录已经改变。请重新核对后点击「开始分析」。")
            st.stop()
        multi_check = check_multiple_comparisons(
            st.session_state.analysis_history,
            plan.test_type,
            list(plan.dependent_vars) if hasattr(plan, "dependent_vars") else [],
        )
        if not multi_check.passed and not _confirmed_multi_run:
            st.error(f"{multi_check.title}\n\n{multi_check.message}")
            col_switch, col_ignore = st.columns(2)
            with col_switch:
                new_request = f"使用{multi_check.suggested_test_name}分析{'、'.join(plan.dependent_vars)}"
                if plan.independent_vars:
                    new_request += f"，分组变量为{'、'.join(plan.independent_vars)}"
                st.button(
                    f"🔄 切换为 {multi_check.suggested_test_name}", type="primary", key="switch_multi_method",
                    on_click=st.session_state.__setitem__, args=("request_input", new_request),
                )
            with col_ignore:
                st.button(
                    "▶️ 仍然运行（我了解风险）", key="confirm_multi_run", disabled=not _cache_key,
                    on_click=st.session_state.__setitem__, args=("_confirmed_multi_run", _request_key),
                )
            st.stop()
        if _confirmed_multi_run:
            st.warning("本次按原设置继续运行，未自动添加多重比较校正。")

        # Cache key: data content hash + plan repr。每次真正点击分析时重算内容哈希；
        # 不能用对象 id 代替内容版本，因为清洗器可能原地修改 DataFrame。
        _prev_cache = st.session_state.get("_analysis_cache_key")
        _previous_output = st.session_state.get("analysis_output") or {}
        if (_cache_key and _prev_cache == _cache_key and not _previous_output.get("_workspace_summary")
                and _previous_output.get("_cache_key") == _cache_key):
            output = st.session_state.analysis_output
            st.session_state.plan = output.get("plan") or plan
            st.toast("命中缓存，跳过重复计算", icon="⚡")
        else:
            from src.ui.analysis_state import apply_free_analysis
            with st.spinner("正在执行统计分析..."):
                with AnalysisTimer(plan.test_type):
                    output = run_analysis(st.session_state.df, plan)
                failed = any(err.get("severity") == "error" for err in output.get("errors", []))
                if apply_free_analysis(st.session_state, plan, output):
                    st.session_state["_analysis_cache_key"] = None if failed else _cache_key
                    if not failed and _cache_key:
                        output["_cache_key"] = _cache_key
                else:
                    for err in output.get("errors", []):
                        if err.get("severity") == "error":
                            st.error(err["message"])
                    st.info("本次分析未完成。已保留上次成功的分析设置、结果和下载。")

            # ── 行为感知：记录分析历史（非向导模式） ──
            if not failed and not st.session_state.undergrad_mode:
                history_entry = {
                    "test_type": plan.test_type,
                    "dv": list(plan.dependent_vars) if hasattr(plan, "dependent_vars") else [],
                    "iv": list(plan.independent_vars) if hasattr(plan, "independent_vars") else [],
                }
                st.session_state.analysis_history = [*st.session_state.analysis_history, history_entry]

            if not failed:
                _autosave_current_workspace(force=True)
                try:
                    tag = st.session_state.get("archive_tag", "")
                    report_md = build_apa7_report(output)
                    from src.analysis.runner import analysis_record_settings
                    params = analysis_record_settings(output)
                    arch_result = archive_analysis(
                        st.session_state.df, output, report_md, params,
                        tag=tag, file_name=st.session_state.get("file_name", ""),
                    )
                    st.toast(f"📁 已自动存档: {arch_result['archive_id'][:8]}...", icon="📁")
                except Exception:
                    st.warning("本次结果已生成，但自动归档失败。请下载结果或手动保存工作区。")
    elif analyze_btn and st.session_state.df is None:
        st.error("请先上传数据文件！")
    elif analyze_btn and not request.strip():
        st.error("请输入分析需求！")

    # 分析计划。恢复旧工作区时可能只有结果而缺少计划，保持 plan 明确定义。
    plan = st.session_state.get("plan")
    _saved_request = getattr(plan, "raw_request", "")
    _level_changed = getattr(plan, "test_type", None) in _ttest_methods and plan.confidence_level != confidence
    if (plan is not None and (_saved_request != request.strip() or _level_changed)
            and st.session_state.analysis_output is not None and hasattr(plan, "test_type")):
        _change = "置信水平" if _level_changed else "分析需求"
        st.warning(f"{_change}已修改，尚未重新运行。下方计划、结果和下载仍对应上次分析。")
        st.text(f"上次分析需求 {_saved_request}" if _saved_request else "上次分析使用了界面选定的变量，请核对下方计划。")
        st.button("恢复上次分析需求", key="restore_analysis_request",
                  on_click=_restore_settings, args=(_saved_request, plan.confidence_level if _level_changed else None))
    if plan is not None and hasattr(plan, "test_type"):
        test_name = get_test_name(plan.test_type)
        with st.expander(f"📋 分析计划：{test_name}", expanded=True):
            cols = st.columns(4)
            cols[0].metric("检验方法", test_name)
            cols[1].metric("因变量", ", ".join(plan.dependent_vars) if plan.dependent_vars else "自动选择")
            cols[2].metric("自变量/分组", ", ".join(plan.independent_vars) if plan.independent_vars else "自动选择")
            cols[3].metric("计划置信水平", f"{plan.confidence_level * 100:.10g}%")
            if plan.parsed_keywords:
                st.caption(f"识别关键词：{'、'.join(plan.parsed_keywords)}")
            if plan.ambiguity_score > 0.4:
                st.warning(f"解析置信度较低（{1-plan.ambiguity_score:.0%}），请检查分析计划是否正确。")

    # Pipeline 管理
    with st.expander("📊 分析 Pipeline（保存/复跑）", expanded=False):
        render_pipeline_ui()

    # 分析结果
    if st.session_state.analysis_output is not None:
        output = st.session_state.analysis_output
        df = st.session_state.df

        _refresh_analysis_heading()
        render_analysis_section("03", "结果与检查", "先核对关键统计量，再查看假设、图表和导出选项。")
        render_preprocessing_record(output)

        for err in output.get("errors", []):
            if err["severity"] == "error":
                st.error(f"❌ {err['message']}")
            else:
                st.warning(f"⚠ {err['message']}")
        if any(err.get("severity") == "error" for err in output.get("errors", [])):
            st.info("本次分析未完成。请根据提示修正数据或分析设置后重新运行。")
            st.stop()

        if output.get("_workspace_summary"):
            from src.ui.renderers import render_saved_analysis
            render_saved_analysis(output)
            st.stop()

        # ── 行为感知：多次t检验检测（非向导模式） ──
        if not st.session_state.undergrad_mode:
            history = st.session_state.analysis_history
            recent_ttests = [
                h for h in history[-6:]
                if isinstance(h, dict) and h.get("test_type") in ("independent_ttest", "mann_whitney")
            ]
            if len(recent_ttests) >= 3:
                all_dvs = [tuple(h.get("dv", [])) for h in recent_ttests]
                if len(set(all_dvs)) <= 2:
                    st.markdown("""
                    <div class="error-box">
                    <strong>⚠️ 检测到多次两两t检验！</strong><br>
                    你在短时间内进行了 {} 次独立样本t检验，且使用的因变量高度重叠。<br>
                    多次两两比较会<strong>累积一类错误概率</strong>（每次检验5%的错误风险）。<br>
                    <strong>建议：</strong>如果你的分组有3组或以上，请改用<strong>单因素ANOVA + 事后检验</strong>
                    （Tukey HSD 或 Bonferroni 校正）。<br>
                    <em>输入"单因素方差分析"即可切换分析方法。</em>
                    </div>
                    """.format(len(recent_ttests)), unsafe_allow_html=True)

        # ── 相关分析后续建议 ──
        if plan is not None and plan.test_type in ("pearson_corr", "spearman_corr", "partial_corr"):
            result = output.get("result")
            if result is not None and hasattr(result, "corr_matrix") and result.corr_matrix is not None:
                cm = result.corr_matrix
                vals = cm.values if hasattr(cm, "values") else cm
                import numpy as np
                high_corr = np.any(np.triu(np.abs(vals) > 0.5, k=1))
                n_vars = cm.shape[0] if hasattr(cm, "shape") else len(vals)
                if high_corr and n_vars >= 3:
                    st.markdown("""
                    <div class="info-box">
                    <strong>💡 发现了较强的相关关系！</strong><br>
                    你的变量间存在 |r| > 0.5 的相关。如果你想进一步探究：<br>
                    🔗 <strong>中介分析</strong>：一个变量是否通过另一个变量影响第三个变量？<br>
                    🔗 <strong>调节分析</strong>：某个变量是否会加强/减弱另两个变量间的关系？<br>
                    可切换到上方「🧭 可视化建模」直接配置 PROCESS 中介或调节模型。
                    </div>
                    """, unsafe_allow_html=True)

        render_analysis_results_tabs(
            output, df, plan,
            format_result_summary=format_result_summary,
            render_result_table=render_result_table,
            render_assumption=render_assumption,
            render_preprocessing_record=render_preprocessing_record,
            render_common_mistake_warnings=render_common_mistake_warnings,
            render_assumption_failure_guidance=render_assumption_failure_guidance,
            prepare_chart_frame=prepare_chart_frame,
            render_charts=render_charts,
            generate_interpretation=generate_interpretation,
            check_effect_size_required=check_effect_size_required,
            export_html=export_html,
            export_csv=export_csv,
            export_excel=export_excel,
            build_homework_package=_build_homework_package,
            file_name=st.session_state.get("file_name") or "data.csv",
        )

    st.divider()
    st.caption("💡 提示：支持自然语言快查与 JASP/jamovi 风格可视化建模，并自动同步生成 R / Python 复现代码。")


# ============================================================
# 实验设计
# ============================================================
elif mode == "🧪 实验设计":
    from src.ui.experiment_design_ui import render_experiment_design_ui
    render_experiment_design_ui()

# ============================================================
# 模式2: 问卷设计
# ============================================================
elif mode == "📋 问卷设计":
    from src.ui.questionnaire_panel import render_questionnaire_page
    render_questionnaire_page()

# ============================================================
# 模式4: 论文写作
# ============================================================
elif mode == "📝 论文写作":
    from src.paper_writer import PaperEngine
    from src.ui.paper_writing_ui import render_paper_writing_ui
    _paper_tab_write, _paper_tab_preview, _paper_tab_evidence = st.tabs(["✍️ 写作", "📄 预览与导出", "📚 证据表"])
    with _paper_tab_write:
        render_paper_writing_ui()
    with _paper_tab_preview:
        try:
            from src.ui.paper_preview_panel import render_paper_preview, render_export_panel
            from src.ui.export_gate import render_export_gate
            from src.ui.state_keys import PAPER_BUNDLE_KEY
            _bundle = st.session_state.get(PAPER_BUNDLE_KEY)
            if _bundle is not None:
                render_paper_preview(_bundle)
                st.divider()
                if render_export_gate(st.session_state):
                    render_export_panel(_bundle)
            elif st.session_state.paper_engine.state.generated_sections:
                from src.ui.paper_actions import render_draft_download, render_draft_preview
                _engine = st.session_state.paper_engine
                st.subheader("写作页初稿")
                if _engine.state.draft_outdated:
                    st.warning("写作资料已修改，当前展示的是上次生成的初稿。")
                render_draft_download(st, _engine, panel=True)
                render_draft_preview(st, _engine.assemble_manuscript())
            else:
                st.info("暂无论文草稿。请先在「写作」标签页中生成论文内容。")
        except Exception as _paper_prev_err:
            st.error(f"预览面板加载失败：{_paper_prev_err}")
    with _paper_tab_evidence:
        try:
            from src.ui.evidence_table_panel import render_evidence_table_panel
            render_evidence_table_panel(st.session_state)
        except Exception as _evi_err:
            st.error(f"证据表加载失败：{_evi_err}")

# ============================================================
# 📚 文献与选题（合并：选题漏斗 + 文献雷达 + 文献审核）
# ============================================================
elif mode == "📚 文献与选题":
    from src.ui.literature_entry_panel import render_literature_entry_panel
    render_literature_entry_panel()


# ============================================================
# v4.9: 📦 交付包导出
# ============================================================
elif mode == "📦 交付包导出":
    st.title("📦 研究交付包导出中心")
    st.caption("查看交付内容清单、导出前检查、选择导出模式（简版/标准版/完整版）。")

    # --- 导出前隐私预检 ---
    from src.utils.privacy_ethics import export_pre_check, DATA_GOVERNANCE_NOTICE
    from src.ui.export_gate import analysis_privacy_text
    with st.expander("📋 数据治理声明", expanded=False):
        st.info(DATA_GOVERNANCE_NOTICE)

    # 对 session 中已有分析结果做敏感信息扫描
    _export_text_parts = []
    if st.session_state.get("analysis_output"):
        _export_text_parts.append(analysis_privacy_text(st.session_state["analysis_output"]))
    _paper_bundle = st.session_state.get("paper_bundle")
    if _paper_bundle is not None:
        _export_text_parts.append(str(_paper_bundle))
    if _export_text_parts:
        _pre_check_result = export_pre_check("\n".join(_export_text_parts), source="交付包")
        on_privacy_precheck(
            _pre_check_result.get("high_count", 0),
            _pre_check_result.get("medium_count", 0),
            _pre_check_result["safe"],
        )
        if not _pre_check_result["safe"]:
            st.error(
                f"⚠️ 隐私预检发现 {_pre_check_result.get('blocking_count', _pre_check_result['high_count'])} 项高风险敏感信息"
                f"（共 {_pre_check_result['total_count']} 项）。正式交付已阻止，请先检查并脱敏。"
            )
            with st.expander("查看详情"):
                for _f in _pre_check_result["findings"]:
                    _sev_icon = "🔴" if _f.severity == "high" else "🟡"
                    st.markdown(f"{_sev_icon} **{_f.pattern_type}** — 位置: {_f.location} — 样本: `{_f.masked_sample}`")
        else:
            st.success("✅ 隐私预检通过，未发现高风险敏感信息。")

    try:
        from src.ui.deliverable_center_panel import render_deliverable_center_panel
        render_deliverable_center_panel(st.session_state)
    except Exception as _del_err:
        st.error(f"交付包导出面板加载失败：{_del_err}")

# ============================================================
# v5.1: 🗂️ 模板中心
# ============================================================
elif mode == "🗂️ 模板中心":
    try:
        from src.ui.template_center_panel import render_template_center_page
        render_template_center_page()
    except Exception as _tpl_err:
        st.error(f"模板中心加载失败：{_tpl_err}")
        on_error_display("template_center_load_failed", "error")
else:
    # s927-59: 路由兜底——PAGE_MODES 与路由分支漂移（链外 mode）时回默认页，不静默空白
    import logging
    logging.getLogger("psy.app.route").warning("app.py 路由链外 mode=%r，回默认页", mode)
    st.session_state.app_mode = "📈 数据分析"
    st.rerun()


