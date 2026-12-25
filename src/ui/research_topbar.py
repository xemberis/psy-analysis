"""顶部统一研究状态条：当前研究概况 + 全局「本科 / 硕博」模式切换 + 论文就绪度雷达（#N20 复活）。"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.upstream.tier import ResearchTier, get_active_tier, set_active_tier
from src.utils.readiness_scorer import compute_readiness


def render_research_topbar(session_state: Any = None) -> None:
    """在主工作区顶部渲染紧凑的研究状态栏与本硕双模式开关。"""
    if session_state is None:
        session_state = st.session_state

    df = session_state.get("df")
    file_name = session_state.get("file_name") or "未加载数据"
    tier = get_active_tier(session_state)
    readiness = compute_readiness(session_state)

    with st.container(border=True):
        c_info, c_tier, c_ready = st.columns([2.2, 1.5, 1.3])
        with c_info:
            if df is not None and hasattr(df, "shape"):
                st.caption(f"📊 当前数据：**{file_name}**（{df.shape[0]} 行 × {df.shape[1]} 列）")
            else:
                st.caption("🧭 尚未载入数据 · 可从「模板中心」「问卷清洗」或「数据分析」导入")
        with c_tier:
            tier_label = "🎓 本科引导模式" if tier != ResearchTier.ADVANCED else "🔬 硕博科研模式"
            options = ["🎓 本科引导模式", "🔬 硕博科研模式"]
            picked = st.radio(
                "全局研究模式",
                options,
                index=options.index(tier_label),
                horizontal=True,
                label_visibility="collapsed",
                key="_global_research_tier_radio",
            )
            new_tier = ResearchTier.ADVANCED if "硕博" in picked else ResearchTier.BEGINNER
            if new_tier != tier:
                set_active_tier(session_state, new_tier)
                st.rerun()
        with c_ready:
            grade_icon = {"未就绪": "🔴", "基本就绪": "🟡", "接近完成": "🟢", "可提交前检查": "✅"}.get(readiness.grade, "⚪")
            with st.expander(f"{grade_icon} 就绪度 {readiness.total_score:.0f}/100（{readiness.grade}）", expanded=False):
                from src.ui.project_status_panel import render_project_status_panel
                render_project_status_panel(session_state)
