"""Shared visual landmarks for the local research workbench."""

from html import escape

import streamlit as st


def render_workspace_identity() -> None:
    st.markdown(
        """
        <div class="psy-workspace-brand">
          <span class="psy-workspace-brand__mark" aria-hidden="true">Ψ</span>
          <div><strong>心理学研究工具</strong><span>Psy Analysis · 研究工作台</span></div>
        </div>
        <p class="psy-workspace-context">本地研究项目 · 非临床诊断</p>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_header(*, has_data: bool, has_output: bool, target=None) -> None:
    step = 3 if has_output else 2 if has_data else 1
    stages = [("准备数据", "上传文件或打开示例"), ("设置分析", "选方法，确认变量"), ("核对结果", "检查假设，导出报告")]
    steps_html = ""
    for index, (name, hint) in enumerate(stages, 1):
        state = "is-active" if index == step else "is-done" if index < step else ""
        current = ' aria-current="step"' if index == step else ""
        steps_html += (
            f'<li class="{state}"{current}><span class="psy-analysis-flow__number" aria-hidden="true">'
            f'{index:02}</span><div><strong>{name}</strong><span>{hint}</span></div></li>'
        )
    (st if target is None else target).markdown(
        f"""
        <header class="psy-analysis-hero">
          <div class="psy-analysis-hero__copy">
            <p class="psy-analysis-hero__eyebrow">研究工作台 / 统计分析</p>
            <h1>数据分析</h1>
            <p>从研究数据出发。选择方法、核对结果，再导出可追溯的统计报告。</p>
          </div>
          <svg class="psy-analysis-hero__plot" aria-hidden="true" viewBox="0 0 242 108" fill="none">
            <path d="M18 14v78h208 M18 30h208M18 51h208M18 72h208M45 14v78m34-78v78m34-78v78m34-78v78m34-78v78m34-78v78"
              stroke="#8cc3ba" stroke-opacity=".29"/>
            <path d="M22 81c32-1 47-22 75-20s44-31 74-27 31-13 54-18" stroke="#9de4d2" stroke-width="2.1"/>
            <path d="M22 89c32-1 47-19 75-17s44-31 74-23 31-19 54-22V7c-23 2-24 17-54 15s-47 28-74 26-43 24-75 24z"
              fill="#79bfb1" fill-opacity=".22"/>
            <circle cx="48" cy="74" r="3.7" fill="#f5c283"/>
            <circle cx="82" cy="61" r="3.7" fill="#bcdfd3"/>
            <circle cx="116" cy="55" r="3.7" fill="#f5c283"/>
            <circle cx="150" cy="36" r="3.7" fill="#bcdfd3"/>
            <circle cx="184" cy="30" r="3.7" fill="#f5c283"/>
            <circle cx="216" cy="21" r="3.7" fill="#bcdfd3"/>
          </svg>
        </header>
        <ol class="psy-analysis-flow" aria-label="分析步骤">{steps_html}</ol>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_section(index: str, title: str, hint: str) -> None:
    st.markdown(
        f"""
        <div class="psy-analysis-section">
          <span aria-hidden="true">{escape(index)}</span>
          <div><h2>{escape(title)}</h2><p>{escape(hint)}</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_strip(file_name: str | None, source: str, rows: int, columns: int) -> None:
    st.markdown(
        f"""
        <section class="psy-dataset-strip" aria-label="当前数据" role="status" aria-live="polite" aria-atomic="true">
          <div class="psy-dataset-strip__source">
            <span>当前数据 · 已加载</span>
            <strong>{escape(str(file_name or "未命名数据"))}</strong>
          </div>
          <dl class="psy-dataset-strip__facts">
            <div><dt>行数</dt><dd>{rows:,}</dd></div>
            <div><dt>变量</dt><dd>{columns:,}</dd></div>
            <div><dt>格式</dt><dd>{escape(source or "未知")}</dd></div>
          </dl>
        </section>
        """,
        unsafe_allow_html=True,
    )
