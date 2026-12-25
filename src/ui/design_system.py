"""Psy-Analysis 全局设计系统：颜色、排版、间距与 Streamlit 组件外观。"""

from __future__ import annotations

import streamlit as st


DESIGN_SYSTEM_CSS = """
<style>
:root {
    --psy-font-sans: "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    --psy-bg: #f3f6f5;
    --psy-surface: #ffffff;
    --psy-surface-soft: #f1f4f7;
    --psy-sidebar: #eaf0ee;
    --psy-text: #172033;
    --psy-text-muted: #5c687a;
    --psy-border: #dce2ea;
    --psy-border-strong: #c7d0dc;
    --psy-primary: #176653;
    --psy-primary-hover: #104c3e;
    --psy-primary-soft: #e5f1ec;
    --psy-success: #287a5a;
    --psy-success-soft: #e9f5ef;
    --psy-warning: #9a6515;
    --psy-warning-soft: #fff6df;
    --psy-danger: #a43b45;
    --psy-danger-soft: #fbecef;
    --psy-info: #275f8c;
    --psy-info-soft: #eaf3fa;
    --psy-focus: #1167a5;
    --psy-radius-sm: 8px;
    --psy-radius-md: 12px;
    --psy-radius-lg: 16px;
    --psy-shadow-sm: 0 1px 2px rgba(23, 32, 51, .05);
    --psy-shadow-md: 0 8px 24px rgba(23, 32, 51, .08);
}

html, body, [class*="css"], .stApp {
    font-family: var(--psy-font-sans);
}

.stApp,
[data-testid="stAppViewContainer"] {
    color: var(--psy-text);
    background: var(--psy-bg);
}

[data-testid="stHeader"] {
    background: rgba(243, 246, 245, .94);
    border-bottom: 1px solid rgba(220, 226, 234, .72);
    backdrop-filter: blur(12px);
}

[data-testid="stAppDeployButton"] { display: none; }

[data-testid="stMainBlockContainer"] {
    max-width: 1280px;
    padding: 2.1rem clamp(1rem, 3.45vw, 3rem) 6rem;
}

[data-testid="stMainBlockContainer"] h1 {
    margin: 0 0 .45rem;
    color: var(--psy-text);
    font-size: clamp(2rem, 2.6vw, 2.5rem);
    line-height: 1.18;
    letter-spacing: -.025em;
}

[data-testid="stMainBlockContainer"] h2 {
    margin: 1.8rem 0 .65rem;
    color: var(--psy-text);
    font-size: clamp(1.45rem, 2vw, 1.75rem);
    line-height: 1.28;
    letter-spacing: -.015em;
}

[data-testid="stMainBlockContainer"] h3 {
    margin: 1.35rem 0 .5rem;
    color: var(--psy-text);
    font-size: clamp(1.15rem, 1.6vw, 1.35rem);
    line-height: 1.35;
}

[data-testid="stMainBlockContainer"] h4,
[data-testid="stMainBlockContainer"] h5 {
    color: var(--psy-text);
    line-height: 1.4;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    line-height: 1.68;
}

[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--psy-text-muted) !important;
    opacity: 1 !important;
    font-size: .84rem;
    line-height: 1.55;
}

a { color: var(--psy-primary); }
hr { border-color: var(--psy-border) !important; margin: 1.65rem 0 !important; }

/* Sidebar: keep the research path scannable and visually quieter than content. */
[data-testid="stSidebar"] {
    min-width: 262px;
    max-width: 262px;
    background: var(--psy-sidebar);
    border-right: 1px solid var(--psy-border);
}

[data-testid="stSidebar"][aria-expanded="false"] {
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    border-right: 0;
}

[data-testid="stSidebarContent"] {
    padding: .3rem .65rem 1.5rem;
}

[data-testid="stSidebar"] h1 {
    margin: 0 0 .8rem;
    color: var(--psy-text);
    font-size: 1.28rem;
    line-height: 1.35;
    letter-spacing: -.01em;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #445166;
    font-size: .82rem;
    font-weight: 650;
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] {
    gap: .2rem;
    width: 100% !important;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    width: 100%;
    min-height: 40px;
    padding: .42rem .6rem;
    border: 1px solid transparent;
    border-radius: var(--psy-radius-sm);
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
    background: rgba(255, 255, 255, .72);
    border-color: var(--psy-border);
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) {
    color: #174e42;
    background: #d9ebe3;
    border-color: #adcdc0;
    box-shadow: inset 3px 0 #176653;
    font-weight: 650;
}

/* Buttons and controls share one ergonomic 44px rhythm. */
.stButton > button,
.stDownloadButton > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"],
button[kind="formSubmit"] {
    min-height: 44px;
    padding: .58rem 1rem;
    border-radius: var(--psy-radius-sm);
    font-weight: 650;
    line-height: 1.25;
    box-shadow: none;
    transition: border-color .16s ease, background-color .16s ease, box-shadow .16s ease, transform .16s ease;
}

[data-testid="stBaseButton-primary"] {
    color: #ffffff;
    background: var(--psy-primary);
    border: 1px solid var(--psy-primary);
}

[data-testid="stBaseButton-primary"]:hover {
    color: #ffffff;
    background: var(--psy-primary-hover);
    border-color: var(--psy-primary-hover);
    box-shadow: 0 5px 14px rgba(31, 91, 131, .18);
}

[data-testid="stBaseButton-secondary"] {
    color: #28364a;
    background: var(--psy-surface);
    border: 1px solid var(--psy-border-strong);
}

[data-testid="stBaseButton-secondary"]:hover {
    color: var(--psy-primary);
    background: #fafdff;
    border-color: #8eafc5;
}

[data-testid="stBaseButton-primary"]:active,
[data-testid="stBaseButton-secondary"]:active {
    transform: translateY(1px);
}

input, textarea, [data-baseweb="select"] > div {
    min-height: 44px;
    color: var(--psy-text) !important;
    background: var(--psy-surface) !important;
    border-color: var(--psy-border-strong) !important;
    border-radius: var(--psy-radius-sm) !important;
}

input:hover, textarea:hover, [data-baseweb="select"] > div:hover {
    border-color: #8eafc5 !important;
}

/* Upload is a clear task surface rather than a low-contrast grey strip. */
[data-testid="stFileUploaderDropzone"] {
    min-height: 108px;
    padding: 1.15rem;
    background: var(--psy-surface);
    border: 1.5px dashed #9bb7ca;
    border-radius: var(--psy-radius-md);
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: #f8fbfd;
    border-color: var(--psy-primary);
}

/* Cards, expanders, alerts and tabs use a restrained surface hierarchy. */
[data-testid="stExpander"] {
    overflow: hidden;
    background: rgba(255, 255, 255, .72);
    border: 1px solid var(--psy-border);
    border-radius: var(--psy-radius-sm);
    box-shadow: var(--psy-shadow-sm);
}

[data-testid="stExpander"] summary {
    min-height: 44px;
    padding: .68rem .8rem;
    font-weight: 600;
}

[data-testid="stAlert"] {
    border: 1px solid #c8dae8;
    border-radius: var(--psy-radius-sm);
    box-shadow: none;
}

[data-testid="stAlertContentInfo"] { color: #244f70; }

[data-testid="stHorizontalBlock"] {
    gap: 1rem;
}

[data-testid="stColumn"] > div:has(> [data-testid="stVerticalBlock"]) {
    min-width: 0;
}

[data-testid="stTabs"] [role="tablist"] {
    gap: .35rem;
    border-bottom: 1px solid var(--psy-border);
}

[data-testid="stTabs"] [role="tab"] {
    min-height: 44px;
    padding: .6rem .85rem;
    color: var(--psy-text-muted);
}

[data-testid="stTabs"] [aria-selected="true"] {
    color: var(--psy-primary);
    font-weight: 700;
}

.error-box, .warning-box, .info-box, .success-box {
    padding: 1rem 1.1rem;
    margin: .65rem 0 1rem;
    border: 1px solid var(--psy-border);
    border-left-width: 4px;
    border-radius: var(--psy-radius-sm);
    box-shadow: var(--psy-shadow-sm);
}
.error-box { color: #722a32; background: var(--psy-danger-soft); border-left-color: var(--psy-danger); }
.warning-box { color: #68470f; background: var(--psy-warning-soft); border-left-color: var(--psy-warning); }
.info-box { color: #244f70; background: var(--psy-info-soft); border-left-color: var(--psy-info); }
.success-box { color: #205f47; background: var(--psy-success-soft); border-left-color: var(--psy-success); }

.onboarding-step {
    padding: .65rem 0;
    border-bottom: 1px solid var(--psy-border);
}
.onboarding-step:last-child { border-bottom: 0; }
.tooltip { position: relative; display: inline-block; border-bottom: 1px dotted #7a8798; cursor: help; }

.psy-hero {
    padding: clamp(1.35rem, 3vw, 2.2rem);
    margin: .25rem 0 1.25rem;
    color: var(--psy-text);
    background: linear-gradient(135deg, #f5f8fb 0%, #e9f1f6 100%);
    border: 1px solid #cedee9;
    border-left: 5px solid var(--psy-primary);
    border-radius: var(--psy-radius-lg);
    box-shadow: var(--psy-shadow-md);
}
.psy-hero h1, .psy-hero h2, .psy-hero h3 { margin-top: 0 !important; }
.psy-hero h1 { font-size: clamp(1.55rem, 3vw, 2.05rem) !important; line-height: 1.35 !important; }
.psy-hero__eyebrow {
    display: inline-block;
    margin-bottom: .45rem;
    color: var(--psy-primary);
    font-size: .78rem;
    font-weight: 750;
    letter-spacing: .08em;
}
.psy-hero__lead { max-width: 62ch; margin: 0 0 .9rem; font-size: 1.03rem; line-height: 1.72; }
.psy-hero__meta { color: var(--psy-text-muted); font-size: .9rem; line-height: 1.7; }
.psy-hero--info { background: linear-gradient(135deg, #f5f9fc 0%, #eaf3f8 100%); }
.psy-hero--success { background: linear-gradient(135deg, #f2f8f5 0%, #e7f3ed 100%); border-color: #c8e0d4; border-left-color: var(--psy-success); }
.psy-hero--warning { background: linear-gradient(135deg, #fffaf0 0%, #fff3d8 100%); border-color: #ead9af; border-left-color: var(--psy-warning); }

.psy-choice-card {
    min-height: 20rem;
    padding: 1.2rem;
    color: var(--psy-text);
    background: var(--psy-surface);
    border: 1px solid var(--psy-border);
    border-top: 4px solid var(--psy-primary);
    border-radius: var(--psy-radius-md);
    box-shadow: var(--psy-shadow-sm);
}
.psy-choice-card--success { border-top-color: var(--psy-success); }
.psy-choice-card--neutral { border-top-color: #68778b; }
.psy-choice-card h3 { margin-top: 0 !important; }
.psy-choice-card__lead, .psy-panel-copy { color: var(--psy-text-muted); font-size: .9rem; line-height: 1.65; }

.psy-score-badge {
    padding: .6rem .8rem;
    margin: .25rem 0;
    color: var(--psy-text-muted);
    text-align: center;
    background: var(--psy-surface-soft);
    border: 1px solid var(--psy-border-strong);
    border-radius: var(--psy-radius-sm);
}
.psy-score-badge span { font-size: .82rem; }
.psy-score-badge--success { color: #205f47; background: var(--psy-success-soft); border-color: #b9d8c9; }
.psy-score-badge--warning { color: #68470f; background: var(--psy-warning-soft); border-color: #ead8a8; }
.psy-score-badge--danger { color: #722a32; background: var(--psy-danger-soft); border-color: #e6c0c5; }

.psy-next-step {
    padding: .75rem .8rem;
    margin: .25rem 0 .6rem;
    color: #29455d;
    background: var(--psy-primary-soft);
    border: 1px solid #c5d8e5;
    border-radius: var(--psy-radius-sm);
    line-height: 1.55;
}
.psy-next-step strong { display: block; color: var(--psy-primary); font-size: .83rem; }
.psy-next-step span { display: block; margin-top: .18rem; color: #536477; font-size: .77rem; }

.psy-stepper {
    min-height: 44px;
    padding: .65rem .3rem;
    color: var(--psy-text-muted);
    text-align: center;
    border-bottom: 3px solid var(--psy-border-strong);
}
.psy-stepper--active { color: var(--psy-primary); border-bottom-color: var(--psy-primary); }
.psy-stepper--complete { color: var(--psy-success); border-bottom-color: var(--psy-success); }
.psy-wizard-steps {
    display: flex !important; flex-wrap: wrap; list-style: none !important; gap: .25rem;
    padding: 0 !important; margin: 0 !important;
}
.psy-wizard-steps .psy-stepper {
    flex: 1 0 auto; margin: 0 !important; font-size: .84rem; white-space: nowrap;
}
.psy-wizard-steps .psy-stepper--active { background: #e6f2ec; font-weight: 700; }

code, [data-testid="stCode"] {
    border-radius: var(--psy-radius-sm);
}

/* Data analysis workbench: landmarks mirror the three actual workflow states. */
.psy-workspace-brand {
    display: flex; align-items: center; gap: .7rem;
    padding: .15rem 0 .55rem;
}
.psy-workspace-brand__mark {
    display: grid; place-items: center; flex: 0 0 2.55rem; height: 2.55rem;
    border-radius: 12px; background: #123c36; color: #d9f0e5;
    font-family: Georgia, serif; font-size: 1.55rem;
}
.psy-workspace-brand strong { display: block; color: #112e2a; font-size: 1.035rem; line-height: 1.35; }
.psy-workspace-brand div > span { display: block; color: #3f5d55; font-size: .72rem; line-height: 1.5; }
[data-testid="stMarkdownContainer"] .psy-workspace-context {
    color: #42615a; font-size: .77rem; margin: 0 0 .25rem !important;
}
.psy-analysis-hero {
    position: relative; display: grid; grid-template-columns: minmax(0, 1fr) minmax(7rem, 15rem);
    align-items: center; gap: 1rem; overflow: hidden;
    padding: clamp(1.25rem, 3.2vw, 2.25rem);
    border: 1px solid #183c3a; border-radius: 20px;
    background: linear-gradient(117deg, #122c34 5%, #173f3c 70%, #1e564f);
    box-shadow: 0 14px 32px rgba(24, 60, 53, .15);
}
.psy-analysis-hero h1 {
    color: #f6fbf9 !important; margin: 0 0 .44rem !important; padding: 0 !important;
    font-size: clamp(2.05rem, 4vw, 3.22rem) !important;
}
.psy-analysis-hero p { color: #d5e7e2; margin: 0; max-width: 44ch; font-size: clamp(.92rem, 1.4vw, 1.04rem); }
.psy-analysis-hero p.psy-analysis-hero__eyebrow { color: #a8d9c7; font-size: .77rem; font-weight: 700; letter-spacing: .09em; margin: 0 0 .44rem; }
.psy-analysis-hero__plot { width: min(100%, 15rem); margin: 0; }
.psy-analysis-flow {
    display: grid !important; width: 100% !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .6rem;
    list-style: none !important; padding: 0 !important; margin: .78rem 0 0 !important;
}
.psy-analysis-flow li {
    min-width: 0; display: flex; gap: .6rem; align-items: center; margin: 0 !important;
    padding: .75rem .78rem; border: 1px solid #d5e0db; border-radius: 12px; background: #fff;
}
.psy-analysis-flow li.is-active { background: #e6f2ec; border-color: #8dbfae; box-shadow: inset 0 -3px #176653; }
.psy-analysis-flow li.is-done { background: #f3f8f5; }
.psy-analysis-flow strong { display: block; font-size: .88rem; color: #19352e; }
.psy-analysis-flow li div > span { display: block; color: #4f665e; font-size: .76rem; line-height: 1.45; }
.psy-analysis-flow__number {
    display: grid; place-items: center; flex: 0 0 2rem; width: 2rem; height: 2rem;
    color: #255448; background: #eaf0ed; border-radius: 8px;
    font-size: .78rem; font-weight: 700; font-variant-numeric: tabular-nums;
}
.psy-analysis-flow li.is-active .psy-analysis-flow__number { color: white; background: #176653; }
.psy-analysis-section {
    display: flex; gap: .7rem; align-items: flex-start; margin: .66rem 0 .05rem;
}
.psy-analysis-section > span {
    display: grid; place-items: center; flex: 0 0 2.15rem; height: 2.15rem;
    color: #1b594b; background: #e2eee9; border: 1px solid #c9ded4;
    font-size: .83rem; font-weight: 700; border-radius: 8px;
}
.psy-analysis-section h2 {
    margin: 0 0 .2rem !important; padding: 0 !important; font-size: clamp(1.2rem, 2vw, 1.5rem) !important;
}
.psy-analysis-section p { margin: 0; color: #4e625c; font-size: .88rem; }
.psy-dataset-strip {
    display: flex; gap: 1rem; flex-wrap: wrap; justify-content: space-between; align-items: center;
    padding: .9rem 1rem; background: #fff; border: 1px solid #c6ddd2; border-left: 4px solid #258369;
    border-radius: 12px;
}
.psy-dataset-strip__source { min-width: 0; max-width: 100%; }
.psy-dataset-strip__source span { display: block; color: #286250; font-size: .77rem; font-weight: 700; }
.psy-dataset-strip__source strong { display: block; overflow-wrap: anywhere; color: #19352e; font-size: .96rem; }
.psy-dataset-strip__facts { display: flex; gap: clamp(.75rem, 2vw, 1.45rem); flex-wrap: wrap; margin: 0; }
.psy-dataset-strip__facts dt { font-size: .75rem; color: #4f665e; }
.psy-dataset-strip__facts dd { margin: 0; color: #19352e; font-weight: 700; font-variant-numeric: tabular-nums; }
[class*="st-key-psy_task_"] {
    height: 100%; border-color: #d2e2dc !important; background: #fff;
    box-shadow: var(--psy-shadow-sm); border-radius: 15px !important;
}
[class*="st-key-psy_task_"] [data-testid="stCaptionContainer"] { min-height: 2.65em; }
.psy-task-copy { min-height: 6.8rem; }
.psy-task-copy h3 { margin: .36rem 0 .22rem !important; padding: 0 !important; font-size: 1.13rem !important; }
.psy-task-copy p { margin: .16rem 0 .2rem; color: #4f665e; font-size: .88rem; }
.psy-task-copy__method {
    display: inline-block; padding: .13rem .42rem; color: #215a4c;
    background: #e6f1ec; border-radius: 5px; font-size: .7rem; font-weight: 700; line-height: 1.5;
}
.st-key-psy_results_card, .st-key-psy_analysis_input {
    background: #fff; border-color: #c6ddd2 !important; border-radius: 15px !important;
}
.st-key-psy_results_card [data-testid="stMetricValue"] { color: #164b3f; font-variant-numeric: tabular-nums; }

/* Compact laptop and narrow-screen ergonomics. */
@media (max-width: 1200px) {
    [data-testid="stMainBlockContainer"] { padding: 2rem 2rem 6rem; }
}

@media (max-width: 900px) {
    .psy-wizard-steps .psy-stepper:not([aria-current]) { display: none; }
    [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 5rem; }
    [data-testid="stMainBlockContainer"] h1 { font-size: 1.9rem; }
    [data-testid="stMainBlockContainer"] h2 { font-size: 1.45rem; }
    [data-testid="stHorizontalBlock"] { gap: .75rem; flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: min(100%, 16rem) !important;
        flex: 1 1 16rem !important;
    }
    .psy-hero { padding: 1.2rem; border-radius: var(--psy-radius-md); }
    .psy-choice-card { min-height: 0; }
}

@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { padding-inline: .75rem; }
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] { width: 100%; }
    [data-testid="stFileUploaderDropzone"] { min-height: 96px; padding: .85rem; }
    .psy-analysis-hero { grid-template-columns: minmax(0, 1fr); gap: 0; border-radius: 14px; }
    .psy-analysis-hero__plot { display: none; }
    .psy-analysis-flow { gap: .3rem; }
    .psy-analysis-flow li { flex-direction: column; align-items: flex-start; gap: .3rem; padding: .5rem; }
    .psy-analysis-flow li div > span { font-size: .78rem; }
    .psy-task-copy { min-height: 0; }
}
@media (max-width: 480px) {
    .psy-analysis-flow li { align-items: center; padding: .55rem .25rem; }
    .psy-analysis-flow li div > span { display: none; }
    .psy-dataset-strip { flex-direction: column; align-items: stretch; gap: .6rem; }
    .psy-dataset-strip__facts { justify-content: space-between; }
    .psy-hero { padding: 1rem; }
    .psy-hero__meta { font-size: .95rem; }
}
</style>
"""


def render_design_system() -> None:
    """在页面最前部注入不含用户输入的全局样式。"""
    st.markdown(DESIGN_SYSTEM_CSS, unsafe_allow_html=True)
