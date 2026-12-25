"""5 分钟引导路径 — 首次访问时让新用户秒懂系统能力。

设计：
- 检测条件：onboarding_completed=False + 无 df + 无 analysis_history
- 引导步骤：欢迎 → 加载演示数据 → 自动跑 t 检验 → 跳到第 7 步看产出
- 任意步骤可"跳过引导"，标记 onboarding_completed=True 不再显示
"""

from __future__ import annotations

import streamlit as st


ONBOARDING_KEY = "onboarding_completed"
ONBOARDING_STAGE_KEY = "_onboarding_stage"  # welcome / loading / running / done
SKIP_KEY = "_onboarding_skipped"
FORCE_SHOW_KEY = "_onboarding_force_show"
DEMO_KEY = "_onboarding_demo"


def is_first_visit() -> bool:
    """判断是否首次访问（无任何数据 + 未完成引导 + 未跳过）。"""
    if st.session_state.get(FORCE_SHOW_KEY):
        return True
    if st.session_state.get(SKIP_KEY):
        return False
    if st.session_state.get(ONBOARDING_KEY):
        return False
    if st.session_state.get("df") is not None:
        return False
    if st.session_state.get("analysis_history"):
        return False
    return True


def mark_onboarding_done():
    st.session_state[ONBOARDING_KEY] = True
    st.session_state.pop(ONBOARDING_STAGE_KEY, None)
    st.session_state.pop(FORCE_SHOW_KEY, None)
    st.session_state.pop(DEMO_KEY, None)
    try:
        from src.utils.user_prefs import update_pref
        update_pref(ONBOARDING_KEY, True)
        update_pref(SKIP_KEY, False)
    except Exception:
        pass


def skip_onboarding():
    st.session_state[SKIP_KEY] = True
    st.session_state[ONBOARDING_KEY] = True
    st.session_state.pop(FORCE_SHOW_KEY, None)
    st.session_state.pop(ONBOARDING_STAGE_KEY, None)
    st.session_state.pop(DEMO_KEY, None)
    try:
        from src.utils.user_prefs import update_pref
        update_pref(ONBOARDING_KEY, True)
        update_pref(SKIP_KEY, True)
    except Exception:
        pass


def restart_onboarding():
    """由用户主动重新打开引导；即使已有数据也显示欢迎页。"""
    st.session_state[ONBOARDING_KEY] = False
    st.session_state[SKIP_KEY] = False
    st.session_state[FORCE_SHOW_KEY] = True
    st.session_state[ONBOARDING_STAGE_KEY] = "welcome"
    st.session_state.pop(DEMO_KEY, None)
    try:
        from src.utils.user_prefs import update_pref
        update_pref(ONBOARDING_KEY, False)
        update_pref(SKIP_KEY, False)
    except Exception:
        pass


def render_onboarding_card() -> bool:
    """渲染首次访问引导卡片，返回是否显示了卡片（影响后续渲染逻辑）。"""
    if not is_first_visit():
        return False

    stage = st.session_state.get(ONBOARDING_STAGE_KEY, "welcome")

    with st.container():
        if stage == "welcome":
            _render_welcome()
        elif stage == "loading":
            _render_loading()
        elif stage == "running":
            _render_running()
        elif stage == "preview":
            _render_isolated_preview()

    return True


def _render_welcome():
    """欢迎页 + 选择路径。"""
    st.markdown(
        """
<div class="psy-hero">
<span class="psy-hero__eyebrow">5 分钟开始研究</span>
<h1>欢迎使用心理学研究工具</h1>
<p class="psy-hero__lead">
可以先用一份<strong>模拟问卷</strong>练习从数据分析到查看结果，也可以直接导入自己的研究数据。
</p>
<p class="psy-hero__meta">
<strong>5 分钟体验</strong>会带你核对样本量、运行检验。<br>
<strong>直接开始</strong>会跳过演示，进入当前工作区。
</p>
</div>
""",
        unsafe_allow_html=True,
    )

    cols = st.columns([1, 1])
    if cols[0].button(
        "🎯 5 分钟体验（推荐新用户）",
        type="primary",
        width="stretch",
        key="ob_start_demo",
    ):
        st.session_state[ONBOARDING_STAGE_KEY] = "loading"
        st.rerun()
    if cols[1].button(
        "🚀 直接开始我的研究",
        width="stretch",
        key="ob_skip",
    ):
        skip_onboarding()
        st.rerun()

    with st.expander("💡 这个系统能帮我做什么？", expanded=False):
        st.markdown(
            """
- **数据分析**：26 种本科常用统计检验（t 检验、ANOVA、相关、回归、信度、EFA…）
- **论文产出**：APA7 中文 Word 初稿，含描述统计表、嵌入图表、自定义封面
- **答辩备战**：基于你的方法生成 7-10 个答辩问题，分级（必问/常问/刁钻），含 PDF 手册
- **图表收藏夹**：跨会话累积所有论文图表，一键批量 ZIP 导出
- **数据清洗向导**：缺失值、常数列、异常值一键处理，自动生成方法段落
- **论文交付包**：一个 ZIP 含 Word + PDF + 图表集 + README
"""
        )


def _render_loading():
    """加载演示数据。"""
    st.markdown(
        """
<div class="psy-hero psy-hero--info">
<span class="psy-hero__eyebrow">新手体验 · 1/3</span>
<h1>加载演示数据</h1>
<p>本次练习使用一份模拟的<strong>大学生社交焦虑问卷</strong>（n=200）。</p>
<ul style="margin-top:8px;">
<li>因变量：社交焦虑总分、自尊总分</li>
<li>自变量：性别、年级</li>
<li>部分变量含约 3% 的随机缺失</li>
</ul>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.session_state.get(FORCE_SHOW_KEY):
        st.info("本次演示单独运行。退出演示后，将返回当前研究。")
    if st.button(
        "▶ 加载演示数据并继续",
        type="primary",
        width="stretch",
        key="ob_load_demo",
    ):
        from src.data.demo_datasets import generate_demo_questionnaire_data
        from src.data.inspector import inspect_dataframe

        df = generate_demo_questionnaire_data(200)
        # 写入主数据会使首次访问判定提前结束，也会覆盖重新打开引导前的项目。
        st.session_state[DEMO_KEY] = {"df": df, "inspector": inspect_dataframe(df)}
        st.session_state[ONBOARDING_STAGE_KEY] = "running"
        st.rerun()

    cols = st.columns([1, 5])
    if cols[0].button("⏭ 跳过", key="ob_skip2"):
        skip_onboarding()
        st.rerun()


def _render_running():
    """自动跑 t 检验 + 引导到向导第 7 步。"""
    st.markdown(
        """
<div class="psy-hero psy-hero--success">
<span class="psy-hero__eyebrow">新手体验 · 2/3</span>
<h1>自动运行 t 检验</h1>
<p>系统将自动运行<strong>「比较性别在社交焦虑总分上的差异」</strong>，
等价于：进入向导 → 选「比较组间差异」→ 推荐独立样本 t 检验 → 一键运行。</p>
</div>
""",
        unsafe_allow_html=True,
    )

    demo = st.session_state.get(DEMO_KEY)
    if not demo:
        st.session_state[ONBOARDING_STAGE_KEY] = "loading"
        st.rerun()
    df = demo["df"]
    from src.analysis.data_quality import preview_listwise_missing

    preview = preview_listwise_missing(df, None)
    st.caption(f"演示数据 {preview.input_rows} 行。按默认缺失处理将保留 {preview.retained_rows} 行。")
    if st.button(
        "▶ 一键运行 t 检验",
        type="primary",
        width="stretch",
        key="ob_run_demo",
    ):
        try:
            from src.parser.intent_resolver import AnalysisPlan
            from src.analysis.runner import run_analysis

            inspector = demo["inspector"]
            plan = AnalysisPlan("independent_ttest", dependent_vars=["社交焦虑总分"], independent_vars=["性别"])
            output = run_analysis(df, plan)
            failure = next((e for e in output.get("errors", []) if e.get("severity") == "error"), None)
            if failure or output.get("result") is None:
                st.error(failure["message"] if failure else "演示未生成有效的检验结果。")
                return
            sample_size = int(output["result"].group_stats["N"].sum())
            if st.session_state.get(FORCE_SHOW_KEY) or st.session_state.get("df") is not None:
                demo["output"] = output
                st.session_state[ONBOARDING_STAGE_KEY] = "preview"
                st.rerun()

            # 注入向导上下文（让第 7 步就有数据）
            from src.utils.workspace import get_upstream_state
            get_upstream_state(st.session_state)["phase"] = "wizard"
            st.session_state.df = df
            st.session_state.file_name = "演示数据_社交焦虑问卷.csv"
            st.session_state.meta = {"source_type": "csv", "row_count": len(df), "col_count": len(df.columns)}
            st.session_state.inspector = inspector
            wiz_data = st.session_state.setdefault("undergrad_wizard_data", {})
            wiz_data["df"] = df
            wiz_data["inspector"] = inspector
            wiz_data["wizard_results_context"] = {
                "test_type": output.get("test_type", "independent_ttest"),
                "test_name_zh": output.get("test_name_zh", "独立样本t检验"),
                "sample_size": sample_size,
                "dv": "社交焦虑总分",
                "iv": "性别",
                "variables": list(df.columns),
            }

            st.session_state.plan = plan
            st.session_state.analysis_output = output
            st.session_state.analysis_history = [
                {"test_type": "independent_ttest", "dv": ["社交焦虑总分"], "iv": ["性别"]},
            ]

            # 切到向导 + 第 7 步
            st.session_state.undergrad_mode = True
            st.session_state["_pending_undergrad_mode"] = True
            st.session_state.undergrad_path = "survey"
            st.session_state.undergrad_step = 7
            # 同步到 wiz_data
            wiz_data["plan"] = plan
            wiz_data["analysis_output"] = output

            st.session_state["_post_demo_highlight_pending"] = True
            mark_onboarding_done()
            st.rerun()
        except Exception as e:
            st.error(f"演示运行失败：{e}（请尝试「直接开始我的研究」）")
            if st.button("🚀 直接开始", key="ob_fallback"):
                skip_onboarding()
                st.rerun()

    cols = st.columns([1, 5])
    if cols[0].button("⏭ 跳过", key="ob_skip3"):
        skip_onboarding()
        st.rerun()


def _render_isolated_preview():
    """已打开研究项目时演示只用临时数据，退出时保留原项目和向导进度。"""
    from src.ui.renderers import export_excel, export_html, render_result_table, render_preprocessing_record

    demo = st.session_state.get(DEMO_KEY) or {}
    output = demo.get("output")
    if output:
        st.title("演示结果")
        st.caption("新手体验 · 3/3 · 以下仅为模拟数据")
        render_preprocessing_record(output)
        render_result_table(output["result"])
        export_html(output, demo["df"])
        export_excel(output)
    if st.button("返回当前研究", key="ob_return", type="primary"):
        mark_onboarding_done()
        st.rerun()


def render_post_demo_highlight():
    """演示完成后在第 7 步顶部显示亮点引导（仅一次）。"""
    if not st.session_state.get("_post_demo_highlight_pending"):
        return
    if not st.session_state.get(ONBOARDING_KEY):
        return
    # 仅在 onboarding 刚完成且当前是第 7 步时显示
    if st.session_state.get("undergrad_step") != 7:
        return

    st.success(
        "🎉 **演示完成！现在你看到的是论文产出页面。建议依次尝试：**\n\n"
        "1. **📄 下载 Word 论文初稿** — 看看 APA7 中文论文长什么样\n"
        "2. **🎤 答辩问题预演** — 系统给你 7 个针对性问题 + 标准答案\n"
        "3. **📦 批量下载所有图表** — 论文版 PNG（300dpi 灰度）\n"
        "4. **🎁 一键打包论文交付包** — Word + PDF + 图表 + README\n\n"
        "完成体验后，回到侧边栏切换到「📈 数据分析」上传你自己的数据即可。"
    )
    st.session_state.pop("_post_demo_highlight_pending", None)
