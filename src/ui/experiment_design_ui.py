"""实验设计 UI — 从 app.py 拆分出的独立模块"""

import hashlib
import inspect
import json
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd

from src.experiment_design import (
    ExperimentDesignEngine, format_power_report,
    design_experiment_llm_async, cancel_design_request, CancelledLLMError,
)

logger = logging.getLogger(__name__)

_EFFECT_LABELS = {
    "中（medium, d=0.5）": "中等效应",
    "小（small, d=0.2）": "小效应",
    "大（large, d=0.8）": "大效应",
}


def _show_mediation_estimate(estimate, target):
    low, high = estimate["mc_low"], estimate["mc_high"]
    st.markdown(
        f"**有效样本 {estimate['n']} 人 · 估计检验力 {estimate['power']:.2%}**  \n"
        f"间接效应 ab = {estimate['indirect_true']:.4f}，模拟误差的 95% 区间为 "
        f"{low:.2%} 至 {high:.2%}。"
    )
    if low >= target:
        st.success(f"模拟区间下限达到目标 {target:.0%}。")
    elif high < target:
        st.warning(f"模拟区间上限仍低于目标 {target:.0%}，可比较更大的样本量。")
    else:
        st.info(f"目标 {target:.0%} 落在模拟区间内，当前精度不足以判断是否达标。")
    st.caption(
        f"Colab 预计算 · 每种设计模拟 {estimate['n_sims']:,} 次，每次按个案重抽 {estimate['n_boot']:,} 次。"
        "假设标准化正态路径、直接效应为 0，采用双侧百分位法。区间只反映模拟次数引起的误差，"
        "不涵盖模型假设或路径系数的不确定性。"
    )


def _render_mediation_planner(alpha, target):
    from src.experiment_design.mediation_power import reference_power, reference_threshold, custom_notebook

    first, second, third = st.columns(3)
    a = first.number_input("路径 a (标准化)", 0.05, 0.90, 0.30, 0.05, key="gp_mc_a")
    b = second.number_input("路径 b (标准化)", 0.05, 0.90, 0.30, 0.05, key="gp_mc_b")
    n = int(third.number_input("规划样本量 N", 30, 1000, 150, 10, key="gp_mc_n"))
    estimate = reference_power(a, b, n, alpha)
    if estimate is None:
        from src.utils.export_naming import export_filename

        st.info(
            "当前组合未收录。可用路径步长 0.05、人数步长 10 的组合，或下载精确输入的 Colab 计算单。"
        )
        st.download_button(
            "下载自定义 Colab 计算单",
            custom_notebook(a, b, n, alpha),
            file_name=export_filename(
                "中介样本量计算单", "ipynb", title=f"a{a:g}_b{b:g}_N{n}"
            ),
            mime="application/x-ipynb+json",
            key="gp_mc_custom",
        )
        return
    _show_mediation_estimate(estimate, target)
    threshold = reference_threshold(a, b, target, alpha)
    if threshold and threshold["n"] is not None:
        st.markdown(
            f"**样本量参考 · {threshold['n']} 人**  \n"
            f"在表内首次达到目标 {target:.0%}，估计检验力 {threshold['power']:.2%}，"
            f"校正后的模拟下限为 {threshold['mc_lower']:.2%}。"
        )
    elif threshold:
        st.info("表内还没有经校正后达到目标的样本量，请勿把 1,000 人当作达标人数。")
    if threshold:
        st.caption(
            "固定两条路径和 α，在 30 到 1,000 人之间每隔 10 人比较一次。"
            "对 98 个样本量使用 Bonferroni 校正的单侧精确二项下限，整体置信度至少 95%。"
            "结果仅限这些候选人数，未逐人搜索，不含失访余量。"
        )
    st.caption(
        f"对照实际分析时，在简单中介的高级选项选择百分位法、{100*(1-alpha):g}% 置信水平和 20,001 次重抽。"
        "偏差校正法（BC）、协变量、非零直接效应或非正态模型需要另作规划。"
    )
    with st.expander("比较附近的样本量"):
        choices = []
        for size in range(max(30, n - 30), min(1000, n + 30) + 1, 10):
            other = reference_power(a, b, size, alpha)
            if other:
                choices.append({
                    "有效人数": size, "检验力": f"{other['power']:.2%}",
                    "模拟区间下限": f"{other['mc_low']:.2%}", "模拟区间上限": f"{other['mc_high']:.2%}",
                })
        st.dataframe(pd.DataFrame(choices), width="stretch", hide_index=True)


def render_experiment_design_ui():
    """渲染实验设计界面"""
    if st.session_state.experiment_engine is None:
        st.session_state.experiment_engine = ExperimentDesignEngine()

    eng = st.session_state.experiment_engine

    st.title("🧪 实验设计")
    st.caption("先明确研究问题和样本量假设，再生成可核对的实验方案。默认使用本地模板，不调用 AI。")

    with st.sidebar:
        st.divider()
        with st.expander("💡 实验设计指南"):
            st.markdown(
                "支持被试间、被试内、混合、问卷与干预设计。"
                "先填研究问题、核对样本量假设，再生成方案。正式研究前请结合文献和预实验复核。"
            )

        st.divider()
        if st.button("🔄 重置设计", width="stretch"):
            st.session_state.experiment_engine = ExperimentDesignEngine()
            st.rerun()

    # -- 主界面 --
    col_e1, col_e2 = st.columns([1.65, 1])
    # 前向传递：从向导预填充
    _prefill_topic = st.session_state.pop("_prefill_exp_topic", "")
    _prefill_ivs = st.session_state.pop("_prefill_exp_ivs", "")
    _prefill_dvs = st.session_state.pop("_prefill_exp_dvs", "")
    _prefill_design = st.session_state.pop("_prefill_exp_design_hint", "")
    _design_hint_options = ["自动推荐", "被试间设计", "被试内设计", "混合设计", "问卷调查研究", "干预研究"]
    _design_hint_map = {
        "between": "被试间设计",
        "within": "被试内设计",
        "mixed": "混合设计",
    }
    _design_hint_default = 0
    if _prefill_design in _design_hint_map:
        try:
            _design_hint_default = _design_hint_options.index(_design_hint_map[_prefill_design])
        except ValueError:
            _design_hint_default = 0

    with col_e1:
        st.markdown("#### 01 · 研究问题")
        exp_topic = st.text_area(
            "请输入您想研究的方向或论题：",
            value=_prefill_topic,
            placeholder="例如：\n"
                       "\"考察不同情绪状态（积极/消极/中性）对大学生认知控制能力的影响\"\n"
                       "\"正念训练对高中生考试焦虑的干预效果研究\"\n"
                       "\"大学生社交焦虑与自尊、社会支持的关系研究\"\n"
                       "\"启动老年人积极老化刻板印象对其记忆表现的影响\"",
            height=100,
            key="exp_topic",
        )
        exp_population = st.text_input(
            "目标人群",
            placeholder="例如：在校大学生、高中生、60岁以上老年人、企业员工",
            key="exp_population",
        )

    with col_e2:
        st.markdown("#### 02 · 样本量假设")

        exp_design_hint = st.selectbox(
            "设计类型偏好",
            _design_hint_options,
            index=_design_hint_default,
            key="exp_design_hint",
        )
        exp_effect = st.selectbox(
            "预期效应量",
            list(_EFFECT_LABELS),
            format_func=_EFFECT_LABELS.__getitem__,
            key="exp_effect",
            help="这里选择效应大小档位。实际使用的效应量指标和值取决于所选模板，在结果中核对。",
        )
        exp_power = st.slider("目标统计检验力", 0.50, 0.99, 0.80, 0.05, key="exp_power")
        st.caption("效应量是规划假设，不是研究发现。可用先前研究或预实验结果校准。")

    # 高级选项
    with st.expander("⚙ 高级选项"):
        col_adv1, col_adv2 = st.columns(2)
        with col_adv1:
            exp_ivs = st.text_input(
                "自变量（用逗号分隔，留空自动推断）",
                value=_prefill_ivs,
                placeholder="情绪状态, 任务难度",
                key="exp_ivs",
            )
            exp_dvs = st.text_input(
                "因变量（用逗号分隔，留空自动推断）",
                value=_prefill_dvs,
                placeholder="反应时, 正确率",
                key="exp_dvs",
            )
        with col_adv2:
            exp_n_hint = st.number_input(
                "指定样本量（0=自动计算）",
                min_value=0, value=0, key="exp_n_hint",
                help="留空则由系统通过统计检验力分析自动计算所需样本量",
            )
            exp_include_budget = st.checkbox("包含预算估算", value=False, key="exp_budget")

    with st.expander("可选：用 AI 补充方案"):
        use_llm_enhance = st.checkbox(
            "🤖 使用LLM增强设计",
            value=False,
            key="exp_use_llm_enhance",
            help="可补写背景、假设和程序。不启用则使用本地模板。",
        )
        st.caption("启用且选择远程模型后，研究主题、人群与变量描述会发送给该模型。")
    design_btn_exp = st.button("🔬 设计实验", type="primary")

    draft_values = (
        exp_topic.strip(), exp_population.strip(), exp_design_hint, exp_effect,
        exp_power, exp_ivs.strip(), exp_dvs.strip(), int(exp_n_hint), exp_include_budget,
    )
    draft_signature = hashlib.sha256(json.dumps(draft_values, ensure_ascii=True).encode()).hexdigest()

    # ── LLM 增强 pending 状态 ──
    pending = st.session_state.get("_exp_design_pending")
    if pending is not None:
        st.info("⏳ 正在通过大语言模型增强实验设计，请稍候...")
        col_cancel, _ = st.columns([1, 3])
        with col_cancel:
            if st.button("❌ 取消增强", width="stretch", key="cancel_exp_design"):
                cancel_design_request(pending["cancel_id"])
                try:
                    pending["future"].cancel()
                except Exception as exc:
                    logger.debug("render_experiment_design_ui: 静默回退 %s", exc)
                st.session_state.pop("_exp_design_pending", None)
                st.warning("已取消实验设计增强。")
                st.rerun()

        future = pending["future"]
        if future.done():
            st.session_state.pop("_exp_design_pending", None)
            try:
                llm_result = future.result()
                st.session_state.pop("_exp_protocol_origin", None)
                _apply_llm_enhancement(eng, llm_result)
                st.success("LLM 增强完成！")
            except CancelledLLMError:
                st.warning("实验设计增强已被取消。")
            except Exception as e:
                st.error(f"LLM 增强失败：{e}")
            st.rerun()

    # 执行设计
    if design_btn_exp and exp_topic.strip():
        hint_map = {
            "自动推荐": "", "被试间设计": "被试间", "被试内设计": "被试内",
            "混合设计": "混合", "问卷调查研究": "问卷", "干预研究": "干预",
        }
        effect_map = {"小（small, d=0.2）": "small", "中（medium, d=0.5）": "medium", "大（large, d=0.8）": "large"}

        with st.spinner("正在分析研究方向并设计实验方案..."):
            try:
                design = eng.design_experiment(
                    topic=exp_topic.strip(),
                    target_population=exp_population.strip(),
                    design_type_hint=hint_map.get(exp_design_hint, ""),
                    ivs=[iv.strip() for iv in exp_ivs.split(",") if iv.strip()] or None,
                    dvs=[dv.strip() for dv in exp_dvs.split(",") if dv.strip()] or None,
                    n_subjects_hint=int(exp_n_hint),
                    power=exp_power,
                    effect_size_expected=effect_map[exp_effect],
                    include_budget=exp_include_budget,
                )
                st.session_state["_exp_applied_draft"] = (id(design), draft_signature)
                st.success("实验方案设计完成！")
                st.balloons()
            except Exception as e:
                st.error(f"设计失败：{e}")

        # Local design needs neither provider config nor a cloud call.
        _exp_cfg = None
        if use_llm_enhance:
            from src.llm_gateway.active_config import get_active_llm_config as _gac_exp
            _exp_cfg = _gac_exp()
        if use_llm_enhance and _exp_cfg:
            async_result = design_experiment_llm_async(
                topic=exp_topic.strip(),
                api_key=_exp_cfg["api_key"],
                base_url=_exp_cfg["base_url"],
                model=_exp_cfg["model"],
                target_population=exp_population.strip(),
                design_type=hint_map.get(exp_design_hint, ""),
                ivs=[iv.strip() for iv in exp_ivs.split(",") if iv.strip()] or None,
                dvs=[dv.strip() for dv in exp_dvs.split(",") if dv.strip()] or None,
                temperature=_exp_cfg["temperature"],
                max_tokens=4096,
                timeout=900,
            )
            st.session_state._exp_design_pending = {
                "future": async_result["future"],
                "cancel_id": async_result["cancel_id"],
            }
            st.rerun()
        elif use_llm_enhance and not _exp_cfg:
            st.warning(
                "未激活 AI 模型，无法使用 LLM 增强。请在侧栏「设置 · 状态 → AI 模型」选一个预设；"
                r"密钥配在 `D:\code\.env.local`。"
            )

    elif design_btn_exp and not exp_topic.strip():
        st.error("请输入研究方向或论题！")

    # 展示设计方案
    if eng.design is not None:
        d = eng.design
        estimate = d.power_result
        unsolved = not d.power_solved or (estimate is not None and not estimate.solved)
        sample_display = "未算出" if unsolved else f"N = {d.n_subjects}"

        st.divider()
        st.markdown("#### 03 · 上次生成的方案")
        applied_draft = st.session_state.get("_exp_applied_draft")
        draft_changed = (
            applied_draft is not None and applied_draft[0] == id(d)
            and applied_draft[1] != draft_signature
        )
        if draft_changed:
            st.warning("上方设置已修改；下方仍是上次生成的方案。点击「设计实验」后才会更新。")
        st.subheader(f"📋 {d.title}")

        # 概览
        col_ov1, col_ov2, col_ov3, col_ov4 = st.columns(4)
        col_ov1.metric("设计类型", d.design_type_zh)
        col_ov2.metric("模板", d.template_name)
        col_ov3.metric("样本量", sample_display)
        col_ov4.metric("预计时长", f"{d.procedure.total_duration_min}分钟" if d.procedure else "待定")

        if unsolved:
            st.warning("本次未能算出样本量建议。请在「被试与效力」查看原因；不要把未求解当作 0 人。")
        elif estimate is None:
            st.info("样本量来自手动填写的总人数，未运行自动检验力计算。")
        else:
            st.info(
                f"样本量依据：{estimate.test_name_zh} · {estimate.effect_size_name} = {estimate.effect_size:g}"
                f" · 目标检验力 {estimate.power:.0%} · α = {estimate.alpha:g}。"
            )

        # 标签页展示详细内容
        tab_labels = [
            "📖 研究框架", "👥 被试与效力", "🔬 实验程序", "📊 分析计划", "📄 完整报告"
        ]
        # Older supported Streamlit releases do not have stateful tabs.
        tab_options = (
            {"key": "exp_details_tab", "on_change": "rerun"}
            if "on_change" in inspect.signature(st.tabs).parameters else {}
        )
        det1, det2, det3, det4, det5 = st.tabs(tab_labels, **tab_options)

        with det1:
            st.markdown("### 研究背景与目的")
            st.info(d.background)

            st.markdown("### 研究假设")
            for h in d.hypotheses:
                st.markdown(f"- **{h}**")

            st.markdown("### 变量定义")
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                st.markdown("**自变量**")
                for iv in d.independent_vars:
                    st.markdown(f"- **{iv['name']}**: {iv.get('type', '')}, {iv.get('levels', '?')}个水平")
                    if 'levels_labels' in iv:
                        st.caption(f"  水平: {', '.join(iv['levels_labels'])}")

                st.markdown("**因变量**")
                for dv in d.dependent_vars:
                    st.markdown(f"- **{dv['name']}**: {dv.get('measure', '')}")
            with col_v2:
                st.markdown("**控制变量**")
                for cv in d.control_vars:
                    st.markdown(f"- {cv}")

        with det2:
            st.markdown("### 目标人群与招募")
            st.markdown(f"**总体：** {d.target_population}")

            col_inc, col_exc = st.columns(2)
            with col_inc:
                st.markdown("**纳入标准**")
                for c in d.inclusion_criteria:
                    st.markdown(f"- ✅ {c}")
            with col_exc:
                st.markdown("**排除标准**")
                for c in d.exclusion_criteria:
                    st.markdown(f"- ❌ {c}")

            st.markdown(f"### 样本量")
            if unsolved:
                st.markdown("**总样本量：未算出。**")
            else:
                st.markdown(f"**总样本量：N = {d.n_subjects}**")
            if d.n_groups > 1 and estimate is not None and not unsolved:
                st.markdown(f"**分组：** {d.n_groups}组，每组{d.n_per_group}人")

            if d.power_result:
                with st.expander("📊 统计检验力分析详情"):
                    st.markdown(format_power_report(d.power_result))

        with det3:
            st.markdown("### 实验材料")
            if d.materials:
                for m in d.materials:
                    st.markdown(f"- **{m.get('name', '?')}** ({m.get('items', '?')}题, α={m.get('alpha', '?')})")
                    if m.get('source'):
                        st.caption(f"  来源: {m['source']}")

            st.markdown("### 实验设备")
            for a in d.apparatus:
                st.markdown(f"- {a}")

            if d.procedure:
                st.markdown(f"### 实验程序（总计约{d.procedure.total_duration_min}分钟）")

                # 时间线
                st.markdown("#### 时间线")
                tl_data = []
                for t in d.procedure.timeline:
                    tl_data.append({
                        "阶段": t['name'],
                        "开始(分钟)": t['start_min'],
                        "结束(分钟)": t['end_min'],
                        "时长(分钟)": t['duration_min'],
                    })
                st.dataframe(pd.DataFrame(tl_data), width="stretch")

                # 各阶段详情
                for phase in d.procedure.phases:
                    with st.expander(f"阶段{phase['phase']}: {phase['name']}（{phase['duration_min']}分钟）"):
                        st.write(phase['description'])
                        st.caption("检查清单：")
                        for item in phase.get('checklist', []):
                            st.checkbox(item, key=f"chk_{phase['phase']}_{item[:10]}")

                # 随机化方案
                if d.procedure.randomization:
                    with st.expander("🎲 随机化方案"):
                        st.markdown(f"**方法：** {d.procedure.randomization.get('method', '')}")
                        st.markdown(d.procedure.randomization.get('description', ''))
                        if 'latin_square' in d.procedure.randomization:
                            ls = d.procedure.randomization['latin_square']
                            st.markdown("**拉丁方矩阵：**")
                            for row in ls:
                                st.markdown(f"- {' → '.join(row)}")

                # 平衡方案
                if d.procedure.counterbalancing:
                    with st.expander("⚖ 顺序平衡方案"):
                        st.markdown(f"**方法：** {d.procedure.counterbalancing.get('method', '')}")
                        st.markdown(d.procedure.counterbalancing.get('description', ''))
                        ls = d.procedure.counterbalancing.get('latin_square', [])
                        if ls:
                            for row in ls:
                                st.markdown(f"- {' → '.join(row)}")
                        for rec in d.procedure.counterbalancing.get('additional_recommendations', []):
                            st.info(rec)

        with det4:
            st.markdown(d.analysis_plan_detailed)

        with det5:
            st.markdown("### 📄 完整实验设计报告")
            if st.button("🔄 生成/刷新报告", key="gen_exp_report"):
                pass
            report = eng.format_design_report()
            st.markdown(report)

            # 导出
            import base64
            b64 = base64.b64encode(report.encode("utf-8")).decode()
            title_safe = d.title.replace("/", "-").replace(":", "")
            href = f'<a href="data:text/markdown;base64,{b64}" download="{title_safe}_实验设计方案.md">点击下载 Markdown 文件 (.md)</a>'
            st.markdown(href, unsafe_allow_html=True)

            # v2.8: 实验程序文档 Word 导出
            st.divider()
            st.markdown("#### 📄 下载实验程序文档（Word）")
            st.caption(
                "生成符合实验心理学规范的实验程序文档（.docx），含被试招募、"
                "实验材料、流程、数据字段、伦理说明等 6 大节。可作为预注册附件。"
            )
            researcher = st.text_input(
                "研究者姓名（文档标题页）",
                value="",
                key="exp_protocol_researcher",
            )
            # v2.9: 完整度提示
            try:
                from src.output.docx_exporter import count_protocol_placeholders
                n_missing = count_protocol_placeholders(d)
                if n_missing >= 3:
                    st.warning(
                        f"⚠️ 该文档包含 {n_missing} 个待补充事项，下载后请查看末尾「📝 待补充事项清单」"
                    )
                else:
                    st.success(f"✅ 文档完整度良好（仅 {n_missing} 个待补项）")
            except Exception as exc:
                logger.debug("render_experiment_design_ui: 静默回退 %s", exc)

            export_origin = st.session_state.get("_exp_protocol_origin")
            if draft_changed:
                st.caption("请先按最新设置重新设计实验，再生成 Word。")
            if st.button("📄 生成实验程序文档", type="primary", disabled=draft_changed,
                         width="stretch", key="exp_protocol_gen"):
                try:
                    from src.output.docx_exporter import build_experiment_protocol_docx
                    with st.spinner("正在生成 Word 文档..."):
                        docx_bytes = build_experiment_protocol_docx(d, researcher=researcher)
                    from src.utils.export_naming import export_filename
                    filename = export_filename("实验设计", "docx", title=title_safe)
                    st.session_state["_exp_protocol_docx"] = docx_bytes
                    st.session_state["_exp_protocol_filename"] = filename
                    export_origin = (d, researcher)
                    st.session_state["_exp_protocol_origin"] = export_origin
                except Exception as e:
                    st.error(f"生成失败：{e}")

            if (
                export_origin is not None and export_origin[0] is d
                and export_origin[1] == researcher and not draft_changed
                and st.session_state.get("_exp_protocol_docx")
            ):
                st.download_button(
                    "⬇ 下载实验程序文档（Word）",
                    data=st.session_state["_exp_protocol_docx"],
                    file_name=st.session_state.get(
                        "_exp_protocol_filename", "实验程序文档.docx"
                    ),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key="exp_protocol_dl",
                    width="stretch",
                )

    st.divider()
    with st.expander("⚡ 独立统计检验力与样本量计算器（G*Power 风格）", expanded=False):
        from src.experiment_design.power_analysis import (
            calculate_sample_size,
            power_sensitivity_curve,
        )
        c1, c2, c3, c4 = st.columns(4)
        gp_test = c1.selectbox(
            "检验方法",
            ["independent_t", "paired_t", "oneway_anova", "rm_anova", "correlation", "multiple_regression", "mediation_mc"],
            format_func={
                "independent_t": "独立样本 t 检验 (d)",
                "paired_t": "配对样本 t 检验 (d)",
                "oneway_anova": "单因素方差分析 (f)",
                "rm_anova": "重复测量方差分析 (f)",
                "correlation": "相关分析 (r)",
                "multiple_regression": "多元线性回归 (f²)",
                "mediation_mc": "中介效应 Monte Carlo 模拟",
            }.get,
            key="gp_test_type",
        )
        if gp_test != "mediation_mc":
            gp_es = c2.number_input("效应量 (d/f/r/f²)", min_value=0.02, max_value=2.0, value=0.50, step=0.05, key="gp_es")
        gp_power = c3.slider("目标效力 1-β", 0.50, 0.99, 0.80, 0.05, key="gp_power")
        gp_alpha = c4.selectbox("显著性 α", [0.05, 0.01, 0.001], key="gp_alpha")

        if gp_test == "mediation_mc":
            _render_mediation_planner(gp_alpha, gp_power)
        else:
            extra_kw = {}
            if gp_test in ("oneway_anova", "rm_anova"):
                extra_kw["n_groups"] = int(st.number_input("组数/条件数 k", 2, 10, 3, key="gp_k"))
            elif gp_test == "multiple_regression":
                extra_kw["df"] = int(st.number_input("预测变量个数", 1, 20, 3, key="gp_preds"))
            if st.button("计算样本量与敏感度曲线", key="gp_run"):
                pr = calculate_sample_size(gp_test, effect_size=gp_es, power=gp_power, alpha=gp_alpha, **extra_kw)
                st.markdown(format_power_report(pr))
                grid = [round(gp_es * f, 3) for f in (0.5, 0.75, 1.0, 1.25, 1.5) if gp_es * f >= 0.02]
                curve = power_sensitivity_curve(gp_test, grid, power=gp_power, alpha=gp_alpha, **extra_kw)
                st.dataframe(curve, width="stretch", hide_index=True)

    st.caption("💡 提示：实验方案基于您输入的研究方向自动生成，建议在此基础上根据具体情况进行调整，并在正式实验前进行预实验。")


def _apply_llm_enhancement(eng, llm_result: dict):
    """将LLM增强结果应用到实验设计对象中。"""
    if eng.design is None:
        return
    d = eng.design
    if llm_result.get("background"):
        d.background = llm_result["background"]
    if llm_result.get("hypotheses"):
        d.hypotheses = llm_result["hypotheses"]
    if llm_result.get("research_questions"):
        d.research_questions = llm_result["research_questions"]
    if llm_result.get("analysis_plan"):
        d.analysis_plan_detailed = llm_result["analysis_plan"]
    if llm_result.get("ethics_notes"):
        d.ethics = llm_result["ethics_notes"]
    if llm_result.get("expected_results"):
        d.notes.append(f"**预期结果：** {llm_result['expected_results']}")
    # 更新 IV 操纵说明
    iv_details = llm_result.get("iv_details", [])
    for iv_detail in iv_details:
        for iv in d.independent_vars:
            if iv.get("name") == iv_detail.get("name"):
                if iv_detail.get("manipulation"):
                    iv["manipulation"] = iv_detail["manipulation"]
                if iv_detail.get("levels"):
                    iv["levels_labels"] = iv_detail["levels"]
    # 更新 DV 测量详情
    dv_details = llm_result.get("dv_details", [])
    for dv_detail in dv_details:
        for dv in d.dependent_vars:
            if dv.get("name") == dv_detail.get("name"):
                if dv_detail.get("details"):
                    dv["measure"] = dv_detail["details"]
    # 更新程序阶段
    procedure_phases = llm_result.get("procedure_phases", [])
    if procedure_phases and d.procedure:
        for i, phase in enumerate(procedure_phases):
            if i < len(d.procedure.phases):
                if phase.get("description"):
                    d.procedure.phases[i]["description"] = phase["description"]
                if phase.get("checklist"):
                    d.procedure.phases[i]["checklist"] = phase["checklist"]
    d.notes.append("🤖 本设计已通过LLM深度增强")
