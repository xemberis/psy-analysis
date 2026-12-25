"""app.py 片 1-3 拆分：入门指导文本 / 课程作业包 / 统计方法说明文本。

由 s922-18（2026-09-22 执行班）自 app.py 原 76-267 行逐字迁移，行为零变更。
唯一适配：_build_homework_package 调用的 build_apa7_report 原先依赖 app.py 模块级
惰性导入（app.py「数据分析」分支内 import）绑定全局名；迁出后该名字解析落在本模块，
故改为函数内 import，保持「重模块不提前导入」的既有意图。
"""
import io
import json
import zipfile
from datetime import datetime
from typing import Dict

import streamlit as st


def _get_onboarding_text(mode: str) -> str:
    """根据当前模式返回对应的入门指导文本"""
    common = (
        '<div class="onboarding-step">'
        '<strong>📂 步骤1:</strong> 上传数据文件（CSV/Excel），或使用内置示例数据。'
        '</div>'
    )

    guides = {
        "📈 数据分析": (
            common +
            '<div class="onboarding-step">'
            '<strong>🔍 步骤2:</strong> 系统自动识别变量类型和角色。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📊 步骤3:</strong> 选择研究问题和分析方法，点击运行。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📋 步骤4:</strong> 查看分析结果表格、效应量、置信区间和解读。'
            '</div>'
        ),
        "📋 问卷设计": (
            '<div class="onboarding-step">'
            '<strong>🎯 步骤1:</strong> 输入您的研究问题或构念名称。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>🧠 步骤2:</strong> 系统从知识库匹配构念或通过LLM分析。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📝 步骤3:</strong> 自动生成题目列表、指导语和计分方式。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>✅ 步骤4:</strong> 使用质量检查、反向题审阅等功能打磨问卷。'
            '</div>'
        ),
        "🧪 实验设计": (
            '<div class="onboarding-step">'
            '<strong>🔬 步骤1:</strong> 选择实验设计类型和范式。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📐 步骤2:</strong> 运行检验力分析确定所需样本量。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>🔄 步骤3:</strong> 生成实验程序、拉丁方平衡、指导语。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📑 步骤4:</strong> 生成预注册文档（AsPredicted格式）。'
            '</div>'
        ),
        "📝 论文写作": (
            '<div class="onboarding-step">'
            '<strong>📖 步骤1:</strong> 选择研究主题和论文框架。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>📚 步骤2:</strong> 系统自动检索相关文献并格式化引用。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>✍️ 步骤3:</strong> 逐章节生成论文初稿（支持LLM润色）。'
            '</div>'
            '<div class="onboarding-step">'
            '<strong>🔍 步骤4:</strong> 自动检测非常规结果、交叉校验引用。'
            '</div>'
        ),
    }

    guide = guides.get(mode, common)
    return (
        f'<div style="font-size:0.85em; line-height:1.6;">'
        f'{guide}'
        f'<div style="margin-top:6px; color:#888;">'
        f'💡 <em>将鼠标悬停在按钮和输入框上可查看提示信息。</em>'
        f'</div>'
        f'</div>'
    )



def _build_homework_package(output, df, tag=""):
    """生成一键作业包 ZIP：数据 + APA7报告 + 方法说明"""
    from src.analysis.runner import analysis_record_settings, snapshot_matches_input
    from src.output.result_tables import csv_tables
    from src.utils.privacy_ethics import redact_sensitive_text

    if not snapshot_matches_input(df, output):
        st.warning("无法确认当前数据和设置与分析记录一致。请重新运行分析后再导出含数据的作业包。")
        return
    test_type = output["test_type"]
    test_name = redact_sensitive_text(output.get("test_name_zh") or test_type)[0]
    now = datetime.now().strftime("%Y%m%d_%H%M%S")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. 数据文件（脱敏）
        from src.utils.guardrails import redact_dataframe_for_storage
        df_saved, redaction_report = redact_dataframe_for_storage(df)
        data_csv = csv_tables({"data": df_saved.reset_index(drop=True)}, sections=False)
        zf.writestr("data.csv", data_csv)

        # 2. APA7 报告
        from src.output.formatter import build_apa7_report  # 迁移适配：原由 app.py 模块级惰性导入绑定
        report = build_apa7_report(output)
        method_desc = _generate_method_description(test_type, test_name, output)
        full_md = (
            f"# {test_name} — 课程作业分析报告\n\n"
            f"生成时间：{now}\n\n"
            f"分析快照编号：{output['snapshot_id']}\n\n"
            f"---\n\n"
            f"## 方法说明\n{method_desc}\n\n"
            f"---\n\n"
            f"{report}"
        )
        full_md, report_matches = redact_sensitive_text(full_md)
        if report_matches:
            redaction_report["redacted_report_matches"] = report_matches
        zf.writestr("report.md", full_md)

        # 3. 分析参数
        params = {
            **analysis_record_settings(output),
            "test_name": test_name,
            "timestamp": now,
            "snapshot_id": output["snapshot_id"],
            "privacy_redaction": redaction_report,
        }
        zf.writestr(
            "params.json",
            json.dumps(params, ensure_ascii=False, indent=2, default=str, allow_nan=False),
        )

        # 4. README
        readme = (
            "心理学课程作业包\n"
            "==================\n\n"
            f"分析方法：{test_name}\n"
            f"生成时间：{now}\n"
            f"标签/课程：{redact_sensitive_text(tag or '未标注')[0]}\n\n"
            "文件说明：\n"
            "- data.csv: 预处理前的输入数据副本。系统移除识别出的高敏感列并对识别出的身份列做哈希，请在分享前复核。\n"
            "  为避免表格软件执行公式，可能被解释为公式的文本前增加了单引号。缺失处理记录见 params.json。\n"
            "- report.md: APA7 格式分析报告 + 方法说明\n"
            "- params.json: 分析时的变量、参数、缺失处理记录和脱敏计数。预处理后保留的行数不一定等于每项检验的有效样本量。\n"
            "  已脱敏或移除的内容无法由本作业包还原。逐项复核时请使用本人授权保留的原始输入。\n\n"
            "学术诚信提醒：请确保你理解所用方法的原理，在论文中正确表述统计结果。\n"
        )
        zf.writestr("README.txt", readme)

    buf.seek(0)
    safe_name = "".join(c for c in test_name if c.isalnum() or c in "._-（）()")[:20]
    st.download_button(
        f"📥 下载作业包 ({safe_name}.zip)",
        data=buf,
        file_name=f"作业包_{safe_name}_{now}.zip",
        mime="application/zip",
        width="stretch",
        on_click="ignore",
    )
    st.success("✅ 作业包已生成！包含数据、APA7报告和方法说明。")


def _generate_method_description(test_type: str, test_name: str, output: Dict) -> str:
    """根据检验方法生成简要方法说明"""
    lang = st.session_state.get("output_language", "zh")
    if lang == "en":
        descriptions = {
            "independent_ttest": "This study used an independent-samples t-test to compare the means of two independent groups. "
                                "Assumptions of normality and homogeneity of variance were checked before analysis. "
                                "Cohen's d was reported as the effect size measure.",
            "paired_ttest": "This study used a paired-samples t-test to compare two related measurements within the same subjects.",
            "one_way_anova": "This study used a one-way between-subjects ANOVA to compare means across independent groups.",
            "pearson_corr": "This study used Pearson correlation to examine linear relationships between variables.",
            "spearman_corr": "This study used Spearman's rank correlation, a non-parametric method, to examine monotonic relationships.",
            "cronbach_alpha": "Cronbach's α was used to assess the internal consistency reliability of the scale. α ≥ 0.70 was considered acceptable.",
            "chi_square_independence": "A chi-square test of independence examined the association between two categorical variables. "
                                       "Cramér's V was reported as the effect size measure.",
            "mann_whitney": "The Mann-Whitney U test was used to compare two independent groups.",
            "kruskal_wallis": "The Kruskal-Wallis H test was used to compare independent groups.",
            "mediation": "Mediation analysis examined the indirect effect through a mediator.",
            "moderation": "Moderation analysis examined whether a third variable moderated the relationship between IV and DV.",
            "efa": "Exploratory factor analysis was used to examine the factor structure.",
        }
        return descriptions.get(test_type, f"This study used {test_type.replace('_', ' ')} for statistical analysis.")
    else:
        descriptions = {
            "independent_ttest": "本研究使用独立样本 t 检验比较两组独立样本的均值差异。分析前检验了正态性和方差齐性假设。效应量报告 Cohen's d。",
            "paired_ttest": "本研究使用配对样本 t 检验比较同一组被试在两个条件下的测量差异。",
            "one_way_anova": "本研究使用单因素被试间方差分析比较多组独立样本的均值差异。",
            "pearson_corr": "本研究使用 Pearson 相关分析变量间的线性关系。",
            "spearman_corr": "本研究使用 Spearman 秩相关（非参数方法）分析变量间的单调关系。",
            "cronbach_alpha": "使用 Cronbach's α 系数评估量表的内部一致性信度。α ≥ 0.70 为可接受水平。",
            "chi_square_independence": "使用卡方独立性检验分析两个类别变量间的关联。效应量报告 Cramér's V。",
            "mann_whitney": "使用 Mann-Whitney U 检验比较两组独立样本。",
            "kruskal_wallis": "使用 Kruskal-Wallis H 检验比较多组独立样本。",
            "mediation": "使用中介分析考察经由中介变量的间接效应。",
            "moderation": "使用调节效应分析检验第三个变量是否调节自变量与因变量间关系的强度或方向。",
            "efa": "使用探索性因素分析考察潜在因素结构。",
        }
        return descriptions.get(test_type, f"本研究使用{test_name}进行统计分析。")
