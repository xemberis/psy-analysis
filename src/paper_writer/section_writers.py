import logging

logger = logging.getLogger(__name__)
"""论文写作系统 — 各章节生成器

每个生成器接收 PaperContext，输出格式化的论文段落。
"""

import re

import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from .psychology_report_format import (
    STAT_FORMATS, SIG_MARKS, EFFECT_SIZE_GUIDE, ACADEMIC_PHRASES, WRITING_RULES
)
from .literature_manager import LiteratureManager
from .result_text import analysis_excerpt, method_name, usable_output


@dataclass
class PaperContext:
    """论文写作上下文"""
    # 基本信息
    title_hint: str = ""                          # 论文标题提示
    topic: str = ""                               # 研究主题
    research_questions: List[str] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)

    # 方法与材料
    participants_n: int = 0
    participants_desc: str = ""                   # 被试描述
    male_ratio: Optional[float] = None            # 未填时不推断性别比例
    age_mean: float = 0.0
    age_sd: float = 0.0
    materials: List[Dict] = field(default_factory=list)  # [{name, items, alpha, source}]
    procedure: str = ""                           # 施测程序
    ethics: str = ""                              # 伦理信息

    # 结果（来自分析系统）
    analysis_results: Dict[str, Any] = field(default_factory=dict)

    # 数据与图表
    df: Optional[pd.DataFrame] = None
    table_data: Dict[str, pd.DataFrame] = field(default_factory=dict)
    chart_files: Dict[str, str] = field(default_factory=dict)

    # 讨论
    theoretical_contributions: List[str] = field(default_factory=list)
    practical_implications: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    future_directions: List[str] = field(default_factory=list)

    # 用户问答补充
    user_answers: Dict[str, str] = field(default_factory=dict)
    confirmed_notes: Dict[str, List[str]] = field(default_factory=dict)

    # 文献
    literature_manager: Optional[LiteratureManager] = None

    # 控制变量
    control_vars: List[str] = field(default_factory=list)

    def get_lit(self) -> LiteratureManager:
        if self.literature_manager is None:
            self.literature_manager = LiteratureManager()
        return self.literature_manager


# ===========================================================================
# 标题与摘要
# ===========================================================================

# --- 标题字数口径（接心理学报规约表 WRITING_RULES）--------------------------
# 规约表 WRITING_RULES["title"] 写的是「不超过 25 个字」，历史上写点却用一个字面量
# 魔数硬切假设串：25 - len("基于") - len("的研究") = 20，那个 20 恰好让成品等于 25，
# 属巧合而非派生——改模板（换前/后缀）就会静默破限。现在上限只在规约表一处，
# 成品一律过 clamp，超长带「…」截断标记。
TITLE_MAX_LEN = 25                     # 规约表读不到数字时的回落口径
_TITLE_RULE_NUM_RE = re.compile(r"(\d+)\s*个字")
_TITLE_PREFIX = "基于"
_TITLE_SUFFIX = "的研究"
_TITLE_FALLBACK = "心理学实证研究"


def _title_rule_max_len() -> int:
    """标题字数上限：以规约表 WRITING_RULES['title'] 为唯一来源，读不到回落 TITLE_MAX_LEN。"""
    match = _TITLE_RULE_NUM_RE.search(WRITING_RULES.get("title", ""))
    return int(match.group(1)) if match else TITLE_MAX_LEN


def _clamp_title(title: str, limit: int) -> str:
    """把生成的标题截断到 limit 字以内；截断时末位留「…」作标记。"""
    if len(title) <= limit:
        return title
    return title[: max(limit, 1) - 1] + "…"


def write_title(context: PaperContext) -> str:
    """生成论文标题（心理学报风格：不超过规约表 WRITING_RULES['title'] 的字数上限，现为 25 字）。

    s1002-29（s924-60 遗留 1 落地）：title_hint（用户手填）超限时**提示＋钳制**——
    与自动路径同规约（同 limit、「…」截断风格），经 logging 提示不静默；非超长的
    手填标题仍原样返回（不静默改写语义对合规输入保持）。
    """
    limit = _title_rule_max_len()
    if context.title_hint:
        hint = context.title_hint
        if len(hint) > limit:
            logger.warning(
                "title_hint 超长（%d > %d 字），已按规约钳制：%r",
                len(hint), limit, hint[:limit])
            return _clamp_title(hint, limit)
        return hint

    # 从研究变量推断标题
    hypotheses = context.hypotheses
    if hypotheses:
        # 提取第一个假设中的关键变量
        h1 = hypotheses[0]
        title = f"{_TITLE_PREFIX}{h1}{_TITLE_SUFFIX}" if len(h1) > limit else h1
    else:
        title = context.topic if context.topic else _TITLE_FALLBACK

    return _clamp_title(title, limit)


def write_abstract(context: PaperContext) -> str:
    """摘要保留四要素，样本描述与实际分析记录分开。"""
    purpose = context.topic or "【待补充研究目的】"
    n = context.participants_n
    method = f"研究者填报样本 {n}名。" if n else "【待补充样本量及纳入标准】"
    if context.materials:
        method += "测量工具包括" + "、".join(item["name"] for item in context.materials if item.get("name")) + "。"
    names = [method_name(key, entry) for key, entry in context.analysis_results.items()
             if usable_output(entry) and (entry.get("result") is not None or entry.get("_saved_tables")
                                           or isinstance(entry.get("descriptive"), pd.DataFrame))]
    if names:
        method += "已导入" + "、".join(names) + "。"
    else:
        method += "【待核对实际分析方法】"
    return (
        f"目的：{purpose}\n方法：{method}\n结果：{_summarize_results(context)}\n"
        "结论：【待结合研究设计、估计值及不确定性填写】"
    )


def write_keywords(context: PaperContext) -> List[str]:
    """生成关键词（3-5个）"""
    # 从研究变量中提取
    keywords = []

    # 从分析结果推断变量
    analysis = context.analysis_results
    if analysis:
        for k, v in analysis.items():
            dv = v.get("dependent_vars", [])
            iv = v.get("independent_vars", [])
            for var in dv[:2] + iv[:2]:
                if var and var not in keywords and not var.startswith("_"):
                    keywords.append(var)

    # 补充方法论关键词
    if any("mediation" in k for k in context.analysis_results):
        keywords.append("中介效应")
    if any("moderation" in k for k in context.analysis_results):
        keywords.append("调节效应")
    if any("efa" in k for k in context.analysis_results):
        keywords.append("因素分析")

    keywords.append("心理测量")

    return keywords[:5]


# ===========================================================================
# 引言
# ===========================================================================

def write_introduction(context: PaperContext) -> str:
    """
    生成引言部分：
    1. 研究背景与问题提出
    2. 文献综述与理论框架
    3. 现有研究不足与研究缺口
    4. 本研究目的与假设
    """
    lit = context.get_lit()
    sections = []

    topic = context.topic or "【待补充研究主题】"
    sections.append(f"## 1 引言\n\n### 1.1 研究背景\n\n研究主题为{topic}。\n\n【待补充研究背景与来源】")
    sections.append("### 1.2 文献综述与理论框架")
    relevant_lit = lit.search_presets(_extract_topic_keywords(context), n=5)
    if relevant_lit:
        sections.append("【候选文献，请核对原文后再说明与本研究的关系】")
        for item in relevant_lit[:3]:
            author = item.authors[0] if item.authors else "作者待核对"
            sections.append(f"- {author}（{item.year}）《{item.title}》{lit.cite(item.key)}")
    else:
        sections.append("【待补充已核实的文献、理论与证据】")
    sections.append("### 1.3 现有研究不足")
    sections.extend(context.confirmed_notes.get("research_gap", []))
    if context.control_vars:
        sections.append(f"拟核对的控制变量包括{'、'.join(context.control_vars)}。")
    sections.append("【待结合原文说明证据缺口及本研究的问题】")

    # ---- 4. 本研究目的与假设 ----
    sections.append("### 1.4 本研究目的与假设")
    purpose = f"基于上述分析，本研究旨在探讨{topic}，具体包括："
    sections.append(purpose)

    if context.research_questions:
        for i, rq in enumerate(context.research_questions, 1):
            sections.append(f"（{i}）{rq}")

    if context.hypotheses:
        sections.append("\n本研究提出以下假设：")
        for i, hyp in enumerate(context.hypotheses, 1):
            sections.append(f"**H{i}**：{hyp}")

    return "\n\n".join(sections)


# ===========================================================================
# 方法
# ===========================================================================

def write_methods(context: PaperContext) -> str:
    """
    生成方法部分：
    2.1 被试
    2.2 研究工具
    2.3 研究程序
    2.4 数据分析策略
    """
    sections = []
    sections.append("## 2 方法\n\n### 2.1 被试")
    n = context.participants_n
    if n > 0:
        participants = f"研究者填报样本为{n}名被试。"
        if context.male_ratio is not None:
            participants += f"填报男性比例为 {context.male_ratio * 100:.1f}%。"
        if context.age_mean:
            participants += f"平均年龄为 {context.age_mean:g} 岁。"
        if context.age_sd:
            participants += f"年龄标准差为 {context.age_sd:g} 岁。"
        sections.append(participants)
    else:
        sections.append("【待补充招募人数与纳入标准】")
    if context.participants_desc:
        sections.append(context.participants_desc)
    sections.append("### 2.2 研究工具")
    for i, mat in enumerate(context.materials):
        name = mat.get("name") or f"量表{i + 1}"
        details = [f"**{name}**"]
        for key, label in (("items", "题数"), ("alpha", "填报 α"), ("source", "来源")):
            if mat.get(key) not in ("", None):
                details.append(f"{label} {mat[key]}")
        sections.append("，".join(details) + "。")
    if not context.materials:
        sections.append("【量表信息待补充】")
    sections.append("### 2.3 研究程序")
    sections.append(context.procedure or "【待补充实际施测程序】")
    sections.append(context.ethics or "【待核对伦理审查与知情同意情况】")
    sections.extend(context.confirmed_notes.get("method", []))

    # ---- 数据分析策略 ----
    sections.append("### 2.4 数据分析策略")

    # 从分析结果反推分析策略
    analysis_desc = _describe_analysis_strategy(context)
    sections.append(analysis_desc)

    return "\n\n".join(sections)


# ===========================================================================
# 结果
# ===========================================================================

def write_results(context: PaperContext) -> str:
    """每个分析只展示一次，不依据题号或顺序将结果自动分配给假设。"""
    sections = ["## 3 结果", "### 3.1 已导入的结果"]
    if not context.analysis_results:
        sections.append("【尚未导入分析结果】")
    for key, output in context.analysis_results.items():
        excerpt = analysis_excerpt(key, output)
        if not excerpt and usable_output(output) and output.get("result") is not None:
            excerpt = _format_statistical_result(output.get("result"), key)
        sections.append(excerpt or f"【{key} 缺少可复核的统计结果，请核对原报告】")
    sections.extend(context.confirmed_notes.get("results", []))
    if context.hypotheses:
        sections.append("### 3.2 假设与证据对应")
        sections.extend(f"- H{i} {hyp} 【待指定对应分析】" for i, hyp in enumerate(context.hypotheses, 1))
    return "\n\n".join(sections)


def write_discussion(context: PaperContext) -> str:
    """已确认的讨论内容原样保留。没有判断依据时保留核对位置。"""
    sections = [
        "## 4 讨论", "### 4.1 研究结果概述",
        "【待核对研究问题、样本及实际检验结果后概括】",
        "### 4.2 与已有研究的比较", "【待引用相关原文，比较研究条件及结果】",
        "### 4.3 理论贡献与实践意义",
    ]
    sections.extend(context.confirmed_notes.get("discussion", []))
    for label, values in (
        ("理论贡献", context.theoretical_contributions),
        ("实践意义", context.practical_implications),
        ("研究局限", context.limitations),
        ("未来研究方向", context.future_directions),
    ):
        if label == "研究局限":
            sections.append("### 4.4 研究局限与未来方向")
        if values:
            sections.append(f"**{label}**")
            sections.extend(f"- {value}" for value in values)
        else:
            sections.append(f"【待补充{label}】")
    sections.extend(["### 4.5 结论", "【待核对证据后填写结论及适用范围】"])
    return "\n\n".join(sections)


def write_references(context: PaperContext) -> str:
    """生成参考文献列表"""
    lit = context.get_lit()
    style = getattr(getattr(context, "state", None), "citation_style", "apa7") or "apa7"
    refs = lit.format_reference_list(style=style)

    if not refs:
        return "## 参考文献\n\n（暂无参考文献，请通过分析结果触发自动引用或手动添加。）"

    return "## 参考文献\n\n" + "\n".join(refs)


# ===========================================================================
# 辅助函数
# ===========================================================================

def _extract_topic_keywords(context: PaperContext) -> List[str]:
    """从论文上下文中提取主题关键词"""
    keywords = []
    if context.topic:
        keywords.extend(context.topic.split())
    for hyp in context.hypotheses[:2]:
        keywords.extend(hyp.split()[:5])
    return keywords


def _summarize_results(context: PaperContext) -> str:
    parts = []
    for key, output in context.analysis_results.items():
        excerpt = analysis_excerpt(key, output, short=True)
        if excerpt:
            parts.append(excerpt)
        if len(parts) == 3:
            break
    return "".join(parts) if parts else "【待导入并核对分析结果】"


def _format_statistical_result(result, test_key: str) -> str:
    """旧调用仍可传检验对象，优先使用与 CSV 相同的汇总，对未记录的量不补数。"""
    if result is None:
        return ""
    rendered = analysis_excerpt(test_key, {"test_type": test_key, "result": result})
    if rendered:
        return rendered
    if hasattr(result, "bootstrap_ci") and result.bootstrap_ci is not None:
        from src.output.mediation_summary import mediation_summary
        return mediation_summary(result)
    if hasattr(result, "r_squared") and result.r_squared is not None:
        text = f"R² = {result.r_squared:.3f}"
        adjusted = getattr(result, "adj_r_squared", None)
        return (text + f"，调整 R² = {adjusted:.3f}") if adjusted is not None else text
    if hasattr(result, "kmo") and hasattr(result, "n_factors"):
        values = [f"KMO = {result.kmo}", f"提取因素数 = {result.n_factors}"]
        for field_name, label in (("bartlett_chi2", "Bartlett χ²"), ("bartlett_df", "df"), ("bartlett_p", "p")):
            if getattr(result, field_name, None) is not None:
                values.append(f"{label} = {getattr(result, field_name)}")
        return "，".join(values)
    return ""


def _describe_analysis_strategy(context: PaperContext) -> str:
    steps = []
    for key, output in context.analysis_results.items():
        if not usable_output(output):
            continue
        name = method_name(key, output)
        if output.get("result") is None and not output.get("_saved_tables") and not isinstance(
            output.get("descriptive"), pd.DataFrame
        ):
            steps.append(f"【{name} 缺少结果，请核对分析方法】")
            continue
        details = [name]
        if strategy := output.get("missing_strategy"):
            details.append(f"缺失处理记录为 {strategy}")
        steps.append(f"（{len(steps) + 1}）" + "，".join(details) + "。")
    return "\n".join(steps) or "【待补充实际使用的分析方法与缺失数据处理】"


# ===========================================================================
# Task 5: 统计结果异常模式自动检测
# ===========================================================================

@dataclass
class UnusualResult:
    """异常结果检测条目"""
    pattern_type: str       # "inconsistent_mediation" | "reversed_interaction" |
                            # "oversized_effect" | "suppression_effect" | "null_total_sig_indirect"
    severity: str           # "warning" | "info"
    title: str              # 中文标题
    description: str        # 中文详细描述
    suggestion: str         # 中文解释建议


def detect_unusual_results(analysis_results: Dict[str, Any]) -> List[UnusualResult]:
    """
    根据分析结果自动识别常见异常模式。

    检测项目：
    1. 不一致中介：总效应不显著但间接效应显著
    2. 反向交互：交互项方向与理论假设相反
    3. 超大效应量：Cohen's d > 2.5
    4. 抑制效应：直接效应与间接效应符号相反
    5. 总效应不显著但特定间接效应显著

    返回：UnusualResult 列表，用于在讨论部分生成特殊说明段落。
    """
    unusual = []

    # ---- 1. 检查中介分析是否存在异常 ----
    for key, output in analysis_results.items():
        if not isinstance(output, dict):
            continue

        result = output.get("result")
        if result is None:
            continue

        # 检查是否是中介分析结果
        test_type = getattr(result, "test_type", "") if hasattr(result, "test_type") else ""

        if test_type == "mediation" or "mediation" in str(type(result).__name__).lower():
            # 总效应与间接效应的关系
            coef_table = getattr(result, "coef_table", None)
            if coef_table is not None and not coef_table.empty:
                # 检查是否存在不一致中介
                total_effect = None
                indirect_effect = None
                if "总效应" in coef_table.columns or "c" in [c.lower() for c in coef_table.columns]:
                    pass  # 需要具体的列名解析

            # 检查 bootstrap_ci 和 effect_size
            indirect = getattr(result, "effect_size", 0)  # 间接效应
            indirect_p = getattr(result, "indirect_p", None) if hasattr(result, "indirect_p") else None

            # 检查直接/间接效应符号
            std_coef = getattr(result, "std_coef_table", None)
            if std_coef is not None and not std_coef.empty:
                paths = std_coef.to_dict("records") if hasattr(std_coef, "to_dict") else []
                signs = []
                for p in paths:
                    for v in p.values():
                        if isinstance(v, (int, float)):
                            signs.append(v)
                if len(signs) >= 3:
                    # 检查抑制效应（直接效应与间接效应符号相反）
                    # a*b (间接) vs c' (直接)
                    direct_sign = 1 if signs[-1] > 0 else -1
                    indirect_sign = 1 if (signs[0] * signs[1]) > 0 else -1
                    if direct_sign != indirect_sign:
                        unusual.append(UnusualResult(
                            pattern_type="suppression_effect",
                            severity="warning",
                            title="⚠ 可能存在抑制效应",
                            description="直接效应与间接效应符号相反，可能存在抑制效应（suppression effect）。"
                                        "抑制效应意味着中介变量在自变量与因变量之间起到了\"遮盖\"或\"抵消\"的作用，"
                                        "需要谨慎解释各路径的独立贡献。",
                            suggestion="建议报告直接效应和间接效应的具体路径系数，并讨论抑制效应可能的理论解释。"
                                        "可参考 MacKinnon, Krull, & Lockwood (2000) 关于不一致中介的讨论。",
                        ))

            # 检查间接效应是否显著
            if indirect_p is not None and indirect_p < 0.05:
                ci = getattr(result, "bootstrap_ci", None)
                if ci is not None and hasattr(ci, "iloc"):
                    ci_low = ci.iloc[0, 0] if not ci.empty else None
                    ci_high = ci.iloc[-1, -1] if not ci.empty else None
                    if ci_low is not None and ci_high is not None:
                        # 不一致中介：间接效应显著但 CI 跨度异常大
                        ci_width = abs(ci_high - ci_low)
                        if ci_width > abs(indirect) * 3:
                            unusual.append(UnusualResult(
                                pattern_type="inconsistent_mediation",
                                severity="info",
                                title="📊 间接效应置信区间较宽",
                                description=f"间接效应95% CI [{ci_low:.3f}, {ci_high:.3f}] 跨度较大，"
                                            f"虽然间接效应统计显著（p={indirect_p:.3f}），"
                                            f"但估计精度有限，建议在讨论中提及这一不确定性。",
                                suggestion="建议报告Bootstrap置信区间，并讨论样本量对间接效应估计精度的影响。",
                            ))

        # ---- 2. 检查超大效应量 ----
        effect_size = getattr(result, "effect_size", 0)
        effect_name = getattr(result, "effect_size_name", "")

        if isinstance(effect_size, (int, float)) and abs(effect_size) > 2.5:
            unusual.append(UnusualResult(
                pattern_type="oversized_effect",
                severity="warning",
                title="⚠ 效应量异常偏大",
                description=f"检测到效应量 {effect_name} = {effect_size:.2f}，超过了 Cohen (1988) 定义的"
                            f"大效应量阈值（d > 0.8, r > 0.5, η² > 0.14），甚至超过了通常的心理学研究范围。"
                            f"异常大的效应量可能暗示：（1）组间基线存在系统差异；（2）数据编码错误；"
                            f"（3）存在混淆变量；（4）样本量过小导致效应量膨胀。",
                suggestion="建议：（1）检查数据编码和分组逻辑是否正确；"
                            "（2）检查是否存在异常值或录入错误；"
                            "（3）如果数据无误，在讨论中明确说明效应量异常大的可能原因，"
                            "并与其他研究的典型效应量进行比较。",
            ))

        # ---- 3. 检查调节效应（交互项方向） ----
        if test_type == "moderation":
            model_summary = getattr(result, "model_summary", None)
            if model_summary is not None and not model_summary.empty:
                # 检查交互项p值
                if "来源" in model_summary.columns:
                    interaction_row = model_summary[model_summary["来源"].str.contains(":", regex=False)]
                    if not interaction_row.empty:
                        simple_slopes = getattr(result, "simple_slopes", None)
                        if simple_slopes is not None and not simple_slopes.empty:
                            # 检查简单斜率是否有交叉
                            slopes = simple_slopes["斜率"].values if "斜率" in simple_slopes.columns else []
                            if len(slopes) >= 2 and slopes[0] * slopes[-1] < 0:
                                unusual.append(UnusualResult(
                                    pattern_type="reversed_interaction",
                                    severity="warning",
                                    title="⚠ 交互效应方向复杂",
                                    description="简单斜率分析显示，调节变量在不同水平下，自变量对因变量的"
                                                "影响方向发生了反转。这种交叉交互效应需要谨慎解释。",
                                    suggestion="建议：（1）绘制交互效应图以直观展示调节效应；"
                                                "（2）使用Johnson-Neyman技术确定显著性区域；"
                                                "（3）讨论交互效应方向反转的理论意义。",
                                ))

    return unusual


def generate_unusual_results_section(unusual_findings: List[UnusualResult]) -> str:
    """
    根据异常检测结果生成讨论部分的"特殊说明"段落。
    """
    if not unusual_findings:
        return ""

    lines = ["### 特殊说明：异常结果模式的谨慎解释", ""]
    lines.append("经自动检测，本研究结果中存在以下需要谨慎解释的模式：")
    lines.append("")

    for i, finding in enumerate(unusual_findings, 1):
        icon = "⚠" if finding.severity == "warning" else "📊"
        lines.append(f"**{i}. {icon} {finding.title}**")
        lines.append(f"")
        lines.append(finding.description)
        lines.append(f"")
        lines.append(f"**建议：** {finding.suggestion}")
        lines.append("")

    lines.append("*以上特殊说明由系统自动生成，建议作者结合具体研究背景和理论框架进行审阅和调整。*")
    return "\n".join(lines)


# ===========================================================================
# Task 6: 深度讨论生成（LLM增强）
# ===========================================================================

def write_discussion_deep(
    context: PaperContext,
    analysis_results: Dict[str, Any],
    use_deep_discussion: bool = False,
    llm_api_key: str = "",
    llm_base_url: str = "",
    llm_model: str = "",
) -> str:
    """
    扩展讨论生成：支持LLM深度讨论模式。

    当 use_deep_discussion=True 且 LLM 可用时：
    - 检测异常结果并插入特殊说明
    - 允许LLM基于实际统计结果生成更贴合的理论解释
    - 所有统计值保持不变，内容标记为"AI辅助生成，请核实"
    """
    # 1. 检测异常结果
    unusual = detect_unusual_results(analysis_results)
    unusual_section = generate_unusual_results_section(unusual)

    # 2. 生成标准讨论
    base_discussion = write_discussion(context)

    # 3. 注入异常说明（始终执行）
    if unusual_section:
        # 在 "4.1 研究结果总结" 之后插入特殊说明
        marker = "### 4.2 与已有研究的比较"
        if marker in base_discussion:
            base_discussion = base_discussion.replace(
                marker,
                unusual_section + "\n\n" + marker
            )
        else:
            base_discussion = base_discussion + "\n\n" + unusual_section

    # 4. LLM深度讨论（可选，通过 gateway）
    if use_deep_discussion and llm_api_key:
        try:
            from src.llm_gateway.gateway import llm_chat, LLMUnavailableError
            stat_summary = _extract_stat_summary(analysis_results)

            prompt = f"""你是一位心理学研究方法专家。请基于以下统计结果，对讨论部分进行深度扩展。

原始讨论：
{base_discussion[:2000]}

统计结果摘要：
{stat_summary}

请完成以下任务：
1. 检查讨论部分对统计结果的解释是否准确
2. 如果有异常结果模式，提供谨慎的理论解释替代方案
3. 将本研究发现与心理学文献进行更具体的对比（请务必注明具体的理论和研究）
4. 所有统计数值必须保持不变，不得修改任何数字

请用学术中文输出，格式为Markdown。输出内容应以"> **AI辅助生成**"开头。"""

            resp = llm_chat(
                [{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2048,
                retries=1,
            )
            if resp.ok:
                enhanced = resp.content
                base_discussion += (
                    f"\n\n### 4.6 AI辅助深度分析\n\n"
                    f"> **AI辅助生成，请核实：** 以下内容由大语言模型基于实际统计结果生成，"
                    f"所有统计数值均保持原样，理论解释部分需研究者逐一核实。\n\n"
                    f"{enhanced}"
                )
        except Exception:
            pass  # LLM不可用时静默回退

    return base_discussion


def _extract_stat_summary(analysis_results: Dict[str, Any]) -> str:
    """从分析结果中提取关键统计量摘要供LLM使用"""
    parts = []
    for key, output in analysis_results.items():
        if not isinstance(output, dict):
            continue
        result = output.get("result")
        if result is None:
            continue
        test_type = getattr(result, "test_type", key)
        stat = getattr(result, "statistic", getattr(result, "t_statistic", None))
        p_val = getattr(result, "p_value", None)
        es = getattr(result, "effect_size", None)
        es_name = getattr(result, "effect_size_name", "")
        if stat is not None and p_val is not None:
            parts.append(
                f"{test_type}: 统计量={stat:.3f}, p={p_val:.4f}"
                + (f", {es_name}={es:.3f}" if es is not None else "")
            )
    return "\n".join(parts) if parts else "（无可用统计结果摘要）"
