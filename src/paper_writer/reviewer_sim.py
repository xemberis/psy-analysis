"""审稿人 #2 预审模拟器（Reviewer #2 Pre-Review Simulator）。

零外部模型依赖的确定性方法学红旗检查清单，覆盖心理学期刊（APA / 心理学报 / 心理科学进展）
最常见的 8 类退修/拒稿痛点，并自动生成结构化逐条回复模板（Response to Reviewers）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ReviewComment:
    """单条审稿意见。"""
    severity: str       # "major" | "minor" | "note"
    category: str       # 方法学分类
    issue: str          # 问题描述
    suggestion: str     # 修改建议
    evidence: str = ""  # 命中依据


@dataclass
class ReviewerAuditResult:
    """审稿人 #2 预审汇总结果。"""
    comments: List[ReviewComment] = field(default_factory=list)
    major_count: int = 0
    minor_count: int = 0
    readiness_score: int = 100
    summary_zh: str = ""


def run_reviewer_audit(
    paper_text: str = "",
    *,
    analysis_outputs: Optional[List[Dict[str, Any]]] = None,
    prereg_lock: Optional[Dict[str, Any]] = None,
    study_meta: Optional[Dict[str, Any]] = None,
) -> ReviewerAuditResult:
    """执行确定性心理学论文方法学预审检查。"""
    text = paper_text or ""
    outputs = list(analysis_outputs or [])
    meta = dict(study_meta or {})
    comments: List[ReviewComment] = []

    methods_run = {str(o.get("test_type", "")).lower() for o in outputs if isinstance(o, dict)}
    design_kind = str(meta.get("design_type", "")).lower()

    # 1. 横断面设计使用因果措辞
    causal_hits = re.findall(r"(导致|引起|造成|决定性地影响了|causes?|caused\s+by|proves?\s+that)", text, re.IGNORECASE)
    is_cross_sectional = ("横断面" in text or "cross-sectional" in text.lower() or "cross" in design_kind or "问卷" in design_kind)
    if causal_hits and is_cross_sectional:
        comments.append(ReviewComment(
            severity="major",
            category="因果推断边界",
            issue="横断面/问卷研究正文中出现了强因果措辞（如「导致」「引起」）。",
            suggestion="请将因果表述改为「预测」「相关」「正向关联」或在局限部分明确说明无法确立因果方向。",
            evidence=f"命中词：{', '.join(sorted(set(causal_hits))[:5])}",
        ))

    # 2. 缺少效应量或置信区间报告
    has_p = bool(re.search(r"p\s*[<=>]\s*\.?\d", text, re.IGNORECASE))
    has_es = bool(re.search(r"(Cohen'?s\s*d|η²|eta|R²|β\s*=|r\s*=|CFI|RMSEA|95%\s*CI|置信区间)", text, re.IGNORECASE))
    if has_p and not has_es:
        comments.append(ReviewComment(
            severity="major",
            category="统计报告规范 (APA 7)",
            issue="正文报告了显著性 p 值，但未见效应量（d / η² / β / R²）或 95% 置信区间。",
            suggestion="按 APA 7th 规范，为每个主要推断检验补充效应量点估计与 95% 置信区间。",
            evidence="检测到 p 值但未匹配到效应量/CI 关键字。",
        ))

    # 3. p 值规范格式检查（如 p = 0.000 或未去前导 0）
    if re.search(r"p\s*=\s*0?\.000\b", text, re.IGNORECASE):
        comments.append(ReviewComment(
            severity="minor",
            category="统计报告规范 (APA 7)",
            issue="存在「p = 0.000」或「p = .000」不规范写法。",
            suggestion="APA 7th 要求极小 p 值应写作「p < .001」，不可写作 p = 0.000。",
            evidence="正则命中 p = 0.000",
        ))

    # 4. 自陈问卷缺少共同方法偏差（CMV）检验
    is_survey = ("问卷" in text or "量表" in text or "self-report" in text.lower() or "survey" in design_kind)
    has_cmv = ("共同方法偏差" in text or "Harman" in text or "ULMC" in text or "common_method_bias" in methods_run)
    if is_survey and not has_cmv:
        comments.append(ReviewComment(
            severity="major",
            category="共同方法偏差 (CMV)",
            issue="研究涉及自陈问卷/量表数据，但未见共同方法偏差检验（如 Harman 单因素检验或 ULMC 潜因子法）。",
            suggestion="建议在数据分析工作台运行「共同方法偏差检验（CMV）」，并在结果开头报告 Harman 与 ULMC 结果。",
            evidence="正文含问卷/量表关键词，未检测到 CMV 报告。",
        ))

    # 5. 量表研究缺少信度报告（α / ω）
    has_rel = bool(re.search(r"(Cronbach|α\s*=|ω\s*=|McDonald|组合信度|CR\s*=)", text, re.IGNORECASE)) or bool(
        methods_run & {"cronbach_alpha", "mcdonalds_omega", "mcdonald_omega", "composite_reliability"}
    )
    if is_survey and not has_rel:
        comments.append(ReviewComment(
            severity="major",
            category="心理测量质量",
            issue="使用量表/问卷测量构念，但未报告内部一致性信度（Cronbach's α 或 McDonald's ω）。",
            suggestion="在方法-研究工具部分补充各量表在本样本中的 Cronbach's α / McDonald's ω 及 95% CI。",
            evidence="未检测到 α/ω 信度报告。",
        ))

    # 6. 样本量缺少先验统计检验力说明
    n_val = meta.get("n_total")
    if n_val is None:
        m_n = re.search(r"\bN\s*=\s*(\d+)", text)
        if m_n:
            n_val = int(m_n.group(1))
    has_power = bool(re.search(r"(检验力|统计效力|G\*Power|power\s*analysis|1\s*-\s*β)", text, re.IGNORECASE))
    if n_val is not None and n_val < 100 and not has_power:
        comments.append(ReviewComment(
            severity="major",
            category="样本量与统计效力",
            issue=f"样本量偏小（N = {n_val}）且未见先验统计检验力分析（Power Analysis）说明。",
            suggestion="请补充先验样本量估算依据（效应量、α、目标效力 1-β）或在局限中说明低统计效力风险。",
            evidence=f"检测到 N = {n_val} 且无检验力说明。",
        ))

    # 7. 前提假设检验说明缺失（方差分析/重复测量/正态性/球形度）
    if (methods_run & {"one_way_anova", "two_way_anova", "repeated_measures_anova", "mixed_anova"}) or re.search(r"方差分析|ANOVA", text):
        has_assump = bool(re.search(r"(正态|Shapiro|Levene|方差齐性|球形|Mauchly|Greenhouse-Geisser|Welch)", text, re.IGNORECASE))
        if not has_assump:
            comments.append(ReviewComment(
                severity="minor",
                category="前提假设核查",
                issue="使用了方差分析，但未说明正态性、方差齐性（Levene）或球形假设（Mauchly/GG 校正）检验情况。",
                suggestion="补充前提假设核查结果，或在假设不满足时报告 Welch / Greenhouse-Geisser 校正结果。",
                evidence="检测到 ANOVA 但未见前提假设描述。",
            ))

    # 8. 预注册锁定核对（如提供 prereg_lock）
    if prereg_lock and isinstance(prereg_lock, dict):
        from src.experiment_design.preregistration import verify_prereg_lock
        actual = {
            "primary_test": next(iter(methods_run), meta.get("primary_test", "")),
            "n_total": n_val,
            "alpha": meta.get("alpha", 0.05),
        }
        ver = verify_prereg_lock(prereg_lock, actual)
        for dev in ver.get("deviations") or []:
            comments.append(ReviewComment(
                severity="major",
                category="预注册一致性 (OSF/AsPredicted)",
                issue=f"实际分析与预注册锁定计划存在偏离：{dev}",
                suggestion="请在论文「对预注册计划的偏离说明」小节中透明披露该变动及原因，并将新增分析标为探索性。",
                evidence=f"lock_sha256={prereg_lock.get('sha256', '')[:12]}",
            ))

    major_cnt = sum(1 for c in comments if c.severity == "major")
    minor_cnt = sum(1 for c in comments if c.severity == "minor")
    score = max(20, 100 - major_cnt * 15 - minor_cnt * 6)
    summary = (
        f"审稿人 #2 预审共识别 {major_cnt} 项主要问题（Major）、{minor_cnt} 项次要问题（Minor），"
        f"投稿就绪度估算 {score}/100 分。"
        if comments else "🎉 审稿人 #2 核心方法学清单全部通过（100/100），可直接进入润色与投稿阶段。"
    )
    return ReviewerAuditResult(
        comments=comments,
        major_count=major_cnt,
        minor_count=minor_cnt,
        readiness_score=score,
        summary_zh=summary,
    )


def export_response_to_reviewers_md(audit: ReviewerAuditResult, *, manuscript_title: str = "本研究稿件") -> str:
    """将审稿预审意见导出为标准逐条回复模板（Response to Reviewers, Markdown）。"""
    lines = [
        f"# Response to Reviewers — {manuscript_title}",
        "",
        f"> 预审汇总：{audit.summary_zh}",
        "",
    ]
    if not audit.comments:
        lines.append("当前未发现待修方法学红旗项。")
        return "\n".join(lines)

    for idx, c in enumerate(audit.comments, start=1):
        tag = "Major Comment" if c.severity == "major" else "Minor Comment"
        lines.extend([
            f"## {tag} {idx}（{c.category}）",
            f"- **Reviewer Comment**: {c.issue}",
            f"- **Recommended Action**: {c.suggestion}",
            f"- **Evidence**: {c.evidence or '—'}",
            "- **Author Response**: 感谢审稿专家的宝贵意见。我们已按建议在稿件第 X 页修改如下：……",
            "",
        ])
    return "\n".join(lines)
