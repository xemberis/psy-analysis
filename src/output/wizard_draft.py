"""只根据保存的检验结果起草方法与结果，不推断招募人数或未执行的分析。"""

from math import isfinite

from src.analysis.cfa import CFAResult
from src.analysis.sem import SEMResult
from src.analysis.logistic_regression import LogisticResult
from src.output.logistic_summary import logistic_summary
from src.output.latent_summary import latent_summary
from src.analysis.longitudinal import LongitudinalResult
from src.analysis.group_sample import group_p_text, group_number, group_interval
from src.analysis.anova import ANOVAResult
from src.analysis.advanced import AdvancedResult
from src.analysis.chi_square import ChiSquareResult
from src.analysis.correlation import CorrResult
from src.analysis.nonparametric import NonParamResult
from src.analysis.reliability import ReliabilityResult
from src.analysis.ttest import TTestResult
from src.output.correlation_audit import correlation_audit_rows


def sample_note(output):
    meta = output.get("missing_meta") or {}
    before, after = meta.get("original_n"), meta.get("n_after")
    if before is None or after is None:
        return ""
    text = f"本次分析输入 {before} 行数据，预处理后保留 {after} 行。"
    if meta.get("listwise_audit"):
        from src.analysis.data_quality import listwise_audit
        if listwise_audit(meta) and meta["listwise_audit"].get("outside_only"):
            text += f"预处理排除的行中，有 {meta['listwise_audit']['outside_only']} 行仅因计划外数值列缺失被排除。"
    result = output.get("result")
    if isinstance(result, TTestResult) and result.n_input == after and result.n_used is not None:
        if result.test_type == "paired":
            text += f"检验实际使用 {result.n_used} 对完整测量。"
        elif result.n_used != after:
            text += f"检验实际使用 {result.n_used} 行。"
    return text


def _display(number):
    try:
        return f"{number:.3f}" if isfinite(number) else "未计算"
    except (TypeError, ValueError):
        return "未计算"


def _p(number):
    try:
        if isfinite(number) and 0 <= number <= 1:
            return group_p_text(number, 4)
    except (TypeError, ValueError):
        pass
    return "p 未计算"


def result_paragraph(output):
    """只报告可识别的统计量，未记录的项不猜测。"""
    result = output.get("result")
    label = output.get("test_name_zh") or output.get("test_type") or "分析"
    if isinstance(result, LogisticResult):
        return logistic_summary(result)
    if isinstance(result, (CFAResult, SEMResult)):
        return latent_summary(result)
    if isinstance(result, LongitudinalResult):
        return "\n".join([result.apa_text_zh, *(result.warnings or [])])
    if isinstance(result, TTestResult):
        welch = "（Welch 校正）" if result.is_welch else ""
        return (
            f"{label}{welch}，t({result.df}) = {_display(result.t_statistic)}，{_p(result.p_value)}，"
            f"{result.effect_size_name} = {_display(result.effect_size)}。"
            f"均值差为 {group_number(result.mean_diff)}（{result.comparison or '按结果表顺序'}），"
            f"{result.confidence_label} 置信区间为 "
            f"{group_interval(result.ci_lower, result.ci_upper)}。"
        )
    if isinstance(result, ANOVAResult) and result.test_type == "one_way":
        table = result.table
        if {"来源", "df", "F", "p"}.issubset(table.columns):
            between = table[table["来源"] == "组间"]
            within = table[table["来源"] == "组内"]
            if len(between) == len(within) == 1:
                row = between.iloc[0]
                return (
                    f"{label}，F({row['df']}, {within.iloc[0]['df']}) = {_display(row['F'])}，"
                    f"{_p(row['p'])}，{result.effect_size_name} = {_display(result.effect_size)}。"
                )
    if isinstance(result, CorrResult):
        audit = correlation_audit_rows(result)
        basis = "Holm 校正后" if result.uses_holm else "未校正"
        lines = [f"{result.method_label()}。下列 p 值为原始值，星号采用{basis}的 p 值。"]
        if result.coding_label:
            lines.append("分组编码 " + result.coding_label + "。")
        for _, row in audit.head(20).iterrows():
            pair = f"{row['变量 1']}与{row['变量 2']}"
            if row.get("控制变量"):
                pair += f"（控制{row['控制变量']}）"
            p = row["原始 p（未校正）"]
            p_text = "p 未计算" if p == "—" else f"p {p}" if p.startswith("<") else f"p = {p}"
            stars = row.get("显著性标记（Holm 校正）", row.get("显著性标记（未校正）", ""))
            label = result.confidence_label
            lo, hi = row.get(f"{label} CI 下限"), row.get(f"{label} CI 上限")
            ci = f"，{label} CI [{lo:.3f}, {hi:.3f}]" if lo is not None and hi is not None and isfinite(lo) and isfinite(hi) else ""
            lines.append(f"{pair}，N = {row['使用 N']}，相关系数 = {_display(row['相关系数'])}{stars}，{p_text}{ci}。")
        if len(audit) > 20:
            lines.append(f"此处仅列出前 20 对，完整的 {len(audit)} 对结果见逐对明细。")
        return "\n\n".join(lines)
    if isinstance(result, NonParamResult):
        from src.output.formatter import rank_summary
        return rank_summary(result)
    if isinstance(result, ChiSquareResult):
        statistic = f"χ²({result.df}) = {_display(result.chi_sq)}"
        return f"{label}，{statistic}，{_p(result.p_value)}，{result.effect_size_name} = {_display(result.effect_size)}。"
    if isinstance(result, ReliabilityResult):
        from src.output.formatter import reliability_summary
        return f"{label}，{reliability_summary(result)}"
    if isinstance(result, AdvancedResult) and result.test_type == "mediation":
        from src.output.mediation_summary import mediation_summary

        return mediation_summary(result)
    return f"请根据已保存的{label}结果表补充并核对具体统计量。"
