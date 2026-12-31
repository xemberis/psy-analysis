"""结果格式化：将分析结果转换为 APA7 格式文本（支持中英双语）

包含效应量强制检查：APA7 要求所有推断统计必须报告效应量。
"""

from numbers import Real
from typing import Dict, Any, Optional, Tuple

from src.analysis.reliability import ReliabilityResult, retest_text
from src.analysis.nonparametric import NonParamResult
from src.analysis.cfa import CFAResult
from src.analysis.sem import SEMResult
from src.analysis.logistic_regression import LogisticResult
from src.output.logistic_summary import logistic_summary
from src.output.latent_summary import latent_summary
from src.analysis.longitudinal import LongitudinalResult
from src.analysis.group_sample import group_p_text, group_number, group_interval
from src.analysis.ttest import TTestResult
from src.analysis.regression import RegressionResult
from src.analysis.anova import ANOVAResult
from src.analysis.correlation import CorrResult
from src.analysis.chi_square import ChiSquareResult
from src.analysis.advanced import AdvancedResult
from src.output.mediation_summary import mediation_summary
from config.settings import get_output_language


def _lang() -> str:
    return get_output_language()


def format_result_summary(output: Dict[str, Any]) -> str:
    """生成分析结果的 APA7 格式摘要文本（根据当前语言）"""
    result = output.get("result")
    if result is None:
        return _T("无分析结果。", "No analysis result.")

    if isinstance(result, NonParamResult):
        return rank_summary(result)
    if getattr(result, "test_type", None) in ("manova", "mancova"):
        from src.output.manova_summary import manova_summary
        return manova_summary(result, en=_lang() == "en")
    if isinstance(result, ReliabilityResult):
        return reliability_summary(result, en=_lang() == "en")
    if isinstance(result, LogisticResult):
        return logistic_summary(result)
    if isinstance(result, (CFAResult, SEMResult)):
        return latent_summary(result)
    if isinstance(result, LongitudinalResult):
        return "\n".join([result.apa_text_zh, *(result.warnings or [])])
    if isinstance(result, TTestResult):
        return _format_ttest(result)
    elif isinstance(result, RegressionResult):
        return _format_regression(result)
    elif isinstance(result, ANOVAResult):
        return _format_anova(result)
    elif isinstance(result, CorrResult):
        return _format_correlation(result)
    elif isinstance(result, ChiSquareResult):
        return _format_chi_square(result)
    elif isinstance(result, AdvancedResult) and result.test_type == "ancova":
        from src.output.ancova_summary import ancova_test
        statement = ancova_test(result, en=_lang() == "en")
        return "ANCOVA. " + (statement or _T("缺少组间检验统计量。", "Group test unavailable."))
    elif isinstance(result, AdvancedResult) and result.test_type in ("mediation", "serial_mediation"):
        return mediation_summary(result, en=_lang() == "en")
    elif isinstance(result, AdvancedResult) and result.test_type == "moderated_mediation":
        from .conditional_summary import conditional_summary
        return conditional_summary(result, en=_lang() == "en")
    else:
        return _T("未知结果类型。", "Unknown result type.")


def rank_summary(result):
    names = {"mann_whitney": ("Mann-Whitney", "U"), "wilcoxon": ("Wilcoxon", "W"),
             "kruskal_wallis": ("Kruskal-Wallis", "H"), "friedman": ("Friedman", "χ²")}
    test, stat = names[result.test_type]
    group = result.group_stats
    parts = [test]
    if group is not None and not group.empty:
        if result.test_type in ("kruskal_wallis", "friedman"):
            stat += f"({len(group)-1})"
        if "N" in group:
            n = group.N.sum() if result.test_type in ("mann_whitney", "kruskal_wallis") else group.N.iloc[0]
            parts.append(f"N = {int(n)}")
        if "检验有效N" in group:
            parts.append(f"n (nonzero) = {int(group['检验有效N'].iloc[0])}")
    parts.extend([f"{stat} = {result.statistic:.3f}", group_p_text(result.p_value),
                  f"{result.effect_size_name} = {result.effect_size:.3f}"])
    if result.dunn_p_column:
        parts.append("Dunn " + result.dunn_p_column)
    return ", ".join(parts) + "."


def reliability_summary(result, en=False):
    metric = result.metric_label
    if not result.is_estimable:
        return metric + (" not estimable." if en else " 无法估计。")
    def number(value):
        return retest_text(value) if result.test_type in ("test_retest", "split_half", "cronbach_alpha") else f"{value:.3f}"

    parts = [f"{metric} = {number(result.estimate)}", f"N = {result.n_cases}"]
    if result.agreement_design:
        parts.append(result.agreement_design)
        if result.kappa_weights and result.category_order:
            parts.append(" → ".join(map(str, result.category_order)))
    if result.has_interval:
        parts.append(f"{result.confidence_label} CI [{number(result.ci_lower)}, {number(result.ci_upper)}]")
    else:
        parts.append("CI unavailable" if en else "未估计置信区间")
    if result.bootstrap_requested:
        prefix = "Valid bootstrap draws" if en else "有效重抽"
        parts.append(f"{prefix} {result.bootstrap_valid}/{result.bootstrap_requested}")
    return (", " if en else "，").join(parts) + ("." if en else "。")


def _T(zh: str, en: str) -> str:
    """根据当前输出语言返回对应文本"""
    return zh if _lang() == "zh" else en


def _format_regression(r: RegressionResult) -> str:
    en = _lang() == "en"
    labels = {
        "linear": ("简单线性回归", "Simple linear regression"),
        "multiple": ("多元回归", "Multiple regression"),
        "hierarchical": ("层次回归最终模型", "Hierarchical regression, final model"),
    }
    method = labels.get(r.test_type, ("回归", "Regression"))[int(en)]
    parts = [method]
    if r.n_used is not None:
        parts.append(f"N = {r.n_used}")
    adjusted = "adjusted R²" if en else "调整 R²"
    parts.extend([f"R² = {r.r_squared:.4f}", f"{adjusted} = {r.adj_r_squared:.4f}"])
    if r.f_stat is None or r.f_p is None:
        parts.append("F test unavailable" if en else "无法进行整体 F 检验")
    else:
        parts.append(f"F = {r.f_stat:.6g}")
        parts.append("p < .001" if r.f_p < .001 else f"p = {r.f_p:.6g}")
    return (", " if en else "，").join(parts) + ("." if en else "。")


def _format_ttest(r: TTestResult) -> str:
    lang = _lang()
    is_en = (lang == "en")
    sig_zh = "显著" if r.p_value < 0.05 else "不显著"
    sig_en = "significant" if r.p_value < 0.05 else "not significant"
    welch_note_zh = "（Welch校正）" if r.is_welch else ""
    welch_note_en = " (Welch's correction)" if r.is_welch else ""

    if r.test_type == "independent":
        g1, g2 = r.group_stats["组别"].values[:2]
        m1, m2 = (group_number(v, 2) for v in r.group_stats["M"].values[:2])
        if is_en:
            return (
                f"An independent-samples t-test{welch_note_en} revealed a {sig_en} difference "
                f"between the {g1} group (M = {m1}) and the {g2} group (M = {m2}), "
                f"t({r.df:.2f}) = {r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}, "
                f"{r.effect_size_name} = {r.effect_size:.3f}. "
                f"Mean difference = {group_number(r.mean_diff)}, {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}."
            )
        return (
            f"独立样本t检验{welch_note_zh}结果显示，{g1}组和{g2}组之间"
            f"存在{sig_zh}差异（t({r.df:.2f})={r.t_statistic:.3f}, "
            f"{group_p_text(r.p_value, 4)}, {r.effect_size_name}={r.effect_size:.3f}）。\n\n"
            f"均值：{g1}组={m1}, {g2}组={m2}, "
            f"均值差={group_number(r.mean_diff)} {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}"
        )

    elif r.test_type == "paired":
        comparison = getattr(r, "comparison", "")
        if is_en:
            contrast = comparison or "the two paired measurements"
            return (
                f"A paired-samples t-test for {contrast} yielded a {sig_en} difference, "
                f"t({r.df}) = {r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}, "
                f"{r.effect_size_name} = {r.effect_size:.3f}. "
                f"Mean difference = {group_number(r.mean_diff)}, {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}."
            )
        return (
            f"配对样本t检验结果显示，{comparison or '两项配对测量'}的差异{sig_zh}"
            f"（t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}, "
            f"{r.effect_size_name}={r.effect_size:.3f}）。\n\n"
            f"均值差={group_number(r.mean_diff)} {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}"
        )

    elif r.test_type == "one_sample":
        if is_en:
            sig_desc = (
                "significantly higher than"
                if (r.p_value < 0.05 and r.mean_diff > 0) else
                ("significantly lower than" if (r.p_value < 0.05 and r.mean_diff < 0) else "not significantly different from")
            )
            return (
                f"A one-sample t-test showed that the sample mean was {sig_desc} the test value, "
                f"t({r.df}) = {r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}, "
                f"{r.effect_size_name} = {r.effect_size:.3f}. "
                f"Mean difference = {group_number(r.mean_diff)}, {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}."
            )
        sig_zh = "显著高于" if (r.p_value < 0.05 and r.mean_diff > 0) else \
              ("显著低于" if (r.p_value < 0.05 and r.mean_diff < 0) else "与检验值的差异未达显著")
        return (
            f"单样本t检验结果显示，样本均值{sig_zh}{'检验值' if r.p_value < 0.05 else ''}"
            f"（t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}, "
            f"{r.effect_size_name}={r.effect_size:.3f}）。\n\n"
            f"均值差={group_number(r.mean_diff)} {r.confidence_label} CI {group_interval(r.ci_lower, r.ci_upper)}"
        )

    return ""


def _format_anova(r: ANOVAResult) -> str:
    if r.test_type == "mixed" and r.n_subjects:
        from src.analysis.anova import mixed_report
        return mixed_report(r, _lang() == "en")
    if r.test_type == "repeated" and r.n_subjects:
        from src.analysis.anova import repeated_report
        return repeated_report(r, _lang() == "en")
    lang = _lang()
    is_en = (lang == "en")

    if r.test_type == "one_way":
        f_row = r.table[r.table["来源"] == "组间"].iloc[0]
        p_val = float(f_row["p"])
        label = "Welch " if r.is_welch else ""
        if is_en:
            sig = "significant" if p_val < 0.05 else "not significant"
            return (
                f"A {label}one-way ANOVA revealed a {sig} difference among groups, "
                f"F({f_row['df']}, {r.table[r.table['来源']=='组内'].iloc[0]['df']}) "
                f"= {f_row['F']}, {group_p_text(p_val, 4)}, {r.effect_size_name} = {r.effect_size}."
            )
        sig = "显著" if p_val < 0.05 else "不显著"
        return (
            f"{label}单因素方差分析结果显示，各组之间存在{sig}差异"
            f"（F({f_row['df']}, {r.table[r.table['来源']=='组内'].iloc[0]['df']})"
            f"={f_row['F']}, {group_p_text(p_val, 4)}, {r.effect_size_name}={r.effect_size}）。"
        )
    elif r.test_type == "two_way":
        import pandas as pd
        parts = []
        for _, row in r.table.iterrows():
            if row["F"] == "" or pd.isna(row["F"]) or row.get("效应") == "error":
                continue
            p = float(row["p"])
            summary = f"F = {group_number(row['F'])}, {group_p_text(p)}"
            if row.get("ηp²", "") != "":
                summary += f", ηp² = {group_number(row['ηp²'])}"
            if row.get("置信区间"):
                summary += f", {100*r.confidence_level:.10g}% CI {row['置信区间']}"
            if is_en:
                sig = "significant" if p < 0.05 else "not significant"
                parts.append(f"{row['来源']} effect was {sig} ({summary})")
            else:
                sig = "显著" if p < 0.05 else "不显著"
                parts.append(f"{row['来源']}效应{sig}（{summary}）")
        if is_en:
            return "Two-way ANOVA (Type III)\n" + "\n".join(parts)
        return "双因素方差分析（Type III）\n" + "\n".join(parts)
    return ""


def _format_correlation(r: CorrResult) -> str:
    lang = _lang()
    method = r.method_label(lang)
    n_vars = len(r.corr_matrix)
    coding = " " + r.coding_label if r.coding_label else ""
    if lang == "en":
        return (
            f"{method} analysis included {n_vars} variables. "
            f"Stars use {'Holm-adjusted' if r.uses_holm else 'unadjusted'} p values "
            f"(*p < .05, **p < .01, ***p < .001). {r.confidence_label} Fisher z CI.{coding}"
        )
    basis = "Holm 校正后" if r.uses_holm else "未校正"
    return f"{method}分析包含 {n_vars} 个变量，采用 {r.confidence_label} Fisher-z 近似区间。{coding} 星号使用{basis}的 p 值（*p<.05, **p<.01, ***p<.001）。"


def _format_chi_square(r: ChiSquareResult) -> str:
    english = _lang() == "en"
    significant = r.p_value < .05
    if r.test_type == "gof":
        lead = ("The chi-square goodness-of-fit test " +
                ("showed a significant deviation from the expected distribution" if significant else
                 "did not show a significant deviation from the expected distribution")) if english else (
                    "卡方拟合优度检验显示，观测分布与期望分布差异显著" if significant else
                    "卡方拟合优度检验未发现观测分布与期望分布有显著差异")
    else:
        lead = ("The chi-square test of independence " +
                ("showed a significant association" if significant else
                 "did not show a significant association")) if english else (
                    "卡方独立性检验显示两个变量之间存在显著关联" if significant else
                    "卡方独立性检验未发现两个变量之间有显著关联")
    result = (lead + (", " if english else "，") +
              f"χ²({r.df}) = {r.chi_sq:.3f}, {group_p_text(r.p_value)}, "
              f"{r.effect_size_name} = {r.effect_size:.3f}")
    if r.effect_size_ci_lower is not None and r.effect_size_ci_upper is not None:
        result += f", 95% CI [{r.effect_size_ci_lower:.3f}, {r.effect_size_ci_upper:.3f}]"
    result += "." if english else "。"
    if r.yates_corrected:
        result += (" Yates' correction applies to the test. V and its interval use uncorrected Pearson χ²."
                   if english else "检验使用 Yates 连续性校正，V 及其区间采用未校正的 Pearson χ²。")
    if r.warning:
        result += f"\n\n⚠ {r.warning}"
    return result


def check_effect_size_required(output: Dict[str, Any]) -> Tuple[bool, str]:
    """检查分析结果是否包含效应量。APA7 要求所有推断统计必须报告效应量。

    返回 (is_ok, message)
    """
    test_type = output.get("test_type", "")

    # 描述性统计不需要效应量
    if test_type == "descriptive":
        return True, ""

    result = output.get("result")
    if result is None:
        return False, "未找到分析结果对象。"

    # 检查结果对象上的效应量属性
    effect_size_attrs = [
        "effect_size", "eta_squared", "partial_eta_squared",
        "cohens_d", "hedges_g", "cramers_v", "omega_squared",
        "r_squared", "adj_r_squared", "kappa",
    ]

    def _is_valid_es(v):
        # A3/A4（apa7-gate-escape-scan-20260905）：NaN/非数值不是有效效应量，须拦截
        return isinstance(v, Real) and not isinstance(v, bool) and v == v and abs(v) != float("inf")

    found_attrs = []
    if isinstance(result, CorrResult):
        # 主对角线是自相关，不能作为实际变量对的效应量。
        matrix = result.corr_matrix
        if any(
            _is_valid_es(coefficient) and abs(coefficient) <= 1
            for i in range(len(matrix))
            for j in range(i + 1, len(matrix.columns))
            for coefficient in (matrix.iat[i, j],)
        ):
            found_attrs.append("r")
    for attr in effect_size_attrs:
        val = getattr(result, attr, None)
        if _is_valid_es(val):
            found_attrs.append(f"{attr}={val}")

    # 检查 output 字典中的顶级效应量字段
    for k in ["effect_size", "eta_squared", "cohens_d"]:
        if k not in found_attrs and _is_valid_es(output.get(k)):
            found_attrs.append(f"{k}={output[k]}")

    if not found_attrs:
        lang = get_output_language()
        if lang == "en":
            msg = (
                "APA 7th Edition requires reporting effect sizes for all inferential statistics.\n\n"
                "No effect size field was found in the analysis result (checked: Cohen's d, η², "
                "Cramér's V, r, R², partial η², ω²).\n\n"
                "Please verify:\n"
                "1. The statistical method supports effect size calculation\n"
                "2. The data meets the requirements for effect size computation"
            )
        else:
            msg = (
                "APA 第7版要求所有推断统计必须报告效应量。\n\n"
                "当前分析结果中未检测到效应量字段（已检查：Cohen's d、η²、"
                "Cramér's V、r、R²、偏η²、ω²）。\n\n"
                "请确认：\n"
                "1. 所选的统计方法是否支持效应量计算\n"
                "2. 数据是否满足效应量计算的条件"
            )
        return False, msg

    return True, ""


def build_apa7_report(output: Dict[str, Any]) -> str:
    """生成 APA7 报告，在生成前强制检查效应量。效应量缺失时拒绝生成。"""
    lang = get_output_language()

    # 效应量强制检查
    ok, err_msg = check_effect_size_required(output)
    if not ok:
        if lang == "en":
            return (
                "## Missing Effect Size — APA 7th Edition Requirement\n\n"
                + err_msg
                + "\n\n> APA 7 states: 'For all inferential statistical tests, "
                  "include effect sizes' (APA, 2020, p. 89)."
            )
        return (
            "## 效应量缺失 — APA 第7版强制要求\n\n"
            + err_msg
            + "\n\n> APA 第7版明确规定：'对于所有推断统计检验，必须包含效应量'"
              "（APA, 2020, p. 89）。"
        )

    # 生成摘要
    summary = format_result_summary(output)
    if not summary:
        return ""

    # 构建完整报告
    test_name = output.get("test_name_zh", "")
    result = output.get("result")

    # 收集效应量信息
    es_parts = []
    for attr in ["effect_size", "eta_squared", "partial_eta_squared",
                  "cohens_d", "hedges_g", "cramers_v", "omega_squared",
                  "r_squared", "adj_r_squared"]:
        val = getattr(result, attr, None) if result else None
        if val is not None and val != "":
            es_name = getattr(result, "effect_size_name", attr)
            es_parts.append(f"{es_name} = {val:.3f}" if isinstance(val, float) else f"{es_name} = {val}")

    es_line = "; ".join(es_parts) if es_parts else "效应量已计算（见上方输出）"

    if lang == "en":
        report = (
            f"## {test_name} Results\n\n"
            f"{summary}\n\n"
            f"**Effect size:** {es_line}\n\n"
            f"---\n"
            f"*Report generated in APA 7th Edition format.*"
        )
    else:
        report = (
            f"## {test_name} 结果\n\n"
            f"{summary}\n\n"
            f"**效应量：**{es_line}\n\n"
            f"---\n"
            f"*报告按 APA 第7版格式生成。*"
        )

    return report
