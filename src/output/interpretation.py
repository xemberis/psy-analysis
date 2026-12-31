"""将统计检验结果转换为通俗易懂的中文解释"""

import math
import pandas as pd
from typing import Dict, Any

from src.analysis.sem import SEMResult
from src.analysis.logistic_regression import LogisticResult
from src.output.logistic_summary import logistic_summary
from src.output.latent_summary import latent_summary
from src.analysis.longitudinal import LongitudinalResult
from src.analysis.group_sample import group_p_text, group_number
from src.analysis.ttest import TTestResult
from src.analysis.anova import ANOVAResult
from src.analysis.correlation import CorrResult
from src.analysis.chi_square import ChiSquareResult
from src.analysis.nonparametric import NonParamResult
from src.analysis.regression import RegressionResult
from src.analysis.reliability import ReliabilityResult
from src.analysis.factor_analysis import EFAResult
from src.analysis.advanced import AdvancedResult
from src.analysis.cfa import CFAResult
from src.analysis.validity import ValidityResult


def generate_interpretation(output: Dict[str, Any]) -> str:
    """
    根据分析结果生成面向心理学学生的中文解释。
    语言风格：通俗、有教育意义，帮助理解统计结果的含义。
    """
    result = output.get("result")
    test_type = output.get("test_type", "")
    test_name = output.get("test_name_zh", "")

    if result is None:
        desc = output.get("descriptive")
        if (test_type == "descriptive" and isinstance(desc, pd.DataFrame)
                and not desc.empty and {"变量", "N"}.issubset(desc.columns)):
            return _interpret_descriptive(desc)
        return "未能生成解释，因为分析没有产生有效结果。"

    if isinstance(result, LogisticResult):
        return logistic_summary(result)
    if getattr(result, "test_type", None) in ("manova", "mancova"):
        from src.output.manova_summary import manova_summary
        return "\n".join(filter(None, [manova_summary(result),
            "联合检验考察多个因变量的整体差异。逐项检验的 p 值未校正多重比较，供探索性解读。",
            getattr(result, "warning", ""), getattr(result, "missing_warning", "")]))
    if isinstance(result, SEMResult):
        return latent_summary(result)
    if isinstance(result, LongitudinalResult):
        return "\n".join([result.apa_text_zh, *(result.warnings or [])])
    if isinstance(result, TTestResult):
        return _interpret_ttest(result, test_type)
    elif isinstance(result, ANOVAResult):
        return _interpret_anova(result, test_type)
    elif isinstance(result, CorrResult):
        return _interpret_correlation(result)
    elif isinstance(result, ChiSquareResult):
        return _interpret_chi_square(result)
    elif isinstance(result, NonParamResult):
        return _interpret_nonparametric(result)
    elif isinstance(result, RegressionResult):
        return _interpret_regression(result)
    elif isinstance(result, ReliabilityResult):
        return _interpret_reliability(result)
    elif isinstance(result, EFAResult):
        return _interpret_efa(result)
    elif isinstance(result, CFAResult):
        return _interpret_cfa(result)
    elif isinstance(result, ValidityResult):
        return _interpret_validity(result)
    elif isinstance(result, AdvancedResult):
        return _interpret_advanced(result)

    desc = output.get("descriptive")
    if desc is not None and not desc.empty:
        return _interpret_descriptive(desc)

    return f"已完成{test_name}，请查看上方的统计结果表格。"


def _interpret_ttest(r: TTestResult, test_type: str) -> str:
    """解释t检验结果"""
    lines = []
    alpha = 0.05

    if test_type == "independent_ttest":
        lines.append("📊 **结果解读：独立样本t检验**\n")
        lines.append(
            "独立样本t检验用于比较**两个独立组**在某项指标上的均值是否存在显著差异。"
        )

        g1, g2 = r.group_stats["组别"].values[:2]
        m1, m2 = (group_number(v, 2) for v in r.group_stats["M"].values[:2])

        if r.p_value < alpha:
            direction = "高于" if r.t_statistic > 0 else "低于"
            lines.append(f"\n✅ **结论：存在显著差异**")
            lines.append(
                f"{g1}组的均值（{m1}）显著{direction}{g2}组（{m2}），"
                f"t({r.df:.2f})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。"
            )
        else:
            lines.append(f"\n❌ **结论：未发现显著差异**")
            lines.append(
                f"{g1}组（{m1}）和{g2}组（{m2}）之间的差异未达到统计显著水平，"
                f"t({r.df:.2f})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。"
            )

        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size:.3f}**")
        lines.append(_interpret_cohens_d(r.effect_size))

    elif test_type == "paired_ttest":
        lines.append("📊 **结果解读：配对样本t检验**\n")
        lines.append(
            "配对样本t检验用于比较**同一组被试在两种条件下**（如前后测）的均值是否有显著差异。"
        )

        if r.p_value < alpha:
            # paired_ttest 用第一列减第二列。不能将正差写成第二次测量上升。
            direction = "高于" if r.t_statistic > 0 else "低于"
            lines.append(f"\n✅ **结论：存在显著差异**")
            lines.append(
                f"第一列测量均值显著{direction}第二列（第一列减第二列，均值差={group_number(r.mean_diff)}），"
                f"t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。"
            )
        else:
            lines.append(f"\n❌ **结论：未发现显著变化**")
            lines.append(
                f"两项配对测量之间未发现显著差异，"
                f"t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。"
            )

        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size:.3f}**")

    elif test_type == "one_sample_ttest":
        lines.append("📊 **结果解读：单样本t检验**\n")
        lines.append(
            "单样本t检验用于比较**样本均值与某个已知值（如常模、理论值）**是否有显著差异。"
        )

        if r.p_value < alpha:
            direction = "高于" if r.t_statistic > 0 else "低于"
            lines.append(f"\n✅ **结论：存在显著差异**")
            lines.append(
                f"样本均值显著{direction}检验值（均值差={group_number(r.mean_diff)}），"
                f"t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。"
            )

        else:
            lines.append(f"样本均值与检验值的差异未达到统计显著水平，"
                         f"t({r.df})={r.t_statistic:.3f}, {group_p_text(r.p_value, 4)}。")

    if r.is_welch:
        lines.append("已采用 Welch t 检验，自由度为校正值。合并标准差的 Cohen's d 仅报告点估计。")

    return "\n".join(lines)


def _interpret_anova(r: ANOVAResult, test_type: str) -> str:
    """解释ANOVA结果"""
    if r.test_type == "mixed" and r.n_subjects:
        from src.analysis.anova import mixed_report
        return mixed_report(r)
    if r.test_type == "repeated" and r.n_subjects:
        from src.analysis.anova import repeated_report
        return repeated_report(r)
    lines = ["📊 **结果解读：方差分析（ANOVA）**\n"]

    if test_type in ("one_way_anova", "welch_anova"):
        welch = r.is_welch or test_type == "welch_anova"
        method = "Welch 单因素方差分析" if welch else "单因素方差分析"
        f_row = r.table[r.table["来源"] == "组间"].iloc[0]
        error = r.table[r.table["来源"] == "组内"].iloc[0]
        p_val = float(f_row["p"])
        conclusion = "存在显著组间差异" if p_val < 0.05 else "未发现显著组间差异"
        lines.append(f"{method}（α = .05）**{conclusion}**，"
                     f"F({f_row['df']:g}, {error['df']:g})={f_row['F']}，{group_p_text(p_val, 4)}。")
        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size:.3f}**")
        lines.append(_interpret_eta_sq(r.effect_size))

        if r.post_hoc is not None and not r.post_hoc.empty:
            post_method = "Games-Howell" if welch else "Tukey HSD"
            column = f"p ({post_method})"
            lines.append(f"\n🔍 **事后多重比较（{post_method}，p 已做族内校正）：**")
            sig_pairs = r.post_hoc[r.post_hoc[column] < 0.05]
            for _, row in sig_pairs.iterrows():
                lines.append(f"  • {row['比较']}：p(校正后)={row[column]:.6g} ⭐")
            if sig_pairs.empty:
                lines.append("校正后未发现显著的两两差异。")

    elif test_type in ("two_way_anova", "factorial_anova"):
        lines.append("双因素方差分析检验两个主效应及交互作用。Type III 主效应对另一因素各水平等权平均。")
        for _, row in r.table.iterrows():
            if row["F"] == "" or pd.isna(row["F"]):
                continue
            p = float(row["p"])
            sig = "显著" if p < .05 else "不显著"
            lines.append(f"{row['来源']}效应{sig}（F = {group_number(row['F'])}, {group_p_text(p)}）。")
            if row.get("效应") == "AB" and p < .05:
                lines.append("交互效应显著。请结合另一因素各水平下的简单效应解释主效应。")
                if r.simple_effects is not None:
                    lines.append("各层内按 Holm 法校正 Welch 两两比较，样本不足或方差不可估计的比较已省略。")
                else:
                    lines.append("当前没有可估计的分层比较，请检查各组合的样本量和组内变异。")
        if r.assumption_homogeneity and not r.assumption_homogeneity.get("passed", True):
            lines.append("各组合的方差齐性未通过。请检查组间方差与样本量差异，谨慎解释双因素检验。")
        return "\n".join(lines)

    # 假设检验提示
    if not r.is_welch and r.assumption_homogeneity and not r.assumption_homogeneity.get("passed", True):
        lines.append(
            "\n⚠ 方差齐性假设未满足，建议考虑使用Welch ANOVA或非参数检验。"
        )

    return "\n".join(lines)


def _interpret_correlation(r: CorrResult) -> str:
    """解释相关分析结果"""
    basis = "Holm 校正后" if r.uses_holm else "未校正"
    lines = [f"结果解读 · {r.method_label()}", "", f"星号使用{basis}的 p 值，表中的原始 p 值仅供核对。"]
    if r.coding_label:
        lines.append("分组编码 " + r.coding_label)
    if r.test_type.startswith("partial_"):
        lines.append("每个变量对均控制其余所选变量。")
    sig_pairs = []
    valid = 0
    total = 0
    # 必须读取检验时的标记。四位小数的原始 p 不能还原校正或舍入前的判定。
    for i in range(len(r.corr_matrix)):
        for j in range(i + 1, len(r.corr_matrix)):
            total += 1
            p, rv = r.observed_p.iat[i, j], r.corr_matrix.iat[i, j]
            if pd.isna(p) or pd.isna(rv):
                continue
            valid += 1
            sig = r.sig_mask.iat[i, j]
            if sig in ("*", "**", "***"):
                sig_pairs.append((r.corr_matrix.index[i], r.corr_matrix.columns[j], rv, p, sig))

    if sig_pairs:
        lines.append(f"\n按{basis}的 p 值，有 {len(sig_pairs)} 对达到显著性标准。")
        for v1, v2, rv, pv, sig in sorted(sig_pairs, key=lambda x: abs(x[2]), reverse=True):
            from .correlation_audit import probability_text
            raw_p = "<0.0001" if pv < .0001 else f"={probability_text(pv)}"
            lines.append(f"  • {v1} ↔ {v2}，相关系数={rv:.3f}{sig}，原始 p{raw_p}")
    elif valid:
        lines.append(f"可计算的 {valid} 对中，没有变量对达到{basis}的显著性标准。")
    else:
        lines.append("没有可用于判断显著性的变量对。")
    if total > valid:
        lines.append(f"另有 {total-valid} 对缺少有效的相关系数或 p 值，请检查样本量和变量取值。")
    return "\n".join(lines)


def _interpret_chi_square(r: ChiSquareResult) -> str:
    """解释卡方检验结果"""
    if r.test_type == "gof":
        label = "卡方拟合优度检验"
        question = "检验一个分类变量的观测分布是否偏离期望分布。"
        conclusion = ("观测分布与期望分布有显著差异" if r.p_value < .05
                      else "未发现观测分布与期望分布有显著差异")
    else:
        label = "卡方独立性检验"
        question = "检验两个分类变量之间是否有关联。"
        conclusion = ("两个分类变量之间存在显著关联" if r.p_value < .05
                      else "未发现两个分类变量之间有显著关联")
    lines = [f"📊 **{label}**", question,
             f"**{conclusion}**，χ²({r.df}) = {r.chi_sq:.3f}，{group_p_text(r.p_value)}。",
             f"**{r.effect_size_name} = {r.effect_size:.3f}**"]
    if r.effect_size_ci_lower is not None and r.effect_size_ci_upper is not None:
        lines.append(f"效应量的近似 95% 置信区间为 [{r.effect_size_ci_lower:.3f}, {r.effect_size_ci_upper:.3f}]。")
    if r.yates_corrected:
        lines.append("检验采用 Yates 连续性校正，V 及其区间基于未校正的 Pearson χ²。")
    if r.warning:
        lines.append(f"⚠ {r.warning}")
    return "\n\n".join(lines)


def _interpret_nonparametric(r: NonParamResult) -> str:
    """解释非参数检验结果"""
    lines = [f"📊 **结果解读：{r.test_type}**\n"]
    alpha = 0.05

    if r.test_type == "mann_whitney":
        lines.append("Mann-Whitney U检验用于比较**两组独立样本**的分布差异，不要求正态分布。\n")
        if r.group_stats is not None and len(r.group_stats) >= 2:
            g1, g2 = r.group_stats.iloc[0], r.group_stats.iloc[1]
            if r.p_value < alpha:
                lines.append(f"✅ **结论：存在显著差异**")
                lines.append(f"{g1['组别']}组（中位数={g1['中位数']}）和{g2['组别']}组（中位数={g2['中位数']}）之间存在显著差异，U={r.statistic}, {group_p_text(r.p_value)}。")
            else:
                lines.append(f"❌ **结论：未发现显著差异**，U={r.statistic}, {group_p_text(r.p_value)}。")
            lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size}**")

    elif r.test_type == "wilcoxon":
        lines.append("Wilcoxon符号秩检验用于比较**配对样本**的差异，不要求正态分布。\n")
        if r.p_value < alpha:
            lines.append(f"✅ **结论：存在显著差异**，W={r.statistic}, {group_p_text(r.p_value)}。")
        else:
            lines.append(f"❌ **结论：未发现显著差异**，W={r.statistic}, {group_p_text(r.p_value)}。")
        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size}**")

    elif r.test_type == "kruskal_wallis":
        lines.append("Kruskal-Wallis H检验用于比较**两组及以上独立样本**的分布差异。\n")
        if r.p_value < alpha:
            lines.append(f"✅ **结论：至少有一组与其他组存在显著差异**，H={r.statistic}, {group_p_text(r.p_value)}。")
            if r.post_hoc is not None and not r.post_hoc.empty:
                p_column = r.dunn_p_column
                lines.append(f"\n🔍 **Dunn事后多重比较（{p_column[3:-1]}）**")
                sig = r.post_hoc[r.post_hoc[p_column] < alpha]
                if sig.empty:
                    lines.append("未发现达到显著性标准的组间比较。")
                for _, row in sig.iterrows():
                    lines.append(f"  • {row['比较']}：{group_p_text(row[p_column], decimals=4)} ⭐")
        else:
            lines.append(f"❌ **结论：未发现显著差异**，H={r.statistic}, {group_p_text(r.p_value)}。")
        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size}**")

    elif r.test_type == "friedman":
        lines.append("Friedman检验用于比较**重复测量**多个时间点的差异。\n")
        if r.p_value < alpha:
            lines.append(f"✅ **结论：不同测量条件间存在显著差异**，χ²={r.statistic}, {group_p_text(r.p_value)}。")
        else:
            lines.append(f"❌ **结论：未发现显著差异**，χ²={r.statistic}, {group_p_text(r.p_value)}。")
        lines.append(f"\n📏 **效应量：{r.effect_size_name} = {r.effect_size}**")

    return "\n".join(lines)


def _interpret_regression(r: RegressionResult) -> str:
    """解释回归分析结果"""
    lines = ["📊 **结果解读：回归分析**\n"]
    alpha = 0.05

    if r.r_squared > 0:
        lines.append(f"模型解释了因变量 **{r.r_squared*100:.1f}%** 的变异（R²={r.r_squared:.3f}）。")

    if r.n_used is not None:
        lines.append(f"回归有效样本量 N={r.n_used}。")

    def p_text(value):
        return "p < .001" if value < .001 else f"p={value:.4g}"

    if r.f_p is None or r.f_stat is None:
        lines.append("整体回归模型缺少有效的 F 检验，无法判断显著性。")
    else:
        label = "✅ 整体回归模型显著" if r.f_p < alpha else "❌ 整体回归模型不显著"
        lines.append(f"{label}，F={r.f_stat:.3f}, {p_text(r.f_p)}。")

    predictors = r.coef_table[~r.coef_table["变量"].isin(["常量", "截距"])]
    sig_coefs = predictors[pd.to_numeric(predictors["p"], errors="coerce") < alpha]
    if not sig_coefs.empty:
        lines.append("\n**显著预测变量：**")
        for _, row in sig_coefs.iterrows():
            beta_info = f", β={row['β']:.4g}" if 'β' in row and row['β'] != 0 else ""
            lines.append(f"  • {row['变量']}：B={row['B']:.5g}{beta_info}, {p_text(float(row['p']))}")

    # VIF
    if r.vif_table is not None:
        high_vif = r.vif_table[r.vif_table["VIF"] > 10]
        if len(high_vif) > 0:
            lines.append(f"\n⚠ {', '.join(high_vif['变量'])} 的VIF>10，存在严重共线性问题。")

    if r.warning:
        lines.append(f"\n⚠ {r.warning}")

    return "\n".join(lines)


def _interpret_reliability(r: ReliabilityResult) -> str:
    """解释信度分析结果（覆盖 8 种类型）"""
    # 主指标名称映射
    metric_name = {
        "cronbach_alpha": ("Cronbach's α", "α"),
        "split_half": ("分半信度（Spearman-Brown 校正）", "SB-r"),
        "mcdonald_omega": ("McDonald's ω", "ω"),
        "composite_reliability": ("组合信度（CR）", "各因子 CR 均值"),
        "icc": (f"组内相关系数 {r.icc_type}".strip(), "ICC"),
        "test_retest": ("重测信度", "r"),
        "cohens_kappa": ("Cohen's κ 评分者一致性", "κ"),
        "fleiss_kappa": ("Fleiss' κ 多评分者一致性", "κ"),
    }
    title, sym = metric_name.get(r.test_type, ("信度分析", "值"))
    lines = [f"📊 **结果解读：{title}**\n"]
    if not r.is_estimable:
        return lines[0] + f"{sym} 无法估计，请核对有效作答和测量变异。"

    # 通用阈值解读（κ 用 Landis & Koch；其他用 0.70/0.80/0.90）
    if r.test_type in ("cohens_kappa", "fleiss_kappa"):
        if r.estimate >= 0.81:
            level = "几乎完美（Landis & Koch 1977）"
        elif r.estimate >= 0.61:
            level = "高度一致"
        elif r.estimate >= 0.41:
            level = "中等一致"
        elif r.estimate >= 0.21:
            level = "尚可"
        elif r.estimate >= 0.0:
            level = "微弱"
        else:
            level = "比偶然还差"
    elif r.test_type == "icc":
        level = ("优秀" if r.estimate >= .90 else "良好" if r.estimate >= .75
                 else "中等" if r.estimate >= .50 else "偏低")
    else:
        if r.estimate >= 0.90:
            level = "优秀"
        elif r.estimate >= 0.80:
            level = "良好"
        elif r.estimate >= 0.70:
            level = "可接受"
        elif r.estimate >= 0.60:
            level = "偏低（仅探索性研究可接受）"
        else:
            level = "不可接受"

    def number(value):
        if r.test_type in ("test_retest", "split_half", "cronbach_alpha"):
            from src.analysis.reliability import retest_text

            return retest_text(value)
        return f"{value:.3f}"

    if r.has_interval:
        method = (r.ci_method.rstrip() + " ") if r.ci_method else ""
        interval = f"{method}{r.confidence_label} CI [{number(r.ci_lower)}, {number(r.ci_upper)}]"
    else:
        interval = "未估计置信区间"
    value = number(r.estimate) if r.test_type in ("test_retest", "split_half", "cronbach_alpha") else r.alpha
    lines.append(f"{sym} = **{value}**（{interval}），属于**{level}**水平。")
    if r.test_type in ("icc", "cohens_kappa", "fleiss_kappa"):
        lines.append(f"基于 {r.n_items} 位评分者对 {r.n_cases} 个对象的完整评分。")
        if r.agreement_design:
            lines.append(r.agreement_design + "。")
        if r.kappa_weights and r.category_order:
            lines.append("类别顺序为 " + " → ".join(map(str, r.category_order)) + "。")
    else:
        lines.append(f"基于 {r.n_items} 个观测和 {r.n_cases} 个有效样本。")

    if r.bootstrap_requested:
        lines.append(f"按被试整行重抽，有效 {r.bootstrap_valid}/{r.bootstrap_requested} 次，随机种子 {r.bootstrap_seed}。")

    # 类型专属补充
    if r.test_type == "split_half" and r.split_half_r is not None:
        lines.append(f"两半之间的原始 Pearson r = {number(r.split_half_r)}（已用 Spearman-Brown 校正为 SB-r）。")
    elif r.test_type == "composite_reliability" and r.cr_per_factor:
        lines.append("\n**各因子组合信度：**")
        for f, cr in r.cr_per_factor.items():
            mark = "✅" if cr >= 0.70 else "⚠"
            lines.append(f"- {mark} {f}: CR = {cr}")
    elif r.test_type == "icc":
        lines.append(f"ICC 类型：**{r.icc_type}**。"
                     "分级按点估计作粗略提示，正式判断请结合区间及研究用途。")
    elif r.test_type == "test_retest":
        lines.append("Pearson r 反映两次测量的相对排序稳定性。请交代重测间隔，并另行检查系统性的分数变化。")
    elif r.test_type in ("cohens_kappa", "fleiss_kappa"):
        method_zh = "Cohen's κ（两评分者）" if r.kappa_method == "cohen" else "Fleiss' κ（≥3 评分者）"
        lines.append(f"采用 {method_zh}。")

    if r.warning:
        lines.append(f"\n{r.warning}")

    return "\n".join(lines)


def _interpret_cfa(r: CFAResult) -> str:
    """解释 CFA 结果（含 AVE/CR/HTMT/Fornell-Larcker）"""
    # s1007-19 案①（44a0 遗留 5 材料三案之保守案）：降级产物首行改 CFA-exploratory，
    # 拆掉「降级结果冒充严格 CFA」的名义串味残点（复用 s923-08 is_fallback 哨兵）。
    title = ("📊 **结果解读：CFA-exploratory（探索性替代分析，非严格 CFA）**\n"
             if r.is_fallback
             else "📊 **结果解读：验证性因素分析（CFA）**\n")
    lines = [title]

    if r.is_fallback:
        lines.append(f"⚠ {r.fallback_note}")
        if r.loadings is not None:
            lines.append(f"\n基于 {r.n_obs} 个观测、{r.n_factors} 个因子、{r.n_items} 道题目的探索性参考结果。")
        return "\n".join(lines)

    lines.append(latent_summary(r))

    # 显著载荷统计
    if r.loadings is not None and "p值" in r.loadings.columns:
        sig_count = int((r.loadings["p值"] < 0.05).sum())
        total = len(r.loadings)
        lines.append(f"\n**因子载荷**：{total} 个标准化载荷中 {sig_count} 个达到 p<.05 显著。")

    # 聚合效度（AVE）
    if r.ave_per_factor:
        lines.append("\n**聚合效度（AVE）：**")
        for f, ave in r.ave_per_factor.items():
            mark = "✅" if ave >= 0.50 else "⚠"
            lines.append(f"- {mark} {f}: AVE = {ave}")

    # 组合信度（CR）
    if r.cr_per_factor:
        lines.append("\n**组合信度（CR）：**")
        for f, cr in r.cr_per_factor.items():
            mark = "✅" if cr >= 0.70 else "⚠"
            lines.append(f"- {mark} {f}: CR = {cr}")

    # 区分效度
    if r.discriminant_fl_pass is not None:
        fl_mark = "✅ 通过" if r.discriminant_fl_pass else "⚠ 未通过"
        lines.append(f"\n**Fornell-Larcker 区分效度**：{fl_mark}（√AVE 应大于因子相关）。")
    if r.discriminant_htmt_pass is not None:
        ht_mark = "✅ 通过" if r.discriminant_htmt_pass else "⚠ 未通过"
        lines.append(f"**HTMT 区分效度**：{ht_mark}（阈值 0.85）。")

    if r.warnings:
        lines.append("\n" + "\n".join(r.warnings))

    return "\n".join(lines)


def _interpret_validity(r: ValidityResult) -> str:
    """解释效度分析结果（6 种类型）"""
    title_map = {
        "cvi": "内容效度指数（CVI）",
        "ave": "聚合效度（AVE）",
        "discriminant_fl": "区分效度（Fornell-Larcker）",
        "discriminant_htmt": "区分效度（HTMT）",
        "criterion_validity": "效标效度",
        "known_groups_validity": "已知组别效度",
    }
    title = title_map.get(r.test_type, "效度分析")
    lines = [f"📊 **结果解读：{title}**\n"]

    if r.test_type == "cvi":
        lines.append(f"S-CVI/Ave = **{r.main_value:.9g}**（{r.n_cases} 位专家）。")
        if r.main_value >= 0.90:
            lines.append("✅ 整体内容效度优秀（S-CVI/Ave ≥ 0.90，Polit & Beck 2006）。")
        elif r.main_value >= 0.80:
            lines.append("整体内容效度介于 0.80（含）与 0.90 之间，尚未达到推荐线。")
        else:
            lines.append("⚠ S-CVI/Ave < 0.80，整体内容效度不足。")
        lines.append("评估准则：每题 I-CVI ≥ 0.78，整表 S-CVI/Ave ≥ 0.90 为推荐阈值。")

    elif r.test_type == "ave":
        lines.append(f"AVE 均值 = **{r.main_value}**。AVE ≥ 0.50（Fornell & Larcker 1981）表示该因子解释了"
                     "题目方差的一半以上，达到聚合效度标准。")
        if r.warning:
            lines.append(r.warning)

    elif r.test_type == "discriminant_fl":
        if r.fornell_larcker_pass:
            lines.append("✅ 所有因子的 √AVE 均大于其与其他因子的相关绝对值，区分效度通过。")
        else:
            lines.append("⚠ 至少有一个因子的 √AVE 不大于相应的相关绝对值，区分效度未通过。")
        lines.append("准则：对每个因子，√AVE > 该因子与其他任何因子的 |r|。")

    elif r.test_type == "discriminant_htmt":
        lines.append(f"最大 HTMT = **{r.main_value:.9g}**，本次阈值 {r.htmt_threshold:g}，共同有效样本 {r.n_cases}。")
        if r.fornell_larcker_pass:
            lines.append("✅ 所有因子对的 HTMT 均未超过阈值，区分效度通过。")
        else:
            lines.append("⚠ 存在 HTMT 超阈值的因子对，区分效度可能不足。")

    elif r.test_type == "criterion_validity":
        kind = r.detail.iloc[0].get("类型", "效标效度") if r.detail is not None and not r.detail.empty else "效标效度"
        level = getattr(r, "criterion_confidence", .95)
        lines.append(f"量表总分与外部效标的相关 r = **{r.criterion_r:.6g}**"
                     f"（{level*100:g}% CI [{r.criterion_ci_lower:.6g}, {r.criterion_ci_upper:.6g}]，"
                     f"{group_p_text(r.criterion_p, 4)}，n = {r.n_cases}）。")
        timing = {"同时效度": "同期测量", "预测效度": "后续测量"}.get(kind, "按研究设计测量")
        lines.append(f"_{kind}_，外部效标为{timing}。请结合预期方向和用途解释相关强度。")

    elif r.test_type == "known_groups_validity":
        test_zh = "Welch 独立样本 t 检验" if r.known_groups_test == "ttest" else "单因素 ANOVA"
        stat_sym = "t" if r.known_groups_test == "ttest" else "F"
        if r.known_groups_p is None or not math.isfinite(r.known_groups_p):
            lines.append("没有可用的组间检验概率，请核对样本。")
        else:
            lines.append(f"{test_zh}，{stat_sym} = {r.known_groups_stat:.6g}，{group_p_text(r.known_groups_p, 4)}，"
                         f"{r.known_groups_effect_name} = {r.known_groups_effect_size:.6g}。")
            if r.known_groups_p < 0.05:
                lines.append("组间差异显著，仍需结合效应量和预期方向解释已知组别效度。")
            else:
                lines.append("组间差异不显著，已知组别效度证据不足。")

    if r.warning and r.warning not in "".join(lines):
        lines.append(f"\n{r.warning}")

    return "\n".join(lines)


def _interpret_efa(r: EFAResult) -> str:
    """解释EFA结果"""
    lines = ["📊 **结果解读：探索性因素分析（EFA）**\n"]

    from src.analysis.efa_evidence import Diagnostics, variance_percent

    diag = Diagnostics(r)
    lines.append(f"KMO = **{diag.kmo_text}**，{diag.bartlett}。")
    if diag.kmo is None or diag.p is None:
        lines.append("⚠ 未取得完整的检验结果，暂不判断是否适合因素分析。")
    elif not diag.kmo_ok or not diag.bartlett_ok:
        lines.append("⚠ 未同时满足 KMO ≥ 0.60 和 Bartlett 检验 p < .05，请谨慎解释。")
    else:
        lines.append("KMO 和 Bartlett 检验均达到本工具的参考标准。")
    if diag.factors:
        lines.append(f"共提取 **{diag.factors}** 个因素" + (f"（{r.rotation}旋转）。" if r.rotation else "。"))

    if r.variance_explained is not None:
        total = variance_percent(r)
        if total is None:
            lines.append("共同方差估计异常，暂不解读累计解释率。")
        else:
            lines.append(f"各因素合计解释了 **{total:.1f}%** 的总方差。")

    if r.warning:
        lines.append(f"\n{r.warning}")

    return "\n".join(lines)


def _interpret_advanced(r: AdvancedResult) -> str:
    """解释高级分析结果"""
    lines = [f"📊 **结果解读：{r.test_type}**\n"]

    if r.test_type == "ancova":
        from src.output.ancova_summary import ancova_means, ancova_test
        lines.append(ancova_test(r) or "缺少组间检验统计量。")
        if r.missing_warning:
            lines.append(r.missing_warning)
        lines.append(ancova_means(r))
        lines.append("该模型假设各组斜率相同，请另行核对组别与协变量的交互。")

    elif r.test_type in ("mediation", "serial_mediation"):
        from src.output.mediation_summary import mediation_summary, valid_intervals

        lines.append(mediation_summary(r))
        if r.missing_warning:
            lines.append(r.missing_warning)
        if r.test_type == "serial_mediation":
            lines.append("Ind3 是依次经过两个中介的路径。两条路径的差异请直接核对对应的差值区间。")
        elif valid_intervals(r):
            lines.append("请按路径分别核对区间。多个中介变量的总间接效应另列一行。")

    elif r.test_type == "moderated_mediation":
        from .conditional_summary import conditional_summary
        lines.append(conditional_summary(r))
        if r.missing_warning:
            lines.append(r.missing_warning)

    elif r.test_type == "moderation":
        from src.analysis.group_sample import group_number
        from src.analysis.moderation import interaction_alpha, interaction_p_text
        level = getattr(r, "confidence_level", .95)
        if getattr(r, "warning", ""):
            lines.append(r.warning)
        if getattr(r, "missing_warning", ""):
            lines.append(r.missing_warning)
        if r.simple_slopes is not None:
            lines.append(f"\n**简单斜率分析（{100*level:g}% 逐点置信水平）**")
            for _, row in r.simple_slopes.iterrows():
                sig_marker = " ⭐" if row["p"] < interaction_alpha(level) else ""
                lines.append(f"  • {row.iloc[0]}，斜率={group_number(row['简单斜率'])}，"
                             f"{interaction_p_text(row['p'], level)}{sig_marker}")

    return "\n".join(lines)


def _interpret_descriptive(desc_df: pd.DataFrame) -> str:
    """解释描述统计结果"""
    lines = ["📊 **描述性统计结果**\n"]
    n_vars = len(desc_df)
    counts = pd.to_numeric(desc_df["N"], errors="coerce").dropna() if "N" in desc_df else pd.Series(dtype=float)
    if counts.empty:
        lines.append(f"共分析了 {n_vars} 个变量，未记录有效样本量。")
    elif counts.min() == counts.max():
        lines.append(f"共分析了 {n_vars} 个变量，每列有效样本量 N = {counts.max():g}。")
    else:
        lines.append(f"共分析了 {n_vars} 个变量，各列有效样本量 N = {counts.min():g}–{counts.max():g}。")

    if {"变量", "M", "SD"}.issubset(desc_df.columns):
        lines.append("\n**变量概况：**")
        for _, row in desc_df.iterrows():
            mean = row["M"] if pd.notna(row["M"]) else "未计算"
            sd = row["SD"] if pd.notna(row["SD"]) else "未计算"
            lines.append(f"  • {row['变量']}：M = {mean}, SD = {sd}")

    return "\n".join(lines)


def _interpret_cohens_d(d: float) -> str:
    """解释 Cohen's d 效应量的大小"""
    d = abs(d)
    if d < 0.2:
        return "效应量很小，实际意义可能有限。"
    elif d < 0.5:
        return "属于小效应量（APA 惯例：0.2 为小）。"
    elif d < 0.8:
        return "属于中等效应量（APA 惯例：0.5 为中等）。"
    else:
        return "属于大效应量（APA 惯例：0.8 以上为大），通常对应较大的实际效应；实际意义仍需结合领域背景判断。"


def _interpret_eta_sq(eta: float) -> str:
    """解释 η² 效应量的大小"""
    if eta < 0.01:
        return "效应量很小。"
    elif eta < 0.06:
        return "属于小效应量。"
    elif eta < 0.14:
        return "属于中等效应量。"
    else:
        return "属于大效应量，组间差异具有重要的实际意义。"


def _correlation_strength(r_abs: float) -> str:
    """解释相关系数的强度"""
    if r_abs < 0.1:
        return "极弱相关"
    elif r_abs < 0.3:
        return "弱相关"
    elif r_abs < 0.5:
        return "中等相关"
    elif r_abs < 0.7:
        return "较强相关"
    else:
        return "强相关"
