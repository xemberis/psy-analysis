"""AnalysisResultCard — 统计结果标准化卡片。

把 run_analysis() 输出转为可解释、可写入论文的结构化结果卡：
- APA 格式结果文本
- 通俗语言解释
- 效应量
- 假设检查状态
- 风险提示
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from numbers import Real
from typing import Any

import pandas as pd

from .method_catalog import get_card_builder_id, resolve_method_id
from .effect_size_ci import fisher_z_ci
from .regression import RegressionResult
from .chi_square import ChiSquareResult
from .assumption_router import assumption_passed
from .group_sample import group_p_text, group_number, group_interval


@dataclass
class AnalysisResultCard:
    """统计结果卡 — 连接统计分析和论文写作。"""
    method_id: str
    method_name: str
    variables: dict[str, list[str]]
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    assumption_status: str = "not_checked"  # passed / partial / failed / not_checked
    tables: list[dict[str, Any]] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    effect_sizes: list[dict[str, Any]] = field(default_factory=list)
    apa_text: str = ""
    plain_language_summary: str = ""
    technical_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    def to_markdown(self) -> str:
        """导出为 Markdown 格式。"""
        def bound(value):
            return f"{value:.3g}" if 0 < abs(value) < .0005 else f"{value:.3f}"

        lines = [f"### {self.method_name}"]
        if self.apa_text:
            lines.append(f"\n**APA 结果**：{self.apa_text}")
        if self.plain_language_summary:
            lines.append(f"\n**通俗解释**：{self.plain_language_summary}")
        if self.effect_sizes:
            es_parts = []
            for e in self.effect_sizes:
                if 'value' not in e:
                    continue
                if e["name"] == "McDonald's ω":
                    from src.analysis.reliability import retest_text
                    part = f"{e['name']}={retest_text(e['value'])}"
                else:
                    part = f"{e['name']}={bound(e['value'])}"
                lo, hi = e.get('ci_low'), e.get('ci_high')
                if lo is not None and hi is not None:
                    part += f"（{e.get('confidence_label', '95%')} CI [{bound(lo)}, {bound(hi)}]）"
                es_parts.append(part)
            if es_parts:
                lines.append(f"\n**效应量**：{', '.join(es_parts)}")
        if self.warnings:
            lines.append("\n**注意**：")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines)


def build_card_from_output(output: dict[str, Any]) -> AnalysisResultCard:
    """从 run_analysis() 输出构建结果卡。"""
    method_id = output.get("test_type", "unknown")
    method_name = output.get("test_name_zh", method_id)
    plan = output.get("plan")

    variables = {}
    if plan:
        if hasattr(plan, "dependent_vars") and plan.dependent_vars:
            variables["dependent"] = list(plan.dependent_vars)
        if hasattr(plan, "independent_vars") and plan.independent_vars:
            variables["independent"] = list(plan.independent_vars)
        if hasattr(plan, "covariates") and plan.covariates:
            variables["covariates"] = list(plan.covariates)

    fitted = output.get("result")
    if getattr(fitted, "rating_columns", None):
        variables["dependent"] = list(fitted.rating_columns)
    if getattr(fitted, "test_type", None) == "common_method_bias" and getattr(fitted, "source_items", None):
        variables["dependent"] = list(fitted.source_items)
    if isinstance(fitted, RegressionResult):
        if fitted.dependent_var is not None:
            variables["dependent"] = [fitted.dependent_var]
        if "变量" in fitted.coef_table:
            variables["independent"] = fitted.coef_table["变量"].iloc[1:].tolist()

    card = AnalysisResultCard(
        method_id=method_id,
        method_name=method_name,
        variables=variables,
    )

    # Assumptions
    assumptions_raw = output.get("assumptions", {})
    if assumptions_raw:
        for name, info in assumptions_raw.items():
            if name == "homogeneity" and (method_id == "welch_anova" or info is None):
                continue
            if (method_id == "independent_ttest" and name == "normality"
                    and isinstance(info, dict) and assumption_passed(info) is None):
                for group, check in info.items():
                    card.assumptions.append({
                        "name": f"正态性（{group}组）",
                        "passed": assumption_passed(check),
                        "detail": check.get("message_zh", "") if isinstance(check, dict) else getattr(check, "message_zh", ""),
                    })
                continue
            if isinstance(info, dict):
                card.assumptions.append({
                    "name": name,
                    "passed": info.get("passed", None),
                    "detail": info.get("detail", ""),
                })
            else:
                card.assumptions.append({"name": name, "passed": bool(info)})
        passed_count = sum(1 for a in card.assumptions if a.get("passed"))
        total = len(card.assumptions)
        unchecked = sum(a.get("passed") is None for a in card.assumptions)
        if total == 0 or (method_id == "independent_ttest" and unchecked == total):
            card.assumption_status = "not_checked"
        elif passed_count == total:
            card.assumption_status = "passed"
        elif method_id == "independent_ttest" and unchecked:
            card.assumption_status = "partial"
        elif passed_count == 0:
            card.assumption_status = "failed"
        else:
            card.assumption_status = "partial"

    # Dispatch to method-specific card builder
    card_builder_id = get_card_builder_id(method_id)
    builder = (
        _CARD_BUILDERS.get(method_id)
        or _CARD_BUILDERS.get(card_builder_id or "")
        or _CARD_BUILDERS.get(resolve_method_id(method_id))
    )
    if getattr(fitted, "test_type", None) in ("split_half", "test_retest", "cohens_kappa", "fleiss_kappa"):
        builder = _build_scale_correlation
    if builder:
        builder(card, output)
    else:
        card.warnings.append(f"方法 '{method_id}' 暂无专用结果卡模板")
        _generic_card(card, output)

    # Provenance
    card.provenance = {
        "method_id": method_id,
        "generated_by": "AnalysisResultCard",
    }
    from src.output.contrast_settings import contrast_settings, settings_key
    key = settings_key(method_id)
    if key == "meta_settings" and getattr(fitted, "source_columns", None):
        from src.output.meta_scripts import meta_settings
        try:
            spec = meta_settings(plan, output)
            card.variables["dependent"] = [spec["effect_col"]]
            card.variables["independent"] = [spec["se_col"]] if spec.get("se_col") else [
                spec["ci_lower_col"], spec["ci_upper_col"]]
            card.provenance[key] = {key: spec}
        except ValueError as exc:
            card.warnings.append(f"未保存元分析复算设置。{exc}")
            card.provenance[key] = {key: {"invalid": True}}
    elif key == "hlm_settings" and getattr(fitted, "response", None):
        from src.output.hlm_scripts import hlm_settings
        try:
            spec = hlm_settings(plan, output)
            card.variables["dependent"] = [spec["response"]]
            card.variables["independent"] = spec["predictors"]
            card.provenance[key] = {key: spec}
        except ValueError as exc:
            card.warnings.append(f"未保存多层模型复算设置：{exc}")
            card.provenance[key] = {key: {"invalid": True}}
    elif fitted is not None and key == "rating_settings":
        from src.output.rating_scripts import rating_settings
        try:
            card.provenance[key] = {key: rating_settings(fitted)}
        except ValueError as exc:
            card.warnings.append(f"未保存评分一致性复算设置：{exc}")
            card.provenance[key] = {key: {"invalid": True}}
    elif plan is not None and fitted is not None and key == "logistic_settings":
        from src.output.logistic_scripts import logistic_settings
        try:
            card.provenance[key] = {key: logistic_settings(plan, output)}
        except ValueError as exc:
            card.warnings.append(f"未保存分类回归复算设置：{exc}")
            card.provenance[key] = {key: {"invalid": True}}
    elif plan is not None and fitted is not None and key == "regression_settings":
        from src.output.regression_scripts import regression_settings
        try:
            card.provenance[key] = {key: regression_settings(plan, output, method_id)}
        except ValueError as exc:
            card.warnings.append(f"未保存回归复现设置：{exc}")
    elif plan is not None and fitted is not None and key == "mediation_settings":
        from src.output.mediation_scripts import mediation_settings
        try:
            card.provenance[key] = mediation_settings(plan, output, method_id)
        except ValueError as exc:
            card.warnings.append(f"未保存中介分析复现设置：{exc}")
            card.provenance[key] = {"mediation_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "moderation_settings":
        from src.output.moderation_scripts import moderation_settings
        try:
            card.provenance[key] = moderation_settings(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存调节分析复现设置：{exc}")
            card.provenance[key] = {"moderation_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "correlation_settings":
        from src.output.correlation_scripts import correlation_settings
        try:
            card.provenance[key] = correlation_settings(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存相关复现设置：{exc}")
            card.provenance[key] = {"correlation_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "manova_settings":
        from src.output.multivariate_scripts import manova_settings
        try:
            card.provenance[key] = manova_settings(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存多元分析复现设置：{exc}")
            card.provenance[key] = {"manova_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "ancova_settings":
        from src.output.ancova_scripts import ancova_settings
        try:
            card.provenance[key] = ancova_settings(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存协方差分析复现设置：{exc}")
            card.provenance[key] = {"ancova_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "rank_settings":
        from src.output.rank_settings import rank_settings
        try:
            card.provenance[key] = rank_settings(plan, output, resolve_method_id(method_id))
        except ValueError as exc:
            card.warnings.append(f"未保存秩检验复现设置：{exc}")
            card.provenance[key] = {"rank_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key == "scale_settings":
        from src.output.contrast_settings import scale_settings
        try:
            card.provenance[key] = scale_settings(plan, output)
        except ValueError as exc:
            label = "共同方法偏差" if resolve_method_id(method_id) == "common_method_bias" else "信度"
            card.warnings.append(f"未保存{label}复现设置：{exc}")
            card.provenance[key] = {"scale_sample": {"invalid": True}}
    elif plan is not None and fitted is not None and key:
        card.provenance[key] = contrast_settings(plan, fitted)
    if key in ("mixed_settings", "within_settings") and fitted is not None and output.get("missing_meta"):
        from src.output.wave_sample import wave_sample
        try:
            card.provenance["wave_sample"] = wave_sample(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存测量样本信息：{exc}")
            card.provenance["wave_sample"] = {"invalid": True}
    if key == "t_settings" and fitted is not None and "t_numeric" in output:
        from src.output.t_syntax import t_sample
        try:
            card.provenance["t_sample"] = t_sample(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存 t 检验样本信息：{exc}")
            card.provenance["t_sample"] = {"invalid": True}
    if key in ("oneway_settings", "factorial_settings") and output.get("between_sample"):
        from src.output.between_sample import between_sample
        try:
            card.provenance["between_sample"] = between_sample(plan, output)
        except ValueError as exc:
            card.warnings.append(f"未保存方差分析样本信息：{exc}")
            card.provenance["between_sample"] = {"invalid": True}
    if isinstance(fitted, ChiSquareResult):
        from src.output.frequency_scripts import frequency_sample
        try:
            card.provenance["frequency_sample"] = frequency_sample(output)
        except ValueError as exc:
            card.warnings.append(f"无法复算分类样本：{exc}")
            card.provenance["frequency_sample"] = {"invalid": True}

    return card


# ---------------------------------------------------------------------------
# Method-specific builders
# ---------------------------------------------------------------------------

def _build_descriptive(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    desc_df = output.get("descriptive")

    if desc_df is not None and isinstance(desc_df, pd.DataFrame):
        card.tables.append({"name": "描述统计", "data": desc_df.to_dict()})
        counts = desc_df.get("N", desc_df.get("count"))
        if counts is None or not len(counts):
            card.apa_text = "未提供可核对的有效样本量，请查看描述统计表。"
        else:
            valid = pd.to_numeric(counts, errors="coerce")
            if not all(pd.notna(n) and isfinite(n) and n > 0 and float(n).is_integer() for n in valid):
                card.apa_text = "部分变量的有效样本量未知或为零，请逐列核对描述统计表。"
            else:
                low, high = int(valid.min()), int(valid.max())
                sample = f"N={low}" if low == high else f"各变量有效 N={low}–{high}"
                card.apa_text = f"对{len(valid)}个变量进行了描述统计分析（{sample}）。"
        card.plain_language_summary = "描述统计展示了各变量的集中趋势和离散程度。"
    elif result and hasattr(result, "summary_df"):
        card.apa_text = "描述统计分析已完成。"
        card.plain_language_summary = "描述统计展示了各变量的均值、标准差等基本特征。"
    else:
        card.apa_text = "描述统计分析已完成。"
        card.plain_language_summary = "描述统计展示了数据的基本分布特征。"


def _cohen_d_magnitude(abs_d: float) -> str:
    """Cohen (1988) 基准：|d|≥0.8 大、≥0.5 中、≥0.2 小、其余微小。"""
    if abs_d >= 0.8:
        return "大"
    if abs_d >= 0.5:
        return "中"
    if abs_d >= 0.2:
        return "小"
    return "微小"


def _t_field(result, *names):
    """零是有效值；非有限统计量不可被解释为『未发现差异』。"""
    for name in names:
        value = getattr(result, name, None)
        if isinstance(value, Real) and isfinite(value):
            return value
    return None


def _t_summary(card, output, kind):
    method = {"independent": "独立样本 t 检验", "paired": "配对样本 t 检验",
              "one_sample": "单样本 t 检验"}[kind]
    result = output.get("result")
    if not result:
        card.warnings.append(f"{method}未产生结果")
        return
    t_val = _t_field(result, "t_statistic", "t")
    p_val = _t_field(result, "p_value", "p")
    df = _t_field(result, "df", "dof")
    d = _t_field(result, "cohens_d", "effect_size")
    if t_val is None or p_val is None:
        card.warnings.append(f"{method}结果缺少关键统计量")
        return

    dv = card.variables.get("dependent", ["因变量"])[0]
    if kind == "independent":
        iv = card.variables.get("independent", ["分组变量"])[0]
        subject = f"按{iv}分组的两组在{dv}上"
    elif kind == "paired":
        subject = "两次配对测量之间"
    else:
        reference = _t_field(result, "test_value", "mu")
        if reference is None:
            reference = _t_field(output.get("plan"), "test_value")
        subject = f"{dv}与检验值({reference})" if reference is not None else f"{dv}与检验值"

    sig = "显著" if p_val < 0.05 else "不显著"
    t_label = f"t({df:g})" if df is not None else "t"
    p_text = group_p_text(p_val)
    if kind == "independent" and getattr(result, "is_welch", False):
        method = "Welch 独立样本 t 检验"
    apa = f"{method}结果表明，{subject}的差异{sig}，{t_label} = {t_val:.3f}, {p_text}"
    n = _t_field(result, "n_used")
    if kind == "independent":
        stats = getattr(result, "group_stats", None)
        if stats is not None and "N" in getattr(stats, "columns", []):
            apa += f"（n = {'，'.join(map(str, stats['N']))}）"
        if getattr(result, "is_welch", False):
            card.technical_notes.append("采用 Welch 校正 t 检验（自由度为校正值）。")
            card.warnings.append("Welch 检验不要求方差齐性，合并标准差的 Cohen's d 仅报告点估计，区间对应均值差。")
    elif n is not None:
        apa += f"（n = {n}）"
    elif kind == "paired" and df is not None:
        card.technical_notes.append(f"配对样本量 n = {int(df) + 1}（由 df = n−1 反推）。")

    level = getattr(result, "confidence_label", "95%")
    difference = _t_field(result, "mean_diff")
    lo, hi = _t_field(result, "ci_lower"), _t_field(result, "ci_upper")
    if difference is not None and lo is not None and hi is not None:
        comparison = getattr(result, "comparison", "")
        order = f"（{comparison}）" if comparison else ""
        apa += f"，均值差{order} = {group_number(difference)}, {level} CI {group_interval(lo, hi)}"
    if d is not None:
        name = getattr(result, "effect_size_name", None) or "Cohen's d"
        apa += f", {name} = {d:.3f}"
        entry = {"name": name, "value": float(d)}
        low, high = _t_field(result, "effect_size_ci_lower"), _t_field(result, "effect_size_ci_upper")
        if low is not None and high is not None and not getattr(result, "is_welch", False):
            apa += f", {level} CI [{low:.3f}, {high:.3f}]"
            entry.update(ci_low=float(low), ci_high=float(high), confidence_label=level)
        card.effect_sizes.append(entry)
        card.technical_notes.append(
            f"效应量解读（Cohen, 1988）：|d| = {abs(d):.3f} 属{_cohen_d_magnitude(abs(d))}效应"
            "（|d|≥0.2 小、≥0.5 中、≥0.8 大）。"
        )
    else:
        card.warnings.append("缺少效应量（Cohen's d），建议补充")
    card.apa_text = apa + "。"
    card.plain_language_summary = f"{subject}的差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}。"


def _build_independent_ttest(card: AnalysisResultCard, output: dict):
    _t_summary(card, output, "independent")


def _build_paired_ttest(card: AnalysisResultCard, output: dict):
    _t_summary(card, output, "paired")


def _build_one_way_anova(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("方差分析未产生结果")
        return

    f_val = _t_field(result, "f_statistic", "F")
    p_val = _t_field(result, "p_value", "p")
    df_between = _t_field(result, "df_between")
    df_within = _t_field(result, "df_within")
    eta2 = _t_field(result, "eta_squared", "effect_size")
    table = getattr(result, "table", None)
    if isinstance(table, pd.DataFrame) and {"来源", "F", "p", "df"} <= set(table.columns):
        between, within = table[table["来源"] == "组间"], table[table["来源"] == "组内"]
        if len(between) == len(within) == 1:
            row = between.iloc[0]
            f_val, p_val = _t_field(row, "F"), _t_field(row, "p")
            df_between, df_within = _t_field(row, "df"), _t_field(within.iloc[0], "df")
    welch = getattr(result, "is_welch", False) or card.method_id == "welch_anova"

    dv = card.variables.get("dependent", ["因变量"])[0]
    iv = card.variables.get("independent", ["分组变量"])[0]

    if f_val is not None and p_val is not None:
        sig = "显著" if p_val < 0.05 else "不显著"
        method = "Welch 单因素方差分析" if welch else "单因素方差分析"
        apa = f"{method}结果表明，按{iv}分组时，{dv}的组间差异{sig}"
        if df_between is not None and df_within is not None:
            apa += f"，F({df_between:g}, {df_within:g}) = {f_val:.3f}, {group_p_text(p_val)}"
        else:
            apa += f"，F = {f_val:.3f}, {group_p_text(p_val)}"
        if eta2 is not None:
            apa += f", η² = {eta2:.3f}"
            es_entry = {"name": "η²", "value": float(eta2)}
            es_ci = getattr(result, "effect_size_ci", None)
            if es_ci:
                try:
                    if isinstance(es_ci, str):
                        es_ci = json.loads(es_ci)
                    lo, hi = float(es_ci[0]), float(es_ci[1])
                    if 0 <= lo <= hi <= 1:
                        level = f"{100 * getattr(result, 'confidence_level', .95):.10g}%"
                        apa += f", {level} CI [{lo:.3f}, {hi:.3f}]"
                        es_entry["confidence_label"] = level
                        es_entry["ci_low"] = lo
                        es_entry["ci_high"] = hi
                except (TypeError, ValueError, IndexError):
                    pass
            card.effect_sizes.append(es_entry)
            mag = "大" if eta2 >= 0.14 else ("中" if eta2 >= 0.06 else ("小" if eta2 >= 0.01 else "微小"))
            card.technical_notes.append(
                f"效应量解读（Cohen, 1988）：η² = {eta2:.3f} 属{mag}效应"
                "（η²≥0.01 小、≥0.06 中、≥0.14 大）。"
            )
        card.apa_text = apa + "。"
        card.plain_language_summary = f"不同{iv}组别在{dv}上的差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}。"
    else:
        card.warnings.append("方差分析结果缺少关键统计量")

    if not card.effect_sizes:
        card.warnings.append("缺少效应量（η²），建议补充")


def _build_corr_matrix_card(card: "AnalysisResultCard", result: Any, method_zh: str, stat_name: str) -> None:
    """相关矩阵结果的逐对结果卡：每对给出 r、p、指定水平 CI、n（数值源=correlation 矩阵自身）。"""
    corr_matrix = result.corr_matrix
    p_matrix = getattr(result, "observed_p", getattr(result, "p_matrix", None))
    level = getattr(result, "confidence_label", "95%")
    coding = getattr(result, "coding_label", "")
    if coding:
        card.technical_notes.append("分组编码 " + coding)
    ci_lo_m = getattr(result, "ci_low_matrix", None)
    ci_hi_m = getattr(result, "ci_high_matrix", None)
    n_matrix = getattr(result, "n_matrix", None)
    cols = list(corr_matrix.columns)
    mask = getattr(result, "sig_mask", None)
    if mask is not None:
        mask = mask.reindex_like(corr_matrix).fillna("")
    holm = mask is not None and getattr(result, "uses_holm", False)
    partial = getattr(result, "test_type", "").startswith("partial_")

    pairs: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = str(cols[i]), str(cols[j])
            r_val = corr_matrix.iloc[i, j]
            if pd.isna(r_val):
                continue
            p_val = p_matrix.iloc[i, j] if p_matrix is not None else None
            lo = ci_lo_m.iloc[i, j] if ci_lo_m is not None else None
            hi = ci_hi_m.iloc[i, j] if ci_hi_m is not None else None
            n_val = n_matrix.iloc[i, j] if n_matrix is not None else None
            entry: dict[str, Any] = {
                "name": f"{stat_name}({a}, {b})",
                "value": float(r_val),
            }
            if lo is not None and not pd.isna(lo) and hi is not None and not pd.isna(hi):
                entry["ci_low"] = float(lo)
                entry["ci_high"] = float(hi)
                entry["confidence_label"] = level
            card.effect_sizes.append(entry)
            pairs.append({
                "var1": a, "var2": b, "r": float(r_val),
                "controls": "、".join(str(c) for k, c in enumerate(cols) if k not in (i, j)) if partial else "",
                "sig": (mask.iat[i, j] in ("*", "**", "***") if mask is not None
                        else pd.notna(p_val) and p_val < 0.05),
                "p": (None if p_val is None or pd.isna(p_val) else float(p_val)),
                "ci_low": (None if lo is None or pd.isna(lo) else float(lo)),
                "ci_high": (None if hi is None or pd.isna(hi) else float(hi)),
                "n": (None if n_val is None or pd.isna(n_val) else int(n_val)),
            })

    if not pairs:
        card.warnings.append(f"{method_zh}相关矩阵无有效变量对")
        return

    def _pair_apa(pr: dict[str, Any]) -> str:
        s = f"{pr['var1']}与{pr['var2']}：{stat_name} = {pr['r']:.3f}"
        if pr["controls"]:
            s = f"控制{pr['controls']}后，" + s
        if pr["p"] is not None:
            from src.output.correlation_audit import probability_text
            s += ", 原始 p < .0001" if pr["p"] < .0001 else f", 原始 p = {probability_text(pr['p'])}"
        if pr["ci_low"] is not None:
            s += f", {level} CI [{pr['ci_low']:.3f}, {pr['ci_high']:.3f}]"
        if pr["n"] is not None:
            s += f"（n = {pr['n']}）"
        return s

    tested = [pr for pr in pairs if pr["p"] is not None]
    sig_pairs = [pr for pr in tested if pr["sig"]]
    headline = max(sig_pairs or tested or pairs, key=lambda pr: abs(pr["r"]))
    basis = "Holm 校正后" if holm else "未校正"
    ns = {pr["n"] for pr in pairs if pr["n"] is not None}
    apa = f"{method_zh}相关分析（{len(pairs)} 对变量）表明，{_pair_apa(headline)}"
    if sig_pairs:
        apa += f"，{basis}达到统计显著水平"
    if coding:
        apa += f"。分组编码 {coding}"
    if len(pairs) > 1:
        apa += f"；其余 {len(pairs) - 1} 对逐一见效应量行"
    card.apa_text = apa + "。"
    if ns:
        if len(ns) == 1:
            card.technical_notes.append(f"各变量对样本量 n = {ns.pop()}。")
        else:
            card.technical_notes.append(f"各变量对样本量不一（成对删除），n 取值 {sorted(ns)}。")
    card.technical_notes.append("相关系数即效应量；大小解读视学科惯例，psy 场景常用 |r|≥0.5 强、≥0.3 中、≥0.1 弱。")
    card.plain_language_summary = (
        f"共检验 {len(tested)} 对变量的相关，{basis}有 {len(sig_pairs)} 对达到统计显著水平。"
        if tested else "没有可用于判断显著性的检验结果。"
    )


def _build_point_biserial(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if result is not None and getattr(result, "corr_matrix", None) is not None:
        _build_corr_matrix_card(card, result, "点二列", "r_pb")
    else:
        card.warnings.append("点二列相关未产生结果")


def _build_pearson_corr(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("相关分析未产生结果")
        return

    # runner 的 pearson_corr 产出相关矩阵（逐对 r/p/CI/n），走逐对卡
    if getattr(result, "corr_matrix", None) is not None and hasattr(result.corr_matrix, "iloc"):
        _build_corr_matrix_card(card, result, "Pearson", "r")
        return

    r_val = getattr(result, "r", None) or getattr(result, "correlation", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    n = getattr(result, "n", None) or getattr(result, "sample_size", None)

    dvs = card.variables.get("dependent", ["变量1", "变量2"])
    var1 = dvs[0] if len(dvs) > 0 else "变量1"
    var2 = dvs[1] if len(dvs) > 1 else "变量2"

    if r_val is not None and p_val is not None:
        sig = "显著" if p_val < 0.05 else "不显著"
        strength = "强" if abs(r_val) > 0.7 else ("中等" if abs(r_val) > 0.4 else "弱")
        direction = "正" if r_val > 0 else "负"
        apa = f"Pearson 相关分析表明，{var1}与{var2}之间存在{sig}的{strength}{direction}相关"
        if n is not None:
            apa += f"，r({n-2}) = {r_val:.3f}, p = {p_val:.3f}"
            r_lo, r_hi = fisher_z_ci(float(r_val), int(n))
            if r_lo is not None and r_hi is not None:
                apa += f", 95% CI [{r_lo:.3f}, {r_hi:.3f}]"
        else:
            apa += f"，r = {r_val:.3f}, p = {p_val:.3f}"
        card.apa_text = apa + "。"
        r_entry: dict[str, Any] = {"name": "r", "value": float(r_val)}
        if n is not None:
            r_lo, r_hi = fisher_z_ci(float(r_val), int(n))
            if r_lo is not None and r_hi is not None:
                r_entry["ci_low"] = r_lo
                r_entry["ci_high"] = r_hi
        card.effect_sizes.append(r_entry)
        card.effect_sizes.append({"name": "r²", "value": float(r_val ** 2)})
        card.plain_language_summary = (
            f"{var1}和{var2}之间呈{strength}{direction}相关关系（{'显著' if p_val < 0.05 else '不显著'}）。"
        )
    else:
        card.warnings.append("相关分析结果缺少关键统计量")


def _regression_p(value):
    return "p < .001" if value < .001 else f"p = {value:.5g}"


def _build_multiple_regression(card: AnalysisResultCard, output: dict):
    method = "简单线性回归" if card.method_id == "linear_regression" else "多元回归"
    result = output.get("result")
    if not result:
        card.warnings.append(f"{method}未产生结果")
        return

    r2 = _t_field(result, "r_squared", "r2")
    adj_r2 = _t_field(result, "adj_r_squared", "adj_r2")
    f_val = _t_field(result, "f_stat", "f_statistic", "F")
    p_val = _t_field(result, "f_p", "p_value", "p")
    n = _t_field(result, "n_used")

    dv = card.variables.get("dependent", ["因变量"])[0]
    ivs = card.variables.get("independent", ["自变量"])

    if r2 is not None:
        apa = f"{method}以{dv}为因变量，以{', '.join(ivs)}为预测变量"
        if n is not None:
            apa += f"，N = {n:g}"
        if f_val is not None and p_val is not None:
            sig = "显著" if p_val < 0.05 else "不显著"
            apa += f"，整体模型{sig}，F = {f_val:.3f}, {_regression_p(p_val)}"
        apa += f", R² = {r2:.3f}"
        if adj_r2 is not None:
            apa += f", 调整 R² = {adj_r2:.3f}"
        card.apa_text = apa + "。"
        card.effect_sizes.append({"name": "R²", "value": float(r2)})
        if adj_r2 is not None:
            card.effect_sizes.append({"name": "Adjusted R²", "value": float(adj_r2)})
        pct = r2 * 100
        card.plain_language_summary = f"回归模型解释了{dv}变异的 {pct:.1f}%。"
    else:
        card.warnings.append(f"{method}结果缺少 R² 统计量")


def _build_repeated_anova(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("重复测量方差分析未产生结果")
        return

    if getattr(result, "test_type", None) == "repeated" and getattr(result, "n_subjects", None):
        from .anova import repeated_inference, repeated_report

        _, _, p = repeated_inference(result)
        card.apa_text = repeated_report(result)
        card.plain_language_summary = ("不同时间点或条件的均值有显著差异。" if p < .05
                                       else "未发现不同时间点或条件的均值有显著差异。")
        card.effect_sizes.extend([{"name": "ηp²", "value": float(result.table.iloc[0]["η²p"])},
                                  {"name": "ηG²", "value": result.effect_size}])
        if result.corrected_table is not None:
            reason = "无法检验球形性" if result.sphericity["passed"] is None else "球形性假设未通过"
            card.warnings.append(reason + "，已使用 Greenhouse-Geisser 校正。")
        if result.bootstrap_valid < result.bootstrap_requested:
            card.warnings.append(f"已排除退化重抽样，有效 {result.bootstrap_valid}/{result.bootstrap_requested} 次。")
        return

    f_val = getattr(result, "f_statistic", None) or getattr(result, "F", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    eta2 = getattr(result, "eta_squared", None) or getattr(result, "partial_eta2", None)
    epsilon = getattr(result, "epsilon", None) or getattr(result, "greenhouse_geisser", None)

    dv = card.variables.get("dependent", ["因变量"])[0]

    if f_val is not None and p_val is not None:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"重复测量方差分析结果表明，时间/条件对{dv}的主效应{sig}"
        apa += f"，F = {f_val:.3f}, p = {p_val:.3f}"
        if eta2 is not None:
            apa += f", η²p = {eta2:.3f}"
            card.effect_sizes.append({"name": "η²p", "value": float(eta2)})
        if epsilon is not None and epsilon < 0.75:
            apa += f"（Greenhouse-Geisser 校正 ε = {epsilon:.3f}）"
            card.warnings.append("球形性假设违反，已使用 Greenhouse-Geisser 校正")
        card.apa_text = apa + "。"
        card.plain_language_summary = f"不同时间点/条件下的{dv}{'存在显著变化' if p_val < 0.05 else '未发现显著变化'}。"
    else:
        card.warnings.append("重复测量方差分析结果缺少关键统计量")


def _build_mediation(card: AnalysisResultCard, output: dict):
    from .mediation_share import mediation_share, share_note

    result = output.get("result")
    if not result:
        card.warnings.append("中介效应分析未产生结果")
        return

    if isinstance(getattr(result, "bootstrap_ci", None), pd.DataFrame):
        from src.output.mediation_summary import mediation_summary, valid_intervals

        rows = valid_intervals(result)
        if not rows:
            card.warnings.append("缺少有效的中介效应区间，请复核数据或重新分析。")
            return
        card.apa_text = mediation_summary(result)
        card.plain_language_summary = "请按路径分别核对区间及有效重采样次数。"
        if reason := getattr(result, "proportion_reason", ""):
            card.warnings.append(share_note(reason))
            card.plain_language_summary += share_note(reason)
        for row in rows:
            card.effect_sizes.append({
                "name": row["效应"], "value": row["β"], "ci_low": row["CI下限"], "ci_high": row["CI上限"],
            })
        if getattr(result, "missing_warning", ""):
            card.warnings.append(result.missing_warning)
        return

    # 兼容早期按属性存储的结果，0 是有效值。
    def read(primary, fallback):
        value = getattr(result, primary, None)
        return value if value is not None else getattr(result, fallback, None)

    indirect = read("indirect_effect", "ab")
    direct = read("direct_effect", "c_prime")
    total = read("total_effect", "c")
    ci_lower = read("ci_lower", "boot_ci_low")
    ci_upper = read("ci_upper", "boot_ci_high")
    if any(v is not None and (not isinstance(v, Real) or not isfinite(v))
           for v in (indirect, direct, total, ci_lower, ci_upper)):
        card.warnings.append("中介效应记录含不可用的数值，请复核数据或重新分析。")
        return

    ivs = card.variables.get("independent", ["X"])
    dvs = card.variables.get("dependent", ["Y"])
    x = ivs[0] if ivs else "X"
    y = dvs[-1] if dvs else "Y"
    mediators = ivs[1:] + dvs[:-1]
    m = "、".join(mediators) if mediators else "中介变量"

    if indirect is not None:
        sig = ""
        if ci_lower is not None and ci_upper is not None:
            if ci_lower > ci_upper:
                card.warnings.append("间接效应区间上下界颠倒，请复核。")
                return
            sig = "显著" if (ci_lower > 0 or ci_upper < 0) else "不显著"
        apa = f"中介效应分析中，{m}在{x}与{y}之间的中介效应{sig}"
        apa += f"，间接效应 ab = {indirect:.4f}"
        if ci_lower is not None and ci_upper is not None:
            level = getattr(result, "confidence_level", None)
            label = (f"{100*level:g}% CI" if isinstance(level, Real) and 0 < level < 1
                     else "CI（置信水平未记录）")
            apa += f", {label} [{ci_lower:.4f}, {ci_upper:.4f}]"
        if direct is not None:
            apa += f"；直接效应 c' = {direct:.4f}"
        if total is not None:
            apa += f"；总效应 c = {total:.4f}"
        card.apa_text = apa + "。"
        card.effect_sizes.append({"name": "间接效应 ab", "value": float(indirect)})
        ratio, reason = mediation_share(indirect, total, direct=direct)
        if ratio is not None:
            card.effect_sizes.append({"name": "中介效应占比", "value": float(ratio)})
            card.plain_language_summary = f"{m}的间接效应占总效应的 {ratio:.1%}。"
        else:
            card.warnings.append(share_note(reason))
            card.plain_language_summary = f"间接效应 ab = {indirect:.4f}。" + share_note(reason)
    else:
        card.warnings.append("中介效应分析结果缺少间接效应统计量")


def _build_moderation(card: AnalysisResultCard, output: dict):
    from .moderation import interaction_alpha, interaction_p_text

    result = output.get("result")
    if result is None:
        card.warnings.append("调节效应分析未产生结果")
        return
    if getattr(result, "missing_warning", ""):
        card.warnings.append(result.missing_warning)
    b = getattr(result, "interaction_b", None)
    if b is None:
        b = getattr(result, "interaction_coef", None)
    p = getattr(result, "interaction_p", None)
    change = getattr(result, "r2_change", None)
    if change is None:
        change = getattr(result, "delta_r2", None)
    if not all(isinstance(v, Real) and isfinite(v) for v in (b, p)) or not 0 <= p <= 1:
        card.warnings.append("调节效应分析结果缺少有效的交互项统计量")
        return
    ivs = card.variables.get("independent") or []
    x = ivs[0] if ivs else "X"
    w = getattr(result, "moderator_name", None) or (ivs[1] if len(ivs) >= 2 else "W")
    y = (card.variables.get("dependent") or ["Y"])[0]
    confidence = getattr(result, "confidence_level", .95)
    if (not isinstance(confidence, Real) or not 0 < confidence < 1
            or isinstance(b, bool) or isinstance(p, bool)):
        card.warnings.append("请核对调节分析的置信水平及交互项统计量。")
        return
    verdict = "显著" if p < interaction_alpha(confidence) else "未达显著"
    text = (f"调节效应分析中，{w} 对 {x} 与 {y} 关系的调节作用{verdict}，"
            f"交互项 b = {group_number(b,4)}，{interaction_p_text(p, confidence)}")
    ci = getattr(result, "interaction_ci", None)
    if (isinstance(ci, (tuple, list)) and len(ci) == 2
            and all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) for v in ci)
            and ci[0] <= ci[1]):
        text += f"，{100*confidence:g}% CI {group_interval(*ci)}"
    if (isinstance(change, Real) and not isinstance(change, bool)
            and isfinite(change) and 0 <= change <= 1):
        text += f"，ΔR² = {group_number(change,4)}"
        card.effect_sizes.append({"name": "ΔR²", "value": float(change)})
    card.apa_text = text + "。"
    card.plain_language_summary = f"在 {100*confidence:g}% 置信水平下，{x} 和 {w} 的交互项{verdict}。"


def _build_scale_correlation(card, output):
    from src.output.formatter import reliability_summary
    result = output["result"]
    card.apa_text = reliability_summary(result)
    if not result.is_estimable:
        card.warnings.append("无法估计信度，请核对测量列。")
        return
    effect = {
        "name": result.metric_label,
        "value": result.estimate if result.test_type in ("test_retest", "split_half") else result.alpha,
    }
    if result.has_interval:
        effect.update(ci_low=result.ci_lower, ci_high=result.ci_upper,
                      confidence_label=result.confidence_label)
    card.effect_sizes.append(effect)
    card.plain_language_summary = ("按选定题目顺序奇偶分半，并对两半总分的相关做 Spearman-Brown 校正。"
                                  if result.test_type == "split_half" else
                                  "重测相关反映两次测量中相对排序的稳定性。")
    if result.test_type in ("cohens_kappa", "fleiss_kappa"):
        card.plain_language_summary = f"按 {result.n_items} 位评分者完整的分类评分估计校正偶然一致后的 κ。"
    if result.warning:
        card.warnings.append(result.warning)


def _build_cronbach_alpha(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("信度分析未产生结果")
        return

    alpha = getattr(result, "alpha", None)
    if alpha is None:
        alpha = getattr(result, "cronbach_alpha", None)
    n_items = getattr(result, "n_items", None) or getattr(result, "num_items", None)
    n_cases = getattr(result, "n_cases", None)
    item_total = getattr(result, "item_total_correlations", None)

    if isinstance(alpha, Real) and isfinite(alpha):
        estimate = getattr(result, "estimate", alpha)
        from src.analysis.reliability import retest_text
        from src.analysis.reliability_bands import alpha_grade

        level = alpha_grade(estimate)

        apa = f"Cronbach's α 信度分析结果为 α = {retest_text(estimate)}"
        if n_items is not None:
            apa += f"（{n_items} 个题项）"
        if n_cases is not None:
            apa += f"，有效 N = {n_cases}"
        apa += f"，内部一致性{level}"
        effect = {"name": "Cronbach's α", "value": float(estimate)}
        lo, hi = getattr(result, "ci_lower", None), getattr(result, "ci_upper", None)
        if all(isinstance(bound, Real) and isfinite(bound) for bound in (lo, hi)):
            effect.update(ci_low=float(lo), ci_high=float(hi))
            label = getattr(result, "confidence_label", "95%")
            effect["confidence_label"] = label
            apa += f"，{label} CI [{retest_text(lo)}, {retest_text(hi)}]"
        if getattr(result, "bootstrap_requested", 0):
            apa += f"，有效重抽 {result.bootstrap_valid}/{result.bootstrap_requested} 次"
        card.apa_text = apa + "。"
        card.effect_sizes.append(effect)
        card.plain_language_summary = f"量表信度为 {retest_text(estimate)}，{'达到' if estimate >= 0.7 else '未达到'}可接受标准（0.70）。"
        if getattr(result, "warning", ""):
            card.warnings.append(result.warning)
        elif estimate < 0.7:
            card.warnings.append("Cronbach's α 低于 0.70，建议检查题项质量")
        if item_total is not None and hasattr(item_total, '__iter__'):
            low_items = [i for i, v in enumerate(item_total) if v < 0.3]
            if low_items:
                card.warnings.append(f"有 {len(low_items)} 个题项的题总相关低于 0.30，建议审视")
    else:
        card.warnings.append("信度分析结果缺少可估计的 α 值")


def _build_two_way_anova(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("双因素方差分析未产生结果")
        return

    table = getattr(result, "table", None)
    if isinstance(table, pd.DataFrame) and "效应" in table:
        by_term = table.set_index("效应")
        error_df = int(by_term.at["error", "df"])
        level = f"{100 * result.confidence_level:.10g}%"
        parts, summary = [], []
        for key in ("A", "B", "AB"):
            row = by_term.loc[key]
            label = str(row["来源"]) + ("交互效应" if key == "AB" else "的主效应")
            significance = "显著" if row["p"] < .05 else "不显著"
            summary.append(label + significance)
            report = (f"{label}{significance}，F({int(row['df'])}, {error_df}) = {group_number(row['F'])}, "
                      f"{group_p_text(row['p'])}, ηp² = {group_number(row['ηp²'])}")
            effect = {"name": f"ηp² ({row['来源']})", "value": float(row["ηp²"])}
            if row["置信区间"]:
                report += f", {level} CI {row['置信区间']}"
                effect["ci"] = row["置信区间"]
            card.effect_sizes.append(effect)
            parts.append(report)
        card.apa_text = "双因素方差分析（Type III）。" + "。".join(parts) + "。"
        card.plain_language_summary = "，".join(summary) + "。"
        if by_term.at["AB", "p"] < .05:
            card.technical_notes.append("交互效应显著。主效应是跨另一因素各水平的平均差异，请结合分层简单效应解读。")
            if result.simple_effects is not None:
                card.technical_notes.append("简单效应采用 Welch 两两比较，在第二个因素的每个水平内单独进行 Holm 校正。")
            else:
                card.warnings.append("没有可估计的简单效应比较，请检查每个组合的样本量和组内变异。")
        return

    main_a_f = getattr(result, "factor_a_f", None) or getattr(result, "f_a", None)
    main_a_p = getattr(result, "factor_a_p", None) or getattr(result, "p_a", None)
    main_b_f = getattr(result, "factor_b_f", None) or getattr(result, "f_b", None)
    main_b_p = getattr(result, "factor_b_p", None) or getattr(result, "p_b", None)
    interact_f = getattr(result, "interaction_f", None) or getattr(result, "f_ab", None)
    interact_p = getattr(result, "interaction_p", None) or getattr(result, "p_ab", None)
    eta2_a = getattr(result, "eta2_a", None)
    eta2_b = getattr(result, "eta2_b", None)
    eta2_ab = getattr(result, "eta2_ab", None)

    ivs = card.variables.get("independent", ["因素A", "因素B"])
    dv = card.variables.get("dependent", ["因变量"])[0]
    factor_a = ivs[0] if len(ivs) > 0 else "因素A"
    factor_b = ivs[1] if len(ivs) > 1 else "因素B"

    parts = ["双因素方差分析结果表明："]
    if main_a_f is not None and main_a_p is not None:
        sig_a = "显著" if main_a_p < 0.05 else "不显著"
        parts.append(f"{factor_a}的主效应{sig_a}，F = {main_a_f:.3f}, p = {main_a_p:.3f}")
        if eta2_a is not None:
            parts[-1] += f", η²p = {eta2_a:.3f}"
            card.effect_sizes.append({"name": f"η²p ({factor_a})", "value": float(eta2_a)})
    if main_b_f is not None and main_b_p is not None:
        sig_b = "显著" if main_b_p < 0.05 else "不显著"
        parts.append(f"{factor_b}的主效应{sig_b}，F = {main_b_f:.3f}, p = {main_b_p:.3f}")
        if eta2_b is not None:
            parts[-1] += f", η²p = {eta2_b:.3f}"
            card.effect_sizes.append({"name": f"η²p ({factor_b})", "value": float(eta2_b)})
    if interact_f is not None and interact_p is not None:
        sig_ab = "显著" if interact_p < 0.05 else "不显著"
        parts.append(f"{factor_a}×{factor_b}交互效应{sig_ab}，F = {interact_f:.3f}, p = {interact_p:.3f}")
        if eta2_ab is not None:
            parts[-1] += f", η²p = {eta2_ab:.3f}"
            card.effect_sizes.append({"name": "η²p (交互)", "value": float(eta2_ab)})
        if interact_p < 0.05:
            card.technical_notes.append("交互效应显著，建议进行简单效应分析")

    card.apa_text = "；".join(parts) + "。"
    card.plain_language_summary = f"分析了{factor_a}和{factor_b}对{dv}的独立和联合影响。"


def _build_mixed_anova(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("混合设计方差分析未产生结果")
        return

    if getattr(result, "test_type", None) == "mixed" and getattr(result, "n_subjects", None):
        from .anova import mixed_report
        card.apa_text = mixed_report(result)
        for _, row in result.table.iterrows():
            card.effect_sizes.append({"name": row["效应"]+" ηp²", "value": float(row["ηp²"])})
        card.plain_language_summary = ("不同组别的变化趋势有显著差异。" if result.table.iloc[2]["报告p"] < .05
                                       else "未发现不同组别的变化趋势有显著差异。")
        if result.corrected_table is not None:
            reason = "无法检验球形性" if result.sphericity["passed"] is None else "球形性假设未通过"
            card.warnings.append(reason + "，组内与交互效应已用 Greenhouse-Geisser 校正。")
        if result.planned_comparisons and (result.post_hoc is None or len(result.post_hoc) < result.planned_comparisons):
            card.warnings.append("部分组间比较缺少方差估计，未报告这些比较。")
        if (result.table["有效重抽"] < result.bootstrap_requested).any():
            card.warnings.append("部分重抽样无法计算效应量，请检查每项的有效次数。")
        return

    between_f = getattr(result, "between_f", None) or getattr(result, "f_between", None)
    between_p = getattr(result, "between_p", None) or getattr(result, "p_between", None)
    within_f = getattr(result, "within_f", None) or getattr(result, "f_within", None)
    within_p = getattr(result, "within_p", None) or getattr(result, "p_within", None)
    interact_f = getattr(result, "interaction_f", None) or getattr(result, "f_interaction", None)
    interact_p = getattr(result, "interaction_p", None) or getattr(result, "p_interaction", None)
    epsilon = getattr(result, "epsilon", None) or getattr(result, "greenhouse_geisser", None)

    dv = card.variables.get("dependent", ["因变量"])[0]
    ivs = card.variables.get("independent", ["组间因素", "组内因素"])
    between_name = ivs[0] if len(ivs) > 0 else "组间因素"
    within_name = ivs[1] if len(ivs) > 1 else "组内因素"

    parts = ["混合设计方差分析结果表明："]
    if between_f is not None and between_p is not None:
        sig = "显著" if between_p < 0.05 else "不显著"
        parts.append(f"{between_name}的组间主效应{sig}，F = {between_f:.3f}, p = {between_p:.3f}")
    if within_f is not None and within_p is not None:
        sig = "显著" if within_p < 0.05 else "不显著"
        parts.append(f"{within_name}的组内主效应{sig}，F = {within_f:.3f}, p = {within_p:.3f}")
    if interact_f is not None and interact_p is not None:
        sig = "显著" if interact_p < 0.05 else "不显著"
        parts.append(f"交互效应{sig}，F = {interact_f:.3f}, p = {interact_p:.3f}")

    if epsilon is not None and epsilon < 0.75:
        parts.append(f"Greenhouse-Geisser 校正 ε = {epsilon:.3f}")
        card.warnings.append("球形性假设违反，已使用 Greenhouse-Geisser 校正")

    card.apa_text = "；".join(parts) + "。"
    card.plain_language_summary = f"分析了{between_name}（组间）和{within_name}（组内）对{dv}的影响。"


def _build_ancova(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("协方差分析未产生结果")
        return

    from src.output.ancova_summary import ancova_means, ancova_test, partial_eta

    for field in ("missing_warning", "warning"):
        if message := getattr(result, field, ""):
            card.warnings.append(message)
    summary = ancova_test(result)
    if not summary:
        card.warnings.append("协方差分析结果缺少关键统计量")
        return
    dv = (card.variables.get("dependent") or ["因变量"])[0]
    iv = (card.variables.get("independent") or ["分组变量"])[0]
    controls = "、".join(card.variables.get("covariates") or ["协变量"])
    card.apa_text = f"协方差分析控制{controls}，比较{iv}各组的{dv}。{summary}"
    card.plain_language_summary = f"在相同的{controls}水平下比较{dv}。{summary.split('。')[0]}。"
    if (eta := partial_eta(result)) is not None:
        card.effect_sizes.append({"name": "η²p", "value": float(eta)})
    if getattr(result, "adjusted_means", None) is not None:
        card.technical_notes.append(ancova_means(result))


def _build_mann_whitney(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("Mann-Whitney U 检验未产生结果")
        return

    u_val = _t_field(result, "statistic", "u_statistic", "U")
    p_val = _t_field(result, "p_value", "p")
    z_val = _t_field(result, "z_value", "z")
    r_effect = _t_field(result, "effect_size", "r_effect", "rank_biserial")
    n1 = getattr(result, "n1", None)
    n2 = getattr(result, "n2", None)
    groups = getattr(result, "group_stats", None)
    if isinstance(groups, pd.DataFrame) and "N" in groups and len(groups) == 2:
        n1, n2 = groups["N"].tolist()

    dv = card.variables.get("dependent", ["因变量"])[0]
    iv = card.variables.get("independent", ["分组变量"])[0]

    if u_val is not None and p_val is not None and 0 <= p_val <= 1:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Mann-Whitney U 检验结果表明，按{iv}分组的两组在{dv}上的秩差异{sig}，U = {u_val:.1f}"
        if z_val is not None:
            apa += f", Z = {z_val:.3f}"
        apa += f", {group_p_text(p_val)}"
        if r_effect is not None:
            apa += f", r = {r_effect:.3f}"
            card.effect_sizes.append({"name": getattr(result, "effect_size_name", "r"), "value": float(r_effect)})
        if n1 is not None and n2 is not None:
            apa += f" (n₁ = {n1}, n₂ = {n2})"
        card.apa_text = apa + "。"
        card.plain_language_summary = f"两组在{dv}上的秩均值差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}（非参数检验）。"
        card.technical_notes.append("使用两独立样本非参数秩和检验")
    else:
        card.warnings.append("Mann-Whitney U 检验结果缺少关键统计量")


def _build_wilcoxon(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("Wilcoxon 符号秩检验未产生结果")
        return

    w_val = _t_field(result, "statistic", "w_statistic", "W", "T")
    p_val = _t_field(result, "p_value", "p")
    z_val = _t_field(result, "z_value", "z")
    r_effect = _t_field(result, "effect_size", "r_effect", "rank_biserial")
    n = getattr(result, "n", None)
    summary = getattr(result, "group_stats", None)
    if isinstance(summary, pd.DataFrame) and "检验有效N" in summary and not summary.empty:
        n = summary["检验有效N"].iloc[0]

    if w_val is not None and p_val is not None and 0 <= p_val <= 1:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Wilcoxon 符号秩检验结果表明，两项配对测量的差异{sig}"
        apa += f"，W = {w_val:.1f}"
        if z_val is not None:
            apa += f", Z = {z_val:.3f}"
        apa += f", {group_p_text(p_val)}"
        if r_effect is not None:
            apa += f", r = {r_effect:.3f}"
            card.effect_sizes.append({"name": getattr(result, "effect_size_name", "r"), "value": float(r_effect)})
        if n is not None:
            apa += f" (N = {n})"
        card.apa_text = apa + "。"
        card.plain_language_summary = f"两项配对测量的差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}（非参数配对检验）。"
        card.technical_notes.append("使用非参数配对符号秩检验")
    else:
        card.warnings.append("Wilcoxon 检验结果缺少关键统计量")


def _build_kruskal_wallis(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("Kruskal-Wallis 检验未产生结果")
        return

    h_val = _t_field(result, "statistic", "h_statistic", "H")
    p_val = _t_field(result, "p_value", "p")
    df = getattr(result, "df", None)
    groups = getattr(result, "group_stats", None)
    if df is None and isinstance(groups, pd.DataFrame) and len(groups) >= 2:
        df = len(groups) - 1
    eta2 = _t_field(result, "effect_size", "eta_squared", "epsilon_squared")

    dv = card.variables.get("dependent", ["因变量"])[0]
    iv = card.variables.get("independent", ["分组变量"])[0]

    if h_val is not None and p_val is not None and 0 <= p_val <= 1:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Kruskal-Wallis 检验结果表明，按{iv}分组的多组在{dv}上的秩差异{sig}"
        if df is not None:
            apa += f"，H({df}) = {h_val:.3f}, {group_p_text(p_val)}"
        else:
            apa += f"，H = {h_val:.3f}, {group_p_text(p_val)}"
        if eta2 is not None:
            apa += f", η²H = {eta2:.3f}"
            card.effect_sizes.append({"name": "η²H", "value": float(eta2)})
        card.apa_text = apa + "。"
        card.plain_language_summary = f"多组在{dv}上的秩均值差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}（非参数检验）。"
        card.technical_notes.append("使用非参数多组秩和检验")
        if p_val < 0.05:
            if getattr(result, "post_hoc", None) is not None:
                card.technical_notes.append("已进行 Dunn 事后两两比较，详见事后比较表。")
            elif df != 1:
                card.technical_notes.append("建议进行事后两两比较（Dunn 检验或 Mann-Whitney U）")
    else:
        card.warnings.append("Kruskal-Wallis 检验结果缺少关键统计量")


def _build_hierarchical_regression(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("层级回归未产生结果")
        return

    blocks = getattr(result, "block_tests", None)
    if isinstance(blocks, pd.DataFrame):
        steps = blocks.rename(columns={
            "R²": "r2", "ΔR²": "delta_r2", "ΔF": "f_change", "ΔF p": "p_change",
        }).to_dict(orient="records")
    else:
        steps = getattr(result, "steps", None) or getattr(result, "model_steps", None)
    final_r2 = _t_field(result, "r_squared", "r2")
    final_adj_r2 = _t_field(result, "adj_r_squared", "adj_r2")

    dv = card.variables.get("dependent", ["因变量"])[0]
    parts = [f"层级回归分析以{dv}为因变量"]
    n = _t_field(result, "n_used")
    if n is not None:
        parts.append(f"N = {n:g}")

    if steps and hasattr(steps, '__iter__'):
        for i, step in enumerate(steps):
            if isinstance(step, dict):
                r2 = step.get("r2", step.get("R2"))
                delta_r2 = step.get("delta_r2", step.get("r2_change"))
                f_change = step.get("f_change")
                p_change = step.get("p_change")
                if r2 is not None:
                    step_desc = f"第{i+1}步 R² = {r2:.3f}"
                    if delta_r2 is not None:
                        step_desc += f", ΔR² = {delta_r2:.3f}"
                        card.effect_sizes.append({"name": f"ΔR² (Step {i+1})", "value": float(delta_r2)})
                    if all(isinstance(v, Real) and isfinite(v) for v in (f_change, p_change)):
                        step_desc += f", ΔF = {f_change:.5g}, {_regression_p(p_change)}"
                    parts.append(step_desc)
    if final_r2 is not None:
        parts.append(f"最终模型 R² = {final_r2:.3f}")
        card.effect_sizes.append({"name": "R²", "value": float(final_r2)})
        if final_adj_r2 is not None:
            parts.append(f"调整 R² = {final_adj_r2:.3f}")

    card.apa_text = "；".join(parts) + "。"
    card.plain_language_summary = f"通过分步加入预测变量，分析了对{dv}的逐步解释力变化。"


def _build_logistic_regression(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("Logistic 回归未产生结果")
        return

    from src.analysis.logistic_regression import LogisticResult
    if isinstance(result, LogisticResult):
        from src.output.logistic_summary import direction_text, logistic_summary
        card.apa_text = logistic_summary(result)
        card.plain_language_summary = direction_text(result)
        card.effect_sizes.extend({"name":k, "value":float(v)} for k,v in result.pseudo_r2.items())
        card.technical_notes.append(f"样本内分类正确率 {result.accuracy:.1%}，多数类基线 {result.baseline_accuracy:.1%}。")
        if result.warning:
            card.warnings.append(result.warning)
        return

    chi2 = getattr(result, "chi2", None) or getattr(result, "model_chi2", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    pseudo_r2 = getattr(result, "pseudo_r2", None) or getattr(result, "nagelkerke_r2", None)
    accuracy = getattr(result, "accuracy", None) or getattr(result, "classification_accuracy", None)
    odds_ratios = getattr(result, "odds_ratios", None) or getattr(result, "OR", None)

    dv = card.variables.get("dependent", ["因变量"])[0]
    if chi2 is not None or pseudo_r2 is not None:
        apa = f"二元 Logistic 回归分析以{dv}为结局变量"
        if chi2 is not None and p_val is not None:
            sig = "显著" if p_val < 0.05 else "不显著"
            apa += f"，模型{sig}（χ² = {chi2:.3f}, p = {p_val:.3f}）"
        if pseudo_r2 is not None:
            apa += f", Nagelkerke R² = {pseudo_r2:.3f}"
            card.effect_sizes.append({"name": "Nagelkerke R²", "value": float(pseudo_r2)})
        if accuracy is not None:
            apa += f"，分类正确率 {accuracy*100:.1f}%"
        card.apa_text = apa + "。"

        if odds_ratios and hasattr(odds_ratios, '__iter__'):
            or_parts = []
            for name, or_val in (odds_ratios.items() if isinstance(odds_ratios, dict) else enumerate(odds_ratios)):
                if isinstance(or_val, (int, float)):
                    or_parts.append(f"{name}: OR = {or_val:.3f}")
            if or_parts:
                card.technical_notes.append("优势比：" + "；".join(or_parts[:5]))

        card.plain_language_summary = f"分析了预测变量对{dv}（二分类）的预测效果。"
    else:
        card.warnings.append("Logistic 回归结果缺少关键统计量")


def _build_mcdonalds_omega(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("McDonald's ω 分析未产生结果")
        return

    def finite_stat(*fields):
        for name in fields:
            value = getattr(result, name, None)
            if isinstance(value, Real) and isfinite(value):
                return float(value)
        return None

    omega = finite_stat("omega_value", "omega", "omega_total")
    omega_h = finite_stat("omega_hierarchical", "omega_h")
    n_items = getattr(result, "n_items", None) or getattr(result, "num_items", None)
    # ReliabilityResult.alpha 存储当前方法的主指标，不能充当独立的 α 估计。
    alpha = finite_stat("cronbach_alpha")

    if omega is not None:
        from .reliability import retest_text
        estimate = finite_stat("raw_estimate", "omega_value", "estimate")
        if estimate is None:
            estimate = omega
        level = "良好" if estimate >= 0.8 else ("可接受" if estimate >= 0.7 else "偏低")
        apa = f"McDonald's ω 信度分析结果为 ω = {retest_text(estimate)}"
        if n_items is not None:
            apa += f"（{n_items} 个题项）"
        if getattr(result, "n_cases", None) is not None:
            apa += f"，有效 N = {result.n_cases}"
        apa += f"，综合信度{level}"
        if omega_h is not None:
            apa += f"；层级 ω_h = {omega_h:.3f}"
            card.effect_sizes.append({"name": "ω_h", "value": float(omega_h)})
        if alpha is not None:
            apa += f"（对比 Cronbach's α = {alpha:.3f}）"
        effect = {"name": "McDonald's ω", "value": estimate}
        lo, hi = finite_stat("ci_lower"), finite_stat("ci_upper")
        if lo is not None and hi is not None and lo < hi:
            effect.update(ci_low=lo, ci_high=hi)
            label = getattr(result, "confidence_label", "95%")
            effect["confidence_label"] = label
            apa += f"，{label} CI [{retest_text(lo)}, {retest_text(hi)}]"
        if getattr(result, "bootstrap_requested", 0):
            apa += f"，有效重抽 {result.bootstrap_valid}/{result.bootstrap_requested} 次"
        card.apa_text = apa + "。"
        card.effect_sizes.append(effect)
        card.plain_language_summary = f"量表综合信度为 {retest_text(estimate)}，{'达到' if estimate >= 0.7 else '未达到'}可接受标准（0.70）。"
        if getattr(result, "warning", ""):
            card.warnings.append(result.warning)
        elif estimate < 0.7:
            card.warnings.append("McDonald's ω 低于 0.70，建议检查量表结构")
    else:
        card.warnings.append("McDonald's ω 结果缺少 ω 值")


def _build_efa(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("探索性因素分析未产生结果")
        return

    from .efa_evidence import Diagnostics, field, variance_percent

    diag = Diagnostics(result)
    n_factors = diag.factors
    loadings = field(result, "loadings", "factor_loadings")
    parts = ["探索性因素分析（EFA）结果", f"KMO = {diag.kmo_text}", diag.bartlett]
    if diag.kmo is not None:
        card.effect_sizes.append({"name": "KMO", "value": diag.kmo})
    if not diag.kmo_ok:
        card.warnings.append("KMO 未提供" if diag.kmo is None else "KMO 值过低，数据可能不适合进行因素分析")
    if not diag.bartlett_ok:
        card.warnings.append("Bartlett 检验未提供" if diag.p is None else "Bartlett 检验不显著，变量间可能缺乏足够相关")

    if n_factors is not None:
        parts.append(f"提取 {n_factors} 个因子")
        total_var = variance_percent(result)
        if total_var is not None:
            parts.append(f"累计解释方差 {total_var:.1f}%")
            card.effect_sizes.append({"name": "累计方差解释率", "value": total_var})
        elif field(result, "variance_explained", "total_variance") is not None:
            card.warnings.append("请复核共同度和方差表，暂不解读累计解释率。")

    card.apa_text = "，".join(parts) + "。"
    card.plain_language_summary = "因素分析探索了量表的潜在结构，" + (f"发现 {n_factors} 个因子。" if n_factors else "结果待确认。")

    if loadings is not None:
        card.technical_notes.append("因子载荷矩阵已生成，建议检查各条目的载荷分布")


def _build_one_sample_ttest(card: AnalysisResultCard, output: dict):
    _t_summary(card, output, "one_sample")


def _build_spearman_corr(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("Spearman 秩相关分析未产生结果")
        return

    # runner 的 spearman_corr 产出相关矩阵（逐对 ρ/p/CI/n），走逐对卡
    if getattr(result, "corr_matrix", None) is not None and hasattr(result.corr_matrix, "iloc"):
        _build_corr_matrix_card(card, result, "Spearman", "r_s")
        return

    r_s = getattr(result, "r_s", None) or getattr(result, "rho", None) or getattr(result, "correlation", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    n = getattr(result, "n", None) or getattr(result, "sample_size", None)

    dvs = card.variables.get("dependent", ["变量1", "变量2"])
    var1 = dvs[0] if len(dvs) > 0 else "变量1"
    var2 = dvs[1] if len(dvs) > 1 else "变量2"

    if r_s is not None and p_val is not None:
        abs_r = abs(r_s)
        strength = "强" if abs_r > 0.5 else ("中等" if abs_r >= 0.3 else "弱")
        direction = "正" if r_s > 0 else "负"
        apa = f"Spearman 秩相关分析表明，{var1}与{var2}之间存在{strength}{direction}相关"
        apa += f"，r_s = {r_s:.3f}, p = {p_val:.3f}"
        if n is not None:
            apa += f", N = {n}"
        card.apa_text = apa + "。"
        card.effect_sizes.append({"name": "r_s", "value": float(r_s)})
        card.effect_sizes.append({"name": "r_s²", "value": float(r_s ** 2)})
        card.plain_language_summary = f"{var1}和{var2}之间呈{strength}{direction}相关关系（{'显著' if p_val < 0.05 else '不显著'}）。"
    else:
        card.warnings.append("Spearman 秩相关结果缺少关键统计量")


def _build_partial_corr(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("偏相关分析未产生结果")
        return

    if isinstance(getattr(result, "corr_matrix", None), pd.DataFrame):
        spearman = getattr(result, "test_type", "") == "partial_spearman"
        _build_corr_matrix_card(card, result, "Spearman 偏" if spearman else "Pearson 偏",
                                "ρ" if spearman else "r")
        return

    r_val = getattr(result, "r", None) or getattr(result, "partial_r", None) or getattr(result, "correlation", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    df = getattr(result, "df", None) or getattr(result, "dof", None)
    control_vars = getattr(result, "control_vars", None) or getattr(result, "covariates", None)

    dvs = card.variables.get("dependent", ["变量1", "变量2"])
    var1 = dvs[0] if len(dvs) > 0 else "变量1"
    var2 = dvs[1] if len(dvs) > 1 else "变量2"
    covariates = card.variables.get("covariates", [])

    if control_vars is None:
        control_vars = covariates
    control_str = ", ".join(control_vars) if control_vars else "控制变量"

    if r_val is not None and p_val is not None:
        apa = f"在控制{control_str}后，{var1}与{var2}的偏相关为 r = {r_val:.3f}, p = {p_val:.3f}"
        if df is not None:
            apa += f", df = {df}"
        card.apa_text = apa + "。"
        card.effect_sizes.append({"name": "partial r", "value": float(r_val)})
        card.plain_language_summary = f"控制{control_str}后，{var1}与{var2}的相关{'显著' if p_val < 0.05 else '不显著'}（偏相关 r = {r_val:.3f}）。"
    else:
        card.warnings.append("偏相关分析结果缺少关键统计量")


def _build_chi_square(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("卡方检验未产生结果")
        return

    def first(*names):
        for key in names:
            value = getattr(result, key, None)
            if value is not None:
                return value
        return None

    chi2 = first("chi_sq", "chi2", "chi_square", "statistic")
    p_val = first("p_value", "p")
    df = first("df", "dof")
    effect = first("effect_size", "cramers_v")
    gof = getattr(result, "test_type", "") == "gof" or output.get("test_type") == "chi_square_gof"
    name = first("effect_size_name") or ("Cohen's w" if gof else "Cramér's V")
    if chi2 is None or p_val is None:
        card.warnings.append("卡方检验结果缺少关键统计量")
        return
    if gof:
        label = "卡方拟合优度检验"
        summary = ("观测分布与期望分布差异显著" if p_val < .05 else "未发现观测分布与期望分布有显著差异")
    else:
        label = "卡方独立性检验"
        summary = ("变量之间存在显著关联" if p_val < .05 else "未发现变量之间有显著关联")
    df_text = f"({df})" if df is not None else ""
    apa = f"{label}显示，{summary}，χ²{df_text} = {chi2:.3f}, {group_p_text(p_val)}"
    if effect is not None:
        entry = {"name": name, "value": float(effect)}
        apa += f", {name} = {float(effect):.3f}"
        lo, hi = first("effect_size_ci_lower"), first("effect_size_ci_upper")
        if lo is not None and hi is not None:
            entry.update(ci_low=float(lo), ci_high=float(hi))
            apa += f", 95% CI [{lo:.3f}, {hi:.3f}]"
        card.effect_sizes.append(entry)
    else:
        card.warnings.append(f"缺少效应量（{name}），建议补充")
    if first("yates_corrected"):
        apa += "。检验采用 Yates 连续性校正，V 及其区间使用未校正的 Pearson χ²"
    if first("warning"):
        card.warnings.append(result.warning)
    card.apa_text = apa + "。"
    card.plain_language_summary = summary + "。"


def _use_latent_result(card, result):
    from src.analysis.cfa import CFAResult
    from src.analysis.sem import SEMResult
    from src.output.latent_summary import latent_summary
    if not isinstance(result, (CFAResult, SEMResult)):
        return False
    fit = result.fit_indices or {}
    if fit and "DoF" not in fit:
        return False
    card.apa_text = latent_summary(result)
    card.plain_language_summary = (getattr(result, "fallback_note", "")
                                   or getattr(result, "fit_summary_zh", "")
                                   or getattr(result, "fit_summary", "") or card.apa_text)
    for k in ("CFI", "TLI", "RMSEA", "SRMR"):
        if k in fit and isfinite(fit[k]):
            card.effect_sizes.append({"name": k, "value": float(fit[k])})
    card.warnings.extend(w for w in result.warnings if w not in card.warnings)
    if isinstance(result, SEMResult) and result.path_coefficients is not None:
        card.technical_notes.append(f"共估计 {len(result.path_coefficients)} 条路径")
    return True


def _build_cfa(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if _use_latent_result(card, result):
        return
    if not result:
        card.warnings.append("验证性因子分析未产生结果")
        return

    fit_indices = getattr(result, "fit_indices", None) or getattr(result, "fit", None)
    if fit_indices is None:
        # Try extracting individual attributes
        fit_indices = {}
        for key in ("chi2", "df", "chi2_df", "p", "chi2_p", "CFI", "TLI", "RMSEA", "SRMR",
                    "cfi", "tli", "rmsea", "srmr", "p_value"):
            val = getattr(result, key, None)
            if val is not None:
                fit_indices[key] = val

    if not fit_indices:
        card.warnings.append("验证性因子分析结果缺少拟合指标")
        return

    if isinstance(fit_indices, dict):
        chi2 = fit_indices.get("chi2", fit_indices.get("chi_square"))
        df = fit_indices.get("df", fit_indices.get("chi2_df"))
        p_val = fit_indices.get("p", fit_indices.get("p_value", fit_indices.get("chi2_p")))
        cfi = fit_indices.get("CFI", fit_indices.get("cfi"))
        tli = fit_indices.get("TLI", fit_indices.get("tli"))
        rmsea = fit_indices.get("RMSEA", fit_indices.get("rmsea"))
        srmr = fit_indices.get("SRMR", fit_indices.get("srmr"))
    else:
        card.warnings.append("拟合指标格式无法解析")
        return

    parts = ["验证性因子分析模型拟合指标："]
    if chi2 is not None and df is not None:
        chi_part = f"χ²({df}) = {chi2:.3f}"
        if p_val is not None:
            chi_part += f", p = {p_val:.3f}"
        parts.append(chi_part)
    if cfi is not None:
        parts.append(f"CFI = {cfi:.3f}")
        card.effect_sizes.append({"name": "CFI", "value": float(cfi)})
    if tli is not None:
        parts.append(f"TLI = {tli:.3f}")
        card.effect_sizes.append({"name": "TLI", "value": float(tli)})
    if rmsea is not None:
        parts.append(f"RMSEA = {rmsea:.3f}")
        card.effect_sizes.append({"name": "RMSEA", "value": float(rmsea)})
    if isinstance(srmr, Real) and isfinite(float(srmr)):
        if srmr == 0:
            # s1025-01 案A占位注记（s-srm-naming.md·D1025-nod#10选案）：
            # 显式标注占位身份，不冒充"完美拟合"实测；真实非零值原样展示。
            parts.append(f"SRMR = {srmr:.3f}（占位值：semopy 未提供 SRMR，不参与拟合判读）")
        else:
            parts.append(f"SRMR = {srmr:.3f}")
        card.effect_sizes.append({"name": "SRMR", "value": float(srmr)})

    card.apa_text = "，".join(parts) + "。"

    # Evaluate model fit
    fit_acceptable = True
    if cfi is not None and cfi < 0.90:
        fit_acceptable = False
    if rmsea is not None and rmsea > 0.08:
        fit_acceptable = False

    if fit_acceptable and (cfi is not None or rmsea is not None):
        card.plain_language_summary = "模型拟合可接受，验证性因子分析支持预设的因子结构。"
    else:
        card.plain_language_summary = "模型拟合不佳，建议修正模型或检查因子结构。"
        card.warnings.append("模型拟合不佳（CFI < 0.90 或 RMSEA > 0.08），建议修正")


def _build_sem(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if _use_latent_result(card, result):
        return
    if not result:
        card.warnings.append("结构方程模型未产生结果")
        return

    fit_indices = getattr(result, "fit_indices", None)
    if fit_indices is None:
        fit_indices = getattr(result, "fit", None)
    path_coefficients = getattr(result, "path_coefficients", None)
    if path_coefficients is None:
        path_coefficients = getattr(result, "paths", None)

    if fit_indices is None:
        fit_indices = {}
        for key in ("chi2", "df", "DoF", "p", "chi2 p-value", "CFI", "TLI", "RMSEA", "SRMR",
                    "cfi", "tli", "rmsea", "srmr", "p_value"):
            val = getattr(result, key, None)
            if val is not None:
                fit_indices[key] = val

    # Build fit indices part
    parts = ["结构方程模型（SEM）分析结果："]

    if isinstance(fit_indices, dict) and fit_indices:
        chi2 = fit_indices.get("chi2", fit_indices.get("chi_square"))
        df = fit_indices.get("df", fit_indices.get("DoF"))
        p_val = fit_indices.get("p", fit_indices.get("p_value", fit_indices.get("chi2 p-value")))
        cfi = fit_indices.get("CFI", fit_indices.get("cfi"))
        tli = fit_indices.get("TLI", fit_indices.get("tli"))
        rmsea = fit_indices.get("RMSEA", fit_indices.get("rmsea"))
        srmr = fit_indices.get("SRMR", fit_indices.get("srmr"))

        fit_parts = []
        if chi2 is not None and df is not None:
            chi_part = f"χ²({df}) = {chi2:.3f}"
            if p_val is not None:
                chi_part += f", p = {p_val:.3f}"
            fit_parts.append(chi_part)
        if cfi is not None:
            fit_parts.append(f"CFI = {cfi:.3f}")
            card.effect_sizes.append({"name": "CFI", "value": float(cfi)})
        if tli is not None:
            fit_parts.append(f"TLI = {tli:.3f}")
            card.effect_sizes.append({"name": "TLI", "value": float(tli)})
        if rmsea is not None:
            fit_parts.append(f"RMSEA = {rmsea:.3f}")
            card.effect_sizes.append({"name": "RMSEA", "value": float(rmsea)})
        if isinstance(srmr, Real) and isfinite(float(srmr)):
            if srmr == 0:
                # s1025-01 案A占位注记（同 CFA 卡）：占位 0.0 显式身份标注
                fit_parts.append(f"SRMR = {srmr:.3f}（占位值：semopy 未提供 SRMR，不参与拟合判读）")
            else:
                fit_parts.append(f"SRMR = {srmr:.3f}")
            card.effect_sizes.append({"name": "SRMR", "value": float(srmr)})

        if fit_parts:
            parts.append("拟合指标——" + "，".join(fit_parts))

        # Evaluate model fit
        fit_acceptable = True
        if cfi is not None and cfi < 0.90:
            fit_acceptable = False
        if rmsea is not None and rmsea > 0.08:
            fit_acceptable = False
        if not fit_acceptable:
            card.warnings.append("SEM 模型拟合不佳（CFI < 0.90 或 RMSEA > 0.08），建议修正")
    else:
        card.warnings.append("结构方程模型缺少拟合指标")

    # Path coefficients (support both pd.DataFrame from SEMResult and legacy list[dict])
    if path_coefficients is not None:
        path_parts = []
        if isinstance(path_coefficients, pd.DataFrame):
            if not path_coefficients.empty:
                for _, row in path_coefficients.iterrows():
                    from_var = row.get("自变量", row.get("from", row.get("predictor", "?")))
                    to_var = row.get("因变量", row.get("to", row.get("outcome", "?")))
                    beta_raw = row.get("β", row.get("beta", None))
                    if beta_raw is None or (isinstance(beta_raw, str) and beta_raw.strip() == "-"):
                        beta_raw = row.get("B", row.get("estimate", row.get("coef")))
                    p = row.get("p", row.get("p_value"))
                    try:
                        beta_val = float(beta_raw)
                    except (ValueError, TypeError):
                        beta_val = None
                    if beta_val is not None:
                        try:
                            p_num = float(p) if p is not None else None
                        except (ValueError, TypeError):
                            p_num = None
                        p_str = f"p = {p_num:.3f}" if p_num is not None else ""
                        path_parts.append(f"{from_var} → {to_var}: β = {beta_val:.3f}" + (f", {p_str}" if p_str else ""))
        elif hasattr(path_coefficients, '__iter__'):
            for path in path_coefficients:
                if isinstance(path, dict):
                    from_var = path.get("from", path.get("predictor", "?"))
                    to_var = path.get("to", path.get("outcome", "?"))
                    beta = path.get("beta", path.get("estimate", path.get("coef")))
                    p = path.get("p", path.get("p_value"))
                    if beta is not None:
                        p_str = f"p = {p:.3f}" if p is not None else ""
                        path_parts.append(f"{from_var} → {to_var}: β = {beta:.3f}" + (f", {p_str}" if p_str else ""))
        if path_parts:
            parts.append("路径系数——" + "；".join(path_parts))
            card.technical_notes.append(f"共估计 {len(path_parts)} 条路径")

    card.apa_text = "。".join(parts) + "。"
    card.plain_language_summary = "结构方程模型检验了变量间的假设路径关系。"


def _build_ave_cr(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("AVE/CR 分析未产生结果")
        return

    constructs = getattr(result, "constructs", None) or getattr(result, "factors", None)

    if not constructs or not hasattr(constructs, '__iter__'):
        card.warnings.append("AVE/CR 结果缺少构念数据")
        return

    parts = ["平均方差抽取量（AVE）与组合信度（CR）分析结果："]
    all_valid = True

    for construct in constructs:
        if isinstance(construct, dict):
            name = construct.get("name", "未知构念")
            ave = construct.get("AVE", construct.get("ave"))
            cr = construct.get("CR", construct.get("cr"))

            if ave is not None and cr is not None:
                valid = cr >= 0.7 and ave >= 0.5
                status = "良好" if valid else "不达标"
                parts.append(f"{name}：CR = {cr:.3f}, AVE = {ave:.3f}（{status}）")
                card.effect_sizes.append({"name": f"CR ({name})", "value": float(cr)})
                card.effect_sizes.append({"name": f"AVE ({name})", "value": float(ave)})
                if not valid:
                    all_valid = False
                    if cr < 0.7:
                        card.warnings.append(f"{name} 的组合信度 CR = {cr:.3f} < 0.70，聚合效度不足")
                    if ave < 0.5:
                        card.warnings.append(f"{name} 的 AVE = {ave:.3f} < 0.50，聚合效度不足")

    card.apa_text = "；".join(parts) + "。"
    if all_valid:
        card.plain_language_summary = "所有构念的聚合效度良好（CR ≥ 0.70 且 AVE ≥ 0.50）。"
    else:
        card.plain_language_summary = "部分构念的聚合效度未达标，建议检查测量模型。"


def _build_discriminant_validity(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("区分效度分析未产生结果")
        return

    htmt_matrix = getattr(result, "htmt_matrix", None) or getattr(result, "htmt", None)
    ave_sqrt_vs_corr = getattr(result, "ave_sqrt_vs_corr", None) or getattr(result, "fornell_larcker", None)

    if htmt_matrix is not None:
        # HTMT criterion
        parts = ["区分效度分析（HTMT 准则）结果："]
        all_pass = True

        if isinstance(htmt_matrix, dict):
            for pair, value in htmt_matrix.items():
                if isinstance(value, (int, float)):
                    status = "通过" if value < 0.85 else "未通过"
                    parts.append(f"{pair}: HTMT = {value:.3f}（{status}）")
                    if value >= 0.85:
                        all_pass = False
                        card.warnings.append(f"{pair} 的 HTMT = {value:.3f} ≥ 0.85，区分效度不足")
        elif hasattr(htmt_matrix, '__iter__'):
            for item in htmt_matrix:
                if isinstance(item, dict):
                    pair = item.get("pair", item.get("constructs", "?"))
                    value = item.get("htmt", item.get("value"))
                    if value is not None:
                        status = "通过" if value < 0.85 else "未通过"
                        parts.append(f"{pair}: HTMT = {value:.3f}（{status}）")
                        if value >= 0.85:
                            all_pass = False
                            card.warnings.append(f"{pair} 的 HTMT = {value:.3f} ≥ 0.85，区分效度不足")

        card.apa_text = "；".join(parts) + "。"
        if all_pass:
            card.plain_language_summary = "所有构念间的 HTMT 值均 < 0.85，区分效度良好。"
        else:
            card.plain_language_summary = "部分构念间区分效度不足（HTMT ≥ 0.85），建议合并或修正模型。"

    elif ave_sqrt_vs_corr is not None:
        # Fornell-Larcker criterion
        parts = ["区分效度分析（Fornell-Larcker 准则）结果："]
        all_pass = True

        if isinstance(ave_sqrt_vs_corr, dict):
            for construct, info in ave_sqrt_vs_corr.items():
                if isinstance(info, dict):
                    sqrt_ave = info.get("sqrt_ave", info.get("sqrt_AVE"))
                    max_corr = info.get("max_corr", info.get("max_correlation"))
                    if sqrt_ave is not None and max_corr is not None:
                        passed = sqrt_ave > max_corr
                        status = "通过" if passed else "未通过"
                        parts.append(f"{construct}: √AVE = {sqrt_ave:.3f}, 最大相关 = {max_corr:.3f}（{status}）")
                        if not passed:
                            all_pass = False
                            card.warnings.append(f"{construct} 的 √AVE < 与其他构念的最大相关，区分效度不足")

        card.apa_text = "；".join(parts) + "。"
        if all_pass:
            card.plain_language_summary = "Fornell-Larcker 准则满足，各构念区分效度良好。"
        else:
            card.plain_language_summary = "部分构念未满足 Fornell-Larcker 准则，区分效度不足。"
    else:
        card.warnings.append("区分效度分析缺少 HTMT 矩阵或 Fornell-Larcker 数据")
        card.apa_text = "区分效度分析数据不足，无法判定。"
        card.plain_language_summary = "缺少区分效度所需的数据，建议补充 HTMT 或 AVE/相关矩阵。"


def _build_hlm(card: AnalysisResultCard, output: dict):
    """多层线性模型（HLM / 混合效应模型）结果卡构建。"""
    result = output.get("result")
    if not result:
        card.warnings.append("多层线性模型未产生结果")
        return

    # Model type
    model_type = getattr(result, "model_type", None) or getattr(result, "hlm_type", "random_intercept")

    # Basic structure
    n_groups = getattr(result, "n_groups", None)
    if n_groups is None:
        n_groups = getattr(result, "groups", None)
    avg_group_size = getattr(result, "avg_group_size", None)
    if avg_group_size is None:
        avg_group_size = getattr(result, "mean_group_size", None)
    if avg_group_size is None:
        avg_group_size = getattr(result, "avg_cluster_size", None)
    group_var_name = getattr(result, "group_var", None) or getattr(result, "cluster_var", None)

    # ICC
    icc = getattr(result, "icc", None)
    if icc is None:
        icc = getattr(result, "intraclass_correlation", None)

    # Fixed effects (avoid `or` on pd.DataFrame which raises ValueError)
    fixed_effects = getattr(result, "fixed_effects", None)
    if fixed_effects is None:
        fixed_effects = getattr(result, "coefficients", None)

    # Random effects
    group_variance = getattr(result, "group_variance", None)
    if group_variance is None:
        group_variance = getattr(result, "random_intercept_var", None)
    if group_variance is None:
        group_variance = getattr(result, "random_effect_var", None)
    residual_variance = getattr(result, "residual_variance", None)
    if residual_variance is None:
        residual_variance = getattr(result, "residual_var", None)

    # Fit indices
    aic = getattr(result, "aic", None)
    if aic is None:
        aic = getattr(result, "AIC", None)
    bic = getattr(result, "bic", None)
    if bic is None:
        bic = getattr(result, "BIC", None)

    # OLS fallback flag
    ols_fallback = bool(
        getattr(result, "ols_fallback", False)
        or getattr(result, "used_ols", False)
        or (getattr(result, "is_mixedlm", None) is False)
    )

    # Variables
    dv = card.variables.get("dependent", ["因变量"])[0]
    # 2026-09-23（pd02）：旧写法 `a or b if cond else c` 里三元式优先级低于 `or`，
    # 无 covariates 时整式恒等于字面量 `"分组变量"`，`result.group_var`／`cluster_var` 被吞。
    # 加括号把「取值回退」收进 else 分支，使 group_var_name 无论有无 covariates 都优先生效。
    grouping = group_var_name or (
        card.variables.get("covariates", ["分组变量"])[0] if card.variables.get("covariates") else "分组变量"
    )

    # Build APA text
    model_type_zh = "随机截距模型" if "intercept" in str(model_type) else "随机斜率模型"
    if ols_fallback:
        model_type_zh = "OLS 近似" if getattr(result, "converged", True) else "仅空模型指标"
    dv = getattr(result, "response", None) or dv
    parts = [f"多层线性模型（{model_type_zh}）"]
    if getattr(result, "random_slopes", None):
        parts.append("随机斜率为 " + "、".join(result.random_slopes))
    if getattr(result, "n_total", None):
        parts.append(f"N = {result.n_total}")
    if getattr(result, "converged", True) is False:
        card.warnings.append("模型未收敛，请勿据此作推断。")

    if n_groups is not None:
        parts.append(f"分组变量 {grouping}（{n_groups} 组")
        if avg_group_size is not None:
            parts[-1] += f"，平均每组 {avg_group_size:.1f} 人"
        parts[-1] += "）"

    if icc is not None:
        icc_val = float(icc)
        parts.append(f"ICC = {icc_val:.3f}")
        card.effect_sizes.append({"name": "ICC", "value": icc_val})
        if icc_val < 0.05:
            card.warnings.append(f"ICC = {icc_val:.3f} 很低，组间差异微小，OLS 近似可能已足够")

    # Fixed effects reporting
    if fixed_effects is not None:
        fe_parts = []
        if isinstance(fixed_effects, pd.DataFrame):
            if not fixed_effects.empty:
                se_col = next((c for c in fixed_effects.columns if "标准误" in str(c) or str(c).lower() in ("se", "std_err")), None)
                t_col = next((c for c in fixed_effects.columns if "z值" in str(c) or "t值" in str(c) or str(c).lower() in ("z", "t", "t_value")), None)
                p_col = next((c for c in fixed_effects.columns if "p值" in str(c) or str(c).lower() in ("p", "p_value")), None)
                for _, row in fixed_effects.iterrows():
                    name = row.get("参数", row.get("name", row.get("term", "?")))
                    est = row.get("系数", row.get("estimate", row.get("coef", row.get("b"))))
                    if est is not None and pd.notna(est):
                        fe_str = f"{name}: b = {float(est):.3f}"
                        if se_col and pd.notna(row.get(se_col)):
                            fe_str += f", SE = {float(row[se_col]):.3f}"
                        if t_col and pd.notna(row.get(t_col)):
                            stat = "z" if str(t_col).lower().startswith("z") else "t"
                            fe_str += f", {stat} = {float(row[t_col]):.3f}"
                        if p_col and pd.notna(row.get(p_col)):
                            fe_str += ", " + group_p_text(float(row[p_col]))
                        fe_parts.append(fe_str)
        elif isinstance(fixed_effects, dict):
            for name, info in fixed_effects.items():
                if isinstance(info, dict):
                    est = info.get("estimate", info.get("coef", info.get("b")))
                    se = info.get("se", info.get("SE", info.get("std_err")))
                    t_val = info.get("t", info.get("t_value"))
                    p_val = info.get("p", info.get("p_value"))
                    if est is not None:
                        fe_str = f"{name}: b = {est:.3f}"
                        if se is not None:
                            fe_str += f", SE = {se:.3f}"
                        if t_val is not None:
                            fe_str += f", t = {t_val:.3f}"
                        if p_val is not None:
                            fe_str += f", p = {p_val:.3f}"
                        fe_parts.append(fe_str)
                elif isinstance(info, (int, float)):
                    fe_parts.append(f"{name}: b = {info:.3f}")
        elif hasattr(fixed_effects, '__iter__'):
            for fe in fixed_effects:
                if isinstance(fe, dict):
                    name = fe.get("name", fe.get("term", "?"))
                    est = fe.get("estimate", fe.get("coef", fe.get("b")))
                    se = fe.get("se", fe.get("SE"))
                    t_val = fe.get("t", fe.get("t_value"))
                    p_val = fe.get("p", fe.get("p_value"))
                    if est is not None:
                        fe_str = f"{name}: b = {est:.3f}"
                        if se is not None:
                            fe_str += f", SE = {se:.3f}"
                        if t_val is not None:
                            fe_str += f", t = {t_val:.3f}"
                        if p_val is not None:
                            fe_str += f", p = {p_val:.3f}"
                        fe_parts.append(fe_str)
        if fe_parts:
            parts.append("固定效应——" + "；".join(fe_parts))

    # Random effects reporting
    re_parts = []
    if group_variance is not None and not ols_fallback:
        re_parts.append(f"随机截距方差 = {group_variance:.4f}（SD = {group_variance**0.5:.4f}）")
    if residual_variance is not None and not ols_fallback:
        re_parts.append(f"残差方差 = {residual_variance:.4f}（SD = {residual_variance**0.5:.4f}）")
    if re_parts:
        parts.append("随机效应——" + "；".join(re_parts))

    # Fit indices
    fit_parts = []
    if aic is not None:
        fit_parts.append(f"AIC = {aic:.1f}")
    if bic is not None:
        fit_parts.append(f"BIC = {bic:.1f}")
    r2_m = getattr(result, "r2_marginal", None)
    r2_c = getattr(result, "r2_conditional", None)
    if r2_m is not None and r2_c is not None:
        fit_parts.append(f"R²m = {float(r2_m):.3f}, R²c = {float(r2_c):.3f}")
        card.effect_sizes.append({"name": "R²m (边际)", "value": float(r2_m)})
        card.effect_sizes.append({"name": "R²c (条件)", "value": float(r2_c)})
    lrt_chi2 = getattr(result, "lrt_chi2", None)
    lrt_df = getattr(result, "lrt_df", None)
    lrt_p = getattr(result, "lrt_p", None)
    if lrt_chi2 is not None and lrt_df is not None and lrt_p is not None:
        fit_parts.append(f"固定效应 LRT Δχ²({int(lrt_df)}) = {float(lrt_chi2):.3f}, {group_p_text(float(lrt_p))}")
    if fit_parts:
        parts.append("模型拟合——" + "，".join(fit_parts))

    if ols_fallback:
        card.warnings.append("未获得正式的混合模型估计，请核对原拟合提示。")
    elif getattr(result, "warning", ""):
        card.warnings.append(str(result.warning))

    card.apa_text = "。".join(parts) + "。"

    # Plain language summary
    if icc is not None:
        icc_pct = float(icc) * 100
        card.plain_language_summary = (
            f"在{dv}的总变异中，约 {icc_pct:.1f}% 可归因于{grouping}间的差异"
            f"（{model_type_zh}）。"
        )
    else:
        card.plain_language_summary = f"多层线性模型分析了{dv}在不同{grouping}间的变异来源。"

    # Warnings
    if n_groups is not None and n_groups < 10:
        card.warnings.append(f"分组数仅 {n_groups}，建议至少 20 组以保证随机效应估计稳定")
    if avg_group_size is not None and avg_group_size < 5:
        card.warnings.append(f"平均组大小仅 {avg_group_size:.1f}，组内样本过少可能影响估计精度")


def _build_manova(card: AnalysisResultCard, output: dict):
    """多元方差分析（MANOVA）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("MANOVA 未产生结果")
        return

    from src.output.manova_summary import manova_summary, primary_row
    card.apa_text = manova_summary(result, variables=card.variables)
    card.plain_language_summary = card.apa_text.rsplit("。", 2)[0] + "。"
    label, row = primary_row(result)
    value = row.get("统计量", row.get("Value"))
    if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        card.effect_sizes.append({"name": label, "value": float(value)})
    for attr in ("missing_warning", "warning"):
        if note := getattr(result, attr, ""):
            card.warnings.append(note)
    if getattr(result, "univariate_tests", None) is not None:
        card.technical_notes.append("逐项检验采用与联合模型相同的观测和协变量，p 值未校正多重比较。")


def _build_icc(card: AnalysisResultCard, output: dict):
    """组内相关系数（ICC）独立评分者一致性结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("ICC 分析未产生结果")
        return

    icc_val = getattr(result, "icc_value", None)
    if icc_val is None:
        icc_val = getattr(result, "alpha", None)
    icc_type = getattr(result, "icc_type", "ICC2") or "ICC2"
    ci_lo = getattr(result, "ci_lower", None)
    ci_hi = getattr(result, "ci_upper", None)
    n_cases = getattr(result, "n_cases", None)
    n_items = getattr(result, "n_items", None)

    if isinstance(icc_val, Real) and isfinite(float(icc_val)):
        val = float(getattr(result, "estimate", icc_val))
        label = getattr(result, "confidence_label", "95%")
        design = getattr(result, "agreement_design", "")
        level = "优秀" if val >= 0.90 else ("良好" if val >= 0.75 else ("中等" if val >= 0.50 else "偏低"))
        apa = f"组内相关系数（{icc_type}）= {val:.3f}"
        if isinstance(ci_lo, Real) and isinstance(ci_hi, Real) and isfinite(float(ci_lo)) and isfinite(float(ci_hi)):
            apa += f"，{label} CI [{float(ci_lo):.3f}, {float(ci_hi):.3f}]"
        if n_items is not None and n_cases is not None:
            apa += f"（{n_items} 位评分者，N = {n_cases}）"
        if design:
            apa += f"，{design}"
        apa += f"。按点估计判断，一致性{level}。"
        if getattr(result, "warning", ""):
            card.warnings.append(result.warning)
        card.apa_text = apa
        eff = {"name": str(icc_type), "value": val}
        if isinstance(ci_lo, Real) and isinstance(ci_hi, Real) and isfinite(float(ci_lo)) and isfinite(float(ci_hi)):
            eff.update(ci_low=float(ci_lo), ci_high=float(ci_hi), confidence_label=label)
        card.effect_sizes.append(eff)
        card.plain_language_summary = f"多位评分者的一致性为 {val:.3f}（{level}）。"
        if val < 0.50 and not getattr(result, "warning", ""):
            card.warnings.append("ICC < 0.50，评分者一致性偏低，建议核对评分标准或增加培训。")
    else:
        card.warnings.append("ICC 结果缺少有效估计值")


def _build_friedman(card: AnalysisResultCard, output: dict):
    """Friedman 非参数重复测量检验专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("Friedman 检验未产生结果")
        return

    stat = getattr(result, "statistic", None)
    p_val = getattr(result, "p_value", None)
    w_val = getattr(result, "effect_size", None)
    dvs = card.variables.get("dependent", ["条件"])

    if stat is not None and p_val is not None:
        summary = getattr(result, "group_stats", None)
        df = (len(summary) - 1 if isinstance(summary, pd.DataFrame) and len(summary) >= 3
              else len(dvs) - 1 if len(dvs) >= 3 else None)
        symbol = f"χ²({df})" if df is not None else "χ²"
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Friedman 检验结果显示，多个重复测量条件间差异{sig}，{symbol} = {float(stat):.3f}, {group_p_text(p_val)}"
        if isinstance(summary, pd.DataFrame) and "N" in summary and len(summary):
            apa += f"，N = {int(summary['N'].iloc[0])}"
        if w_val is not None and isfinite(float(w_val)):
            apa += f", Kendall's W = {float(w_val):.3f}"
            card.effect_sizes.append({"name": "Kendall's W", "value": float(w_val)})
        card.apa_text = apa + "。"
        if getattr(result, "warning", ""):
            card.warnings.append(result.warning)
        card.plain_language_summary = (
            f"不同测量条件下的秩次差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}（非参数检验）。"
        )
    else:
        card.warnings.append("Friedman 检验结果缺少关键统计量")


def _build_common_method_bias(card: AnalysisResultCard, output: dict):
    """共同方法偏差（Harman + ULMC）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("共同方法偏差检验未产生结果")
        return

    first_pct = getattr(result, "harman_first_factor_pct", None)
    harman_pass = getattr(result, "harman_pass", True)
    card.apa_text = getattr(result, "apa_text_zh", "") or ""
    if first_pct is not None:
        card.effect_sizes.append({"name": "Harman 首因子方差解释率(%)", "value": float(first_pct)})
    d_cfi = getattr(result, "delta_cfi", None)
    d_rmsea = getattr(result, "delta_rmsea", None)
    if d_cfi is not None:
        card.effect_sizes.append({"name": "ULMC ΔCFI", "value": float(d_cfi)})
    if d_rmsea is not None:
        card.effect_sizes.append({"name": "ULMC ΔRMSEA", "value": float(d_rmsea)})

    ulmc_pass = getattr(result, "ulmc_pass", None)
    from .cmv import harman_pct
    lines = []
    if first_pct is not None:
        lines.append(f"第一主成分解释率为 {harman_pct(first_pct)}%，"
                     f"{'低于' if harman_pass else '达到或超过'} 40% 参考线。")
    if ulmc_pass is not None:
        lines.append("加入方法因子后，两项拟合变化均低于参考线。" if ulmc_pass
                     else "加入方法因子后，至少一项拟合变化达到参考线。")
    elif getattr(result, "ulmc_requested", False):
        lines.append("ULMC 模型比较未完成。")
    lines.append("这些指标不能单独证明或排除共同方法偏差，请结合数据来源和测量时点判断。")
    card.plain_language_summary = "".join(lines)
    for w in getattr(result, "warnings", []) or []:
        card.technical_notes.append(w)


def _build_serial_mediation(card: AnalysisResultCard, output: dict):
    """链式中介（PROCESS Model 6）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("链式中介分析未产生结果")
        return

    from src.output.mediation_summary import chain_verdict, mediation_summary, valid_intervals
    from .mediation_share import share_note
    if getattr(result, "missing_warning", ""):
        card.warnings.append(result.missing_warning)
    rows = valid_intervals(result)
    card.apa_text = mediation_summary(result)
    for row in rows:
        eff_name = row["效应"]
        beta, lo, hi = row["β"], row["CI下限"], row["CI上限"]
        card.effect_sizes.append({
            "name": eff_name, "value": float(beta), "ci_low": float(lo), "ci_high": float(hi),
        })
    if len(rows) != 4 or len(rows) != len(result.bootstrap_ci):
        card.plain_language_summary = "部分或全部路径的区间无法计算，请复核数据或重新分析。"
        card.warnings.append(card.plain_language_summary)
        return
    card.plain_language_summary = chain_verdict(result)
    if reason := getattr(result, "proportion_reason", ""):
        card.warnings.append(share_note(reason))
        card.plain_language_summary += share_note(reason)


def _build_moderated_mediation(card: AnalysisResultCard, output: dict):
    """有调节的中介（PROCESS Model 7/8/14/15/58/59）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("有调节的中介分析未产生结果")
        return

    from src.output.conditional_summary import conditional_summary, conditional_verdict, index_estimate
    if getattr(result, "missing_warning", ""):
        card.warnings.append(result.missing_warning)
    card.apa_text = conditional_summary(result)
    card.plain_language_summary = conditional_verdict(result)
    estimate = index_estimate(result)
    if estimate is None:
        card.warnings.append(card.plain_language_summary)
    else:
        card.effect_sizes.append(estimate)


def _build_measurement_invariance(card: AnalysisResultCard, output: dict):
    """多组 CFA 测量不变性专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("测量不变性检验未产生结果")
        return

    card.apa_text = getattr(result, "apa_text_zh", "") or ""
    highest = getattr(result, "highest_level", "未通过")
    card.plain_language_summary = f"多组 CFA 测量不变性检验最高通过「{highest}」水平。"
    comp = getattr(result, "comparison_table", None)
    if isinstance(comp, pd.DataFrame) and not comp.empty:
        for _, row in comp.iterrows():
            cfi = row.get("CFI")
            if isinstance(cfi, Real) and isfinite(float(cfi)):
                card.effect_sizes.append({"name": f"{row['模型']} CFI", "value": float(cfi)})
    for w in getattr(result, "warnings", []) or []:
        card.warnings.append(w)


def _build_meta_analysis(card: AnalysisResultCard, output: dict):
    """元分析专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("元分析未产生结果")
        return
    if hasattr(result, "full_precision"):
        result = result.full_precision()
    label = getattr(result, "ci_label", "95% CI")
    eff = getattr(result, "pooled_effect", None)
    lo = getattr(result, "ci_lower", None)
    hi = getattr(result, "ci_upper", None)
    p_val = getattr(result, "p_value", None)
    i2 = getattr(result, "i_squared", None)
    k = getattr(result, "k", None)
    if eff is not None and lo is not None and hi is not None:
        card.apa_text = (
            f"元分析（{str(getattr(result, 'tau_method', None) or getattr(result, 'model', 'random')).upper()} 模型，k = {k}）汇总效应量为 "
            f"{group_number(eff)}，{label} {group_interval(lo, hi)}，"
            f"z = {float(getattr(result, 'z_value', 0.0)):.3f}, {group_p_text(p_val) if p_val is not None else 'p 未计算'}，"
            f"异质性检验 Q({getattr(result, 'q_df', 0)}) = {float(getattr(result, 'q_statistic', 0.0)):.3f}, "
            f"I² = {float(i2 or 0.0):.1f}%。"
        )
        if getattr(result, "input_confidence", None) is not None:
            card.apa_text += f"各研究的标准误由原始 {100*result.input_confidence:g}% 双侧正态区间换算。"
        card.effect_sizes.append({
            "name": f"汇总效应 ({getattr(result, 'effect_type', 'd')})",
            "confidence_label": label.removesuffix(" CI"),
            "value": float(eff), "ci_low": float(lo), "ci_high": float(hi),
        })
        if i2 is not None:
            card.effect_sizes.append({"name": "I² (%)", "value": float(i2)})
        card.plain_language_summary = (
            f"共合并 {k} 项研究，综合效应量为 {group_number(eff)}（I² = {float(i2 or 0.0):.1f}%）。"
        )
        card.warnings.extend(getattr(result, "diagnostics", ()))
        egger = getattr(result, "egger_test", None)
        if isinstance(egger, dict) and egger.get("bias_detected"):
            card.warnings.append(f"Egger 检验显著（{group_p_text(egger['p'])}），提示漏斗图可能不对称，请核对研究差异与发表偏倚。")
    else:
        card.warnings.append("元分析结果缺少汇总效应量")


def _build_clpm(card: AnalysisResultCard, output: dict):
    """交叉滞后面板模型（CLPM / RI-CLPM）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("交叉滞后模型未产生结果")
        return
    card.apa_text = getattr(result, "apa_text_zh", "") or ""
    fit = getattr(result, "fit_indices", {}) or {}
    for k in ("CFI", "TLI", "RMSEA", "SRMR"):
        if k in fit:
            card.effect_sizes.append({"name": k, "value": float(fit[k])})
    card.plain_language_summary = f"已完成 {getattr(result, 'subtype', 'CLPM')} 纵向双向预测分析（N = {getattr(result, 'n_obs', 0)}）。"
    for w in getattr(result, "warnings", []) or []:
        card.technical_notes.append(w)


def _build_lgcm(card: AnalysisResultCard, output: dict):
    """潜增长曲线模型（LGCM）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("潜增长曲线模型未产生结果")
        return
    card.apa_text = getattr(result, "apa_text_zh", "") or ""
    fit = getattr(result, "fit_indices", {}) or {}
    for k in ("CFI", "TLI", "RMSEA", "SRMR"):
        if k in fit:
            card.effect_sizes.append({"name": k, "value": float(fit[k])})
    card.plain_language_summary = f"已完成 {getattr(result, 'n_waves', 0)} 波次潜增长曲线分析（N = {getattr(result, 'n_obs', 0)}）。"
    for note in getattr(result, "warnings", []) or []:
        card.technical_notes.append(note)



def _generic_card(card: AnalysisResultCard, output: dict):
    """通用 fallback：从 result 属性中提取基本信息。"""
    result = output.get("result")
    if result:
        card.technical_notes.append(f"结果对象类型: {type(result).__name__}")


_CARD_BUILDERS = {
    "descriptive": _build_descriptive,
    "independent_ttest": _build_independent_ttest,
    "paired_ttest": _build_paired_ttest,
    "one_way_anova": _build_one_way_anova,
    "pearson_correlation": _build_pearson_corr,
    "pearson_corr": _build_pearson_corr,
    "point_biserial": _build_point_biserial,
    "multiple_regression": _build_multiple_regression,
    "repeated_anova": _build_repeated_anova,
    "repeated_measures_anova": _build_repeated_anova,
    "mediation": _build_mediation,
    "serial_mediation": _build_serial_mediation,
    "moderation": _build_moderation,
    "moderated_mediation": _build_moderated_mediation,
    "cronbach_alpha": _build_cronbach_alpha,
    "two_way_anova": _build_two_way_anova,
    "factorial_anova": _build_two_way_anova,
    "mixed_anova": _build_mixed_anova,
    "ancova": _build_ancova,
    "manova": _build_manova,
    "icc": _build_icc,
    "mann_whitney": _build_mann_whitney,
    "mann_whitney_u": _build_mann_whitney,
    "wilcoxon": _build_wilcoxon,
    "wilcoxon_signed_rank": _build_wilcoxon,
    "kruskal_wallis": _build_kruskal_wallis,
    "friedman": _build_friedman,
    "hierarchical_regression": _build_hierarchical_regression,
    "logistic_regression": _build_logistic_regression,
    "binary_logistic": _build_logistic_regression,
    "mcdonalds_omega": _build_mcdonalds_omega,
    "omega": _build_mcdonalds_omega,
    "efa": _build_efa,
    "exploratory_factor_analysis": _build_efa,
    "one_sample_ttest": _build_one_sample_ttest,
    "spearman_corr": _build_spearman_corr,
    "spearman_correlation": _build_spearman_corr,
    "partial_corr": _build_partial_corr,
    "partial_correlation": _build_partial_corr,
    "chi_square": _build_chi_square,
    "chi_square_test": _build_chi_square,
    "cfa": _build_cfa,
    "confirmatory_factor_analysis": _build_cfa,
    "sem": _build_sem,
    "structural_equation_model": _build_sem,
    "ave_cr": _build_ave_cr,
    "discriminant_validity": _build_discriminant_validity,
    "common_method_bias": _build_common_method_bias,
    "measurement_invariance": _build_measurement_invariance,
    "hlm": _build_hlm,
    "hierarchical_linear_model": _build_hlm,
    "mixed_effects": _build_hlm,
    "meta_analysis": _build_meta_analysis,
    "clpm": _build_clpm,
    "lgcm": _build_lgcm,
}
