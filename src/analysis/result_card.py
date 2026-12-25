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
from typing import Any, Optional

import pandas as pd

from .method_catalog import get_card_builder_id, resolve_method_id
from .effect_size_ci import fisher_z_ci
from .regression import RegressionResult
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
                part = f"{e['name']}={e['value']:.3f}"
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

    return card


# ---------------------------------------------------------------------------
# Method-specific builders
# ---------------------------------------------------------------------------

def _build_descriptive(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    desc_df = output.get("descriptive")

    if desc_df is not None and isinstance(desc_df, pd.DataFrame):
        card.tables.append({"name": "描述统计", "data": desc_df.to_dict()})
        n = int(desc_df.iloc[0].get("count", 0)) if "count" in desc_df.columns else 0
        vars_list = card.variables.get("dependent", [])
        card.apa_text = f"对{len(vars_list)}个变量进行了描述统计分析（N={n}）。"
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
    """相关矩阵结果的逐对结果卡：每对给出 r、p、95% CI、n（数值源=correlation 矩阵自身）。"""
    corr_matrix = result.corr_matrix
    p_matrix = getattr(result, "p_matrix", None)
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
            s += ", 原始 p < .0001" if pr["p"] < .0001 else f", 原始 p = {pr['p']:.4f}"
        if pr["ci_low"] is not None:
            s += f", 95% CI [{pr['ci_low']:.3f}, {pr['ci_high']:.3f}]"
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
    mediators = card.variables.get("covariates", ["M"])
    x = ivs[0] if ivs else "X"
    y = dvs[0] if dvs else "Y"
    m = mediators[0] if mediators else "M"

    if indirect is not None:
        sig = ""
        if ci_lower is not None and ci_upper is not None:
            sig = "显著" if (ci_lower > 0 or ci_upper < 0) else "不显著"
        apa = f"中介效应分析中，{m}在{x}与{y}之间的中介效应{sig}"
        apa += f"，间接效应 ab = {indirect:.4f}"
        if ci_lower is not None and ci_upper is not None:
            apa += f", 95% CI [{ci_lower:.4f}, {ci_upper:.4f}]"
        if direct is not None:
            apa += f"；直接效应 c' = {direct:.4f}"
        if total is not None:
            apa += f"；总效应 c = {total:.4f}"
        card.apa_text = apa + "。"
        card.effect_sizes.append({"name": "间接效应 ab", "value": float(indirect)})
        if total and total != 0:
            ratio = abs(indirect / total)
            card.effect_sizes.append({"name": "中介效应占比", "value": float(ratio)})
            card.plain_language_summary = f"{x}与{y}的总效应中，约 {ratio*100:.1f}% 通过{m}传递。"
        else:
            card.plain_language_summary = f"间接效应 ab = {indirect:.4f}。"
    else:
        card.warnings.append("中介效应分析结果缺少间接效应统计量")


def _build_moderation(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("调节效应分析未产生结果")
        return

    interaction_b = getattr(result, "interaction_b", None) or getattr(result, "interaction_coef", None)
    interaction_p = getattr(result, "interaction_p", None)
    r2_change = getattr(result, "r2_change", None) or getattr(result, "delta_r2", None)
    f_change = getattr(result, "f_change", None)

    ivs = card.variables.get("independent", ["X"])
    dvs = card.variables.get("dependent", ["Y"])
    moderators = card.variables.get("covariates", ["W"])
    x = ivs[0] if ivs else "X"
    y = dvs[0] if dvs else "Y"
    w = moderators[0] if moderators else "W"

    if interaction_b is not None:
        sig = ""
        if interaction_p is not None:
            sig = "显著" if interaction_p < 0.05 else "不显著"
        apa = f"调节效应分析表明，{w}对{x}与{y}关系的调节作用{sig}"
        apa += f"，交互项 b = {interaction_b:.4f}"
        if interaction_p is not None:
            apa += f", p = {interaction_p:.3f}"
        if r2_change is not None:
            apa += f", ΔR² = {r2_change:.4f}"
            card.effect_sizes.append({"name": "ΔR²", "value": float(r2_change)})
        card.apa_text = apa + "。"
        card.plain_language_summary = f"{w}{'显著调节' if sig == '显著' else '未显著调节'}{x}与{y}的关系。"
    else:
        card.warnings.append("调节效应分析结果缺少交互项统计量")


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
        level = "良好" if alpha >= 0.8 else ("可接受" if alpha >= 0.7 else "偏低")
        apa = f"Cronbach's α 信度分析结果为 α = {alpha:.3f}"
        if n_items is not None:
            apa += f"（{n_items} 个题项）"
        if n_cases is not None:
            apa += f"，有效 N = {n_cases}"
        apa += f"，内部一致性{level}"
        card.apa_text = apa + "。"
        effect = {"name": "Cronbach's α", "value": float(alpha)}
        lo, hi = getattr(result, "ci_lower", None), getattr(result, "ci_upper", None)
        if all(isinstance(bound, Real) and isfinite(bound) for bound in (lo, hi)):
            effect.update(ci_low=float(lo), ci_high=float(hi))
        card.effect_sizes.append(effect)
        card.plain_language_summary = f"量表信度为 {alpha:.3f}，{'达到' if alpha >= 0.7 else '未达到'}可接受标准（0.70）。"
        if getattr(result, "warning", ""):
            card.warnings.append(result.warning)
        elif alpha < 0.7:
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

    parts = [f"双因素方差分析结果表明："]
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

    f_val = getattr(result, "f_statistic", None) or getattr(result, "F", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    eta2 = getattr(result, "eta_squared", None) or getattr(result, "partial_eta2", None)
    adj_means = getattr(result, "adjusted_means", None)

    dv = card.variables.get("dependent", ["因变量"])[0]
    iv = card.variables.get("independent", ["分组变量"])[0]
    covariates = card.variables.get("covariates", ["协变量"])

    if f_val is not None and p_val is not None:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"协方差分析（控制{', '.join(covariates)}后）结果表明，调整后{iv}各组在{dv}上的差异{sig}"
        apa += f"，F = {f_val:.3f}, p = {p_val:.3f}"
        if eta2 is not None:
            apa += f", η²p = {eta2:.3f}"
            card.effect_sizes.append({"name": "η²p", "value": float(eta2)})
        card.apa_text = apa + "。"
        card.plain_language_summary = f"在控制了{', '.join(covariates)}的影响后，{iv}各组在{dv}上的调整后差异{'显著' if p_val < 0.05 else '不显著'}。"
    else:
        card.warnings.append("协方差分析结果缺少关键统计量")

    if adj_means is not None:
        card.technical_notes.append("已计算调整后均值（校正协变量影响）")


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

    dv = card.variables.get("dependent", ["因变量"])[0]

    if w_val is not None and p_val is not None and 0 <= p_val <= 1:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Wilcoxon 符号秩检验结果表明，前后测差异{sig}"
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
        card.plain_language_summary = f"两次测量在{dv}上的差异{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}（非参数配对检验）。"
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
    ivs = card.variables.get("independent", ["预测变量"])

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

    chi2 = getattr(result, "chi2", None) or getattr(result, "model_chi2", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    pseudo_r2 = getattr(result, "pseudo_r2", None) or getattr(result, "nagelkerke_r2", None)
    accuracy = getattr(result, "accuracy", None) or getattr(result, "classification_accuracy", None)
    odds_ratios = getattr(result, "odds_ratios", None) or getattr(result, "OR", None)

    dv = card.variables.get("dependent", ["因变量"])[0]
    ivs = card.variables.get("independent", ["预测变量"])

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
        for field in fields:
            value = getattr(result, field, None)
            if isinstance(value, Real) and isfinite(value):
                return float(value)
        return None

    omega = finite_stat("omega_value", "omega", "omega_total")
    omega_h = finite_stat("omega_hierarchical", "omega_h")
    n_items = getattr(result, "n_items", None) or getattr(result, "num_items", None)
    # ReliabilityResult.alpha 存储当前方法的主指标，不能充当独立的 α 估计。
    alpha = finite_stat("cronbach_alpha")

    if omega is not None:
        level = "良好" if omega >= 0.8 else ("可接受" if omega >= 0.7 else "偏低")
        apa = f"McDonald's ω 信度分析结果为 ω = {omega:.3f}"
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
        card.apa_text = apa + "。"
        effect = {"name": "McDonald's ω", "value": omega}
        lo, hi = finite_stat("ci_lower"), finite_stat("ci_upper")
        if lo is not None and hi is not None and lo < hi:
            effect.update(ci_low=lo, ci_high=hi)
        card.effect_sizes.append(effect)
        card.plain_language_summary = f"量表综合信度为 {omega:.3f}，{'达到' if omega >= 0.7 else '未达到'}可接受标准（0.70）。"
        if omega < 0.7:
            card.warnings.append("McDonald's ω 低于 0.70，建议检查量表结构")
    else:
        card.warnings.append("McDonald's ω 结果缺少 ω 值")


def _build_efa(card: AnalysisResultCard, output: dict):
    result = output.get("result")
    if not result:
        card.warnings.append("探索性因素分析未产生结果")
        return

    kmo = getattr(result, "kmo", None) or getattr(result, "kmo_value", None)
    bartlett_p = getattr(result, "bartlett_p", None) or getattr(result, "bartlett_pvalue", None)
    n_factors = getattr(result, "n_factors", None) or getattr(result, "num_factors", None)
    variance_explained = getattr(result, "variance_explained", None) or getattr(result, "total_variance", None)
    loadings = getattr(result, "loadings", None) or getattr(result, "factor_loadings", None)

    parts = ["探索性因素分析（EFA）结果："]

    if kmo is not None:
        kmo_level = "优秀" if kmo >= 0.9 else ("良好" if kmo >= 0.8 else ("中等" if kmo >= 0.7 else ("勉强" if kmo >= 0.6 else "不适合")))
        parts.append(f"KMO = {kmo:.3f}（{kmo_level}）")
        card.effect_sizes.append({"name": "KMO", "value": float(kmo)})
        if kmo < 0.6:
            card.warnings.append("KMO 值过低，数据可能不适合进行因素分析")

    if bartlett_p is not None:
        sig = "显著" if bartlett_p < 0.05 else "不显著"
        parts.append(f"Bartlett 球形检验{sig}（p = {bartlett_p:.4f}）")
        if bartlett_p >= 0.05:
            card.warnings.append("Bartlett 检验不显著，变量间可能缺乏足够相关")

    if n_factors is not None:
        parts.append(f"提取 {n_factors} 个因子")
        if variance_explained is not None:
            total_var = variance_explained if isinstance(variance_explained, (int, float)) else sum(variance_explained)
            parts.append(f"累计解释方差 {total_var:.1f}%")
            card.effect_sizes.append({"name": "累计方差解释率", "value": float(total_var)})

    card.apa_text = "，".join(parts) + "。"
    card.plain_language_summary = f"因素分析探索了量表的潜在结构，" + (f"发现 {n_factors} 个因子。" if n_factors else "结果待确认。")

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
        sig = "显著" if p_val < 0.05 else "不显著"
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

    chi2 = getattr(result, "chi2", None) or getattr(result, "chi_square", None) or getattr(result, "statistic", None)
    p_val = getattr(result, "p_value", None) or getattr(result, "p", None)
    df = getattr(result, "df", None) or getattr(result, "dof", None)
    cramers_v = getattr(result, "cramers_v", None) or getattr(result, "effect_size", None)

    ivs = card.variables.get("independent", ["变量"])
    dvs = card.variables.get("dependent", ["变量"])

    if chi2 is not None and p_val is not None:
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"卡方检验结果显示，变量间关联{sig}"
        if df is not None:
            apa += f"，χ²({df}) = {chi2:.3f}, p = {p_val:.3f}"
        else:
            apa += f"，χ² = {chi2:.3f}, p = {p_val:.3f}"
        if cramers_v is not None:
            v = float(cramers_v)
            v_level = "大" if v > 0.5 else ("中" if v >= 0.3 else ("小" if v >= 0.1 else "微弱"))
            apa += f", Cramér's V = {v:.3f}（效应量{v_level}）"
            card.effect_sizes.append({"name": "Cramér's V", "value": v})
        card.apa_text = apa + "。"
        card.plain_language_summary = f"变量间的关联{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}。"
    else:
        card.warnings.append("卡方检验结果缺少关键统计量")

    if not card.effect_sizes:
        card.warnings.append("缺少效应量（Cramér's V），建议补充")


def _build_cfa(card: AnalysisResultCard, output: dict):
    result = output.get("result")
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
    ivs = card.variables.get("independent", ["预测变量"])
    # 2026-09-23（pd02）：旧写法 `a or b if cond else c` 里三元式优先级低于 `or`，
    # 无 covariates 时整式恒等于字面量 `"分组变量"`，`result.group_var`／`cluster_var` 被吞。
    # 加括号把「取值回退」收进 else 分支，使 group_var_name 无论有无 covariates 都优先生效。
    grouping = group_var_name or (
        card.variables.get("covariates", ["分组变量"])[0] if card.variables.get("covariates") else "分组变量"
    )

    # Build APA text
    model_type_zh = "随机截距模型" if "intercept" in str(model_type) else "随机斜率模型"
    parts = [f"多层线性模型（{model_type_zh}）分析结果："]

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
                            fe_str += f", t = {float(row[t_col]):.3f}"
                        if p_col and pd.notna(row.get(p_col)):
                            fe_str += f", p = {float(row[p_col]):.3f}"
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
    if group_variance is not None:
        re_parts.append(f"组间方差 = {group_variance:.4f}（SD = {group_variance**0.5:.4f}）")
    if residual_variance is not None:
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
        fit_parts.append(f"LRT Δχ²({int(lrt_df)}) = {float(lrt_chi2):.3f}, p = {float(lrt_p):.4f}")
    if fit_parts:
        parts.append("模型拟合——" + "，".join(fit_parts))

    if ols_fallback:
        parts.append("（注：因 ICC 过低已退化为 OLS 近似）")
        card.warnings.append("模型已 fallback 到 OLS 近似（ICC 过低，多层结构意义不大）")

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

    mv = getattr(result, "multivariate_tests", None)
    dvs = card.variables.get("dependent", ["因变量组"])
    iv = (card.variables.get("independent") or ["分组变量"])[0]
    wilks_val = getattr(result, "wilks_lambda", None)
    p_val = getattr(result, "p_value", None)
    f_val = getattr(result, "f_value", None)
    eta2 = getattr(result, "partial_eta_sq", None)

    if isinstance(mv, pd.DataFrame) and not mv.empty:
        # 优先提取 Wilks' Lambda 行
        row = mv.iloc[0]
        for _, r in mv.iterrows():
            if "wilks" in str(r.iloc[0]).lower():
                row = r
                break
        if wilks_val is None:
            for c in ("统计量", "Value", "Wilks' λ", "value"):
                if c in row and pd.notna(row[c]):
                    try:
                        wilks_val = float(row[c])
                        break
                    except (TypeError, ValueError):
                        pass
        if f_val is None:
            for c in ("F", "F Value", "f"):
                if c in row and pd.notna(row[c]):
                    try:
                        f_val = float(row[c])
                        break
                    except (TypeError, ValueError):
                        pass
        if p_val is None:
            for c in ("p", "Pr > F", "p_value"):
                if c in row and pd.notna(row[c]):
                    try:
                        p_val = float(row[c])
                        break
                    except (TypeError, ValueError):
                        pass

    parts = [f"多元方差分析（MANOVA）检验了{iv}对多元因变量（{', '.join(dvs)}）的联合效应"]
    if wilks_val is not None:
        parts.append(f"Wilks' Λ = {wilks_val:.3f}")
        card.effect_sizes.append({"name": "Wilks' Λ", "value": float(wilks_val)})
    if f_val is not None:
        parts.append(f"F = {f_val:.3f}")
    if p_val is not None:
        parts.append(f"p = {p_val:.4f}")
    if eta2 is not None:
        parts.append(f"η²p = {eta2:.3f}")
        card.effect_sizes.append({"name": "η²p", "value": float(eta2)})

    card.apa_text = "，".join(parts) + "。"
    if p_val is not None:
        card.plain_language_summary = (
            f"{iv}对多个因变量的综合影响{'达到统计显著水平' if p_val < 0.05 else '未达到统计显著水平'}。"
        )
    else:
        card.plain_language_summary = f"已完成{iv}对多个因变量的多元方差分析。"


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
        val = float(icc_val)
        level = "优秀" if val >= 0.90 else ("良好" if val >= 0.75 else ("中等" if val >= 0.50 else "偏低"))
        apa = f"组内相关系数（{icc_type}）= {val:.3f}"
        if isinstance(ci_lo, Real) and isinstance(ci_hi, Real) and isfinite(float(ci_lo)) and isfinite(float(ci_hi)):
            apa += f"，95% CI [{float(ci_lo):.3f}, {float(ci_hi):.3f}]"
        if n_items is not None and n_cases is not None:
            apa += f"（{n_items} 位评分者，N = {n_cases}）"
        apa += f"，评分者一致性{level}（Koo & Li, 2016）。"
        card.apa_text = apa
        eff = {"name": str(icc_type), "value": val}
        if isinstance(ci_lo, Real) and isinstance(ci_hi, Real) and isfinite(float(ci_lo)) and isfinite(float(ci_hi)):
            eff.update(ci_low=float(ci_lo), ci_high=float(ci_hi))
        card.effect_sizes.append(eff)
        card.plain_language_summary = f"多位评分者的一致性为 {val:.3f}（{level}）。"
        if val < 0.50:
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
        df = max(1, len(dvs) - 1)
        sig = "显著" if p_val < 0.05 else "不显著"
        apa = f"Friedman 检验结果显示，多个重复测量条件间差异{sig}，χ²({df}) = {float(stat):.3f}, p = {float(p_val):.4f}"
        if w_val is not None and isfinite(float(w_val)):
            apa += f", Kendall's W = {float(w_val):.3f}"
            card.effect_sizes.append({"name": "Kendall's W", "value": float(w_val)})
        card.apa_text = apa + "。"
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
    overall_ok = harman_pass and (ulmc_pass is not False)
    card.plain_language_summary = (
        "共同方法偏差检验未发现严重偏差，可继续后续结构关系分析。"
        if overall_ok
        else "共同方法偏差指标偏高，建议采用多源/多时点数据或在讨论中说明局限。"
    )
    for w in getattr(result, "warnings", []) or []:
        card.technical_notes.append(w)


def _build_serial_mediation(card: AnalysisResultCard, output: dict):
    """链式中介（PROCESS Model 6）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("链式中介分析未产生结果")
        return

    bci = getattr(result, "bootstrap_ci", None)
    parts = ["链式中介效应分析（PROCESS Model 6）结果："]
    if isinstance(bci, pd.DataFrame) and not bci.empty:
        for _, row in bci.iterrows():
            eff_name = str(row.get("效应", ""))
            beta = row.get("β")
            lo = row.get("CI下限")
            hi = row.get("CI上限")
            if beta is not None and lo is not None and hi is not None:
                parts.append(f"{eff_name}: β = {float(beta):.3f}, 95% CI [{float(lo):.3f}, {float(hi):.3f}]")
                card.effect_sizes.append({
                    "name": eff_name, "value": float(beta), "ci_low": float(lo), "ci_high": float(hi),
                })
    card.apa_text = "；".join(parts) + "。"
    card.plain_language_summary = getattr(result, "warning", "") or "已完成链式中介路径与对比检验。"


def _build_moderated_mediation(card: AnalysisResultCard, output: dict):
    """有调节的中介（PROCESS Model 7/8/14/15/58/59）专用结果卡。"""
    result = output.get("result")
    if not result:
        card.warnings.append("有调节的中介分析未产生结果")
        return

    imm = getattr(result, "imm_table", None)
    parts = ["有调节的中介效应分析（PROCESS）结果："]
    if isinstance(imm, pd.DataFrame) and not imm.empty:
        row = imm.iloc[0]
        label = str(row.get("指标", "IMM"))
        est = float(row.get("估计值", 0.0))
        lo = float(row.get("CI下限", 0.0))
        hi = float(row.get("CI上限", 0.0))
        parts.append(f"{label} = {est:.3f}, 95% Bootstrap CI [{lo:.3f}, {hi:.3f}]")
        card.effect_sizes.append({"name": label, "value": est, "ci_low": lo, "ci_high": hi})
    card.apa_text = "；".join(parts) + "。"
    card.plain_language_summary = getattr(result, "warning", "") or "已完成有调节的中介效应检验。"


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
    eff = getattr(result, "pooled_effect", None)
    lo = getattr(result, "ci_lower", None)
    hi = getattr(result, "ci_upper", None)
    p_val = getattr(result, "p_value", None)
    i2 = getattr(result, "i_squared", None)
    k = getattr(result, "k", None)
    if eff is not None and lo is not None and hi is not None:
        card.apa_text = (
            f"元分析（{str(getattr(result, 'model', 'random')).upper()} 模型，k = {k}）汇总效应量为 "
            f"{float(eff):.3f}，95% CI [{float(lo):.3f}, {float(hi):.3f}]，"
            f"z = {float(getattr(result, 'z_value', 0.0)):.3f}, p = {float(p_val or 0.0):.4f}；"
            f"异质性检验 Q({getattr(result, 'q_df', 0)}) = {float(getattr(result, 'q_statistic', 0.0)):.3f}, "
            f"I² = {float(i2 or 0.0):.1f}%。"
        )
        card.effect_sizes.append({
            "name": f"汇总效应 ({getattr(result, 'effect_type', 'd')})",
            "value": float(eff), "ci_low": float(lo), "ci_high": float(hi),
        })
        if i2 is not None:
            card.effect_sizes.append({"name": "I² (%)", "value": float(i2)})
        card.plain_language_summary = (
            f"共合并 {k} 项独立研究，综合效应量为 {float(eff):.3f}（I² = {float(i2 or 0.0):.1f}%）。"
        )
        egger = getattr(result, "egger_test", None)
        if isinstance(egger, dict) and egger.get("bias_detected"):
            card.warnings.append(f"Egger 检验显著（p = {egger['p']:.4f}），提示可能存在发表偏倚，请核对剪补法结果。")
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
