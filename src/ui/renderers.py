"""Streamlit 渲染辅助函数 — 结果表、图表、导出"""
import logging
import math
import streamlit as st
import pandas as pd

from src.analysis.group_sample import group_p_text, group_number, group_interval
from src.analysis.ttest import TTestResult
from src.analysis.regression import RegressionResult
from src.analysis.advanced import AdvancedResult
from src.analysis.data_quality import LISTWISE_NOTE, imputation_audit, listwise_audit, preview_listwise_missing
from src.analysis.anova import ANOVAResult
from src.analysis.correlation import CorrResult
from src.analysis.chi_square import ChiSquareResult
from src.analysis.reliability import ReliabilityResult
from src.analysis.cfa import CFAResult
from src.analysis.logistic_regression import LogisticResult
from src.analysis.sem import SEMResult
from src.analysis.hlm import HLMResult
from src.analysis.cmv import CMVResult
from src.analysis.invariance import InvarianceResult
from src.analysis.meta_analysis import MetaResult
from src.analysis.longitudinal import LongitudinalResult
from src.analysis.thresholds import (
    CFA as _TH_CFA,
    RMSEA as _TH_RMSEA,
    SRMR as _TH_SRMR,
    TLI as _TH_TLI,
)
from src.analysis.validity import ValidityResult
from src.questionnaire.ai_content_review import AIItemReviewResult
from src.visualization.charts import build_result_charts
from src.visualization.paper_export import (
    to_paper_png, KaleidoMissingError, get_palette_label,
)
from src.utils.friendly_errors import render_friendly_error
from src.ui.wizard_artifacts import collection_changed
from src.output.html_report import build_analysis_html
from src.output.correlation_audit import correlation_audit_rows, correlation_display_matrix
from src.output.result_tables import analysis_tables, csv_tables, excel_tables
from src.utils.export_naming import export_filename

logger = logging.getLogger(__name__)


def render_missingness_preflight(df: pd.DataFrame, selected_columns: list | None):
    if not df.columns.is_unique:
        st.warning("存在重名列，请先将列名改为唯一名称。")
        return
    preview = preview_listwise_missing(df, selected_columns)
    st.markdown("#### 运行前：检查缺失数据")
    cols = st.columns(3)
    cols[0].metric("当前数据行数", preview.input_rows)
    cols[1].metric("预处理排除", preview.input_rows - preview.retained_rows)
    cols[2].metric("预处理后保留", preview.retained_rows)
    st.caption(
        "默认：任一数值列有缺失，就在计算前排除该行。"
        "这是预处理后的行数，不是检验最终的 N；例如，缺少分组的行还可能在检验时排除。"
    )
    if preview.input_rows and preview.retained_rows == 0:
        st.warning("默认规则会排除所有行。请检查原始表中的缺失数据。")
    if preview.excluded_only_outside_selection:
        st.warning(
            f"其中 {preview.excluded_only_outside_selection} 行仅因未选中的数值列有缺失而被排除。"
            "请核对这些列是否应该参与预处理。"
        )
    if preview.missing_by_column:
        with st.expander("查看哪些数值列有缺失"):
            missing = sorted(preview.audit["columns"], key=lambda r: -r["missing"])
            st.dataframe([{"输入表列号": r["position"], "数值列": df.columns[r["position"] - 1],
                           "缺失行数": r["missing"], "仅此列缺失": r["alone"]} for r in missing],
                         width="stretch", hide_index=True)
            st.caption("同一行可能有多列缺失，表内计数不能相加。")


def render_preprocessing_record(output: dict):
    """只显示分析时的处理记录，防止当前工作区换表后混入新数据。"""
    meta = output.get("missing_meta") or {}
    if not isinstance(meta, dict) or meta.get("failed") or not meta.get("description_zh"):
        return
    exclusions = listwise_audit(meta)
    if exclusions and meta["listwise_audit"].get("outside_only"):
        count = meta["listwise_audit"]["outside_only"]
        st.info(f"预处理排除的 {meta['rows_removed']} 行中，有 {count} 行只在计划未列出的数值列中出现缺失。"
                "下方记录可按输入表列号核对。")
    with st.expander("缺失值处理记录", expanded=bool(meta.get("unfilled_cells"))):
        st.text(meta["description_zh"])
        for title, table in exclusions.items():
            st.text(title)
            st.dataframe(table, hide_index=True, width="stretch")
        if exclusions:
            st.caption(LISTWISE_NOTE)
        audit = imputation_audit(meta)
        if not audit.empty:
            st.dataframe(audit, hide_index=True, width="stretch")
            st.caption("按单元格计数。越界值先转缺失，再参与待填充计数。")
        st.caption("预处理后保留的行数可能与检验最终使用的样本量不同。")


def render_assumption(r, label: str):
    icon = "✅" if r.passed else "⚠"
    st.text(f"{icon} {label}: {r.message_zh}")
    if r.suggested_action:
        st.caption(f"   → {r.suggested_action}")


# ===========================================================================
# Phase 1.3 — 路由建议横幅 + 事后样本量建议
# ===========================================================================

def render_routing_banner(output: dict, df=None, on_apply=None):
    """渲染假设违反路由横幅（仅显示建议；切换需用户主动点击）。

    业界惯例（R afex / pingouin / JASP / SPSS）：跨族不静默切换。
    n<20 / n>5000 时禁用切换按钮（小/大样本假设检验不可信）。

    Args:
        output: run_analysis 返回的字典。
        df: 当前数据，仅用于点击应用时调起新检验（可选）。
        on_apply: 点击"按建议改跑"时的回调；签名 on_apply(new_test_type)；
            None 时只显示信息不渲染按钮。
    """
    routing = output.get("routing")
    if not routing:
        return

    has_sugg = routing.get("has_suggestion", False)
    hard_ok = routing.get("hard_route_allowed", True)
    reasons = routing.get("reasons", [])
    sugg_zh = routing.get("suggested_test_zh", "")
    sugg = routing.get("suggested_test", "")
    n = routing.get("sample_size", 0)

    # 没有建议且 hard_route_allowed=True → 不显示
    if not has_sugg and hard_ok:
        return

    if has_sugg:
        st.warning(
            f"⚠ **检测到假设违反 → 推荐改用「{sugg_zh}」**\n\n"
            + "\n".join(f"- {r}" for r in reasons)
            + "\n\n_本系统不会自动切换检验（业界惯例）。如确认理论上恰当，请点击下方按钮改跑。_"
        )
    if not hard_ok:
        hr_reason = routing.get("hard_route_reason", "")
        st.info(f"ℹ {hr_reason}")

    if has_sugg and hard_ok and on_apply is not None:
        if st.button(
            f"按建议改跑：{sugg_zh}",
            key=f"_route_apply_{sugg}_{n}",
            help="点击后将以建议的检验重新分析（不会修改原结果，但当前界面将更新）。",
        ):
            on_apply(sugg)


def render_post_hoc_power(output: dict):
    """渲染事后样本量建议（仅 power<0.80 时；不显示 achieved_power 数值）。

    Hoenig & Heisey 2001：post-hoc observed power 是循环论证 anti-pattern；
    仅显示 n_needed_for_080，并附 footnote 警示"非证据强度解读"。
    """
    ph = output.get("post_hoc_power")
    if not ph:
        return

    if ph.get("needs_more_n"):
        n_obs = ph.get("observed_n", 0)
        n_need = ph.get("n_needed_for_080", 0)
        eff = ph.get("observed_effect", 0.0)
        eff_name = ph.get("observed_effect_name", "")
        footnote = ph.get("footnote", "")
        st.info(
            f"💡 **样本量建议**：当前 n={n_obs}，"
            f"若想以 0.80 把握检出该效应（{eff_name}={eff}），"
            f"建议样本量 n≈{n_need}。\n\n"
            f"_{footnote}_"
        )
    elif ph.get("skipped_reason"):
        # 已达 0.80 时给一个简短确认（可选展示）
        with st.expander("样本量评估"):
            st.caption(ph["skipped_reason"])
            st.caption(ph.get("footnote", ""))


def _render_correlation_result(result: CorrResult):
    has_holm = result.uses_holm
    star_p = "Holm 校正后的 p" if has_holm else "未校正的 p"
    st.caption(f"显著性星号按{star_p}标记：\\* < .05，\\*\\* < .01，\\*\\*\\* < .001。")
    display = correlation_display_matrix(result.corr_matrix, result.sig_mask)
    st.dataframe(display, width="stretch")

    audit = correlation_audit_rows(result)
    if audit.empty:
        return
    n_min, n_max = audit["使用 N"].min(), audit["使用 N"].max()
    if n_min == n_max:
        st.caption(f"各变量对使用的样本量：N = {n_min}。")
    else:
        st.caption(f"各变量对使用的样本量不同：N = {n_min}–{n_max}。")
    with st.expander("逐对核对：样本量、p 值与置信区间"):
        st.caption(
            "N 是参与该变量对计算的行数，按缺失值处理后的数据计。"
            "原始 p 未校正；区间为 Fisher-z 近似，空白表示无法估计。"
        )
        st.dataframe(
            audit, hide_index=True, width="stretch",
            column_config={
                name: st.column_config.NumberColumn(format="%.3f")
                for name in ("相关系数", f"{result.confidence_label} CI 下限", f"{result.confidence_label} CI 上限") if name in audit
            },
        )
        st.download_button(
            "下载逐对明细 CSV", csv_tables({"逐对相关结果": audit}, sections=False),
            file_name=export_filename("相关分析核查", "csv", title="导出"), mime="text/csv", on_click="ignore",
        )


def render_result_table(result):
    if isinstance(result, TTestResult):
        if record := result.sample_record():
            unit = "对完整测量" if result.test_type == "paired" else "行"
            st.caption(f"进入检验 {record['进入检验']} 行，实际使用 {record['实际使用']} {unit}。"
                       f"其中缺少分组 {record['缺少分组']} 行，测量缺失或非数值 {record['测量缺失或非数值']} 行。")
        if result.group_stats is not None:
            st.dataframe(result.group_stats, width="stretch")
        r_cols = st.columns(5)
        r_cols[0].metric("t", f"{result.t_statistic:.3f}")
        r_cols[1].metric("df", f"{result.df:.2f}")
        r_cols[2].metric("p", group_p_text(result.p_value, 4).removeprefix("p ").removeprefix("= "))
        r_cols[3].metric("均值差", group_number(result.mean_diff))
        r_cols[4].metric(result.effect_size_name, f"{result.effect_size:.3f}")
        st.text(f"均值差（{result.comparison or '按结果表顺序'}）的 {result.confidence_label} 置信区间 "
                f"{group_interval(result.ci_lower, result.ci_upper)}")
        if result.is_welch:
            st.caption("Welch 检验的区间对应均值差，合并标准差的 Cohen's d 仅报告点估计。")
        if result.is_welch and not result.assumption_equal_var:
            st.caption("无法计算 Levene 方差齐性检验，已采用 Welch t 检验。")
        if result.assumption_equal_var:
            eq = result.assumption_equal_var
            if not eq.get("passed", True):
                st.warning(f"Levene：F={eq['statistic']}, p={eq['p_value']} — 方差不齐，已使用Welch校正。")

    elif isinstance(result, RegressionResult):
        st.caption("回归系数（含截距及所有预测变量）")
        _regression_table(result.coef_table)
        if result.block_tests is not None:
            st.caption("各变量块的模型变化")
            _regression_table(result.block_tests)
        if result.vif_table is not None:
            st.caption("方差膨胀因子")
            _regression_table(result.vif_table)
        if result.warning:
            st.warning(result.warning)

    elif isinstance(result, ANOVAResult):
        if result.test_type == "one_way":
            method = "Welch 单因素方差分析" if result.is_welch else "单因素方差分析"
            st.caption(f"{method}，{group_p_text(float(result.table.iloc[0]['p']), 4)}（α = .05）")
        table = result.table
        if result.test_type == "one_way":
            table = table.copy()
            for field in ("SS", "MS"):
                if field in table:
                    table[field] = table[field].map(group_number)
        st.dataframe(table, width="stretch")
        st.metric(result.effect_size_name, f"{result.effect_size:.4f}")
        if result.post_hoc is not None and not result.post_hoc.empty:
            if result.test_type == "one_way":
                method = "Games-Howell" if result.is_welch else "Tukey HSD"
                st.caption(f"事后多重比较（{method}）")
            else:
                st.caption("事后多重比较")
            st.dataframe(result.post_hoc, width="stretch")
        if result.is_welch:
            st.caption("已采用 Welch 方差分析。η² 按原始平方和计算，仅报告点估计。")
        elif result.assumption_homogeneity and not result.assumption_homogeneity.get("passed", True):
            st.warning("⚠ 方差齐性假设未满足。建议 Welch ANOVA 或 Kruskal-Wallis。")

    elif isinstance(result, CorrResult):
        _render_correlation_result(result)

    elif getattr(result, "test_type", None) in ("manova", "mancova"):
        from src.output.manova_summary import manova_tables
        for note in (result.missing_warning, result.warning):
            if note:
                st.warning(note)
        st.caption("逐项检验与联合模型使用相同的样本。逐项 p 值未校正，仅供探索。")
        for title, table in manova_tables(result).items():
            st.caption(title)
            st.dataframe(table, width="stretch", hide_index=True)

    elif isinstance(result, AdvancedResult) and result.test_type == "ancova":
        from src.output.result_tables import result_tables

        for note in (result.missing_warning, result.warning):
            if note:
                st.warning(note)
        st.caption("使用各组共同的回归斜率。均值区间为逐组区间，不能代替组间差异检验。")
        for title, frame in result_tables(result).items():
            st.caption(title)
            st.dataframe(frame, width="stretch", hide_index=True)

    elif isinstance(result, AdvancedResult) and result.test_type == "mediation":
        from src.output.mediation_summary import interval_info, interval_table

        if result.missing_warning:
            st.warning(result.missing_warning)
        intervals = interval_table(result)
        if intervals is not None:
            level, method = interval_info(result)
            st.caption(f"间接效应与 {level} Bootstrap {method}区间。Bootstrap n 为有效次数。")
            st.dataframe(intervals, width="stretch", hide_index=True)
        with st.expander("路径系数和模型摘要"):
            for table in (result.coef_table, result.model_summary):
                # 回归系数表含不适用的横线，Arrow 不支持同一列混用文本与数值。
                st.dataframe(table.astype("string").fillna(""), width="stretch", hide_index=True)

    elif isinstance(result, AdvancedResult) and result.test_type in ("serial_mediation", "moderated_mediation", "moderation"):
        _render_process_advanced(result)

    elif isinstance(result, ChiSquareResult):
        st.dataframe(result.contingency_table, width="stretch")
        r_cols = st.columns(4)
        r_cols[0].metric("χ²", f"{result.chi_sq:.3f}")
        r_cols[1].metric("df", str(result.df))
        r_cols[2].metric("p", group_p_text(result.p_value).removeprefix("p ").removeprefix("= "))
        # 显示效应量 + 95% CI（Phase 1.3 新增）
        es_text = f"{result.effect_size:.3f}"
        if (result.effect_size_ci_lower is not None
                and result.effect_size_ci_upper is not None):
            es_text += (
                f"\n95% CI [{result.effect_size_ci_lower:.3f}, "
                f"{result.effect_size_ci_upper:.3f}]"
            )
        r_cols[3].metric(result.effect_size_name, es_text)
        if result.yates_corrected:
            st.caption("检验采用 Yates 连续性校正，V 及其区间使用未校正的 Pearson χ²。")
        if result.warning:
            st.warning(result.warning)

    elif isinstance(result, ReliabilityResult):
        _render_reliability(result)

    elif isinstance(result, LogisticResult):
        from src.output.logistic_summary import direction_text, logistic_tables
        st.info(direction_text(result))
        st.caption(f"样本内正确率 {result.accuracy:.1%}，多数类基线 {result.baseline_accuracy:.1%}。未评估样本外表现。")
        for title, frame in logistic_tables(result).items():
            if title == "回归提示":
                st.warning(result.warning)
                continue
            st.caption(title)
            st.dataframe(frame.astype("string").fillna(""), width="stretch", hide_index=title != "分类表")

    elif isinstance(result, CFAResult):
        _render_cfa(result)

    elif isinstance(result, SEMResult):
        _render_sem(result)

    elif isinstance(result, HLMResult):
        _render_hlm(result)

    elif isinstance(result, CMVResult):
        _render_cmv(result)

    elif isinstance(result, InvarianceResult):
        _render_invariance(result)

    elif isinstance(result, MetaResult):
        _render_meta_analysis(result)

    elif isinstance(result, LongitudinalResult):
        _render_longitudinal(result)

    elif isinstance(result, ValidityResult):
        _render_validity(result)

    elif isinstance(result, AIItemReviewResult):
        _render_ai_item_review(result)


def _regression_table(table: pd.DataFrame):
    # 列配置仅影响显示，保留数值列的排序与导出精度。
    config = {
        name: st.column_config.NumberColumn(format="%.6g")
        for name in table.select_dtypes(include="float").columns
    }
    st.dataframe(table, column_config=config, width="stretch", hide_index=True)


def _render_reliability(r: ReliabilityResult):
    """渲染信度结果：主指标 + CI + 题目/因子明细表"""
    sym_map = {
        "cronbach_alpha": "α",
        "split_half": "SB-r",
        "mcdonald_omega": "ω",
        "composite_reliability": "各因子 CR 均值",
        "icc": f"ICC ({r.icc_type})" if r.icc_type else "ICC",
        "test_retest": "r",
        "cohens_kappa": "κ",
        "fleiss_kappa": "Fleiss' κ",
    }
    sym = sym_map.get(r.test_type, "值")
    if not r.is_estimable:
        st.warning(f"{sym} 无法估计，请核对有效作答和测量变异。")
        return
    if r.agreement_design:
        st.caption(r.agreement_design)
        if r.kappa_weights and r.category_order:
            st.caption(" → ".join(map(str, r.category_order)))
    if r.bootstrap_requested:
        st.caption(f"有效重抽 {r.bootstrap_valid}/{r.bootstrap_requested} 次，随机种子 {r.bootstrap_seed}。")
    cols = st.columns(4 if r.has_interval else 2)
    def number(value):
        if r.test_type in ("test_retest", "split_half", "cronbach_alpha", "mcdonald_omega"):
            from src.analysis.reliability import retest_text

            return retest_text(value)
        return f"{value:.3f}"

    cols[0].metric(sym, number(r.estimate if r.test_type in ("test_retest", "split_half", "cronbach_alpha", "mcdonald_omega") else r.alpha))
    if r.has_interval:
        cols[1].metric(f"{r.confidence_label} CI 下限", number(r.ci_lower))
        cols[2].metric(f"{r.confidence_label} CI 上限", number(r.ci_upper))
    else:
        st.caption("本次分析未估计置信区间。")
    cols[-1].metric("样本量", str(r.n_cases))

    if r.test_type == "composite_reliability" and r.cr_per_factor:
        st.caption("**各因子组合信度：**")
        cr_df = pd.DataFrame([
            {"因子": f, "CR": cr, "评估": "✅ 合格" if cr >= 0.70 else "⚠ 偏低"}
            for f, cr in r.cr_per_factor.items()
        ])
        st.dataframe(cr_df, width="stretch")
        if r.item_stats is not None:
            st.caption("**因子载荷明细：**")
            st.dataframe(r.item_stats, width="stretch")
    elif r.item_stats is not None:
        st.caption("**题目分析：**")
        st.dataframe(r.item_stats, width="stretch")

    if r.warning:
        st.warning(r.warning)


def _render_cfa(r: CFAResult):
    """渲染 CFA：拟合卡片 + 载荷表 + AVE/CR per-factor + HTMT 矩阵"""
    if r.is_fallback:
        st.warning(r.fallback_note)
        if r.loadings is not None:
            st.dataframe(r.loadings, width="stretch")
        return

    if r.chi2_df > 0 and all(math.isfinite(x) for x in (r.cfi, r.tli, r.rmsea)):
        # 拟合指标卡片（阈值统一引自 src.analysis.thresholds 单源）
        fit_cols = st.columns(4)
        fit_cols[0].metric(
            "CFI", f"{r.cfi:.3f}",
            delta="≥.95 良好" if r.cfi >= _TH_CFA.good else ("≥.90 可接受" if r.cfi >= _TH_CFA.acceptable else "偏低"),
        )
        fit_cols[1].metric(
            "TLI", f"{r.tli:.3f}",
            delta="≥.95 良好" if r.tli >= _TH_TLI.good else ("≥.90 可接受" if r.tli >= _TH_TLI.acceptable else "偏低"),
        )
        fit_cols[2].metric(
            "RMSEA", f"{r.rmsea:.3f}",
            delta="≤.05 良好" if r.rmsea <= _TH_RMSEA.good else ("≤.08 可接受" if r.rmsea <= _TH_RMSEA.acceptable else "偏高"),
            delta_color="inverse",
        )
        if r.srmr is not None and math.isfinite(float(r.srmr)):
            srmr_cut = f"{_TH_SRMR.good:.2f}".lstrip("0")
            fit_cols[3].metric(
                "SRMR", f"{r.srmr:.3f}",
                delta=f"≤{srmr_cut} 良好" if r.srmr <= _TH_SRMR.good else "偏高",
                delta_color="inverse",
            )
        else:
            fit_cols[3].metric("SRMR", "—", delta="不可用", delta_color="off")

        has_rmsea_ci = "RMSEA 90% CI (LB)" in (r.fit_indices or {})
        sub_cols = st.columns(4 if has_rmsea_ci else 3)
        sub_cols[0].metric("χ²", f"{r.chi2:.3f}")
        sub_cols[1].metric("df", str(r.chi2_df))
        sub_cols[2].metric("p", f"{r.chi2_p:.4f}")
        if has_rmsea_ci:
            sub_cols[3].metric("RMSEA 90% CI", f"[{r.rmsea_ci_lower:.3f}, {r.rmsea_ci_upper:.3f}]")

    if r.fit_summary_zh:
        if r.fit_good:
            st.success(r.fit_summary_zh)
        elif r.fit_acceptable:
            st.info(r.fit_summary_zh)
        else:
            st.warning(r.fit_summary_zh)

    # 因子载荷
    if r.loadings is not None and not r.loadings.empty:
        st.caption("**标准化因子载荷：**")
        st.dataframe(r.loadings, width="stretch")

    # AVE / CR per factor
    if r.ave_per_factor or r.cr_per_factor:
        rows = []
        for f in (r.ave_per_factor or {}).keys():
            ave = (r.ave_per_factor or {}).get(f, None)
            cr = (r.cr_per_factor or {}).get(f, None)
            rows.append({
                "因子": f,
                "AVE": ave if ave is not None else "-",
                "AVE 评估": ("✅" if ave is not None and ave >= 0.50 else "⚠") if ave is not None else "-",
                "CR": cr if cr is not None else "-",
                "CR 评估": ("✅" if cr is not None and cr >= 0.70 else "⚠") if cr is not None else "-",
            })
        if rows:
            st.caption("**聚合效度（AVE）与组合信度（CR）：**")
            st.dataframe(pd.DataFrame(rows), width="stretch")

    # Fornell-Larcker 矩阵
    if r.fl_matrix is not None and not r.fl_matrix.empty:
        st.caption("**Fornell-Larcker 区分效度矩阵**（对角线为 √AVE，下三角为因子相关；带 ⚠ 表示违例）：")
        st.dataframe(r.fl_matrix, width="stretch")

    # HTMT 矩阵
    if r.htmt_matrix is not None and not r.htmt_matrix.empty:
        st.caption("**HTMT 矩阵**（异质-单质特征比，>0.85 警告）：")
        try:
            st.dataframe(r.htmt_matrix.style.applymap(_htmt_color, subset=pd.IndexSlice[:, r.htmt_matrix.columns[1:]]),
                         width="stretch")
        except Exception as exc:
            logger.debug("_render_cfa: 静默回退 %s", exc)
            st.dataframe(r.htmt_matrix, width="stretch")

    # 因子协方差
    if r.factor_cov is not None and not r.factor_cov.empty:
        st.caption("**因子间协方差/相关：**")
        st.dataframe(r.factor_cov, width="stretch")

    if r.warnings:
        for w in r.warnings:
            st.warning(w)


def _render_process_advanced(r: AdvancedResult):
    """渲染调节效应（含 JN）、链式中介（Model 6）与有调节的中介（PROCESS）。"""
    if r.missing_warning:
        st.caption(r.missing_warning)
    if r.warning:
        if r.warning.startswith("✅"):
            st.success(r.warning)
        else:
            st.warning(r.warning)
    if r.imm_table is not None and not r.imm_table.empty:
        st.caption("**有调节的中介指数（IMM）**" if "IMM" in str(r.effect_size_name) else "**条件间接效应差**")
        st.dataframe(r.imm_table.astype("string").fillna(""), width="stretch", hide_index=True)
    if r.conditional_indirect is not None and not r.conditional_indirect.empty:
        st.caption(f"**不同调节变量水平下的条件间接效应（{100*r.confidence_level:g}% Bootstrap CI）**")
        st.dataframe(r.conditional_indirect.astype("string").fillna(""), width="stretch", hide_index=True)
    elif r.bootstrap_ci is not None and not r.bootstrap_ci.empty:
        st.caption("**Bootstrap 间接效应区间：**")
        st.dataframe(r.bootstrap_ci.astype("string").fillna(""), width="stretch", hide_index=True)
    if r.contrasts is not None and not r.contrasts.empty:
        st.caption("**间接路径差值对比：**")
        st.dataframe(r.contrasts.astype("string").fillna(""), width="stretch", hide_index=True)
    if r.simple_slopes is not None and not r.simple_slopes.empty:
        level = getattr(r, "confidence_level", .95)
        st.caption(f"**简单斜率检验（{100*level:g}% 逐点置信区间）**")
        if "X均值处预测值" in r.simple_slopes:
            st.caption("图中的预测值将控制变量固定在样本均值。二分类调节变量仅显示观测到的两组。")
        st.dataframe(r.simple_slopes, width="stretch", hide_index=True)
    if r.jn_result:
        bounds = r.jn_result.get("bounds_in_range") or []
        pct = r.jn_result.get("pct_significant", 0.0)
        b_txt = "、".join(f"{b:.6g}" for b in bounds) if bounds else "观测范围内无临界转换点"
        st.info(f"Johnson–Neyman 显著域的临界点为 {b_txt}。"
                f"按逐点区间判断，{pct:.1f}% 的观测值位于显著域。该比例不表示有多少人的效应显著。")
    with st.expander("路径系数与模型摘要", expanded=False):
        if r.coef_table is not None and not r.coef_table.empty:
            st.dataframe(r.coef_table.astype("string").fillna(""), width="stretch", hide_index=True)
        if r.model_summary is not None and not r.model_summary.empty:
            st.dataframe(r.model_summary.astype("string").fillna(""), width="stretch", hide_index=True)


def _render_cmv(r: CMVResult):
    """渲染共同方法偏差检验（Harman + ULMC）。"""
    from src.analysis.cmv import harman_pct, display_comparison
    cols = st.columns(4)
    cols[0].metric("第一主成分解释率", harman_pct(r.harman_first_factor_pct)+"%", delta="<40% 参考线" if r.harman_pass else "≥40% 预警")
    cols[1].metric("首因子特征值", f"{r.harman_first_eigenvalue:.3f}")
    cols[2].metric("特征值>1 因子数", str(r.harman_n_factors_gt1))
    cols[3].metric("有效样本 N", str(r.n_obs))
    if r.apa_text_zh:
        if r.harman_pass and (r.ulmc_pass is not False):
            st.info(r.apa_text_zh)
        else:
            st.warning(r.apa_text_zh)
    if r.ulmc_comparison is not None and not r.ulmc_comparison.empty:
        st.caption("**ULMC 控制未测单一方法潜因子法模型对比：**")
        st.dataframe(display_comparison(r.ulmc_comparison).astype("string").fillna(""), width="stretch", hide_index=True)
    for w in r.warnings or []:
        st.caption(f"ℹ️ {w}")


def _render_invariance(r: InvarianceResult):
    """渲染多组 CFA 测量不变性检验结果。"""
    cols = st.columns(3)
    cols[0].metric("最高通过层级", r.highest_level)
    cols[1].metric("分组变量", r.group_col)
    cols[2].metric("组数", str(len(r.groups)))
    if r.apa_text_zh:
        if r.scalar_pass:
            st.success(r.apa_text_zh)
        elif r.metric_pass:
            st.info(r.apa_text_zh)
        else:
            st.warning(r.apa_text_zh)
    if r.comparison_table is not None and not r.comparison_table.empty:
        st.caption("**多组 CFA 严格嵌套模型拟合对比（精确 ML 估计）：**")
        st.dataframe(r.comparison_table.astype("string").fillna(""), width="stretch", hide_index=True)
    for w in r.warnings or []:
        st.warning(w)


def _render_meta_analysis(r: MetaResult):
    """渲染元分析汇总指标、异质性与发表偏倚诊断。"""
    r = r.full_precision()
    cols = st.columns(4)
    cols[0].metric("汇总效应量", group_number(r.pooled_effect),
                   delta=f"{r.ci_label} {group_interval(r.ci_lower, r.ci_upper)}", delta_color="off")
    cols[1].metric("研究数 k", str(r.k))
    cols[2].metric("异质性 I²", f"{r.i_squared:.1f}%")
    cols[3].metric("研究间方差 τ²", group_number(r.tau_squared, 4))
    for warning in r.diagnostics:
        st.caption(warning)
    if r.egger_test:
        eg = r.egger_test
        st.caption(f"Egger 回归检验：intercept = {eg['intercept']:.3f}, t({eg['df']}) = {eg['t']:.3f}, {group_p_text(eg['p'])}"
                   + ("（⚠ 存在发表偏倚风险）" if eg["bias_detected"] else "（✅ 未发现显著发表偏倚）"))
    if r.trim_and_fill:
        tf = r.trim_and_fill
        st.caption(f"Trim-and-Fill 剪补法：插补 k0 = {tf['k0']} 篇，校正后效应 = {group_number(tf['adjusted_effect'])}，{r.ci_label} {group_interval(tf['ci_lower'], tf['ci_upper'])}")
    if r.failsafe_n:
        fs = r.failsafe_n
        st.caption(f"Rosenthal 失安全数：N_fs = {fs['failsafe_n']}（稳健基准 5k+10 = {fs['threshold_5k_plus_10']}）")


def _render_longitudinal(r: LongitudinalResult):
    """渲染 CLPM / RI-CLPM / LGCM 纵向追踪模型结果。"""
    fit = r.fit_indices or {}
    if fit:
        cols = st.columns(4)
        cols[0].metric("CFI", f"{fit['CFI']:.3f}" if "CFI" in fit else "—")
        cols[1].metric("TLI", f"{fit['TLI']:.3f}" if "TLI" in fit else "—")
        cols[2].metric("RMSEA", f"{fit['RMSEA']:.3f}" if "RMSEA" in fit else "—")
        cols[3].metric("SRMR", f"{fit['SRMR']:.3f}" if "SRMR" in fit else "—")
    if r.apa_text_zh:
        st.info(r.apa_text_zh)
    from src.analysis.group_sample import group_number, group_p_text
    def display(frame):
        result = frame.copy()
        for name in frame:
            if pd.api.types.is_numeric_dtype(frame[name]):
                fmt = group_p_text if name == "p" else group_number
                result[name] = frame[name].map(lambda v: fmt(v) if pd.notna(v) else "—")
        return result.astype("string").fillna("—")
    times = getattr(r,"time_scores",None)
    if times:
        st.caption("测量时间按波次排列为 " + "、".join(f"{t:g}" for t in times))
    if r.growth_params is not None and not r.growth_params.empty:
        st.caption("**潜增长参数估计**")
        st.dataframe(display(r.growth_params), width="stretch", hide_index=True)
    if r.path_table is not None and not r.path_table.empty:
        st.caption("**纵向路径系数**")
        st.dataframe(display(r.path_table), width="stretch", hide_index=True)
    for w in r.warnings or []:
        st.caption(f"ℹ️ {w}")


def _render_sem(r: SEMResult):
    """渲染 SEM：拟合指标（含 SRMR / RMSEA 90% CI）+ 路径系数（B/β）+ 载荷 + R² + 间接效应 CI"""
    fit = r.fit_indices or {}
    if fit:
        cols = st.columns(4)
        cfi = fit.get("CFI")
        tli = fit.get("TLI")
        rmsea = fit.get("RMSEA")
        srmr = fit.get("SRMR")
        cols[0].metric("CFI", f"{cfi:.3f}" if cfi is not None else "—")
        cols[1].metric("TLI", f"{tli:.3f}" if tli is not None else "—")
        cols[2].metric("RMSEA", f"{rmsea:.3f}" if rmsea is not None else "—")
        cols[3].metric("SRMR", f"{srmr:.3f}" if srmr is not None else "—")

        chi2 = fit.get("chi2")
        dof = fit.get("DoF")
        ci_lo = fit.get("RMSEA 90% CI (LB)")
        ci_hi = fit.get("RMSEA 90% CI (UB)")
        sub_cols = st.columns(4)
        sub_cols[0].metric("χ²", f"{chi2:.3f}" if chi2 is not None else "—")
        sub_cols[1].metric("df", str(dof) if dof is not None else "—")
        sub_cols[2].metric("χ²/df", f"{fit['chi2/df']:.3f}" if "chi2/df" in fit else "—")
        sub_cols[3].metric(
            "RMSEA 90% CI",
            f"[{ci_lo:.3f}, {ci_hi:.3f}]" if (ci_lo is not None and ci_hi is not None) else "—",
        )

    if r.fit_summary:
        if r.fit_good:
            st.success(r.fit_summary)
        elif r.fit_acceptable:
            st.info(r.fit_summary)
        else:
            st.warning(r.fit_summary)

    if r.path_coefficients is not None and not r.path_coefficients.empty:
        st.caption("**结构路径系数（B / 标准化 β）：**")
        st.dataframe(r.path_coefficients.astype("string").fillna(""), width="stretch", hide_index=True)

    if r.indirect_effects is not None and not r.indirect_effects.empty:
        from src.output.latent_summary import latent_tables
        st.caption(f"**间接效应与非标准化乘积的 {100*r.confidence:g}% Bootstrap 百分位区间**"
                   if r.n_bootstrap else "**间接效应（未启用 Bootstrap）**")
        st.dataframe(latent_tables(r)["间接效应"].astype("string").fillna(""), width="stretch", hide_index=True)

    if r.r_squared:
        r2_df = pd.DataFrame([{"内生潜变量": k, "R²": v} for k, v in r.r_squared.items()])
        st.caption("**内生潜变量解释率（R²）：**")
        st.dataframe(r2_df, width="stretch", hide_index=True)

    if r.loadings is not None and not r.loadings.empty:
        with st.expander("测量模型因子载荷"):
            st.dataframe(r.loadings.astype("string").fillna(""), width="stretch", hide_index=True)

    for w in r.warnings:
        st.warning(w)


def _render_hlm(r: HLMResult):
    """渲染 HLM：ICC / DEFF / 组结构 + 固定效应表 + 随机效应方差与明细"""
    cols = st.columns(4)
    cols[0].metric("组数 / 总样本", f"{r.n_groups} / {r.n_total}")
    cols[1].metric("ICC(1)", f"{r.icc:.3f}")
    cols[2].metric("设计效应 DEFF", f"{r.design_effect:.2f}")
    cols[3].metric("收敛状态", "已收敛" if r.converged else "未收敛")

    if not r.is_mixedlm:
        st.warning("当前结果为 OLS 近似估计（非严格 MixedLM），请结合警告审慎解读。")

    if r.fixed_effects is not None and not r.fixed_effects.empty:
        st.caption("**固定效应估计：**")
        st.dataframe(r.fixed_effects, width="stretch", hide_index=True)

    if r.is_mixedlm:
        var_cols = st.columns(2)
        var_cols[0].metric("随机截距方差 (τ₀₀)", f"{r.random_effect_var:.4f}")
        var_cols[1].metric("组内残差方差 (σ²)", f"{r.residual_var:.4f}")

    if r.random_effects is not None and not r.random_effects.empty:
        with st.expander("各组随机截距估计（前 20 组）"):
            st.dataframe(r.random_effects, width="stretch", hide_index=True)

    if r.warning:
        st.warning(r.warning)


def _htmt_color(val):
    """HTMT 矩阵单元格条件着色"""
    try:
        v = float(val)
    except (ValueError, TypeError):
        return ""
    if v > 0.90:
        return "background-color:#fdd"
    if v > 0.85:
        return "background-color:#fff3cd"
    return ""


def _render_validity(r: ValidityResult):
    """渲染效度结果：主指标 + 明细表 + 解读"""
    if r.test_type == "cvi":
        st.metric("S-CVI/Ave", f"{r.main_value:.9g}",
                  delta=f"{r.n_cases} 位专家")
    elif r.test_type == "ave":
        st.metric("AVE 均值", f"{r.main_value:.3f}",
                  delta="≥0.50 合格" if r.main_value >= 0.50 else "偏低")
    elif r.test_type == "discriminant_fl":
        if r.fornell_larcker_pass:
            st.success("✅ Fornell-Larcker 区分效度通过")
        else:
            st.warning("⚠ Fornell-Larcker 区分效度未通过")
    elif r.test_type == "discriminant_htmt":
        st.metric("最大 HTMT", f"{r.main_value:.9g}",
                  delta=(f"≤{r.htmt_threshold:g} 通过" if r.fornell_larcker_pass
                         else f"超过 {r.htmt_threshold:g}"),
                  delta_color="inverse")
    elif r.test_type == "criterion_validity":
        cols = st.columns(4)
        cols[0].metric("r", f"{r.criterion_r:.3f}")
        cols[1].metric("p", group_p_text(r.criterion_p, 4).removeprefix("p ").removeprefix("= "))
        cols[2].metric("n", str(r.n_cases))
        level = getattr(r, "criterion_confidence", .95)
        cols[3].metric(f"{level*100:g}% CI", group_interval(r.criterion_ci_lower, r.criterion_ci_upper))
    elif r.test_type == "known_groups_validity":
        cols = st.columns(4)
        stat_sym = "t" if r.known_groups_test == "ttest" else "F"
        cols[0].metric(stat_sym, f"{r.known_groups_stat:.3f}")
        cols[1].metric("p", group_p_text(r.known_groups_p, 4).removeprefix("p ").removeprefix("= "))
        cols[2].metric(r.known_groups_effect_name, f"{r.known_groups_effect_size:.3f}")
        cols[3].metric("n", str(r.n_cases))

    if r.detail is not None and not r.detail.empty:
        st.dataframe(r.detail, width="stretch")

    if r.interpretation:
        st.caption(r.interpretation)

    if r.warning:
        st.warning(r.warning)


def _render_ai_item_review(r: AIItemReviewResult):
    """渲染 AI 题目预审结果（v3.8）。

    ⚠ 此结果**非正式 CVI**，UI 顶部强提醒，并提供 Markdown 报告下载。
    """
    # ── 顶部 disclaimer ──
    st.error(
        "⚠️ **AI 模拟非正式 CVI**——本结果仅作题目修订预审，"
        "**不构成正式内容效度证据**，请送真领域专家确认后再写入论文方法学。"
    )

    # ── 元信息 ──
    meta_cols = st.columns(4)
    meta_cols[0].metric("题目数", r.n_items)
    meta_cols[1].metric("成功 persona", f"{r.n_personas_succeeded}/{r.n_personas}")

    n_pass = 0
    n_flagged = len(r.flagged_items)
    if r.items_table is not None and not r.items_table.empty:
        avg_series = pd.to_numeric(r.items_table["平均"], errors="coerce")
        n_pass = int((avg_series >= 3.0).sum())
    meta_cols[2].metric("平均 ≥3 题数", f"{n_pass}/{r.n_items}")
    meta_cols[3].metric("标记需修订", n_flagged,
                         delta_color="inverse")

    st.markdown(f"**构念**：{r.construct_name}")
    with st.expander("📖 用户提供定义", expanded=False):
        st.markdown(r.construct_definition)
    if r.kb_definition_used:
        with st.expander("📚 KB 参考定义（仅供对照）", expanded=False):
            st.markdown(r.kb_definition_used)

    # ── 评分表（高亮 flagged 行） ──
    if r.items_table is not None and not r.items_table.empty:
        st.markdown("### 题目级评分")
        flagged_set = set(r.flagged_items)

        def _highlight_flagged(row):
            if row["题目"] in flagged_set:
                return ["background-color: #fff4f4"] * len(row)
            return [""] * len(row)

        try:
            styled = r.items_table.style.apply(_highlight_flagged, axis=1)
            st.dataframe(styled, width="stretch")
        except Exception as exc:
            logger.debug("_render_ai_item_review: 静默回退 %s", exc)
            st.dataframe(r.items_table, width="stretch")

    # ── 标记需修订 ──
    if r.flagged_items:
        with st.expander(f"⚠ 标记需修订的题目（{len(r.flagged_items)} 道）",
                          expanded=True):
            df = r.items_table
            for it in r.flagged_items:
                sub = df[df["题目"] == it]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                avg = row.get("平均", "-")
                dis = row.get("分歧", "-")
                sug = row.get("改进建议", "")
                st.markdown(f"- **{it}** — 平均 {avg}，分歧 {dis}")
                if sug:
                    st.caption(f"  改进建议：{sug}")

    # ── Markdown 报告下载 ──
    if r.summary_markdown:
        fname_safe = (r.construct_name or "construct").replace("/", "_").replace(" ", "_")
        st.download_button(
            "📥 下载预审报告（Markdown）",
            data=r.summary_markdown.encode("utf-8"),
            file_name=export_filename("AI预审", "md", title=fname_safe),
            mime="text/markdown",
        )

    # ── 调用警告 ──
    if r.warnings:
        with st.expander("调用提示", expanded=False):
            for w in r.warnings:
                st.warning(w)


def prepare_chart_frame(df, output):
    from src.analysis.runner import chart_frame

    frame = chart_frame(df, output)
    if frame is None:
        st.warning("无法根据当前输入表核对绘图样本，已跳过图表。请用当前数据重新分析。")
    return frame


def render_charts(charts_data: dict, df: pd.DataFrame, ctx: dict = None):
    """渲染分析产生的图表，每张图下方提供论文版导出 + 加入收藏夹按钮。

    Args:
        charts_data: 来自 output["charts_data"] 的字典
        df: 与本次分析对应的预处理后数据
        ctx: 可选元信息（test_type, test_name_zh），用于收藏夹元数据
    """
    ctx = ctx or {}
    charts, skipped = build_result_charts(charts_data, df)

    if skipped:
        with st.expander("⚠️ 部分图表未能生成", expanded=False):
            for name, reason in skipped:
                st.caption(f"• {name}：{reason}")

    if charts:
        interactive = st.session_state.get("interactive_charts", False)
        plotly_config = None if interactive else {"staticPlot": True}
        for i, (fig, chart_type, variables) in enumerate(charts):
            try:
                st.plotly_chart(fig, width="stretch", config=plotly_config, key=f"chart_{i}")
                _render_paper_export_button(fig, idx=i, snapshot_id=ctx.get("snapshot_id"),
                                            chart_key=(chart_type, tuple(map(str, variables))))
                _render_add_to_collection_button(
                    fig, idx=i, chart_type=chart_type, variables=variables, ctx=ctx,
                )
            except Exception as e:
                render_friendly_error(st, e, show_technical=False)
    else:
        st.info("暂无适用的图表。")


def _render_add_to_collection_button(fig, idx: int, chart_type: str,
                                     variables: list, ctx: dict):
    """v2.9: 把图表加入论文图表集（收藏夹）。"""
    from src.utils.figure_collection import get_collection_from_session

    coll = get_collection_from_session(st.session_state)
    test_type = ctx.get("test_type") or "unknown"
    test_name = ctx.get("test_name_zh") or "分析"
    snapshot_id = ctx.get("snapshot_id") or ""
    default_title = f"{test_name} - {chart_type}"
    if variables:
        default_title += f"（{', '.join(str(v) for v in variables[:2])}）"

    # 检查是否已收藏
    existing = coll.find_duplicate(
        test_type=test_type, variables=variables, chart_type=chart_type, snapshot_id=snapshot_id,
    )

    with st.expander(
        ("✅ 已加入论文图表集（点击修改备注）" if existing else "📌 加入论文图表集"),
        expanded=False,
    ):
        if existing:
            st.success(f"已收藏：{existing.title}")
            st.caption(f"加入时间：{existing.created_at}")
            new_note = st.text_area(
                "修改备注", value=existing.note,
                key=f"coll_note_edit_{existing.figure_id}", height=80,
            )
            cols = st.columns(2)
            if cols[0].button("💾 保存备注", key=f"coll_save_note_{idx}"):
                coll.update_note(existing.figure_id, new_note)
                collection_changed(st.session_state)
                st.rerun()
            if cols[1].button("🗑️ 从收藏夹移除", key=f"coll_remove_{idx}"):
                coll.remove(existing.figure_id)
                collection_changed(st.session_state)
                st.rerun()
        else:
            if coll.find_duplicate(test_type=test_type, variables=variables, chart_type=chart_type):
                st.caption("收藏夹中已有相似图表。此次分析可另存一张，保留先前的图表和备注。")
            suffix = f"{snapshot_id}_{idx}"
            title = st.text_input(
                "图表标题（可编辑）",
                value=default_title,
                key=f"coll_title_{suffix}",
            )
            note = st.text_area(
                "备注（论文中如何使用、要点等）",
                value="", key=f"coll_note_{suffix}", height=80,
                placeholder="例：用于展示实验组与控制组焦虑得分的差异分布",
            )
            if st.button("📌 加入论文图表集", type="primary",
                         key=f"coll_add_{idx}", width="stretch"):
                coll.add(
                    title=title.strip() or default_title,
                    test_type=test_type,
                    variables=variables,
                    fig_object=fig,
                    note=note,
                    chart_type=chart_type,
                    snapshot_id=snapshot_id,
                )
                collection_changed(st.session_state)
                st.rerun()
            st.caption(f"💡 当前收藏夹共 {len(coll)} 张图。")


def _render_paper_export_button(fig, idx: int, *, snapshot_id=None, chart_key=None):
    """在每个图表下方渲染论文版 PNG 下载控件（含配色选择）。"""
    with st.expander("💾 下载论文版图表（PNG 300dpi）", expanded=False):
        cols = st.columns([2, 1])
        palette = cols[0].radio(
            "学术配色",
            options=["grayscale", "color", "mono"],
            format_func=get_palette_label,
            horizontal=True,
            key=f"paper_palette_{idx}",
        )
        size_label = cols[1].selectbox(
            "尺寸",
            options=["6×4 英寸", "8×5 英寸", "5×3.5 英寸"],
            key=f"paper_size_{idx}",
        )
        size_map = {
            "6×4 英寸": (1800, 1200),
            "8×5 英寸": (2400, 1500),
            "5×3.5 英寸": (1500, 1050),
        }
        width_px, height_px = size_map[size_label]

        # 仅保留最近一张图，不持有额外的原表或 Figure 对象。
        identity = (snapshot_id, idx, chart_key, palette, width_px, height_px)
        cached = st.session_state.get("_paper_png")
        if cached and (cached[0][0] != snapshot_id or (cached[0][1] == idx and cached[0] != identity)):
            st.session_state.pop("_paper_png", None)
            cached = None
        png_bytes = cached[1] if cached and cached[0] == identity else None
        if st.button("生成 PNG", key=f"paper_gen_{idx}"):
            st.session_state.pop("_paper_png", None)
            png_bytes = None
            try:
                png_bytes = to_paper_png(
                    fig, palette=palette,
                    width_px=width_px, height_px=height_px,
                )
                if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                    png_bytes = None
                    raise ValueError("无效图片")
                if snapshot_id:
                    st.session_state["_paper_png"] = (identity, png_bytes)
            except KaleidoMissingError as e:
                st.error(str(e))
            except Exception:
                png_bytes = None
                st.warning("图片未生成，请检查图表内容和本机渲染组件。")
        if png_bytes:
            st.download_button(
                "⬇ 下载 PNG", data=png_bytes,
                file_name=f"figure_{idx + 1}_{palette}.png", mime="image/png",
                key=f"paper_dl_{idx}", on_click="ignore",
            )
            st.caption(f"已生成 {width_px}×{height_px} px PNG，可直接拖入 Word。")


def export_html(output: dict, df: pd.DataFrame):
    # Use only the saved result for analysis details; df may have changed since the run.
    report = build_analysis_html(output)
    st.download_button(
        "下载 HTML 报告", data=report.encode("utf-8"), file_name=export_filename("分析报告", "html", title="导出"),
        mime="text/html; charset=utf-8", on_click="ignore",
    )


def _download_tables(output, *, excel):
    try:
        tables = analysis_tables(output)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if "导出范围" in tables["分析记录"]:
        st.warning(tables["分析记录"]["导出范围"].iloc[0])
    if excel:
        payload = excel_tables(tables)
        filename = export_filename("分析结果", "xlsx", title="导出")
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        payload = csv_tables(tables)
        filename = export_filename("分析结果", "csv", title="导出")
        mime = "text/csv"
    st.download_button(
        "下载 Excel 工作簿" if excel else "下载汇总 CSV",
        data=payload, file_name=filename, mime=mime, on_click="ignore",
    )


def export_csv(output: dict):
    _download_tables(output, excel=False)


def export_excel(output: dict):
    _download_tables(output, excel=True)


def render_archived_comparison(rows, selection):
    """对已遮盖的归档字段作最终 CSV 预检。检查不通过时不展示表格或下载。"""
    import pandas as pd
    from src.output.result_tables import csv_tables
    from src.utils.privacy_ethics import export_pre_check

    table = pd.DataFrame(rows, columns=["项目", "档案一", "档案二"])
    payload = csv_tables({"对照": table}, sections=False)
    if not export_pre_check(payload.decode("utf-8-sig"), source="分析档案对照")["safe"]:
        st.warning("档案设置中仍含敏感信息，请在本地核对原档后再导出。")
        return
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("按选择顺序排列。预处理保留行数与检验实际使用数可能不同。这里只核对保存的设置，未读取两份原始数据。")
    st.download_button("下载设置对照 CSV", data=payload,
                       file_name=f"档案对照_{selection[0][:8]}_{selection[1][:8]}.csv",
                       mime="text/csv", key="archive_comparison_csv", on_click="ignore")


def render_archived_report(report, archive_id):
    """历史报告仅显示纯文本，旧档案同样执行脱敏和导出预检。"""
    from src.utils.privacy_ethics import export_pre_check, redact_sensitive_text

    cleaned, counts = redact_sensitive_text(report)
    if not export_pre_check(cleaned, source="历史分析报告")["safe"]:
        st.warning("该报告仍含敏感信息，请在本地核对原档后再导出。")
        return
    if counts:
        st.caption("预览及下载已遮盖识别到的敏感文本，原档案未修改。")
    st.text(cleaned)
    st.download_button("下载此份归档报告", cleaned.encode("utf-8"),
                       file_name=f"report_{archive_id}.md", mime="text/markdown",
                       key=f"archive_report_{archive_id}", on_click="ignore")


def render_saved_analysis(output):
    """展示归档汇总。这里没有现场检验对象，不启动假设检查、复跑或归档。"""
    st.subheader("已保存的分析结果")
    st.info("这些汇总表来自项目快照。查看完整检验、图表和解读，请重新开始分析。")
    if output.get("_input_verified"):
        st.caption("已核对快照编号中的数据与分析设置。")
    else:
        st.warning("无法确认保存时的数据和设置与当前项目一致。以下记录只供核对历史结果。")
    if output.get("snapshot_id"):
        st.text(f"分析快照编号 {output['snapshot_id']}")
    try:
        tables = analysis_tables(output)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if "导出范围" in tables["分析记录"]:
        st.warning("快照仅保留了描述统计，检验结果需重新分析。")
    for title, table in tables.items():
        if title in ("分析记录", "逐列插补记录"):
            continue
        with st.expander(title, expanded=title not in (
            "描述性统计", "相关矩阵 (r)", "原始 p 矩阵（未校正）", "逐对样本量",
        ) or output.get("test_type") == "descriptive"):
            st.dataframe(table, width="stretch", hide_index=isinstance(table.index, pd.RangeIndex))
    csv_column, excel_column = st.columns(2)
    if csv_column.button("导出已存汇总 CSV", width="stretch"):
        export_csv(output)
    if excel_column.button("导出已存 Excel 工作簿", width="stretch"):
        export_excel(output)


def render_recipe_download(plans):
    """跨项目交换只导出经过字段校验的分析配置，个人备份另设入口。"""
    from src.utils.pipeline_recipe import encode_recipe

    try:
        recipe = encode_recipe(plans)
    except ValueError as exc:
        st.caption(f"无法导出可交换方案：{exc}")
        return
    st.download_button(
        "📤 下载可交换方案", data=recipe.encode("utf-8"),
        file_name=export_filename("可交换方案", "json", title="导出"),
        mime="application/json", width="stretch", key="pipe_export", on_click="ignore",
    )


def render_private_pipeline_backup(backup):
    st.caption("旧版导出用于自己归档，可能包含原始分析描述，不宜直接分享。")
    st.download_button(
        "旧版导出（个人归档）", data=backup.encode("utf-8"),
        file_name=export_filename("分析流程", "json", title="个人归档"), mime="application/json", on_click="ignore",
    )


def render_pipeline_workbook(results, summary, existing=None):
    """每一步单独编号，失败步骤只记录状态，保留其余步骤结果。"""
    if existing is None:
        tables = {"复跑汇总": summary.copy()}
        sections = []
        for row in results:
            if not row["success"]:
                sections.append("未完成")
                continue
            step_tables = row["tables"]
            if not step_tables:
                sections.append("无可导出的汇总表")
                continue
            prefix = f"{row['step']:02d} "
            sections.append(f"共 {len(step_tables)} 张表")
            tables.update({prefix + title: table for title, table in step_tables.items()})
        tables["复跑汇总"]["导出范围"] = sections
        existing = excel_tables(tables)
    st.download_button(
        "下载复跑工作簿", data=existing, file_name=export_filename("复跑结果", "xlsx", title="导出"),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore",
    )
    return existing
