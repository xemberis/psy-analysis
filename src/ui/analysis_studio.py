"""JASP / jamovi 风格双栏「统计实验室」UI。

职责：
1. ``render_structured_modeler``：按 7 大心理学研究场景分类的点选可视化建模器，
   动态渲染角色槽位（DV/IV/分组/协变量/中介/调节/CFA 因子结构/SEM 路径/HLM/元分析/纵向），
   直接产出强类型 ``AnalysisPlan``；
2. ``render_analysis_results_tabs``：仿 JASP / jamovi 右栏多 Tab 结果展示，
   集成 APA 三线表与单表 Word 导出、Plotly 论文图、假设诊断、实时 R/Python Syntax Mode
   复现代码以及解读与导出。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.parser.intent_resolver import AnalysisPlan
from src.output.code_exporter import generate_reproducible_code
from src.ui.analysis_terms import render_related_terms


# 7 大心理学方法家族目录：(method_id, 显示名, 层级, 适用简述)
STUDIO_METHOD_GROUPS: Dict[str, List[Tuple[str, str, str, str]]] = {
    "📊 描述统计与数据质量": [
        ("descriptive", "描述性统计 (M / SD / 偏度峰度)", "基础", "汇总连续变量均值、标准差、中位数与分布形态"),
    ],
    "⚖️ 组间与前后测差异": [
        ("independent_ttest", "独立样本 t 检验", "基础", "比较两组独立被试在连续因变量上的均值差异"),
        ("paired_ttest", "配对样本 t 检验", "基础", "比较同一组被试前后测或配对条件的均值差异"),
        ("one_sample_ttest", "单样本 t 检验", "基础", "检验样本均值与给定理论参考值的差异"),
        ("one_way_anova", "单因素方差分析 (ANOVA)", "基础", "比较 3 组及以上均值差异（含事后检验）"),
        ("welch_anova", "Welch 方差分析", "进阶", "方差不齐时的稳健单因素组间比较"),
        ("two_way_anova", "双因素方差分析", "基础", "检验两个自变量主效应与交互作用"),
        ("repeated_anova", "重复测量方差分析", "进阶", "同一被试在 ≥3 个时间点/条件下的均值变化"),
        ("mixed_anova", "混合设计方差分析", "进阶", "同时含组间与组内（重复测量）因素的实验设计"),
        ("ancova", "协方差分析 (ANCOVA)", "进阶", "控制协变量后比较组间调整均值差异"),
        ("manova", "多元方差分析 (MANOVA)", "硕博", "同时比较多个相关因变量在组间的整体差异"),
        ("mann_whitney", "Mann-Whitney U 检验", "基础", "非正态两组独立样本比较"),
        ("wilcoxon", "Wilcoxon 符号秩检验", "基础", "非正态配对前后测比较"),
        ("kruskal_wallis", "Kruskal-Wallis H 检验", "基础", "非正态多组独立样本比较"),
        ("friedman", "Friedman 检验", "进阶", "非正态重复测量多条件比较"),
        ("chi_square_independence", "卡方独立性检验 (χ²)", "基础", "检验两个分类变量的关联性"),
    ],
    "🔗 相关与回归预测": [
        ("pearson_corr", "Pearson 相关分析", "基础", "连续变量间线性相关矩阵（含多重比较校正）"),
        ("spearman_corr", "Spearman 秩相关", "基础", "非正态或定序变量相关矩阵"),
        ("partial_corr", "偏相关分析", "进阶", "控制其余变量后的两两净相关"),
        ("multiple_regression", "多元线性回归", "基础", "多个预测变量同时预测连续因变量（含 VIF）"),
        ("hierarchical_regression", "层次回归", "进阶", "分块加入控制变量与核心预测变量检验 ΔR²"),
        ("binary_logistic", "二元 Logistic 回归", "进阶", "预测二分类结局变量（OR 与 95% CI）"),
    ],
    "📏 问卷信度、效度与共同方法偏差": [
        ("cronbach_alpha", "Cronbach's α 信度", "基础", "量表内部一致性信度与题总相关"),
        ("mcdonald_omega", "McDonald's ω 信度", "进阶", "不依赖 tau 等价的现代心理测量信度"),
        ("split_half", "分半信度", "基础", "Spearman-Brown 校正分半信度"),
        ("icc", "组内相关系数 (ICC)", "进阶", "连续评分的多评分者一致性"),
        ("efa", "探索性因素分析 (EFA)", "进阶", "探索量表潜在维度结构（KMO / Bartlett / 载荷）"),
        ("cfa", "验证性因素分析 (CFA)", "硕博", "检验预设因子结构（CFI/TLI/RMSEA 90% CI/SRMR/AVE/CR/HTMT）"),
        ("common_method_bias", "共同方法偏差 (Harman + ULMC)", "硕博", "问卷同源偏差检验：Harman 单因素 + 控制未测方法潜因子法"),
        ("measurement_invariance", "多组 CFA 测量不变性", "硕博", "跨组 Configural → Metric → Scalar 测量等价性检验"),
    ],
    "🔀 中介与调节（PROCESS 家族）": [
        ("mediation", "简单 / 并列中介 (PROCESS Model 4)", "进阶", "偏差校正 Bootstrap 检验单一或并列间接效应（支持协变量）"),
        ("serial_mediation", "链式中介 (PROCESS Model 6)", "硕博", "X → M1 → M2 → Y 串联间接效应与路径差值对比"),
        ("moderation", "调节效应 (PROCESS Model 1 + JN)", "进阶", "交互项检验 + 简单斜率 + Johnson-Neyman 显著域"),
        ("moderated_mediation", "有调节的中介 (Model 7/8/14/15/58/59)", "硕博", "IMM 指数 + 条件间接效应 95% Bootstrap CI"),
    ],
    "🏛️ 结构方程 (SEM) 与多层模型 (HLM)": [
        ("sem", "结构方程模型 (SEM)", "硕博", "潜变量测量 + 结构路径（标准化 β / 真实 R² / 间接效应 CI）"),
        ("hlm", "多层线性模型 (HLM / MixedLM)", "硕博", "嵌套数据随机截距/随机斜率、组均值中心化、LRT 与 R²"),
    ],
    "🌐 元分析与纵向追踪": [
        ("meta_analysis", "元分析 (REML / DL + 发表偏倚)", "硕博", "汇总效应量、I² 异质性、Egger 回归、Trim-and-Fill 与漏斗图"),
        ("clpm", "交叉滞后模型 (CLPM / RI-CLPM)", "硕博", "2–3 波纵向追踪双向预测与随机截距分离"),
        ("lgcm", "潜变量增长曲线模型 (LGCM)", "硕博", "3 波及以上纵向数据的初始水平与变化斜率建模"),
    ],
}


def _split_columns(df: pd.DataFrame, inspector: Optional[Dict[str, Any]]) -> Tuple[List[str], List[str], List[str]]:
    all_cols = list(df.columns)
    if not inspector:
        num = list(df.select_dtypes(include=["number"]).columns)
        cat = [c for c in all_cols if c not in num]
        return all_cols, num, cat
    num, cat = [], []
    for col in all_cols:
        ctype = (inspector.get(col) or {}).get("type", "")
        if ctype in ("continuous", "numeric", "float", "int"):
            num.append(col)
        if ctype in ("categorical", "categorical_binary", "categorical_multi", "object", "string", "str"):
            cat.append(col)
    if not num:
        num = list(df.select_dtypes(include=["number"]).columns)
    if not cat:
        cat = all_cols
    return all_cols, num, cat


def _default_factor_text(session_state: Any, numeric_cols: List[str]) -> str:
    dims = session_state.get("questionnaire_dimensions") or []
    lines = []
    for dim in dims:
        name = getattr(dim, "name", None) or (dim.get("name") if isinstance(dim, dict) else None)
        items = getattr(dim, "items", None) or (dim.get("items") if isinstance(dim, dict) else None)
        if name and items:
            valid = [c for c in items if c in numeric_cols]
            if valid:
                lines.append(f"{name}: {', '.join(valid)}")
    if lines:
        return "\n".join(lines)
    if len(numeric_cols) >= 6:
        mid = len(numeric_cols) // 2
        return f"F1: {', '.join(numeric_cols[:mid])}\nF2: {', '.join(numeric_cols[mid:])}"
    return f"F1: {', '.join(numeric_cols[:3])}"


def parse_factor_structure_text(text: str, valid_columns: List[str]) -> Dict[str, List[str]]:
    """解析 `因子名: 题1, 题2, 题3` 多行文本为 factor_structure 字典。"""
    col_set = set(valid_columns)
    factors: Dict[str, List[str]] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or (":" not in line and "：" not in line):
            continue
        sep = ":" if ":" in line else "："
        fname, items_raw = line.split(sep, 1)
        fname = fname.strip()
        items = [
            it.strip()
            for it in items_raw.replace("，", ",").replace("+", ",").split(",")
            if it.strip() and it.strip() in col_set
        ]
        if fname and items:
            factors[fname] = items
    return factors


def render_structured_modeler(
    df: pd.DataFrame,
    inspector: Optional[Dict[str, Any]] = None,
    *,
    session_state: Any = None,
) -> Optional[AnalysisPlan]:
    """渲染 JASP / jamovi 风格可视化结构建模器，点击「执行建模」返回 AnalysisPlan。"""
    if session_state is None:
        session_state = st.session_state

    all_cols, num_cols, cat_cols = _split_columns(df, inspector)
    if not all_cols:
        st.warning("当前数据表无可用列。")
        return None

    col_left, col_right = st.columns([1, 1.35])
    with col_left:
        group_names = list(STUDIO_METHOD_GROUPS.keys())
        group_name = st.selectbox("1️⃣ 研究目的 / 方法家族", group_names, key="_studio_group")
        methods = STUDIO_METHOD_GROUPS[group_name]
        method_labels = [f"[{lvl}] {label}" for _, label, lvl, _ in methods]
        picked_idx = st.selectbox(
            "2️⃣ 选择具体统计方法",
            range(len(methods)),
            format_func=lambda i: method_labels[i],
            key="_studio_method_idx",
        )
        method_id, method_label, method_level, method_desc = methods[picked_idx]
        st.caption(f"💡 {method_desc}")

    plan: Optional[AnalysisPlan] = None
    with col_right:
        st.markdown("**3️⃣ 分配变量角色与选项**")
        dvs: List[str] = []
        ivs: List[str] = []
        covs: List[str] = []
        grouping: Optional[str] = None
        factor_structure: Optional[Dict[str, List[str]]] = None
        structural_paths: Optional[List[str]] = None
        process_model = "model7"
        n_bootstrap = 2000
        bootstrap_seed = 42
        centering = "none"
        random_slopes: List[str] = []
        meta_cols: Dict[str, str] = {}
        longitudinal_waves: List[Dict[str, Any]] = []
        test_value: Optional[float] = None
        confidence = 0.95
        missing_strategy = "listwise"

        if method_id == "descriptive":
            dvs = st.multiselect("选择描述变量（留空=全部数值列）", num_cols, default=num_cols[:5], key="_st_desc_cols")
        elif method_id in ("independent_ttest", "one_way_anova", "welch_anova", "mann_whitney", "kruskal_wallis"):
            c1, c2 = st.columns(2)
            dv = c1.selectbox("因变量 (DV)", num_cols, key="_st_grp_dv")
            iv = c2.selectbox("分组变量 (IV)", cat_cols or all_cols, key="_st_grp_iv")
            dvs, ivs, grouping = ([dv] if dv else []), ([iv] if iv else []), iv
        elif method_id == "paired_ttest" or method_id == "wilcoxon":
            c1, c2 = st.columns(2)
            v1 = c1.selectbox("前测 / 条件 1", num_cols, key="_st_pair_1")
            v2 = c2.selectbox("后测 / 条件 2", [c for c in num_cols if c != v1] or num_cols, key="_st_pair_2")
            dvs = [v for v in (v1, v2) if v]
        elif method_id == "one_sample_ttest":
            c1, c2 = st.columns(2)
            dv = c1.selectbox("检验变量", num_cols, key="_st_onesamp_dv")
            test_value = float(c2.number_input("检验参考值 (μ₀)", value=0.0, key="_st_onesamp_mu"))
            dvs = [dv] if dv else []
        elif method_id == "two_way_anova":
            dv = st.selectbox("因变量 (DV)", num_cols, key="_st_2way_dv")
            f_sel = st.multiselect("两个分组自变量 (IV1, IV2)", cat_cols or all_cols, max_selections=2, key="_st_2way_ivs")
            dvs, ivs = ([dv] if dv else []), f_sel
        elif method_id in ("repeated_anova", "mixed_anova", "friedman"):
            dvs = st.multiselect("重复测量列（宽表多列）或因变量列", num_cols, default=num_cols[:3], key="_st_rm_dvs")
            if method_id == "mixed_anova":
                iv_b = st.selectbox("组间分组变量", cat_cols or all_cols, key="_st_mix_between")
                ivs = [iv_b] if iv_b else []
        elif method_id == "ancova":
            dv = st.selectbox("因变量 (DV)", num_cols, key="_st_anc_dv")
            iv = st.selectbox("分组变量 (IV)", cat_cols or all_cols, key="_st_anc_iv")
            covs = st.multiselect("协变量 (Covariates)", [c for c in num_cols if c != dv], key="_st_anc_cov")
            dvs, ivs, grouping = ([dv] if dv else []), ([iv] if iv else []), iv
        elif method_id == "manova":
            dvs = st.multiselect("多个因变量 (≥2 个连续列)", num_cols, default=num_cols[:2], key="_st_manova_dvs")
            iv = st.selectbox("分组变量 (IV)", cat_cols or all_cols, key="_st_manova_iv")
            covs = st.multiselect("可选协变量 (MANCOVA)", [c for c in num_cols if c not in dvs], key="_st_manova_cov")
            ivs, grouping = ([iv] if iv else []), iv
        elif method_id == "chi_square_independence":
            c1, c2 = st.columns(2)
            v1 = c1.selectbox("行分类变量", cat_cols or all_cols, key="_st_chi_1")
            v2 = c2.selectbox("列分类变量", [c for c in (cat_cols or all_cols) if c != v1] or all_cols, key="_st_chi_2")
            ivs = [v for v in (v1, v2) if v]
        elif method_id in ("pearson_corr", "spearman_corr", "partial_corr"):
            dvs = st.multiselect("选择分析变量（≥2 列）", num_cols, default=num_cols[:4], key="_st_corr_cols")
        elif method_id in ("multiple_regression", "hierarchical_regression", "binary_logistic"):
            dv = st.selectbox("因变量 (Y)", all_cols if method_id == "binary_logistic" else num_cols, key="_st_reg_dv")
            ivs = st.multiselect("预测变量 (X)", [c for c in num_cols if c != dv], key="_st_reg_ivs")
            dvs = [dv] if dv else []
        elif method_id in ("cronbach_alpha", "mcdonald_omega", "split_half", "icc", "efa"):
            dvs = st.multiselect("选择题项 / 评分者列", num_cols, default=num_cols[:5], key="_st_rel_items")
        elif method_id in ("cfa", "common_method_bias", "measurement_invariance", "sem"):
            if method_id == "common_method_bias":
                dvs = st.multiselect("全部量表题项（Harman 必选）", num_cols, default=num_cols, key="_st_cmv_items")
            default_txt = _default_factor_text(session_state, num_cols)
            f_txt = st.text_area(
                "因子结构（每行 `因子名: 题1, 题2, 题3`，ULMC/CFA/SEM/不变性使用）",
                value=default_txt,
                height=95,
                key=f"_st_factors_{method_id}",
            )
            factor_structure = parse_factor_structure_text(f_txt, all_cols) or None
            if method_id == "measurement_invariance":
                grouping = st.selectbox("跨组比较变量（如性别/年级）", cat_cols or all_cols, key="_st_inv_grp")
                ivs = [grouping] if grouping else []
            if method_id == "sem":
                p_txt = st.text_area(
                    "结构路径（每行一条 lavaan 语法，如 `焦虑 ~ 自尊`）",
                    value="F2 ~ F1",
                    height=75,
                    key="_st_sem_paths",
                )
                structural_paths = [ln.strip() for ln in p_txt.splitlines() if "~" in ln]
        elif method_id in ("mediation", "serial_mediation", "moderation", "moderated_mediation"):
            y_col = st.selectbox("结果变量 (Y)", num_cols, key="_st_proc_y")
            x_col = st.selectbox("自变量 (X)", [c for c in num_cols if c != y_col] or num_cols, key="_st_proc_x")
            rem = [c for c in num_cols if c not in (x_col, y_col)]
            if method_id == "mediation":
                m_cols = st.multiselect("中介变量 (M，支持单中介或并列多中介)", rem, default=rem[:1], key="_st_proc_m")
                ivs = [x_col, *m_cols] if x_col else m_cols
            elif method_id == "serial_mediation":
                c1, c2 = st.columns(2)
                m1 = c1.selectbox("第一中介 (M1)", rem, key="_st_proc_m1")
                m2 = c2.selectbox("第二中介 (M2)", [c for c in rem if c != m1] or rem, key="_st_proc_m2")
                ivs = [v for v in (x_col, m1, m2) if v]
            elif method_id == "moderation":
                w_col = st.selectbox("调节变量 (W)", [c for c in all_cols if c not in (x_col, y_col)], key="_st_proc_w")
                ivs = [v for v in (x_col, w_col) if v]
            else:
                c1, c2, c3 = st.columns(3)
                m_col = c1.selectbox("中介变量 (M)", rem, key="_st_mm_m")
                w_col = c2.selectbox("调节变量 (W)", [c for c in rem if c != m_col] or rem, key="_st_mm_w")
                process_model = c3.selectbox(
                    "PROCESS 模型",
                    ["model7", "model8", "model14", "model15", "model58", "model59"],
                    key="_st_mm_model",
                )
                ivs = [v for v in (x_col, m_col, w_col) if v]
            covs = st.multiselect(
                "控制变量 (Covariates，可选)",
                [c for c in num_cols if c not in ([y_col] + ivs)],
                key="_st_proc_covs",
            )
            dvs = [y_col] if y_col else []
        elif method_id == "hlm":
            dv = st.selectbox("因变量 (Level-1 Y)", num_cols, key="_st_hlm_dv")
            grouping = st.selectbox("嵌套分组变量 (Level-2 集群/班级/团队)", all_cols, key="_st_hlm_grp")
            ivs = st.multiselect("固定效应预测变量", [c for c in num_cols if c not in (dv, grouping)], key="_st_hlm_fe")
            c1, c2 = st.columns(2)
            centering = c1.selectbox(
                "预测变量中心化",
                ["none", "cwc", "cgm"],
                format_func=lambda x: {"none": "不中心化", "cwc": "组均值中心化 (CWC)", "cgm": "总均值中心化 (CGM)"}[x],
                key="_st_hlm_center",
            )
            random_slopes = c2.multiselect("随机斜率变量（可选）", ivs, key="_st_hlm_rs")
            dvs = [dv] if dv else []
        elif method_id == "meta_analysis":
            c1, c2, c3 = st.columns(3)
            eff_col = c1.selectbox("效应量列 (d/g/r/z)", num_cols, key="_st_meta_eff")
            se_col = c2.selectbox("标准误列 (SE)", [c for c in num_cols if c != eff_col] or num_cols, key="_st_meta_se")
            lbl_col = c3.selectbox("研究标签列（可选）", ["(自动编号)"] + all_cols, key="_st_meta_lbl")
            meta_cols = {"effect_col": eff_col, "se_col": se_col}
            if lbl_col != "(自动编号)":
                meta_cols["label_col"] = lbl_col
            dvs = [eff_col, se_col]
        elif method_id in ("clpm", "lgcm"):
            if method_id == "clpm":
                x_waves = st.multiselect("变量 X 各波次列（按时间先后 T1, T2, ...）", num_cols, key="_st_clpm_x")
                y_waves = st.multiselect("变量 Y 各波次列（按时间先后 T1, T2, ...）", [c for c in num_cols if c not in x_waves], key="_st_clpm_y")
                use_ri = st.checkbox("使用随机截距交叉滞后 (RI-CLPM，需 ≥3 波)", value=(len(x_waves) >= 3), key="_st_clpm_ri")
                longitudinal_waves = [{"x_waves": x_waves, "y_waves": y_waves, "random_intercept": use_ri}]
                dvs = x_waves + y_waves
            else:
                waves = st.multiselect("追踪指标各波次列（≥3 波，按时间先后）", num_cols, key="_st_lgcm_w")
                longitudinal_waves = [{"waves": waves}]
                dvs = waves

        # 渐进披露选项（仿 JASP/jamovi）
        with st.expander("⚙ 高级选项（缺失处理 / 置信水平 / Bootstrap）", expanded=False):
            opt1, opt2, opt3 = st.columns(3)
            missing_strategy = opt1.selectbox(
                "缺失值策略",
                ["listwise", "pairwise", "mean_imputation"],
                format_func=lambda x: {"listwise": "列表删除 (Listwise)", "pairwise": "成对删除 (Pairwise)", "mean_imputation": "均值插补"}[x],
                key="_st_missing_strategy",
            )
            confidence = opt2.select_slider("置信水平", options=[0.90, 0.95, 0.99], value=0.95, key="_st_conf")
            if method_id in ("mediation", "serial_mediation", "moderated_mediation", "sem"):
                n_bootstrap = int(opt3.number_input("Bootstrap 次数", min_value=50, max_value=10000, value=1000, step=100, key="_st_boot_n"))

        run_btn = st.button("🚀 运行可视化建模", type="primary", width="stretch", key="_studio_run_btn")
        if run_btn:
            plan = AnalysisPlan(
                test_type=method_id,
                dependent_vars=dvs,
                independent_vars=ivs,
                grouping_var=grouping,
                covariates=covs,
                scale_items=dvs if method_id in ("cronbach_alpha", "mcdonald_omega", "split_half", "efa", "common_method_bias") else [],
                test_value=test_value,
                confidence_level=float(confidence),
                raw_request=f"[可视化建模] {method_label}",
                factor_structure=factor_structure,
                structural_paths=structural_paths,
                missing_strategy=missing_strategy,
            )
            # 附加扩展字段（兼容增量字段）
            plan.process_model = process_model
            plan.n_bootstrap = n_bootstrap
            plan.bootstrap_seed = bootstrap_seed
            plan.centering = centering
            plan.random_slopes = random_slopes
            plan.meta_cols = meta_cols
            plan.longitudinal_waves = longitudinal_waves
            # 自动透传问卷/Variable View 设置的 item_ranges
            stored_ranges = session_state.get("_workspace_item_ranges")
            if isinstance(stored_ranges, dict) and stored_ranges:
                valid_ranges = {k: v for k, v in stored_ranges.items() if k in df.columns}
                if valid_ranges:
                    plan.item_ranges = valid_ranges

    return plan


def render_analysis_results_tabs(
    output: Dict[str, Any],
    df: pd.DataFrame,
    plan: Any,
    *,
    format_result_summary: Callable,
    render_result_table: Callable,
    render_assumption: Callable,
    render_preprocessing_record: Callable,
    render_common_mistake_warnings: Callable,
    render_assumption_failure_guidance: Callable,
    prepare_chart_frame: Callable,
    render_charts: Callable,
    generate_interpretation: Callable,
    check_effect_size_required: Callable,
    export_html: Callable,
    export_csv: Callable,
    export_excel: Callable,
    build_homework_package: Callable,
    file_name: str = "data.csv",
) -> None:
    """JASP / jamovi 风格多 Tab 结果展示区。"""
    tab_res, tab_fig, tab_diag, tab_code, tab_exp = st.tabs([
        "📊 结果与 APA 表",
        "📈 论文图表",
        "🩺 假设与诊断",
        "💻 复现代码 (R / Python)",
        "💡 解读与导出",
    ])

    result = output.get("result")

    # ---------- Tab 1: 核心结果 + 结果卡 + 描述统计 ----------
    with tab_res:
        if result is not None:
            with st.container(border=True, key="psy_results_card"):
                st.subheader(output.get("test_name_zh", "分析结果"))
                summary = format_result_summary(output)
                if summary:
                    st.text(summary)
                render_result_table(result)

        # 统计结果卡（APA 文本 + 效应量 + 通俗解释）
        try:
            from src.ui.result_card_panel import render_result_card
            render_result_card(output)
        except Exception:
            pass

        desc = output.get("descriptive")
        if desc is not None and not desc.empty:
            with st.expander("📊 描述性统计", expanded=True):
                st.dataframe(desc, width="stretch")

    # ---------- Tab 2: 论文级图表 ----------
    with tab_fig:
        charts_data = output.get("charts_data", {})
        if charts_data:
            plotted = prepare_chart_frame(df, output)
            if plotted is not None:
                render_charts(charts_data, plotted, ctx={
                    key: output.get(key) for key in ("snapshot_id", "test_type", "test_name_zh")
                })
        else:
            st.info("当前分析暂无自动图表，可在「结果与 APA 表」核对完整统计表。")

    # ---------- Tab 3: 假设检验、预处理审计、分析思路与术语 ----------
    with tab_diag:
        render_preprocessing_record(output)
        render_common_mistake_warnings(output, df, plan)
        render_assumption_failure_guidance(output, plan, df)

        assumptions = output.get("assumptions", {})
        if assumptions:
            with st.expander("🔬 假设检验明细", expanded=True):
                for category, results in assumptions.items():
                    if isinstance(results, dict):
                        for name, r in results.items():
                            render_assumption(r, f"{category}: {name}")
                    else:
                        render_assumption(results, category)

        reasoning = output.get("reasoning")
        if reasoning is not None:
            with st.expander("💭 分析思路", expanded=False):
                st.markdown(f"### 为什么选择{reasoning.test_name_zh}？")
                st.markdown(reasoning.why_this_test)
                if reasoning.data_requirements:
                    st.markdown("### 数据前提条件")
                    for req in reasoning.data_requirements:
                        icon = "✅" if req.passed else "⚠"
                        detail = f" — {req.detail}" if req.detail else ""
                        st.markdown(f"{icon} **{req.name}**: {req.result}{detail}")
                if reasoning.assumption_checks:
                    st.markdown("### 假设检验结果")
                    for check in reasoning.assumption_checks:
                        icon = "✅" if check.passed else "⚠"
                        detail = f" ({check.detail})" if check.detail else ""
                        st.markdown(f"{icon} **{check.name}**: {check.result}{detail}")
                if reasoning.analysis_steps:
                    st.markdown("### 分析步骤")
                    for step in reasoning.analysis_steps:
                        st.markdown(f"- {step}")
                if reasoning.interpretation_guide:
                    st.markdown("### 结果解读指南")
                    st.info(reasoning.interpretation_guide)
                if reasoning.alternatives:
                    st.markdown("### ⚠ 替代方案")
                    for alt in reasoning.alternatives:
                        st.markdown(f"- {alt}")

        render_related_terms(plan)

    # ---------- Tab 4: jamovi Syntax Mode 实时复现代码 ----------
    with tab_code:
        st.caption("仿 jamovi / JASP Syntax Mode：每次分析自动同步生成可独立运行的 R 与 Python 复现脚本，便于导师核验与审稿人复现。")
        code_bundle = generate_reproducible_code(plan, output, file_name=file_name or "data.csv")
        c_r, c_py = st.columns(2)
        with c_r:
            st.markdown("#### R 复现脚本（`bruceR` / `lavaan` / `lme4`）")
            st.code(code_bundle["r"], language="r")
            st.download_button(
                "📥 下载 R 复现脚本 (.R)",
                data=code_bundle["r"].encode("utf-8"),
                file_name=f"reproduce_{getattr(plan, 'test_type', 'analysis')}.R",
                mime="text/plain",
                key="_dl_repro_r",
                width="stretch",
            )
        with c_py:
            st.markdown("#### Python 复现脚本")
            st.code(code_bundle["python"], language="python")
            st.download_button(
                "📥 下载 Python 复现脚本 (.py)",
                data=code_bundle["python"].encode("utf-8"),
                file_name=f"reproduce_{getattr(plan, 'test_type', 'analysis')}.py",
                mime="text/x-python",
                key="_dl_repro_py",
                width="stretch",
            )

    # ---------- Tab 5: 解读、归档标签与多格式导出 ----------
    with tab_exp:
        st.subheader("💡 结果解读")
        st.markdown(generate_interpretation(output))

        st.divider()
        st.subheader("📁 研究归档与导出")
        tag_input = st.text_input(
            "标签/课程名（如：社会心理学作业）",
            value=st.session_state.get("archive_tag", ""),
            key="archive_tag_input",
            placeholder="为该分析标注课程名或项目名",
        )
        st.session_state.archive_tag = tag_input

        col_exp1, col_exp2, col_excel, col_exp3, col_exp4 = st.columns(5)
        with col_exp1:
            if st.button("📥 导出报告 (HTML)", width="stretch"):
                es_ok, es_msg = check_effect_size_required(output)
                if not es_ok:
                    st.error(es_msg)
                else:
                    export_html(output, df)
        with col_exp2:
            if st.button("📄 导出数据 (CSV)", width="stretch"):
                export_csv(output)
        with col_excel:
            if st.button("导出 Excel 工作簿", width="stretch"):
                export_excel(output)
        with col_exp3:
            if st.button("💾 保存快照", width="stretch"):
                try:
                    from src.analysis.runner import export_snapshot
                    snap_path = export_snapshot(output)
                    snap_id = output.get("snapshot_id", "unknown")
                    st.success(f"✅ 分析快照已保存\n`{snap_id}`")
                    st.caption(f"路径：{snap_path}")
                except Exception as e:
                    st.error(f"快照保存失败：{e}")
        with col_exp4:
            if st.button("📦 导出作业包", type="primary", width="stretch"):
                es_ok, es_msg = check_effect_size_required(output)
                if not es_ok:
                    st.error(es_msg)
                else:
                    build_homework_package(output, df, st.session_state.get("archive_tag", ""))

        with st.expander("⚠️ 学术诚信与辅助工具声明"):
            from src.version import APP_VERSION_LABEL
            st.markdown(
                f"本研究使用心理学研究工具 {APP_VERSION_LABEL} 进行数据整理与统计分析，"
                "所有推断统计均保留效应量、置信区间与可复现脚本，显著性水平 α = .05（双侧）。"
            )
