"""分析调度器：AnalysisPlan → 执行统计检验 → 返回结构化结果
使用注册表模式（Registry Pattern）替代 if/elif 分支。
"""

import hashlib
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Callable

from src.parser.intent_resolver import AnalysisPlan
from src.output.reasoning import generate_reasoning
from src.utils.friendly_errors import friendly_explain
from ._lazy_imports import deferred_module
from .group_sample import grouped_sample, finite_measurement
from .data_quality import (
    data_quality_check, DataQualityReport as DataQualityReport, handle_missing, numeric_preprocessing_columns, MissingDataError,
    plan_columns,
)
from .contracts import AnalysisResult
from .fingerprint import frame_digest
from .method_catalog import get_method_definition, resolve_method_id


# Keep legacy module attributes patchable. Importing the registry itself does
# not load estimators for unrelated methods or optional plotting libraries.
assumptions = deferred_module("src.analysis.assumptions")
descriptive = deferred_module("src.analysis.descriptive")
ttest = deferred_module("src.analysis.ttest")
anova = deferred_module("src.analysis.anova")
correlation = deferred_module("src.analysis.correlation")
chi_square = deferred_module("src.analysis.chi_square")
nonparametric = deferred_module("src.analysis.nonparametric")
regression = deferred_module("src.analysis.regression")
logistic_regression = deferred_module("src.analysis.logistic_regression")
manova_mod = deferred_module("src.analysis.manova")
hlm_mod = deferred_module("src.analysis.hlm")
sem_mod = deferred_module("src.analysis.sem")
reliability = deferred_module("src.analysis.reliability")
factor_analysis = deferred_module("src.analysis.factor_analysis")
advanced = deferred_module("src.analysis.advanced")
validity = deferred_module("src.analysis.validity")
assumption_router = deferred_module("src.analysis.assumption_router")
_post_hoc_power = deferred_module("src.analysis.post_hoc_power")


# ===========================================================================
# 注册表：test_type → handler(df, plan, output)
# ===========================================================================
AnalysisRegistry: Dict[str, Callable] = {}


def _register(test_type: str):
    """装饰器：将函数注册到 AnalysisRegistry"""
    if get_method_definition(test_type) is None:
        raise RuntimeError(f"analysis method is missing from method catalog: {test_type}")
    def decorator(func: Callable):
        AnalysisRegistry[test_type] = func
        return func
    return decorator


@_register("descriptive")
def _run_descriptive(df, plan, output):
    dv_cols = plan.dependent_vars
    if not dv_cols:
        dv_cols = df.select_dtypes(include=["number"]).columns.tolist()
    desc_df = descriptive.descriptive_stats(df, dv_cols)
    output["descriptive"] = desc_df
    if desc_df.empty or "N" not in desc_df.columns:
        output["errors"].append({"severity": "error", "message": "预处理后没有可用于描述统计的有效数值。"})
        return
    output["charts_data"]["bar_data"] = desc_df
    plotted = desc_df["变量"].tolist()
    output["charts_data"]["histogram_cols"] = plotted[:3]
    if len(plotted) == 1 and desc_df.iloc[0]["N"] >= 3:
        output["charts_data"].update(qq_col=plotted[0], qq_show_test=False)


# ==================== t检验 ====================

@_register("independent_ttest")
def _run_independent_ttest(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "独立样本t检验需要指定一个因变量和一个分组变量。"})
        return
    result = ttest.independent_ttest(df, dv, iv, confidence=plan.confidence_level)
    clean, _, _ = grouped_sample(df, dv, iv)
    output["descriptive"] = descriptive.grouped_descriptive(clean, dv, iv)
    groups = {str(name): g[dv] for name, g in clean.groupby(iv, observed=True)}
    output["assumptions"]["normality"] = assumptions.check_normality_groups(groups)
    output["result"] = result
    output["charts_data"]["box_data"] = {"dv": dv, "iv": iv}
    output["charts_data"]["bar_data"] = result.group_stats


@_register("paired_ttest")
def _run_paired_ttest(df, plan, output):
    if len(plan.dependent_vars) < 2:
        output["errors"].append({"severity": "error", "message": "配对样本t检验需要指定两个测量变量。"})
        return
    col1, col2 = plan.dependent_vars[0], plan.dependent_vars[1]
    result = ttest.paired_ttest(df, col1, col2, confidence=plan.confidence_level)
    output["result"] = result
    output["descriptive"] = result.group_stats
    output["charts_data"]["paired_cols"] = (col1, col2)


@_register("one_sample_ttest")
def _run_one_sample_ttest(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    test_value = plan.test_value if plan.test_value is not None else 0
    if not dv:
        output["errors"].append({"severity": "error", "message": "单样本t检验需要指定一个因变量和检验值。"})
        return
    result = ttest.one_sample_ttest(df, dv, test_value, confidence=plan.confidence_level)
    output["result"] = result
    output["descriptive"] = result.group_stats


# ==================== ANOVA ====================

def _remember_between(output, frame, dv, factors, result):
    """Only the fitted group sizes, ordering rule and numeric flags survive CSV export."""
    from .group_sample import missing_group_mask
    valid = finite_measurement(frame[dv]).notna()
    for col in factors:
        valid &= ~missing_group_mask(frame[col])
    sizes = frame.loc[valid].groupby(factors, sort=False, observed=True).size()
    output["between_sample"] = {
        "sizes": sorted(map(int, sizes)),
        "numeric": [pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
                    for c in [dv, *factors]],
        "order": getattr(result, "group_order", None) if len(factors) == 1 else None,
    }


@_register("one_way_anova")
def _run_one_way_anova(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "单因素方差分析需要指定一个因变量和一个分组变量。"})
        return
    clean, _, _ = grouped_sample(df, dv, iv)
    result = anova.one_way_anova(clean, dv, iv, confidence=plan.confidence_level)
    _remember_between(output, df, dv, [iv], result)
    output["descriptive"] = descriptive.grouped_descriptive(clean, dv, iv)
    output["result"] = result
    output["assumptions"]["homogeneity"] = result.assumption_homogeneity
    output["charts_data"]["box_data"] = {"dv": dv, "iv": iv}
    output["charts_data"]["anova_result"] = result


@_register("welch_anova")
def _run_welch_anova(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "Welch ANOVA 需要指定一个因变量和一个分组变量。"})
        return
    clean, _, _ = grouped_sample(df, dv, iv)
    result = anova.welch_anova(clean, dv, iv, confidence=plan.confidence_level)
    _remember_between(output, df, dv, [iv], result)
    output["descriptive"] = descriptive.grouped_descriptive(clean, dv, iv)
    output["result"] = result
    output["assumptions"]["homogeneity"] = result.assumption_homogeneity
    output["charts_data"]["box_data"] = {"dv": dv, "iv": iv}
    output["charts_data"]["anova_result"] = result


@_register("two_way_anova")
def _run_two_way_anova(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    ivs = plan.independent_vars[:2]
    if not dv or len(ivs) < 2:
        output["errors"].append({"severity": "error", "message": "双因素方差分析需要指定一个因变量和两个自变量。"})
        return
    result = anova.two_way_anova(df, dv, ivs[0], ivs[1], confidence=plan.confidence_level)
    _remember_between(output, df, dv, ivs, result)
    output["result"] = result
    if result.assumption_homogeneity is not None:
        output["assumptions"]["homogeneity"] = result.assumption_homogeneity
    output["charts_data"]["interaction_data"] = {"dv": dv, "iv1": ivs[0], "iv2": ivs[1]}


@_register("repeated_anova")
def _run_repeated_anova(df, plan, output):
    if len(plan.dependent_vars) < 2:
        output["errors"].append({"severity": "error", "message": "重复测量方差分析需要至少2个测量时间点。"})
        return
    result = anova.repeated_measures_anova(
        df, plan.dependent_vars, bootstrap_ci=True, n_boot=getattr(plan, "n_bootstrap", 5000),
        confidence=getattr(plan, "confidence_level", .95), seed=getattr(plan, "bootstrap_seed", 42),
    )
    if result.assumption_sphericity:
        output["assumptions"]["sphericity"] = result.assumption_sphericity
    output["charts_data"]["repeated_cols"] = list(plan.dependent_vars)
    output["result"] = result
    output["charts_data"]["paired_cols"] = (plan.dependent_vars[0], plan.dependent_vars[1])


def _mixed_columns(plan):
    fields = list(plan.independent_vars or [])
    measures = list(plan.dependent_vars or [])
    subject = getattr(plan, "grouping_var", None)
    if len(fields) == 1 and len(measures) >= 2:
        return measures, fields[0], None, subject or None
    if len(fields) == 2 and len(measures) == 1:
        return measures, fields[0], fields[1], subject or "subject"
    raise MissingDataError("宽表需选多列测量和一个组间因素。长表需指定测量、组间因素、时点和编号。")


@_register("mixed_anova")
def _run_mixed_anova(df, plan, output):
    measures, between, within, subject = _mixed_columns(plan)
    result = anova.mixed_anova(
        df, measures, within=within, subject=subject, between=between,
        confidence=getattr(plan, "confidence_level", .95),
        n_boot=getattr(plan, "n_bootstrap", 5000), seed=getattr(plan, "bootstrap_seed", 42),
    )
    output["result"] = result
    if result.assumption_sphericity:
        output["assumptions"]["sphericity"] = result.assumption_sphericity


# ==================== 相关分析 ====================

def _correlation_input(df, plan):
    """将相关分析中的无穷测量值交给原有缺失策略，绘图复用同一处理。"""
    if plan.test_type not in ("pearson_corr", "spearman_corr", "partial_corr", "point_biserial"):
        return df
    frame = df
    for col in plan.dependent_vars or []:
        if col not in df or not df.columns.is_unique:
            continue
        try:
            values = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError):
            continue  # 普通相关会忽略非数值列，不能在这里把类别强转成空列。
        if np.isinf(values).any() or values.dtype != df[col].dtype:
            if frame is df:
                frame = df.copy(deep=False)
            frame[col] = finite_measurement(values)
    return frame


def _correlation_charts(result):
    charts = {
        "corr_matrix": result.corr_matrix,
        "corr_n": result.n_matrix,
        "corr_stars": result.sig_mask,
        "corr_label": result.method_label(),
        "corr_symbol": "ρ" if result.test_type.endswith("spearman") else "r",
        "corr_holm": result.uses_holm,
    }
    if result.test_type in ("pearson", "spearman"):
        # 非数值列可能已从矩阵移除。按实际参与计算的列选取散点。
        charts["scatter_cols"] = list(result.corr_matrix.columns[:2])
        charts["scatter_fit"] = result.test_type == "pearson"
    return charts


@_register("pearson_corr")
def _run_correlation(df, plan, output):
    cols = plan.dependent_vars
    result = correlation.correlation_matrix(df, cols, "pearson", confidence=plan.confidence_level)
    output["result"] = result
    output["descriptive"] = descriptive.descriptive_stats(df[list(result.corr_matrix)].apply(finite_measurement))
    output["charts_data"].update(_correlation_charts(result))


@_register("spearman_corr")
def _run_spearman_corr(df, plan, output):
    cols = plan.dependent_vars
    result = correlation.correlation_matrix(df, cols, "spearman", confidence=plan.confidence_level)
    output["result"] = result
    output["descriptive"] = descriptive.descriptive_stats(df[list(result.corr_matrix)].apply(finite_measurement))
    output["charts_data"].update(_correlation_charts(result))


@_register("partial_corr")
def _run_partial_corr(df, plan, output):
    cols = plan.dependent_vars
    if len(cols) < 3:
        output["errors"].append({"severity": "error", "message": "偏相关分析至少需要3个变量（2个分析变量 + 至少1个控制变量）。"})
        return
    result = correlation.partial_correlation(df, cols, confidence=plan.confidence_level)
    output["result"] = result
    output["descriptive"] = descriptive.descriptive_stats(df[cols].apply(finite_measurement).dropna())
    output["charts_data"].update(_correlation_charts(result))


@_register("point_biserial")
def _run_point_biserial(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "点二列相关需要指定一个连续变量和一个二分类变量。"})
        return
    result = correlation.point_biserial_corr(df, dv, iv, confidence=plan.confidence_level)
    output["result"] = result
    sample, _, _ = grouped_sample(df, dv, iv)
    output["descriptive"] = descriptive.grouped_descriptive(sample, dv, iv)


# ==================== 卡方检验 ====================

@_register("chi_square_independence")
def _run_chi_square(df, plan, output):
    if len(plan.independent_vars) >= 2:
        col1, col2 = plan.independent_vars[0], plan.independent_vars[1]
    elif len(plan.independent_vars) >= 1 and len(plan.dependent_vars) >= 1:
        col1, col2 = plan.independent_vars[0], plan.dependent_vars[0]
    else:
        output["errors"].append({"severity": "error", "message": "卡方检验需要指定两个分类变量。"})
        return
    result = chi_square.chi_square_independence(df, col1, col2)
    output["result"] = result
    output["charts_data"]["contingency"] = result.contingency_table


@_register("chi_square_gof")
def _run_chi_square_gof(df, plan, output):
    if not plan.dependent_vars:
        output["errors"].append({"severity": "error", "message": "卡方拟合优度检验需要指定一个分类变量。"})
        return
    col = plan.dependent_vars[0]
    result = chi_square.chi_square_gof(df, col)
    output["result"] = result
    output["charts_data"]["contingency"] = result.contingency_table


# ==================== 回归分析 ====================

def _regression_descriptive(df, dv, ivs, output):
    sample = regression.regression_sample(df, dv, ivs)
    output["descriptive"] = descriptive.descriptive_stats(sample, [dv, *ivs])
    if len(sample) < len(df):
        output["errors"].append({
            "severity": "warning",
            "message": f"回归变量含缺失、非数值或无穷值，预处理后另排除 {len(df) - len(sample)} 行，有效 N={len(sample)}。",
        })


@_register("linear_regression")
def _run_linear_regression(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv or len(plan.dependent_vars) != 1 or len(plan.independent_vars) != 1:
        output["errors"].append({"severity": "error", "message": "简单线性回归只允许一个因变量和一个自变量。多个自变量请使用多元回归。"})
        return
    result = regression.linear_regression(df, dv, iv)
    output["result"] = result
    _regression_descriptive(df, dv, [iv], output)
    output["charts_data"]["scatter_cols"] = [iv, dv]


@_register("multiple_regression")
def _run_multiple_regression(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    ivs = plan.independent_vars
    if not dv or len(ivs) < 2:
        output["errors"].append({"severity": "error", "message": "多元回归需要指定一个因变量和至少两个自变量。"})
        return
    result = regression.multiple_regression(df, dv, ivs)
    output["result"] = result
    _regression_descriptive(df, dv, ivs, output)
    output["charts_data"]["scatter_cols"] = ([ivs[0], dv] if ivs else [])
    # 首个预测变量的原始散点不能代表控制其他变量后的效应。
    output["charts_data"]["scatter_fit"] = False


@_register("hierarchical_regression")
def _run_hierarchical_regression(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    blocks = plan.blocks
    if not dv or not blocks or len(blocks) < 2:
        output["errors"].append({"severity": "error", "message": "层次回归需要指定一个因变量和至少2个变量块（blocks）。"})
        return
    result = regression.hierarchical_regression(df, dv, blocks)
    output["result"] = result
    all_ivs = [v for block in blocks for v in block]
    _regression_descriptive(df, dv, all_ivs, output)


# ==================== Logistic 回归 ====================

_CATEGORICAL_METHODS = {"binary_logistic", "ordinal_logistic", "multinomial_logistic"}


def _run_categorical(df, plan, output, fit):
    if len(plan.dependent_vars) != 1 or not plan.independent_vars:
        output["errors"].append({"severity":"error", "message":"请选择一个分类结局及至少一个预测变量。"})
        return
    options = {"confidence": getattr(plan, "confidence_level", .95)}
    if plan.test_type == "ordinal_logistic":
        options["order"] = getattr(plan, "category_order", None)
    else:
        options["reference"] = getattr(plan, "reference_category", None)
    if plan.test_type == "binary_logistic":
        options["threshold"] = getattr(plan, "classification_threshold", .5)
    dv, ivs = plan.dependent_vars[0], plan.independent_vars
    result = fit(df, dv, ivs, **options)
    meta = output.get("missing_meta") or {}
    if meta.get("imputed_cells"):
        result.warning += " 已按设置插补预测变量，常规标准误未计入插补的不确定性。"
    output["result"] = result
    output["descriptive"] = descriptive.descriptive_stats(df, ivs)


@_register("binary_logistic")
def _run_binary_logistic(df, plan, output):
    _run_categorical(df, plan, output, logistic_regression.binary_logistic)


@_register("ordinal_logistic")
def _run_ordinal_logistic(df, plan, output):
    _run_categorical(df, plan, output, logistic_regression.ordinal_logistic)


@_register("multinomial_logistic")
def _run_multinomial_logistic(df, plan, output):
    _run_categorical(df, plan, output, logistic_regression.multinomial_logistic)


# ==================== MANOVA ====================

@_register("manova")
def _run_manova(df, plan, output):
    dvs = plan.dependent_vars
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dvs or len(dvs) < 2 or not iv:
        output["errors"].append({"severity": "error", "message": "MANOVA需要指定至少2个因变量和1个分组自变量。"})
        return
    covs = plan.covariates if plan.covariates else None
    try:
        result = manova_mod.manova(df, dvs, iv, covariates=covs,
                                   confidence=getattr(plan, "confidence_level", .95))
    except ValueError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})
        return
    output["result"] = result
    output["descriptive"] = result.descriptive


# ==================== HLM 多层线性模型 ====================

@_register("hlm")
def _run_hlm(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    ivs = plan.independent_vars
    group_col = plan.grouping_var
    if not dv or not ivs or not group_col:
        output["errors"].append({"severity": "error", "message": "多层线性模型需要指定因变量、固定效应预测变量和分组变量（grouping_var，如班级/学校）。"})
        return
    if group_col not in df.columns:
        output["errors"].append({"severity": "error", "message": f"未找到分组列「{group_col}」。"})
        return
    result = hlm_mod.run_hlm(
        df, dv, group_col, ivs,
        centering=getattr(plan, "centering", "none") or "none",
        random_slopes=list(getattr(plan, "random_slopes", None) or []) or None,
    )
    output["result"] = result
    meta = output.get("missing_meta")
    if meta is not None:
        meta["description_zh"] += f" 多层模型实际使用 {result.n_total} 条有效观测，共 {result.n_groups} 组。"


# ==================== SEM 结构方程模型 ====================

@_register("sem")
def _run_sem(df, plan, output):
    factor_structure = getattr(plan, "factor_structure", None)
    structural_paths = getattr(plan, "structural_paths", None)
    if not factor_structure or not structural_paths:
        output["errors"].append({"severity": "error", "message": "SEM 需要指定因子结构（factor_structure）和结构路径（structural_paths，如 ['焦虑 ~ 自尊', '孤独 ~ 焦虑']）。"})
        return
    result = sem_mod.structural_equation_model(
        df, factor_structure, structural_paths,
        n_bootstrap=getattr(plan, "n_bootstrap", 200),
        bootstrap_seed=getattr(plan, "bootstrap_seed", 42),
        confidence=getattr(plan, "confidence_level", .95),
    )
    if result.converged is False or (not result.fit_indices and result.warnings):
        output["errors"].append({"severity": "error", "message": result.warnings[0]})
    output["result"] = result


# ==================== 信度分析 ====================

@_register("cronbach_alpha")
def _run_cronbach_alpha(df, plan, output):
    items = plan.dependent_vars
    if len(items) < 2:
        output["errors"].append({"severity": "error", "message": "Cronbach's α 至少需要2道题目。"})
        return
    try:
        result = reliability.cronbach_alpha(
            df, items, confidence=plan.confidence_level, full_precision=True,
        )
    except reliability.AlphaInputError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})
        return
    if output.get("missing_strategy") == "pairwise":
        output["missing_meta"]["description_zh"] = (
            f"Cronbach's α、题总相关及删除后α统一使用所选题项的完整作答（N = {result.n_cases}）。"
        )
    output["result"] = result
    output["descriptive"] = result.item_stats


@_register("split_half")
def _run_split_half(df, plan, output):
    items = plan.dependent_vars
    if len(items) < 4:
        output["errors"].append({"severity": "error", "message": "分半信度至少需要4道题目（每半至少2道）。"})
        return
    result = reliability.split_half_reliability(
        df, items, confidence=plan.confidence_level, full_precision=True,
    )
    output["result"] = result


@_register("mcdonald_omega")
def _run_mcdonald_omega(df, plan, output):
    items = plan.dependent_vars
    if len(items) < 3:
        output["errors"].append({"severity": "error", "message": "McDonald's ω 至少需要 3 道题目。"})
        return
    try:
        result = reliability.mcdonald_omega(
            df, items, n_bootstrap=plan.n_bootstrap, random_state=plan.bootstrap_seed,
            confidence=plan.confidence_level)
        output["result"] = result
        output["descriptive"] = descriptive.descriptive_stats(df, items)
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"McDonald's ω 计算失败：{e}"})


@_register("composite_reliability")
def _run_composite_reliability(df, plan, output):
    factor_structure = getattr(plan, "factor_structure", None)
    if not factor_structure or not isinstance(factor_structure, dict):
        output["errors"].append({
            "severity": "error",
            "message": "组合信度（CR）需要指定因子结构（哪些题目属于哪个因子）。",
        })
        return
    try:
        result = reliability.composite_reliability(df, factor_structure)
        output["result"] = result
        all_items = [it for items in factor_structure.values() for it in items]
        output["descriptive"] = descriptive.descriptive_stats(df, all_items)
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"CR 计算失败：{e}"})


@_register("icc")
def _run_icc(df, plan, output):
    raters = plan.rater_cols or plan.dependent_vars
    icc_type = getattr(plan, "icc_type", "ICC2")
    if len(raters) < 2:
        output["errors"].append({"severity": "error", "message": "ICC 至少需要 2 个评分者列。"})
        return
    try:
        result = reliability.intraclass_correlation(df, raters, icc_type=icc_type, confidence=plan.confidence_level)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"ICC 计算失败：{e}"})


@_register("test_retest")
def _run_test_retest(df, plan, output):
    t1 = plan.time1_col or (plan.dependent_vars[0] if plan.dependent_vars else None)
    t2 = plan.time2_col or (plan.dependent_vars[1] if len(plan.dependent_vars) > 1 else None)
    if not t1 or not t2:
        output["errors"].append({
            "severity": "error",
            "message": "重测信度需要指定两次测量列（time1_col 与 time2_col）。",
        })
        return
    try:
        result = reliability.test_retest_reliability(df, t1, t2, confidence=plan.confidence_level)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"重测信度计算失败：{e}"})


@_register("cohens_kappa")
def _run_cohens_kappa(df, plan, output):
    r1 = plan.rater1_col or (plan.dependent_vars[0] if plan.dependent_vars else None)
    r2 = plan.rater2_col or (plan.dependent_vars[1] if len(plan.dependent_vars) > 1 else None)
    if not r1 or not r2:
        output["errors"].append({
            "severity": "error",
            "message": "Cohen's κ 需要指定两个评分者列（rater1_col 与 rater2_col）。",
        })
        return
    try:
        result = reliability.cohens_kappa(
            df, r1, r2, weights=plan.kappa_weights,
            confidence=plan.confidence_level, category_order=getattr(plan, "category_order", None))
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"Cohen's κ 计算失败：{e}"})


@_register("fleiss_kappa")
def _run_fleiss_kappa(df, plan, output):
    raters = plan.rater_cols or plan.dependent_vars
    if len(raters) < 3:
        output["errors"].append({
            "severity": "error",
            "message": "Fleiss' κ 至少需要 3 个评分者。两人一致请用 Cohen's κ。",
        })
        return
    try:
        result = reliability.fleiss_kappa(df, raters)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"Fleiss' κ 计算失败：{e}"})


# ==================== 效度分析 ====================

@_register("cvi")
def _run_cvi(df, plan, output):
    """内容效度指数（CVI）。
    评分矩阵优先从 plan.expert_ratings（DataFrame）读取；
    若未提供，则尝试用主数据 df 中 plan.dependent_vars 列（每列=一位专家）。
    """
    ratings = plan.expert_ratings
    if ratings is None and plan.dependent_vars:
        ratings = df[plan.dependent_vars]
    if ratings is None or (hasattr(ratings, "empty") and ratings.empty):
        output["errors"].append({
            "severity": "error",
            "message": "CVI 需要专家评分矩阵：题目×专家（每格 1-4 分相关性评分）。",
        })
        return
    try:
        result = validity.content_validity_index(ratings)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"CVI 计算失败：{e}"})


@_register("ave")
def _run_ave(df, plan, output):
    """聚合效度（AVE）：基于 CFA 标准化载荷。"""
    factor_structure = getattr(plan, "factor_structure", None)
    if not factor_structure or not isinstance(factor_structure, dict):
        output["errors"].append({
            "severity": "error",
            "message": "AVE 需要指定因子结构（与 CFA 一致）。",
        })
        return
    try:
        from . import cfa as cfa_mod
        cfa_result = cfa_mod.confirmatory_factor_analysis(df, factor_structure)
        if (cfa_result.is_fallback or cfa_result.converged is not True
                or cfa_result.loadings is None or not cfa_result.ave_per_factor):
            output["errors"].append({
                "severity": "error",
                "message": "CFA 载荷估计失败，无法计算 AVE。请检查因子结构与样本量。",
            })
            return
        loadings_long = cfa_mod._extract_loadings_long(cfa_result.loadings, factor_structure)
        result = validity.average_variance_extracted(loadings_long)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"AVE 计算失败：{e}"})


@_register("discriminant_fl")
def _run_discriminant_fl(df, plan, output):
    """区分效度（Fornell-Larcker）：先跑 CFA 拿载荷与因子相关。"""
    factor_structure = getattr(plan, "factor_structure", None)
    if not factor_structure or len(factor_structure) < 2:
        output["errors"].append({
            "severity": "error",
            "message": "Fornell-Larcker 至少需要 2 个因子。",
        })
        return
    try:
        from . import cfa as cfa_mod
        cfa_result = cfa_mod.confirmatory_factor_analysis(df, factor_structure)
        if (not cfa_result.is_fallback and cfa_result.converged is True
                and cfa_result.fl_matrix is not None and cfa_result.discriminant_fl_pass is not None):
            result = validity.ValidityResult(
                test_type="discriminant_fl",
                main_value=1.0 if cfa_result.discriminant_fl_pass else 0.0,
                detail=cfa_result.fl_matrix,
                interpretation="对角线为 √AVE，下三角为模型潜因子相关。两个因子的 √AVE 都应大于该相关的绝对值。",
                warning="" if cfa_result.discriminant_fl_pass else "⚠ Fornell-Larcker 区分效度未通过。",
                fornell_larcker_pass=cfa_result.discriminant_fl_pass,
                n_cases=len(factor_structure),
            )
            output["result"] = result
        else:
            output["errors"].append({
                "severity": "error",
                "message": "缺少收敛的 CFA、有效标准化载荷或完整因子相关，无法判断 Fornell-Larcker。",
            })
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"Fornell-Larcker 计算失败：{e}"})


@_register("discriminant_htmt")
def _run_discriminant_htmt(df, plan, output):
    factor_structure = getattr(plan, "factor_structure", None)
    if not factor_structure or len(factor_structure) < 2:
        output["errors"].append({
            "severity": "error",
            "message": "HTMT 至少需要 2 个因子。",
        })
        return
    try:
        result = validity.discriminant_htmt(df, factor_structure)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"HTMT 计算失败：{e}"})


@_register("criterion_validity")
def _run_criterion_validity(df, plan, output):
    items = plan.dependent_vars
    crit = plan.criterion_col or (plan.independent_vars[0] if plan.independent_vars else None)
    kind = getattr(plan, "criterion_kind", "concurrent")
    if not items or not crit:
        output["errors"].append({
            "severity": "error",
            "message": "效标效度需要量表题目（dependent_vars）和外部效标列（criterion_col）。",
        })
        return
    try:
        result = validity.criterion_validity(df, items, crit, kind=kind, confidence=plan.confidence_level)
        output["result"] = result
        output["charts_data"]["scatter_cols"] = [validity.criterion_score_label(crit), crit]
        output["charts_data"]["scatter_fit"] = False
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"效标效度计算失败：{e}"})


# ==================== AI 题目预审（v3.8） ====================

@_register("ai_item_review")
def _run_ai_item_review(df, plan, output):
    """AI 模拟 4 位专家对题目相关性预审（**非正式 CVI**）。"""
    from src.questionnaire.ai_content_review import ai_content_review
    from src.llm_gateway import LLMUnavailableError

    # 题目源：textarea 文本优先；fallback 到 dependent_vars（即列头）
    items: list = []
    if plan.items_text and plan.items_text.strip():
        items = [ln.strip() for ln in plan.items_text.splitlines() if ln.strip()]
    elif plan.dependent_vars:
        items = list(plan.dependent_vars)

    if not items:
        output["errors"].append({
            "severity": "error",
            "message": "题目列表为空：请在 items_text 中粘贴题目，或在 dependent_vars 中选择题目列。",
        })
        return

    if len(items) < 3:
        output["errors"].append({
            "severity": "error",
            "message": f"AI 预审至少需要 3 道题，当前 {len(items)} 道。",
        })
        return

    if not plan.construct_name or not plan.construct_definition:
        output["errors"].append({
            "severity": "error",
            "message": "构念名（construct_name）和构念定义（construct_definition）都必填。",
        })
        return

    # 可选 KB 查询（直接 dict 命中即可，不做模糊匹配）
    kb_def = None
    try:
        from src.questionnaire.construct_kb import CONSTRUCTS
        rec = CONSTRUCTS.get(plan.construct_name)
        if rec:
            kb_def = rec.get("definition")
    except Exception:
        pass

    try:
        result = ai_content_review(
            items=items,
            construct_name=plan.construct_name,
            construct_definition=plan.construct_definition,
            kb_definition=kb_def,
            n_personas=plan.n_personas or 4,
        )
        output["result"] = result
    except LLMUnavailableError as e:
        output["errors"].append({
            "severity": "error",
            "message": f"AI 预审失败：{e}。请检查 LLM 配置或稍后重试。",
        })
    except Exception as e:
        output["errors"].append({
            "severity": "error",
            "message": f"AI 预审失败：{e}",
        })


@_register("known_groups_validity")
def _run_known_groups_validity(df, plan, output):
    items = plan.dependent_vars
    group = plan.grouping_var or (plan.independent_vars[0] if plan.independent_vars else None)
    if not items or not group:
        output["errors"].append({
            "severity": "error",
            "message": "已知组别效度需要量表题目和分组变量。",
        })
        return
    try:
        result = validity.known_groups_validity(df, items, group)
        output["result"] = result
    except Exception as e:
        output["errors"].append({"severity": "error", "message": f"已知组别效度计算失败：{e}"})


# ==================== 非参数检验 ====================

@_register("mann_whitney")
def _run_mann_whitney(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "Mann-Whitney U检验需要指定一个因变量和一个二分类分组变量。"})
        return
    result = nonparametric.mann_whitney(df, dv, iv)
    output["result"] = result
    output["descriptive"] = result.group_stats
    output["charts_data"]["box_data"] = {"dv": dv, "iv": iv}


@_register("wilcoxon")
def _run_wilcoxon(df, plan, output):
    if len(plan.dependent_vars) < 2:
        output["errors"].append({"severity": "error", "message": "Wilcoxon符号秩检验需要指定两个配对测量变量。"})
        return
    col1, col2 = plan.dependent_vars[0], plan.dependent_vars[1]
    result = nonparametric.wilcoxon_signed_rank(df, col1, col2)
    output["result"] = result
    output["descriptive"] = result.group_stats


@_register("kruskal_wallis")
def _run_kruskal_wallis(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    if not dv or not iv:
        output["errors"].append({"severity": "error", "message": "Kruskal-Wallis H检验需要指定一个因变量和一个多分类分组变量。"})
        return
    # 支持通过 plan 传入 mc_method
    mc_method = getattr(plan, "mc_method", "holm") or "holm"
    result = nonparametric.kruskal_wallis(df, dv, iv, mc_method=mc_method)
    output["result"] = result
    output["descriptive"] = result.group_stats
    output["charts_data"]["box_data"] = {"dv": dv, "iv": iv}


@_register("friedman")
def _run_friedman(df, plan, output):
    items = plan.dependent_vars
    if len(items) < 3:
        output["errors"].append({"severity": "error", "message": "Friedman检验需要至少3个重复测量变量。"})
        return
    result = nonparametric.friedman_test(df, items)
    output["result"] = result
    output["descriptive"] = result.group_stats


# ==================== 因素分析 ====================

@_register("exploratory_factor_analysis")
@_register("efa")
def _run_efa(df, plan, output):
    items = plan.dependent_vars
    if len(items) < 3:
        output["errors"].append({"severity": "error", "message": "探索性因素分析（EFA）至少需要3道题目。"})
        return
    result = factor_analysis.exploratory_factor_analysis(df, items)
    output["result"] = result
    output["descriptive"] = descriptive.descriptive_stats(df, items)
    output["charts_data"]["scree_data"] = result.eigenvalues


@_register("cfa")
def _run_cfa(df, plan, output):
    """验证性因素分析（CFA）"""
    from . import cfa as cfa_mod
    spec = getattr(plan, "factor_structure", None) or getattr(plan, "factor_names", None)
    items = list(dict.fromkeys(item for cols in spec.values() for item in cols)) if isinstance(spec, dict) else plan.dependent_vars
    if len(items) < 3:
        output["errors"].append({"severity": "error", "message": "CFA至少需要3个观测变量（题目）。"})
        return

    # 从plan中提取因子信息（如果有的话）
    n_factors_hint = getattr(plan, "n_factors", None) or 1
    factor_names = getattr(plan, "factor_names", None)
    factor_structure = getattr(plan, "factor_structure", None)

    if factor_structure and isinstance(factor_structure, dict):
        # v3.7：UI 直接传入因子结构
        factors = factor_structure
    elif factor_names and isinstance(factor_names, dict):
        # 用户指定了因子-题目映射（向后兼容旧字段）
        factors = factor_names
    else:
        # 自动将题目均分到n_factors_hint个因子
        n_items = len(items)
        factors = {}
        for f_idx in range(int(n_factors_hint)):
            f_name = f"因子{f_idx + 1}"
            start = f_idx * (n_items // int(n_factors_hint))
            end = start + (n_items // int(n_factors_hint)) if f_idx < int(n_factors_hint) - 1 else n_items
            factors[f_name] = items[start:end]

    try:
        result = cfa_mod.confirmatory_factor_analysis(df, factors)
        output["result"] = result
        if result.fit_indices is None and not result.is_fallback:
            output["errors"].append({"severity": "error", "message": result.fit_summary_zh or "无法估计因子模型。"})
            return
        output["descriptive"] = descriptive.descriptive_stats(df, items)
    except ImportError as e:
        output["errors"].append({
            "severity": "warning",
            "message": f"CFA需要 semopy 库，请执行 pip install semopy。已降级为探索性参考分析。错误: {e}",
        })
        # 降级到 EFA
        _run_efa(df, plan, output)
    except Exception as e:
        output["errors"].append({
            "severity": "error",
            "message": f"CFA分析失败: {e}",
        })


# ==================== 高级分析 ====================

@_register("ancova")
def _run_ancova(df, plan, output):
    dv = plan.dependent_vars[0] if plan.dependent_vars else None
    iv = plan.independent_vars[0] if plan.independent_vars else None
    covs = plan.covariates if plan.covariates else []
    if not dv or not iv or not covs:
        output["errors"].append({"severity": "error", "message": "ANCOVA需要指定一个因变量、一个分组变量和至少一个协变量。"})
        return
    try:
        result = advanced.ancova(df, dv, iv, covs, confidence=getattr(plan, "confidence_level", .95))
    except ValueError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})
        return
    output["result"] = result
    output["descriptive"] = result.descriptive


@_register("mediation")
def _run_mediation(df, plan, output):
    all_vars = plan.independent_vars + plan.dependent_vars
    if len(all_vars) < 3:
        output["errors"].append({"severity": "error", "message": "中介分析需要指定自变量(X)、中介变量(M)和因变量(Y)共3个不同变量。"})
        return
    x = all_vars[0]
    # 支持多个中介变量：中间所有变量都是中介变量
    mediators = all_vars[1:-1]
    y = all_vars[-1]
    # 如果只有一个中介，保持向后兼容（传字符串）
    if len(mediators) == 1:
        m_arg = mediators[0]
    else:
        m_arg = mediators
    covs = getattr(plan, "covariates", None)
    try:
        output["result"] = advanced.mediation_analysis(
            df, x, m_arg, y,
            n_bootstrap=getattr(plan, "n_bootstrap", 5000),
            seed=getattr(plan, "bootstrap_seed", 42),
            confidence=getattr(plan, "confidence_level", .95),
            method=getattr(plan, "bootstrap_method", "bc"),
            covariates=list(covs) if covs else None,
        )
        intervals = getattr(output["result"], "bootstrap_ci", None)
        if isinstance(intervals, pd.DataFrame) and not intervals.empty:
            output.setdefault("charts_data", {})["mediation_intervals"] = {
                "table": intervals, "variables": list(all_vars),
            }
            if len(mediators) == 1 and isinstance(getattr(output["result"], "coef_table", None), pd.DataFrame):
                output["charts_data"]["mediation_data"] = {
                    "coef_table": output["result"].coef_table, "bootstrap_ci": intervals,
                    "variables": list(all_vars),
                }
    except advanced.MediationInputError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})


@_register("moderation")
def _run_moderation(df, plan, output):
    if len(plan.dependent_vars) < 1 or len(plan.independent_vars) < 2:
        output["errors"].append({"severity": "error", "message": "调节分析需要指定自变量(X)、调节变量(M)和因变量(Y)。"})
        return
    x = plan.independent_vars[0]
    m = plan.independent_vars[1] if len(plan.independent_vars) > 1 else None
    y = plan.dependent_vars[0]
    if not m:
        output["errors"].append({"severity": "error", "message": "调节分析需要两个自变量（预测变量和调节变量）。"})
        return
    covs = getattr(plan, "covariates", None)
    try:
        result = advanced.moderation_analysis(
            df, x, m, y, covariates=list(covs) if covs else None,
            confidence=getattr(plan, "confidence_level", .95),
        )
    except ValueError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})
        return
    output["result"] = result
    if getattr(result, "simple_slopes", None) is not None and not result.simple_slopes.empty:
        output.setdefault("charts_data", {})["simple_slopes"] = {
            "table": result.simple_slopes, "x": x, "m": m, "y": y,
        }
    if getattr(result, "jn_result", None):
        output.setdefault("charts_data", {})["johnson_neyman"] = {
            "jn_result": result.jn_result, "x": x, "m": m,
        }


@_register("serial_mediation")
def _run_serial_mediation(df, plan, output):
    all_vars = plan.independent_vars + plan.dependent_vars
    if len(all_vars) < 4:
        output["errors"].append({
            "severity": "error",
            "message": "链式中介（PROCESS Model 6）需要按顺序指定 X、M1、M2、Y 共 4 个不同变量。",
        })
        return
    x, m1, m2, y = all_vars[0], all_vars[1], all_vars[2], all_vars[-1]
    covs = getattr(plan, "covariates", None)
    try:
        res = advanced.serial_mediation_analysis(
            df, x, [m1, m2], y,
            covariates=list(covs) if covs else None,
            n_bootstrap=getattr(plan, "n_bootstrap", 5000),
            seed=getattr(plan, "bootstrap_seed", 42),
            confidence=getattr(plan, "confidence_level", .95),
            method=getattr(plan, "bootstrap_method", "bc"),
        )
        output["result"] = res
        if isinstance(res.bootstrap_ci, pd.DataFrame) and not res.bootstrap_ci.empty:
            output.setdefault("charts_data", {})["mediation_intervals"] = {
                "table": res.bootstrap_ci, "variables": [x, m1, m2, y],
            }
    except advanced.MediationInputError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})


@_register("moderated_mediation")
def _run_moderated_mediation(df, plan, output):
    all_vars = plan.independent_vars + plan.dependent_vars
    # 约定顺序：independent_vars = [X, M, W]（或 [X, M] + grouping_var=W），dependent_vars = [Y]
    if len(plan.independent_vars) >= 3 and len(plan.dependent_vars) >= 1:
        x, m, w = plan.independent_vars[0], plan.independent_vars[1], plan.independent_vars[2]
        y = plan.dependent_vars[0]
    elif len(plan.independent_vars) >= 2 and plan.grouping_var and len(plan.dependent_vars) >= 1:
        x, m, w, y = plan.independent_vars[0], plan.independent_vars[1], plan.grouping_var, plan.dependent_vars[0]
    elif len(all_vars) >= 4:
        x, m, w, y = all_vars[0], all_vars[1], all_vars[2], all_vars[-1]
    else:
        output["errors"].append({
            "severity": "error",
            "message": "有调节的中介（PROCESS）需要指定 X、M、调节变量 W 和因变量 Y。",
        })
        return
    covs = getattr(plan, "covariates", None)
    try:
        res = advanced.moderated_mediation_analysis(
            df, x, m, y, w,
            model_type=getattr(plan, "process_model", "model7") or "model7",
            covariates=list(covs) if covs else None,
            n_bootstrap=getattr(plan, "n_bootstrap", 5000),
            seed=getattr(plan, "bootstrap_seed", 42),
            confidence=getattr(plan, "confidence_level", .95),
            method=getattr(plan, "bootstrap_method", "bc"),
        )
        output["result"] = res
        if isinstance(res.conditional_indirect, pd.DataFrame) and not res.conditional_indirect.empty:
            output.setdefault("charts_data", {})["conditional_indirect"] = {
                "table": res.conditional_indirect, "w": w,
            }
    except advanced.MediationInputError as exc:
        output["errors"].append({"severity": "error", "message": str(exc)})


@_register("cmv")
@_register("harman")
@_register("common_method_bias")
def _run_common_method_bias(df, plan, output):
    from . import cmv as cmv_mod
    items = plan.scale_items or plan.dependent_vars
    factor_structure = getattr(plan, "factor_structure", None)
    if not items and not factor_structure:
        output["errors"].append({
            "severity": "error",
            "message": "共同方法偏差检验需要指定量表题项列表或因子结构。",
        })
        return
    try:
        output["result"] = cmv_mod.common_method_bias(
            df, items=items or None, factor_structure=factor_structure,
        )
    except Exception as exc:
        output["errors"].append({"severity": "error", "message": f"共同方法偏差检验失败：{exc}"})


@_register("measurement_invariance")
def _run_measurement_invariance(df, plan, output):
    from . import invariance as inv_mod
    factor_structure = getattr(plan, "factor_structure", None)
    group_col = plan.grouping_var or (plan.independent_vars[0] if plan.independent_vars else None)
    if not factor_structure or not group_col:
        output["errors"].append({
            "severity": "error",
            "message": "测量不变性检验需要指定因子结构（factor_structure）和分组变量（grouping_var）。",
        })
        return
    try:
        output["result"] = inv_mod.measurement_invariance(df, factor_structure, group_col)
    except Exception as exc:
        output["errors"].append({"severity": "error", "message": f"测量不变性检验失败：{exc}"})


def _study_sources(plan):
    mc = getattr(plan, "meta_cols", None) or {}
    effect_col = mc.get("effect_col") or (plan.dependent_vars[0] if plan.dependent_vars else "effect_size")
    se_col = mc.get("se_col")
    if not (se_col or mc.get("ci_lower_col") or mc.get("ci_upper_col")):
        se_col = (plan.independent_vars[0] if plan.independent_vars else
                  plan.dependent_vars[1] if len(plan.dependent_vars) > 1 else None)
    return effect_col, se_col


@_register("meta_analysis")
def _run_meta_analysis(df, plan, output):
    from . import meta_analysis as meta_mod
    mc = getattr(plan, "meta_cols", None) or {}
    effect_col, se_col = _study_sources(plan)
    label_col = mc.get("label_col") or plan.grouping_var
    effect_type = mc.get("effect_type", "d")
    model = mc.get("model", "random")
    if effect_col not in df.columns:
        output["errors"].append({"severity": "error", "message": f"元分析未找到效应量列「{effect_col}」。"})
        return
    try:
        res = meta_mod.run_meta_analysis(
            df,
            effect_col=effect_col,
            se_col=se_col,
            ci_lower_col=mc.get("ci_lower_col"),
            ci_upper_col=mc.get("ci_upper_col"),
            input_confidence=mc.get("input_confidence"),
            label_col=label_col,
            effect_type=effect_type,
            model=model,
            confidence=getattr(plan, 'confidence_level', .95),
            generate_plot=False,
        )
        output["result"] = res
        output.setdefault("charts_data", {})["meta_forest"] = {"result": res}
        output["charts_data"]["meta_funnel"] = {"result": res}
    except Exception as exc:
        output["errors"].append({"severity": "error", "message": f"元分析失败：{exc}"})


@_register("clpm")
def _run_clpm(df, plan, output):
    from .longitudinal import cross_lagged_panel_model
    from .panel_spec import from_plan
    try:
        spec = from_plan(plan, "clpm")
        output["result"] = cross_lagged_panel_model(
            df, spec.x, spec.y, random_intercept=spec.random_intercept,
            confidence=getattr(plan,"confidence_level",.95))
    except (ValueError,ImportError) as exc:
        output["errors"].append({"severity":"error","message":f"交叉滞后模型失败。{exc}"})


@_register("lgcm")
def _run_lgcm(df, plan, output):
    from .longitudinal import latent_growth_curve_model
    from .panel_spec import from_plan
    try:
        spec = from_plan(plan, "lgcm")
        output["result"] = latent_growth_curve_model(
            df, spec.waves, time_scores=spec.times, predictors=spec.predictors,
            confidence=getattr(plan,"confidence_level",.95))
    except ValueError as exc:
        output["errors"].append({"severity":"error","message":f"潜增长曲线模型失败。{exc}"})


# ===========================================================================
# 主调度函数
# ===========================================================================

def _latent_columns(plan):
    factors = getattr(plan, "factor_structure", None) or getattr(plan, "factor_names", None)
    if isinstance(factors, dict):
        return list(dict.fromkeys(v for cols in factors.values() for v in cols))
    return list(plan.dependent_vars or [])


_LATENT_METHODS = {"sem", "structural_equation_model", "cfa", "confirmatory_factor_analysis"}


_RATING_METHODS = {"cohens_kappa", "fleiss_kappa"}
_CMV_METHODS = {"common_method_bias", "cmv", "harman"}
_SCALE_METHODS = _CMV_METHODS | {"icc", "cronbach_alpha", "mcdonald_omega", "mcdonalds_omega", "omega",
                  "split_half", "test_retest", "efa", "exploratory_factor_analysis"}


def _scale_items(plan):
    items = list(plan.dependent_vars or [])
    if plan.test_type in _CMV_METHODS:
        return list(plan.scale_items or items or dict.fromkeys(
            name for group in (plan.factor_structure or {}).values() for name in group))
    if plan.test_type in ("icc", "fleiss_kappa"):
        return list(plan.rater_cols or items)
    if plan.test_type == "cohens_kappa":
        return [plan.rater1_col or (items[0] if items else None),
                plan.rater2_col or (items[1] if len(items) > 1 else None)]
    if plan.test_type == "test_retest":
        return [plan.time1_col or (items[0] if items else None),
                plan.time2_col or (items[1] if len(items) > 1 else None)]
    return items


def _criterion_columns(plan):
    criterion = plan.criterion_col or next(iter(plan.independent_vars or []), None)
    return [*plan.dependent_vars, criterion]


def _prepare_analysis_input(df, plan):
    if plan.test_type == "hlm" and getattr(plan, "missing_strategy", "") == "mean_imputation":
        prepared = df.copy()
        for name in list(plan.dependent_vars[:1]) + list(plan.independent_vars):
            if name in prepared and name != plan.grouping_var:
                prepared[name] = finite_measurement(df[name])
        return prepared
    if plan.test_type in ("ancova", "manova") and getattr(plan, "missing_strategy", "") == "mean_imputation":
        names = list(plan.dependent_vars if plan.test_type == "manova" else plan.dependent_vars[:1])
        names.extend(plan.covariates or [])
        return reliability.prepare_scale_input(df, names)
    if plan.test_type == "criterion_validity":
        return reliability.prepare_scale_input(df, _criterion_columns(plan))
    if plan.test_type == "repeated_anova":
        names = list(plan.dependent_vars)
        if not df.columns.is_unique or len(set(names)) != len(names) or not set(names).issubset(df.columns):
            raise MissingDataError("测量列缺失或重复，请确认每个时间点只选择一次。")
        result = df.copy()
        for col in names:
            result[col] = finite_measurement(df[col])
        return result
    if (plan.test_type in ("wilcoxon", "wilcoxon_signed_rank", "friedman", "mann_whitney",
                          "mann_whitney_u", "kruskal_wallis")
            and getattr(plan, "missing_strategy", "") == "mean_imputation"):
        items = list(plan.dependent_vars or [])
        if plan.test_type in ("mann_whitney", "mann_whitney_u", "kruskal_wallis"):
            items = items[:1]
        return reliability.prepare_scale_input(df, items)
    if plan.test_type in _RATING_METHODS:
        return reliability.prepare_ratings(df, _scale_items(plan))
    if plan.test_type in _CATEGORICAL_METHODS:
        if len(plan.dependent_vars) != 1:
            raise MissingDataError("请选择一个分类结局。")
        return logistic_regression.prepare_input(df, plan.dependent_vars[0], plan.independent_vars)
    if plan.test_type in _LATENT_METHODS:
        if not df.columns.is_unique:
            raise MissingDataError("存在重名列，请先调整列名。")
        variables = _latent_columns(plan)
        if not variables or not set(variables).issubset(df.columns):
            raise MissingDataError("请检查模型题目是否都存在。")
        clean = df.copy()
        for v in variables:
            clean[v] = pd.to_numeric(df[v], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return clean
    if plan.test_type in ("moderation", "moderated_mediation"):
        inputs = plan.independent_vars or []
        pos = 1 if plan.test_type == "moderation" else 2
        moderator = inputs[pos] if len(inputs) > pos else getattr(plan, "grouping_var", None)
        if moderator in df and df.columns.is_unique:
            blank = df[moderator].astype(object).map(lambda v: isinstance(v, str) and not v.strip())
            if blank.any():
                df = df.copy()
                df[moderator] = df[moderator].mask(blank)
    if plan.test_type == "cronbach_alpha":
        return reliability.prepare_alpha_input(df, plan.dependent_vars)
    if plan.test_type in _SCALE_METHODS:
        return reliability.prepare_scale_input(df, _scale_items(plan))
    return _correlation_input(df, plan)


def _imputation_roles(plan):
    """返回分组设计中的测量列和必须完整的标签列。其他分析沿用原有规则。"""
    kind = plan.test_type
    dvs = list(plan.dependent_vars or [])
    ivs = list(plan.independent_vars or [])
    if kind in ("independent_ttest", "one_way_anova", "welch_anova",
                "mann_whitney", "mann_whitney_u", "kruskal_wallis", "point_biserial"):
        return dvs[:1], ivs[:1]
    if kind == "repeated_anova":
        return dvs, []
    if kind == "two_way_anova":
        return dvs[:1], ivs[:2]
    if kind in ("ancova", "manova"):
        return (dvs if kind == "manova" else dvs[:1]) + list(plan.covariates or []), ivs[:1]
    if kind == "known_groups_validity":
        return dvs, [plan.grouping_var] if plan.grouping_var else ivs[:1]
    if kind in ("wilcoxon", "wilcoxon_signed_rank", "friedman",
                "pearson_corr", "spearman_corr", "partial_corr"):
        return dvs, []
    if kind in _SCALE_METHODS:
        return _scale_items(plan), []
    if kind in _CATEGORICAL_METHODS:
        return ivs, dvs[:1]
    if kind == "hlm":
        return dvs[:1] + ivs, [plan.grouping_var] if plan.grouping_var else []
    if kind == "chi_square_independence":
        return [], (ivs + dvs)[:2]
    if kind == "chi_square_gof":
        return [], dvs[:1]
    return None


def _handle_plan_missing(prepared, plan, strategy, numeric_vars):
    if plan.test_type == "meta_analysis" and strategy == "mean_imputation":
        # Old plans can request imputation on a table which is already complete.
        # Protect study estimates and variances, including out-of-range sentinels.
        effect, se = _study_sources(plan)
        mc = getattr(plan, "meta_cols", None) or {}
        names = [effect, se] if se and se in prepared else [
            effect, mc.get("ci_lower_col"), mc.get("ci_upper_col")]
        numeric_vars = [name for name in names if name in prepared]
    if plan.test_type == "mixed_anova":
        from .mixed_sample import mixed_records
        try:
            data, meta = mixed_records(prepared, *_mixed_columns(plan), policy=strategy,
                                       bounds=getattr(plan, "item_ranges", None))
        except (ValueError, TypeError) as exc:
            raise MissingDataError(str(exc)) from exc
        meta["description_zh"] = (f"原表 {len(prepared)} 条，保留 {len(data)} 条，"
                                  f"共 {meta['n_subjects']} 名测量完整的被试。")
        if meta["imputed_cells"]:
            meta["warnings"] = ["已按各测量时点均值插补，区间未计入插补的不确定性。"]
        return data, meta
    groups = None
    if plan.test_type in _RATING_METHODS:
        numeric_vars = _scale_items(plan)
        if strategy == "mean_imputation":
            raise MissingDataError("分类评分不能使用均值插补，请使用完整评分。")
    if strategy == "listwise" and plan.test_type in _CATEGORICAL_METHODS:
        numeric_vars = [*plan.dependent_vars, *plan.independent_vars]
    if strategy == "mean_imputation":
        roles = _imputation_roles(plan)
        if roles is not None:
            measures, groups = roles
            numeric_vars = [name for name in numeric_vars if name in measures]
        if plan.test_type in ("moderation", "moderated_mediation"):
            ivs = list(plan.independent_vars or [])
            pos = 1 if plan.test_type == "moderation" else 2
            moderator = ivs[pos] if len(ivs) > pos else getattr(plan, "grouping_var", None)
            if moderator in prepared and prepared[moderator].nunique(dropna=True) == 2:
                groups = [moderator]
                numeric_vars = [c for c in numeric_vars if c in plan_columns(plan) and c != moderator]
    result, meta = handle_missing(
        prepared, numeric_cols=numeric_vars, strategy=strategy,
        item_ranges=getattr(plan, "item_ranges", None),
        selected_columns=plan_columns(plan) if strategy == "listwise" else None,
        group_columns=groups,
        matrix_imputation=plan.test_type in (
            'pearson_corr', 'spearman_corr', 'mann_whitney', 'mann_whitney_u', 'kruskal_wallis',
            'wilcoxon', 'wilcoxon_signed_rank', 'friedman', 'split_half', 'cronbach_alpha',
        ),
    )
    if plan.test_type == "meta_analysis" and strategy == "pairwise":
        meta["description_zh"] = "仅核对所选研究列。每项研究都需要有效的效应量和标准误或区间。"
    if plan.test_type == "meta_analysis" and strategy == "mean_imputation" and (
            meta.get("imputed_cells") or meta.get("unfilled_cells")):
        raise MissingDataError("不能用其他研究的均值填补效应量、标准误或区间，请核对原研究或使用完整研究。")
    if plan.test_type in ("moderation", "moderated_mediation"):
        meta["moderator_filtered"] = bool(groups)
    if plan.test_type in _CATEGORICAL_METHODS and strategy == "listwise":
        meta["description_zh"] = meta["description_zh"].replace("个数值列", "个模型变量")
    if strategy == "mean_imputation" and plan.test_type == "hlm":
        from copy import deepcopy
        names = list(plan.dependent_vars[:1]) + list(plan.independent_vars)
        meta["hlm_bounds"] = deepcopy({name: pair for name, pair in (getattr(plan, "item_ranges", None) or {}).items()
                                        if name in names})
    if strategy == "mean_imputation" and (plan.test_type in ("icc", "test_retest", "omega", "mcdonald_omega",
                                                            "mcdonalds_omega", "efa", "exploratory_factor_analysis")
                                          or plan.test_type in _CATEGORICAL_METHODS | _CMV_METHODS):
        from copy import deepcopy
        if plan.test_type in _CATEGORICAL_METHODS:
            meta["description_zh"] = meta["description_zh"].replace("分组或标识缺失", "结局缺失")
            bounds_key, columns = "predictor_bounds", plan.independent_vars
        else:
            bounds_key, columns = "measurement_bounds", _scale_items(plan)
        meta[bounds_key] = deepcopy({
            col: pair for col, pair in (getattr(plan, "item_ranges", None) or {}).items()
            if col in columns
        })
    if plan.test_type in _RATING_METHODS:
        meta["description_zh"] = f"按所选评分者的完整评分计算，保留 {len(result)} 个评分对象。"
    return result, meta


def run_analysis(df: pd.DataFrame, plan: AnalysisPlan) -> AnalysisResult:
    """
    根据 AnalysisPlan 执行对应的统计分析（注册表模式）。

    返回统一格式的字典：
    {
        "test_type": str,
        "test_name_zh": str,
        "plan": AnalysisPlan,
        "descriptive": pd.DataFrame | None,
        "result": dataclass | None,
        "assumptions": dict,
        "errors": list,
        "charts_data": dict,
        "reasoning": AnalysisReasoning | None,
        "data_quality": DataQualityReport | None,
    }
    """
    if plan.test_type in ("repeated_measures_anova", "rm_anova"):
        from copy import copy
        plan = copy(plan)
        plan.test_type = "repeated_anova"
    if plan.test_type in ("pearson_correlation", "spearman_correlation", "partial_correlation",
                          "independent_t_test", "paired_t_test", "factorial_anova"):
        from copy import copy
        plan = copy(plan)
        plan.test_type = resolve_method_id(plan.test_type)
    # 确定缺失值处理策略（可从plan传入，默认listwise）
    missing_strategy = getattr(plan, "missing_strategy", "listwise") or "listwise"
    if plan.test_type in (_LATENT_METHODS | _CATEGORICAL_METHODS | {"criterion_validity"}) and missing_strategy == "pairwise":
        missing_strategy = "listwise"
    if plan.test_type in _RATING_METHODS and missing_strategy in ("pairwise", "drop_column"):
        missing_strategy = "listwise"
    analysis_df = df

    output = AnalysisResult({
        "test_type": plan.test_type,
        "canonical_method_id": resolve_method_id(plan.test_type),
        "test_name_zh": _test_name(plan.test_type),
        "plan": plan,
        "descriptive": None,
        "result": None,
        "assumptions": {},
        "errors": [],
        "charts_data": {},
        "reasoning": None,
        "data_quality": None,
        "missing_strategy": missing_strategy,
        "missing_meta": None,
        "snapshot_id": None,
        "routing": None,           # Phase 1.3: 假设违反路由建议（仅建议，不切换）
        "post_hoc_power": None,    # Phase 1.3: 事后样本量建议（仅 power<0.8 时填充）
    })

    # ====== 统一数据前置检查 ======
    numeric_vars = None
    try:
        numeric_vars = _collect_numeric_vars(df, plan)
        dq_report = data_quality_check(
            df,
            numeric_cols=numeric_vars,
            check_normality=_needs_normality_check(plan.test_type),
        )
        output["data_quality"] = dq_report
        # 将DQ警告合并到errors
        for w in dq_report.warnings:
            output["errors"].append({"severity": "warning", "message": w})
    except Exception:
        output["errors"].append({"severity": "warning", "message": "数据质量检查未完成，请核对列类型及取值。"})

    # ====== 缺失值处理 ======
    try:
        prepared = _prepare_analysis_input(df, plan)
        if numeric_vars is None or prepared is not df:
            numeric_vars = _collect_numeric_vars(prepared, plan)
        analysis_df, missing_meta = _handle_plan_missing(prepared, plan, missing_strategy, numeric_vars)
        if plan.test_type in ("independent_ttest", "paired_ttest", "one_sample_ttest"):
            selected = list(plan.dependent_vars[:2 if plan.test_type == "paired_ttest" else 1])
            if plan.test_type == "independent_ttest":
                selected.extend(plan.independent_vars[:1])
            output["t_numeric"] = [col in numeric_vars for col in selected]
        if plan.test_type in (_LATENT_METHODS | _CATEGORICAL_METHODS | {"criterion_validity"}) and getattr(plan, "missing_strategy", None) == "pairwise":
            missing_meta.setdefault("warnings", []).append("本模型要求完整个案，已按模型变量列表删除。")
        output["missing_meta"] = missing_meta
        for warning in missing_meta.get("warnings", []):
            output["errors"].append({"severity": "warning", "message": warning})
    except Exception as exc:
        # 预处理失败后直接使用原表，会把哨兵值或未处理的缺失送入检验。
        reason = str(exc) if isinstance(exc, (MissingDataError, reliability.AlphaInputError, logistic_regression.LogisticInputError)) else "请核对变量类型、缺失处理方式和题项范围。"
        message = "缺失值处理失败，已停止本次分析。" + reason
        output["missing_meta"] = {"strategy": missing_strategy, "failed": True, "description_zh": message}
        output["errors"].append({"severity": "error", "message": message})
        return output

    # ====== 查找并执行注册的处理器 ======
    handler = AnalysisRegistry.get(plan.test_type)
    if handler is None and plan.test_type in ("mann_whitney_u", "wilcoxon_signed_rank"):
        handler = AnalysisRegistry.get(resolve_method_id(plan.test_type))
    if handler is None and plan.test_type in ("mcdonalds_omega", "omega"):
        handler = _run_mcdonald_omega
    if handler is None and plan.test_type in _LATENT_METHODS:
        handler = _run_sem if plan.test_type in ("sem", "structural_equation_model") else _run_cfa
    if handler is None and plan.test_type in ("ri_clpm","cross_lagged","latent_growth"):
        handler = AnalysisRegistry.get(resolve_method_id(plan.test_type))
    if handler is None:
        output["errors"].append({
            "severity": "warning",
            "message": f"未识别的检验方法「{plan.test_type}」，已执行描述统计作为替代。",
        })
        _run_descriptive(analysis_df, plan, output)
    else:
        try:
            handler(analysis_df, plan, output)
        except (regression.RegressionInputError, nonparametric.NonParamInputError, logistic_regression.LogisticInputError) as e:
            output["errors"].append({"severity": "error", "message": str(e)})
        except Exception as e:
            fe = friendly_explain(e)
            output["errors"].append({
                "severity": "error",
                "message": f"{fe.title}：{fe.explanation}",
                "friendly_title": fe.title,
                "friendly_explanation": fe.explanation,
                "friendly_action": fe.suggested_action,
                "technical": fe.technical_detail,
            })

    if plan.test_type in ("ancova", "manova", "moderation", "mediation", "serial_mediation", "moderated_mediation"):
        result = output.get("result")
        removed = missing_meta.get("rows_removed", 0)
        if result is not None and removed:
            explanation = f"预处理排除 {removed} 条，保留 {len(analysis_df)} 条。"
            result.missing_warning = explanation + (getattr(result, "missing_warning", "") or "")

    if plan.test_type in ("ancova", "manova") and output.get("result") is not None and missing_meta.get("imputed_cells"):
        output["result"].missing_warning += "已按各测量列均值插补，常规标准误未计入插补的不确定性。"
    if plan.test_type == "manova" and missing_strategy == "pairwise" and output.get("result") is not None:
        missing_meta["description_zh"] = f"多元与逐项检验采用共同的完整观测（N = {output['result'].n_obs}）。"
    if plan.test_type == "ancova" and missing_strategy == "pairwise" and output.get("result") is not None:
        missing_meta["description_zh"] = f"协方差分析使用所选列均有效的完整观测（N = {output['result'].n_used}）。"
    if plan.test_type == "partial_corr" and missing_strategy == "pairwise" and output.get("result") is not None:
        n_used = output["result"].n_matrix.iat[0, 0]
        missing_meta["description_zh"] = f"偏相关需要控制其余变量，各对均使用所选列的完整个案（N = {n_used}）。"
    if (plan.test_type in _SCALE_METHODS and plan.test_type != "cronbach_alpha"
            and missing_strategy == "pairwise" and output.get("result") is not None):
        label = "探索性因素分析" if resolve_method_id(plan.test_type) == "efa" else "信度分析"
        size = output["result"].n_obs if plan.test_type in _CMV_METHODS else output["result"].n_cases
        if plan.test_type in _CMV_METHODS:
            label = "共同方法偏差检查"
        missing_meta["description_zh"] = (
            f"{label}统一使用所选测量列的完整作答（N = {size}）。"
        )
    if resolve_method_id(plan.test_type) in ("clpm","lgcm") and output.get("result") is not None:
        result = output["result"]
        if missing_meta.get("rows_removed"):
            result.warnings.insert(0, f"预处理排除 {missing_meta['rows_removed']} 条，保留 {len(analysis_df)} 条。")
        if missing_strategy == "pairwise":
            result.warnings.append("模型估计要求同一批完整个案，实际按全部所选波次和预测变量的完整记录拟合。")
        if missing_meta.get("imputed_cells"):
            result.warnings.append("已按所选策略插补，常规标准误未计入插补的不确定性。")

    # ====== Phase 1.3: 假设违反路由检查（仅计算建议，不切换检验） ======
    try:
        decision = assumption_router.check_route(analysis_df, plan, output)
        if decision.has_suggestion or not decision.hard_route_allowed:
            output["routing"] = assumption_router.to_dict(decision)
    except Exception:
        output["routing"] = None

    # ====== Phase 1.3: 事后样本量建议（仅 power<0.80 时填充） ======
    try:
        ph = _post_hoc_power.estimate_post_hoc(output)
        if ph is not None:
            output["post_hoc_power"] = ph
    except Exception:
        output["post_hoc_power"] = None

    # ====== 生成分析思路 ======
    try:
        output["reasoning"] = generate_reasoning(output)
    except Exception:
        output["reasoning"] = None

    # ====== 生成可复现快照 ======
    try:
        output["snapshot_id"] = _generate_snapshot_id(df, plan)
    except Exception:
        output["snapshot_id"] = f"snapshot_{int(time.time())}"

    return output


# ===========================================================================
# 辅助函数
# ===========================================================================

def _test_name(test_type: str) -> str:
    from config.settings import get_test_name
    return get_test_name(test_type)


def _collect_numeric_vars(df: pd.DataFrame, plan: AnalysisPlan) -> list:
    """潜变量、分类模型及效标相关按模型变量预处理。"""
    if plan.test_type == "criterion_validity":
        return [c for c in _criterion_columns(plan) if c in df]
    if plan.test_type in _CATEGORICAL_METHODS:
        return [c for c in plan.independent_vars if c in df and pd.api.types.is_numeric_dtype(df[c])]
    if plan.test_type in _LATENT_METHODS:
        return [c for c in _latent_columns(plan) if c in df and pd.api.types.is_numeric_dtype(df[c])]
    return numeric_preprocessing_columns(df)


def _needs_normality_check(test_type: str) -> bool:
    """判断分析是否需要进行正态性检查"""
    normality_tests = {
        "independent_ttest", "paired_ttest", "one_sample_ttest",
        "one_way_anova", "pearson_corr", "linear_regression",
        "multiple_regression", "ancova",
    }
    return test_type in normality_tests


def register_custom_handler(test_type: str, handler: Callable):
    """允许外部注册自定义检验处理器"""
    AnalysisRegistry[test_type] = handler


def _analysis_settings(plan: AnalysisPlan) -> dict:
    """复现本地检验所需设置，不带原始需求、专家作答或题目文本。"""
    names = ("test_type", "dependent_vars", "independent_vars", "grouping_var", "covariates",
             "scale_items", "blocks", "test_value", "confidence_level", "missing_strategy",
             "item_ranges", "factor_structure", "time1_col", "time2_col", "rater_cols",
             "rater1_col", "rater2_col", "icc_type", "kappa_weights", "criterion_col",
             "criterion_kind", "structural_paths")
    settings = {name: getattr(plan, name, None) for name in names}
    if plan.test_type in ("mediation", "serial_mediation", "moderated_mediation"):
        for field_name in ("n_bootstrap", "bootstrap_seed", "bootstrap_method"):
            settings[field_name] = getattr(plan, field_name, None)
        if plan.test_type == "moderated_mediation":
            settings["process_model"] = getattr(plan, "process_model", "model7")
    elif plan.test_type in _CATEGORICAL_METHODS:
        settings["reference_category"] = getattr(plan,"reference_category",None)
        settings["category_order"] = getattr(plan,"category_order",[])
        settings["classification_threshold"] = getattr(plan,"classification_threshold",.5)
    elif plan.test_type == "kruskal_wallis":
        settings["mc_method"] = getattr(plan, "mc_method", "holm")
    elif plan.test_type == "cohens_kappa":
        settings["category_order"] = list(getattr(plan, "category_order", []) or [])
    elif plan.test_type in ("mcdonald_omega", "mcdonalds_omega", "omega"):
        settings["n_bootstrap"] = plan.n_bootstrap
        settings["bootstrap_seed"] = plan.bootstrap_seed
    elif plan.test_type in ("sem", "structural_equation_model"):
        settings["n_bootstrap"] = getattr(plan, "n_bootstrap", 200)
        settings["bootstrap_seed"] = getattr(plan, "bootstrap_seed", 42)
    elif plan.test_type == "hlm":
        settings["centering"] = getattr(plan, "centering", "none")
        settings["random_slopes"] = list(getattr(plan, "random_slopes", None) or [])
    elif plan.test_type == "meta_analysis":
        meta = getattr(plan, "meta_cols", {}) or {}
        settings["meta_cols"] = {field_name: meta[field_name] for field_name in (
            "effect_col", "se_col", "ci_lower_col", "ci_upper_col", "input_confidence", "label_col", "effect_type", "model"
        ) if field_name in meta}
    elif plan.test_type in ("clpm","lgcm","ri_clpm","cross_lagged","latent_growth"):
        settings["longitudinal_waves"] = getattr(plan,"longitudinal_waves",[])
        meta = getattr(plan,"meta_cols",None) or {}
        settings["random_intercept"] = meta.get("random_intercept",False)
        settings["time_scores"] = meta.get("time_scores",getattr(plan,"time_scores",None))
    return settings


def _snapshot_prefix(df: pd.DataFrame, plan: AnalysisPlan) -> str:
    data_hash = frame_digest(df)[:12]
    param_str = json.dumps(_analysis_settings(plan), sort_keys=True, default=str, ensure_ascii=False)
    param_hash = hashlib.sha256(param_str.encode("utf-8")).hexdigest()[:8]
    return f"snap_{data_hash}_{param_hash}_"


def _generate_snapshot_id(df: pd.DataFrame, plan: AnalysisPlan) -> str:
    """生成分析快照ID：基于输入数据哈希 + 参数哈希 + 时间戳。"""
    return f"{_snapshot_prefix(df, plan)}{int(time.time())}"


def snapshot_matches_input(df: pd.DataFrame, output: dict) -> bool:
    """打包数据行前重算输入与设置摘要，不能把旧结果与当前数据混装。"""
    plan = output.get("plan")
    if plan is None or getattr(plan, "test_type", None) != output.get("test_type"):
        return False
    if not isinstance(df, pd.DataFrame) or any(e.get("severity") == "error" for e in output.get("errors", [])):
        return False
    try:
        prefix = _snapshot_prefix(df, plan)
    except (TypeError, ValueError, OverflowError):
        return False
    identifier = output.get("snapshot_id")
    return isinstance(identifier, str) and identifier.startswith(prefix) and identifier[len(prefix):].isdigit()


def chart_frame(df: pd.DataFrame, output: dict) -> pd.DataFrame | None:
    """按本次记录还原图表用的行。结果中不额外保存一份逐人数据，不重新执行检验。"""
    if not isinstance(df, pd.DataFrame) or output.get("_workspace_summary"):
        return None
    if "snapshot_id" not in output and "missing_meta" not in output:
        # 兼容由调用方直接传入已处理表格和图表配置的独立绘图接口。
        return df
    if not snapshot_matches_input(df, output):
        return None
    meta = output.get("missing_meta")
    plan = output["plan"]
    strategy = output.get("missing_strategy")
    expected_strategy = plan.missing_strategy or "listwise"
    if plan.test_type in _RATING_METHODS and expected_strategy in ("pairwise", "drop_column"):
        expected_strategy = "listwise"
    if plan.test_type in (_LATENT_METHODS | _CATEGORICAL_METHODS | {"criterion_validity"}) and expected_strategy == "pairwise":
        expected_strategy = "listwise"
    if (not isinstance(meta, dict) or strategy != meta.get("strategy")
            or strategy != expected_strategy or meta.get("original_n") != len(df)):
        return None
    frame = df
    try:
        if plan.test_type == "mixed_anova" or strategy in ("mean_imputation", "drop_column") or meta.get("rows_removed"):
            prepared = _prepare_analysis_input(df, plan)
            frame, actual = _handle_plan_missing(prepared, plan, strategy, _collect_numeric_vars(prepared, plan))
            for field in ("rows_removed", "n_missing_group", "removed_col_names", "oob_intercepted",
                          "imputed_cells", "listwise_audit"):
                if actual.get(field) != meta.get(field):
                    return None
        if len(frame) != meta.get("n_after"):
            return None
        if plan.test_type == "criterion_validity":
            *items, criterion = _criterion_columns(plan)
            frame = validity.criterion_pairs(frame, items, criterion)
            if (len(frame) != getattr(output.get("result"), "n_cases", None)
                    or list(frame.columns) != output.get("charts_data", {}).get("scatter_cols")):
                return None
        if plan.test_type == "mixed_anova" and actual["n_subjects"] != getattr(output.get("result"), "n_subjects", None):
            return None
        if plan.test_type in _SCALE_METHODS | _RATING_METHODS:
            frame = _prepare_analysis_input(frame, plan).dropna(subset=_scale_items(plan))
            count_field = "n_obs" if plan.test_type in _CMV_METHODS else "n_cases"
            if len(frame) != getattr(output.get("result"), count_field, None):
                return None
        # 分别丢弃各列空值会令配对箱线图两侧使用不同的观测。
        # 多元回归散点虽只画两个变量，行范围仍须考虑其他预测变量。
        if plan.test_type == "manova":
            frame, _, _ = manova_mod.manova_sample(frame, plan.dependent_vars, plan.independent_vars[0],
                                                   plan.covariates or [])
            if len(frame) != getattr(output.get("result"), "n_obs", None):
                return None
        if plan.test_type == "ancova":
            from .ancova import ancova_sample
            frame, _, _ = ancova_sample(frame, plan.dependent_vars[0], plan.independent_vars[0],
                                        plan.covariates)
            if len(frame) != getattr(output.get("result"), "n_used", None):
                return None
        if plan.test_type in ("linear_regression", "multiple_regression"):
            ivs = list(plan.independent_vars)
            if plan.test_type == "linear_regression":
                ivs = ivs[:1]
            if not plan.dependent_vars or not ivs:
                return None
            frame = regression.regression_sample(frame, plan.dependent_vars[0], ivs)
            if len(frame) != getattr(output.get("result"), "n_used", None):
                return None
        if plan.test_type in ("independent_ttest", "one_way_anova", "welch_anova", "mann_whitney", "mann_whitney_u", "kruskal_wallis"):
            dv, iv = plan.dependent_vars[0], plan.independent_vars[0]
            frame, _, _ = grouped_sample(frame, dv, iv)
            if plan.test_type == "independent_ttest" and len(frame) != getattr(output.get("result"), "n_used", None):
                return None
        if plan.test_type == "one_sample_ttest":
            dv = plan.dependent_vars[0]
            frame = frame[[dv]].copy()
            frame[dv] = finite_measurement(frame[dv])
            frame = frame.dropna()
            if len(frame) != getattr(output.get("result"), "n_used", None):
                return None
        if plan.test_type in ("wilcoxon", "wilcoxon_signed_rank", "friedman"):
            columns = list(plan.dependent_vars)
            if plan.test_type in ("wilcoxon", "wilcoxon_signed_rank"):
                columns = columns[:2]
            frame = frame[columns].apply(finite_measurement).dropna()
        if plan.test_type in ("paired_ttest", "repeated_anova"):
            columns = list(plan.dependent_vars)
            if plan.test_type == "paired_ttest":
                columns = columns[:2]
            keep = np.ones(len(frame), dtype=bool)
            for name in columns:
                values = finite_measurement(frame[name])
                keep &= values.notna().to_numpy()
            frame = frame.loc[keep] if not keep.all() else frame
            if plan.test_type == "repeated_anova" and len(frame) != getattr(output.get("result"), "n_subjects", None):
                return None
            if plan.test_type == "paired_ttest" and len(frame) != getattr(output.get("result"), "n_used", None):
                return None
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    return frame


def _snapshot_value(value):
    """快照保存结构化的矩阵、行列标签和数字。缺失或非有限数以 JSON null 表示。"""
    if isinstance(value, pd.DataFrame):
        return {"__type__": "dataframe", **_snapshot_value(value.to_dict(orient="split"))}
    if isinstance(value, dict):
        return {str(k): _snapshot_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


def analysis_record_settings(output: dict) -> dict:
    """档案与作业包共用已运行的设置。排除自由输入、专家原始作答和题目正文。"""
    plan = output.get("plan")
    if plan is None or getattr(plan, "test_type", None) != output.get("test_type"):
        raise ValueError("分析记录与计划不一致。")
    result = output.get("result")
    return _snapshot_value({
        **_analysis_settings(plan),
        "test_name_zh": output.get("test_name_zh", ""),
        "missing_strategy": output.get("missing_strategy") or plan.missing_strategy,
        "missing_meta": output.get("missing_meta"),
        "sample_record": result.sample_record() if isinstance(result, ttest.TTestResult) else None,
    })


def export_snapshot(output: Dict[str, Any], file_path: str = None) -> str:
    """导出分析快照为JSON文件。

    参数：
        output: run_analysis() 的返回值
        file_path: 保存路径（None则自动生成文件名）

    返回：保存的文件路径"""
    snapshot = {
        "schema_version": output.get("schema_version"),
        "snapshot_id": output.get("snapshot_id", ""),
        "test_type": output.get("test_type", ""),
        "canonical_method_id": output.get("canonical_method_id", output.get("test_type", "")),
        "test_name_zh": output.get("test_name_zh", ""),
        "missing_strategy": output.get("missing_strategy", "listwise"),
        "missing_meta": output.get("missing_meta", {}),
        "errors": [
            {k: v for k, v in error.items() if k != "technical"} if isinstance(error, dict) else error
            for error in output.get("errors", [])
        ],
        "timestamp": int(time.time()),
    }
    plan = output.get("plan")
    if plan is not None:
        snapshot["plan"] = _analysis_settings(plan)
    result = output.get("result")
    if result is not None:
        from dataclasses import fields, is_dataclass
        if is_dataclass(result):
            # 汇总快照不写入逐人回归诊断或高影响个案的行号。
            snapshot["result"] = {
                field.name: getattr(result, field.name) for field in fields(result)
                if field.name not in {"diagnostics", "high_influence_cases"}
            }
        else:
            snapshot["result"] = str(result)
    dq = output.get("data_quality")
    if dq is not None and hasattr(dq, "warnings"):
        try:
            from dataclasses import asdict
            dq_dict = asdict(dq)
            dq_dict.pop("normality_checks", None)
            snapshot["data_quality"] = dq_dict
        except Exception:
            snapshot["data_quality"] = {"warnings": getattr(dq, "warnings", [])}
    desc = output.get("descriptive")
    if desc is not None and hasattr(desc, "to_dict"):
        try:
            snapshot["descriptive"] = desc.to_dict(orient="records")
        except Exception:
            pass
    if file_path is None:
        import re
        # 恢复的工作区可能来自其他人，编号仅可作为文件名，不可改变保存目录。
        identifier = str(output.get("snapshot_id") or "snapshot")
        if not re.fullmatch(r"snap(?:shot)?(?:_[a-zA-Z0-9-]+)*", identifier) or len(identifier) > 120:
            raise ValueError("分析快照编号无效，请重新运行分析后保存。")
        snap_dir = Path("reports/snapshots")
        file_path = str(snap_dir / f"{identifier}.json")
    from src.utils.project_manager import _atomic_write_json
    _atomic_write_json(Path(file_path), _snapshot_value(snapshot), indent=2)
    return file_path
