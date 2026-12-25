"""向导中用户已经明确选择方法和列，直接构建分析计划。"""

import streamlit as st

from config.settings import get_test_name
from src.parser.intent_resolver import AnalysisPlan


GROUP_METHODS = {"independent_ttest", "one_way_anova", "mann_whitney", "kruskal_wallis", "point_biserial"}
MULTI_METHODS = {"pearson_corr": 2, "partial_corr": 3, "efa": 3, "cronbach_alpha": 2}
PATH_METHODS = {"mediation", "moderation"}
T_METHODS = {"independent_ttest", "paired_ttest"}


def wizard_columns(inspector):
    numeric, categorical = [], []
    for field, info in inspector.items():
        if info.get("type") in ("continuous", "numeric", "float", "int"):
            numeric.append(field)
        if info.get("type") in ("categorical", "categorical_binary", "categorical_multi", "object", "string", "str"):
            categorical.append(field)
    return numeric, categorical


def build_wizard_plan(method, dependent, independent, *, confidence=0.95):
    if method == "chi_square":
        # 旧版第四步存的是短名称。运行器只接受独立性检验的注册名。
        method = "chi_square_independence"
    chosen = [*dependent, *independent]
    if any(not name for name in chosen):
        raise ValueError("所需变量不足，请检查上一步的变量类型和分析方法。")
    if len(set(chosen)) != len(chosen):
        raise ValueError("不同角色不能使用同一列，请重新选择变量。")
    if method in MULTI_METHODS:
        minimum = MULTI_METHODS[method]
        if independent or len(dependent) < minimum:
            raise ValueError(f"该方法至少需要 {minimum} 个不同的分析变量。")
    elif method in GROUP_METHODS:
        if len(dependent) != 1 or len(independent) != 1:
            raise ValueError("请各选择一个测量变量和分组变量。")
    elif method == "paired_ttest":
        if len(dependent) != 2 or independent:
            raise ValueError("请按顺序选择两个配对测量变量。")
    elif method == "chi_square_independence":
        if dependent or len(independent) != 2:
            raise ValueError("请选择两个不同的分类变量。")
    elif method in PATH_METHODS:
        if len(dependent) != 1 or len(independent) < 2 or method == "moderation" and len(independent) != 2:
            raise ValueError("请为模型的每个变量角色选择相应列。")
    else:
        raise ValueError("尚未选定分析方法，请返回上一步。")
    return AnalysisPlan(
        method, dependent_vars=list(dependent), independent_vars=list(independent),
        grouping_var=independent[0] if method in GROUP_METHODS else None,
        scale_items=list(dependent) if method in ("efa", "cronbach_alpha") else [],
        confidence_level=confidence if method in T_METHODS else 0.95,
    )


def last_wizard_plan(wizard):
    """只重建向导可选的字段。工作区中不完整的旧记录不参与默认值回填。"""
    values = wizard.get("last_wizard_settings")
    if not isinstance(values, dict):
        return None
    method = values.get("method")
    dv, iv = values.get("dependent"), values.get("independent")
    confidence = values.get("confidence")
    if (not isinstance(method, str) or not isinstance(dv, list) or not isinstance(iv, list)
            or not all(isinstance(name, str) for name in dv + iv)
            or type(confidence) not in (float, int) or not 0 < confidence < 1):
        return None
    try:
        return build_wizard_plan(method, dv, iv, confidence=confidence)
    except ValueError:
        return None


def _select(label, choices, key, previous):
    index = choices.index(previous) if previous in choices else 0
    return st.selectbox(label, choices, index=index if choices else None, key=key,
                        placeholder="暂无适用列，请核对变量类型")


def render_plan_settings(method, inspector, previous=None):
    """只显示当前方法需要的角色，复查时回填上一次实际运行的计划。"""
    if method == "chi_square":
        method = "chi_square_independence"
    numeric, categorical = wizard_columns(inspector)
    if getattr(previous, "test_type", None) != method:
        previous = None
    previous_dv = getattr(previous, "dependent_vars", [])
    previous_iv = getattr(previous, "independent_vars", [])
    first_dv = next(iter(previous_dv), None)
    first_iv = next(iter(previous_iv), None)
    dv, iv = [], []
    if method in GROUP_METHODS:
        left, right = st.columns(2)
        with left:
            dv = [_select("选择因变量 (DV) / 分析变量", numeric, "wiz_dv", first_dv)]
        with right:
            iv = [_select("选择分组变量 (IV)", categorical, "wiz_iv", first_iv)]
    elif method in MULTI_METHODS:
        minimum = MULTI_METHODS[method]
        prior = [field for field in previous_dv if field in numeric]
        items = method in ("efa", "cronbach_alpha")
        default = prior or ([] if items else numeric[:minimum])
        dv = st.multiselect(
            f"选择{'题项' if items else '分析变量'}（至少 {minimum} 列）", numeric, default=default,
            key=f"wiz_columns_{method}",
        )
        if method == "partial_corr":
            st.caption("每对变量的偏相关控制所选列表中的其余变量。")
    elif method in ("paired_ttest", "chi_square_independence"):
        paired = method == "paired_ttest"
        fields = numeric if paired else categorical
        prior = previous_dv if paired else previous_iv
        left, right = st.columns(2)
        with left:
            first = _select("第一列测量" if paired else "行分类变量", fields,
                            f"wiz_first_{method}", next(iter(prior), None))
        with right:
            second = _select("第二列测量" if paired else "列分类变量", [v for v in fields if v != first],
                             f"wiz_second_{method}", prior[1] if len(prior) > 1 else None)
        if paired:
            dv = [first, second]
            st.caption("均值差按第一列减第二列计算。")
        else:
            iv = [first, second]
    elif method in PATH_METHODS:
        dv = [_select("结果变量 (Y)", numeric, "wiz_outcome", first_dv)]
        x = _select("预测变量 (X)", [v for v in numeric if v not in dv], "wiz_predictor", first_iv)
        options = [v for v in numeric if v not in dv and v != x]
        if method == "mediation":
            middle = st.multiselect("中介变量 (M)，可选多个", options,
                                    default=[v for v in previous_iv[1:] if v in options], key="wiz_mediators")
        else:
            middle = [_select("调节变量 (W)", options, "wiz_moderator",
                              previous_iv[1] if len(previous_iv) > 1 else None)]
        iv = [x, *middle]
    confidence = 0.95
    if method in T_METHODS:
        with st.expander("⚙ 高级分析选项"):
            initial = getattr(previous, "confidence_level", 0.95)
            confidence = st.slider("置信水平", min(0.80, initial), max(0.99, initial), initial,
                                   0.01, key="wiz_confidence")
            st.caption("用于均值差和效应量的区间，显著性判定阈值保持不变。")
    try:
        plan = build_wizard_plan(method, dv, iv, confidence=confidence)
    except ValueError as exc:
        st.warning(str(exc))
        return None
    st.markdown("#### 📋 分析配置摘要")
    st.text(f"分析方法  {get_test_name(method)}")
    if dv:
        st.text("分析变量  " + "、".join(dv))
    if iv:
        label = "分类变量" if method == "chi_square_independence" else "自变量 / 分组"
        st.text(label + "  " + "、".join(iv))
    if method in T_METHODS:
        st.text(f"置信水平  {confidence * 100:.10g}%")
    return plan
