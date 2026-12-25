"""动态统计术语速查渲染器（从 app.py 抽离，服务数据分析与统计实验室）。"""

from __future__ import annotations

import streamlit as st


TERM_MAP = {
    "independent_ttest": ["p值", "Cohen's d", "95% CI", "效应量", "正态性"],
    "paired_ttest": ["p值", "Cohen's d", "95% CI", "效应量", "配对设计"],
    "one_way_anova": ["η²", "事后检验", "主效应", "F检验", "方差齐性"],
    "pearson_corr": ["r", "p值", "95% CI", "效应量", "散点图"],
    "partial_corr": ["r", "p值", "偏相关", "控制变量", "净相关"],
    "mann_whitney": ["p值", "r (效应量)", "中位数", "非参数检验", "秩次"],
    "kruskal_wallis": ["p值", "η²", "中位数", "非参数检验", "Dunn检验"],
    "mediation": ["间接效应", "Bootstrap", "a×b", "总效应", "直接效应"],
    "serial_mediation": ["间接效应", "Bootstrap", "链式中介", "路径对比"],
    "moderation": ["交互效应", "简单斜率", "调节变量", "Johnson-Neyman"],
    "moderated_mediation": ["有调节的中介", "IMM", "条件间接效应", "Bootstrap"],
    "cronbach_alpha": ["α系数", "内部一致性", "题总相关", "删除后α", "信度"],
    "efa": ["KMO", "Bartlett检验", "因子载荷", "特征值", "方差解释率"],
    "cfa": ["CFI/TLI", "RMSEA", "SRMR", "因子载荷", "AVE/CR"],
    "sem": ["CFI/TLI", "RMSEA", "SRMR", "标准化路径 β", "间接效应"],
    "hlm": ["ICC(1)", "设计效应 DEFF", "随机截距", "组均值中心化"],
    "common_method_bias": ["Harman 单因素", "ULMC", "共同方法偏差"],
    "measurement_invariance": ["形态不变性", "弱不变性", "强不变性", "ΔCFI"],
    "meta_analysis": ["随机效应 REML", "异质性 I²", "Egger 检验", "漏斗图"],
    "chi_square": ["χ²", "Cramér's V", "列联表", "期望频数", "独立性检验"],
}


def render_related_terms(plan) -> None:
    """渲染与当前分析方法对应的通俗术语卡片。"""
    if plan is None:
        return
    test_type = getattr(plan, "test_type", "")
    related = TERM_MAP.get(test_type, ["p值", "效应量", "95% CI", "检验力", "显著性"])
    dv_list = getattr(plan, "dependent_vars", None) or []
    iv_list = getattr(plan, "independent_vars", None) or []
    dv_label = dv_list[0] if dv_list else "因变量"
    iv_label = iv_list[0] if iv_list else "自变量"

    descriptions = {
        "p值": (
            "在零假设为真时，观察到当前或更极端结果的概率。",
            "判断结果是否「巧合」的指标；p < .05 仅说明显著，不能说明效应大小。",
            f"核对 {dv_label} 检验的精确 p 值，并与效应量一起报告。",
        ),
        "Cohen's d": (
            "两组均值差异的标准化效应量。",
            "0.2=小、0.5=中、0.8=大，不受样本量膨胀影响。",
            f"报告 {iv_label} 两组在 {dv_label} 上差异的 Cohen's d 及 95% CI。",
        ),
        "95% CI": (
            "重复抽样下真实参数值 95% 概率落入的区间。",
            "区间越窄估计越准；差值/间接效应区间不含 0 即统计显著。",
            f"论文中应同时给出 {dv_label} 关键估计值的 95% 置信区间。",
        ),
        "效应量": (
            "衡量效应大小的标准化指标（d / η² / r / f²）。",
            "大样本下微小差异也会显著，效应量决定结果有没有实际意义。",
            f"APA7 要求所有推断统计（含 {dv_label} 分析）必须附效应量。",
        ),
        "η²": (
            "方差分析中自变量解释因变量总变异的比例。",
            "0.01=小、0.06=中、0.14=大。",
            f"报告 {iv_label} 对 {dv_label} 的 η² 或偏 η²。",
        ),
        "r": (
            "皮尔逊相关系数，衡量两连续变量线性关联强度与方向。",
            ".1=弱、.3=中、.5=强；相关绝不等于因果。",
            f"结合散点图核对 {dv_label} 与相关变量的线性关系及多重比较校正。",
        ),
        "正态性": (
            "数据分布是否近似正态（Shapiro-Wilk / Q-Q 图）。",
            "参数检验前提；严重偏态时应考虑非参数检验或 Bootstrap。",
            f"查看假设检验页中 {dv_label} 的正态性与 Q-Q 图。",
        ),
        "方差齐性": (
            "各组方差是否相等（Levene 检验）。",
            "方差不齐时 t 检验用 Welch 校正，ANOVA 改用 Welch ANOVA + Games-Howell。",
            f"核对 {iv_label} 各组在 {dv_label} 上的 Levene 检验 p 值。",
        ),
        "间接效应": (
            "自变量 X 通过中介变量 M 影响因变量 Y 的路径乘积（a × b）。",
            "用偏差校正 Bootstrap 95% CI 检验，区间不含 0 即显著。",
            f"报告 {iv_label} → M → {dv_label} 的标准化间接效应与 Bootstrap 95% CI。",
        ),
        "Bootstrap": (
            "有放回重复抽样构造统计量经验分布的非参数方法。",
            "心理学中介/调节检验通常使用 5,000 次重采样与固定随机种子保证可复现。",
            "可在复现代码页直接导出带固定种子的 R / Python 脚本。",
        ),
        "交互效应": (
            "调节变量改变自变量与因变量关系强弱或方向的联合效应。",
            "交互项显著后应做简单斜率检验与 Johnson-Neyman 显著域分析。",
            f"观察调节变量在 -1SD / M / +1SD 下 {iv_label} 对 {dv_label} 的斜率变化。",
        ),
        "Johnson-Neyman": (
            "精确求解调节变量在哪个取值区间内 X→Y 简单斜率显著的方法。",
            "比只看 ±1SD 更精细，直接给出显著分界点与样本覆盖比例。",
            "查看图表页中的 Johnson-Neyman 显著域曲线与置信带。",
        ),
        "IMM": (
            "Index of Moderated Mediation，有调节中介指数。",
            "Hayes (2015) 推荐的黄金指标：其 Bootstrap 95% CI 不含 0 即表明间接效应受调节。",
            "优先报告 IMM 及其 95% CI，再报告不同调节水平下的条件间接效应。",
        ),
        "SRMR": (
            "标准化残差均方根，衡量模型隐含协方差与观测协方差的标准化残差大小。",
            "Hu & Bentler (1999) 经典标准：SRMR ≤ .08 表示拟合良好。",
            "与 CFI/TLI（≥.90/.95）和 RMSEA（≤.08/.05 含 90% CI）联合判读。",
        ),
        "ULMC": (
            "控制未测单一方法潜因子法（Unmeasured Latent Method Construct）。",
            "在 CFA 中加入正交方法因子比较 ΔCFI/ΔRMSEA，比 Harman 单因素更受期刊认可。",
            "若 |ΔCFI| < .01 且 |ΔRMSEA| < .015，表明共同方法偏差不严重。",
        ),
        "ICC(1)": (
            "组内相关系数，表示总变异中归因于组间（班级/团队）差异的比例。",
            "ICC(1) > .05 或设计效应 DEFF > 2.0 通常建议采用多层线性模型（HLM）。",
            "在 HLM 结果中结合 ICC(1)、τ₀₀、σ² 与 LRT 检验综合汇报。",
        ),
    }

    with st.expander("📖 本次分析相关术语（点击展开）"):
        for term in related:
            info = descriptions.get(term)
            if info:
                definition, plain, app_note = info
                with st.expander(f"**{term}** — {plain[:36]}..."):
                    st.markdown(f"**📖 定义：** {definition}")
                    st.markdown(f"**💡 通俗理解：** {plain}")
                    st.markdown(f"**🔬 本例应用：** {app_note}")
            else:
                st.markdown(f"**{term}**")
