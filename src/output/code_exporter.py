"""jamovi / JASP Syntax Mode 风格可复现代码生成器。

根据 AnalysisPlan（及可选的运行结果 output），自动生成可直接运行的：
1. R 复现脚本（采用心理学界主流 bruceR / lavaan / lme4 / psych / metafor 写法）
2. Python 复现脚本（采用 pandas / scipy / statsmodels / pingouin / semopy 写法）

零模型调用，确定性生成，便于研究生提交审稿复现材料与导师独立核验。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _r_str(val: str) -> str:
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _r_vec(items: List[str]) -> str:
    if not items:
        return "c()"
    return "c(" + ", ".join(_r_str(x) for x in items) + ")"


def _py_list(items: List[str]) -> str:
    return repr(list(items))


def _resolve_canonical(test_type: str) -> str:
    try:
        from src.analysis.method_catalog import resolve_method_id
        return resolve_method_id(test_type or "")
    except Exception:
        return str(test_type or "")


def _r_header(file_name: str, missing_strategy: str, packages: List[str]) -> List[str]:
    pkg_lines = [f"library({p})" for p in packages]
    lines = [
        "# ============================================================",
        "# Psy-Analysis 可复现分析脚本（R · Syntax Mode）",
        "# 说明：运行前请确保已安装所需 R 包（如 install.packages('bruceR', dep=TRUE)）",
        "# ============================================================",
        *pkg_lines,
        "",
        f"df <- import({_r_str(file_name)})" if "bruceR" in packages else f'df <- read.csv({_r_str(file_name)}, check.names = FALSE)',
    ]
    if missing_strategy == "listwise":
        lines.append("# 缺失处理：listwise（整行删除含缺失的观测）")
    elif missing_strategy == "mean_imputation":
        lines.append("# 缺失处理：均值插补（请在正式分析前确认域外值已标为 NA）")
    else:
        lines.append(f"# 缺失处理策略：{missing_strategy}")
    lines.append("")
    return lines


def _py_header(file_name: str, missing_strategy: str, imports: List[str]) -> List[str]:
    lines = [
        "# ============================================================",
        "# Psy-Analysis 可复现分析脚本（Python · Syntax Mode）",
        "# ============================================================",
        "import numpy as np",
        "import pandas as pd",
        *imports,
        "",
        f"df = pd.read_csv({file_name!r})",
    ]
    if missing_strategy == "listwise":
        lines.append("# 缺失处理：listwise")
    else:
        lines.append(f"# 缺失处理策略：{missing_strategy}")
    lines.append("")
    return lines


def generate_reproducible_code(
    plan: Any,
    output: Optional[Dict[str, Any]] = None,
    *,
    file_name: str = "data.csv",
) -> Dict[str, str]:
    """根据 AnalysisPlan 生成 R 与 Python 复现脚本。

    返回 ``{"r": r_code, "python": py_code}``。
    """
    raw_type = getattr(plan, "test_type", None) or (output or {}).get("test_type", "descriptive")
    method = _resolve_canonical(str(raw_type))
    dvs = list(getattr(plan, "dependent_vars", None) or [])
    ivs = list(getattr(plan, "independent_vars", None) or [])
    covs = list(getattr(plan, "covariates", None) or [])
    grouping = getattr(plan, "grouping_var", None) or (ivs[0] if ivs else None)
    missing = getattr(plan, "missing_strategy", None) or (output or {}).get("missing_strategy", "listwise")
    conf = float(getattr(plan, "confidence_level", 0.95) or 0.95)
    n_boot = int(getattr(plan, "n_bootstrap", 5000) or 5000)
    seed = int(getattr(plan, "bootstrap_seed", 42) or 42)
    factors = getattr(plan, "factor_structure", None) or {}
    paths = getattr(plan, "structural_paths", None) or []
    process_model = getattr(plan, "process_model", "model7") or "model7"

    dv0 = dvs[0] if dvs else "Y"
    iv0 = ivs[0] if ivs else "X"
    grp = grouping or iv0

    # ---------- 描述统计 ----------
    if method == "descriptive":
        cols = dvs or ["var1", "var2"]
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"Describe(df[, {_r_vec(cols)}, drop = FALSE], file = \"Table_Descriptive.docx\")",
        ]
        py_lines = _py_header(file_name, missing, ["from scipy import stats"]) + [
            f"cols = {_py_list(cols)}",
            "desc = df[cols].describe().T",
            "desc['skew'] = df[cols].skew()",
            "desc['kurtosis'] = df[cols].kurt()",
            "print(desc.round(3))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- t 检验 ----------
    if method == "independent_ttest":
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"TTEST(df, y = {_r_str(dv0)}, x = {_r_str(grp)}, ci = {conf:.2f}, file = \"Table_TTest.docx\")",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"sub = df[[{dv0!r}, {grp!r}]].dropna()",
            f"groups = [g[{dv0!r}].to_numpy() for _, g in sub.groupby({grp!r})]",
            f"res = pg.ttest(groups[0], groups[1], confidence={conf:.2f})",
            "print(res)",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method == "paired_ttest":
        c1 = dvs[0] if len(dvs) >= 1 else "T1"
        c2 = dvs[1] if len(dvs) >= 2 else "T2"
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"TTEST(df, y = {_r_vec([c1, c2])}, paired = TRUE, ci = {conf:.2f}, file = \"Table_Paired_TTest.docx\")",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"sub = df[[{c1!r}, {c2!r}]].dropna()",
            f"res = pg.ttest(sub[{c1!r}], sub[{c2!r}], paired=True, confidence={conf:.2f})",
            "print(res)",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method == "one_sample_ttest":
        mu = getattr(plan, "test_value", 0.0)
        mu = 0.0 if mu is None else float(mu)
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"TTEST(df, y = {_r_str(dv0)}, test.value = {mu}, ci = {conf:.2f})",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"res = pg.ttest(df[{dv0!r}].dropna(), {mu}, confidence={conf:.2f})",
            "print(res)",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- ANOVA / ANCOVA / MANOVA ----------
    if method in ("one_way_anova", "welch_anova"):
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"MANOVA(df, dv = {_r_str(dv0)}, between = {_r_str(grp)}, file = \"Table_ANOVA.docx\") %>%",
            f"  EMMEANS({_r_str(grp)}, p.adjust = \"tukey\")",
        ]
        py_fn = "pg.welch_anova" if method == "welch_anova" else "pg.anova"
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"sub = df[[{dv0!r}, {grp!r}]].dropna()",
            f"aov = {py_fn}(data=sub, dv={dv0!r}, between={grp!r}, detailed=True)" if method != "welch_anova"
            else f"aov = {py_fn}(data=sub, dv={dv0!r}, between={grp!r})",
            "print(aov)",
            f"print(pg.pairwise_tukey(data=sub, dv={dv0!r}, between={grp!r}))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method == "two_way_anova":
        f1 = ivs[0] if len(ivs) >= 1 else "FactorA"
        f2 = ivs[1] if len(ivs) >= 2 else "FactorB"
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"MANOVA(df, dv = {_r_str(dv0)}, between = {_r_vec([f1, f2])}, file = \"Table_TwoWay_ANOVA.docx\") %>%",
            f"  EMMEANS({_r_str(f1)}, by = {_r_str(f2)})",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"sub = df[[{dv0!r}, {f1!r}, {f2!r}]].dropna()",
            f"print(pg.anova(data=sub, dv={dv0!r}, between=[{f1!r}, {f2!r}], detailed=True))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method in ("repeated_measures_anova", "mixed_anova"):
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"# 如数据为宽表，可将测量列填入 dvs；长表可直接指定 within = {_r_str(iv0)}",
            f"MANOVA(df, dv = {_r_str(dv0)}, within = {_r_str(iv0)}, subID = {_r_str(grp)}, sph.correction = \"GG\")",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"print(pg.rm_anova(data=df, dv={dv0!r}, within={iv0!r}, subject={grp!r}, correction=True, detailed=True))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method == "ancova":
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"MANOVA(df, dv = {_r_str(dv0)}, between = {_r_str(grp)}, covariate = {_r_vec(covs)})",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"print(pg.ancova(data=df, dv={dv0!r}, between={grp!r}, covar={_py_list(covs)}))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method == "manova":
        dv_list = dvs or ["Y1", "Y2"]
        r_lines = _r_header(file_name, missing, ["stats"]) + [
            f"fit <- manova(cbind({', '.join(dv_list)}) ~ {grp}, data = df)",
            'summary(fit, test = "Pillai")',
            'summary(fit, test = "Wilks")',
            "summary.aov(fit)",
        ]
        py_lines = _py_header(file_name, missing, ["from statsmodels.multivariate.manova import MANOVA"]) + [
            f"mv = MANOVA.from_formula({' + '.join(dv_list) + ' ~ ' + grp!r}, data=df.dropna())",
            "print(mv.mv_test())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 相关与偏相关 ----------
    if method in ("pearson_corr", "spearman_corr", "partial_corr"):
        cols = dvs or ivs or ["X", "Y"]
        r_method = "spearman" if method == "spearman_corr" else "pearson"
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"Corr(df[, {_r_vec(cols)}], method = {_r_str(r_method)}, p.adjust = \"holm\", file = \"Table_Correlation.docx\")",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"cols = {_py_list(cols)}",
            f"print(pg.pairwise_corr(df[cols], method={r_method!r}, padjust='holm'))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 回归 ----------
    if method in ("linear_regression", "multiple_regression", "hierarchical_regression"):
        preds = ivs or ["X1", "X2"]
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"m1 <- lm(`{dv0}` ~ {' + '.join(f'`{p}`' for p in preds)}, data = df)",
            'model_summary(m1, std = TRUE, file = "Table_Regression.docx")',
        ]
        py_lines = _py_header(file_name, missing, ["import statsmodels.api as sm"]) + [
            f"sub = df[{_py_list([dv0, *preds])}].dropna()",
            f"X = sm.add_constant(sub[{_py_list(preds)}])",
            f"model = sm.OLS(sub[{dv0!r}], X).fit()",
            "print(model.summary())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method in ("logistic_regression", "binary_logistic", "ordinal_logistic", "multinomial_logistic"):
        preds = ivs or ["X1", "X2"]
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [
            f"m_logit <- glm(`{dv0}` ~ {' + '.join(f'`{p}`' for p in preds)}, data = df, family = binomial())",
            'model_summary(m_logit, file = "Table_Logistic.docx")',
        ]
        py_lines = _py_header(file_name, missing, ["import statsmodels.api as sm"]) + [
            f"sub = df[{_py_list([dv0, *preds])}].dropna()",
            f"X = sm.add_constant(sub[{_py_list(preds)}])",
            f"model = sm.Logit(sub[{dv0!r}], X).fit()",
            "print(model.summary())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 非参数 & 卡方 ----------
    if method in ("mann_whitney", "wilcoxon", "kruskal_wallis", "friedman"):
        r_lines = _r_header(file_name, missing, ["stats"]) + [
            f"# 非参数检验：{method}",
            f"wilcox.test(`{dv0}` ~ `{grp}`, data = df)" if method == "mann_whitney"
            else f"kruskal.test(`{dv0}` ~ `{grp}`, data = df)" if method == "kruskal_wallis"
            else f"wilcox.test(df[[{_r_str(dvs[0] if dvs else 'T1')}]], df[[{_r_str(dvs[1] if len(dvs) > 1 else 'T2')}]], paired = TRUE)",
        ]
        py_lines = _py_header(file_name, missing, ["from scipy import stats"]) + [
            f"# 非参数检验：{method}",
            f"sub = df.dropna()",
            "print(sub.describe())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method in ("chi_square", "chi_square_gof"):
        c1 = ivs[0] if len(ivs) >= 1 else dv0
        c2 = ivs[1] if len(ivs) >= 2 else (dvs[0] if dvs else "Var2")
        r_lines = _r_header(file_name, missing, ["stats"]) + [
            f"tbl <- table(df[[{_r_str(c1)}]], df[[{_r_str(c2)}]])",
            "chisq.test(tbl)",
        ]
        py_lines = _py_header(file_name, missing, ["from scipy import stats"]) + [
            f"ct = pd.crosstab(df[{c1!r}], df[{c2!r}])",
            "chi2, p, dof, expected = stats.chi2_contingency(ct)",
            "print(f'chi2({dof}) = {chi2:.3f}, p = {p:.4f}')",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 信度 / EFA / 共同方法偏差 ----------
    if method in ("cronbach_alpha", "mcdonalds_omega", "split_half", "icc"):
        items = getattr(plan, "scale_items", None) or dvs or ["Q1", "Q2", "Q3"]
        r_lines = _r_header(file_name, missing, ["bruceR", "psych"]) + [
            f"Alpha(df, vars = {_r_vec(items)})" if method != "icc"
            else f"psych::ICC(df[, {_r_vec(items)}])",
        ]
        py_lines = _py_header(file_name, missing, ["import pingouin as pg"]) + [
            f"items = {_py_list(items)}",
            "print(pg.cronbach_alpha(data=df[items].dropna()))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    if method in ("efa", "common_method_bias"):
        items = getattr(plan, "scale_items", None) or dvs or ["Q1", "Q2", "Q3", "Q4"]
        r_lines = _r_header(file_name, missing, ["bruceR", "psych"]) + [
            f"# {'共同方法偏差（Harman 单因素 + ULMC）' if method == 'common_method_bias' else '探索性因素分析（EFA）'}",
            f"EFA(df, vars = {_r_vec(items)}, nfactors = 1, rotation = \"none\")" if method == "common_method_bias"
            else f"EFA(df, vars = {_r_vec(items)}, method = \"pa\", rotation = \"varimax\")",
        ]
        py_lines = _py_header(file_name, missing, ["from factor_analyzer import FactorAnalyzer"]) + [
            f"items = {_py_list(items)}",
            "sub = df[items].dropna()",
            "fa = FactorAnalyzer(n_factors=1, rotation=None)" if method == "common_method_bias"
            else "fa = FactorAnalyzer(n_factors=2, rotation='varimax')",
            "fa.fit(sub)",
            "print('Variance explained:', fa.get_factor_variance())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- CFA / SEM / 测量不变性 / 纵向 ----------
    if method in ("cfa", "sem", "measurement_invariance", "clpm", "lgcm"):
        syntax_lines = []
        if factors:
            for fname, items in factors.items():
                syntax_lines.append(f"  {fname} =~ {' + '.join(items)}")
        else:
            syntax_lines.append("  F1 =~ Q1 + Q2 + Q3")
        for p in paths:
            syntax_lines.append(f"  {p}")
        syntax_block = "\n".join(syntax_lines)
        r_call = (
            f'fit <- cfa(model, data = df, group = {_r_str(grp)})' if method == "measurement_invariance"
            else 'fit <- sem(model, data = df, se = "bootstrap", bootstrap = 1000)' if method == "sem"
            else "fit <- cfa(model, data = df)"
        )
        r_lines = _r_header(file_name, missing, ["lavaan"]) + [
            "model <- '",
            syntax_block,
            "'",
            r_call,
            'summary(fit, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)',
        ]
        py_lines = _py_header(file_name, missing, ["import semopy"]) + [
            f'model_syntax = """\n{syntax_block}\n"""',
            "m = semopy.Model(model_syntax)",
            "m.fit(df.dropna(), obj='MLW')",
            "print(semopy.calc_stats(m))",
            "print(m.inspect(std_est=True))",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 中介 / 链式中介 / 调节 / 有调节中介（PROCESS 家族） ----------
    if method in ("mediation", "serial_mediation", "moderation", "moderated_mediation"):
        x_var = ivs[0] if len(ivs) >= 1 else "X"
        m_vars = ivs[1:] if len(ivs) >= 2 else ["M"]
        y_var = dvs[0] if dvs else "Y"
        cov_arg = f", covs = {_r_vec(covs)}" if covs else ""
        if method == "mediation":
            r_call = f"PROCESS(df, y = {_r_str(y_var)}, x = {_r_str(x_var)}, meds = {_r_vec(m_vars)}{cov_arg}, nsim = {n_boot}, seed = {seed}, file = \"Table_Mediation.docx\")"
        elif method == "serial_mediation":
            r_call = f"PROCESS(df, y = {_r_str(y_var)}, x = {_r_str(x_var)}, meds = {_r_vec(m_vars)}, med.type = \"serial\"{cov_arg}, nsim = {n_boot}, seed = {seed}, file = \"Table_SerialMediation.docx\")"
        elif method == "moderation":
            w_var = m_vars[0]
            r_call = f"PROCESS(df, y = {_r_str(y_var)}, x = {_r_str(x_var)}, mods = {_r_str(w_var)}{cov_arg}, file = \"Table_Moderation.docx\")"
        else:
            med_var = m_vars[0]
            w_var = m_vars[1] if len(m_vars) >= 2 else "W"
            r_call = f"# PROCESS {process_model}\nPROCESS(df, y = {_r_str(y_var)}, x = {_r_str(x_var)}, meds = {_r_str(med_var)}, mods = {_r_str(w_var)}{cov_arg}, nsim = {n_boot}, seed = {seed})"
        r_lines = _r_header(file_name, missing, ["bruceR"]) + [r_call]
        py_lines = _py_header(file_name, missing, ["from src.analysis import advanced"]) + [
            f"# 使用 psy-analysis 确定性 PROCESS 引擎（seed={seed}, n_bootstrap={n_boot}）",
            f"res = advanced.mediation_analysis(df, {x_var!r}, {m_vars!r}, {y_var!r}, n_bootstrap={n_boot}, seed={seed})"
            if method == "mediation" else
            f"res = advanced.serial_mediation_analysis(df, {x_var!r}, {m_vars!r}, {y_var!r}, covariates={covs!r}, n_bootstrap={n_boot}, seed={seed})"
            if method == "serial_mediation" else
            f"res = advanced.moderation_analysis(df, {x_var!r}, {m_vars[0]!r}, {y_var!r}, covariates={covs!r})"
            if method == "moderation" else
            f"res = advanced.moderated_mediation_analysis(df, {x_var!r}, {m_vars[0]!r}, {y_var!r}, {m_vars[1] if len(m_vars) >= 2 else 'W'!r}, model_type={process_model!r}, covariates={covs!r}, n_bootstrap={n_boot}, seed={seed})",
            "print(res.coef_table)",
            "if res.bootstrap_ci is not None: print(res.bootstrap_ci)",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- HLM ----------
    if method == "hlm":
        preds = ivs or ["X"]
        r_slopes = list(getattr(plan, "random_slopes", None) or [])
        re_term = f"1 + {' + '.join(r_slopes)}" if r_slopes else "1"
        r_lines = _r_header(file_name, missing, ["bruceR", "lme4", "lmerTest"]) + [
            f"m_hlm <- lmer(`{dv0}` ~ {' + '.join(f'`{p}`' for p in preds)} + ({re_term} | `{grp}`), data = df)",
            'HLM_summary(m_hlm, file = "Table_HLM.docx")',
        ]
        py_lines = _py_header(file_name, missing, ["from statsmodels.regression.mixed_linear_model import MixedLM"]) + [
            f"model = MixedLM.from_formula({dv0 + ' ~ ' + ' + '.join(preds)!r}, groups={grp!r}, data=df.dropna(), re_formula={re_term!r})",
            "res = model.fit()",
            "print(res.summary())",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 元分析 ----------
    if method == "meta_analysis":
        r_lines = _r_header(file_name, missing, ["metafor"]) + [
            'res <- rma(yi = effect_size, sei = se, data = df, method = "REML")',
            "summary(res)",
            "forest(res)",
            "funnel(res)",
            "regtest(res)  # Egger 回归发表偏倚检验",
        ]
        py_lines = _py_header(file_name, missing, ["from src.analysis.meta_analysis import run_meta_analysis"]) + [
            "res = run_meta_analysis(df, effect_col='effect_size', se_col='se', model='reml')",
            "print(res)",
        ]
        return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}

    # ---------- 通用兜底 ----------
    r_lines = _r_header(file_name, missing, ["bruceR"]) + [
        f"# 分析方法：{method}（DV={dvs}, IV={ivs}）",
        "summary(df)",
    ]
    py_lines = _py_header(file_name, missing, ["from src.analysis.runner import run_analysis"]) + [
        f"# 分析方法：{method}（DV={dvs}, IV={ivs}）",
        "print(df.describe())",
    ]
    return {"r": "\n".join(r_lines), "python": "\n".join(py_lines)}
