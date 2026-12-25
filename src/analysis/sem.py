"""SEM 结构方程模型：在 CFA（测量模型）基础上扩展结构路径（潜变量间回归关系）"""
import logging
import math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

from src.analysis.cfa import compute_rmsea_ci, compute_srmr
from src.analysis.thresholds import (
    CFA as _TH_CFA,
    RMSEA as _TH_RMSEA,
    SRMR as _TH_SRMR,
    TLI as _TH_TLI,
)

logger = logging.getLogger(__name__)

try:
    import semopy
    SEMOPY_AVAILABLE = True
except ImportError:
    SEMOPY_AVAILABLE = False


@dataclass
class SEMResult:
    test_type: str = "sem"
    model_syntax: str = ""
    fit_indices: Optional[Dict[str, float]] = None
    fit_acceptable: bool = False
    fit_good: bool = False
    fit_summary: str = ""
    path_coefficients: Optional[pd.DataFrame] = None
    loadings: Optional[pd.DataFrame] = None
    r_squared: Optional[Dict[str, float]] = None
    indirect_effects: Optional[pd.DataFrame] = None
    total_effects: Optional[pd.DataFrame] = None
    n_obs: int = 0
    warnings: List[str] = field(default_factory=list)


def structural_equation_model(
    df: pd.DataFrame,
    measurement_model: Dict[str, List[str]],
    structural_paths: List[str],
    estimator: str = "ML",
    *,
    n_bootstrap: int = 200,
    bootstrap_seed: int = 42,
) -> SEMResult:
    """
    完整结构方程模型：测量模型 + 结构模型。

    参数：
        df: 数据框
        measurement_model: 因子-题目映射（测量模型）
            {"自尊": ["SE1","SE2","SE3"], "焦虑": ["ANX1","ANX2","ANX3"], "孤独": ["LON1","LON2"]}
        structural_paths: 结构路径列表（semopy 语法）
            ["焦虑 ~ 自尊", "孤独 ~ 焦虑 + 自尊"]
            含义：焦虑 由 自尊 预测；孤独 由 焦虑和自尊预测
        estimator: 估计方法（ML / DWLS）

    返回：
        SEMResult 包含路径系数、拟合指标、R²、间接效应等
    """
    if not SEMOPY_AVAILABLE:
        result = SEMResult()
        result.warnings.append("semopy 未安装，无法执行 SEM。请运行 pip install semopy。")
        return result

    result = SEMResult()

    all_items = [item for items in measurement_model.values() for item in items]
    available = [c for c in all_items if c in df.columns]
    if len(available) < len(all_items):
        missing = set(all_items) - set(available)
        result.warnings.append(f"以下观测变量在数据中不存在: {', '.join(missing)}")

    clean = df[available].copy()
    for c in available:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna()
    result.n_obs = len(clean)

    if result.n_obs < len(available) * 5:
        result.warnings.append(
            f"样本量（{result.n_obs}）相对于观测变量数（{len(available)}）偏小，"
            f"建议 N ≥ {len(available) * 5}。"
        )

    syntax_lines = []
    for factor, items in measurement_model.items():
        valid_items = [it for it in items if it in available]
        if valid_items:
            syntax_lines.append(f"{factor} =~ {' + '.join(valid_items)}")

    for path in structural_paths:
        syntax_lines.append(path)

    model_syntax = "\n".join(syntax_lines)
    result.model_syntax = model_syntax

    try:
        model = semopy.Model(model_syntax)
        obj = "MLW" if estimator == "ML" else estimator
        model.fit(clean, obj=obj)
    except Exception as e:
        result.warnings.append(f"SEM 拟合失败: {e}")
        return result

    try:
        stats_obj = semopy.calc_stats(model)
        fit: Dict[str, float] = {}
        for idx_name in ["DoF", "CFI", "TLI", "RMSEA", "chi2", "chi2 p-value", "AIC", "BIC", "GFI", "AGFI"]:
            if idx_name in stats_obj.columns:
                val = stats_obj[idx_name].values[0]
                if pd.notna(val):
                    fit[idx_name] = int(round(float(val))) if idx_name == "DoF" else round(float(val), 4)

        chi2_val = float(fit.get("chi2", 0.0))
        dof_val = int(fit.get("DoF", 0))
        if dof_val > 0:
            fit["chi2/df"] = round(chi2_val / dof_val, 3)

        srmr_real = compute_srmr(model)
        if srmr_real is not None:
            fit["SRMR"] = round(srmr_real, 4)

        rmsea_lo, rmsea_hi = compute_rmsea_ci(chi2_val, dof_val, result.n_obs, confidence=0.90)
        fit["RMSEA 90% CI (LB)"] = round(rmsea_lo, 4)
        fit["RMSEA 90% CI (UB)"] = round(rmsea_hi, 4)

        result.fit_indices = fit
        cfi = float(fit.get("CFI", 0.0))
        tli = float(fit.get("TLI", 0.0))
        rmsea = float(fit.get("RMSEA", 1.0))
        srmr_ok_good = (srmr_real is not None and srmr_real <= _TH_SRMR.good)
        srmr_ok_acc = (srmr_real is None or srmr_real <= _TH_SRMR.acceptable)
        out_of_range = (cfi > 1.001) or (tli > 1.001) or (rmsea < -1e-3)

        if out_of_range:
            result.fit_good = False
            result.fit_acceptable = False
            result.fit_summary = "拟合指标越界（CFI/TLI > 1 或 RMSEA < 0），数值不可信，请检查模型识别或样本量"
        else:
            result.fit_good = (
                cfi >= _TH_CFA.good
                and tli >= _TH_TLI.good
                and rmsea <= _TH_RMSEA.good
                and srmr_ok_good
            )
            result.fit_acceptable = (
                cfi >= _TH_CFA.acceptable
                and tli >= _TH_TLI.acceptable
                and rmsea <= _TH_RMSEA.acceptable
                and srmr_ok_acc
            )
            if result.fit_good:
                result.fit_summary = "模型拟合良好"
            elif result.fit_acceptable:
                result.fit_summary = "模型拟合可接受"
            else:
                result.fit_summary = "模型拟合不佳，建议检查模型设定或修正"
    except Exception as e:
        result.warnings.append(f"拟合指标计算失败: {e}")

    estimates = None
    try:
        estimates = model.inspect(std_est=True)
        path_rows = []
        loading_rows = []

        latent_vars = set(measurement_model.keys())
        observed_vars = set(item for items in measurement_model.values() for item in items)

        def _safe_float(v, default=0.0):
            if v is None or (isinstance(v, str) and v.strip() == "-"):
                return default
            try:
                fval = float(v)
                return fval if math.isfinite(fval) else default
            except (ValueError, TypeError):
                return default

        for _, row in estimates.iterrows():
            op = row.get("op", "")
            lval = str(row.get("lval", ""))
            rval = str(row.get("rval", ""))

            if op != "~":
                continue

            est = _safe_float(row.get("Estimate", 0), 0.0)
            std_raw = row.get("Est. Std", "-")
            std_est = _safe_float(std_raw, float("nan"))
            se = _safe_float(row.get("Std. Err", "-"), 0.0)
            z = _safe_float(row.get("z-value", "-"), 0.0)
            p = _safe_float(row.get("p-value", "-"), 1.0)

            if lval in observed_vars and rval in latent_vars:
                loading_rows.append({
                    "潜变量": rval,
                    "观测变量": lval,
                    "载荷": round(est, 3),
                    "标准载荷": round(std_est, 3) if math.isfinite(std_est) else "-",
                    "SE": round(se, 3) if se > 0 else "-",
                    "z": round(z, 3) if z != 0 else "-",
                    "p": round(p, 4) if p < 1 else "-",
                })
            elif lval in latent_vars and rval in latent_vars:
                path_rows.append({
                    "因变量": lval,
                    "自变量": rval,
                    "B": round(est, 3),
                    "β": round(std_est, 3) if math.isfinite(std_est) else "-",
                    "SE": round(se, 3),
                    "z": round(z, 3),
                    "p": round(p, 4),
                    "显著": "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "",
                })

        if path_rows:
            result.path_coefficients = pd.DataFrame(path_rows)
        if loading_rows:
            result.loadings = pd.DataFrame(loading_rows)
    except Exception as e:
        result.warnings.append(f"参数提取失败: {e}")

    # 真实潜变量 R²：标准化解中内生潜变量的残差方差 Est. Std 即 (1 - R²)
    try:
        endogenous = set()
        for path in structural_paths:
            if "~" in path:
                dv_part = path.split("~")[0].strip()
                if dv_part:
                    endogenous.add(dv_part)

        r2_dict: Dict[str, float] = {}
        if estimates is None:
            estimates = model.inspect(std_est=True)
        if estimates is not None and "Est. Std" in estimates.columns:
            for endo in endogenous:
                var_rows = estimates[
                    (estimates["lval"] == endo)
                    & (estimates["op"] == "~~")
                    & (estimates["rval"] == endo)
                ]
                if not var_rows.empty:
                    std_resid_raw = var_rows.iloc[0]["Est. Std"]
                    try:
                        std_resid = float(std_resid_raw)
                    except (ValueError, TypeError):
                        std_resid = float("nan")
                    if math.isfinite(std_resid) and 0.0 <= std_resid <= 1.0:
                        r2_dict[endo] = round(1.0 - std_resid, 3)
                    elif math.isfinite(std_resid):
                        result.warnings.append(
                            f"内生潜变量「{endo}」标准化残差方差={std_resid:.3f} 超出 [0,1]，未计算 R²。"
                        )

        if r2_dict:
            result.r_squared = r2_dict
    except Exception as exc:
        logger.debug("structural_equation_model: R² 提取回退 %s", exc)

    try:
        path_df = result.path_coefficients
        if path_df is not None and len(path_df) >= 2:
            indirect_rows = _compute_indirect_effects(
                path_df,
                measurement_model,
                clean_df=clean,
                model_syntax=model_syntax,
                obj=obj,
                n_bootstrap=n_bootstrap,
                bootstrap_seed=bootstrap_seed,
                warnings_list=result.warnings,
            )
            if indirect_rows:
                result.indirect_effects = pd.DataFrame(indirect_rows)
    except Exception as exc:
        logger.debug("structural_equation_model: 间接效应回退 %s", exc)

    return result


def _bootstrap_sem_indirect(
    clean_df: pd.DataFrame,
    model_syntax: str,
    obj: str,
    triples: List[Tuple[str, str, str]],
    n_bootstrap: int,
    seed: int,
) -> Dict[Tuple[str, str, str], List[float]]:
    """对 SEM 间接路径执行确定性非参数 Bootstrap 重采样，返回每条路径的有效 a*b 样本。

    复用单个已解析的 semopy.Model 并直接读取 mx_beta 矩阵，避免每轮重复解析语法与求 Hessian。
    """
    samples: Dict[Tuple[str, str, str], List[float]] = {t: [] for t in triples}
    if n_bootstrap <= 0 or not triples:
        return samples

    rng = np.random.default_rng(seed)
    n = len(clean_df)
    values = clean_df.to_numpy()
    cols = list(clean_df.columns)

    try:
        boot_model = semopy.Model(model_syntax)
        row_names = list(boot_model.names_beta[0])
        col_names = list(boot_model.names_beta[1])
        row_idx = {name: i for i, name in enumerate(row_names)}
        col_idx = {name: i for i, name in enumerate(col_names)}
        indexed_triples = [
            (
                (iv, med, dv),
                (row_idx[med], col_idx[iv]),
                (row_idx[dv], col_idx[med]),
            )
            for iv, med, dv in triples
            if med in row_idx and iv in col_idx and dv in row_idx and med in col_idx
        ]
    except Exception:
        return samples

    if not indexed_triples:
        return samples

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_df = pd.DataFrame(values[idx], columns=cols)
        try:
            boot_model.fit(boot_df, obj=obj)
            beta = boot_model.mx_beta
            for triple, (a_r, a_c), (b_r, b_c) in indexed_triples:
                a_val = float(beta[a_r, a_c])
                b_val = float(beta[b_r, b_c])
                ab = a_val * b_val
                if math.isfinite(ab):
                    samples[triple].append(ab)
        except Exception:
            continue

    return samples


def _compute_indirect_effects(
    path_df: pd.DataFrame,
    measurement_model: Dict[str, List[str]],
    *,
    clean_df: Optional[pd.DataFrame] = None,
    model_syntax: str = "",
    obj: str = "MLW",
    n_bootstrap: int = 200,
    bootstrap_seed: int = 42,
    warnings_list: Optional[List[str]] = None,
) -> List[Dict]:
    """
    从路径系数表中识别并计算间接效应（X→M→Y），并附标准化间接效应与 Bootstrap 95% CI。
    """
    latent_vars = set(measurement_model.keys())
    effects: Dict[str, Dict[str, float]] = {}
    std_effects: Dict[str, Dict[str, float]] = {}
    for _, row in path_df.iterrows():
        dv = str(row["因变量"])
        iv = str(row["自变量"])
        effects.setdefault(dv, {})[iv] = float(row["B"])
        beta_raw = row.get("β", "-")
        try:
            beta_val = float(beta_raw)
        except (ValueError, TypeError):
            beta_val = float("nan")
        if math.isfinite(beta_val):
            std_effects.setdefault(dv, {})[iv] = beta_val

    triples: List[Tuple[str, str, str]] = []
    for mediator in sorted(latent_vars):
        if mediator not in effects:
            continue
        for iv in effects[mediator]:
            for dv in effects:
                if dv == mediator or dv == iv:
                    continue
                if mediator in effects.get(dv, {}):
                    triples.append((iv, mediator, dv))

    if not triples:
        return []

    boot_samples: Dict[Tuple[str, str, str], List[float]] = {}
    if clean_df is not None and model_syntax and n_bootstrap > 0:
        boot_samples = _bootstrap_sem_indirect(
            clean_df, model_syntax, obj, triples, n_bootstrap, bootstrap_seed
        )

    indirect_rows = []
    for iv, mediator, dv in triples:
        a = effects[mediator][iv]
        b = effects[dv][mediator]
        indirect = a * b

        std_a = std_effects.get(mediator, {}).get(iv, float("nan"))
        std_b = std_effects.get(dv, {}).get(mediator, float("nan"))
        std_indirect = round(std_a * std_b, 3) if (math.isfinite(std_a) and math.isfinite(std_b)) else "-"

        b_list = boot_samples.get((iv, mediator, dv), [])
        if len(b_list) >= 10:
            arr = np.asarray(b_list, dtype=float)
            boot_se = round(float(np.std(arr, ddof=1)), 3)
            ci_lo = round(float(np.percentile(arr, 2.5)), 3)
            ci_hi = round(float(np.percentile(arr, 97.5)), 3)
            sig_label = "✅ 显著" if (ci_lo * ci_hi > 0) else "不显著"
            if len(b_list) < n_bootstrap and warnings_list is not None:
                warnings_list.append(
                    f"间接路径 {iv}→{mediator}→{dv} Bootstrap 有效重采样 {len(b_list)}/{n_bootstrap} 次。"
                )
        else:
            boot_se = "-"
            ci_lo = "-"
            ci_hi = "-"
            sig_label = "未检验"
            if n_bootstrap > 0 and warnings_list is not None:
                warnings_list.append(
                    f"间接路径 {iv}→{mediator}→{dv} Bootstrap 有效重采样不足（{len(b_list)}/{n_bootstrap}），未给出置信区间。"
                )

        indirect_rows.append({
            "路径": f"{iv} → {mediator} → {dv}",
            "a (X→M)": round(a, 3),
            "b (M→Y)": round(b, 3),
            "间接效应 (a×b)": round(indirect, 3),
            "标准化间接效应 (β)": std_indirect,
            "Bootstrap SE": boot_se,
            "CI下限": ci_lo,
            "CI上限": ci_hi,
            "显著": sig_label,
        })

    return indirect_rows
