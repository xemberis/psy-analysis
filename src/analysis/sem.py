"""SEM 结构方程模型：在 CFA（测量模型）基础上扩展结构路径（潜变量间回归关系）"""
import logging
import math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

from .cfa import assess_statistics, fitted_statistics, model_data
from .latent_stats import estimate, path_products, percentile_summary
from ._lazy_imports import deferred_module, module_available

logger = logging.getLogger(__name__)

SEMOPY_AVAILABLE = module_available("semopy")
semopy = deferred_module("semopy") if SEMOPY_AVAILABLE else None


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
    converged: Optional[bool] = None
    confidence: float = .95
    n_bootstrap: int = 0
    bootstrap_seed: int = 42
    bootstrap_counts: Dict[str, int] = field(default_factory=dict)


def structural_equation_model(
    df: pd.DataFrame,
    measurement_model: Dict[str, List[str]],
    structural_paths: List[str],
    estimator: str = "ML",
    *,
    n_bootstrap: int = 200,
    bootstrap_seed: int = 42,
    confidence: float = .95,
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

    if not (0 < confidence < 1 and isinstance(n_bootstrap, (int, np.integer)) and n_bootstrap >= 0
            and isinstance(bootstrap_seed, (int, np.integer)) and bootstrap_seed >= 0):
        raise ValueError("请核对置信水平、重抽次数和随机种子。")
    result = SEMResult(confidence=confidence, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed)
    try:
        clean = model_data(df, measurement_model, 1)
    except ValueError as exc:
        result.warnings.append(str(exc))
        result.fit_summary = str(exc)
        return result
    available = list(clean.columns)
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
        estimate(model, clean, obj)
        result.converged = True
    except Exception as exc:
        result.converged = False
        detail = "模型未收敛" if isinstance(exc, ArithmeticError) else str(exc)
        result.fit_summary = f"SEM 拟合失败，{detail}。"
        result.warnings.append(result.fit_summary)
        return result

    try:
        fit = fitted_statistics(model, result.n_obs, result.warnings)
        result.fit_indices = fit
        result.fit_acceptable, result.fit_good, result.fit_summary = assess_statistics(fit)
        if fit["DoF"] < 0:
            result.warnings.append(result.fit_summary)
            return result
    except Exception as exc:
        result.warnings.append(f"拟合指标计算失败 {exc}")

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
                    "B": est,
                    "β": std_est if math.isfinite(std_est) else "-",
                    "SE": se,
                    "z": z,
                    "p": p,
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
            if "~" in path and "~~" not in path:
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
                confidence=confidence,
                counts=result.bootstrap_counts,
            )
            if indirect_rows:
                result.indirect_effects = pd.DataFrame(indirect_rows)
    except Exception as exc:
        result.warnings.append(f"间接效应计算失败 {exc}")

    return result


def _bootstrap_sem_indirect(
    clean_df: pd.DataFrame,
    model_syntax: str,
    obj: str,
    triples: List[Tuple[str, str, str]],
    n_bootstrap: int,
    seed: int,
) -> Dict[Tuple[str, str, str], List[float]]:
    """重抽完整个案，每次独立初始化。未收敛及奇异重抽不得进入区间。"""
    samples = {t: [] for t in triples}
    if not triples or n_bootstrap <= 0:
        return samples
    rng = np.random.default_rng(seed)
    n = len(clean_df)
    for _ in range(n_bootstrap):
        boot = clean_df.iloc[rng.integers(n, size=n)].reset_index(drop=True)
        try:
            centered = boot.to_numpy() - boot.mean().to_numpy()
            if np.linalg.matrix_rank(centered) < boot.shape[1]:
                continue
            model = semopy.Model(model_syntax)
            estimate(model, boot, obj)
            for path, value in zip(triples, path_products(model, triples)):
                if math.isfinite(value):
                    samples[path].append(value)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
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
    confidence: float = .95,
    counts: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    """
    从路径系数表中识别并计算间接效应（X→M→Y），并分别报告标准化点估计与非标准化乘积的百分位区间。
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
        std_indirect = std_a * std_b if (math.isfinite(std_a) and math.isfinite(std_b)) else "-"

        b_list = boot_samples.get((iv, mediator, dv), [])
        if counts is not None:
            counts[f"{iv} → {mediator} → {dv}"] = len(b_list)
        if len(b_list) >= 10:
            boot_se, ci_lo, ci_hi, significant = percentile_summary(b_list, confidence)
            sig_label = "✅ 显著" if significant else "不显著"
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
            "a (X→M)": a,
            "b (M→Y)": b,
            "间接效应 (a×b)": indirect,
            "标准化间接效应 (β)": std_indirect,
            "Bootstrap SE": boot_se,
            "CI下限": ci_lo,
            "CI上限": ci_hi,
            "显著": sig_label,
        })

    return indirect_rows
