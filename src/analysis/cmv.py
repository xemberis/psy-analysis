"""共同方法偏差检验（Common Method Bias, CMV）：Harman 单因素检验 + ULMC 控制未测单一方法潜因子法。

参考文献：
- Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). JAP.
- 周浩, 龙立荣. (2004). 共同方法偏差的统计检验与控制方法. 心理科学进展, 12(6), 942-950.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.cfa import _build_model_syntax, fitted_statistics, model_data
from src.analysis.latent_stats import estimate

try:
    import semopy
    SEMOPY_AVAILABLE = True
except ImportError:
    SEMOPY_AVAILABLE = False


@dataclass
class CMVResult:
    """共同方法偏差检验结果。"""
    test_type: str = "common_method_bias"
    n_obs: int = 0
    n_items: int = 0
    # Harman 单因素检验
    harman_first_eigenvalue: float = 0.0
    harman_first_factor_pct: float = 0.0
    harman_n_factors_gt1: int = 0
    harman_pass: bool = True
    # ULMC 控制未测单一方法潜因子法（可选，需提供 factor_structure）
    ulmc_performed: bool = False
    ulmc_comparison: Optional[pd.DataFrame] = None
    delta_cfi: Optional[float] = None
    delta_tli: Optional[float] = None
    delta_rmsea: Optional[float] = None
    delta_srmr: Optional[float] = None
    ulmc_pass: Optional[bool] = None
    apa_text_zh: str = ""
    warnings: List[str] = field(default_factory=list)
    ulmc_requested: bool = False
    source_items: List[str] = field(default_factory=list)
    source_factors: Dict[str, List[str]] = field(default_factory=dict)
    varying_items: List[str] = field(default_factory=list)


def _below(value, limit):
    # A subtraction of two indices around one can lose a few machine ulps.
    return abs(value) < limit - 8 * np.finfo(float).eps


def _fit_changes(base, extra):
    keys = ("CFI", "TLI", "RMSEA")
    for fit in (base, extra):
        if (not all(np.isfinite(fit.get(k, np.nan)) for k in ("DoF", "chi2", *keys))
                or fit["DoF"] <= 0 or fit["chi2"] < 0 or fit["RMSEA"] < 0):
            raise ValueError("模型自由度或拟合指标不可用。")
    if extra["DoF"] >= base["DoF"]:
        raise ValueError("未形成增加自由参数的模型。")
    delta = {"delta_" + k.lower(): float(extra[k] - base[k]) for k in keys}
    delta["delta_srmr"] = (float(extra["SRMR"] - base["SRMR"])
                           if all(np.isfinite(f.get("SRMR", np.nan)) for f in (base, extra)) else None)
    small = _below(delta["delta_cfi"], .010) and _below(delta["delta_rmsea"], .015)
    return delta, bool(small)


def near_limit(value, limit, digits=3, signed=False):
    """Keep extra digits if ordinary display would move a value to a cutoff."""
    sign = "+" if signed else ""
    if abs(abs(value)-limit) <= 8*np.finfo(float).eps*max(1.,limit):
        value = float(np.copysign(limit,value))
    for precision in range(digits, 16):
        label = format(value, f"{sign}.{precision}f")
        if abs(float(label)) != limit or abs(value) == limit:
            return label
    return format(value, f"{sign}.17g")


def harman_pct(value):
    return near_limit(value, 40., 2)


def display_comparison(table):
    shown = table.copy().astype(object)
    for i in range(len(table)):
        for name in ("χ²", "CFI", "TLI", "RMSEA", "SRMR"):
            v = table.iloc[i][name]
            if pd.isna(v) or v == "-":
                label = "—"
            elif i == 2 and name in ("CFI", "RMSEA"):
                label = near_limit(float(v), .010 if name == "CFI" else .015, signed=True)
            else:
                label = f"{v:+.3f}" if i == 2 else f"{v:.3f}"
            shown.iat[i, shown.columns.get_loc(name)] = label
    return shown


def _run_ulmc_cfa(
    clean_df: pd.DataFrame,
    factor_structure: Dict[str, List[str]],
) -> tuple[Optional[pd.DataFrame], Dict[str, Optional[float]], Optional[bool], List[str]]:
    """Fit both models on exactly the same indicators with the same MLW estimator."""
    warns = []
    if not SEMOPY_AVAILABLE:
        return None, {}, None, ["未安装 semopy，未执行 ULMC 模型比较。"]
    if (len(factor_structure) < 2
            or any(len(set(items)) < 3 or len(set(items)) != len(items) for items in factor_structure.values())
            or {it for items in factor_structure.values() for it in items} != set(clean_df.columns)):
        return None, {}, None, ["ULMC 需要至少两个理论因子，每因子至少三个不同题项，且题项集合须与检验一致。未作模型比较。"]
    # Avoid interpreting item names, spaces or punctuation as model syntax.
    labels = {name: f"item_{j}" for j, name in enumerate(clean_df.columns)}
    factors = {f"factor_{i}": [labels[item] for item in cols]
               for i, cols in enumerate(factor_structure.values())}
    try:
        data = model_data(clean_df.rename(columns=labels), factors, 3)
        names = list(data)
        base_model = _build_model_syntax(names, factors)
        augmented = "\n".join([base_model, "method_factor =~ " + " + ".join(names),
                               *(f"method_factor ~~ 0*{name}" for name in factors)])
        fits = []
        for syntax in (base_model, augmented):
            model = semopy.Model(syntax)
            estimate(model, data, "MLW")
            fits.append(fitted_statistics(model, len(data), warns))
        base, extra = fits
        deltas, small = _fit_changes(base, extra)
    except ArithmeticError:
        return None, {}, None, [*warns, "ULMC 比较所需模型未收敛，暂不判断拟合变化。"]
    except Exception as exc:
        return None, {}, None, [*warns, f"ULMC 比较未取得有效估计（{type(exc).__name__}），请核对题项、自由度与模型设定。"]

    def row(label, fit):
        return {"模型": label, "χ²": fit["chi2"], "df": int(fit["DoF"]),
                **{k: fit.get(k, np.nan) for k in ("CFI", "TLI", "RMSEA", "SRMR")}}

    comp = pd.DataFrame([
        row("原理论多因子模型 (CFA)", base),
        row("加入共同方法潜因子模型 (ULMC)", extra),
        {"模型": "变化量 (Δ = ULMC - CFA)", "χ²": extra["chi2"]-base["chi2"],
         "df": extra["DoF"]-base["DoF"], **{k: deltas["delta_"+k.lower()]
                                          for k in ("CFI", "TLI", "RMSEA", "SRMR")}},
    ])
    return comp, deltas, small, warns


def common_method_bias(
    df: pd.DataFrame,
    items: Optional[List[str]] = None,
    factor_structure: Optional[Dict[str, List[str]]] = None,
) -> CMVResult:
    """执行共同方法偏差检验（Harman 单因素 + 可选 ULMC 控制未测单一方法潜因子法）。"""
    if not items and factor_structure:
        items = list(dict.fromkeys(it for v in factor_structure.values() for it in v))
    if not items:
        items = list(df.select_dtypes(include=["number"]).columns)

    avail = list(items)
    if len(set(avail)) != len(avail) or df.columns[df.columns.isin(avail)].has_duplicates:
        raise ValueError("共同方法偏差检验的题项列不能重复。")
    if any(c not in df for c in avail):
        raise ValueError("指定的题项列不完整，请核对原始数据和变量设置。")
    if len(avail) < 3:
        raise ValueError("共同方法偏差检验至少需要 3 个有效题项列。")

    clean = df[avail].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    if len(clean) < 10:
        raise ValueError(f"有效完整样本不足（N={len(clean)}），无法执行共同方法偏差检验。")

    # 过滤零方差列
    valid_cols = [c for c in avail if clean[c].nunique() > 1]
    if len(valid_cols) < 3:
        raise ValueError("有效变异题项不足 3 列，无法计算相关矩阵特征值。")

    corr = np.corrcoef(clean[valid_cols].to_numpy(dtype=float), rowvar=False)
    eigvals = np.linalg.eigvalsh(corr)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    first_eig = float(eigvals[0])
    # Correlation matrices have trace p. Absorb eigensolver noise at exact ties only.
    first_pct = 100 * first_eig / len(valid_cols)
    if abs(first_pct - 40) <= 32 * np.finfo(float).eps * 40:
        first_pct = 40.
    n_gt1 = int(np.sum(eigvals > 1 + 8*np.finfo(float).eps*len(valid_cols)))
    harman_pass = bool(first_pct < 40.)

    warnings_list = [
        "方法学提示：Harman 单因素检验敏感度有限（Podsakoff et al., 2003），推荐结合控制未测单一方法潜因子法（ULMC）或多时点/多来源程序控制共同汇报。"
    ]

    if len(valid_cols) < len(avail):
        warnings_list.append(f"完整作答中有 {len(avail)-len(valid_cols)} 个恒定题项，未纳入主成分计算。")
    ulmc_df, deltas, ulmc_pass, ulmc_warns = (None, {}, None, [])
    if factor_structure:
        ulmc_df, deltas, ulmc_pass, ulmc_warns = _run_ulmc_cfa(clean, factor_structure)
        warnings_list.extend(ulmc_warns)

    apa_parts = [
        f"采用 Harman 单因素检验对 {len(valid_cols)} 个测量题项进行共同方法偏差检查（N = {len(clean)}）。"
        f"未旋转主成分分析有 {n_gt1} 个特征值大于 1，"
        f"第一主成分解释率为 {harman_pct(first_pct)}%（{'低于' if harman_pass else '达到或超过'} 40% 参考线）。"
        "单凭这一结果不能排除或认定共同方法偏差。"
    ]
    if ulmc_df is not None and ulmc_pass is not None:
        apa_parts.append(
            f"进一步采用控制未测单一方法潜因子法（ULMC）比较原多因子模型与加入共同方法因子后的模型，"
            f"拟合指标变化量 ΔCFI = {near_limit(deltas['delta_cfi'], .010, signed=True)}，"
            f"ΔTLI = {deltas['delta_tli']:+.3f}，ΔRMSEA = {near_limit(deltas['delta_rmsea'], .015, signed=True)}。"
            f"{'两项绝对变化均低于参考线' if ulmc_pass else '至少一项绝对变化达到或超过参考线'}"
            "（参考线分别为 |ΔCFI| = .010、|ΔRMSEA| = .015），应结合变化方向和研究设计判断。"
        )
    elif factor_structure:
        apa_parts.append("没有取得可比较的 ULMC 拟合结果。")

    return CMVResult(
        n_obs=len(clean),
        n_items=len(valid_cols),
        source_items=avail,
        source_factors={name: list(cols) for name, cols in (factor_structure or {}).items()},
        varying_items=valid_cols,
        harman_first_eigenvalue=first_eig,
        harman_first_factor_pct=first_pct,
        harman_n_factors_gt1=n_gt1,
        harman_pass=harman_pass,
        ulmc_requested=bool(factor_structure),
        ulmc_performed=(ulmc_df is not None),
        ulmc_comparison=ulmc_df,
        delta_cfi=deltas.get("delta_cfi"),
        delta_tli=deltas.get("delta_tli"),
        delta_rmsea=deltas.get("delta_rmsea"),
        delta_srmr=deltas.get("delta_srmr"),
        ulmc_pass=ulmc_pass,
        apa_text_zh=" ".join(apa_parts),
        warnings=warnings_list,
    )
