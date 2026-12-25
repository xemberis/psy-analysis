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

from src.analysis.cfa import confirmatory_factor_analysis, compute_srmr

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


def _run_ulmc_cfa(
    clean_df: pd.DataFrame,
    factor_structure: Dict[str, List[str]],
) -> tuple[Optional[pd.DataFrame], Dict[str, Optional[float]], Optional[bool], List[str]]:
    """对比原多因子 CFA 模型与加入正交共同方法潜因子（CMV）的模型。"""
    warns: List[str] = []
    if not SEMOPY_AVAILABLE:
        warns.append("未安装 semopy，跳过 ULMC 潜因子法，仅报告 Harman 单因素检验。")
        return None, {}, None, warns

    clean_factors = {
        k: [it for it in v if it in clean_df.columns]
        for k, v in factor_structure.items()
    }
    clean_factors = {k: v for k, v in clean_factors.items() if len(v) >= 2}
    if len(clean_factors) < 2:
        warns.append("ULMC 至少需要 2 个因子（每因子 ≥2 题），已跳过 ULMC 仅报告 Harman 检验。")
        return None, {}, None, warns

    # 1. 基线理论多因子 CFA
    base_cfa = confirmatory_factor_analysis(clean_df, clean_factors)
    if base_cfa.is_fallback or base_cfa.chi2 <= 0:
        warns.append("基线理论多因子 CFA 拟合失败，无法执行 ULMC 模型对比。")
        return None, {}, None, warns

    # 2. 加入正交共同方法潜因子 __CMV__（与各理论因子协方差固定为 0）
    all_items = [it for items in clean_factors.values() for it in items]
    fnames = list(clean_factors.keys())
    syntax_lines = [f"{fn} =~ {' + '.join(items)}" for fn, items in clean_factors.items()]
    syntax_lines.append(f"__CMV__ =~ {' + '.join(all_items)}")
    for i in range(len(fnames)):
        for j in range(i + 1, len(fnames)):
            syntax_lines.append(f"{fnames[i]} ~~ {fnames[j]}")
    for fn in fnames:
        syntax_lines.append(f"__CMV__ ~~ 0*{fn}")

    try:
        cmv_model = semopy.Model("\n".join(syntax_lines))
        cmv_model.fit(clean_df[all_items], obj="MLW")
        stats = semopy.calc_stats(cmv_model)
        cmv_chi2 = float(stats["chi2"].iloc[0])
        cmv_df = int(round(float(stats["DoF"].iloc[0])))
        cmv_cfi = float(stats["CFI"].iloc[0])
        cmv_tli = float(stats["TLI"].iloc[0])
        cmv_rmsea = float(stats["RMSEA"].iloc[0])
        cmv_srmr = compute_srmr(cmv_model)
    except Exception as exc:
        warns.append(f"ULMC 含方法因子模型拟合未收敛（{type(exc).__name__}），请结合 Harman 与研究设计评估。")
        return None, {}, None, warns

    d_cfi = round(cmv_cfi - base_cfa.cfi, 4)
    d_tli = round(cmv_tli - base_cfa.tli, 4)
    d_rmsea = round(cmv_rmsea - base_cfa.rmsea, 4)
    d_srmr = round(cmv_srmr - base_cfa.srmr, 4) if (cmv_srmr is not None and np.isfinite(base_cfa.srmr)) else None

    # 判据：加入共同方法因子后拟合改善幅度 |ΔCFI| < .010 且 |ΔRMSEA| < .015 视为无严重 CMV
    ulmc_pass = (abs(d_cfi) < 0.010) and (abs(d_rmsea) < 0.015)

    comp = pd.DataFrame([
        {
            "模型": "原理论多因子模型 (CFA)",
            "χ²": round(base_cfa.chi2, 3),
            "df": int(base_cfa.chi2_df),
            "CFI": round(base_cfa.cfi, 3),
            "TLI": round(base_cfa.tli, 3),
            "RMSEA": round(base_cfa.rmsea, 3),
            "SRMR": round(base_cfa.srmr, 3) if np.isfinite(base_cfa.srmr) else "-",
        },
        {
            "模型": "加入共同方法潜因子模型 (ULMC)",
            "χ²": round(cmv_chi2, 3),
            "df": cmv_df,
            "CFI": round(cmv_cfi, 3),
            "TLI": round(cmv_tli, 3),
            "RMSEA": round(cmv_rmsea, 3),
            "SRMR": round(cmv_srmr, 3) if cmv_srmr is not None else "-",
        },
        {
            "模型": "变化量 (Δ = ULMC - CFA)",
            "χ²": round(cmv_chi2 - base_cfa.chi2, 3),
            "df": cmv_df - int(base_cfa.chi2_df),
            "CFI": round(d_cfi, 3),
            "TLI": round(d_tli, 3),
            "RMSEA": round(d_rmsea, 3),
            "SRMR": round(d_srmr, 3) if d_srmr is not None else "-",
        },
    ])
    deltas = {"delta_cfi": d_cfi, "delta_tli": d_tli, "delta_rmsea": d_rmsea, "delta_srmr": d_srmr}
    return comp, deltas, ulmc_pass, warns


def common_method_bias(
    df: pd.DataFrame,
    items: Optional[List[str]] = None,
    factor_structure: Optional[Dict[str, List[str]]] = None,
) -> CMVResult:
    """执行共同方法偏差检验（Harman 单因素 + 可选 ULMC 控制未测单一方法潜因子法）。"""
    if not items and factor_structure:
        items = [it for v in factor_structure.values() for it in v]
    if not items:
        items = list(df.select_dtypes(include=["number"]).columns)

    avail = [c for c in items if c in df.columns]
    if len(avail) < 3:
        raise ValueError("共同方法偏差检验至少需要 3 个有效题项列。")

    clean = df[avail].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) < 10:
        raise ValueError(f"有效完整样本不足（N={len(clean)}），无法执行共同方法偏差检验。")

    # 过滤零方差列
    valid_cols = [c for c in avail if float(clean[c].std(ddof=1)) > 0]
    if len(valid_cols) < 3:
        raise ValueError("有效变异题项不足 3 列，无法计算相关矩阵特征值。")

    corr = np.corrcoef(clean[valid_cols].to_numpy(dtype=float), rowvar=False)
    eigvals = np.linalg.eigvalsh(corr)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(np.sum(eigvals))
    first_eig = float(eigvals[0])
    first_pct = round((first_eig / total_var) * 100.0, 2) if total_var > 0 else 0.0
    n_gt1 = int(np.sum(eigvals > 1.0))
    harman_pass = first_pct < 40.0

    warnings_list = [
        "方法学提示：Harman 单因素检验敏感度有限（Podsakoff et al., 2003），推荐结合控制未测单一方法潜因子法（ULMC）或多时点/多来源程序控制共同汇报。"
    ]

    ulmc_df, deltas, ulmc_pass, ulmc_warns = (None, {}, None, [])
    if factor_structure:
        ulmc_df, deltas, ulmc_pass, ulmc_warns = _run_ulmc_cfa(clean, factor_structure)
        warnings_list.extend(ulmc_warns)

    apa_parts = [
        f"采用 Harman 单因素检验对 {len(valid_cols)} 个测量题项进行共同方法偏差检查（N = {len(clean)}）。"
        f"未旋转主成分分析共提取出 {n_gt1} 个特征值大于 1 的因子，"
        f"最大因子方差解释率为 {first_pct:.2f}%（{'低于' if harman_pass else '达到或超过'} 40% 临界标准）。"
    ]
    if ulmc_df is not None and ulmc_pass is not None:
        apa_parts.append(
            f"进一步采用控制未测单一方法潜因子法（ULMC）比较原多因子模型与加入共同方法因子后的模型，"
            f"拟合指标变化量 ΔCFI = {deltas['delta_cfi']:+.3f}，ΔTLI = {deltas['delta_tli']:+.3f}，"
            f"ΔRMSEA = {deltas['delta_rmsea']:+.3f}，"
            f"{'未出现明显改善（|ΔCFI| < .010 且 |ΔRMSEA| < .015），表明本研究不存在严重的共同方法偏差。' if ulmc_pass else '变化幅度超过常规阈值，提示可能存在一定共同方法偏差，建议在讨论中说明。'}"
        )

    return CMVResult(
        n_obs=len(clean),
        n_items=len(valid_cols),
        harman_first_eigenvalue=round(first_eig, 3),
        harman_first_factor_pct=first_pct,
        harman_n_factors_gt1=n_gt1,
        harman_pass=harman_pass,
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
