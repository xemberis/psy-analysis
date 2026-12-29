"""多组验证性因素分析测量不变性检验（Multi-Group CFA Measurement Invariance）。

基于精确多组正态理论极大似然（Normal-Theory Maximum Likelihood, ML）联合估计：
1. M1 Configural Invariance（形态不变性）：各组独立估计载荷 Λ_g、潜变量协方差 Φ_g 与残差方差 Θ_g
2. M2 Metric Invariance（弱不变性）：跨组约束因子载荷等价 Λ_1 = ... = Λ_G = Λ
3. M3 Scalar Invariance（强不变性）：跨组约束因子载荷 Λ 与题项截距 τ 同时等价（参照组潜均值 α_1 = 0，其余组 α_g 自由估计）

严格嵌套模型保证 χ²_cfg ≤ χ²_metric ≤ χ²_scalar，同时输出嵌套似然比检验（Δχ², Δdf, Δp）与
Chen (2007) 准则（|ΔCFI| ≤ .010 且 |ΔRMSEA| ≤ .015）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats as sp_stats


@dataclass
class InvarianceResult:
    """多组 CFA 测量不变性检验结果。"""

    test_type: str = "measurement_invariance"
    group_col: str = ""
    groups: List[str] = field(default_factory=list)
    n_per_group: Dict[str, int] = field(default_factory=dict)
    comparison_table: Optional[pd.DataFrame] = None
    configural_pass: bool = False
    metric_pass: bool = False
    scalar_pass: bool = False
    highest_level: str = "未通过"
    apa_text_zh: str = ""
    warnings: List[str] = field(default_factory=list)
    converged: bool = False
    optimization_diagnostics: List[Dict] = field(default_factory=list)


class InvarianceConvergenceError(ValueError):
    """A model failed both estimators and has no publishable fitted result."""

    def __init__(self, stage: str, diagnostics: List[Dict]):
        super().__init__(
            f"测量不变性模型（{stage}）未收敛，已停止生成比较和拟合结论。请核对模型、样本与题项共线性。"
        )
        self.optimization_diagnostics = diagnostics


def _optimize_checked(objective, initial, stage, iterations, diagnostics=None):
    """Keep the tuple interfaces below while requiring a finite successful fit."""
    start = np.asarray(initial, dtype=float)
    attempts = []
    for algorithm, settings in (
        ("BFGS", {"gtol": 1e-6, "maxiter": iterations}),
        ("L-BFGS-B", {"ftol": 1e-12, "maxiter": iterations, "maxls": 50}),
    ):
        result = optimize.minimize(
            objective, start, method=algorithm, jac="3-point", options=settings
        )
        values = np.asarray(getattr(result, "x", []), dtype=float)
        finite = values.shape == start.shape and np.isfinite(values).all()
        value = float(getattr(result, "fun", float("nan")))
        if finite:
            checked = float(objective(values))
            finite = np.isfinite(checked) and 0 <= checked < 1e9 and np.isfinite(value)
            finite = bool(finite and np.isclose(value, checked, rtol=1e-6, atol=1e-6))
        success = bool(getattr(result, "success", False)) and bool(finite)
        attempts.append(
            {
                "algorithm": algorithm,
                "success": bool(getattr(result, "success", False)),
                "valid": success,
                "status": int(getattr(result, "status", -1)),
                "message": str(getattr(result, "message", ""))[:200],
                "objective": value if np.isfinite(value) else None,
                "iterations": int(getattr(result, "nit", 0)),
            }
        )
        if success:
            if diagnostics is not None:
                diagnostics.append(
                    {
                        "stage": stage,
                        "converged": True,
                        "selected": algorithm,
                        "attempts": attempts,
                    }
                )
            return result
        if values.shape == start.shape and np.isfinite(values).all():
            start = values
    record = {
        "stage": stage,
        "converged": False,
        "selected": None,
        "attempts": attempts,
    }
    if diagnostics is not None:
        diagnostics.append(record)
    raise InvarianceConvergenceError(
        stage, list(diagnostics) if diagnostics is not None else [record]
    )


def _factor_layout(
    factors: Dict[str, List[str]],
) -> Tuple[List[str], List[str], List[Tuple[int, int]], np.ndarray]:
    """返回 (all_items, factor_names, free_loading_positions, fixed_loading_mask)。

    每个因子的第 1 道题载荷固定为 1.0（单位载荷识别），其余题项载荷自由估计。
    """
    factor_names = list(factors.keys())
    all_items: List[str] = []
    item_to_idx: Dict[str, int] = {}
    for fn in factor_names:
        for it in factors[fn]:
            if it not in item_to_idx:
                item_to_idx[it] = len(all_items)
                all_items.append(it)

    p = len(all_items)
    m = len(factor_names)
    fixed_mask = np.zeros((p, m), dtype=float)
    free_positions: List[Tuple[int, int]] = []
    for f_idx, fn in enumerate(factor_names):
        for pos_in_f, it in enumerate(factors[fn]):
            i_idx = item_to_idx[it]
            if pos_in_f == 0:
                fixed_mask[i_idx, f_idx] = 1.0
            else:
                free_positions.append((i_idx, f_idx))
    return all_items, factor_names, free_positions, fixed_mask


def _build_lambda(
    free_vals: np.ndarray,
    free_positions: List[Tuple[int, int]],
    fixed_mask: np.ndarray,
) -> np.ndarray:
    lam = fixed_mask.copy()
    for val, (i_idx, f_idx) in zip(free_vals, free_positions):
        lam[i_idx, f_idx] = val
    return lam


def _unpack_phi(vec: np.ndarray, m: int) -> np.ndarray:
    """用下三角 Cholesky 参数化保证潜变量协方差矩阵 Φ 正定。"""
    L = np.zeros((m, m), dtype=float)
    cursor = 0
    for i in range(m):
        for j in range(i + 1):
            if i == j:
                L[i, j] = np.exp(np.clip(vec[cursor], -6.0, 6.0))
            else:
                L[i, j] = vec[cursor]
            cursor += 1
    return L @ L.T


def _pack_phi(phi: np.ndarray) -> np.ndarray:
    m = phi.shape[0]
    # 轻微正则化确保 Cholesky 可分解
    eigvals, eigvecs = np.linalg.eigh(phi)
    eigvals = np.maximum(eigvals, 1e-4)
    phi_pd = (eigvecs * eigvals) @ eigvecs.T
    L = np.linalg.cholesky(phi_pd)
    vals = []
    for i in range(m):
        for j in range(i + 1):
            vals.append(float(np.log(max(L[i, j], 1e-4))) if i == j else float(L[i, j]))
    return np.asarray(vals, dtype=float)


def _ml_discrepancy_cov(sigma: np.ndarray, S: np.ndarray, logdet_S: float) -> float:
    p = S.shape[0]
    sign, logdet_sig = np.linalg.slogdet(sigma)
    if sign <= 0 or not np.isfinite(logdet_sig):
        return 1e10
    try:
        tr_term = float(np.trace(np.linalg.solve(sigma, S)))
    except np.linalg.LinAlgError:
        return 1e10
    val = float(logdet_sig - logdet_S + tr_term - p)
    return max(0.0, val)


def _profile_scalar_means(
    lam: np.ndarray,
    sigmas: List[np.ndarray],
    means: List[np.ndarray],
    ns: List[int],
) -> Tuple[float, np.ndarray, List[np.ndarray]]:
    """给定共享 Λ 与各组 Σ_g，解析求解全局最优共享截距 τ 与非参照组潜均值 α_2..α_G。

    最小化 Σ_g N_g (x̄_g - τ - Λ α_g)^T Σ_g^{-1} (x̄_g - τ - Λ α_g)，其中 α_1 = 0。
    返回 (加权均值残差二次型总和, tau, [mu_1, ..., mu_G])。
    """
    G = len(sigmas)
    p, m = lam.shape
    dim = p + (G - 1) * m
    H = np.zeros((dim, dim), dtype=float)
    rhs = np.zeros(dim, dtype=float)

    inv_sigmas: List[np.ndarray] = []
    for g in range(G):
        inv_s = np.linalg.inv(sigmas[g])
        inv_sigmas.append(inv_s)
        W = ns[g] * inv_s
        H[:p, :p] += W
        rhs[:p] += W @ means[g]
        if g > 0:
            sl = slice(p + (g - 1) * m, p + g * m)
            WL = W @ lam
            H[:p, sl] += WL
            H[sl, :p] += WL.T
            H[sl, sl] += lam.T @ WL
            rhs[sl] += WL.T @ means[g]

    try:
        sol = np.linalg.solve(H + 1e-10 * np.eye(dim), rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(H, rhs, rcond=None)[0]

    tau = sol[:p]
    mu_list: List[np.ndarray] = []
    mean_chi2 = 0.0
    for g in range(G):
        if g == 0:
            mu_g = tau.copy()
        else:
            alpha_g = sol[p + (g - 1) * m : p + g * m]
            mu_g = tau + lam @ alpha_g
        mu_list.append(mu_g)
        diff = means[g] - mu_g
        mean_chi2 += float(ns[g] * (diff.T @ inv_sigmas[g] @ diff))
    return max(0.0, mean_chi2), tau, mu_list


def _bentler_srmr_group(
    S: np.ndarray,
    sigma: np.ndarray,
    mean_obs: Optional[np.ndarray] = None,
    mean_imp: Optional[np.ndarray] = None,
) -> float:
    p = S.shape[0]
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    denom = np.outer(sd, sd)
    resid_std = (S - sigma) / denom
    idx = np.tril_indices(p)
    sq_terms = [float(x * x) for x in resid_std[idx]]
    if mean_obs is not None and mean_imp is not None:
        m_res = (mean_obs - mean_imp) / sd
        sq_terms.extend(float(x * x) for x in m_res)
    return float(np.sqrt(np.mean(sq_terms))) if sq_terms else float("nan")


def _init_single_group_params(
    S: np.ndarray,
    free_positions: List[Tuple[int, int]],
    fixed_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用样本方差与协方差比值构造稳健的单一组初始值。"""
    p, m = fixed_mask.shape
    diag_S = np.maximum(np.diag(S), 1e-3)
    # 找到每个因子的锚点题项
    anchor_idx = [int(np.argmax(fixed_mask[:, f])) for f in range(m)]
    free_init = []
    for i_idx, f_idx in free_positions:
        a = anchor_idx[f_idx]
        ratio = S[i_idx, a] / max(diag_S[a] * 0.6, 1e-3)
        free_init.append(float(np.clip(ratio, 0.2, 2.5)))
    lam_init = np.asarray(free_init, dtype=float)

    phi_init = np.eye(m, dtype=float)
    for f1 in range(m):
        a1 = anchor_idx[f1]
        phi_init[f1, f1] = max(0.5 * diag_S[a1], 0.05)
        for f2 in range(f1):
            a2 = anchor_idx[f2]
            cov12 = S[a1, a2]
            max_c = 0.85 * np.sqrt(phi_init[f1, f1] * phi_init[f2, f2])
            phi_init[f1, f2] = phi_init[f2, f1] = float(np.clip(cov12, -max_c, max_c))

    phi_vec = _pack_phi(phi_init)
    theta_vec = np.log(np.maximum(0.4 * diag_S, 1e-3))
    return lam_init, phi_vec, theta_vec


def _fit_single_group_ml(
    S: np.ndarray,
    n_g: int,
    free_positions: List[Tuple[int, int]],
    fixed_mask: np.ndarray,
    *,
    diagnostics: Optional[List[Dict]] = None,
    stage: str = "configural",
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """拟合单组精确 ML CFA，返回 (chi2_g, lam_free, phi_vec, theta_vec, sigma_hat)。"""
    p, m = fixed_mask.shape
    n_lam = len(free_positions)
    n_phi = m * (m + 1) // 2
    _, logdet_S = np.linalg.slogdet(S)

    lam0, phi0, theta0 = _init_single_group_params(S, free_positions, fixed_mask)
    x0 = np.concatenate([lam0, phi0, theta0])

    def _obj(x: np.ndarray) -> float:
        lam = _build_lambda(x[:n_lam], free_positions, fixed_mask)
        phi = _unpack_phi(x[n_lam : n_lam + n_phi], m)
        theta = np.exp(np.clip(x[n_lam + n_phi :], -9.0, 9.0))
        sigma = lam @ phi @ lam.T + np.diag(theta)
        return n_g * _ml_discrepancy_cov(sigma, S, logdet_S)

    res = _optimize_checked(_obj, x0, stage, 600, diagnostics)

    xh = res.x
    lam_h = _build_lambda(xh[:n_lam], free_positions, fixed_mask)
    phi_h = _unpack_phi(xh[n_lam : n_lam + n_phi], m)
    theta_h = np.exp(np.clip(xh[n_lam + n_phi :], -9.0, 9.0))
    sigma_h = lam_h @ phi_h @ lam_h.T + np.diag(theta_h)
    return (
        float(max(0.0, res.fun)),
        xh[:n_lam],
        xh[n_lam : n_lam + n_phi],
        xh[n_lam + n_phi :],
        sigma_h,
    )


def _fit_joint_ml(
    Ss: List[np.ndarray],
    logdets: List[float],
    means: List[np.ndarray],
    ns: List[int],
    free_positions: List[Tuple[int, int]],
    fixed_mask: np.ndarray,
    lam_init: np.ndarray,
    phi_inits: List[np.ndarray],
    theta_inits: List[np.ndarray],
    *,
    constrain_intercepts: bool,
    diagnostics: Optional[List[Dict]] = None,
) -> Tuple[
    float,
    np.ndarray,
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    Optional[List[np.ndarray]],
]:
    """拟合多组共享载荷（Metric）或共享载荷+共享截距（Scalar）的精确联合 ML 模型。"""
    G = len(Ss)
    p, m = fixed_mask.shape
    n_lam = len(free_positions)
    n_phi = m * (m + 1) // 2
    per_g = n_phi + p

    x0_parts = [lam_init]
    for g in range(G):
        x0_parts.append(phi_inits[g])
        x0_parts.append(theta_inits[g])
    x0 = np.concatenate(x0_parts)

    def _unpack_all(x: np.ndarray):
        lam = _build_lambda(x[:n_lam], free_positions, fixed_mask)
        sigmas = []
        phis = []
        thetas = []
        offset = n_lam
        for _ in range(G):
            pv = x[offset : offset + n_phi]
            tv = x[offset + n_phi : offset + per_g]
            offset += per_g
            phi = _unpack_phi(pv, m)
            theta = np.exp(np.clip(tv, -9.0, 9.0))
            sigmas.append(lam @ phi @ lam.T + np.diag(theta))
            phis.append(pv)
            thetas.append(tv)
        return lam, sigmas, phis, thetas

    def _obj(x: np.ndarray) -> float:
        lam, sigmas, _, _ = _unpack_all(x)
        total = 0.0
        for g in range(G):
            d_cov = _ml_discrepancy_cov(sigmas[g], Ss[g], logdets[g])
            if d_cov >= 1e9:
                return 1e10
            total += ns[g] * d_cov
        if constrain_intercepts:
            try:
                mean_pen, _, _ = _profile_scalar_means(lam, sigmas, means, ns)
                total += mean_pen
            except np.linalg.LinAlgError:
                return 1e10
        return float(total)

    stage = "scalar" if constrain_intercepts else "metric"
    res = _optimize_checked(_obj, x0, stage, 800, diagnostics)

    lam_h, sigmas_h, phis_h, thetas_h = _unpack_all(res.x)
    mu_list = None
    if constrain_intercepts:
        _, _, mu_list = _profile_scalar_means(lam_h, sigmas_h, means, ns)
    return float(max(0.0, res.fun)), res.x[:n_lam], phis_h, thetas_h, sigmas_h, mu_list


def _compute_mg_fit_indices(
    chi2: float,
    df: int,
    chi2_null: float,
    df_null: int,
    n_total: int,
    n_groups: int,
) -> Tuple[float, float, float]:
    """计算精确多组 CFI、TLI 与 Steiger (1998) 多组 RMSEA。"""
    num_cfi = max(0.0, chi2 - df)
    den_cfi = max(1e-12, chi2_null - df_null)
    cfi = float(np.clip(1.0 - num_cfi / den_cfi, 0.0, 1.0))

    if df > 0 and df_null > 0 and (chi2_null / df_null) > 1.0 + 1e-9:
        tli = float(
            ((chi2_null / df_null) - (chi2 / df)) / ((chi2_null / df_null) - 1.0)
        )
        tli = float(np.clip(tli, 0.0, 1.05))
    else:
        tli = cfi

    rmsea = float(
        np.sqrt((n_groups * max(0.0, chi2 - df)) / max(1.0, df * (n_total - n_groups)))
    )
    return cfi, tli, rmsea


def measurement_invariance(
    df: pd.DataFrame,
    factors: Dict[str, List[str]],
    group_col: str,
) -> InvarianceResult:
    """执行精确联合 ML 多组 CFA 测量不变性检验（Configural → Metric → Scalar）。"""
    if group_col not in df.columns:
        raise ValueError(f"分组变量「{group_col}」不在数据表中。")
    if not factors or not isinstance(factors, dict):
        raise ValueError("测量不变性需要指定因子结构（factors 字典）。")

    all_items, factor_names, free_positions, fixed_mask = _factor_layout(factors)
    missing_items = [c for c in all_items if c not in df.columns]
    if missing_items:
        raise ValueError(f"以下题项不在数据表中：{', '.join(missing_items)}")

    p = len(all_items)
    m = len(factor_names)
    if p < 3 or len(free_positions) < 1:
        raise ValueError("测量不变性至少需要 3 个题项且每个因子至少 2 道题。")

    sub = df[[group_col, *all_items]].copy()
    for c in all_items:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)

    groups = sorted(sub[group_col].unique().tolist())
    G = len(groups)
    if G < 2:
        raise ValueError(f"测量不变性至少需要 2 个组，当前「{group_col}」仅有 {G} 组。")

    n_per_group = {g: int((sub[group_col] == g).sum()) for g in groups}
    warns: List[str] = []
    if min(n_per_group.values()) < 30:
        warns.append(
            f"部分组样本量偏小（最小组 n = {min(n_per_group.values())}），多组 CFA 结果请谨慎解读。"
        )

    # 准备各组充分统计量（ML 协方差 ddof=0 + 样本均值）
    Ss: List[np.ndarray] = []
    logdets: List[float] = []
    means: List[np.ndarray] = []
    ns: List[int] = []
    for g in groups:
        X = sub[sub[group_col] == g][all_items].to_numpy(dtype=float)
        n_g = X.shape[0]
        if n_g <= p:
            raise ValueError(
                f"组「{g}」有效样本量（n={n_g}）过小，无法估计 {p} 题项协方差矩阵。"
            )
        S_g = np.cov(X, rowvar=False, ddof=0)
        # 确保正定
        eigvals = np.linalg.eigvalsh(S_g)
        if np.min(eigvals) <= 1e-10:
            S_g = S_g + np.eye(p) * 1e-6
        _, ld = np.linalg.slogdet(S_g)
        Ss.append(S_g)
        logdets.append(float(ld))
        means.append(X.mean(axis=0))
        ns.append(n_g)

    n_total = sum(ns)

    # 多组独立基线（Null Model）
    chi2_null = 0.0
    for g in range(G):
        diag_log = float(np.sum(np.log(np.maximum(np.diag(Ss[g]), 1e-12))))
        chi2_null += ns[g] * max(0.0, diag_log - logdets[g])
    df_null = G * (p * (p - 1) // 2)

    # 自由度（严格嵌套）
    n_free_loadings = len(free_positions)
    df_single = (p * (p + 1) // 2) - n_free_loadings - (m * (m + 1) // 2) - p
    if df_single <= 0:
        raise ValueError(
            f"单组 CFA 自由度不足（df={df_single}），请检查每因子题项数（单因子至少 3 题，多因子每因子至少 2 题）。"
        )
    df_cfg = G * df_single
    df_metric = df_cfg + (G - 1) * n_free_loadings
    df_scalar = df_metric + (G - 1) * n_free_loadings

    # M1: Configural（各组独立精确 ML）
    chi2_cfg = 0.0
    optimization_diagnostics: List[Dict] = []
    cfg_lams, cfg_phis, cfg_thetas, cfg_sigmas = [], [], [], []
    for g in range(G):
        c_g, l_g, p_g, t_g, sig_g = _fit_single_group_ml(
            Ss[g],
            ns[g],
            free_positions,
            fixed_mask,
            diagnostics=optimization_diagnostics,
            stage=f"configural:{g + 1}",
        )
        chi2_cfg += c_g
        cfg_lams.append(l_g)
        cfg_phis.append(p_g)
        cfg_thetas.append(t_g)
        cfg_sigmas.append(sig_g)

    cfi_cfg, tli_cfg, rmsea_cfg = _compute_mg_fit_indices(
        chi2_cfg, df_cfg, chi2_null, df_null, n_total, G
    )
    srmr_cfg = float(
        sum(ns[g] * _bentler_srmr_group(Ss[g], cfg_sigmas[g]) for g in range(G))
        / n_total
    )
    configural_pass = (cfi_cfg >= 0.90) and (rmsea_cfg <= 0.08)

    # M2: Metric（跨组共享载荷 Λ，以 Configural 均值热启动）
    lam_avg = np.mean(np.vstack(cfg_lams), axis=0)
    chi2_metric, lam_m, phis_m, thetas_m, sigmas_m, _ = _fit_joint_ml(
        Ss,
        logdets,
        means,
        ns,
        free_positions,
        fixed_mask,
        lam_avg,
        cfg_phis,
        cfg_thetas,
        constrain_intercepts=False,
        diagnostics=optimization_diagnostics,
    )
    cfi_metric, tli_metric, rmsea_metric = _compute_mg_fit_indices(
        chi2_metric, df_metric, chi2_null, df_null, n_total, G
    )
    srmr_metric = float(
        sum(ns[g] * _bentler_srmr_group(Ss[g], sigmas_m[g]) for g in range(G)) / n_total
    )

    d_chi2_m2 = max(0.0, chi2_metric - chi2_cfg)
    d_df_m2 = df_metric - df_cfg
    d_p_m2 = float(sp_stats.chi2.sf(d_chi2_m2, d_df_m2)) if d_df_m2 > 0 else 1.0
    d_cfi_metric = round(cfi_metric - cfi_cfg, 4)
    d_rmsea_metric = round(rmsea_metric - rmsea_cfg, 4)
    # Chen (2007) 方向性退化判据：ΔCFI >= -0.010 且 ΔRMSEA <= +0.015 视为测量不变性成立
    metric_pass = (
        configural_pass and (d_cfi_metric >= -0.010) and (d_rmsea_metric <= 0.015)
    )

    # M3: Scalar（跨组共享载荷 Λ 与截距 τ，解析轮廓化 τ 与 α_2..α_G，以 Metric 热启动）
    chi2_scalar, _, _, _, sigmas_s, mus_s = _fit_joint_ml(
        Ss,
        logdets,
        means,
        ns,
        free_positions,
        fixed_mask,
        lam_m,
        phis_m,
        thetas_m,
        constrain_intercepts=True,
        diagnostics=optimization_diagnostics,
    )
    cfi_scalar, tli_scalar, rmsea_scalar = _compute_mg_fit_indices(
        chi2_scalar, df_scalar, chi2_null, df_null, n_total, G
    )
    srmr_scalar = float(
        sum(
            ns[g]
            * _bentler_srmr_group(
                Ss[g], sigmas_s[g], means[g], mus_s[g] if mus_s else None
            )
            for g in range(G)
        )
        / n_total
    )

    d_chi2_m3 = max(0.0, chi2_scalar - chi2_metric)
    d_df_m3 = df_scalar - df_metric
    d_p_m3 = float(sp_stats.chi2.sf(d_chi2_m3, d_df_m3)) if d_df_m3 > 0 else 1.0
    d_cfi_scalar = round(cfi_scalar - cfi_metric, 4)
    d_rmsea_scalar = round(rmsea_scalar - rmsea_metric, 4)
    scalar_pass = metric_pass and (d_cfi_scalar >= -0.010) and (d_rmsea_scalar <= 0.015)

    comp = pd.DataFrame(
        [
            {
                "模型": "M1 形态不变性 (Configural)",
                "χ²": round(chi2_cfg, 3),
                "df": int(df_cfg),
                "CFI": round(cfi_cfg, 3),
                "TLI": round(tli_cfg, 3),
                "RMSEA": round(rmsea_cfg, 3),
                "SRMR": round(srmr_cfg, 3),
                "Δχ²": "-",
                "Δdf": "-",
                "Δp": "-",
                "ΔCFI": "-",
                "ΔRMSEA": "-",
                "判读": "✅ 通过" if configural_pass else "⚠ 未达标",
            },
            {
                "模型": "M2 弱不变性 (Metric)",
                "χ²": round(chi2_metric, 3),
                "df": int(df_metric),
                "CFI": round(cfi_metric, 3),
                "TLI": round(tli_metric, 3),
                "RMSEA": round(rmsea_metric, 3),
                "SRMR": round(srmr_metric, 3),
                "Δχ²": round(d_chi2_m2, 3),
                "Δdf": int(d_df_m2),
                "Δp": round(d_p_m2, 4),
                "ΔCFI": f"{d_cfi_metric:+.3f}",
                "ΔRMSEA": f"{d_rmsea_metric:+.3f}",
                "判读": "✅ 通过" if metric_pass else "⚠ 未通过",
            },
            {
                "模型": "M3 强不变性 (Scalar)",
                "χ²": round(chi2_scalar, 3),
                "df": int(df_scalar),
                "CFI": round(cfi_scalar, 3),
                "TLI": round(tli_scalar, 3),
                "RMSEA": round(rmsea_scalar, 3),
                "SRMR": round(srmr_scalar, 3),
                "Δχ²": round(d_chi2_m3, 3),
                "Δdf": int(d_df_m3),
                "Δp": round(d_p_m3, 4),
                "ΔCFI": f"{d_cfi_scalar:+.3f}",
                "ΔRMSEA": f"{d_rmsea_scalar:+.3f}",
                "判读": "✅ 通过" if scalar_pass else "⚠ 未通过",
            },
        ]
    )

    highest = (
        "强不变性 (Scalar)"
        if scalar_pass
        else (
            "弱不变性 (Metric)"
            if metric_pass
            else ("形态不变性 (Configural)" if configural_pass else "未通过")
        )
    )
    apa_text = (
        f"跨「{group_col}」（{G} 组，N = {n_total}）多组 CFA 测量不变性检验（精确 ML 联合估计）达到「{highest}」水平"
        f"（M1→M2: Δχ²({d_df_m2}) = {d_chi2_m2:.3f}, Δp = {d_p_m2:.4f}, ΔCFI = {d_cfi_metric:+.3f}, ΔRMSEA = {d_rmsea_metric:+.3f}；"
        f"M2→M3: Δχ²({d_df_m3}) = {d_chi2_m3:.3f}, Δp = {d_p_m3:.4f}, ΔCFI = {d_cfi_scalar:+.3f}, ΔRMSEA = {d_rmsea_scalar:+.3f}；"
        "按 Chen, 2007 准则 |ΔCFI| ≤ .010 且 |ΔRMSEA| ≤ .015）。"
        + (
            "满足跨组潜变量均值比较前提。"
            if scalar_pass
            else "建议谨慎进行跨组均值直接比较。"
        )
    )

    return InvarianceResult(
        group_col=group_col,
        groups=groups,
        n_per_group=n_per_group,
        comparison_table=comp,
        configural_pass=configural_pass,
        metric_pass=metric_pass,
        scalar_pass=scalar_pass,
        highest_level=highest,
        apa_text_zh=apa_text,
        warnings=warns,
        converged=True,
        optimization_diagnostics=optimization_diagnostics,
    )
