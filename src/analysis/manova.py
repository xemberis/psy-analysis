"""MANOVA / MANCOVA：多元方差分析（多个因变量的组间差异检验）"""
import logging
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from .group_sample import finite_measurement, missing_group_mask

logger = logging.getLogger(__name__)


@dataclass
class MANOVAResult:
    test_type: str  # "manova" or "mancova"
    multivariate_tests: pd.DataFrame
    univariate_tests: Optional[pd.DataFrame] = None
    descriptive: Optional[pd.DataFrame] = None
    box_m: Optional[Dict[str, float]] = None
    eta_squared: Optional[pd.DataFrame] = None
    n_obs: int = 0
    n_groups: int = 0
    dependent_vars: List[str] = field(default_factory=list)
    warning: str = ""
    covariates: List[str] = field(default_factory=list)
    confidence_level: float = .95
    group_name: str = ""
    missing_warning: str = ""


def manova(
    df: pd.DataFrame,
    dvs: List[str],
    iv: str,
    covariates: Optional[List[str]] = None,
    *, confidence: float = .95,
) -> MANOVAResult:
    """
    MANOVA（多元方差分析）/ MANCOVA（含协变量时）。

    检验多个因变量作为整体在组间是否有显著差异。
    输出四种多元检验统计量：Pillai's Trace, Wilks' Lambda,
    Hotelling's Trace, Roy's Largest Root。

    参数：
        df: 数据框
        dvs: 因变量列表（≥2 个连续变量）
        iv: 分组自变量（类别型）
        covariates: 协变量列表（可选，有则为 MANCOVA）
    """
    controls = list(covariates or [])
    if isinstance(confidence, bool) or not 0 < confidence < 1:
        raise ValueError("请核对多元检验的置信水平。")
    clean, code, labels = manova_sample(df, dvs, iv, controls)
    k, n, p = len(labels), len(clean), len(dvs)
    df_error = n - k - len(controls)
    if df_error < p:
        raise ValueError("残差自由度不足以估计各因变量的协方差。")
    error, change = _residuals(clean, code, dvs, controls)
    # E = R'R. The squared singular values after whitening are the roots of (H,E).
    _, r = np.linalg.qr(error, mode="reduced")
    roots = np.linalg.svd(np.linalg.solve(r.T, change.T).T, compute_uv=False)[:k-1]**2
    tests = _joint_statistics(roots, p, k-1, df_error)

    univariate = []
    for j, name in enumerate(dvs):
        ss = float(change[:, j] @ change[:, j])
        rss = float(error[:, j] @ error[:, j])
        f = ss / (k-1) / (rss / df_error)
        univariate.append({"因变量": name, "F": f, "假设 df": k-1, "误差 df": df_error,
                           "p": float(stats.f.sf(f, k-1, df_error)),
                           ("偏 η²" if controls else "η²"): ss / (ss + rss)})
    desc = []
    grouped = clean.groupby(iv, sort=False, observed=True)
    for dv in dvs:
        for label, group in grouped[dv]:
            desc.append({"因变量": dv, "组别": str(label), "N": len(group),
                         "M": float(group.mean()), "SD": float(group.std()) if len(group) > 1 else None})

    box = _box_m_test(clean, dvs, iv)
    notes = []
    if tests["p"].isna().any():
        notes.append("残差自由度不足以计算 Hotelling-Lawley 的 F 近似，仅报告迹统计量。")
    if box is None:
        notes.append("组内数据不足或协方差矩阵奇异，无法计算 Box's M。")
    elif box["p"] < .001:
        notes.append("Box's M 检验 p < .001，组内协方差可能不齐，请同时核对 Pillai's trace。")
    if controls:
        notes.append("描述统计与 Box's M 基于原始测量，联合及逐项检验均控制所选协变量。")
    if np.min(np.bincount(code)) < p*5:
        notes.append("部分组样本较少，请核对各组人数和估计稳定性。")
    return MANOVAResult(
        test_type="mancova" if controls else "manova",
        multivariate_tests=tests, univariate_tests=pd.DataFrame(univariate),
        descriptive=pd.DataFrame(desc), box_m=box, n_obs=n, n_groups=k,
        dependent_vars=list(dvs), warning="".join(notes), covariates=controls,
        confidence_level=float(confidence), group_name=iv,
        missing_warning=f"联合模型排除 {len(df)-n} 条无效或缺失记录，保留 {n} 条。" if len(df)>n else "",
    )


def manova_sample(df, dvs, iv, controls):
    if len(dvs) < 2:
        raise ValueError("MANOVA 至少需要 2 个因变量。")
    cols = [*dvs, iv, *controls]
    if len(set(cols)) != len(cols) or any(c not in df or not isinstance(df[c], pd.Series) for c in cols):
        raise ValueError("分析列缺失或重复，请核对因变量、组别与协变量。")
    clean = df.loc[~missing_group_mask(df[iv]), cols].copy()
    for name in [*dvs, *controls]:
        clean[name] = finite_measurement(clean[name])
    clean = clean.dropna()
    code, groups = pd.factorize(clean[iv], sort=False)
    labels = [str(g) for g in groups]
    if len(groups) < 2 or len(set(labels)) != len(labels):
        raise ValueError("请提供至少两个标签明确且不同的有效组别。")
    clean[iv] = np.asarray(labels)[code]
    return clean, code, labels


def _residuals(clean, code, dvs, controls):
    """Compare reduced and full fits without interpreting numeric group codes as a slope."""
    raw = clean[[*dvs, *controls]].to_numpy(dtype=float)
    p = len(dvs)
    centered = raw - raw[0]
    centered -= centered.mean(axis=0)
    scale = np.abs(centered).max(axis=0)
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("存在恒定列或数值范围异常，请核对因变量和协变量。")
    z = centered / scale
    counts = np.bincount(code)
    grouped = np.zeros((len(counts), z.shape[1]))
    np.add.at(grouped, code, z)
    grouped /= counts[:, None]
    within = z - grouped[code]
    tol = np.finfo(float).eps * max(z.shape) * np.linalg.norm(z, ord=2)
    error = within[:, :p]
    reduced = z[:, :p]
    if controls:
        x = within[:, p:]
        if np.linalg.matrix_rank(x, tol=tol) < len(controls):
            raise ValueError("协变量在组内完全共线，无法分离组别效应。")
        q, _ = np.linalg.qr(x, mode="reduced")
        error = error - q @ (q.T @ error)
        q0, _ = np.linalg.qr(z[:, p:], mode="reduced")
        reduced = reduced - q0 @ (q0.T @ reduced)
    if np.linalg.matrix_rank(error, tol=tol) < p:
        raise ValueError("因变量残差线性相关或完全拟合，无法计算多元检验。")
    change = reduced - error
    change[:, np.linalg.norm(change, axis=0) <= tol] = 0.
    return error, change


def _joint_statistics(roots, p, q, v):
    """Four multivariate tests from the nonnegative roots, including an exact zero effect."""
    s = min(p, q)
    if len(roots) != s or not np.isfinite(roots).all():
        raise ValueError("多元检验求解失败，请核对变量尺度和相关性。")
    rows = []

    def add(name, value, f, num, den):
        if den <= 0 or not np.isfinite([value, f, num, den]).all():
            raise ValueError("多元检验的有效自由度不足或数值溢出。")
        rows.append({"检验": name, "统计量": float(value), "F": float(f), "假设 df": int(num),
                     "误差 df": float(den), "p": float(stats.f.sf(f, num, den)),
                     "偏 η²": _partial_eta2_mv({"F Value": f, "Num DF": num, "Den DF": den})})

    num = p*q
    den = s*(v-p+s)
    trace = np.sum(roots / (1+roots))
    add("Pillai's trace", trace, den/num * trace/np.sum(1/(1+roots)), num, den)
    log_lambda = -np.log1p(roots).sum()
    t = np.sqrt((num**2-4)/(p*p+q*q-5)) if p*p+q*q > 5 else 1.
    den = (v-(p-q+1)/2)*t-(num-2)/2
    add("Wilks' lambda", np.exp(log_lambda), den/num*np.expm1(-log_lambda/t), num, den)
    hotelling = roots.sum()
    n = (v-p-1)/2
    if n > 0:
        # Same approximation as statsmodels, cancelling its division by n-1 at n=1.
        a = 2*(2*n+1)*(n-1)
        den = 4+(num+2)*a/((p+2*n)*(q+2*n)-a)
        f = den/num * hotelling * (2*n)/(den-2)
    else:
        den = s*(s*n+1)
        f = den/num/s * hotelling
    if den > 0:
        add("Hotelling-Lawley trace", hotelling, f, num, den)
    else:
        rows.append({"检验": "Hotelling-Lawley trace", "统计量": float(hotelling)})
    num = max(p,q)
    den = v-num+q
    add("Roy's greatest root", roots[0], den/num*roots[0], num, den)
    return pd.DataFrame(rows)


def _partial_eta2_mv(row) -> float:
    """从多元检验行计算近似偏 η²"""
    try:
        f_val = float(row["F Value"])
        num_df = float(row["Num DF"])
        den_df = float(row["Den DF"])
        return (f_val * num_df) / (f_val * num_df + den_df)
    except (KeyError, ZeroDivisionError):
        return 0.0


def _box_m_test(df: pd.DataFrame, dvs: List[str], iv: str) -> Optional[Dict[str, float]]:
    """
    Box's M 检验：检验各组协方差矩阵是否相等。
    使用卡方近似，样本协方差不可逆时不报告结果。
    """
    try:
        groups = df[iv].unique()
        k = len(groups)
        p = len(dvs)
        n_total = len(df)

        cov_matrices = []
        ns = []
        for g in groups:
            g_data = df[df[iv] == g][dvs].values
            if len(g_data) <= p:
                return None
            ns.append(len(g_data))
            cov_matrices.append(np.cov(g_data, rowvar=False))

        S_pooled = np.zeros((p, p))
        for i, cov in enumerate(cov_matrices):
            S_pooled += (ns[i] - 1) * cov
        S_pooled /= (n_total - k)

        M = 0.0
        for i, cov in enumerate(cov_matrices):
            ni = ns[i]
            if ni <= 1:
                continue
            sign, logdet_cov = np.linalg.slogdet(cov)
            sign_p, logdet_pool = np.linalg.slogdet(S_pooled)
            if sign <= 0 or sign_p <= 0:
                return None
            M += (ni - 1) * (logdet_pool - logdet_cov)

        c = (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (k - 1))
        c *= sum(1.0 / (ni - 1) for ni in ns) - 1.0 / (n_total - k)

        df_chi = p * (p + 1) * (k - 1) / 2
        if c >= 1 or not np.isfinite(M):
            return None
        M = max(M, 0.)
        chi2 = (1 - c) * M
        p_val = stats.chi2.sf(chi2, df_chi)

        return {
            "M": float(M),
            "chi2_approx": float(chi2),
            "df": int(df_chi),
            "p": float(p_val),
        }
    except Exception as exc:
        logger.debug("MANOVA 统计量计算失败，返回 None: %s", exc)
        return None
