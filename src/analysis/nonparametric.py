"""非参数检验：Mann-Whitney U / Wilcoxon符号秩 / Kruskal-Wallis H / Friedman"""
from decimal import Decimal, localcontext
from itertools import combinations
from math import comb
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass, replace
from typing import Optional, List

from .group_sample import finite_measurement, grouped_sample
from .oneway_math import ordered_group_positions

_MAX_MANN_WHITNEY_PERMUTATIONS = 10_000


@dataclass
class NonParamResult:
    test_type: str  # "mann_whitney", "wilcoxon", "kruskal_wallis", "friedman"
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    effect_size_ci: Optional[str] = None  # 效应量置信区间
    group_stats: Optional[pd.DataFrame] = None
    post_hoc: Optional[pd.DataFrame] = None
    warning: str = ""
    calculation: dict | None = None
    group_order: list | None = None
    p_method: str = ""

    def full_precision(self):
        """Keep legacy rounded fields while exposing the actual inference to the desk."""
        return replace(self, **self.calculation) if self.calculation else self

    @property
    def dunn_p_column(self) -> Optional[str]:
        """实际用于推断的 Dunn 列，优先选择校正结果。"""
        if self.post_hoc is None or self.post_hoc.empty:
            return None
        return next((c for c in self.post_hoc if c.startswith("p (") and c != "p (未校正)"),
                    "p (未校正)")


class NonParamInputError(ValueError):
    """可直接向用户展示的非参数检验输入错误。"""


def _validate_test(statistic, p_value):
    if not np.isfinite(statistic) or not np.isfinite(p_value) or not 0 <= p_value <= 1:
        raise NonParamInputError("无法计算有效的检验统计量或 p 值，请核对样本量与数据变异。")


def _reported_p(p):
    # 保留既有四位小数接口，但不能把小概率写成零或把显著性翻转。
    rounded = round(float(p), 4)
    return float(p) if rounded in (0, 0.05, 1) else rounded


def _measurement_summary(columns, values):
    return pd.DataFrame([{
        "测量": name, "N": len(series), "中位数": round(series.median(), 2),
        "IQR": f"{round(series.quantile(.25), 2)}-{round(series.quantile(.75), 2)}",
    } for name, series in zip(columns, values)])


def _mann_whitney_permutation_p(ranks: np.ndarray, n1: int, n2: int, n_allocations: int) -> float:
    # Sum of midranks differs from U by a constant. Enumerate the smaller group;
    # identical ranks still represent distinct observations and allocations.
    observed = float(ranks[:n1].sum() if n1 <= n2 else ranks[n1:].sum())
    lower = upper = 0
    for allocated in combinations(ranks.tolist(), min(n1, n2)):
        rank_sum = sum(allocated)
        lower += rank_sum <= observed
        upper += rank_sum >= observed
    return min(1.0, 2 * min(lower, upper) / n_allocations)


def mann_whitney(df: pd.DataFrame, dv: str, iv: str,
                 exact: Optional[bool] = None) -> NonParamResult:
    """
    Mann-Whitney U 检验（两组独立样本的非参数比较）。
    效应量 r = |Z| / sqrt(N)，仅报告点估计。

    参数：
        exact: None=自动（至少一组 n<10 时尝试精确检验），
               True=优先精确检验，False=渐近近似。
               有同秩值时在计算上限内用精确置换，超出上限改用同秩校正的渐近近似。
    """
    clean, groups, _ = grouped_sample(df, dv, iv)
    if len(groups) != 2:
        raise NonParamInputError(f"Mann-Whitney U 检验需要恰好2个有效分组，但有{len(groups)}个。")

    g1, g2 = (clean.loc[clean[iv] == name, dv] for name in groups)
    n1, n2 = len(g1), len(g2)
    N = n1 + n2
    if clean[dv].nunique() < 2:
        raise NonParamInputError("Mann-Whitney U 检验的观测值全部相同，无法比较秩。")

    ranks = stats.rankdata(np.concatenate([g1, g2]))
    has_ties = np.unique(ranks).size < N
    try_exact = min(n1, n2) < 10 if exact is None else exact
    warning = ""
    p_method = "asymptotic"
    if try_exact and not has_ties:
        p_method = "exact"
        u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided", method="exact")
        warning = f"✅ 使用精确Mann-Whitney U检验（各组n={n1},{n2}）。"
    else:
        u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided", method="asymptotic")
        n_allocations = comb(N, min(n1, n2)) if try_exact and has_ties else None
        if n_allocations is not None:
            if n_allocations <= _MAX_MANN_WHITNEY_PERMUTATIONS:
                p_method = "permutation"
                p_val = _mann_whitney_permutation_p(ranks, n1, n2, n_allocations)
                warning = f"✅ 有同秩值，p 值采用精确置换检验（{n_allocations} 种标签分配）。"
            else:
                warning = "⚠ 有同秩值且精确置换超过计算上限，p 值采用同秩校正的渐近近似。"
        elif min(n1, n2) < 10:
            warning = f"⚠ 样本量较小（各组n={n1},{n2}），p值基于渐近正态近似可能不准确。"

    _validate_test(u_stat, p_val)
    # 按 U 的同秩校正方差标准化，避免从离散的精确 p 反推 Z。
    variance_u = n1 * n2 / N * np.var(ranks, ddof=1)
    z = abs(u_stat - n1 * n2 / 2) / np.sqrt(variance_u)
    r = z / np.sqrt(N)
    group_stats = pd.DataFrame({
        "组别": [str(groups[0]), str(groups[1])],
        "N": [n1, n2],
        "中位数": [round(g1.median(), 2), round(g2.median(), 2)],
        "IQR": [
            f"{round(g1.quantile(0.25), 2)}-{round(g1.quantile(0.75), 2)}",
            f"{round(g2.quantile(0.25), 2)}-{round(g2.quantile(0.75), 2)}",
        ],
        "平均秩": [round(ranks[:n1].mean(), 2), round(ranks[n1:].mean(), 2)],
    })

    return NonParamResult(
        test_type="mann_whitney",
        statistic=round(float(u_stat), 3),
        p_value=_reported_p(p_val),
        effect_size=round(float(r), 3),
        effect_size_name="r (|Z|/√N)",
        group_stats=group_stats,
        warning=warning,
        group_order=ordered_group_positions(clean[iv], list(groups)),
        p_method=p_method,
        calculation={"statistic": float(u_stat), "p_value": float(p_val), "effect_size": float(r)},
    )


def _signed_rank_exact_p(ranks, observed):
    """按符号翻转计数。平均秩乘二后是整数，同秩的个体分别计入。"""
    weights = (2 * ranks).astype(int)
    counts = np.zeros(int(weights.sum()) + 1, dtype=np.int64)
    counts[0] = 1
    for weight in weights:
        counts[weight:] += counts[:-weight]
    return min(1.0, 2 * int(counts[:int(2 * observed) + 1].sum()) / (1 << len(ranks)))


def wilcoxon_signed_rank(df: pd.DataFrame, col1: str, col2: str,
                         exact: Optional[bool] = None) -> NonParamResult:
    """Wilcoxon 符号秩检验（配对样本的非参数比较）。

    参数：
        exact: None=自动（n<10时尝试精确检验）,
               True=优先精确检验（非零差不超过50对）,
               False=强制渐近近似
    """
    if col1 == col2:
        raise NonParamInputError("Wilcoxon 检验需要两个不同的测量变量。")
    numeric = df[[col1, col2]].apply(finite_measurement)
    keep = numeric.notna().all(axis=1)
    if not keep.any():
        raise NonParamInputError("Wilcoxon 检验没有有效的完整配对。")
    pairs = numeric.loc[keep]
    x, y = pairs[col1], pairs[col2]
    # 从原始记录的十进制表示求差。直接相减会拆散 .4-.3 和 .3-.2 的同秩，
    # 固定小数位或容差合并又会吞掉真实的近邻差异。
    def recorded(value):
        if isinstance(value, (bool, np.bool_)):
            return Decimal(int(value))
        return Decimal(str(value))

    with localcontext() as context:
        # 双精度有限数最大整数位与最小小数位合计不超过 633 位。
        context.prec = 650
        differences = [recorded(a) - recorded(b)
                       for a, b in zip(df.loc[keep, col1].array, df.loc[keep, col2].array)]
    diff = pd.Series([float(d) for d in differences], index=x.index)
    if not np.isfinite(diff).all():
        raise NonParamInputError("配对差值超出可计算范围，请调整测量单位。")
    nonzero = [d for d in differences if d]
    n = len(nonzero)
    if not n:
        raise NonParamInputError("Wilcoxon 完整配对的差值全部为零，无法进行符号秩检验。")

    ranks = np.asarray(stats.rankdata([d.copy_abs() for d in nonzero]), dtype=float)
    positive = np.array([d > 0 for d in nonzero])
    r_plus = ranks[positive].sum()
    r_total = ranks.sum()
    r = 2 * r_plus / r_total - 1
    w_stat = min(r_plus, r_total - r_plus)
    warning = f"完整配对 {len(pairs)} 对，排除零差 {len(pairs) - n} 对，检验有效 n={n}。"
    use_exact = n < 10 if exact is None else exact
    # 限制计数表大小，且所有翻号方案总数 2**n 必须在 int64 范围内。
    if use_exact and n <= 50:
        p_val = _signed_rank_exact_p(ranks, w_stat)
        warning += "使用精确符号翻转检验。"
    else:
        # 传入带符号的平均秩，避免转回浮点差值时合并相邻秩。
        _, p_val = stats.wilcoxon(np.where(positive, ranks, -ranks), method="approx")
        if use_exact:
            warning += "超过精确计算上限。"
        warning += "使用渐近正态近似。"
        if n < 10:
            warning += "样本量较小，p 值可能不准确。"
    _validate_test(w_stat, p_val)

    group_stats = _measurement_summary([col1, col2, "差值"], [x, y, diff])
    group_stats["检验有效N"] = n

    return NonParamResult(
        test_type="wilcoxon",
        statistic=round(float(w_stat), 3),
        p_value=_reported_p(p_val),
        effect_size=round(float(r), 3),
        effect_size_name="匹配对秩双列相关",
        calculation={"statistic": float(w_stat), "p_value": float(p_val), "effect_size": float(r)},
        p_method="sign_flip" if use_exact and n <= 50 else "asymptotic",
        group_stats=group_stats,
        warning=warning,
    )


def kruskal_wallis(
    df: pd.DataFrame,
    dv: str,
    iv: str,
    mc_method: str = "holm",
) -> NonParamResult:
    """
    Kruskal-Wallis H 检验（多组独立样本的非参数比较）+ Dunn 事后检验。

    参数：
        mc_method: 多重比较校正方法
                   "holm" — Holm-Bonferroni 校正（默认，逐步下降法）
                   "bonferroni" — 传统 Bonferroni 校正
                   "fdr" — Benjamini-Hochberg FDR 校正
                   "none" — 不校正
    """
    groups = []
    group_names = []
    keys = []
    clean, _, _ = grouped_sample(df, dv, iv)
    for name, group in clean.groupby(iv, observed=True):
        groups.append(group[dv].to_numpy())
        group_names.append(str(name))
        keys.append(name)

    if len(groups) < 2:
        raise NonParamInputError("Kruskal-Wallis 检验至少需要2个有效分组。")
    if clean[dv].nunique() < 2:
        raise NonParamInputError("Kruskal-Wallis 检验的观测值全部相同，无法比较秩。")
    if len(clean) == len(groups):
        raise NonParamInputError("Kruskal-Wallis 各组均仅有一个有效样本，无法估计组内变异和 η²H。")
    if mc_method not in {"holm", "bonferroni", "fdr", "none"}:
        raise NonParamInputError("未知的多重比较校正方法。")
    h_stat, p_val = stats.kruskal(*groups)
    _validate_test(h_stat, p_val)

    # 小样本警告
    min_n = min(len(g) for g in groups)
    warning = ""
    if min_n < 10:
        warning = (
            f"⚠ 部分组样本量较小（最小n={min_n}），Kruskal-Wallis H统计量基于渐近χ²近似，"
            "p值可能不够精确。建议每组至少n≥10，或考虑使用置换检验（permutation test）。"
        )

    # 效应量 η²H（暂无标准置信区间计算方法）
    N = sum(len(g) for g in groups)
    eta_sq_h = max(0.0, (h_stat - len(groups) + 1) / (N - len(groups)))
    # ε²（epsilon-squared）的置信区间暂无公认的标准计算方法；
    # 文献中常用的是 bootstrap 法，但该方法尚未在主流统计软件中标准化。
    # 使用者如需 CI，建议在分析后手动执行 bootstrap（b=5000，分位数法）。
    ci_note = "暂无置信区间（ε²/η²H的标准CI计算方法尚未确立，建议使用bootstrap法）"

    # Dunn 事后检验
    post_hoc = None
    exact_post_hoc = None
    if p_val < 0.05 and len(groups) > 2:
        exact_post_hoc = _dunn_test(groups, group_names, mc_method)
        post_hoc = exact_post_hoc.copy()
        for name in post_hoc.columns[1:]:
            post_hoc[name] = post_hoc[name].map(
                (lambda value: round(float(value), 3)) if name == "Z" else _reported_p
            )

    # 分组描述
    all_data_ranks = stats.rankdata(np.concatenate(groups))
    rows = []
    start = 0
    for i, name in enumerate(group_names):
        n_i = len(groups[i])
        rows.append({
            "组别": name,
            "N": n_i,
            "中位数": round(np.median(groups[i]), 2),
            "IQR": f"{round(np.percentile(groups[i], 25), 2)}-{round(np.percentile(groups[i], 75), 2)}",
            "平均秩": round(all_data_ranks[start:start + n_i].mean(), 2),
        })
        start += n_i

    return NonParamResult(
        test_type="kruskal_wallis",
        statistic=round(float(h_stat), 3),
        p_value=_reported_p(p_val),
        effect_size=round(float(eta_sq_h), 3),
        effect_size_name="η²H",
        effect_size_ci=ci_note,
        group_stats=pd.DataFrame(rows),
        post_hoc=post_hoc,
        warning=warning,
        group_order=ordered_group_positions(clean[iv], keys),
        p_method="chi_square",
        calculation={
            "statistic": float(h_stat), "p_value": float(p_val),
            "effect_size": float(eta_sq_h), "post_hoc": exact_post_hoc,
        },
    )


def friedman_test(df: pd.DataFrame, columns: list) -> NonParamResult:
    """Friedman 检验（重复测量的非参数比较）。

    Kendall's W 效应量的置信区间暂无标准计算方法，结果中 ci_lower/ci_upper 为 None。
    """
    if len(columns) < 3 or len(set(columns)) != len(columns):
        raise NonParamInputError("Friedman 检验至少需要3个不同的重复测量变量。")
    data = df[columns].apply(finite_measurement).dropna()
    n, k = data.shape
    if n < 3:
        raise NonParamInputError("Friedman 检验至少需要3个有效样本。")
    if data.eq(data.iloc[:, 0], axis=0).all().all():
        raise NonParamInputError("Friedman 检验中每个样本的各次测量全部相同，无法比较秩。")
    chi2, p_val = stats.friedmanchisquare(*[data[c].values for c in columns])
    _validate_test(chi2, p_val)

    # Kendall's W（一致性系数）
    W = chi2 / (n * (k - 1)) if n * (k - 1) > 0 else 0.0

    warning = ""
    if n < 10:
        warning = (
            f"⚠ 样本量较小（n={n}），Friedman检验统计量基于渐近χ²近似，"
            "p值可能不够准确。建议样本量n≥15以保证近似有效性。"
        )
    # Kendall's W 暂无标准置信区间公式
    ci_note = "暂无置信区间（Kendall's W的标准CI计算方法未知）"

    return NonParamResult(
        test_type="friedman",
        statistic=round(float(chi2), 3),
        p_value=_reported_p(p_val),
        effect_size=round(float(W), 3),
        effect_size_name="Kendall's W",
        calculation={"statistic": float(chi2), "p_value": float(p_val), "effect_size": float(W)},
        p_method="chi_square",
        group_stats=_measurement_summary(columns, [data[c] for c in columns]),
        effect_size_ci=ci_note,
        warning=warning,
    )


# ===========================================================================
# 多重比较校正
# ===========================================================================

def _apply_mc_correction(p_values: List[float], method: str, *, full=False) -> List[float]:
    """
    应用多重比较校正。

    参数：
        p_values: 原始未校正p值列表
        method: "holm" | "bonferroni" | "fdr" | "none"

    返回：校正后的p值列表（保持原始顺序）
    """
    n = len(p_values)
    if n == 0:
        return []

    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise NonParamInputError("多重比较包含无效的 p 值。")
    if method == "none":
        return p_values

    # 创建带索引的列表以便排序后恢复顺序
    indexed = [(i, p) for i, p in enumerate(p_values)]
    sorted_p = sorted(indexed, key=lambda x: x[1])
    sorted_values = [p for _, p in sorted_p]

    if method == "bonferroni":
        corrected = [min(p * n, 1.0) for p in sorted_values]
    elif method == "holm":
        # Holm-Bonferroni: 逐步下降
        corrected = [0.0] * n
        for rank, (orig_idx, p) in enumerate(sorted_p):
            adjusted = p * (n - rank)
            # 确保单调性：当前校正值不小于前一个校正值
            if rank > 0:
                adjusted = max(adjusted, corrected[rank - 1])
            corrected[rank] = min(adjusted, 1.0)
    elif method == "fdr":
        # Benjamini-Hochberg 取当前及其后各项的最小校正值。
        corrected = [1.0] * n
        upper = 1.0
        for rank in reversed(range(n)):
            upper = min(upper, sorted_values[rank] * n / (rank + 1))
            corrected[rank] = upper
    else:
        raise NonParamInputError("未知的多重比较校正方法。")

    # 恢复原始顺序
    result = [0.0] * n
    for (orig_idx, _), corrected_p in zip(sorted_p, corrected):
        result[orig_idx] = corrected_p

    return list(map(float, result)) if full else [_reported_p(p) for p in result]


def _dunn_test(
    groups: list,
    names: list,
    mc_method: str = "holm",
) -> pd.DataFrame:
    """
    Dunn 事后多重比较。

    参数：
        mc_method: "holm" (默认), "bonferroni", "fdr", "none"
    """
    all_data = np.concatenate(groups)
    ranks = stats.rankdata(all_data)
    k = len(groups)

    start = 0
    rank_sums = []
    ns = []
    for g in groups:
        n = len(g)
        rank_sums.append(ranks[start:start + n].sum())
        ns.append(n)
        start += n

    # 计算所有比较的原始p值
    rank_variance = np.var(ranks, ddof=1)  # 样本平均秩方差自动包含同秩校正
    if not np.isfinite(rank_variance) or rank_variance <= 0:
        raise NonParamInputError("Dunn 检验缺少有效的秩变异。")
    comparisons_data = []
    for (i, j) in combinations(range(k), 2):
        z_num = abs(rank_sums[i] / ns[i] - rank_sums[j] / ns[j])
        z_denom = np.sqrt(rank_variance * (1 / ns[i] + 1 / ns[j]))
        z = z_num / z_denom
        p_uncorrected = 2 * stats.norm.sf(abs(z))
        comparisons_data.append((i, j, z, p_uncorrected))

    # 提取原始p值并校正
    raw_p_values = [cd[3] for cd in comparisons_data]
    corrected_ps = _apply_mc_correction(raw_p_values, mc_method, full=True)

    method_names = {
        "holm": "p (Holm-Bonferroni)",
        "bonferroni": "p (Bonferroni)",
        "fdr": "p (FDR-BH)",
        "none": "p (未校正)",
    }
    p_label = method_names.get(mc_method, f"p ({mc_method})")

    rows = []
    for idx, (i, j, z, p_unc) in enumerate(comparisons_data):
        rows.append({
            "比较": f"{names[i]} vs {names[j]}",
            "Z": float(z),
            "p (未校正)": float(p_unc),
            p_label: float(corrected_ps[idx]),
        })

    return pd.DataFrame(rows)
