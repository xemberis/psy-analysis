"""实验心理学专用管线：反应时（RT）试次清洗与汇总 + 信号检测论（SDT）。

参考文献：
- Ratcliff, R. (1993). Methods for dealing with reaction time outliers. Psychological Bulletin.
- Hautus, M. J. (1995). Corrections for extreme proportions and their biasing effects on estimated values of d'. Behavior Research Methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class RTCleaningResult:
    """反应时（RT）试次清洗与被试级汇总结果。"""
    clean_trials: pd.DataFrame
    subject_summary: pd.DataFrame
    exclusion_funnel: pd.DataFrame
    total_trials: int = 0
    retained_trials: int = 0
    retained_pct: float = 100.0
    apa_text_zh: str = ""


def clean_rt_trials(
    df: pd.DataFrame,
    subject_col: str,
    rt_col: str,
    acc_col: Optional[str] = None,
    condition_cols: Optional[List[str]] = None,
    *,
    min_rt: float = 150.0,
    max_rt: float = 3000.0,
    trim_method: str = "sd",
    trim_threshold: float = 2.5,
) -> RTCleaningResult:
    """按实验心理学标准流程清洗 RT 试次并汇总到被试×条件级。

    步骤：
    1. 剔除缺失 RT 试次；
    2. 如提供 acc_col，计算原始正确率后剔除错误试次（acc != 1）；
    3. 剔除超出 [min_rt, max_rt] 生理/超时阈值的试次；
    4. 按被试×条件单元剔除超出 ±trim_threshold × SD 或 MAD 的极端值；
    5. 汇总每被试×条件的 Mean RT、Median RT、保留试次数与正确率。
    """
    if subject_col not in df.columns or rt_col not in df.columns:
        raise ValueError("请确认 subject_col 和 rt_col 均存在于数据表中。")

    cond_cols = [c for c in (condition_cols or []) if c in df.columns and c not in (subject_col, rt_col, acc_col)]
    group_keys = [subject_col] + cond_cols

    work = df.copy()
    work[rt_col] = pd.to_numeric(work[rt_col], errors="coerce")
    n_total = len(work)
    funnel = [{"步骤": "原始试次", "剔除试次数": 0, "剩余试次数": n_total, "剔除比例(%)": 0.0}]

    # Step 1: 缺失 RT
    missing_mask = work[rt_col].isna()
    n_miss = int(missing_mask.sum())
    work = work.loc[~missing_mask].copy()
    funnel.append({
        "步骤": "剔除缺失 RT",
        "剔除试次数": n_miss,
        "剩余试次数": len(work),
        "剔除比例(%)": round(n_miss / max(1, n_total) * 100, 2),
    })

    # 先计算原始正确率（按被试×条件）
    acc_summary = None
    if acc_col and acc_col in work.columns:
        work[acc_col] = pd.to_numeric(work[acc_col], errors="coerce")
        acc_summary = work.groupby(group_keys, dropna=False)[acc_col].mean().rename("正确率").reset_index()
        err_mask = work[acc_col] != 1
        n_err = int(err_mask.sum())
        work = work.loc[~err_mask].copy()
        funnel.append({
            "步骤": "剔除错误试次",
            "剔除试次数": n_err,
            "剩余试次数": len(work),
            "剔除比例(%)": round(n_err / max(1, n_total) * 100, 2),
        })
    else:
        n_err = 0

    # Step 3: 绝对边界 [min_rt, max_rt]
    bound_mask = (work[rt_col] < min_rt) | (work[rt_col] > max_rt)
    n_bound = int(bound_mask.sum())
    work = work.loc[~bound_mask].copy()
    funnel.append({
        "步骤": f"剔除越界 RT (<{min_rt:g} 或 >{max_rt:g})",
        "剔除试次数": n_bound,
        "剩余试次数": len(work),
        "剔除比例(%)": round(n_bound / max(1, n_total) * 100, 2),
    })

    # Step 4: 按被试×条件做 SD 或 MAD 截尾
    method = (trim_method or "sd").lower().strip()
    if method in ("sd", "mad") and not work.empty:
        keep_flags = np.ones(len(work), dtype=bool)
        for _, grp in work.groupby(group_keys, dropna=False):
            vals = grp[rt_col].to_numpy(dtype=float)
            if len(vals) < 3:
                continue
            if method == "sd":
                center = float(np.mean(vals))
                spread = float(np.std(vals, ddof=1))
            else:
                center = float(np.median(vals))
                spread = float(1.4826 * np.median(np.abs(vals - center)))
            if spread > 0:
                bad = np.abs(vals - center) > (trim_threshold * spread)
                if np.any(bad):
                    pos = work.index.get_indexer(grp.index)
                    keep_flags[pos[bad]] = False
        n_trim = int((~keep_flags).sum())
        work = work.loc[keep_flags].copy()
    else:
        n_trim = 0

    funnel.append({
        "步骤": f"剔除个体×条件极端值 (±{trim_threshold:g} {method.upper()})",
        "剔除试次数": n_trim,
        "剩余试次数": len(work),
        "剔除比例(%)": round(n_trim / max(1, n_total) * 100, 2),
    })

    # Step 5: 被试×条件级汇总
    if not work.empty:
        summary = (
            work.groupby(group_keys, dropna=False)[rt_col]
            .agg(有效试次数="count", Mean_RT="mean", Median_RT="median", SD_RT="std")
            .reset_index()
        )
        summary["Mean_RT"] = summary["Mean_RT"].round(2)
        summary["Median_RT"] = summary["Median_RT"].round(2)
        summary["SD_RT"] = summary["SD_RT"].round(2)
        if acc_summary is not None:
            summary = summary.merge(acc_summary, on=group_keys, how="left")
            summary["正确率"] = summary["正确率"].round(4)
    else:
        summary = pd.DataFrame(columns=group_keys + ["有效试次数", "Mean_RT", "Median_RT", "SD_RT"])

    n_ret = len(work)
    ret_pct = round(n_ret / max(1, n_total) * 100, 2)
    err_pct = round(n_err / max(1, n_total) * 100, 2)
    bound_pct = round(n_bound / max(1, n_total) * 100, 2)
    trim_pct = round(n_trim / max(1, n_total) * 100, 2)

    apa_text = (
        f"反应时数据清洗共纳入原始试次 {n_total} 条："
        + (f"首先剔除错误试次 {n_err} 条（{err_pct:.2f}%），" if acc_col else "")
        + f"随后剔除反应时低于 {min_rt:g} ms 或高于 {max_rt:g} ms 的试次 {n_bound} 条（{bound_pct:.2f}%），"
        + f"最后按被试×条件单元剔除超出均值 ±{trim_threshold:g} {method.upper()} 的极端值 {n_trim} 条（{trim_pct:.2f}%），"
        + f"最终保留有效试次 {n_ret} 条（保留率 {ret_pct:.2f}%）。"
    )

    return RTCleaningResult(
        clean_trials=work.reset_index(drop=True),
        subject_summary=summary,
        exclusion_funnel=pd.DataFrame(funnel),
        total_trials=n_total,
        retained_trials=n_ret,
        retained_pct=ret_pct,
        apa_text_zh=apa_text,
    )


@dataclass
class SDTResult:
    """信号检测论（Signal Detection Theory）核心指标。"""
    hit_rate: float
    fa_rate: float
    d_prime: float
    criterion_c: float
    beta: float
    a_prime: float
    correction: str = "loglinear"


def compute_sdt(
    hits: float,
    misses: float,
    false_alarms: float,
    correct_rejections: float,
    *,
    correction: str = "loglinear",
) -> SDTResult:
    """计算信号检测论指标 d'、反应偏向 c、似然比 β 与非参数 A'。

    默认采用 Hautus (1995) log-linear 校正（每个单元格 +0.5，信号/噪音总数各 +1），
    避免击中率/虚报率为 0 或 1 时 z 分数发散。
    """
    h, m, fa, cr = float(hits), float(misses), float(false_alarms), float(correct_rejections)
    if min(h, m, fa, cr) < 0:
        raise ValueError("SDT 频次不能为负数。")
    n_sig = h + m
    n_noise = fa + cr
    if n_sig <= 0 or n_noise <= 0:
        raise ValueError("信号试次总数与噪音试次总数均必须大于 0。")

    corr = (correction or "loglinear").lower().strip()
    if corr == "loglinear":
        hr = (h + 0.5) / (n_sig + 1.0)
        far = (fa + 0.5) / (n_noise + 1.0)
    else:
        hr = float(np.clip(h / n_sig, 0.5 / n_sig, 1.0 - 0.5 / n_sig))
        far = float(np.clip(fa / n_noise, 0.5 / n_noise, 1.0 - 0.5 / n_noise))

    z_h = float(stats.norm.ppf(hr))
    z_fa = float(stats.norm.ppf(far))
    d_prime = z_h - z_fa
    c_val = -0.5 * (z_h + z_fa)
    beta = float(np.exp(-0.5 * (z_h ** 2 - z_fa ** 2)))

    # Stanislaw & Todorov (1999) 非参数敏感度 A'
    if hr >= far:
        a_prime = 0.5 + ((hr - far) * (1.0 + hr - far)) / max(1e-12, 4.0 * hr * (1.0 - far))
    else:
        a_prime = 0.5 - ((far - hr) * (1.0 + far - hr)) / max(1e-12, 4.0 * far * (1.0 - hr))

    return SDTResult(
        hit_rate=round(hr, 4),
        fa_rate=round(far, 4),
        d_prime=round(d_prime, 4),
        criterion_c=round(c_val, 4),
        beta=round(beta, 4),
        a_prime=round(float(a_prime), 4),
        correction=corr,
    )


def compute_sdt_dataframe(
    df: pd.DataFrame,
    hits_col: str,
    misses_col: str,
    fa_col: str,
    cr_col: str,
    *,
    subject_col: Optional[str] = None,
    correction: str = "loglinear",
) -> pd.DataFrame:
    """批量对数据表中每位被试/条件行计算 SDT 指标。"""
    rows = []
    for idx, row in df.iterrows():
        res = compute_sdt(row[hits_col], row[misses_col], row[fa_col], row[cr_col], correction=correction)
        rec = {
            "Hit Rate": res.hit_rate,
            "FA Rate": res.fa_rate,
            "d'": res.d_prime,
            "c": res.criterion_c,
            "β": res.beta,
            "A'": res.a_prime,
        }
        if subject_col and subject_col in df.columns:
            rec = {subject_col: row[subject_col], **rec}
        rows.append(rec)
    return pd.DataFrame(rows)
