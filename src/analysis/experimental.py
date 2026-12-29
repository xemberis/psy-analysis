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

from .signal_measures import MAX_TRIALS, signal_values, trial_count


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
    """按被试和所选条件清洗反应时。正确率先于剔错、绝对边界及截尾计算。"""
    from .response_times import (
        finite_times,
        numeric_setting,
        observed_key,
        trial_flags,
        trim_trials,
    )

    if condition_cols is not None and not isinstance(condition_cols, (list, tuple)):
        raise ValueError("条件列应为列名列表。")
    group_keys = [subject_col, *(condition_cols or [])]
    names = [*group_keys, rt_col] + ([acc_col] if acc_col is not None else [])
    if (not all(isinstance(name, str) and name in df for name in names)
            or len(set(names)) != len(names) or df.columns[df.columns.isin(names)].has_duplicates):
        raise ValueError("被试、反应时、正确性和条件列不能缺失或重复。")
    if set(group_keys) & {"有效试次数", "Mean_RT", "Median_RT", "SD_RT", "正确率"}:
        raise ValueError("分组列与汇总结果列同名，请先重命名。")
    min_rt = numeric_setting(min_rt, "反应时下限")
    max_rt = numeric_setting(max_rt, "反应时上限")
    if min_rt >= max_rt:
        raise ValueError("反应时上限必须大于下限。")
    method = str(trim_method).strip().lower() if trim_method is not None else "sd"
    if method != "none":
        trim_threshold = numeric_setting(trim_threshold, "截尾系数")
    work = df.copy(deep=True).reset_index(drop=True)
    n_total = len(work)
    funnel = [{"步骤": "原始试次", "剔除试次数": 0, "剩余试次数": n_total, "剔除比例(%)": 0.0}]

    def retain(mask, step):
        nonlocal work
        before = len(work)
        work = work.loc[mask.fillna(False)].copy()
        removed = before - len(work)
        funnel.append({"步骤": step, "剔除试次数": removed, "剩余试次数": len(work),
                       "剔除比例(%)": round(100 * removed / max(1, n_total), 2)})

    work[rt_col] = finite_times(work[rt_col])
    retain(work[rt_col].notna(), "剔除缺失或非有限 RT")
    retain(observed_key(work[subject_col]), "剔除缺失被试编号")
    if len(group_keys) > 1:
        retain(pd.concat([observed_key(work[c]) for c in group_keys[1:]], axis=1).all(axis=1),
               "剔除所选条件缺失的试次")
    acc_summary = None
    if acc_col is not None:
        work[acc_col] = trial_flags(work[acc_col])
        retain(work[acc_col].notna(), "剔除缺失或无效的正确性标记")
        acc_summary = (work.groupby(group_keys, observed=True, sort=False)[acc_col]
                       .mean().astype(float).rename("正确率").reset_index())
        retain(work[acc_col].eq(1), "剔除错误试次")
    retain(work[rt_col].between(min_rt, max_rt), f"剔除越界 RT (<{min_rt:g} 或 >{max_rt:g} ms)")
    mask = trim_trials(work, group_keys, rt_col, method, trim_threshold)
    if method != "none":
        criterion = "均值" if method == "sd" else "中位数"
        scale = "样本 SD" if method == "sd" else "校正 MAD"
        retain(mask, f"剔除被试×条件内超出{criterion} ±{trim_threshold:g} {scale} 的极端值")

    summary = (work.groupby(group_keys, observed=True, sort=False)[rt_col]
               .agg(有效试次数="count", Mean_RT="mean", Median_RT="median", SD_RT="std")
               .reset_index())
    for key in ("Mean_RT", "Median_RT", "SD_RT"):
        summary[key] = summary[key].round(2)
    if acc_summary is not None:
        summary = summary.merge(acc_summary, on=group_keys, how="left", validate="one_to_one")
        summary["正确率"] = summary["正确率"].round(4)
    n_ret = len(work)
    ret_pct = round(n_ret / max(1, n_total) * 100, 2)
    details = "，".join(f"{row['步骤']} {row['剔除试次数']} 条（{row['剔除比例(%)']:.2f}%）"
                      for row in funnel[1:])
    apa_text = (
        f"原始试次 {n_total} 条。{details}。"
        f"最终保留有效试次 {n_ret} 条（保留率 {ret_pct:.2f}%）。"
    )
    if method == "mad":
        apa_text += "校正 MAD 为中位绝对偏差的 1.4826 倍。"
    if method != "none":
        apa_text += "不足三次或离散程度为零的单元不截尾。"
    if acc_col is not None:
        apa_text += "正确率以分组、反应时和正确性标记均有效的试次为分母，在剔错、越界和截尾前计算。"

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
    return SDTResult(*signal_values(hits, misses, false_alarms, correct_rejections, correction))


def checked_trials(frame):
    """Validate counts before conversion, and before any row filtering."""
    if frame.empty or frame.shape[1] != 4 or not frame.columns.is_unique:
        raise ValueError("请选择四个不同的试次频数列，至少需要一条完整记录。")
    data = frame.copy()
    for name in data:
        col = frame[name]
        if col.isna().any():
            raise ValueError("信号检测频数必须为完整、非负的整数，请先核对计数口径。")
        if col.dtype.kind in "iuf":
            a = col.to_numpy(dtype=float)
            if (not np.isfinite(a).all() or np.any(a < 0)
                    or np.any(a != np.floor(a))):
                raise ValueError("信号检测频数必须为完整、非负的整数，请先核对计数口径。")
            if np.any(a > MAX_TRIALS):
                raise ValueError("频数规模过大，请核对计量单位。")
            data[name] = a.astype(np.int64)
        else:
            data[name] = col.astype(object).map(trial_count).astype(np.int64)
    # The bound is much less than 2**53. Check before the int64 reduction
    # so a large invalid dataset cannot wrap around to an admissible count.
    if data.to_numpy(dtype=float).sum() > MAX_TRIALS:
        raise ValueError("频数规模过大，请核对计量单位。")
    totals = data.sum(axis=0).to_numpy(dtype=np.int64)
    if not (totals[0] + totals[1]) or not (totals[2] + totals[3]):
        raise ValueError("信号试次总数与噪音试次总数均必须大于 0。")
    return data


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
    counts = df.loc[:, [hits_col, misses_col, fa_col, cr_col]]
    if counts.shape[1] != 4 or not counts.columns.is_unique:
        raise ValueError("请选择四个不同的试次频数列。")
    for idx, row in enumerate(counts.itertuples(index=False, name=None)):
        res = compute_sdt(*row, correction=correction)
        rec = {
            "Hit Rate": res.hit_rate,
            "FA Rate": res.fa_rate,
            "d'": res.d_prime,
            "c": res.criterion_c,
            "β": res.beta,
            "A'": res.a_prime,
        }
        if subject_col and subject_col in df.columns:
            rec = {subject_col: df[subject_col].iloc[idx], **rec}
        rows.append(rec)
    return pd.DataFrame(rows)
