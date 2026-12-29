"""Standardize split-plot records without guessing a subject or pooling duplicate visits."""
from numbers import Real
import numpy as np
import pandas as pd


def _label_ok(x):
    if isinstance(x, str):
        return bool(x.strip())
    return not isinstance(x, Real) or bool(np.isfinite(x))


def mixed_records(data, measures, between, within=None, subject=None,
                  policy="listwise", bounds=None):
    """Filter complete participants and keep the original column names and row order."""
    measures = list(measures)
    long = within is not None
    if (long and (len(measures) != 1 or subject is None)) or (not long and len(measures) < 2):
        raise ValueError("长表需要一个测量列、组内因素和被试编号，宽表需要至少两个测量列。")
    tags = [c for c in (between, within, subject) if c is not None]
    required = measures + tags
    if (not data.columns.is_unique or len(set(required)) != len(required)
            or not set(required).issubset(data.columns) or between is None):
        raise ValueError("混合设计的测量、组别、时点和被试列应存在且各不相同。")
    frame = data.copy()
    for v in measures:
        x = pd.to_numeric(data[v], errors="coerce").astype(float)
        frame[v] = x.where(np.isfinite(x))
    ok = np.ones(len(data), dtype=bool)
    for v in tags:
        ok &= (frame[v].notna() & frame[v].astype(object).map(_label_ok, na_action="ignore").fillna(False)).to_numpy(dtype=bool)
    frame = frame.loc[ok].copy()
    groups = frame[between].nunique()
    n_times = frame[within].nunique() if long else len(measures)
    if groups < 2 or n_times < 2:
        raise ValueError("组间与组内因素都至少需要两个水平。")
    if long:
        if frame.duplicated([subject, within]).any():
            raise ValueError("同一被试同一时点存在重复记录，请先核对。")
        if frame.groupby(subject, observed=True, sort=False)[between].nunique().gt(1).any():
            raise ValueError("同一被试被分配到不同组别，请使用全局唯一的被试编号。")
    elif subject is not None and frame[subject].duplicated().any():
        raise ValueError("宽表中同一被试应只出现一行。")

    imputed, outside, removed = {}, {}, []
    # CSV discards dtypes. Remember positions and counts only, never identifiers.
    extra = []
    numeric = data.select_dtypes(include="number").columns
    if policy == "listwise":
        for col in numeric:
            if col not in required and frame[col].isna().any():
                extra.append([int(data.columns.get_loc(col)) + 1, int(data[col].isna().sum())])
        frame = frame.dropna(subset=frame.select_dtypes(include="number").columns)
    elif policy == "drop_column":
        removed = [c for c in frame.select_dtypes(include="number") if frame[c].isna().mean()>.5]
        if set(removed) & set(required):
            raise ValueError("缺失超过一半，删除列后无法保留完整混合设计。")
        frame = frame.drop(columns=removed)
    elif policy == "mean_imputation":
        for v in measures:
            y = frame[v]
            if v in (bounds or {}):
                low, high = map(float, bounds[v])
                if not np.isfinite([low, high]).all() or low > high:
                    raise ValueError("测量范围无效。")
                mask = y.notna() & ~y.between(low, high)
                if mask.any():
                    outside[v] = int(mask.sum())
                    y = y.mask(mask)
            mean = y.groupby(frame[within], observed=True, sort=False).transform("mean") if long else y.mean()
            frame[v] = y.fillna(mean)
            count = int((y.isna() & frame[v].notna()).sum())
            if count:
                imputed[v] = count
    elif policy != "pairwise":
        raise ValueError("不支持的缺失处理方式。")
    frame = frame.dropna(subset=measures)
    if long:
        frame = frame.loc[frame.groupby(subject, observed=True, sort=False)[within].transform("size") == n_times]
    if frame[between].nunique() != groups:
        raise ValueError("排除不完整记录后有组别丢失，无法按原设计分析。")
    n = frame[subject].nunique() if long else len(frame)
    if n <= groups:
        raise ValueError("被试数不足，无法估计组内残差。")
    def ranks(col):
        levels = list(map(str, frame[col].unique()))
        return sorted(range(1, len(levels)+1), key=lambda i: levels[i-1])

    people = frame.loc[~frame[subject].duplicated()] if long else frame
    codes, labels = pd.factorize(people[between], sort=False)
    sample = dict(extra=extra, width=len(data.columns), numeric=[v in numeric for v in tags],
                  groups=ranks(between), waves=ranks(within) if long else None,
                  sizes=np.bincount(codes, minlength=len(labels)).tolist())
    return frame, dict(strategy=policy, original_n=len(data), n_after=len(frame), n_subjects=n,
                       mixed_sample=sample,
                       rows_removed=len(data)-len(frame), original_n_cols=len(data.columns),
                       cols_removed=len(removed), removed_col_names=removed,
                       n_missing_group=int((~ok).sum()), imputed_cols=list(imputed),
                       imputed_cells=imputed, oob_intercepted=outside)


def subject_matrix(frame, measures, between, within=None, subject=None):
    """One row per complete participant. Use encounter order for labels and comparisons."""
    if within is None:
        x = frame[list(measures)].to_numpy(dtype=float)
        group, labels = pd.factorize(frame[between], sort=False)
        times = list(measures)
    else:
        ids, people = pd.factorize(frame[subject], sort=False)
        columns, times = pd.factorize(frame[within], sort=False)
        x = np.full((len(people), len(times)), np.nan)
        x[ids, columns] = frame[measures[0]].to_numpy(dtype=float)
        group, labels = pd.factorize(frame.loc[~frame[subject].duplicated(), between], sort=False)
    return x, np.asarray(group, dtype=int), list(labels), list(times)
