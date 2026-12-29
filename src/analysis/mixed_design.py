"""Mixed-design ANOVA with one repeated factor, one grouping factor and complete subjects."""
from itertools import combinations
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy import stats

from .within_subject import _row_generator, spherical_residuals


def _mixed_sums(blocks):
    """Each group is an array of shape (draws, subjects, conditions)."""
    n = sum(b.shape[1] for b in blocks)
    k = blocks[0].shape[2]
    cells = [b.mean(axis=1) for b in blocks]
    waves = sum(cell * b.shape[1] for b, cell in zip(blocks, cells)) / n
    grand = waves.mean(axis=1, keepdims=True)
    wave_delta = waves-grand
    time = n * (wave_delta**2).sum(axis=1)
    group = interaction = subject_error = wave_error = np.zeros(len(waves))
    for block, cell in zip(blocks, cells):
        size = block.shape[1]
        center = cell.mean(axis=1, keepdims=True)
        group = group + size*k*np.square(center-grand).ravel()
        interaction = interaction + size*np.square(cell-center-wave_delta).sum(axis=1)
        differences = block-cell[:, None, :]
        offsets = differences.mean(axis=2, keepdims=True)
        subject_error = subject_error + k*np.square(offsets).sum(axis=(1, 2))
        wave_error = wave_error + np.square(differences-offsets).sum(axis=(1, 2))
    return (np.column_stack([group, time, interaction]),
            np.column_stack([subject_error, wave_error, wave_error]))


def _mixed_intervals(blocks, level, repeats, seed):
    """Resample independent participants within each group, preserving the group sizes."""
    n, k = sum(map(len, blocks)), blocks[0].shape[1]
    gen = _row_generator(seed)
    batch = max(1, 400000 // (n*k))
    eta = np.full((repeats, 3), np.nan)
    for start in range(0, repeats, batch):
        dest = eta[start:start+batch]
        raw = gen.random_raw((len(dest), n))
        left, samples = 0, []
        for b in blocks:
            right = left + len(b)
            samples.append(b[(raw[:, left:right]*len(b)) >> 32])
            left = right
        numer, err = _mixed_sums(samples)
        total = numer + err
        tol = (8*np.finfo(float).eps)**2 * (numer.sum(axis=1)+err[:,0]+err[:,1])
        np.divide(numer, total, where=total > tol[:, None], out=dest)
    result = []
    for column in eta.T:
        valid = column[np.isfinite(column)]
        limits = (np.quantile(valid, [(1-level)/2, (1+level)/2]) if len(valid) >= 2
                  else [np.nan, np.nan])
        result.append((float(limits[0]), float(limits[1]), len(valid)))
    return result


def _mixed_comparisons(blocks):
    """Within each occasion, compare independent groups. One planned Bonferroni family."""
    k = blocks[0].shape[1]
    total = k*len(blocks)*(len(blocks)-1)//2
    rows = []
    for t in range(k):
        for a, b in combinations(range(len(blocks)), 2):
            x, y = blocks[a][:, t], blocks[b][:, t]
            n, m = len(x), len(y)
            if min(n, m) < 2:
                continue
            vx, vy = x.var(ddof=1), y.var(ddof=1)
            u, v = vx/n, vy/m
            se2 = u + v
            if not np.isfinite(se2) or se2 <= 0:
                continue
            df = 1 / ((u/se2)**2/(n-1) + (v/se2)**2/(m-1))
            diff = x.mean()-y.mean()
            t_value = diff / np.sqrt(se2)
            p = float(2*stats.t.sf(abs(t_value), df))
            sd = np.sqrt(((n-1)*vx+(m-1)*vy)/(n+m-2))
            rows.append((t+1, a+1, b+1, diff, t_value, df, p, min(1., total*p), diff/sd))
    return pd.DataFrame(rows, columns=["wave", "first", "second", "diff", "t", "df", "p", "bonf", "d"])


def mixed_test(matrix, groups, level=.95, repeats=0, seed=42):
    """Type II sums of squares. Uniform condition weights and observed group sizes."""
    if isinstance(level, bool) or not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("Invalid confidence level")
    if (isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 0 or repeats == 1
            or isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2147483647):
        raise ValueError("Invalid bootstrap parameters")
    x = np.asarray(matrix, dtype=float)
    codes = np.asarray(groups)
    if (x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all() or codes.shape != (len(x),)):
        raise ValueError("Incomplete design")
    n, k = x.shape
    g = len(np.unique(codes))
    if g < 2 or n <= g or not np.array_equal(np.unique(codes), np.arange(g)):
        raise ValueError("Invalid groups")
    x = x - x[0, 0]
    blocks = [x[codes == j] for j in range(g)]
    effect, errors = _mixed_sums([block[None] for block in blocks])
    numerator, denominator = effect[0], errors[0]
    overall = numerator.sum() + denominator[0] + denominator[1]
    if not np.isfinite(overall) or min(denominator) <= overall*(8*np.finfo(float).eps)**2:
        raise ValueError("组间或组内误差无法估计，请核对被试编号和测量。")
    contrasts = np.concatenate([b-b.mean(axis=0) for b in blocks])
    contrasts -= contrasts.mean(axis=1, keepdims=True)
    sph = spherical_residuals(contrasts, n-g)
    adjust = sph is not None and sph["passed"] is not True
    gg, hf = (sph["eps_gg"], sph["eps_hf"]) if sph else (1., 1.)
    ci = (_mixed_intervals(blocks, level, repeats, seed) if repeats else [(np.nan, np.nan, 0)]*3)
    rows = []
    for j, (term, df1, df2) in enumerate((("between", g-1, n-g), ("within", k-1, (n-g)*(k-1)),
                                         ("interaction", (g-1)*(k-1), (n-g)*(k-1)))):
        f = (numerator[j]/df1) / (denominator[j]/df2)
        p = float(stats.f.sf(f, df1, df2))
        use_gg = j > 0 and adjust
        eps = gg if use_gg else 1.
        pgg = float(stats.f.sf(f, df1*gg, df2*gg)) if j else np.nan
        phf = float(stats.f.sf(f, df1*hf, df2*hf)) if j else np.nan
        lo, hi, valid = ci[j]
        rows.append(dict(term=term, n=n, g=g, k=k, ss=numerator[j], ss_error=denominator[j],
                         df1=df1, df2=df2, ms=numerator[j]/df1, f=f, p=p,
                         eta=numerator[j]/(numerator[j]+denominator[j]),
                         lower=lo, upper=hi, valid=valid, eps_gg=gg if j else np.nan,
                         eps_hf=hf if j else np.nan, p_gg=pgg, p_hf=phf,
                         W=sph["W"] if j and sph else None,
                         sphericity_p=sph["p"] if j and sph else None,
                         adjusted=int(use_gg), report_df1=eps*df1, report_df2=eps*df2,
                         report_p=pgg if use_gg else p))
    pairs = _mixed_comparisons(blocks) if rows[2]["report_p"] < .05 else pd.DataFrame()
    return pd.DataFrame(rows), pairs, sph
