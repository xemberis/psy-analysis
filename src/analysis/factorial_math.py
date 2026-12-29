def factorial_test(y, a, b, level, limits):
    """Type III tests on a complete two-way layout with fixed factors.

    Cell means have independent errors of variance MSE/count. Marginal
    contrasts weight levels equally, even when cell sizes differ.
    """
    from itertools import combinations
    import numpy as np
    import pandas as pd
    from scipy import stats

    if not 0 < level < 1:
        raise ValueError("置信水平必须在 0 和 1 之间。")
    def labels(values):
        def label(x):
            if pd.isna(x):
                return None
            if isinstance(x, (float, np.floating)):
                if not np.isfinite(x):
                    return None
                if float(x).is_integer():
                    return str(int(x))
            return str(x)
        return pd.array([label(x) for x in values], dtype="string")

    values = pd.to_numeric(pd.Series(y, dtype=object), errors="coerce")
    df = pd.DataFrame(dict(y=values.to_numpy(dtype=float, na_value=np.nan),
                           a=labels(a), b=labels(b)))
    df = df[np.isfinite(df.y) & df.a.str.strip().ne("") & df.b.str.strip().ne("")]
    cells = {k: v.y.to_numpy() for k, v in df.groupby(["a", "b"], sort=False)}
    aa, bb = sorted(df.a.unique()), sorted(df.b.unique())
    na, nb, n = len(aa), len(bb), len(df)
    if min(na, nb) < 2:
        raise ValueError("两个因素都需要至少两个有效水平。")
    if len(cells) != na*nb:
        raise ValueError("存在空单元格。请检查每种因素组合是否都有有效测量。")
    error_df = n - na*nb
    if error_df < 1:
        raise ValueError("残差自由度不足，至少一个组合需要重复观测。")
    # Work relative to a nearby value to preserve small differences after a shift.
    origin = float(df.y.iloc[0])
    count = np.array([[len(cells[i, j]) for j in bb] for i in aa], dtype=float)
    mean = np.array([[(cells[i, j]-origin).mean() for j in bb] for i in aa])
    error = sum(float(np.sum(((cells[i, j]-origin)-mean[u, v])**2))
                for u, i in enumerate(aa) for v, j in enumerate(bb))
    if not np.isfinite(error) or error <= 0 or all(np.ptp(x) == 0 for x in cells.values()):
        raise ValueError("组内误差为零或超出范围，无法计算 F 检验。")

    def main_ss(axis):
        m = mean.mean(axis=axis)
        w = mean.shape[axis]**2 / (1/count).sum(axis=axis)
        return float(w @ (m-np.average(m, weights=w))**2)

    # The interaction is the lack of fit of the weighted additive model.
    # Eliminate one factor analytically. Solve only on the smaller dimension.
    z, w = (mean, count) if na <= nb else (mean.T, count.T)
    total = w.sum(axis=0)
    z0 = (z*w).sum(axis=0)/total
    sub = w[:-1]
    gram = np.diag(sub.sum(axis=1)) - (sub/total) @ sub.T
    r = np.linalg.solve(gram, (sub*(z[:-1]-z0)).sum(axis=1))
    delta = z - np.r_[r, 0][:, None]
    interaction = float(np.sum(w*(delta-(delta*w).sum(axis=0)/total)**2))

    effects = []
    for name, ss, df1 in [("A", main_ss(1), na-1), ("B", main_ss(0), nb-1),
                          ("AB", interaction, (na-1)*(nb-1))]:
        f = (ss/df1)/(error/error_df)
        if not np.isfinite(f):
            raise ValueError("统计量超出计算范围。")
        p = float(stats.f.sf(f, df1, error_df))
        lo, hi = limits(f, df1, error_df, level, nobs=n)
        effects.append(dict(term=name, n=n, ss=ss, df=df1, ms=ss/df1, F=f, p=p,
                            eta=ss/(ss+error), low=lo, high=hi))
    effects.append(dict(term="error", n=n, ss=error, df=error_df, ms=error/error_df))
    pairs = []
    if effects[2]["p"] < .05:
        for j in bb:
            family = []
            for i, k in combinations(aa, 2):
                left, right = cells[i, j]-origin, cells[k, j]-origin
                if min(len(left), len(right)) < 2:
                    continue
                u = left.var(ddof=1)/len(left)
                v = right.var(ddof=1)/len(right)
                if u+v <= 0 or (np.ptp(left) == np.ptp(right) == 0):
                    continue
                diff = left.mean()-right.mean()
                t = diff/np.sqrt(u+v)
                df_t = (u+v)**2/(u*u/(len(left)-1)+v*v/(len(right)-1))
                p = float(2*stats.t.sf(abs(t), df_t))
                family.append(dict(fixed=j, first=i, second=k, diff=float(diff),
                                   t=float(t), df=float(df_t), p=p))
            previous = 0.
            for rank, row in enumerate(sorted(family, key=lambda r: r["p"])):
                previous = min(1., max(previous, row["p"]*(len(family)-rank)))
                row["holm"] = previous
            pairs.extend(family)
    return effects, pairs, list(cells.values())
