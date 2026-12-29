"""Agreement estimators for balanced complete rating panels."""
import numpy as np
from scipy.stats import f as f_dist, norm


def icc_interval(values, model, level):
    """Single-rating or average-rating ICC, with the corresponding F limits."""
    y = np.asarray(values, dtype=float)
    n, k = y.shape
    if model not in ("ICC1", "ICC2", "ICC3", "ICC1k", "ICC2k", "ICC3k"):
        raise ValueError("unknown ICC model")
    if n < 2 or k < 2 or not np.isfinite(y).all() or not 0 < level < 1:
        raise ValueError("invalid panel or confidence")
    # All raters must share the origin, otherwise the rater bias is erased.
    # Subtract before any sum, including on platforms with a narrow long double.
    with np.errstate(over="ignore"):
        delta = y - y[0, 0]
    if not np.isfinite(delta).all():
        delta = y / 2 - y[0, 0] / 2
    y = delta
    scale = np.max(np.abs(y))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("constant scores")
    y = y / scale
    rows = y.mean(axis=1, keepdims=True)
    cols = y.mean(axis=0, keepdims=True)
    between = k * np.var(rows, ddof=1)
    judge = n * np.var(cols, ddof=1)
    within = np.sum((y-rows)**2) / (n*(k-1))
    residual = np.sum((y-rows-cols+y.mean())**2) / ((n-1)*(k-1))
    average = model.endswith("k")
    error = within if model.startswith("ICC1") else residual
    offset = (judge - residual) / n if model.startswith("ICC2") else 0.
    if between + error <= 100 * np.finfo(float).eps**2:
        raise ValueError("no subject variation")
    def ratio(ms):
        denom = ms + offset if average else ms + (k-1)*error + k*offset
        if denom <= 0:
            raise ValueError("undefined variance ratio")
        return float((ms - error) / denom)
    point = ratio(between)
    if error <= 100 * np.finfo(float).eps**2 or between <= 100 * np.finfo(float).eps**2:
        return point, None, None
    df = n * (k - 1) if model.startswith("ICC1") else (n-1) * (k-1)
    if model.startswith("ICC2"):
        rho = (between - error) / (between + (k-1)*error + k*offset)
        a = k * rho * judge
        b = (n + (n * (k-1) - k) * rho) * residual
        d = a*a/(k-1) + b*b/df
        if d <= 0 or a + b == 0:
            return point, None, None
        df = (a + b)**2/d
    q = (1 - level) / 2
    try:
        lower = ratio(between / f_dist.isf(q, n-1, df))
        upper = ratio(between * f_dist.isf(q, df, n-1))
    except ValueError:
        return point, None, None
    if not np.isfinite([lower, upper]).all() or not lower < upper:
        return point, None, None
    return point, lower, upper


def pair_kappa(counts, weights, level):
    """Weighted Cohen kappa and multinomial delta-method interval."""
    table = np.asarray(counts, dtype=float)
    k, l = table.shape
    if k != l or k < 2 or np.min(table) < 0 or not np.isfinite(table).all() or table.sum() <= 0:
        raise ValueError("invalid rating counts")
    if weights not in (None, "linear", "quadratic") or not 0 < level < 1:
        raise ValueError("invalid weight or confidence")
    p = table / table.sum()
    left, right = p.sum(axis=1), p.sum(axis=0)
    distance = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k-1)
    loss = (distance > 0).astype(float) if weights is None else distance ** (1 if weights == "linear" else 2)
    observed = np.sum(p * loss)
    expected = left @ loss @ right
    if expected <= 0:
        raise ValueError("no expected disagreement")
    value = float(1 - observed / expected)
    de = (loss @ right)[:, None] + (left @ loss)[None, :]
    g = ((observed / expected) * de - loss) / expected
    se = float(np.sqrt(np.sum(p * (g - np.sum(p * g))**2) / table.sum()))
    if se < np.finfo(float).eps * 10 or not np.isfinite(se):
        return value, None, None
    margin = norm.isf((1-level)/2) * se
    return value, float(value - margin), float(value + margin)


def multi_kappa(codes):
    """Fleiss kappa for multiple equally weighted raters, categories coded 0..L-1."""
    y = np.asarray(codes, dtype=int)
    n, k = y.shape
    if n < 2 or k < 3 or y.min() < 0:
        raise ValueError("invalid panel")
    _, indexed = np.unique(y, return_inverse=True)
    indexed = indexed.reshape(n, k)
    freq = np.bincount(indexed.ravel()) / (n*k)
    if len(freq) < 2:
        raise ValueError("no expected disagreement")
    same = sum(np.sum(indexed[:, i] == indexed[:, j]) for i in range(k) for j in range(i))
    observed = 2 * same / (n * k * (k-1))
    expected = freq @ freq
    return float((observed - expected) / (1 - expected))
