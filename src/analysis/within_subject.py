"""One within-subject factor. Rows are independent sampling units."""
from numbers import Integral, Real

import numpy as np
from scipy import stats


def _row_generator(seed):
    """Local stream matching R set.seed(seed, kind="Mersenne-Twister") for paired draws."""
    state = []
    value = int(seed)
    for i in range(675):
        value = (69069 * value + 1) % (2 ** 32)
        if i >= 51:
            state.append(value)
    gen = np.random.MT19937(0)
    gen.state = {"bit_generator": "MT19937",
                 "state": {"key": np.array(state, dtype=np.uint32), "pos": 624}}
    return gen


def subject_bootstrap(x, repeats, seed, level):
    """Use a single index vector across conditions per draw and linear percentiles."""
    n, k = x.shape
    gen = _row_generator(seed)
    batch = max(1, 500000 // (n * k))
    values = np.full(repeats, np.nan)
    for start in range(0, repeats, batch):
        block = values[start:start+batch]
        ids = (gen.random_raw((len(block), n)) * n) >> 32
        sample = x[ids]
        constant = np.ptp(sample, axis=(1, 2)) == 0
        sample -= sample.mean(axis=(1, 2), keepdims=True)
        within = n * np.square(sample.mean(axis=1)).sum(axis=1)
        total = np.einsum("ijk,ijk->i", sample, sample)
        np.divide(within, total, where=~constant & (total > 0), out=block)
    valid = np.clip(values[np.isfinite(values)], 0, 1)
    if valid.size < 2:
        return None, None, int(valid.size)
    lo, hi = np.quantile(valid, [(1-level)/2, (1+level)/2])
    return float(lo), float(hi), int(valid.size)


def spherical_residuals(residual, error_df):
    """Mauchly approximation with the second-order term used by R stats."""
    k = residual.shape[1]
    d = k - 1
    if d < 2:
        return None
    singular = np.linalg.svd(residual, compute_uv=False)[:d]
    if not singular.size or not np.isfinite(singular).all() or singular[0] <= 0:
        raise ValueError("No residual contrasts")
    q = (singular / singular[0])**2
    q /= q.sum()
    gg = float(np.clip(1 / (d * (q @ q)), 1/d, 1))
    denom = d * (error_df - d * gg)
    hf = (float(np.clip(((error_df + 1)*d*gg - 2) / denom, gg, 1))
          if denom > 0 else 1.0)
    df = d*(d+1)//2 - 1
    result = dict(eps_gg=gg, eps_hf=hf, df=df, W=None, chi2=None, p=None, passed=None)
    tolerance = np.finfo(float).eps * max(residual.shape) * singular[0]
    if error_df < d or singular[-1] <= tolerance:
        return result
    logw = min(0.0, float(np.log(d*q).sum()))
    rho = 1 - (2*d*d+d+2) / (6*d*error_df)
    weight = ((d+2)*(d-1)*(d-2)*(2*d**3+6*d*d+3*k+2)
              / (288*(error_df*d*rho)**2))
    chi2 = -error_df * rho * logw
    p0 = stats.chi2.sf(chi2, df)
    p = float(np.clip(p0 + weight * (stats.chi2.sf(chi2, df+4)-p0), 0, 1))
    result.update(W=float(np.exp(logw)), chi2=chi2, p=p, passed=p >= .05)
    return result


def within_test(wide, level=.95, repeats=0, seed=42):
    """Return raw F, epsilon adjustments and the selected inference at alpha .05."""
    if isinstance(level, bool) or not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("Invalid confidence level")
    if isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 0 or repeats == 1:
        raise ValueError("Invalid number of bootstrap draws")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2147483647:
        raise ValueError("Invalid bootstrap seed")
    x = np.asarray(wide, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("At least two conditions are required")
    x = x[np.isfinite(x).all(axis=1)]
    n, k = x.shape
    if n < 2:
        raise ValueError("At least two complete subjects are required")
    x = x - x[0, 0]
    grand = x.mean()
    rows = x.mean(axis=1, keepdims=True)
    cols = x.mean(axis=0, keepdims=True)
    residual = (x - rows) - (cols - grand)
    ss = float(n * np.square(cols - grand).sum())
    subjects = float(k * np.square(rows - grand).sum())
    error = float(np.square(residual).sum())
    if not np.isfinite(ss+subjects+error) or error <= (ss+subjects+error) * (8*np.finfo(float).eps)**2:
        raise ValueError("No estimable within-subject error")
    df1, df2 = k-1, (k-1)*(n-1)
    f = (ss/df1)/(error/df2)
    p = float(stats.f.sf(f, df1, df2))
    sph = spherical_residuals(residual, n-1)
    if sph:
        for suffix in ("gg", "hf"):
            eps = sph["eps_"+suffix]
            sph["p_"+suffix] = float(stats.f.sf(f, df1*eps, df2*eps))
    adjust = sph is not None and sph["passed"] is not True
    epsilon = sph["eps_gg"] if adjust else 1.0
    lo, hi, valid = subject_bootstrap(x, repeats, seed, level) if repeats else (None, None, 0)
    return dict(n=n, k=k, ss=ss, ss_subject=subjects, ss_error=error,
                df1=df1, df2=df2, f=f, p=p, eta_p=ss/(ss+error), eta_g=ss/(ss+subjects+error),
                lower=lo, upper=hi, valid=valid, sphericity=sph, adjusted=adjust,
                report_df1=df1*epsilon, report_df2=df2*epsilon,
                report_p=sph["p_gg"] if adjust else p)
