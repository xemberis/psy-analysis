"""Likelihood calculations for categorical outcomes coded consecutively from zero."""
import warnings

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2, norm


def fit_categories(x, y, family, level=.95):
    """Use centered, scaled predictors, and return estimates in the original units."""
    from statsmodels.discrete.discrete_model import Logit, MNLogit
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

    x, y = np.asarray(x, float), np.asarray(y)
    k = len(np.unique(y))
    if (x.ndim != 2 or x.shape[1] < 1 or y.shape != (len(x),)
            or not np.array_equal(np.unique(y), np.arange(k)) or not np.isfinite(x).all()
            or not 0 < level < 1 or family not in ("binary", "ordinal", "nominal")
            or k < 2 or (family == "binary") != (k == 2)):
        raise ValueError("invalid design")
    y = y.astype(int)
    n, p = x.shape
    loc, scale = x.mean(0), x.std(0)
    if n <= p + 1 or np.any(scale <= 0):
        raise ValueError("constant predictor or insufficient rows")
    z = (x - loc) / scale
    design = np.column_stack([np.ones(n), z])
    if np.linalg.matrix_rank(design) != p + 1:
        raise ValueError("dependent predictors")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        if family == "ordinal":
            model = OrderedModel(y, z, distr="logit")
            est = model.fit(method="bfgs", disp=False, maxiter=600, gtol=1e-8)
        else:
            model = (Logit if family == "binary" else MNLogit)(y, design)
            est = model.fit(disp=False, maxiter=150, tol=1e-10)
    if not est.mle_retvals.get("converged", False) or not np.isfinite(est.llf):
        raise ArithmeticError("no finite optimum")
    if family == "ordinal":
        raw = np.asarray(est.params)
        bounds = model.transform_threshold_params(raw)[1:-1]
        beta = raw[:p] / scale
        coef = np.r_[beta, bounds + loc @ beta]
        jac = np.zeros((len(raw), len(raw)))
        jac[:p, :p] = np.diag(1 / scale)
        jac[p:, :p] = loc / scale
        jac[p:, p:] = np.tril(np.ones((k-1, k-1))) * np.r_[1., np.exp(raw[p+1:])]
        df = p
    else:
        trans = np.diag(np.r_[1., 1 / scale])
        trans[0, 1:] = -loc / scale
        jac = np.kron(np.eye(k-1), trans)
        coef = jac @ np.asarray(est.params).T.ravel()
        df = (k-1) * p
    covariance = np.asarray(est.cov_params())
    if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0:
        raise ArithmeticError("singular covariance")
    se = np.sqrt(np.diag(jac @ covariance @ jac.T))
    if not np.isfinite(se).all() or not np.all(se > 0) or not np.isfinite(coef).all():
        raise ArithmeticError("unidentified parameters")
    prob = np.asarray(est.predict())
    if family == "binary":
        prob = np.column_stack([1-prob, prob])
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1):
        raise ArithmeticError("invalid probabilities")
    counts = np.bincount(y)
    null = float(xlogy(counts, counts / n).sum())
    ll = float(est.llf)
    lr = max(0., 2 * (ll - null))
    cs = -np.expm1(-lr / n)
    critical = norm.isf((1 - level) / 2)
    return dict(coef=coef, se=se, p=2 * norm.sf(np.abs(coef / se)),
                low=coef-critical*se, high=coef+critical*se, prob=prob,
                ll=ll, null=null, lr=lr, df=df, model_p=float(chi2.sf(lr, df)),
                mcf=1-ll/null, cs=float(cs), nk=float(cs / -np.expm1(2*null/n)))


def grouped_calibration(y, probability, bins=10):
    """Keep ties together and use the count of occupied bins."""
    y, prob = np.asarray(y, float), np.asarray(probability, float)
    if bins < 3 or len(y) < 5*bins or not np.isfinite(prob).all():
        return None
    cuts = np.unique(np.quantile(prob, np.linspace(0, 1, bins + 1)))
    group = np.searchsorted(cuts[1:-1], prob, side="left")
    size = np.bincount(group)
    ok = size > 0
    obs = np.bincount(group, weights=y)[ok]
    exp = np.bincount(group, weights=prob)[ok]
    complement = size[ok] - exp
    df = len(obs) - 2
    if df <= 0 or min(exp.min(), complement.min()) <= 0:
        return None
    value = float(np.sum((obs - exp)**2 * (1/exp + 1/complement)))
    return dict(chi2=value, df=df, p=float(chi2.sf(value, df)), groups=df+2)
