"""Gaussian linear growth with fixed regressors and a joint mean/covariance fit."""
import numpy as np
from scipy.optimize import minimize


def _positive_part(A, floor=0.):
    vals, vecs = np.linalg.eigh((A+A.T)/2)
    return (vecs*np.maximum(vals, floor))@vecs.T


def _logdet(A):
    return float(2*np.log(np.diag(np.linalg.cholesky(A))).sum())


def linear_growth(Y, times, predictors=None):
    """Complete-case ML with an unrestricted latent 2x2 covariance and diagonal errors.

    Optimize the profile likelihood over covariance components only. The mean
    and predictor effects are updated by GLS at every covariance evaluation.
    The output uses original time and measurement units, with centered predictors.
    """
    Y = np.asarray(Y, dtype=float)
    times = np.asarray(times, dtype=float)
    if Y.ndim != 2 or Y.shape[1] < 3 or times.shape != (Y.shape[1],):
        raise ValueError("At least three observations per trajectory are required")
    n, k = Y.shape
    X = np.empty((n,0)) if predictors is None else np.asarray(predictors, dtype=float)
    if X.ndim != 2 or len(X) != n or n <= k+X.shape[1]:
        raise ValueError("Invalid design dimensions")
    if not all(np.isfinite(item).all() for item in (Y, times, X)) or not np.all(np.diff(times)>0):
        raise ValueError("Inputs must be finite and times strictly increasing")
    mx = X.mean(0)
    dx = X.std(0)
    if np.any(dx <= 0):
        raise ValueError("Constant predictor")
    design = np.column_stack([np.ones(n), (X-mx)/dx])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Collinear predictors")
    mt, dt = times.mean(), times.std()
    origin, unit = float(Y.mean()), float(np.sqrt(np.mean(Y.var(0))))
    if not (dt > 0 and unit > 0):
        raise ValueError("Invalid data scale")
    T = np.column_stack([np.ones(k), (times-mt)/dt])
    y = (Y-origin)/unit
    F = np.linalg.lstsq(design, y, rcond=None)[0]
    R = y - design@F
    if np.linalg.matrix_rank(R) < k:
        raise ValueError("The unrestricted covariance is singular")
    S0 = R.T@R/n
    log0 = _logdet(S0)
    W = design.T@design/n

    def evaluate(L, theta):
        H = L@L.T
        V = T@H@T.T + np.diag(theta)
        inv = np.linalg.solve(V, np.eye(k))
        A = T.T@inv@T
        invA = np.linalg.solve(A, np.eye(2))
        estimates = (F@inv@T)@invA
        diff = F - estimates@T.T
        S = S0+diff.T@W@diff
        score = inv-inv@S@inv
        score = (score+score.T)/2
        value = _logdet(V)+np.sum(S*inv)-log0-k
        return value, T.T@score@T, np.diag(score), estimates, invA, V

    def objective(params):
        L = np.array([[params[0],0.],[params[1],params[2]]])
        val, grad, err = evaluate(L, params[3:])[:3]
        d = 2*grad@L
        return val, np.r_[d[0,0],d[1,0],d[1,1],err]

    i, j = np.tril_indices(k, -1)
    z = T[:,1]
    h = np.linalg.lstsq(np.column_stack([np.ones(len(i)),z[i]+z[j],z[i]*z[j]]),
                        S0[i,j],rcond=None)[0]
    est = _positive_part(np.array([[h[0],h[1]],[h[1],h[2]]]), .005)
    best = None
    for start in (est, np.diag([.3,.1]), np.diag([.05,.05])):
        init = np.linalg.cholesky(start)
        theta0 = np.maximum(.03, np.diag(S0-T@start@T.T))
        initial = np.r_[init[0,0],init[1,0],init[1,1],theta0]
        fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                       bounds=[(0,None),(None,None),(0,None)]+[(1e-10,None)]*k,
                       options=dict(maxiter=2000,gtol=2e-9,ftol=1e-14,maxls=50))
        L = np.array([[fit.x[0],0.],[fit.x[1],fit.x[2]]])
        theta = fit.x[3:]
        val, grad, err, estimates, invA, V = evaluate(L,theta)
        H = L@L.T
        kkt = max(np.max(np.abs(_positive_part(H-grad)-H)),
                  np.max(np.abs(np.maximum(0.,theta-err)-theta)))
        if fit.success and np.isfinite(val) and kkt < 5e-5 and val >= -1e-8:
            if best is None or val < best[0]:
                best = val, H, theta, estimates, invA, V, kkt
            if kkt < 1e-6 and np.min(theta)>1e-7 and np.linalg.eigvalsh(H)[0]>1e-7:
                break
    if best is None:
        raise ValueError("The growth likelihood did not converge to a valid solution")
    val, H, theta, estimates, invA, V, kkt = best
    transform = np.array([[1., -mt/dt],[0.,1./dt]])*unit
    units = np.r_[1., dx]
    coef = estimates@transform.T/units[:,None]
    coef[0,0] += origin
    factor_cov = transform@H@transform.T
    se = np.sqrt(np.outer(np.diag(np.linalg.inv(W))/n, np.diag(transform@invA@transform.T)))/units[:,None]
    slope_cov = estimates[1:].T@W[1:,1:]@estimates[1:]
    total_cov = transform@(H+slope_cov)@transform.T
    model_cov = V + T@slope_cov@T.T
    obs_cov = np.cov(y, rowvar=False, bias=True)
    if X.shape[1]:
        model_cross = T@estimates[1:].T@W[1:,1:]
        model_cov = np.block([[model_cov,model_cross],[model_cross.T,W[1:,1:]]])
        obs_cov = np.cov(np.column_stack([y,design[:,1:]]),rowvar=False,bias=True)
    sds = np.sqrt(np.diag(obs_cov))
    residuals = (obs_cov-model_cov)/np.outer(sds,sds)
    srmr = np.sqrt(np.mean(residuals[np.tril_indices(len(sds))]**2))
    boundary = np.min(theta)<=1e-7 or np.linalg.eigvalsh(H)[0]<=1e-7
    p = X.shape[1]
    return dict(coef=coef, se=se, latent=factor_cov, latent_total=total_cov, residual=theta*unit**2,
                chi2=n*max(0.,float(val)), df=k*(k+1)//2-5+p*(k-2), srmr=float(srmr),
                baseline=n*max(0.,float(np.log(y.var(0)).sum()-log0)), baseline_df=k*(k-1)//2+p*k,
                boundary=bool(boundary), kkt=float(kkt))
