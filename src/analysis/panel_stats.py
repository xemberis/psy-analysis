"""Two-series, first-order Gaussian panel models on complete trajectories."""
import numpy as np


def panel_syntax(k, random_intercept):
    paths = []
    if random_intercept:
        for tag in ("x", "y"):
            paths.append(f"ri{tag} =~ " + " + ".join(f"1*{tag}{j}" for j in range(1,k+1)))
            paths.append(f"ri{tag} ~~ ri{tag}")
            paths.extend([f"ri{tag} ~~ 0*wx1", f"ri{tag} ~~ 0*wy1"])
            for j in range(1,k+1):
                paths += [f"w{tag}{j} =~ 1*{tag}{j}", f"{tag}{j} ~~ 0*{tag}{j}"]
        paths.append("rix ~~ riy")
    w = "w" if random_intercept else ""
    for j in range(1,k+1):
        paths += [f"{w}x{j} ~~ {w}x{j}", f"{w}y{j} ~~ {w}y{j}", f"{w}x{j} ~~ {w}y{j}"]
        if j > 1:
            for tag in ("x","y"):
                paths.append(f"{w}{tag}{j} ~ {w}x{j-1} + {w}y{j-1}")
    return "\n".join(paths)


def _within_fit(data, k):
    import pandas as pd
    from semopy import Model

    labels = [tag+str(j) for j in range(1,k+1) for tag in "xy"]
    frame = pd.DataFrame(data, columns=labels)
    model = Model(panel_syntax(k,True))
    res = model.fit(frame, obj="MLW", options={"ftol":1e-12, "maxiter":3000})
    if not res.success or not np.isfinite(res.fun):
        raise ValueError("The random-intercept panel estimator did not converge")
    if len(model.param_vals) != 7*k-1:
        raise ValueError("Unexpected random-intercept parameter count")
    order = [model.vars["observed"].index(c) for c in labels]
    sigma = model.calc_sigma()[0][np.ix_(order,order)]
    psi = model.mx_psi
    if np.linalg.eigvalsh(psi)[0] <= 1e-9:
        raise ValueError("Nonpositive latent covariance or boundary estimate")
    information = model.calc_fim()
    norm = np.sqrt(information.diagonal())
    if not np.all(norm>0) or np.linalg.eigvalsh(information/np.outer(norm,norm))[0] < 1e-10:
        raise ValueError("Unidentified within-person model")
    tab = model.inspect(std_est=True)
    out = {}
    for j in range(1,k):
        for y, tag in enumerate("xy"):
            for x, pred in enumerate("xy"):
                row = tab[(tab.op=="~") & (tab.lval==f"w{tag}{j+1}") & (tab.rval==f"w{pred}{j}")]
                if len(row)!=1:
                    raise ValueError("Missing structural path")
                out[j,y,x] = tuple(float(row.iloc[0][col]) for col in ("Estimate","Std. Err","Est. Std"))
    return sigma, out


def gaussian_panel(data, random_intercept=False):
    """Data columns are ordered x1, y1, x2, y2, ... . Values returned in input units."""
    raw = np.asarray(data,dtype=float)
    if raw.ndim != 2 or raw.shape[1]%2 or not np.isfinite(raw).all():
        raise ValueError("Expected two complete observations at each time")
    n,p = raw.shape
    k = p//2
    if k < 2+int(random_intercept) or n<=p:
        raise ValueError("Insufficient waves or observations")
    data = raw-raw.mean(0)
    scale = data.reshape(n,k,2).std((0,1))
    if np.any(scale<=0):
        raise ValueError("Constant series")
    data = data/np.tile(scale,k)
    if np.linalg.matrix_rank(data) != p:
        raise ValueError("Singular sample covariance")
    S = data.T@data/n
    logdet = lambda A: float(2*np.log(np.diag(np.linalg.cholesky(A))).sum())
    ld = logdet(S)
    if random_intercept:
        sigma, paths = _within_fit(data,k)
    else:
        # With identical predictors in both equations, conditional ML is multivariate OLS.
        sigma = np.zeros_like(S)
        sigma[:2,:2] = S[:2,:2]
        paths = {}
        for j in range(1,k):
            c = 2*j
            pred = data[:,c-2:c]
            response = data[:,c:c+2]
            coef = np.linalg.lstsq(pred,response,rcond=None)[0]
            residual = response-pred@coef
            errors = residual.T@residual/n
            cross = coef.T@sigma[c-2:c,:c]
            sigma[c:c+2,:c] = cross
            sigma[:c,c:c+2] = cross.T
            sigma[c:c+2,c:c+2] = errors+cross[:,c-2:c]@coef
            var = np.linalg.inv(pred.T@pred)
            for y in range(2):
                for x in range(2):
                    std = coef[x,y]*np.sqrt(sigma[c-2+x,c-2+x]/sigma[c+y,c+y])
                    paths[j,y,x] = (coef[x,y],np.sqrt(var[x,x]*errors[y,y]),std)
    output = {}
    for key, (b,se,std) in paths.items():
        _,y,x = key
        factor = scale[y]/scale[x]
        if not np.isfinite([b*factor,se*factor,std]).all() or se<=0:
            raise ValueError("Undefined structural coefficient")
        output[key] = (float(b*factor),float(se*factor),float(std))
    df = p*(p+1)//2-(7*k-4+3*int(random_intercept))
    chi2 = n*(logdet(sigma)-ld+np.trace(np.linalg.solve(sigma,S))-p)
    if not np.isfinite(chi2) or chi2 < -1e-6:
        raise ValueError("Invalid panel likelihood")
    sd = np.sqrt(np.diag(S))
    srmr = np.sqrt(np.mean(((S-sigma)/np.outer(sd,sd))[np.tril_indices(p)]**2))
    return dict(paths=output,chi2=max(float(chi2),0.) if df else 0.,df=df,
                baseline=max(0.,n*(float(np.log(S.diagonal()).sum())-ld)),
                baseline_df=p*(p-1)//2,srmr=float(srmr))
