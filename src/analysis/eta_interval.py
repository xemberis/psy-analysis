def eta_limits(f, v1, v2, level, *, nobs=None):
    """Equal-tail limits for eta squared via the noncentral F distribution."""
    import math
    from scipy import special, stats
    from scipy.optimize import brentq
    from scipy.integrate import quad

    if not math.isfinite(f) or f <= 0:
        return None, None
    if not (v1 > 0 and v2 > 0 and 0 < level < 1):
        raise ValueError("Invalid degrees of freedom or confidence")
    scale = v1+v2+1 if nobs is None else nobs
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid effective sample size")
    central = float(stats.f.cdf(f, v1, v2))

    def probability(nc):
        if nc == 0:
            return central
        p = stats.ncf.cdf(f, v1, v2, nc)
        if math.isfinite(p) and 0 <= p <= 1:
            return p
        # Condition on the central denominator instead of evaluating an
        # unreliable extreme noncentral F tail.
        def cdf_at(u):
            denominator = 2 * special.gammaincinv(v2/2, u)
            return special.chndtr(f*v1*denominator/v2, v1, nc)
        crossing = special.gammainc(v2/2, (v1+nc)*v2/(2*f*v1))
        return quad(cdf_at, 0, 1, points=[crossing], epsabs=2e-11, epsrel=2e-11)[0]

    def endpoint(target):
        if central <= target:
            return 0.
        upper = max(1., f*v1)
        while probability(upper) > target:
            upper *= 2
            if not math.isfinite(upper):
                raise ValueError("Noncentrality outside supported range")
        root = brentq(lambda d: probability(d)-target, 0., upper, maxiter=200)
        return float(root/(root+scale))

    tail = (1-level)/2
    low, high = endpoint(1-tail), endpoint(tail)
    return (low, high) if round(high, 3)>0 else (None, None)
