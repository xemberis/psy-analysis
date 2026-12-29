def standardized_ci(t, df, scale, confidence):
    """Invert a noncentral t at positive |t| and reflect for a negative contrast."""
    import math
    from scipy import special, stats
    from scipy.integrate import quad
    from scipy.optimize import brentq

    tail = (1.0 - confidence) / 2
    if not (0 < tail < .5 and 1.0-tail < 1 and df > 0 and scale > 0):
        raise ValueError("Invalid interval parameters")
    x = abs(float(t))

    def cdf(delta):
        if x == 0:
            return special.ndtr(-delta)
        p = stats.nct.cdf(x, df, delta)
        if math.isfinite(p) and 0 <= p <= 1:
            return p
        # Condition on the chi-square denominator when the library cannot
        # evaluate the tail. Split the integral at the normal transition.
        def conditional(u):
            ratio = math.sqrt(2 * special.gammaincinv(df / 2, u) / df)
            return special.ndtr(x * ratio - delta)

        knots = [special.gammainc(df/2, df/2 * (max(0., delta+k)/x)**2)
                 for k in (-8, 0, 8)]
        return quad(conditional, 0, 1, points=knots, epsabs=2e-12, epsrel=2e-12)[0]

    def endpoint(probability):
        lower = float(special.ndtri(tail)) - 1
        upper = max(12., x * 5)
        while cdf(upper) > probability:
            upper *= 2
            if not math.isfinite(upper):
                raise ValueError("Interval out of range")
        root = brentq(lambda d: cdf(d)-probability, lower, upper)
        return float(root / scale)

    low, high = endpoint(1-tail), endpoint(tail)
    return (-high, -low) if t < 0 else (low, high)
