"""Standardized simple mediation, paired case bootstrap and Monte Carlo error."""
from __future__ import annotations

from functools import lru_cache
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def _validate(a, b, n, c_prime, alpha):
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 10:
        raise ValueError("样本量 N 须为至少 10 的整数")
    if not 0 < alpha < 1:
        raise ValueError("显著性水平 α 必须在 0 和 1 之间")
    if not all(math.isfinite(x) for x in (a, b, c_prime)) or abs(a) >= 1:
        raise ValueError("路径系数须为有限数，标准化路径 a 的绝对值须小于 1")
    # X has unit variance, M=aX+e1 and Y=bM+c'X+e2.
    var_m = (1 - a) * (1 + a)
    var_y = 1 - ((a * b + c_prime)**2 + b**2 * var_m)
    if not var_y > 16 * math.ulp(1.0):
        raise ValueError("路径组合使结果变量的残差方差非正，请检查标准化系数")
    return math.sqrt(var_m), math.sqrt(var_y)


def _summary(hits, n_sims, n_boot, n, a, b, alpha, source):
    # This interval measures the Monte Carlo error, not the uncertainty in a*b.
    bounds = binomtest(int(hits), int(n_sims)).proportion_ci(.95, method="wilson")
    return {
        "power": round(float(hits / n_sims), 4),
        "n": int(n), "a": float(a), "b": float(b),
        "indirect_true": round(float(a * b), 4),
        "n_sims": int(n_sims), "n_boot": int(n_boot), "alpha": float(alpha),
        "hits": int(hits), "mc_low": float(bounds.low), "mc_high": float(bounds.high),
        "source": source,
    }


def _bootstrap_products(x, m, y, indices):
    """Indirect effects from identical resampled rows of X, M and Y."""
    xb, mb, yb = (col[indices] for col in (x, m, y))
    for z in (xb, mb, yb):
        z -= z.mean(axis=1, keepdims=True)
    xx = np.einsum("ij,ij->i", xb, xb)
    xm = np.einsum("ij,ij->i", xb, mb)
    mm = np.einsum("ij,ij->i", mb, mb)
    xy = np.einsum("ij,ij->i", xb, yb)
    my = np.einsum("ij,ij->i", mb, yb)
    det = xx * mm - xm**2
    ok = (xx > 0) & (det > 16 * np.finfo(float).eps * xx * mm)
    return (xm[ok] / xx[ok]) * ((my[ok] * xx[ok] - xy[ok] * xm[ok]) / det[ok])


def estimate_mediation_power_mc(a: float, b: float, n: int, *, c_prime: float = 0.0,
                                n_sims: int = 400, n_boot: int = 200,
                                alpha: float = .05, seed: int = 42) -> dict:
    """Estimate power of a two-sided percentile interval under a standard Gaussian path model."""
    sd_m, sd_y = _validate(a, b, n, c_prime, alpha)
    if any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1 for v in (n_boot, n_sims)):
        raise ValueError("模拟次数和每次重抽次数须为正整数")
    if (n_boot + 1) * alpha < 2:
        raise ValueError("当前重抽次数无法分辨双侧尾部，请增加 n_boot")
    rng = np.random.default_rng(seed)
    hits = 0
    batch = max(1, 131072 // n)
    for _ in range(n_sims):
        x = rng.standard_normal(n)
        m = a * x + sd_m * rng.standard_normal(n)
        y = c_prime * x + b * m + sd_y * rng.standard_normal(n)
        products = np.empty(n_boot)
        filled = attempted = 0
        while filled < n_boot:
            count = min(n_boot - filled, batch)
            values = _bootstrap_products(x, m, y, rng.integers(0, n, size=(count, n)))
            products[filled:filled + len(values)] = values
            filled += len(values)
            attempted += count
            if attempted > 2 * n_boot:
                raise ValueError("重抽样中秩不足的样本过多，请检查样本量和路径参数")
        lo, hi = np.quantile(products, [alpha / 2, 1 - alpha / 2])
        hits += int(lo > 0 or hi < 0)
    return _summary(hits, n_sims, n_boot, n, a, b, alpha, "simulation")


@lru_cache(maxsize=1)
def _reference():
    """Load only the installed synthetic lookup table. No network or credentials."""
    raw = Path(__file__).with_name("mediation_reference.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    if data.get("schema") != 1 or data.get("model") != "gaussian_percentile_c0":
        raise ValueError("未知的中介模拟参考表版本")
    if (data.get("alphas") != [.05, .01, .001] or data.get("boot") != 20001
            or data.get("sims") != 10000 or data.get("a_units") != list(range(5,91,5))
            or data.get("b_units") != list(range(5,91,5))
            or set(data.get("records", {})) != {str(i) for i in range(30,1001,10)}):
        raise ValueError("中介模拟参考表与当前计算设置不符")
    return data


def reference_power(a, b, n, alpha=.05):
    """No interpolation between paths, alpha levels or sample sizes."""
    _validate(a, b, n, 0.0, alpha)
    try:
        data = _reference()
        records = data["records"].get(str(n))
        if records is None:
            return None
        values = []
        for coef, key in ((a, "a_units"), (b, "b_units")):
            index = next((i for i, unit in enumerate(data[key])
                          if math.isclose(coef, unit / 100, abs_tol=1e-12, rel_tol=0)), None)
            if index is None:
                return None
            values.append(index)
        i, j = values
        hits = records[data["alphas"].index(alpha)][i][j]
        samples = data["sims"]
        if type(hits) is not int or type(samples) is not int or not 0 <= hits <= samples or samples < 1:
            return None
        return _summary(hits, samples, data["boot"], n, a, b, alpha, "colab")
    except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError):
        return None



def reference_threshold(a, b, target, alpha=.05):
    """First tested N whose simultaneous one-sided lower bound reaches target.

    Only the 98 sample sizes at the chosen (a, b, alpha) are compared.
    The Bonferroni adjustment does not require independent grid points.
    """
    from scipy.special import betaincinv

    if isinstance(target, bool) or not 0 < target < 1:
        raise ValueError("目标检验力须在 0 与 1 之间")
    sizes = range(30, 1001, 10)
    if reference_power(a, b, 30, alpha) is None:
        return None
    data = _reference()
    i = data["a_units"].index(round(100 * a))
    j = data["b_units"].index(round(100 * b))
    k = data["alphas"].index(alpha)
    total = data["sims"]
    try:
        hits = [data["records"][str(size)][k][i][j] for size in sizes]
    except (KeyError, IndexError, TypeError):
        return None
    if any(type(value) is not int or not 0 <= value <= total for value in hits):
        return None
    counts = np.asarray(hits)
    lower = np.zeros(len(sizes), dtype=float)
    positive = counts > 0
    lower[positive] = betaincinv(counts[positive], total-counts[positive]+1, .05/len(sizes))
    candidates = np.flatnonzero(lower >= target)
    if not candidates.size:
        return {"n": None, "tested": len(sizes)}
    pos = int(candidates[0])
    return {"n": sizes[pos], "tested": len(sizes),
            "mc_lower": float(lower[pos]), "power": hits[pos]/total}


def custom_notebook(a, b, n, alpha):
    """Build a standalone notebook with synthetic model inputs only."""
    import inspect

    _validate(a, b, n, 0.0, alpha)
    code = "import math\nfrom numbers import Integral\nimport numpy as np\nfrom scipy.stats import binomtest\n\n"
    code += "\n".join(inspect.getsource(fn) for fn in (
        _validate, _summary, _bootstrap_products, estimate_mediation_power_mc,
    ))
    code += (
        f"\nresult = estimate_mediation_power_mc({float(a)!r}, {float(b)!r}, {int(n)}, "
        f"alpha={float(alpha)!r}, n_sims=10000, n_boot=20001, seed=2712530)\nprint(result)\n"
    )
    return json.dumps({
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {"cell_type": "markdown", "id": "about", "metadata": {}, "source": [
                "标准化简单中介模型，直接效应取零。仅生成合成数据。请先核对 Colab 配额和 CPU 费率再运行。"
                "模拟 10,000 次，每次联合重抽 20,001 次，耗时随样本量增加。mc_low 和 mc_high 仅表示模拟误差。"
            ]},
            {"cell_type": "code", "id": "power", "metadata": {}, "execution_count": None,
             "outputs": [], "source": code.splitlines(True)},
        ],
    }, ensure_ascii=False).encode("utf-8")
