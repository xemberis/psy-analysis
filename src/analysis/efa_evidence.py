"""EFA diagnostics shared by the card, checks and writing tools."""
from math import isfinite
from numbers import Real

import pandas as pd

from .group_sample import group_p_text


def number(value):
    if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return None


def unit(value):
    value = number(value)
    return value if value is not None and 0 <= value <= 1 else None


def positive_count(value):
    value = number(value)
    return int(value) if value is not None and value.is_integer() and value > 0 else None


def field(result, key, alias=None):
    def get(name):
        return result.get(name) if isinstance(result, dict) else getattr(result, name, None)
    value = get(key)
    return get(alias) if value is None and alias else value


def display_kmo(value):
    if value is None:
        return "未提供"
    rounded = round(value, 3)
    return str(value if rounded in (.5, .6, .7, .8, .9, 1.) and rounded != value else rounded)


class Diagnostics:
    def __init__(self, result):
        self.kmo = unit(field(result, "kmo", "kmo_value"))
        self.p = unit(field(result, "bartlett_p", "bartlett_pvalue"))
        self.kmo_ok = self.kmo is not None and self.kmo >= .6
        self.bartlett_ok = self.p is not None and self.p < .05
        self.kmo_text = display_kmo(self.kmo)
        self.p_text = "p 未提供" if self.p is None else group_p_text(self.p)
        self.n = positive_count(field(result, "n_cases"))
        self.items = positive_count(field(result, "n_items"))
        self.factors = positive_count(field(result, "n_factors", "num_factors"))
        self.sample_ok = bool(self.n and self.items and self.n >= max(100, 5 * self.items))
        chi = number(field(result, "bartlett_chi2"))
        df = positive_count(field(result, "bartlett_df"))
        test = f"χ²({df}) = {chi:.3f}，" if df and chi is not None and chi >= 0 else ""
        self.bartlett = f"Bartlett 球形检验 {test}{self.p_text}"
        if self.p is not None:
            self.bartlett += "（显著）" if self.bartlett_ok else "（不显著）"


def variance_percent(result):
    """Current tables contain fractions and a summary row. Legacy values are percentages."""
    if field(result, "heywood_warning"):
        return None
    value = field(result, "variance_explained", "total_variance")
    if isinstance(value, pd.DataFrame):
        if not {"因素", "解释方差比例"}.issubset(value.columns):
            return None
        total = value.loc[value["因素"] == "合计", "解释方差比例"]
        ratio = unit(total.iloc[0]) if len(total) == 1 else None
        return 100 * ratio if ratio is not None else None
    if isinstance(value, (tuple, list)):
        parts = [number(v) for v in value]
        if not parts or any(v is None or v < 0 for v in parts):
            return None
        value = sum(parts)
    value = number(value)
    return value if value is not None and 0 <= value <= 100 else None
