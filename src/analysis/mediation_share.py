"""Decide whether the net indirect effect can be described as a share."""
import math


def mediation_share(indirect, total, *, direct=None, paths=(), standardized=False):
    """Keep signed coefficients. Protect zero denominators at floating-point resolution."""
    if total is None:
        return None, "missing"
    indirect, total = float(indirect), float(total)
    magnitude = max(1. if standardized else 0., abs(total), abs(indirect),
                    math.fsum(abs(v) for v in paths))
    tol = 64 * math.ulp(magnitude)
    if abs(total) <= tol:
        return None, "zero"
    if direct is not None and abs(math.fsum([total, -indirect, -float(direct)])) > tol:
        return None, "mismatch"
    if abs(indirect) <= tol:
        ratio = 0.
    elif abs(total - indirect) <= tol:
        ratio = 1.
    elif (indirect < 0) != (total < 0) or abs(indirect) > abs(total):
        return None, "opposed"
    else:
        ratio = indirect / total
    if any(v < -tol for v in paths) and any(v > tol for v in paths):
        return ratio, "mixed"
    return ratio, ""


def share_note(reason, *, en=False):
    notes = {
        "zero": ("总效应为零或接近计算精度，不报告占比。请分别核对直接和间接效应。",
                 "The total effect is zero or numerically indistinguishable from zero. No proportion is reported."),
        "opposed": ("直接与总间接效应方向相反，部分抵消，不报告占比。",
                    "Direct and net indirect effects have opposite signs. No proportion is reported."),
        "mismatch": ("总效应与直接、间接效应的和不一致，不报告占比。",
                     "The effects do not add to the reported total. No proportion is reported."),
        "mixed": ("各条间接路径方向不一，占比仅按净间接效应计算。",
                  "Indirect paths differ in sign. The proportion uses their net effect."),
        "missing": ("没有总效应记录，不报告占比。",
                    "The total effect was not recorded. No proportion is reported."),
    }
    return notes.get(reason, ("", ""))[int(en)]
