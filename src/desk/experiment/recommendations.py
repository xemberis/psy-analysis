"""Check analysis suggestions against the whole selected table, including older versions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def usable_analyses(frame, contract, design):
    trials = [
        trial
        for stage in design.get("stages", [])
        if stage.get("kind") == "trial_block" and not stage.get("practice")
        for trial in stage.get("trials", [])
    ]
    conditions = {t["condition"] for t in trials}
    with_key = {t["condition"] for t in trials if t.get("correct_key")}
    inhibition = {f"{name}_平均RT" for name in conditions - with_key}
    result = []
    for rec in contract.get("recommended_analyses", []):
        variables = rec["variables"]
        method = rec["method"]
        if not variables or not any(c in frame for c in variables):
            continue
        if method == "descriptive" and rec["id"] == "custom_desc":
            # Old tasks also recommended empty RT columns for withholding.
            # Prefer all accuracy columns over silently dropping conditions.
            acc = [c for c in variables if c.endswith("_正确率") and c in frame]
            if acc and (
                inhibition
                or not set(variables).issubset(frame)
                or len(frame[variables].dropna()) < 2
            ):
                variables = acc
                rec = dict(rec, variables=acc, label="各条件正确率描述统计")
        if inhibition.intersection(variables) or not set(variables).issubset(frame):
            continue
        numeric = frame[variables].apply(pd.to_numeric, errors="coerce")
        complete = numeric.replace([np.inf, -np.inf], np.nan).dropna()
        if len(complete) < 2:
            continue
        if method == "paired_ttest" and (
            len(variables) != 2
            or (complete.iloc[:, 0] - complete.iloc[:, 1]).nunique() < 2
        ):
            continue
        if method == "one_sample_ttest" and complete.iloc[:, 0].nunique() < 2:
            continue
        result.append(rec)
    return result
