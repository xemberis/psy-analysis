# -*- coding: utf-8 -*-
"""CFA & SEM P0 统计真实性专项测试（P0-2 & P0-3）。

覆盖：
1. CFA 精确 Bentler SRMR 与独立 NumPy 公式对齐（容差 < 1e-3）且非零；
2. CFA RMSEA 90% CI 满足 0 <= lo <= rmsea <= hi 且 hi > 0；
3. _assess_fit 当 SRMR 缺失或 NaN 时绝不假判 fit_good=True；
4. SEM 输出标准化载荷/路径 β、真实潜变量 R²（单预测变量满足 R² ≈ β²）、
   完整 fit_indices（DoF / chi2/df / SRMR / RMSEA 90% CI）及 Bootstrap 95% CI 正反检验；
5. build_card_from_output 对真实 CFAResult 与 SEMResult 均不崩溃。
"""
import math
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import semopy

from src.analysis.cfa import (
    _assess_fit,
    compute_rmsea_ci,
    compute_srmr,
    confirmatory_factor_analysis,
)
from src.analysis.result_card import build_card_from_output
from src.analysis.sem import structural_equation_model


def _make_three_factor_df(seed: int = 42, n: int = 200, mediated: bool = True):
    rng = np.random.default_rng(seed)
    fx = rng.normal(0.0, 1.0, size=n)
    if mediated:
        fm = 0.65 * fx + rng.normal(0.0, 0.75, size=n)
        fy = 0.55 * fm + 0.20 * fx + rng.normal(0.0, 0.75, size=n)
    else:
        fm = rng.normal(0.0, 1.0, size=n)
        fy = 0.40 * fx + rng.normal(0.0, 0.90, size=n)

    data = {}
    for i in range(1, 4):
        data[f"X{i}"] = fx + rng.normal(0.0, 0.35, size=n)
        data[f"M{i}"] = fm + rng.normal(0.0, 0.35, size=n)
        data[f"Y{i}"] = fy + rng.normal(0.0, 0.35, size=n)
    return pd.DataFrame(data)


FACTORS = {"FX": ["X1", "X2", "X3"], "FM": ["M1", "M2", "M3"], "FY": ["Y1", "Y2", "Y3"]}


def test_cfa_real_srmr_and_rmsea_ci():
    df = _make_three_factor_df(seed=42)
    res = confirmatory_factor_analysis(df, FACTORS)

    assert res.is_fallback is False
    assert math.isfinite(res.srmr) and res.srmr > 0.0
    assert res.srmr < 0.08
    assert res.rmsea_ci_lower >= 0.0
    assert res.rmsea_ci_lower <= res.rmsea <= res.rmsea_ci_upper
    assert res.rmsea_ci_upper > 0.0

    # 与独立 NumPy Bentler SRMR 手算对照
    syntax = (
        "FX =~ X1 + X2 + X3\nFM =~ M1 + M2 + M3\nFY =~ Y1 + Y2 + Y3\n"
        "FX ~~ FM\nFX ~~ FY\nFM ~~ FY"
    )
    m = semopy.Model(syntax)
    m.fit(df, obj="MLW")
    obs = list(m.vars["observed"])
    s_mat = np.cov(df[obs].to_numpy(dtype=float), rowvar=False, ddof=0)
    sigma, _ = m.calc_sigma()
    d_inv = 1.0 / np.sqrt(np.diag(s_mat))
    std_resid = (s_mat - sigma) * np.outer(d_inv, d_inv)
    expected_srmr = float(np.sqrt(np.mean(std_resid[np.tril_indices(len(obs))] ** 2)))
    assert compute_srmr(m) == pytest.approx(expected_srmr, abs=1e-6)
    assert res.srmr == pytest.approx(expected_srmr, abs=1e-3)


def test_assess_fit_never_false_passes_when_srmr_missing_or_nan():
    fake_stats = SimpleNamespace(CFI=0.98, TLI=0.97, RMSEA=0.03)
    acc, good, summary = _assess_fit(fake_stats, srmr_value=None)
    assert good is False
    assert acc is True
    assert "SRMR 不可用" in summary

    acc2, good2, summary2 = _assess_fit(fake_stats, srmr_value=float("nan"))
    assert good2 is False
    assert "SRMR 不可用" in summary2

    # 真实 SRMR 超 0.08 时不可判良好/可接受
    acc3, good3, summary3 = _assess_fit(fake_stats, srmr_value=0.12)
    assert good3 is False
    assert acc3 is False
    assert "SRMR=0.120" in summary3


def test_rmsea_ci_edge_cases():
    assert compute_rmsea_ci(10.0, 0, 200) == (0.0, 0.0)
    assert compute_rmsea_ci(-1.0, 10, 200) == (0.0, 0.0)
    lo, hi = compute_rmsea_ci(45.0, 20, 200, confidence=0.90)
    rmsea_pt = math.sqrt((45.0 - 20.0) / (20.0 * 199.0))
    assert 0.0 < lo < rmsea_pt < hi


def test_sem_standardized_r2_fit_indices_and_bootstrap_ci():
    df = _make_three_factor_df(seed=42, mediated=True)
    t0 = time.perf_counter()
    res = structural_equation_model(
        df, FACTORS, ["FM ~ FX", "FY ~ FM + FX"], n_bootstrap=200, bootstrap_seed=42
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"SEM 200 次 Bootstrap 耗时过长：{elapsed:.2f}s"

    # 完整拟合指标
    fit = res.fit_indices
    for key in ("DoF", "chi2/df", "CFI", "TLI", "RMSEA", "SRMR", "RMSEA 90% CI (LB)", "RMSEA 90% CI (UB)"):
        assert key in fit, f"fit_indices 缺少 {key}"
    assert fit["DoF"] == 24
    assert fit["SRMR"] > 0.0

    # 标准化载荷与路径 β
    assert "标准载荷" in res.loadings.columns
    assert "β" in res.path_coefficients.columns

    # 单预测变量内生潜变量 FM 的真实 R² 必须等于 β(FX→FM)²
    fm_row = res.path_coefficients[
        (res.path_coefficients["因变量"] == "FM") & (res.path_coefficients["自变量"] == "FX")
    ].iloc[0]
    beta_fm_fx = float(fm_row["β"])
    assert res.r_squared["FM"] == pytest.approx(beta_fm_fx ** 2, abs=0.005)
    assert 0.0 < res.r_squared["FY"] < 1.0

    # 间接效应 Bootstrap 95% CI 在真中介数据上显著
    ie = res.indirect_effects
    assert ie is not None and len(ie) == 1
    row = ie.iloc[0]
    assert row["CI下限"] > 0.0
    assert row["CI上限"] > row["CI下限"]
    assert row["显著"] == "✅ 显著"
    assert isinstance(row["标准化间接效应 (β)"], float)
    assert row["Bootstrap SE"] > 0.0


def test_sem_bootstrap_ci_detects_null_mediation():
    df_null = _make_three_factor_df(seed=123, mediated=False)
    res = structural_equation_model(
        df_null, FACTORS, ["FM ~ FX", "FY ~ FM + FX"], n_bootstrap=100, bootstrap_seed=42
    )
    ie = res.indirect_effects
    assert ie is not None and len(ie) == 1
    row = ie.iloc[0]
    assert row["CI下限"] <= 0.0 <= row["CI上限"]
    assert row["显著"] == "不显著"


def test_result_cards_build_cleanly_for_real_cfa_and_sem():
    df = _make_three_factor_df(seed=42, mediated=True)
    cfa_res = confirmatory_factor_analysis(df, FACTORS)
    cfa_card = build_card_from_output({"test_type": "cfa", "result": cfa_res})
    assert "SRMR =" in cfa_card.apa_text
    assert "占位值" not in cfa_card.apa_text
    assert "χ²(24)" in cfa_card.apa_text

    sem_res = structural_equation_model(
        df, FACTORS, ["FM ~ FX", "FY ~ FM + FX"], n_bootstrap=50, bootstrap_seed=42
    )
    sem_card = build_card_from_output({"test_type": "sem", "result": sem_res})
    assert "路径系数" in sem_card.apa_text
    assert "SRMR =" in sem_card.apa_text
    assert "占位值" not in sem_card.apa_text
    assert "χ²(24)" in sem_card.apa_text
