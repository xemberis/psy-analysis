# -*- coding: utf-8 -*-
"""HLM 多层线性模型完整性回归测试（P0-1）。

覆盖：
1. 英文列名标准两水平嵌套数据 MixedLM 收敛、与原生 statsmodels.MixedLM 数值对齐、随机截距组名准确；
2. 中文列名（班级/学习时间/学业成绩）patsy Q() 兼容与可读参数名还原；
3. use_mixedlm=False OLS 近似路径不崩（修复 sm.stats.t.sf）、双侧 p 值合法且 DEFF 正确插值；
4. build_card_from_output 对真实 HLMResult（MixedLM 与 OLS 近似）均不抛 DataFrame 歧义异常。
"""
import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.mixed_linear_model import MixedLM

from src.analysis.hlm import run_hlm
from src.analysis.result_card import build_card_from_output


def _make_nested_df(seed: int = 42, n_groups: int = 12, per_group: int = 20):
    rng = np.random.default_rng(seed)
    group_ids = np.repeat([f"G{i:02d}" for i in range(n_groups)], per_group)
    group_effects = rng.normal(0.0, 2.0, size=n_groups)
    x = rng.normal(0.0, 1.0, size=n_groups * per_group)
    y = 10.0 + 1.5 * x + np.repeat(group_effects, per_group) + rng.normal(0.0, 1.0, size=n_groups * per_group)
    return pd.DataFrame({"group": group_ids, "x": x, "y": y})


def test_hlm_mixedlm_converges_and_matches_statsmodels():
    df = _make_nested_df()
    res = run_hlm(df, dv="y", group_col="group", fixed_effects=["x"])

    assert res.is_mixedlm is True
    assert res.converged is True
    assert res.group_var == "group"
    assert res.n_groups == 12
    assert res.n_total == 240
    assert res.icc > 0.3
    assert not res.fixed_effects.empty
    assert list(res.fixed_effects["参数"]) == ["Intercept", "x"]
    assert len(res.random_effects) == 12
    assert set(res.random_effects["组别"]) == set(df["group"].unique())

    # 与原生 statsmodels MixedLM 数值对照
    ref = MixedLM.from_formula("y ~ x", groups="group", data=df, re_formula="1").fit(
        method=["lbfgs", "powell"], maxiter=200
    )
    fe_map = dict(zip(res.fixed_effects["参数"], res.fixed_effects["系数"]))
    assert fe_map["Intercept"] == pytest.approx(float(ref.fe_params["Intercept"]), abs=1e-3)
    assert fe_map["x"] == pytest.approx(float(ref.fe_params["x"]), abs=1e-3)


def test_hlm_chinese_columns_supported_and_readable():
    df = _make_nested_df(seed=7).rename(columns={"group": "班级", "x": "学习时间", "y": "学业成绩"})
    res = run_hlm(df, dv="学业成绩", group_col="班级", fixed_effects=["学习时间"])

    assert res.is_mixedlm is True
    assert res.converged is True
    assert list(res.fixed_effects["参数"]) == ["Intercept", "学习时间"]
    assert all("Q(" not in p for p in res.fixed_effects["参数"])
    assert res.formula == "学业成绩 ~ 学习时间"


def test_hlm_ols_approximation_no_crash_and_valid_pvalues():
    df = _make_nested_df(seed=11)
    res = run_hlm(df, dv="y", group_col="group", fixed_effects=["x"], use_mixedlm=False)

    assert res.is_mixedlm is False
    assert res.converged is True
    assert res.group_var == "group"
    assert not res.fixed_effects.empty
    assert (res.fixed_effects["p值†"] >= 0.0).all()
    assert (res.fixed_effects["p值†"] <= 1.0).all()
    assert "{design_effect" not in res.warning
    assert f"DEFF={res.design_effect:.2f}" in res.warning


def test_hlm_result_card_builds_cleanly_for_both_paths():
    df = _make_nested_df(seed=99)
    for use_mlm in (True, False):
        res = run_hlm(df, dv="y", group_col="group", fixed_effects=["x"], use_mixedlm=use_mlm)
        card = build_card_from_output({"test_type": "hlm", "result": res})
        assert card.apa_text
        assert "ICC =" in card.apa_text
        assert "固定效应" in card.apa_text
        assert any(e["name"] == "ICC" for e in card.effect_sizes)
