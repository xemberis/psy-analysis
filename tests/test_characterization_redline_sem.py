# -*- coding: utf-8 -*-
"""特征测试（characterization tests）第二包：sem.py 与 advanced.py 红线。

红线编号见 docs/optimization/2026-09-04/02-psy-analysis-优化方案.md 第 6 节：
  ◆3 2026-12-25 P0-3 已修复：sem.py 潜变量 R² 改用标准化残差方差 (1 - Est. Std)，不再用题项均值方差作分母
  ◆4 2026-12-25 P0-3 已修复：SEM 间接效应补齐标准化间接效应 (β) 与确定性 Bootstrap 95% 置信区间及显著性判定
  ◆5 2026-12-12 已修复中介 bootstrap 失败路径。恒定变量直接报无法计算。

数据固定 RandomState(42)，离线确定性。
"""
import numpy as np
import pandas as pd
import pytest

from src.analysis.sem import structural_equation_model
from src.analysis.advanced import MediationInputError, mediation_analysis

N = 200


def _make_sem_df():
    rng = np.random.RandomState(42)
    se = rng.normal(0, 1, N)
    anx = 0.6 * se + rng.normal(0, 0.8, N)
    lon = 0.4 * anx + 0.2 * se + rng.normal(0, 0.9, N)
    return pd.DataFrame({
        "SE1": se + rng.normal(0, .3, N), "SE2": se + rng.normal(0, .3, N), "SE3": se + rng.normal(0, .3, N),
        "ANX1": anx + rng.normal(0, .3, N), "ANX2": anx + rng.normal(0, .3, N), "ANX3": anx + rng.normal(0, .3, N),
        "LON1": lon + rng.normal(0, .3, N), "LON2": lon + rng.normal(0, .3, N), "LON3": lon + rng.normal(0, .3, N),
    })


SEM_MM = {"自尊": ["SE1", "SE2", "SE3"],
          "焦虑": ["ANX1", "ANX2", "ANX3"],
          "孤独": ["LON1", "LON2", "LON3"]}


@pytest.fixture(scope="module")
def sem_result():
    return structural_equation_model(
        _make_sem_df(), SEM_MM, ["焦虑 ~ 自尊", "孤独 ~ 焦虑 + 自尊"])


class TestRedline3RSquared:
    """◆3 修复后：潜变量 R² 基于标准化解 (1 - Est. Std)，单预测变量内生因子满足 R² ≈ β²。"""

    def test_r2_matches_true_standardized_latent_variance(self, sem_result):
        assert sem_result.r_squared is not None
        assert set(sem_result.r_squared.keys()) == {"焦虑", "孤独"}
        anx_row = sem_result.path_coefficients[
            (sem_result.path_coefficients["因变量"] == "焦虑")
            & (sem_result.path_coefficients["自变量"] == "自尊")
        ].iloc[0]
        beta_anx = float(anx_row["β"])
        assert sem_result.r_squared["焦虑"] == pytest.approx(beta_anx ** 2, abs=0.005)
        assert 0.0 < sem_result.r_squared["孤独"] < 1.0


class TestRedline4IndirectNoTest:
    """◆4 修复后：间接效应表包含标准化间接效应 (β)、Bootstrap SE、95% CI 与显著性判定。"""

    def test_indirect_table_includes_bootstrap_ci_and_significance(self, sem_result):
        ie = sem_result.indirect_effects
        assert ie is not None
        assert list(ie.columns) == [
            "路径", "a (X→M)", "b (M→Y)", "间接效应 (a×b)",
            "标准化间接效应 (β)", "Bootstrap SE", "CI下限", "CI上限", "显著",
        ]

    def test_indirect_value_and_significance_pinned(self, sem_result):
        row = sem_result.indirect_effects.iloc[0].to_dict()
        assert row["路径"] == "自尊 → 焦虑 → 孤独"
        assert row["a (X→M)"] == pytest.approx(0.613, abs=1e-3)
        assert row["b (M→Y)"] == pytest.approx(0.39, abs=1e-3)
        assert row["间接效应 (a×b)"] == pytest.approx(0.239, abs=1e-3)
        assert isinstance(row["标准化间接效应 (β)"], float) and row["标准化间接效应 (β)"] > 0
        assert isinstance(row["Bootstrap SE"], float) and row["Bootstrap SE"] > 0
        assert row["CI下限"] > 0
        assert row["CI上限"] > row["CI下限"]
        assert row["显著"] == "✅ 显著"


def _make_med_df(y_constant=False, n=150):
    rng = np.random.RandomState(42)
    x = rng.normal(0, 1, n)
    m = 0.5 * x + rng.normal(0, 1, n)
    y = np.full(n, 3.0) if y_constant else 0.4 * m + rng.normal(0, 1, n)
    return pd.DataFrame({"X": x, "M": m, "Y": y})


class TestRedline5MediationBootstrap:
    """◆5 对标准化中介的偏差校正区间使用独立相关矩阵公式。"""

    def test_normal_run_pinned(self):
        r = mediation_analysis(_make_med_df(), "X", "M", "Y",
                               n_bootstrap=50, seed=42)
        ci = r.bootstrap_ci.iloc[0].to_dict()
        assert ci["β"] == pytest.approx(0.184, abs=1e-3)
        from statistics import NormalDist

        def indirect(sample):
            corr = np.corrcoef(sample.T)
            a = corr[0, 1]
            b = (corr[1, 2] - a * corr[0, 2]) / (1 - a**2)
            return a * b

        data = _make_med_df().to_numpy()
        indices = np.random.default_rng(42).choice(len(data), size=(50, len(data)))
        draws = np.array([indirect(data[i]) for i in indices])
        normal = NormalDist()
        bias = normal.inv_cdf(float(np.mean(draws < indirect(data))))
        probs = [normal.cdf(2 * bias + normal.inv_cdf(q)) for q in (.025, .975)]
        lower, upper = np.quantile(draws, probs)
        assert ci["CI下限"] == pytest.approx(lower, abs=1e-10)
        assert ci["CI上限"] == pytest.approx(upper, abs=1e-10)
        assert ci["Bootstrap n"] == 50
        assert ci["判断"] == "✅ 显著"

    def test_constant_outcome_is_unavailable_not_a_negative_finding(self):
        with pytest.raises(MediationInputError, match="无法计算.*恒定"):
            mediation_analysis(_make_med_df(y_constant=True), "X", "M", "Y", n_bootstrap=30, seed=42)
