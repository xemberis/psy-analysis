"""Batch 4 (P2-A) 测试：共同方法偏差(CMV)、精确 ML 多组测量不变性、项目区分度 CR、
协变量中介/调节 + Johnson-Neyman 精确临界点、PROCESS Model 6/7/14/58、专用结果卡与 APA 表。
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from src.analysis.advanced import (
    compute_johnson_neyman,
    mediation_analysis,
    moderated_mediation_analysis,
    moderation_analysis,
    serial_mediation_analysis,
)
from src.analysis.cmv import common_method_bias
from src.analysis.invariance import measurement_invariance
from src.analysis.reliability import item_discrimination_cr
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.apa_tables import generate_tables_from_card
from src.parser.intent_resolver import AnalysisPlan
from src.visualization.charts import (
    conditional_indirect_plot,
    johnson_neyman_plot,
    simple_slopes_plot,
)


def _make_multifactor_df(n: int = 240, seed: int = 123, cmv_strength: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f1 = rng.normal(0, 1, n)
    f2 = 0.35 * f1 + rng.normal(0, np.sqrt(1 - 0.35 ** 2), n)
    cmv = rng.normal(0, 1, n) if cmv_strength > 0 else np.zeros(n)
    data = {}
    for i in range(1, 5):
        data[f"A{i}"] = 0.8 * f1 + cmv_strength * cmv + rng.normal(0, 0.5, n)
    for i in range(1, 5):
        data[f"B{i}"] = 0.8 * f2 + cmv_strength * cmv + rng.normal(0, 0.5, n)
    return pd.DataFrame(data)


def _make_mg_cfa_df(
    n_per_group: int = 180,
    seed: int = 42,
    loading_shift: float = 0.0,
    intercept_shift: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g_idx, g_name in enumerate(["G1", "G2"]):
        f1 = rng.normal(0.0 if g_idx == 0 else 0.3, 1.0, n_per_group)
        f2 = 0.3 * f1 + rng.normal(0.0 if g_idx == 0 else -0.2, 0.95, n_per_group)
        l_a = [1.0, 0.9, 0.85] if g_idx == 0 else [1.0, 0.9 + loading_shift, 0.85 - loading_shift]
        l_b = [1.0, 0.95, 0.8] if g_idx == 0 else [1.0, 0.95 - loading_shift, 0.8 + loading_shift]
        int_a = [0.0, 0.0, 0.0] if g_idx == 0 else [0.0, intercept_shift, -intercept_shift]
        int_b = [0.0, 0.0, 0.0] if g_idx == 0 else [0.0, -intercept_shift, intercept_shift]
        d = {"group": [g_name] * n_per_group}
        for i in range(3):
            d[f"A{i+1}"] = int_a[i] + l_a[i] * f1 + rng.normal(0, 0.5, n_per_group)
            d[f"B{i+1}"] = int_b[i] + l_b[i] * f2 + rng.normal(0, 0.5, n_per_group)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


class TestCommonMethodBias:
    def test_clean_data_passes_harman_and_ulmc(self):
        df = _make_multifactor_df(n=260, seed=10, cmv_strength=0.0)
        factors = {"F1": ["A1", "A2", "A3", "A4"], "F2": ["B1", "B2", "B3", "B4"]}
        res = common_method_bias(df, factor_structure=factors)
        assert res.n_obs == 260
        assert res.n_items == 8
        assert res.harman_n_factors_gt1 >= 2
        assert res.ulmc_performed is True
        assert res.ulmc_comparison is not None
        assert len(res.ulmc_comparison) == 3

    def test_strong_cmv_triggers_harman_warning(self):
        df = _make_multifactor_df(n=260, seed=20, cmv_strength=1.4)
        res = common_method_bias(df, items=["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"])
        assert res.harman_first_factor_pct >= 40.0
        assert res.harman_pass is False


class TestExactMLMeasurementInvariance:
    def test_invariant_groups_pass_all_three_levels_and_strict_nesting(self):
        df = _make_mg_cfa_df(n_per_group=200, seed=101, loading_shift=0.0, intercept_shift=0.0)
        factors = {"F1": ["A1", "A2", "A3"], "F2": ["B1", "B2", "B3"]}
        res = measurement_invariance(df, factors, "group")
        assert res.configural_pass is True
        assert res.metric_pass is True
        assert res.scalar_pass is True
        assert "Scalar" in res.highest_level
        tbl = res.comparison_table
        assert tbl is not None and len(tbl) == 3
        chi2s = tbl["χ²"].astype(float).tolist()
        # 严格嵌套：χ²_cfg <= χ²_metric <= χ²_scalar（允许 1e-3 数值容差）
        assert chi2s[0] <= chi2s[1] + 1e-3
        assert chi2s[1] <= chi2s[2] + 1e-3
        assert "Δχ²" in tbl.columns and "Δp" in tbl.columns

    def test_intercept_shift_passes_metric_but_fails_scalar(self):
        df = _make_mg_cfa_df(n_per_group=220, seed=202, loading_shift=0.0, intercept_shift=0.9)
        factors = {"F1": ["A1", "A2", "A3"], "F2": ["B1", "B2", "B3"]}
        res = measurement_invariance(df, factors, "group")
        assert res.configural_pass is True
        assert res.metric_pass is True
        assert res.scalar_pass is False

    def test_loading_shift_fails_metric(self):
        df = _make_mg_cfa_df(n_per_group=220, seed=303, loading_shift=0.75, intercept_shift=0.0)
        factors = {"F1": ["A1", "A2", "A3"], "F2": ["B1", "B2", "B3"]}
        res = measurement_invariance(df, factors, "group")
        assert res.configural_pass is True
        assert res.metric_pass is False


class TestItemDiscriminationCR:
    def test_distinguishes_good_and_noise_items(self):
        rng = np.random.default_rng(7)
        n = 150
        trait = rng.normal(0, 1, n)
        df = pd.DataFrame({
            "Q1": trait + rng.normal(0, 0.3, n),
            "Q2": trait + rng.normal(0, 0.3, n),
            "Q3": trait + rng.normal(0, 0.3, n),
            "Q_noise": rng.normal(0, 1, n),
        })
        res = item_discrimination_cr(df, ["Q1", "Q2", "Q3", "Q_noise"])
        assert len(res) == 4
        q1_row = res[res["题项"] == "Q1"].iloc[0]
        noise_row = res[res["题项"] == "Q_noise"].iloc[0]
        assert q1_row["CR (t值)"] >= 3.0
        assert q1_row["区分度判定"] == "✅ 良好"
        assert abs(noise_row["CR (t值)"]) < q1_row["CR (t值)"]


class TestProcessModelsAndJN:
    def test_mediation_and_moderation_with_covariates_and_exact_jn_root(self):
        rng = np.random.default_rng(55)
        n = 260
        cov = rng.normal(0, 1, n)
        x = rng.normal(0, 1, n)
        w = rng.normal(2.0, 1.0, n)
        m = 0.5 * x + 0.3 * cov + rng.normal(0, 0.7, n)
        y = 0.25 * x + 0.55 * m + 0.4 * (x * (w - 2.0)) + 0.25 * cov + rng.normal(0, 0.8, n)
        df = pd.DataFrame({"X": x, "M": m, "W": w, "Y": y, "Cov": cov})

        med = mediation_analysis(df, "X", "M", "Y", n_bootstrap=400, seed=42, covariates=["Cov"])
        assert med.bootstrap_ci is not None and not med.bootstrap_ci.empty

        mod = moderation_analysis(df, "X", "W", "Y", covariates=["Cov"])
        assert mod.jn_result is not None
        assert len(mod.jn_result["bounds_in_range"]) >= 1
        # 用直接移位 OLS 验证第一个 JN 临界点处的 |t| == t_crit
        root = mod.jn_result["bounds_in_range"][0]
        w_shift = df["W"] - root
        x_c = df["X"] - df["X"].mean()
        X_mat = sm.add_constant(pd.DataFrame({"X_c": x_c, "W_s": w_shift, "XW": x_c * w_shift, "Cov": df["Cov"]}))
        fit_at_root = sm.OLS(df["Y"], X_mat).fit()
        t_crit = float(stats.t.ppf(0.975, int(fit_at_root.df_resid)))
        assert abs(abs(float(fit_at_root.tvalues["X_c"])) - t_crit) < 0.02

        # 图表构造验证
        fig_jn = johnson_neyman_plot(mod.jn_result, "X", "W")
        fig_ss = simple_slopes_plot(mod.simple_slopes, "X", "W", "Y")
        assert len(fig_jn.data) >= 2
        assert len(fig_ss.data) == 3

    def test_serial_mediation_model6(self):
        rng = np.random.default_rng(77)
        n = 280
        x = rng.normal(0, 1, n)
        m1 = 0.6 * x + rng.normal(0, 0.7, n)
        m2 = 0.55 * m1 + 0.15 * x + rng.normal(0, 0.7, n)
        y = 0.5 * m2 + 0.2 * m1 + 0.1 * x + rng.normal(0, 0.7, n)
        df = pd.DataFrame({"X": x, "M1": m1, "M2": m2, "Y": y})

        res = serial_mediation_analysis(df, "X", ["M1", "M2"], "Y", n_bootstrap=400, seed=42)
        assert res.test_type == "serial_mediation"
        assert len(res.bootstrap_ci) == 4
        assert len(res.contrasts) == 3
        ind3_row = res.bootstrap_ci.iloc[2]
        assert ind3_row["CI下限"] > 0 and ind3_row["判断"] == "✅ 显著"

    @pytest.mark.parametrize("model_type", ["model7", "model14", "model58"])
    def test_moderated_mediation_models(self, model_type):
        rng = np.random.default_rng(88)
        n = 300
        x = rng.normal(0, 1, n)
        w = rng.normal(0, 1, n)
        m = 0.45 * x + 0.4 * x * w + rng.normal(0, 0.7, n)
        y = 0.15 * x + 0.5 * m + 0.35 * m * w + rng.normal(0, 0.7, n)
        df = pd.DataFrame({"X": x, "M": m, "W": w, "Y": y})

        res = moderated_mediation_analysis(df, "X", "M", "Y", "W", model_type=model_type, n_bootstrap=400, seed=42)
        assert res.test_type == "moderated_mediation"
        assert res.imm_table is not None and len(res.imm_table) == 1
        assert res.conditional_indirect is not None and len(res.conditional_indirect) == 3
        assert float(res.imm_table.iloc[0]["估计值"]) > 0.05
        fig = conditional_indirect_plot(res.conditional_indirect, "W")
        assert len(fig.data) >= 1


class TestRunnerCardsAndTablesIntegration:
    def test_runner_and_cards_and_apa_tables(self):
        df = _make_mg_cfa_df(n_per_group=120, seed=99)
        factors = {"F1": ["A1", "A2", "A3"], "F2": ["B1", "B2", "B3"]}

        # CMV via runner
        out_cmv = run_analysis(df, AnalysisPlan(test_type="common_method_bias", factor_structure=factors))
        assert not [e for e in out_cmv["errors"] if e["severity"] == "error"]
        card_cmv = build_card_from_output(out_cmv)
        assert "Harman" in card_cmv.apa_text
        tbls_cmv = generate_tables_from_card({"method": "common_method_bias", "result": out_cmv["result"]})
        assert len(tbls_cmv) >= 1

        # Measurement invariance via runner
        out_inv = run_analysis(
            df, AnalysisPlan(test_type="measurement_invariance", factor_structure=factors, grouping_var="group")
        )
        assert not [e for e in out_inv["errors"] if e["severity"] == "error"]
        card_inv = build_card_from_output(out_inv)
        assert "不变性" in card_inv.apa_text
        tbls_inv = generate_tables_from_card({"method": "measurement_invariance", "result": out_inv["result"]})
        assert len(tbls_inv) == 1

        # MANOVA / ICC / Friedman dedicated cards & tables
        out_manova = run_analysis(df, AnalysisPlan(test_type="manova", dependent_vars=["A1", "B1"], independent_vars=["group"]))
        card_manova = build_card_from_output(out_manova)
        assert "MANOVA" in card_manova.apa_text
        joint, followups = generate_tables_from_card({"method": "manova", "result": out_manova["result"]})
        assert "MANOVA" in joint.title
        assert {row["检验"] for row in joint.rows} == {
            "Pillai's trace", "Wilks' lambda", "Hotelling-Lawley trace", "Roy's greatest root",
        }
        assert [row["因变量"] for row in followups.rows] == ["A1", "B1"]
        assert "unadjusted" in followups.note

        out_icc = run_analysis(df, AnalysisPlan(test_type="icc", rater_cols=["A1", "A2", "A3"]))
        card_icc = build_card_from_output(out_icc)
        assert "组内相关系数" in card_icc.apa_text
        assert len(generate_tables_from_card({"method": "icc", "result": out_icc["result"]})) == 1

        out_fried = run_analysis(df, AnalysisPlan(test_type="friedman", dependent_vars=["A1", "A2", "A3"]))
        card_fried = build_card_from_output(out_fried)
        assert "Friedman" in card_fried.apa_text
        assert len(generate_tables_from_card({"method": "friedman", "result": out_fried["result"]})) == 1
