"""Batch 5 (P2-B) 测试：HLM 进阶（中心化/随机斜率/Nakagawa R²/LRT/r_wg/ICC1/2）、
完整元分析工作台（换算/REML/Egger/Trim-and-Fill/Fail-Safe N/亚组/元回归/PRISMA/图表）、
实验管线（RT 试次清洗/SDT/球形度与简单效应/回归与中介 Monte Carlo 检验力）、
纵向追踪模型（CLPM/RI-CLPM/LGCM）及全链路接线。
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.anova import repeated_measures_anova, two_way_anova
from src.analysis.experimental import clean_rt_trials, compute_sdt, compute_sdt_dataframe
from src.analysis.hlm import compute_aggregation_indices, run_hlm
from src.analysis.longitudinal import cross_lagged_panel_model, latent_growth_curve_model
from src.analysis.meta_analysis import (
    build_prisma_diagram,
    convert_to_effect_size,
    egger_regression_test,
    meta_regression,
    rosenthal_failsafe_n,
    run_meta_analysis,
    subgroup_meta_analysis,
    trim_and_fill,
)
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.experiment_design.power_analysis import (
    calculate_sample_size,
    estimate_mediation_power_mc,
    power_sensitivity_curve,
    solve_n_for_multiple_regression,
)
from src.output.apa_tables import generate_tables_from_card
from src.parser.intent_resolver import AnalysisPlan
from src.visualization.charts import meta_forest_plot, meta_funnel_plot


class TestHLMAdvanced:
    def test_centering_random_slopes_nakagawa_r2_and_lrt(self):
        rng = np.random.default_rng(42)
        rows = []
        for g in range(25):
            u0 = rng.normal(0, 1.2)
            u1 = rng.normal(0, 0.3)
            l2 = rng.normal(0, 1.0)
            for _ in range(12):
                x1 = rng.normal(g * 0.1, 1.0)
                y = 2.0 + u0 + (0.6 + u1) * x1 + 0.5 * l2 + 0.25 * x1 * l2 + rng.normal(0, 0.8)
                rows.append({"group": f"G{g}", "X1": x1, "L2": l2, "Y": y})
        df = pd.DataFrame(rows)

        res = run_hlm(
            df, "Y", "group", ["X1", "L2"],
            centering="cwc",
            random_slopes=["X1"],
            cross_level_interactions=[("X1", "L2")],
        )
        assert res.is_mixedlm is True
        assert res.centering == "cwc"
        assert res.r2_marginal is not None and res.r2_conditional is not None
        assert 0.0 <= res.r2_marginal <= res.r2_conditional <= 1.0
        assert res.lrt_chi2 is not None and res.lrt_chi2 > 0
        assert res.lrt_p is not None and res.lrt_p < 0.05

    def test_aggregation_indices_rwg_icc1_icc2(self):
        rng = np.random.default_rng(11)
        rows = []
        for g in range(15):
            base = 2.0 + (g % 5) * 0.6
            for _ in range(10):
                rows.append({
                    "team": f"T{g}",
                    "Q1": np.clip(base + rng.normal(0, 0.35), 1, 5),
                    "Q2": np.clip(base + rng.normal(0, 0.35), 1, 5),
                    "Q3": np.clip(base + rng.normal(0, 0.35), 1, 5),
                })
        df = pd.DataFrame(rows)
        agg = compute_aggregation_indices(df, ["Q1", "Q2", "Q3"], "team", scale_points=5)
        assert agg["rwg_mean"] > 0.70
        assert agg["icc1"] > 0.05
        assert agg["icc2"] > 0.50
        assert agg["aggregation_justified"] is True


class TestMetaAnalysisWorkbench:
    def test_effect_size_conversions(self):
        g, se_g = convert_to_effect_size("means_sd", m1=10.5, sd1=2.0, n1=40, m2=9.0, sd2=2.0, n2=40)
        assert 0.65 < g < 0.80 and se_g > 0
        z, se_z = convert_to_effect_size("r_n", r=0.35, n=100)
        assert abs(z - np.arctanh(0.35)) < 1e-3 and abs(se_z - 1 / np.sqrt(97)) < 1e-3
        gt, _ = convert_to_effect_size("t_n", t=2.5, n1=30, n2=30)
        assert gt > 0.5
        lor, se_lor = convert_to_effect_size("or_ci", odds_ratio=2.0, ci_lower=1.2, ci_upper=3.33)
        assert abs(lor - np.log(2.0)) < 1e-3 and se_lor > 0

    def test_reml_publication_bias_subgroup_metareg_prisma_and_plots(self):
        df = pd.DataFrame({
            "study": [f"S{i}" for i in range(1, 11)],
            "d": [0.35, 0.42, 0.28, 0.55, 0.60, 0.48, 0.72, 0.31, 0.65, 0.80],
            "se": [0.10, 0.12, 0.09, 0.15, 0.16, 0.11, 0.22, 0.08, 0.18, 0.25],
            "region": ["Asia", "Asia", "Asia", "West", "West", "Asia", "West", "Asia", "West", "West"],
            "year": [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024],
        })
        res = run_meta_analysis(df, effect_col="d", se_col="se", label_col="study", model="reml", generate_plot=False)
        assert res.tau_method == "REML"
        assert res.pooled_effect > 0.3
        assert res.egger_test is not None and "p" in res.egger_test
        assert res.trim_and_fill is not None and "k0" in res.trim_and_fill
        assert res.failsafe_n is not None and res.failsafe_n["failsafe_n"] > 0

        sub = subgroup_meta_analysis(df, "d", "se", "region", model="reml")
        assert len(sub["subgroup_table"]) == 2 and sub["q_between"] >= 0

        mr = meta_regression(df, "d", "se", ["year"], model="random")
        assert len(mr["coef_table"]) == 2

        prisma = build_prisma_diagram(500, 120, 380, 300, 80, 70, 10)
        assert "flowchart TD" in prisma["mermaid"] and "10 项研究" in prisma["apa_text_zh"]

        fig_f = meta_forest_plot(res)
        fig_fn = meta_funnel_plot(res)
        assert len(fig_f.data) >= 2 and len(fig_fn.data) >= 3

        # Runner + Card + APA table
        out = run_analysis(
            df,
            AnalysisPlan(
                test_type="meta_analysis",
                meta_cols={"effect_col": "d", "se_col": "se", "label_col": "study", "model": "reml"},
            ),
        )
        assert not [e for e in out["errors"] if e["severity"] == "error"]
        card = build_card_from_output(out)
        assert "元分析" in card.apa_text
        assert len(generate_tables_from_card({"method": "meta_analysis", "result": out["result"]})) == 1


class TestExperimentalPipeline:
    def test_rt_cleaning_and_sdt(self):
        rng = np.random.default_rng(7)
        rows = []
        for s in range(1, 6):
            for cond in ("congruent", "incongruent"):
                base = 520 if cond == "congruent" else 610
                for t in range(30):
                    rt = base + rng.normal(0, 60)
                    acc = 1 if rng.random() > 0.08 else 0
                    rows.append({"subj": s, "cond": cond, "rt": rt, "acc": acc})
                # 注入极端值
                rows.append({"subj": s, "cond": cond, "rt": 80.0, "acc": 1})
                rows.append({"subj": s, "cond": cond, "rt": 4500.0, "acc": 1})
        df = pd.DataFrame(rows)
        res = clean_rt_trials(df, "subj", "rt", acc_col="acc", condition_cols=["cond"])
        assert res.retained_trials < res.total_trials
        assert len(res.subject_summary) == 10
        assert "正确率" in res.subject_summary.columns
        assert "保留率" in res.apa_text_zh

        # Hautus log-linear SDT handles extreme 0 FA gracefully
        sdt = compute_sdt(hits=40, misses=0, false_alarms=0, correct_rejections=40)
        assert sdt.d_prime > 3.0 and np.isfinite(sdt.d_prime)
        sdt_df = compute_sdt_dataframe(
            pd.DataFrame([{"sub": "S1", "h": 35, "m": 5, "fa": 4, "cr": 36}]),
            "h", "m", "fa", "cr", subject_col="sub",
        )
        assert len(sdt_df) == 1 and float(sdt_df.iloc[0]["d'"]) > 1.5

    def test_anova_sphericity_simple_effects_and_power(self):
        rng = np.random.default_rng(19)
        n = 40
        subj = rng.normal(0, 5, n)
        rm_df = pd.DataFrame({
            "T1": 50 + subj + rng.normal(0, 2, n),
            "T2": 54 + subj + rng.normal(0, 2, n),
            "T3": 60 + subj + rng.normal(0, 6, n),
        })
        rm_res = repeated_measures_anova(rm_df, ["T1", "T2", "T3"])
        assert rm_res.sphericity is not None
        assert 0.5 <= rm_res.sphericity["eps_gg"] <= rm_res.sphericity["eps_hf"] <= 1.0

        # Two-way ANOVA with strong interaction triggers simple_effects
        tw_rows = []
        for a in ("A1", "A2"):
            for b in ("B1", "B2"):
                mu = 10 if (a == "A1" and b == "B1") else (20 if (a == "A1" and b == "B2") else (20 if (a == "A2" and b == "B1") else 10))
                for v in rng.normal(mu, 2.0, 25):
                    tw_rows.append({"A": a, "B": b, "Y": v})
        tw_res = two_way_anova(pd.DataFrame(tw_rows), "Y", "A", "B")
        assert tw_res.simple_effects is not None and not tw_res.simple_effects.empty

        # Power: multiple regression, MC mediation, sensitivity curve
        pr = solve_n_for_multiple_regression(f2=0.15, n_predictors=4, power=0.80, alpha=0.05)
        assert pr.solved is True and 60 <= pr.required_n <= 110
        mc = estimate_mediation_power_mc(a=0.4, b=0.4, n=180, n_sims=120, n_boot=120, seed=42)
        assert mc["power"] > 0.70
        curve = power_sensitivity_curve("multiple_regression", [0.05, 0.15, 0.35], df=3)
        assert len(curve) == 3 and curve.iloc[0]["所需总样本量 N"] > curve.iloc[2]["所需总样本量 N"]


class TestLongitudinalModels:
    def test_clpm_riclpm_and_lgcm(self):
        rng = np.random.default_rng(123)
        n = 260
        ri_x = rng.normal(0, 0.7, n)
        ri_y = 0.4 * ri_x + rng.normal(0, 0.6, n)
        wx1 = rng.normal(0, 1, n)
        wy1 = 0.2 * wx1 + rng.normal(0, 1, n)
        wx2 = 0.45 * wx1 + 0.25 * wy1 + rng.normal(0, 0.7, n)
        wy2 = 0.45 * wy1 + 0.30 * wx1 + rng.normal(0, 0.7, n)
        wx3 = 0.45 * wx2 + 0.25 * wy2 + rng.normal(0, 0.7, n)
        wy3 = 0.45 * wy2 + 0.30 * wx2 + rng.normal(0, 0.7, n)
        df = pd.DataFrame({
            "X1": ri_x + wx1, "X2": ri_x + wx2, "X3": ri_x + wx3,
            "Y1": ri_y + wy1, "Y2": ri_y + wy2, "Y3": ri_y + wy3,
        })

        clpm = cross_lagged_panel_model(df, ["X1", "X2", "X3"], ["Y1", "Y2", "Y3"], random_intercept=False)
        assert clpm.subtype == "CLPM" and not clpm.path_table.empty
        assert "SRMR" in clpm.fit_indices

        riclpm = cross_lagged_panel_model(df, ["X1", "X2", "X3"], ["Y1", "Y2", "Y3"], random_intercept=True)
        assert riclpm.subtype == "RI-CLPM" and not riclpm.path_table.empty

        # LGCM
        i_lat = rng.normal(5.0, 1.0, n)
        s_lat = rng.normal(0.8, 0.4, n)
        lg_df = pd.DataFrame({
            "T1": i_lat + 0 * s_lat + rng.normal(0, 0.5, n),
            "T2": i_lat + 1 * s_lat + rng.normal(0, 0.5, n),
            "T3": i_lat + 2 * s_lat + rng.normal(0, 0.5, n),
            "T4": i_lat + 3 * s_lat + rng.normal(0, 0.5, n),
        })
        lgcm = latent_growth_curve_model(lg_df, ["T1", "T2", "T3", "T4"])
        assert lgcm.subtype == "LGCM"
        assert lgcm.growth_params is not None
        mean_s = float(lgcm.growth_params.iloc[1]["估计值"])
        assert 0.5 < mean_s < 1.1

        # Runner integration
        out_lg = run_analysis(lg_df, AnalysisPlan(test_type="lgcm", dependent_vars=["T1", "T2", "T3", "T4"]))
        assert not [e for e in out_lg["errors"] if e["severity"] == "error"]
        card_lg = build_card_from_output(out_lg)
        assert "LGCM" in card_lg.apa_text
        assert len(generate_tables_from_card({"method": "lgcm", "result": out_lg["result"]})) >= 1
