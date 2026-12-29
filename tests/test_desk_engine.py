import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, catalog, generate_code


def plan(method, variables, groups=None, **options):
    return dict(
        method=method, variables=variables, groups=groups or [], options=options
    )


def table(result, title):
    found = next(t for t in result["tables"] if t["title"] == title)
    return pd.DataFrame(found["rows"], columns=found["columns"])


def test_core_catalog_has_real_configuration_fields():
    entries = {v["id"]: v for v in catalog()}
    assert {
        "descriptive",
        "pearson",
        "spearman",
        "regression",
        "ttest",
        "paired_ttest",
        "anova",
        "reliability",
    } <= entries.keys()
    assert entries["regression"]["min_vars"] == 2
    assert entries["ttest"]["group_count"] == 1
    assert next(f for f in entries["cfa"]["fields"] if f["key"] == "factor_structure")[
        "required"
    ]
    json.dumps(entries, ensure_ascii=False, allow_nan=False)


def test_pearson_literal_reference_and_selected_columns_only():
    # x=[1,2,3,4,5], y=[2,1,4,3,5], covariance=2, variances=2.5 => r=.8.
    df = pd.DataFrame(
        {"x": [1, 2, 3, 4, 5], "y": [2, 1, 4, 3, 5], "unselected": [None] * 5}
    )
    before = df.copy(deep=True)
    result = analyze(df, plan("pearson", ["x", "y"]))
    corr = table(result, "相关矩阵 (r)")
    assert float(corr.iloc[0, 2]) == pytest.approx(0.8, abs=1e-12)
    assert result["n"] == 5
    assert result["n_range"] == [5, 5]
    pd.testing.assert_frame_equal(df, before)
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_spearman_and_pairwise_sample_sizes():
    df = pd.DataFrame(
        {"x": [1, 2, 3, 4, 5], "y": [2, 1, 4, 3, 5], "z": [2, None, None, 8, 9]}
    )
    result = analyze(df, plan("spearman", ["x", "y", "z"], missing_strategy="pairwise"))
    assert result["n_range"] == [3, 5]
    assert result["n"] == 5
    assert any("逐对" in text for text in result["warnings"])
    matrix = table(result, "相关矩阵 (ρ)")
    assert matrix.iloc[0, 2] == pytest.approx(0.8)


def test_regression_is_aggregate_and_matches_ols_reference():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [3, 4, 8, 7, 11, 12],
            "private_id": [f"secret-{i}" for i in range(6)],
        }
    )
    result = analyze(df, plan("regression", ["y", "x"]))
    # Centered OLS slope=(190-21*45/6)/17.5=32.5/17.5.
    coefficients = table(result, "回归系数")
    assert result["n"] == 6
    assert any(
        abs(float(v) - 32.5 / 17.5) < 0.00051
        for col in coefficients
        for v in pd.to_numeric(coefficients[col], errors="coerce").dropna()
    )
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert "secret-" not in encoded
    assert "high_influence_cases" not in encoded
    assert "diagnostics" not in result


def test_paired_t_and_missing_samples_use_matching_pairs():
    df = pd.DataFrame({"pre": [2, 4, 6, 8, 10, None], "post": [1, 2, 5, 6, 6, 5]})
    result = analyze(df, plan("paired_ttest", ["pre", "post"], confidence=0.9))
    # Differences [1,2,1,2,4], mean=2, sample SD=sqrt(1.5).
    assert result["n"] == 5
    assert result["statistics"]["t_statistic"] == pytest.approx(
        2 / (math.sqrt(1.5) / math.sqrt(5)), abs=0.00051
    )
    assert result["settings"]["confidence_level"] == 0.9


def test_independent_t_and_anova_use_explicit_groups():
    df = pd.DataFrame(
        {"score": [1, 2, 3, 4, 5, 6, 7, 8], "group": ["A"] * 4 + ["B"] * 4}
    )
    result = analyze(df, plan("ttest", ["score"], ["group"]))
    assert result["n"] == 8
    assert abs(result["statistics"]["t_statistic"]) == pytest.approx(
        math.sqrt(19.2), abs=0.00051
    )
    anova = analyze(df, plan("anova", ["score"], ["group"]))
    ftable = table(anova, "方差分析表")
    assert any(
        abs(float(v) - 19.2) < 1e-6
        for col in ftable
        for v in pd.to_numeric(ftable[col], errors="coerce").dropna()
    )


def test_alpha_complete_case_and_literal_alpha_reference():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 1, 4, 3, 5]})
    result = analyze(df, plan("reliability", ["a", "b"]))
    # Two equal-variance items with r=.8: standardized and raw alpha=2r/(1+r).
    assert result["n"] == 5
    assert result["statistics"]["estimate"] == pytest.approx(8 / 9)


def test_descriptive_returns_column_counts_and_no_raw_records():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 5, 8, 11]})
    result = analyze(df, plan("descriptive", ["x", "y"]))
    desc = table(result, "描述统计")
    assert desc.iloc[0]["M"] == 2.5
    assert result["n"] == 4
    assert len(desc) == 2


@pytest.mark.parametrize(
    "spec,match",
    [
        (plan("pearson", ["x", "x"]), "重复"),
        (plan("regression", ["x", "y"], confidence=0.9), "95%"),
        (plan("ttest", ["x"]), "分组"),
        (plan("pearson", ["x", "missing"]), "缺少列"),
        (plan("pearson", ["x", "y"], equal_var=True), "无法应用"),
        (plan("cfa", ["x", "y", "z"]), "factor_structure"),
        (plan("anova", ["x"], ["group"], missing_strategy="pairwise"), "逐对"),
    ],
)
def test_invalid_plans_rejected_before_calculation(spec, match):
    with pytest.raises(ValueError, match=match):
        analyze(
            pd.DataFrame(
                {
                    "x": [1, 2, 3],
                    "y": [1, 3, 2],
                    "z": [3, 2, 1],
                    "group": ["a", "b", "a"],
                }
            ),
            spec,
        )


def test_malformed_numeric_values_are_not_silently_dropped():
    with pytest.raises(ValueError, match="非数值"):
        analyze(
            pd.DataFrame({"x": [1, 2, "bad"], "y": [1, 3, 2]}),
            plan("pearson", ["x", "y"]),
        )


def test_python_code_is_valid_and_r_code_discloses_scope():
    spec = plan("pearson", ["a'", "中文"])
    compile(generate_code(spec, "python"), "reproduce.py", "exec")
    assert "尚未逐方法验证" in generate_code(spec, "r")
    with pytest.raises(ValueError, match="语言"):
        generate_code(spec, "javascript")


def test_partial_correlation_uses_control_column():
    df = pd.DataFrame(
        {
            "x": [1, 3, 2, 5, 8, 4, 6, 7],
            "y": [2, 1, 4, 8, 6, 3, 7, 5],
            "z": [1, 2, 3, 4, 2, 1, 4, 3],
        }
    )
    out = analyze(df, plan("partial_corr", ["x", "y"], covariates=["z"]))
    # Independent residualization against intercept and z.
    design = np.column_stack([np.ones(len(df)), df.z])
    rx = df.x - design @ np.linalg.lstsq(design, df.x, rcond=None)[0]
    ry = df.y - design @ np.linalg.lstsq(design, df.y, rcond=None)[0]
    expected = float(np.corrcoef(rx, ry)[0, 1])
    pairs = table(out, "逐对相关结果")
    assert out["n"] == 8
    assert any(
        abs(float(v) - expected) < 0.00051
        for col in pairs
        for v in pd.to_numeric(pairs[col], errors="coerce").dropna()
    )


def test_categorical_table_does_not_fall_back_to_descriptive():
    df = pd.DataFrame(
        {
            "a": ["a", "a", "a", "b", "b", "b", "b", "b"],
            "b": ["yes", "yes", "no", "yes", "no", "no", "no", "no"],
        }
    )
    out = analyze(df, plan("chi_square", ["a", "b"]))
    assert out["canonical_method_id"] == "chi_square"
    assert table(out, "列联表").shape == (2, 3)
    assert out["n"] == 8
    assert out["statistics"]["p_value"] == pytest.approx(
        stats.chi2_contingency([[2, 1], [1, 4]], correction=True).pvalue, abs=0.00051
    )


def test_anova_n_excludes_missing_group_labels():
    df = pd.DataFrame(
        {"x": [1, 2, 3, 4, 6, 8, 9], "g": ["a", "a", "a", "b", "b", "b", None]}
    )
    out = analyze(df, plan("anova", ["x"], ["g"]))
    assert out["n"] == 6


@pytest.mark.parametrize(
    "method,variables,groups",
    [
        ("one_sample_ttest", ["x"], []),
        ("welch_anova", ["x"], ["group"]),
        ("mann_whitney", ["x"], ["group"]),
        ("wilcoxon", ["x", "y"], []),
        ("kruskal_wallis", ["x"], ["group"]),
        ("friedman", ["x", "y", "z"], []),
    ],
)
def test_additional_common_methods_return_valid_aggregate_tables(
    method, variables, groups
):
    df = pd.DataFrame(
        {
            "x": [1, 3, 2, 5, 8, 4, 6, 7],
            "y": [2, 1, 4, 8, 6, 3, 7, 5],
            "z": [1, 2, 3, 4, 2, 1, 4, 3],
            "group": ["a"] * 4 + ["b"] * 4,
        }
    )
    out = analyze(df, plan(method, variables, groups))
    assert out["n"] == 8
    assert out["tables"]
    assert out["summary"].strip()
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize(
    "method,variables,groups,options",
    [
        ("logistic", ["binary", "x"], [], {}),
        ("moderation", ["x", "y", "z"], [], {}),
        ("mediation", ["x", "y", "z"], [], {"n_bootstrap": 100}),
        ("ancova", ["x"], ["group"], {"covariates": ["y"]}),
        ("omega", ["x", "y", "z"], [], {"n_bootstrap": 100}),
        (
            "cfa",
            ["x", "y", "z", "u", "v", "w"],
            [],
            {"factor_structure": {"F1": ["x", "y", "z"], "F2": ["u", "v", "w"]}},
        ),
    ],
)
def test_advanced_adapters_complete_on_synthetic_data(
    method, variables, groups, options
):
    rng = np.random.default_rng(91)
    x = rng.normal(size=65)
    y = 0.5 * x + rng.normal(size=65)
    z = 0.5 * y + rng.normal(size=65)
    df = pd.DataFrame(
        dict(
            x=x,
            y=y,
            z=z,
            u=x + rng.normal(size=65),
            v=y + rng.normal(size=65),
            w=z + rng.normal(size=65),
            binary=[i % 2 for i in range(65)],
            group=["a" if i % 2 else "b" for i in range(65)],
        )
    )
    out = analyze(df, plan(method, variables, groups, **options))
    assert out["n"] == 65
    assert out["tables"]
    assert out["summary"].strip()
    assert "diagnostics" not in json.dumps(out, ensure_ascii=False, allow_nan=False)


def test_efa_discloses_sample_size_requirement():
    entry = next(m for m in catalog() if m["id"] == "efa")
    assert "100" in entry["description"]
    df = pd.DataFrame(
        np.random.default_rng(7).normal(size=(12, 3)), columns=["a", "b", "c"]
    )
    with pytest.raises(ValueError, match="样本量不足"):
        analyze(df, plan("efa", ["a", "b", "c"]))


def test_fixed_meta_analysis_matches_inverse_variance_reference():
    df = pd.DataFrame({"effect": [0.2, 0.4, 0.6], "se": [0.1, 0.1, 0.1]})
    out = analyze(df, plan("meta", ["effect", "se"], meta_model="fixed"))
    assert out["n"] == 3
    assert out["unit"] == "项研究"
    assert out["statistics"]["pooled_effect"] == pytest.approx(0.4)
    assert out["statistics"]["pooled_se"] == pytest.approx(0.1 / math.sqrt(3))
    assert out["statistics"]["q_statistic"] == pytest.approx(8)
    assert len(table(out, "纳入研究与权重")) == 3
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("bad", [0, -0.1, float("nan")])
def test_meta_analysis_rejects_invalid_uncertainty(bad):
    df = pd.DataFrame({"effect": [0.2, 0.4], "se": [0.1, bad]})
    with pytest.raises(ValueError):
        analyze(df, plan("meta", ["effect", "se"]))


def test_signal_detection_is_explicitly_pooled_counts():
    df = pd.DataFrame({"h": [20, 20], "m": [5, 5], "fa": [5, 5], "cr": [20, 20]})
    out = analyze(df, plan("sdt", ["h", "m", "fa", "cr"]))
    expected = 2 * stats.norm.ppf(40.5 / 51)
    assert out["n"] == 2
    assert out["unit"] == "频数记录"
    assert out["statistics"]["d_prime"] == pytest.approx(expected, abs=0.000051)
    assert out["statistics"]["criterion_c"] == 0
    assert any("参与者" in x for x in out["warnings"])
    assert "log-linear" in generate_code(plan("sdt", ["h", "m", "fa", "cr"]), "r")


def test_signal_detection_rejects_fractional_or_missing_counts():
    for value in [-1, 0.5, None]:
        with pytest.raises(ValueError, match="整数"):
            analyze(
                pd.DataFrame({"h": [value], "m": [5], "fa": [5], "cr": [20]}),
                plan("sdt", ["h", "m", "fa", "cr"]),
            )


def test_classic_cross_lagged_paths_match_independent_shifted_ols():
    rng = np.random.default_rng(533)
    x = rng.normal(size=70)
    y = rng.normal(size=70)
    x2 = 0.6 * x + 0.2 * y + rng.normal(size=70)
    y2 = 0.4 * y + 0.15 * x + rng.normal(size=70)
    df = pd.DataFrame(dict(x=x, y=y, x2=x2, y2=y2))
    out = analyze(df, plan("clpm", list(df), x_waves=["x", "x2"], y_waves=["y", "y2"]))
    A = np.column_stack([np.ones(70), x, y])
    expected = np.linalg.lstsq(A, y2, rcond=None)[0][1]
    paths = table(out, "纵向路径")
    assert float(paths.loc[paths["路径"] == "x → y2", "B"].iloc[0]) == pytest.approx(
        expected, rel=1e-9
    )
    assert out["n"] == 70
    assert any("不能直接作个体内因果解释" in w for w in out["warnings"])


def test_longitudinal_maps_must_cover_selected_columns():
    df = pd.DataFrame(np.ones((35, 4)), columns=["x1", "y1", "x2", "y2"])
    with pytest.raises(ValueError, match="完整覆盖"):
        analyze(
            df, plan("clpm", list(df), x_waves=["x1", "x2"], y_waves=["y1", "wrong"])
        )


def test_hlm_reports_real_mixed_model_without_per_group_random_effects():
    rng = np.random.default_rng(64)
    x = rng.normal(size=120)
    g = np.repeat(np.arange(12), 10)
    y = 2 + 0.7 * x + np.repeat(rng.normal(scale=3, size=12), 10) + rng.normal(size=120)
    out = analyze(
        pd.DataFrame(dict(y=y, x=x, group=g)), plan("hlm", ["y", "x"], ["group"])
    )
    assert out["n"] == 120
    assert out["statistics"]["n_groups"] == 12
    assert "成功收敛" in out["summary"]
    assert table(out, "固定效应估计").shape[0] == 2
    assert not any(t["title"] == "随机效应" for t in out["tables"])
    json.dumps(out, allow_nan=False)


def test_growth_model_keeps_explicit_unequal_times_and_linear_mean():
    rng = np.random.default_rng(38)
    noise = rng.normal(size=(70, 6))
    noise -= noise.mean(axis=0)
    times = [0, 1, 3, 5]
    df = pd.DataFrame(
        {
            f"w{i}": 2
            + 0.5 * t
            + noise[:, 0]
            + 0.2 * t * noise[:, 1]
            + 0.4 * noise[:, i + 2]
            for i, t in enumerate(times)
        }
    )
    out = analyze(df, plan("lgcm", list(df), time_scores=times, confidence=0.9))
    growth = table(out, "增长参数")
    slope = growth.loc[growth["参数"] == "线性变化率均值 (Mean S)", "估计值"].iloc[0]
    assert float(slope) == pytest.approx(0.5, abs=1e-7)
    assert out["n"] == 70
    assert out["settings"]["longitudinal_waves"][0]["time_scores"] == times
    assert "90%" in out["summary"]
