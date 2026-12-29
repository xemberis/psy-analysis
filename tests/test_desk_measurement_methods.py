"""Small independent measurement examples through the public desk adapter."""

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.desk.measurement_methods import analyze, catalog


def execute(method, df, variables, groups=None, **options):
    out = analyze(
        df,
        {
            "method": method,
            "variables": variables,
            "groups": groups or [],
            "options": options,
        },
    )
    json.dumps(out, allow_nan=False)
    assert out["title"] and isinstance(out["n"], int)
    assert isinstance(out["settings"], dict)
    return out


def table(out, index=0):
    t = out["tables"][index]
    return [dict(zip(t["columns"], row)) for row in t["rows"]]


def latent_data():
    rng = np.random.default_rng(512)
    latent = rng.normal(size=(120, 2))
    return pd.DataFrame(
        {
            f"q{i + 1}": latent[:, i // 3] + rng.normal(scale=0.5, size=120)
            for i in range(6)
        }
    )


def test_catalog_is_lightweight_and_all_methods_have_explicit_inputs():
    expected = {
        "ave_cr",
        "cohens_kappa",
        "common_method_bias",
        "composite_reliability",
        "criterion_validity",
        "cvi",
        "discriminant_validity",
        "fleiss_kappa",
        "icc",
        "known_groups_validity",
        "test_retest",
    }
    assert {m["id"] for m in catalog()} == expected
    assert all(isinstance(m["fields"], list) and m["description"] for m in catalog())
    check = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys;from src.desk.measurement_methods import catalog;catalog();assert 'pandas' not in sys.modules;assert 'semopy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr


def test_cohen_unweighted_matches_hand_computed_contingency():
    # 8/10 observed agreements, chance agreement .5 -> kappa .6.
    df = pd.DataFrame(
        {"r1": ["A"] * 5 + ["B"] * 5, "r2": ["A"] * 4 + ["B", "A"] + ["B"] * 4}
    )
    out = execute("cohens_kappa", df, list(df))
    assert out["n"] == 10 and out["unit"] == "评分对象"
    assert out["statistics"]["kappa"] == pytest.approx(0.6)
    assert "区间下限" in table(out)[0]


def test_weighted_kappa_requires_order_and_preserves_labels():
    df = pd.DataFrame({"a": ["低", "中", "高"] * 4, "b": ["低", "高", "高"] * 4})
    with pytest.raises(ValueError, match="等级顺序"):
        execute("cohens_kappa", df, list(df), weights="linear")
    out = execute(
        "cohens_kappa",
        df,
        list(df),
        weights="linear",
        category_order=["低", "中", "高"],
    )
    assert -1 <= out["statistics"]["kappa"] <= 1


def test_fleiss_matches_hand_computed_agreement_and_has_no_ci():
    patterns = ["000"] * 3 + ["111"] * 3 + ["001", "011", "001", "011"]
    df = pd.DataFrame([list(x) for x in patterns], columns=["a", "b", "c"])
    out = execute("fleiss_kappa", df, list(df))
    assert out["statistics"]["kappa"] == pytest.approx(7 / 15)
    assert table(out)[0]["区间下限"] is None
    assert any("点估计" in w for w in out["warnings"])


def test_icc1_matches_hand_anova_components():
    df = pd.DataFrame({"a": [1.0, 2.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 6.0]})
    # MS_between=6.125, MS_within=.375, rho=(6.125-.375)/(6.125+.375).
    out = execute("icc", df, list(df), icc_type="ICC1")
    assert out["statistics"]["icc"] == pytest.approx(23 / 26)
    assert table(out)[0]["模型"] == "ICC1"


def test_retest_pairwise_rows_complete_n_and_perfect_positive_affine_relation():
    df = pd.DataFrame(
        {"pre": np.arange(12, dtype=float), "post": np.arange(12) * 2 + 5.0}
    )
    df.loc[0, "post"] = np.inf
    out = execute("test_retest", df, list(df))
    assert out["n"] == 11 and out["preprocessing"]["excluded_n"] == 1
    assert out["statistics"]["r"] == pytest.approx(1)
    assert any("绝对一致" in w for w in out["warnings"])
    with pytest.raises(ValueError, match="缺失"):
        execute("test_retest", df, list(df), missing="error")


def test_criterion_uses_last_column_as_criterion_and_complete_item_total():
    x = np.arange(12, dtype=float)
    df = pd.DataFrame({"q1": x, "q2": x + 1, "criterion": 3 * x + 2})
    out = execute("criterion_validity", df, list(df), criterion_kind="predictive")
    assert out["n"] == 12 and out["statistics"]["r"] == pytest.approx(1)
    assert table(out)[0]["效标"] == "criterion"
    assert table(out)[0]["题项数"] == 2


def test_known_groups_welch_statistic_keeps_signed_group_order_and_drops_blank_group():
    df = pd.DataFrame(
        {
            "item": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 999.0],
            "group": ["A"] * 3 + ["B"] * 3 + [" "],
        }
    )
    out = execute("known_groups_validity", df, ["item"], ["group"])
    assert out["n"] == 6 and out["preprocessing"]["excluded_n"] == 1
    assert out["statistics"]["statistic"] == pytest.approx(-math.sqrt(13.5))
    assert out["statistics"]["effect_size"] == pytest.approx(-3)
    assert [r["有效人数"] for r in table(out, 1)] == [3, 3]


def test_cvi_counts_items_and_experts_separately_with_unrounded_ratios():
    df = pd.DataFrame([[4, 3, 2], [4, 4, 4], [1, 2, 3]], columns=["e1", "e2", "e3"])
    out = execute("cvi", df, list(df))
    assert out["n"] == 3 and out["unit"] == "题目"
    assert out["statistics"]["experts"] == 3
    assert out["statistics"]["s_cvi_ave"] == pytest.approx(2 / 3)
    assert out["statistics"]["s_cvi_ua"] == pytest.approx(1 / 3)
    assert table(out, 1)[0]["I-CVI"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", [0, 5, 2.5, np.nan, np.inf, True])
def test_cvi_rejects_invalid_expert_ratings(value):
    df = pd.DataFrame([[value, 3, 4]], columns=["a", "b", "c"])
    with pytest.raises(ValueError):
        execute("cvi", df, list(df))


def test_given_loadings_ave_cr_match_manual_formula_and_are_not_person_count():
    df = pd.DataFrame(
        {"factor": ["F"] * 3, "item": ["q1", "q2", "q3"], "loading": [0.8, 0.7, 0.9]}
    )
    out = execute("ave_cr", df, list(df), input_mode="loadings")
    assert out["n"] == 3 and out["unit"] == "题项载荷"
    row = table(out)[0]
    assert row["AVE"] == pytest.approx(1.94 / 3)
    assert row["CR"] == pytest.approx(5.76 / 6.82)
    assert any("不是原模型被试数" in w for w in out["warnings"])


def test_raw_items_cfa_and_separate_single_factor_cr_really_fit():
    df = latent_data()
    factors = {"F1": ["q1", "q2", "q3"], "F2": ["q4", "q5", "q6"]}
    out = execute("ave_cr", df, list(df), factor_structure=factors)
    assert out["n"] == 120 and len(table(out)) == 2
    assert all(0 < r["AVE"] < 1 and 0 < r["CR"] < 1 for r in table(out))
    cr = execute("composite_reliability", df, list(df), factor_structure=factors)
    assert cr["n"] == 120 and len(table(cr)) == 2
    assert any("不是联合 CFA" in w for w in cr["warnings"])
    assert all(0 < r["CR"] < 1 for r in table(cr))


def test_htmt_orthogonal_blocks_and_harman_independent_items():
    x = np.tile([1.0, -1.0, 1.0, -1.0], 10)
    y = np.tile([1.0, 1.0, -1.0, -1.0], 10)
    z = x * y
    df = pd.DataFrame({"a": x, "b": x, "c": y, "d": y})
    out = execute(
        "discriminant_validity",
        df,
        list(df),
        factor_structure={"F1": ["a", "b"], "F2": ["c", "d"]},
    )
    assert table(out)[0]["HTMT"] == pytest.approx(0)
    separate = pd.DataFrame({"x": x, "y": y, "z": z})
    cmv = execute("common_method_bias", separate, list(separate))
    assert cmv["statistics"]["first_factor_percent"] == pytest.approx(100 / 3)
    assert any("不能证明不存在" in w for w in cmv["warnings"])


def test_fornell_larcker_checks_exact_input_and_uses_factor_unit():
    out = execute(
        "discriminant_validity",
        pd.DataFrame(),
        [],
        criterion="fornell_larcker",
        ave={"F1": 0.64, "F2": 0.49},
        factor_correlations={"F1": {"F1": 1, "F2": 0.3}, "F2": {"F1": 0.3, "F2": 1}},
    )
    assert out["n"] == 2 and out["unit"] == "因子"
    assert out["statistics"]["passed"] is True
    assert table(out)[0]["√AVE B"] == pytest.approx(0.7)


def test_ulmc_option_runs_a_real_model_and_reports_comparison():
    df = latent_data()
    out = execute(
        "common_method_bias",
        df,
        list(df),
        cmv_method="ulmc",
        factor_structure={"F1": ["q1", "q2", "q3"], "F2": ["q4", "q5", "q6"]},
    )
    assert out["n"] == 120
    assert len(out["tables"]) == 2
    assert len(table(out, 1)) == 3
    assert "不能证明不存在" in out["warnings"][0]


def test_failed_requested_ulmc_does_not_silently_report_harman_success(monkeypatch):
    from src.analysis import cmv

    original = cmv.common_method_bias

    def missing_fit(*args, **kwargs):
        result = original(args[0], args[1], None)
        result.ulmc_performed = False
        return result

    monkeypatch.setattr(cmv, "common_method_bias", missing_fit)
    df = latent_data()
    with pytest.raises(ValueError, match="ULMC 模型未成功"):
        execute(
            "common_method_bias",
            df,
            list(df),
            cmv_method="ulmc",
            factor_structure={"F1": ["q1", "q2", "q3"], "F2": ["q4", "q5", "q6"]},
        )


@pytest.mark.parametrize("loading", [1.0, 1.1, -0.5, np.inf, np.nan])
def test_loading_input_rejects_boundary_negative_and_nonfinite_values(loading):
    df = pd.DataFrame(
        {"factor": ["F"] * 3, "item": ["a", "b", "c"], "loading": [0.7, 0.8, loading]}
    )
    with pytest.raises(ValueError):
        execute("ave_cr", df, list(df), input_mode="loadings")


def test_defaults_are_recorded_for_reproducibility_and_source_is_unchanged():
    df = pd.DataFrame({"a": [1.0, 2.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 6.0]})
    before = df.copy(deep=True)
    out = execute("icc", df, list(df))
    assert out["settings"]["confidence"] == 0.95
    assert out["settings"]["icc_type"] == "ICC2"
    assert out["settings"]["missing"] == "listwise"
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize(
    "options",
    [
        {"factor_structure": {"F1": ["q1", "q2"], "F2": ["q2", "q3"]}},
        {"factor_structure": {"F1": ["q1", "q2"]}},
        {"factor_structure": {"F1": ["q1", "missing"]}},
    ],
)
def test_factor_mapping_must_cover_selected_items_without_overlap(options):
    with pytest.raises(ValueError):
        execute("composite_reliability", latent_data(), ["q1", "q2", "q3"], **options)


def test_invalid_model_parameters_and_zero_variance_fail_explicitly():
    with pytest.raises(ValueError, match="置信水平"):
        execute(
            "icc",
            pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]}),
            ["a", "b"],
            confidence=True,
        )
    with pytest.raises(ValueError, match="不支持参数"):
        execute(
            "icc",
            pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]}),
            ["a", "b"],
            unknown=True,
        )
    with pytest.raises(ValueError, match="没有变异"):
        execute(
            "test_retest", pd.DataFrame({"a": [1] * 12, "b": range(12)}), ["a", "b"]
        )
    with pytest.raises(ValueError, match="对称"):
        execute(
            "discriminant_validity",
            pd.DataFrame(),
            [],
            criterion="fornell_larcker",
            ave={"F1": 0.5, "F2": 0.5},
            factor_correlations={
                "F1": {"F1": 1, "F2": 0.8},
                "F2": {"F1": 0.3, "F2": 1},
            },
        )
