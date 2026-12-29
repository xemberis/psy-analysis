"""Verify the answers against actual ANOVA outputs, including missing comparisons."""
import pandas as pd
import pytest
from scipy.linalg import hadamard

from src.analysis.anova import one_way_anova, welch_anova, two_way_anova, repeated_measures_anova
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown


def report(kind, result):
    items = generate_defense_qa(None, dict(test_type=kind, result=result), dict(sample_size=9999))
    assert {"method", "data", "effect", "infer"} <= {item.category for item in items[:4]}
    md = render_qa_as_markdown(items)
    for phrase in ("G*Power", "方便抽样", "待补充", "本研究的 Levene 检验显示", "9999 行", "横断面"):
        assert phrase not in md
    return md


def grouped(offsets):
    return pd.DataFrame([(g, g + d) for g in offsets for d in [-2, 0, 1, 2]], columns=["组", "分"])


@pytest.mark.parametrize("kind,fit,method", [
    ("one_way_anova", one_way_anova, "Tukey HSD"),
    ("welch_anova", welch_anova, "Games-Howell"),
])
def test_comparisons_match_real_results(kind, fit, method):
    data = grouped([0, 10, 20, 30])
    r = fit(data, "分", "组")
    md = report(kind, r)
    assert "4 组" in md and "16 行" in md and method in md
    assert "6 项" in md and "6 项小于 .05" in md and "η² =" in md
    assert ("Levene 检验的 p" in md) == (kind == "one_way_anova")
    no = report(kind, fit(grouped([0, 10]), "分", "组"))
    assert "2 组" in no and "没有事后比较表" in no and method not in no
    data["分"] = [-2, 0, 1, 2] * 4
    null = report(kind, fit(data, "分", "组"))
    assert "没有事后比较表" in null and method not in null and "η² = 0.000" in null


def test_partial_table_does_not_prove_all_comparisons():
    result = dict(oneway_stats={"k": 4, "n": 16, "eta2": .00001, "F": 2, "p": .21},
                  post_hoc=pd.DataFrame({"比较": ["a vs b", "a vs c", "a vs d"],
                                         "p (Tukey HSD)": [.049999, .05, float("nan")]}))
    md = report("one_way_anova", result)
    assert "有效 2 项" in md and "1 项小于 .05" in md and "最多 6 对" in md
    assert "η² = 1e-05" in md
    result["post_hoc"] = pd.DataFrame({"比较": ["a vs b"], "p": [.001]})
    md = report("one_way_anova", result)
    assert "Tukey" not in md and "未识别" in md


def test_factorial_separates_both_main_effects_and_interaction():
    frame = pd.DataFrame([(a, b, 20*a*b + d + a) for a in (0, 1) for b in (0, 1)
                          for d in (-2, -1, 0, 1)], columns=["类型", "任务", "分"])
    result = two_way_anova(frame, "分", "类型", "任务")
    md = report("two_way_anova", result)
    assert "类型 × 任务" in md and "16 行" in md and "Holm" in md
    assert "2 项" in md and "1 项小于 .05" in md
    for row in result.factorial_stats[:3]:
        assert f"偏 η² = {row['eta']:.3f}" in md


@pytest.mark.parametrize("kind", ["repeated_anova", "repeated_measures_anova", "rm_anova"])
def test_corrected_p_controls_inference(kind):
    data = pd.DataFrame(hadamard(8)[:, 1:5]*[1., 1., 1., 10.] + [-4.2, 0, 0, 4.2], columns=list("abcd"))
    r = repeated_measures_anova(data, list("abcd"))
    raw = r.table.iloc[0]["p"]
    corrected = r.corrected_table.iloc[0]["校正p"]
    assert raw < .05 < corrected
    md = report(kind, r)
    assert "Greenhouse-Geisser" in md and f"p = {corrected:.4f}" in md and f"p = {raw:.4f}" not in md
    assert "8 名" in md and "4 个水平" in md and "广义 η²" in md


def test_two_levels_no_sphericity_claim():
    r = repeated_measures_anova(pd.DataFrame({"x": [1, 2, 3], "y": [2, 1, 4]}), ["x", "y"])
    md = report("repeated_anova", r)
    assert "两个水平" in md and "无需" in md and "Greenhouse" not in md


@pytest.mark.parametrize("kind", ["one_way_anova", "welch_anova", "repeated_anova", "two_way_anova"])
def test_incomplete_legacy_output(kind):
    md = report(kind, {"effect_size": float("nan"), "assumption_homogeneity": {"passed": False}})
    for fragment in ("3 组", "η² = 0", "已通过", "nan", "Tukey", "Games-Howell", "方差不齐。"):
        assert fragment not in md
    assert "未提供" in md


@pytest.mark.parametrize("sph,correction", [
    ({"passed": False, "p": .02}, None),
    (None, None),
    ({"passed": None}, [{"校正方法": "Greenhouse-Geisser", "校正p": .036}]),
])
def test_lost_correction_never_reverts_to_raw_significance(sph, correction):
    md = report("repeated_anova", {
        "table": [{"df": 3, "F": 3.6, "p": .021}, {"df": 21}],
        "sphericity": sph, "corrected_table": correction,
    })
    assert "p = 0.0210" not in md and "p = 0.0360" not in md
    assert "未提供可核对的 F 和 p" in md


def test_mixed_comparison_columns_never_combined():
    md = report("one_way_anova", {"post_hoc": [
        {"p (Tukey HSD)": .01}, {"p (Games-Howell)": .03},
    ]})
    assert "未识别唯一" in md and "项小于" not in md
