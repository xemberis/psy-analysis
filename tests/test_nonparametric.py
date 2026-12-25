"""测试非参数检验模块"""
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from src.analysis.nonparametric import (
    mann_whitney, wilcoxon_signed_rank, kruskal_wallis, friedman_test,
    NonParamResult,
)


def test_mann_whitney_basic():
    """Mann-Whitney U 基本测试"""
    df = pd.DataFrame({
        "score": [3, 4, 5, 4, 6, 7, 8, 7, 9, 8],
        "group": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
    })
    result = mann_whitney(df, "score", "group")
    assert isinstance(result, NonParamResult)
    assert result.test_type == "mann_whitney"
    assert result.p_value is not None
    assert 0 <= result.effect_size <= 1
    assert result.group_stats is not None


def test_mann_whitney_small_tied_samples_use_exact_label_permutation():
    # There are 252 ways to assign five of ten subjects to A. Four or five
    # ones in A occur in (25 + 1) assignments, so the two-sided p is 52/252.
    frame = pd.DataFrame({
        "score": [1, 1, 1, 1, 2, 1, 2, 2, 2, 2],
        "group": ["A"] * 5 + ["B"] * 5,
    })
    result = mann_whitney(frame, "score", "group")

    assert result.statistic == 5
    assert result.p_value == round(52 / 252, 4)
    assert "精确置换" in result.warning


def test_mann_whitney_explicit_asymptotic_request_is_not_overridden():
    first, second = [1, 2, 3, 4], [5, 6, 7, 8]
    frame = pd.DataFrame({"score": first + second, "group": ["A"] * 4 + ["B"] * 4})

    assert mann_whitney(frame, "score", "group").p_value == round(2 / 70, 4)
    result = mann_whitney(frame, "score", "group", exact=False)
    assert result.p_value == round(mannwhitneyu(first, second, method="asymptotic").pvalue, 4)
    assert "渐近" in result.warning


def test_mann_whitney_ties_with_many_allocations_use_labeled_asymptotic_p():
    first, second = [1] * 7 + [2] * 2, [1] * 3 + [2] * 6
    frame = pd.DataFrame({"score": first + second, "group": ["A"] * 9 + ["B"] * 9})

    # 18 choose 9 = 48,620 assignments exceeds the exact permutation limit.
    result = mann_whitney(frame, "score", "group", exact=True)
    assert result.p_value == round(mannwhitneyu(first, second, method="asymptotic").pvalue, 4)
    assert "同秩校正" in result.warning


def test_wilcoxon_basic():
    """Wilcoxon 符号秩检验基本测试"""
    df = pd.DataFrame({
        "pre": [10, 12, 15, 11, 13, 14, 10, 12],
        "post": [8, 10, 12, 10, 11, 12, 9, 11],
    })
    result = wilcoxon_signed_rank(df, "pre", "post")
    assert isinstance(result, NonParamResult)
    assert result.test_type == "wilcoxon"
    assert result.p_value is not None
    assert result.group_stats is not None


def test_kruskal_wallis_basic():
    """Kruskal-Wallis H 检验基本测试"""
    np.random.seed(42)
    df = pd.DataFrame({
        "score": np.concatenate([
            np.random.normal(10, 2, 20),
            np.random.normal(12, 2, 20),
            np.random.normal(8, 2, 20),
        ]),
        "group": ["A"] * 20 + ["B"] * 20 + ["C"] * 20,
    })
    result = kruskal_wallis(df, "score", "group")
    assert isinstance(result, NonParamResult)
    assert result.test_type == "kruskal_wallis"
    assert result.p_value is not None


def test_friedman_basic():
    """Friedman 检验基本测试"""
    np.random.seed(42)
    df = pd.DataFrame({
        "t1": np.random.normal(10, 2, 30),
        "t2": np.random.normal(9, 2, 30),
        "t3": np.random.normal(8, 2, 30),
    })
    result = friedman_test(df, ["t1", "t2", "t3"])
    assert isinstance(result, NonParamResult)
    assert result.test_type == "friedman"
    assert result.p_value is not None
    assert 0 <= result.effect_size <= 1
