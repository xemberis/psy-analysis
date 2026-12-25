"""合成作答核验 Cronbach α、题项对齐与输出。"""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.reliability import cronbach_alpha
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import chart_frame, run_analysis
from src.output.apa_tables import reliability_table
from src.output.reasoning import TEST_TEMPLATES
from src.parser.intent_resolver import AnalysisPlan


def _run(frame, items, strategy="listwise"):
    plan = AnalysisPlan("cronbach_alpha", dependent_vars=items)
    plan.missing_strategy = strategy
    return run_analysis(frame, plan)


def test_zero_alpha_and_constant_item_are_distinct_from_low_citc():
    output = _run(pd.DataFrame({"A": [5, 5, 5], "B": [0, 1, 2]}), ["A", "B"])
    result = output["result"]
    assert result.alpha == 0
    assert result.item_stats["题总相关(CITC)"].isna().all()
    assert result.item_stats["删除后α"].isna().all()
    assert "无法估计" in result.warning and "建议考虑删除" not in result.warning
    card = build_card_from_output(output)
    assert "α = 0.000" in card.apa_text and "N = 3" in card.apa_text
    assert card.effect_sizes[0]["value"] == 0
    assert "无法估计" in card.to_markdown()
    table = reliability_table(result)
    assert [r["值"] for r in table.rows] == ["0.000", "-", "-"]
    assert "Feldt" in table.note and "bootstrap" not in table.note


@pytest.mark.parametrize("strategy", ["listwise", "pairwise"])
def test_same_finite_cases_for_all_deletions_and_selected_order(strategy):
    frame = pd.DataFrame({"A": [0, 1, 2, 8, 9, 3], "B": [0, 2, 4, 1, 2, 0],
                          "C": ["1", "0", "1", "bad", "-inf", None]})
    original = frame.copy()
    for items in (["A", "B", "C"], ["C", "A", "B"]):
        output = _run(frame, items, strategy)
        result = output["result"]
        assert (result.n_cases, result.alpha) == (3, .643)
        assert output["descriptive"]["题目"].tolist() == items
        stats = result.item_stats.set_index("题目")
        assert stats["题总相关(CITC)"].to_dict() == {"A": .961, "B": .866, "C": 0}
        assert stats["删除后α"].to_dict() == {"A": 0, "B": 0, "C": .889}
        assert "N = 3" in build_card_from_output(output).apa_text
        assert chart_frame(frame, output).index.tolist() == [0, 1, 2]
        if strategy == "listwise":
            assert output["missing_meta"]["rows_removed"] == 3
        else:
            assert "完整作答" in output["missing_meta"]["description_zh"]
    pd.testing.assert_frame_equal(frame, original)


def test_deleting_item_can_leave_constant_sum():
    frame = pd.DataFrame({"A": [0, 1, 2], "B": [2, 1, 0], "C": [0, 1, 2]})
    result = cronbach_alpha(frame, list(frame))
    assert result.alpha == -3
    assert "负值" in TEST_TEMPLATES["cronbach_alpha"]["why"]
    assert result.item_stats["删除后α"].isna().tolist() == [True, False, True]
    assert result.item_stats["题总相关(CITC)"].isna().tolist() == [True, False, True]
    assert [r["值"] for r in reliability_table(result).rows] == ["-3.000", "-", "1.000", "-"]


@pytest.mark.parametrize("items,reason", [(["A", "B"], "总分"), (["A", "A"], "重复"),
                                          (["A", "C"], "完整作答")])
def test_undefined_alpha_is_an_actionable_error(items, reason):
    output = _run(pd.DataFrame({"A": [0, 1], "B": [1, 0], "C": ["1", "bad"]}), items)
    assert output.get("result") is None
    assert any(reason in e["message"] for e in output["errors"] if e["severity"] == "error")
    assert not build_card_from_output(output).effect_sizes


def test_zero_ci_endpoint_is_preserved(monkeypatch):
    import pingouin as pg
    monkeypatch.setattr(pg, "cronbach_alpha", lambda data: (.7, np.array([0., .96])))
    result = cronbach_alpha(pd.DataFrame({"A": [1, 2], "B": [1, 2]}), ["A", "B"])
    assert (result.ci_lower, result.ci_upper) == (0., .96)


def test_imputation_uses_only_finite_numeric_scores_without_changing_source():
    frame = pd.DataFrame({"A": [0, 1, 2], "B": ["0", "inf", "2"]})
    output = _run(frame, ["A", "B"], "mean_imputation")
    assert output["missing_meta"]["imputed_cells"] == {"B": 1}
    assert chart_frame(frame, output)["B"].tolist() == [0, 1, 2]
    assert frame["B"].iloc[1] == "inf"
    assert output["result"].alpha == 1


def test_legacy_deleted_item_markers_export_as_unavailable():
    result = cronbach_alpha(pd.DataFrame({"A": [1, 2], "B": [1, 2]}), ["A", "B"])
    result.item_stats["删除后α"] = ["-", -np.inf]
    assert [r["值"] for r in reliability_table(result).rows] == ["1.000", "-", "-"]


def test_missing_pingouin_does_not_create_fallback_estimate(monkeypatch):
    monkeypatch.setitem(sys.modules, "pingouin", None)
    output = _run(pd.DataFrame({"A": [1, 2], "B": [1, 2]}), ["A", "B"])
    assert output.get("result") is None
    assert any(error["severity"] == "error" for error in output["errors"])
    assert not build_card_from_output(output).effect_sizes


@pytest.mark.parametrize("alpha", [np.inf, -np.inf, np.nan])
def test_invalid_historical_coefficient_is_not_interpreted(alpha):
    card = build_card_from_output({"test_type": "cronbach_alpha", "result": SimpleNamespace(alpha=alpha)})
    assert card.warnings and not card.effect_sizes and not card.apa_text
