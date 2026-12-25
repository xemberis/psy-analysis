"""Synthetic checks spanning preparation, replay metadata, exports and cache keys."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import runner
from src.analysis.data_quality import handle_missing, imputation_audit
from src.analysis.fingerprint import analysis_cache_key, frame_digest
from src.output.html_report import build_analysis_html
from src.output.interpretation import generate_interpretation
from src.parser.intent_resolver import AnalysisPlan
from src.utils.pipeline_recipe import encode_recipe
from src.utils.workspace import (
    _serialize_plan, _deserialize_plan, _serialize_analysis_output, _deserialize_analysis_output,
)


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "float64", "int64"])
def test_sentinel_without_empty_slots_does_not_escape_item_bounds(dtype):
    frame = pd.DataFrame({"q": pd.Series([1, 2, 999], dtype=dtype)})
    original = frame.copy(deep=True)
    plan = AnalysisPlan("descriptive", ["q"], item_ranges={"q": (1, 5)}, missing_strategy="mean_imputation")
    result = runner.run_analysis(frame, plan)
    assert result["descriptive"].loc[0, "M"] == 1.5
    assert result["descriptive"].loc[0, "Max"] == 2
    assert result["missing_meta"]["oob_intercepted"] == {"q": 1}
    assert result["missing_meta"]["imputed_cells"] == {"q": 1}
    assert "未能生成解释" not in generate_interpretation(result)
    pd.testing.assert_frame_equal(frame, original)


def test_nullable_integers_all_invalid_columns_and_no_legacy_invention():
    df = pd.DataFrame({"score": [1, 2, pd.NA], "empty": [999, -1, pd.NA]}, dtype="Int64")
    before = df.copy()
    result, meta = handle_missing(df, strategy="mean_imputation", item_ranges={"empty": (1, 5)})
    assert result.score.tolist() == [1, 2, 1.5]
    assert result["empty"].isna().all()
    assert meta["imputed_cols"] == ["score"] and meta["unfilled_cells"] == {"empty": 3}
    assert imputation_audit(meta).to_dict("records") == [
        {"变量": "score", "原缺失": 1, "越界转缺失": 0, "已插补": 1, "仍缺失": 0},
        {"变量": "empty", "原缺失": 1, "越界转缺失": 2, "已插补": 0, "仍缺失": 3},
    ]
    assert imputation_audit({"imputed_cols": ["score"]}).empty
    assert "empty" in meta["warnings"][-1]
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("bounds", [(5, 1), (1, np.inf), (1,), None, (1, "unknown")])
def test_invalid_ranges_stop_analysis_without_running_original_rows(bounds, monkeypatch):
    frame = pd.DataFrame({"q": [1, 2, 999]})
    plan = AnalysisPlan("descriptive", ["q"], item_ranges={"q": bounds}, missing_strategy="mean_imputation")
    monkeypatch.setitem(runner.AnalysisRegistry, "descriptive", lambda *_: pytest.fail("raw rows reached handler"))
    output = runner.run_analysis(frame, plan)
    assert output["missing_meta"]["failed"]
    assert output["errors"][-1]["severity"] == "error"
    assert output["descriptive"] is None


def test_unexpected_preparation_failure_has_no_raw_details_or_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("sensitive row")

    monkeypatch.setattr(runner, "handle_missing", fail)
    output = runner.run_analysis(pd.DataFrame({"score": [1, 2, 3]}), AnalysisPlan("descriptive"))
    assert output["result"] is None and output["descriptive"] is None
    assert "sensitive row" not in str(output["errors"])
    assert output["errors"][-1]["severity"] == "error"


def test_unsupported_strategy_and_ambiguous_columns_are_rejected():
    frame = pd.DataFrame([[1, 2]], columns=["same", "same"])
    with pytest.raises(ValueError, match="重名"):
        handle_missing(frame)
    with pytest.raises(ValueError, match="处理方式"):
        handle_missing(pd.DataFrame({"score": [1]}), strategy="typo")


def test_json_workflow_preserves_strategy_and_saved_aggregates_without_live_rows(tmp_path):
    frame = pd.DataFrame({"<q>": [1, 2, 999], "private": ["secret"] * 3})
    plan = AnalysisPlan("descriptive", ["<q>"], missing_strategy="mean_imputation",
                        raw_request="private_request", item_ranges={"<q>": (1, 5)})
    saved = runner.run_analysis(frame, plan)
    restored = _deserialize_plan(json.loads(json.dumps(_serialize_plan(plan))))
    assert restored.missing_strategy == "mean_imputation"
    assert _deserialize_plan({"__type__": "AnalysisPlan"}).missing_strategy == "listwise"
    result = _deserialize_analysis_output(json.loads(json.dumps(_serialize_analysis_output(saved))))
    assert result["missing_meta"] == saved["missing_meta"]
    assert result["snapshot_id"] == saved["snapshot_id"]
    report = build_analysis_html(result)
    assert "逐列插补记录" in report and "越界转缺失" in report
    assert "&lt;q&gt;" in report and "<q>" not in report
    assert "private_request" not in report and "secret" not in report
    path = tmp_path / "snapshot.json"
    runner.export_snapshot(saved, str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["plan"]["item_ranges"] == {"<q>": [1, 5]}
    assert data["plan"]["missing_strategy"] == "mean_imputation"
    assert "raw_request" not in data["plan"] and "secret" not in str(data)


def test_cache_and_snapshot_detect_late_rows_names_types_and_settings(monkeypatch):
    monkeypatch.setattr(runner.time, "time", lambda: 1)
    frame = pd.DataFrame({"q": np.arange(10)})
    plan = AnalysisPlan("one_sample_ttest", ["q"], test_value=1)
    altered = frame.copy()
    altered.loc[9, "q"] = 100
    assert frame_digest(frame) == frame_digest(frame.copy())
    for other in (altered, frame.rename(columns={"q": "z"}), frame.astype(float)):
        assert frame_digest(frame) != frame_digest(other)
        assert analysis_cache_key(frame, plan) != analysis_cache_key(other, plan)
    for other in (replace(plan, test_value=5), replace(plan, missing_strategy="pairwise"),
                  replace(plan, item_ranges={"q": (0, 10)})):
        assert runner._generate_snapshot_id(frame, plan) != runner._generate_snapshot_id(frame, other)
        assert analysis_cache_key(frame, plan) != analysis_cache_key(frame, other)
    assert analysis_cache_key(pd.DataFrame({"q": [[1], [2]]}), plan) is None


def test_descriptive_interpretation_handles_per_column_n_and_nullable_small_samples():
    df = pd.DataFrame({"x": [1, pd.NA, pd.NA], "y": [3, 4, 5]}, dtype="Int64")
    output = runner.run_analysis(df, AnalysisPlan("descriptive", missing_strategy="pairwise"))
    text = generate_interpretation(output)
    assert "1–3" in text and "SD = 未计算" in text
    assert "nan" not in text.lower()


@pytest.mark.parametrize("plan", [
    AnalysisPlan("pearson_corr", ["x", "x"]),
    AnalysisPlan("multiple_regression", ["y"], ["x"]),
    AnalysisPlan("independent_ttest", ["y"], ["y"]),
])
def test_recipe_cannot_claim_invalid_roles_are_replayable(plan):
    with pytest.raises(ValueError):
        encode_recipe([plan])
