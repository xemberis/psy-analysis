"""仅用合成表对照列表删除的实际保留行和汇总导出。"""
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.analysis.data_quality import handle_missing, listwise_audit, plan_columns, preview_listwise_missing


def test_quality_checks_preserve_order_and_compute_quartiles_once_per_variable(monkeypatch):
    from src.analysis.data_quality import data_quality_check

    calls = []
    original = pd.Series.quantile

    def record(self, q, *args, **kwargs):
        calls.append((self.name, tuple(q)))
        return original(self, q, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "quantile", record)
    variable = [0, 1, 2, 3, 4, 5, 6, 7, 150] * 556
    df = pd.DataFrame({"scores": variable, "zero": 0, "empty": float("nan")})
    report = data_quality_check(df, check_normality=True)
    assert calls == [("scores", (0.25, 0.75))]
    assert report.zero_var_cols == ["zero"] and report.constant_cols == ["empty"]
    assert report.outlier_cols == ["scores"] and report.n_complete == 0
    assert "K-S: D=" in report.normality_checks["scores"]["message"]
    warnings = "".join(report.warnings)
    assert warnings.index("常数列") < warnings.index("IQR异常值") < warnings.index("K-S") < warnings.index("所检数值列")


def _source():
    return pd.DataFrame({
        "code": ["secret"] * 8,
        "score": [1, None, 3, None, 5, 6, 7, 8],
        "unused_private_name": [1, 2, None, None, 5, 6, 7, 8],
        "other": [1, 2, 3, 4, None, 6, 7, 8],
        "extra": [1, 2, 3, 4, None, 6, 7, 8],
    }, index=[1, 1, 2, 2, 3, 3, 4, 4])


def test_listwise_missing_records_use_the_analysis_input_not_the_frame_index():
    df = _source()
    original = df.copy()
    preview = preview_listwise_missing(df, ["score"])
    cleaned, meta = handle_missing(df, selected_columns=["score"])
    assert preview.retained_rows == len(cleaned) == 4
    assert cleaned.index.tolist() == [1, 3, 4, 4]
    assert preview.excluded_only_outside_selection == 2
    assert preview.audit == meta["listwise_audit"]
    assert "secret" not in str(meta) and "unused_private_name" not in str(meta)
    assert preview.missing_by_column == {"score": 2, "unused_private_name": 2, "other": 1, "extra": 1}
    tables = listwise_audit(meta)
    assert tables["列表删除汇总"].iloc[0].tolist() == [4, 4, 2, 2, 1, 2, 1]
    assert tables["逐列缺失记录"].values.tolist() == [
        [2, "是", 2, 1, 1], [3, "否", 2, 1, 1], [4, "否", 1, 0, 1], [5, "否", 1, 0, 1],
    ]
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("selected", [None, [], ["score"], ["group"], ["score", "second"]])
def test_numeric_scope_does_not_change_the_analysed_rows(selected):
    df = pd.DataFrame({
        "score": pd.array([0, None, 1, None], dtype="Int64"),
        "group": ["a", "a", None, "b"],
        "second": [1., 2., None, None],
    })
    clean, meta = handle_missing(df, selected_columns=selected)
    assert clean.index.tolist() == [0]
    assert meta["rows_removed"] == 3
    audit = listwise_audit(meta)
    summary = audit["列表删除汇总"].iloc[0]
    if selected:
        expected = 3 if selected == ["group"] else 1 if len(selected) == 1 else 0
        assert summary["仅其他列缺失"] == expected
    else:
        assert "仅其他列缺失" not in summary
        assert set(audit["逐列缺失记录"]["计划中列出"]) == {"未指定"}
    assert not listwise_audit(handle_missing(clean, selected_columns=selected)[1])
    assert not listwise_audit(handle_missing(df, strategy="pairwise", selected_columns=selected)[1])


def test_plan_columns_include_group_covariates_blocks_and_measurement_items_without_duplicates():
    plan = SimpleNamespace(
        dependent_vars=["x"], independent_vars=["g"], grouping_var="cluster", covariates=["k"],
        blocks=[["x", "z"]], factor_structure={"F": ["f1", "f2"]}, scale_items=["f1"],
        time1_col="t1", time2_col="t2", rater_cols=["r"], criterion_col="criterion",
    )
    assert plan_columns(plan) == ["x", "g", "k", "f1", "r", "cluster", "t1", "t2", "criterion", "z", "f2"]


def test_unavailable_or_inconsistent_metadata_cannot_fabricate_a_column_summary():
    _, meta = handle_missing(_source(), selected_columns=["score"])
    assert listwise_audit(None) == listwise_audit({"strategy": "listwise"}) == {}
    for patch in [{"single": 99}, {"both": -1}, {"checked": True}, {"columns": []}]:
        bad = deepcopy(meta)
        bad["listwise_audit"].update(patch)
        assert not listwise_audit(bad)
    for field, value in [("position", 0), ("position", 3), ("missing", 10), ("alone", -5), ("selected", "yes")]:
        bad = deepcopy(meta)
        bad["listwise_audit"]["columns"][0][field] = value
        assert not listwise_audit(bad)


def test_snapshot_and_reports_keep_counts_without_unselected_column_names():
    from openpyxl import load_workbook
    from src.analysis.runner import run_analysis
    from src.output.html_report import build_analysis_html
    from src.output.result_tables import analysis_tables, csv_tables, excel_tables
    from src.parser.intent_resolver import AnalysisPlan
    from src.utils.workspace import _deserialize_analysis_output, _serialize_analysis_output

    output = run_analysis(_source(), AnalysisPlan("descriptive", ["score"]))
    saved = json.loads(json.dumps(_serialize_analysis_output(output), ensure_ascii=False, default=str))
    restored = _deserialize_analysis_output(saved)
    assert output["missing_meta"] == restored["missing_meta"]
    tables = analysis_tables(restored)
    assert csv_tables(tables) == csv_tables(analysis_tables(output))
    workbook = load_workbook(BytesIO(excel_tables(tables)))
    assert list(workbook["逐列缺失记录"].values)[1] == (2, "是", 2, 1, 1)
    report = build_analysis_html(restored)
    assert "仅因计划未列出的数值列缺失" in report and "逐列缺失记录" in report
    assert "unused_private_name" not in report and "secret" not in report


def test_chart_frame_replays_only_preprocessing_and_rejects_stale_inputs(monkeypatch):
    from src.analysis import runner
    from src.parser.intent_resolver import AnalysisPlan

    df = _source()
    output = runner.run_analysis(df, AnalysisPlan("descriptive", ["score"]))
    monkeypatch.setattr(runner, "run_analysis", lambda *a: pytest.fail("绘制图表不能重新执行检验"))
    plotted = runner.chart_frame(df, output)
    assert plotted["score"].tolist() == [1, 6, 7, 8]
    changed = df.copy()
    changed.iloc[0, 1] += 1
    assert runner.chart_frame(changed, output) is None
    assert runner.chart_frame(df, {**output, "_workspace_summary": True}) is None
    assert runner.chart_frame(df, {**output, "missing_strategy": "pairwise"}) is None
    assert runner.chart_frame(df, {**output, "missing_meta": {**output["missing_meta"], "n_after": 3}}) is None


def test_chart_matches_imputation_after_intercept_and_complete_pairs():
    from src.analysis import runner
    from src.parser.intent_resolver import AnalysisPlan

    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 999], "y": [3., 4., None, 5., 8., None]})
    output = runner.run_analysis(
        df, AnalysisPlan("descriptive", ["x"], item_ranges={"x": (1, 5)}, missing_strategy="mean_imputation"),
    )
    plotted = runner.chart_frame(df, output)
    assert plotted["x"].tolist() == [1, 2, 3, 4, 5, 3]
    assert df.iloc[-1, 0] == 999 and df["y"].isna().sum() == 2
    output = runner.run_analysis(df, AnalysisPlan("paired_ttest", ["x", "y"], missing_strategy="pairwise"))
    pairs = runner.chart_frame(df, output)
    assert len(pairs) == output["result"].n_used == 4
    assert pairs.values.tolist() == [[1., 3.], [2., 4.], [4., 5.], [5., 8.]]
