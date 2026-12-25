"""使用合成记录验证『分析 → 切换项目 → 复核下载』。"""
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.fingerprint import frame_digest
from src.analysis.runner import _analysis_settings, run_analysis
from src.output.html_report import build_analysis_html
from src.output.result_tables import analysis_tables, csv_tables, excel_tables
from src.parser.intent_resolver import AnalysisPlan
from src.utils.workspace import _deserialize_plan, _serialize_analysis_output, _serialize_plan, prepare_workspace
from src.utils.workspace_frame import pack_frame, unpack_frame


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _payload(frame):
    csv, schema = pack_frame(frame)
    return _json_copy({
        "_schema": "v3.5", "df_b64": csv, "df_schema": schema,
        "file_name": "test.csv", "analysis_history": [], "meta": {}, "inspector": {},
    })


def test_dtype_identifiers_labels_and_missing_values_survive_project_reopen():
    frame = pd.DataFrame({
        "编号": ["001", "000", "0005", "00010"],
        "备注": pd.Series(["NA", "", None, "NA\r\n第二行"], dtype=object),
        "姓名": pd.Series(["NULL", "", "a,b", pd.NA], dtype="string"),
        "完整": [True, True, False, False],
        "人工确认": pd.Series([True, pd.NA, False, True], dtype="boolean"),
        "空值": [None] * 4,
        "长编号": pd.Series([2**60 + 7, pd.NA, 2, 3], dtype="Int64"),
        "精度": [0.12345678901234568, np.nan, -2e-302, 1.0e97],
        "分数": pd.Series([1, 2, None, 4], dtype="Float32"),
        "组别": pd.Categorical(["A", "B", None, ""], categories=["B", "A", "", "C"], ordered=True),
        "日期": pd.to_datetime(["2018-01-03", None, "2020-08-23", "2023-06-12"]),
    })
    frame.index = pd.Index([3, 4, 9, 11], name="原始行")
    loaded = prepare_workspace(_payload(frame))["df"]
    pd.testing.assert_frame_equal(loaded, frame, check_exact=True)
    assert frame_digest(loaded) == frame_digest(frame)


def test_single_text_column_keeps_empty_rows_and_literals():
    frame = pd.DataFrame({"编号": ["0", "", None, "NA", "\t", "null", "01234"]})
    pd.testing.assert_frame_equal(unpack_frame(*pack_frame(frame)), frame)


def test_selected_text_columns_are_reinspected_as_labels_even_when_all_values_look_numeric(tmp_path):
    from src.data.inspector import infer_column_type
    from src.data.loader import load_data

    path = tmp_path / "samples.csv"
    path.write_text("code,group,empty,score\n001,01,,1\n002,02,,2\n003,01,,3\n", encoding="utf-8")
    df, _ = load_data(path, text_columns=["empty", "code", "group"])
    staged = prepare_workspace(_payload(df))
    assert staged["df"].attrs["text_columns"] == ["code", "group", "empty"]
    assert staged["df"]["code"].tolist() == ["001", "002", "003"]
    automatic = df.copy()
    automatic.attrs.pop("text_columns")
    assert frame_digest(df) == frame_digest(staged["df"]) != frame_digest(automatic)
    info = staged["inspector"]
    assert info["code"]["type"] == infer_column_type(staged["df"]["code"]) == "text_free"
    assert info["group"]["unique_values"] == ["01", "02"]
    assert info["empty"]["n_missing"] == 3 and info["empty"]["type"] == "text_free"
    assert info["score"]["mean"] == 2 and "mean" not in info["code"]
    small = _payload(df[["group", "score"]])
    assert small["df_schema"]["text_columns"] == ["group"]
    small["df_schema"]["text_columns"] = ["score"]
    with pytest.raises(ValueError):
        prepare_workspace(small)


def test_incomplete_legacy_inspector_is_reconstructed_after_staging():
    payload = _payload(pd.DataFrame({"score": [1.0, 2.0, 3.0, None]}))
    payload["inspector"] = {"old": {"type": "numeric"}}
    loaded = prepare_workspace(payload)
    assert list(loaded["inspector"]) == ["score"]
    assert loaded["inspector"]["score"]["n_missing"] == 1
    assert loaded["inspector"]["score"]["type"] == "numeric"


def test_same_named_columns_are_reinspected_from_the_verified_table_and_shared_with_wizard():
    from src.data.inspector import inspect_dataframe

    previous = pd.DataFrame({"x": [0., 0., 0., 0.], "group": ["原组"] * 4})
    actual = pd.DataFrame({"x": [1., 2., 3., None], "group": ["甲", "乙", "甲", "乙"]})
    payload = _payload(actual)
    payload["inspector"] = inspect_dataframe(previous)
    payload["meta"] = {"source_type": "csv", "row_count": 900, "col_count": 600}
    payload["undergrad_wizard_data"] = {"inspector": {"__type__": "workspace_ref"}}
    staged = prepare_workspace(payload)
    assert staged["meta"] == {"source_type": "csv", "row_count": 4, "col_count": 2}
    assert staged["inspector"] == inspect_dataframe(actual)
    assert staged["undergrad_wizard_data"]["inspector"] is staged["inspector"]
    assert payload["meta"]["row_count"] == 900 and payload["inspector"]["x"]["n_missing"] == 0


def test_mixed_column_is_disclosed_and_not_restored_as_numeric():
    payload = _payload(pd.DataFrame({"score": [1, "unavailable", 3, "NA"]}))
    loaded = prepare_workspace(payload)
    assert loaded["df"]["score"].tolist() == ["1", "unavailable", "3", "NA"]
    assert "文本读取 1 列" in loaded["_workspace_column_notice"]


@pytest.mark.parametrize("patch", [
    {"analysis_history": [{"dv": [None]}]},
    {"analysis_output": {"errors": [None]}},
    {"analysis_output": {"missing_meta": "invalid"}},
    {"plan": {"__type__": "AnalysisPlan", "dependent_vars": "score"}},
    {"plan": {"__type__": "AnalysisPlan", "confidence_level": "bad"}},
    {"plan": {"__type__": "AnalysisPlan", "item_ranges": {"x": [1]}}},
    {"plan": {"__type__": "AnalysisPlan", "item_ranges": {"x": "15"}}},
    {"plan": {"__type__": "AnalysisPlan", "item_ranges": {"x": [5, 1]}}},
    {"plan": {"__type__": "AnalysisPlan", "item_ranges": {"x": [1, float("inf")]}}},
])
def test_invalid_history_and_plan_are_rejected_while_staging(patch):
    payload = _payload(pd.DataFrame({"score": [1, 2]}))
    with pytest.raises(ValueError, match="快照"):
        prepare_workspace({**payload, **patch})


@pytest.mark.parametrize("change", ["csv", "schema", "missing"])
def test_project_with_inconsistent_column_metadata_never_partially_restores(change):
    payload = _payload(pd.DataFrame({"id": ["001", "002"]}))
    if change == "schema":
        payload["df_schema"]["types"][0]["dtype"] = "int64"
    elif change == "csv":
        payload["df_b64"] = pack_frame(pd.DataFrame({"id": ["003", "004"]}))[0]
    else:
        del payload["df_b64"]
    with pytest.raises(ValueError, match="数据不完整"):
        prepare_workspace(payload)


@pytest.mark.parametrize("broken", ["", None, False, []])
def test_legacy_snapshot_with_invalid_data_is_not_an_empty_project(broken):
    payload = _payload(pd.DataFrame({"x": [1, 2]}))
    del payload["df_schema"]
    payload["df_b64"] = broken
    with pytest.raises(ValueError, match="数据不完整"):
        prepare_workspace(payload)


def test_all_locally_reproducible_analysis_settings_are_preserved():
    plan = AnalysisPlan(
        "icc", ["score"], ["group"], covariates=["age"], grouping_var="group",
        scale_items=["s1", "s2"], blocks=[["x"]], test_value=2, confidence_level=0.90,
        raw_request="合成分析", factor_structure={"X": ["s1", "s2"]}, time1_col="s1", time2_col="s2",
        rater_cols=["r1", "r2"], rater1_col="r1", rater2_col="r2", icc_type="ICC3k",
        kappa_weights="linear", criterion_col="goal", criterion_kind="predictive",
        structural_paths=["s1 ~ s2"], item_ranges={"s1": (1, 5)}, missing_strategy="mean_imputation",
    )
    restored = _deserialize_plan(_json_copy(_serialize_plan(plan)))
    assert _analysis_settings(restored) == _analysis_settings(plan)
    assert repr(restored) == repr(plan)


@pytest.mark.parametrize("method", ["pearson_corr", "independent_ttest", "descriptive"])
def test_saved_result_reopens_twice_with_original_exports_and_no_second_run(method, monkeypatch):
    import io
    from openpyxl import load_workbook

    frame = pd.DataFrame({
        "score": range(1, 37), "other": [i * 13 % 37 for i in range(1, 36)] + [None],
        "group": ["test"] * 18 + ["control"] * 18,
        "private": ["private-cell"] * 36,
    })
    if method == "independent_ttest":
        plan = AnalysisPlan(method, ["score"], ["group"], grouping_var="group")
    else:
        plan = AnalysisPlan(method, ["score", "other"])
    output = run_analysis(frame, plan)
    expected = csv_tables(analysis_tables(output))
    payload = _payload(frame)
    payload.update(plan=_serialize_plan(plan), analysis_output=_serialize_analysis_output(output))
    assert "private-cell" not in json.dumps(payload["analysis_output"], default=str)

    def forbid_run(*args, **kwargs):
        pytest.fail("查看快照不可自动复跑")

    monkeypatch.setattr("src.analysis.runner.run_analysis", forbid_run)
    for _ in range(2):
        restored = prepare_workspace(_json_copy(payload))["analysis_output"]
        assert restored["_input_verified"] and restored["_workspace_summary"]
        assert restored["snapshot_id"] == output["snapshot_id"]
        assert restored["missing_meta"]["n_after"] == 35
        assert "result" not in restored
        tables = analysis_tables(restored)
        assert csv_tables(tables) == expected
        book = load_workbook(io.BytesIO(excel_tables(tables)))
        assert list(book.sheetnames) == list(tables)
        assert book["分析记录"]["A2"].value == output["snapshot_id"]
        html = build_analysis_html(restored)
        assert "项目快照中的汇总表" in html and "private-cell" not in html
        if method == "pearson_corr":
            assert "逐对相关结果" in html and "逐对样本量" in tables
        elif method == "independent_ttest":
            assert "t 检验结果" in html and "效应量" in tables
        payload["analysis_output"] = _serialize_analysis_output(restored)
    payload["plan"]["confidence_level"] = 0.90
    assert not prepare_workspace(_json_copy(payload))["analysis_output"]["_input_verified"]


@pytest.mark.parametrize("table", [
    {"分析记录": {"columns": ["x"], "data": [[1]]}},
    {"存档": {"columns": ["x", "y"], "data": [[1]]}},
    {"存档": {"columns": ["x"], "data": [[{"嵌套": 3}]]}},
    {"存档": {"columns": ["x"], "data": [[1]], "index": []}},
    {"非法标题*": {"columns": ["x"], "data": [[1]]}},
])
def test_damaged_summary_blocks_do_not_replace_project(table):
    payload = _payload(pd.DataFrame({"id": ["001"]}))
    payload["analysis_output"] = {"test_type": "descriptive", "result_tables": table}
    with pytest.raises(ValueError, match="工作区汇总表"):
        prepare_workspace(payload)
