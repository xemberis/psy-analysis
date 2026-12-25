"""合成文件回归，覆盖预览与加载一致性、变量名、嵌套试次和导入诊断。"""

import io
import json

import pandas as pd
import pytest

from src.data import loader
from src.data.inspector import inspect_dataframe
from src.ui.upload_state import commit_loaded_dataset


class Upload(io.BytesIO):
    def __init__(self, data, name="data.csv"):
        super().__init__(data)
        self.name = name


@pytest.mark.parametrize("encoding,sep", [("utf-8-sig", ","), ("utf-16", "\t"), ("gbk", ";")])
@pytest.mark.parametrize("usecols", [None, [0, 1], ["编号", "分数"]])
def test_explicit_text_columns_keep_ids_literals_and_only_empty_fields_missing(encoding, sep, usecols):
    text = "编号,分数,其他\n00001,1,foo\n0000,NA,bar\nNA,3,baz\nNULL,4,b\n,5,c\n9007199254740993,6,d\n"
    stream = Upload(text.replace(",", sep).encode(encoding), "data.tsv" if sep == "\t" else "data.csv")
    df, meta = loader.load_data(stream, text_columns=["编号"], usecols=usecols)
    assert df["编号"].dropna().tolist() == ["00001", "0000", "NA", "NULL", "9007199254740993"]
    assert pd.isna(df.loc[4, "编号"]) and pd.isna(df.loc[1, "分数"])
    assert df["分数"].sum() == 19
    assert df.attrs["text_columns"] == meta["text_columns"] == ["编号"]
    assert not stream.closed and stream.tell() == 0


def test_text_preservation_is_opt_in_and_rejects_columns_missing_from_selection():
    stream = Upload(b"code,other\n01,11\n02,12\n03,13\n")
    normal, meta = loader.load_data(stream)
    assert "text_columns" not in meta and normal["code"].tolist() == [1, 2, 3]
    df, _ = loader.load_data(stream, text_columns="code")
    assert df["code"].tolist() == ["01", "02", "03"]
    with pytest.raises(ValueError, match="不在导入范围"):
        loader.load_data(stream, text_columns=["code"], usecols=["other"])
    with pytest.raises(ValueError, match="不在导入范围"):
        loader.load_data(stream, text_columns=["removed"])
    with pytest.raises(ValueError, match="完整列名"):
        loader.load_data(stream, text_columns=[0])
    with pytest.raises(ValueError, match="仅支持 CSV"):
        loader.load_data(Upload(b"{}", "sample.json"), text_columns=["code"])


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32", "gbk"])
@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_csv_preview_and_selection_use_the_same_dialect(encoding, sep):
    content = f'编号{sep}分数{sep}备注\r\n1{sep}3{sep}"可含,;制表符\t\n换行"\r\n2{sep}5{sep}无'
    stream = Upload(content.encode(encoding), "data.tsv" if sep == "\t" else "data.csv")
    stream.seek(0, 2)
    assert loader.preview_columns(stream) == ["编号", "分数", "备注"]
    assert stream.tell() == 0
    df, meta = loader.load_data(stream, usecols=["分数", "备注"])
    assert df["分数"].tolist() == [3, 5]
    assert df["备注"].iloc[0] == "可含,;制表符\t\n换行"
    assert meta["delimiter"] == sep and meta["encoding"] == encoding
    assert not meta["warnings"]
    assert stream.tell() == 0


def test_ascii_prefix_then_gbk_content_retries_from_start():
    stream = Upload(("id,text\n" + "1,ascii\n" * 40000 + "2,中文\n").encode("gbk"))
    df, meta = loader.load_data(stream)
    assert df.shape == (40001, 2)
    assert df["text"].iloc[-1] == "中文"
    assert meta["encoding"] == "gbk"


def test_csv_prefix_ending_inside_a_utf8_character():
    prefix = b"id,text\n1,"
    stream = Upload(prefix + b"a" * (65535 - len(prefix)) + "中".encode())
    df, meta = loader.load_data(stream)
    assert df["text"].iloc[0].endswith("中")
    assert meta["encoding"] == "utf-8"


@pytest.mark.parametrize("bad, expected", [
    (b"x,x\n1,2", "列名重复"),
    (b"x, x \n1,2", "列名重复"),
    (b"x,y\n0,1,2", "字段多于表头"),
    (b"ab\x00c", "空字节"),
    (b"", "为空"),
])
def test_malformed_csv_is_not_silently_repaired(bad, expected):
    for read in (loader.preview_columns, loader.load_data):
        with pytest.raises(ValueError, match=expected):
            read(Upload(bad))


def test_legacy_encoding_and_blank_header_are_disclosed():
    frame, meta = loader.load_data(Upload(b",score\n\xff,1\n"))
    assert frame.shape == (1, 2)
    assert meta["encoding"] == "latin-1" and len(meta["warnings"]) == 2


def test_selecting_columns_does_not_hide_an_overflow_after_preview_rows():
    stream = Upload(b"a,b\n" + b"1,2\n" * 50 + b"3,4,5\n")
    assert loader.preview_columns(stream) == ["a", "b"]
    with pytest.raises(ValueError, match="第 52 行"):
        loader.load_data(stream, usecols=[0])
    assert not stream.closed and stream.tell() == 0


def test_pathlib_size_limit_applies_before_preview(tmp_path, monkeypatch):
    path = tmp_path / "tiny.csv"
    path.write_bytes(b"x,y\n1,2\n")
    monkeypatch.setattr(loader, "MAX_FILE_SIZE_MB", 0)
    for read in (loader.load_data, loader.preview_columns):
        with pytest.raises(ValueError, match="文件过大"):
            read(path)


def test_excel_preview_does_not_hide_duplicate_variables():
    bio = Upload(b"", "trial.xlsx")
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame([[2, 3]], columns=["x", "x"]).to_excel(writer, sheet_name="invalid", index=False)
        pd.DataFrame([[5, 6]], columns=["score", "other"]).to_excel(writer, sheet_name="valid", index=False)
    assert loader.preview_sheets(bio) == ["invalid", "valid"]
    with pytest.raises(ValueError, match="列名重复"):
        loader.preview_columns(bio, "invalid")
    assert loader.preview_columns(bio, "valid") == ["score", "other"]
    df, meta = loader.load_data(bio, sheet_name="valid", usecols=[1])
    assert df.to_dict("records") == [{"other": 6}]
    assert meta["sheet_name"] == "valid" and bio.tell() == 0


def test_jspsych_diagnostics_keep_real_line_numbers_without_returning_bad_values():
    rows = ["", '{"rt":10}', "broken-private", "null", "", "123", '{"rt":20}'] + ["bad"] * 10
    df, meta = loader.load_data(Upload("\n".join(rows).encode(), "trials.jsonl"))
    assert df["反应时_ms"].tolist() == [10, 20]
    assert meta["skipped_rows"] == 13 and meta["n_trials"] == 2
    assert meta["skipped_row_examples"] == [3, 4, 6, 8, 9, 10, 11, 12]
    assert "broken-private" not in str(meta)
    assert "13 行" in meta["warnings"][0]


def test_jspsych_nested_fields_remain_inspectable_without_overwriting_existing_columns():
    records = [
        {"data": {"x": 1, "y": {"z": 2}}, "data_x": 9, "response": ["yes", "no"]},
        {"data": [1, 2], "data_x": 8, "response": {"a": 42}},
    ]
    df, meta = loader.load_jspsych_json(json.dumps(records).encode())
    assert df["data_x"].tolist() == [9, 8]
    assert json.loads(df["data_y"].iloc[0]) == {"z": 2}
    assert json.loads(df["自定义数据"].iloc[0])["x"] == 1
    assert inspect_dataframe(df)["反应"]["n_unique"] == 2
    assert len(meta["warnings"]) == 2


def test_jspsych_invalid_array_member_or_bad_encoding_fails_with_position():
    with pytest.raises(ValueError, match="第 2 项"):
        loader.load_jspsych_json(b'[{"a":1},null]')
    with pytest.raises(ValueError, match="字节"):
        loader.load_jspsych_json(b'{"a":"\xff"}')


def test_custom_aggregation_follows_documented_fallback():
    df = pd.DataFrame({"subject": [1, 1, 1], "condition": ["A"] * 3, "rt": [1, 1, 7]})
    wide, meta = loader.pivot_jspsych_to_wide(df, agg="unsupported")
    assert meta["agg"] == "mean" and wide["A"].iloc[0] == 3


def test_duplicate_and_numeric_headers_never_trigger_ambiguous_series_truth():
    df = pd.DataFrame([[None, 3], [None, None]], columns=[1, 1])
    issues = loader.validate_data(df)
    assert len(issues) == 3
    assert "重复" in issues[0] and "全为空" in issues[1] and "50.0%" in issues[2]


def test_commit_discards_stale_cache_and_snapshot_from_previous_data():
    state = dict(analysis_history=[{"dv": ["old"]}], _analysis_cache_key="old",
                 _ws_export_json="old data", _ws_export_ts="then", _df_hash_memo="old")
    commit_loaded_dataset(state, dataframe=pd.DataFrame({"x": [1]}), meta={}, inspector={},
                          file_name="new.csv", identity=("new.csv", 4, "new"))
    assert state["analysis_history"] == []
    assert not any(key in state for key in ("_ws_export_json", "_ws_export_ts", "_analysis_cache_key", "_df_hash_memo"))


def test_upload_error_only_displays_controlled_diagnostics():
    from src.ui.data_upload import upload_error_message

    message = upload_error_message(ValueError("could not parse private-record"), "test.xlsx")
    assert "private-record" not in message
    assert "第 8 行" in upload_error_message(loader.DataImportError("第 8 行"), "test.csv")


@pytest.mark.parametrize("usecols", [None, [0], ["q2"]])
def test_short_csv_row_is_not_silently_padded(usecols):
    stream = Upload(b'id,q1,q2\n001,"A\nB",C\n002,private\n')
    with pytest.raises(loader.DataImportError, match="第 4 行.*应有 3 列.*实际 2 列") as error:
        loader.load_data(stream, usecols=usecols)
    assert "private" not in str(error.value)
    assert stream.tell() == 0
    df, _ = loader.load_data(Upload(b"id,q1,q2\n001,A,\n002,,C\n"), usecols=usecols)
    assert len(df) == 2


@pytest.mark.parametrize("header", ["code", 17, 0])
@pytest.mark.parametrize("usecols", [None, [1, 2]])
def test_excel_selected_text_preserves_literals_and_only_empty_is_missing(header, usecols):
    stream = Upload(b"", "ids.xlsx")
    original = ["001", "1", "NA", "NULL", "_NA", "9007199254740993", None]
    pd.DataFrame({
        "skip": [6] * len(original), header: original, "q": [1, 2, "NA", 4, 5, 6, 7]
    }).to_excel(stream, index=False)
    df, meta = loader.load_data(stream, text_columns=str(header), usecols=usecols)
    assert df[str(header)].dropna().tolist() == original[:-1]
    assert pd.isna(df.iloc[-1][str(header)]) and pd.isna(df.loc[2, "q"])
    assert df.q.sum() == 25 and len(df) == 7
    assert df.attrs["text_columns"] == meta["text_columns"] == [str(header)]
    assert stream.tell() == 0
    with pytest.raises(loader.DataImportError, match="不在导入范围"):
        loader.load_data(stream, text_columns=str(header), usecols=[0, 2])


def test_markdown_empty_edge_cells_and_literal_pipes_do_not_shift_answers():
    stream = Upload(b"|id|answer|q|\n|---|---|---|\n||A\\|B|5|\n|001|C||\n|1|D|2|\n|-|-|-|\n", "study.md")
    df, meta = loader.load_data(stream)
    assert df.answer.tolist() == ["A|B", "C", "D", "-"]
    assert df.id.dropna().tolist() == ["001", "1", "-"]
    assert pd.isna(df.loc[0, "id"]) and pd.isna(df.loc[1, "q"])
    assert meta["row_count"] == 4
    with pytest.raises(loader.DataImportError, match="不存在"):
        loader.load_data(stream, usecols=["id", "absent"])


@pytest.mark.parametrize("ext", ["md", "docx"])
def test_document_codes_stay_distinct_and_other_columns_remain_numeric(ext):
    rows = [["id", "q"], ["001", "4"], ["1", "2"], ["", "5"]]
    stream = Upload(b"", "study." + ext)
    if ext == "md":
        stream.write(b"|id|q|\n|---|---|\n|001|4|\n|1|2|\n||5|\n")
    else:
        from docx import Document
        doc = Document()
        table = doc.add_table(rows=len(rows), cols=2)
        for row, values in zip(table.rows, rows):
            for cell, value in zip(row.cells, values):
                cell.text = value
        doc.save(stream)
    df, meta = loader.load_data(stream)
    assert df.id.dropna().tolist() == ["001", "1"] and pd.isna(df.loc[2, "id"])
    assert df.q.sum() == 11 and meta["text_columns"] == ["id"]
    assert inspect_dataframe(df)["id"]["type"] == "categorical_binary"
    subset, meta = loader.load_data(stream, usecols=["q"])
    assert "text_columns" not in subset.attrs and "text_columns" not in meta


def test_markdown_extra_cells_are_not_truncated():
    with pytest.raises(loader.DataImportError, match="第 2 行有 3 列"):
        loader.load_data(Upload(b"|id|q|\n|---|---|\n|001|A|B|\n", "study.md"))


def test_quoted_empty_field_is_not_a_blank_line_and_long_text_survives_validation():
    with pytest.raises(loader.DataImportError, match="第 3 行"):
        loader.load_csv(Upload(b'a,b\n1,2\n""\n'))
    long_text = ("x" * 150000) + ",inside"
    frame, _ = loader.load_csv(Upload(f'a,b\n1,"{long_text}"\n'.encode()))
    assert frame.b.tolist() == [long_text]


def test_excel_preview_includes_unnamed_tail_and_rejects_equal_typed_headers():
    stream = Upload(b"", "data.xlsx")
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame([[1, "001"]], columns=["q", ""]).to_excel(writer, index=False, sheet_name="tail")
        pd.DataFrame([[2, 3]], columns=[True, 1]).to_excel(writer, index=False, sheet_name="collision")
    columns = loader.preview_columns(stream, "tail")
    assert len(columns) == 2
    df, meta = loader.load_data(stream, sheet_name="tail", text_columns=[columns[1]])
    assert df.columns.tolist() == columns and df.iloc[0, 1] == "001"
    assert meta["warnings"]
    with pytest.raises(loader.DataImportError, match="列名重复"):
        loader.preview_columns(stream, "collision")


def test_excel_upload_confirmed_text_selection_does_not_leak_to_other_sheets():
    from streamlit.testing.v1 import AppTest

    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame({"omit": [0, 0], "id": ["001", "1"], "q": [3, 4]}).to_excel(
            writer, index=False, sheet_name="first")
        pd.DataFrame({"other": [5, 6]}).to_excel(writer, index=False, sheet_name="second")
    app = AppTest.from_string("""
import streamlit as st
from src.ui.data_upload import prepare_upload
from src.ui.upload_state import commit_loaded_dataset
file = st.file_uploader("file")
if file:
    prepared = prepare_upload(file)
    if prepared:
        commit_loaded_dataset(st.session_state, **prepared)
""", default_timeout=30).run()
    app.file_uploader[0].upload("data.xlsx", stream.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    app.run()
    next(c for c in app.checkbox if "选择导入列" in c.label).check().run()
    app.multiselect[0].select("q").select("id").run()
    next(c for c in app.checkbox if "保留编号" in c.label).check().run()
    app.multiselect[1].select("id").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["df"].to_dict("list") == {"id": ["001", "1"], "q": [3, 4]}
    app.selectbox[0].select("second").run()
    assert not app.exception and not any(c.value for c in app.checkbox)
    app.button[0].click().run()
    assert not app.exception and app.session_state["df"].to_dict("list") == {"other": [5, 6]}
