"""大文件边界和两个 jsPsych 入口的兼容回归，仅使用合成字节流。"""
import io
import json

import pandas as pd
import pytest

from src.data import loader
from src.data.tabular import DataImportError
from src.experiment_design import jspsych_data_importer as importer


class Stream(io.BytesIO):
    name = "trials.jsonl"

    def read(self, size=-1):
        assert size >= 0, "不允许一次读取完整上传流"
        return super().read(size)


def test_unicode_answer_and_sparse_columns_remain_intact():
    response = "甲\u2028乙\u2029丙\u0085丁"
    data = [
        {"trial_type": "a", "response": response, "data": {"x": [1, 2]}},
        {"trial_type": "b", "other": 2},
        {"trial_type": "a", "response": "c", "data": {"y": "z"}},
    ]
    src = Stream("\r\n".join(json.dumps(row, ensure_ascii=False) for row in data).encode("utf-8-sig"))
    frame, meta = loader.load_data(src)
    assert src.tell() == 0 and not src.closed
    assert meta["skipped_rows"] == 0 and len(frame) == 3
    assert frame.iloc[0]["反应"] == response
    assert frame["data_x"].isna().tolist() == [False, True, True]
    assert frame["data_y"].isna().tolist() == [True, True, False]
    assert frame["other"].isna().tolist() == [True, False, True]
    result = importer.parse_jspsych_json(src)
    assert result.trial_types == ["a", "b"] and result.n_trials_total == 3
    assert "response" in result.raw_df and "反应" in result.trial_df
    assert result.raw_df.iloc[0]["response"] == response


def test_nonfinite_and_duplicate_keys_never_silently_override_answers():
    source = Stream(b'{"k":1,"k":2}\r{"response":{"a":1,"a":"private"}}\n'
                    b'{"k":NaN}\n{"k":1e999}\n{"k":5}\nnull\n')
    frame, meta = loader.load_data(source)
    assert frame.to_dict("records") == [{"k": 5}]
    assert meta["skipped_row_examples"] == [1, 2, 3, 4, 6]
    assert meta["skipped_reasons"] == {"同一对象内的字段重复": 2, "含非有限数值": 2, "非对象": 1}
    parsed = importer.parse_jspsych_json(source)
    assert parsed.metadata["skipped_rows"] == 5
    assert "private" not in str(meta) + str(parsed.warnings)
    assert source.tell() == 0 and not source.closed


@pytest.mark.parametrize("payload,expected", [
    (b'\n\n[\n{"k":1},bad]', "第 4 行"),
    (b'[{"k":1,"k":2}]', "重复"),
    (b'[{"k":Infinity}]', "非有限"),
    (b'{"x":1}\n' * 5000 + b'\xff', "第 40001 字节"),
], ids=["array-line", "duplicate", "nonfinite", "late-utf8"])
def test_array_and_byte_errors_are_located_and_rewind_stream(payload, expected):
    stream = Stream(payload)
    with pytest.raises(DataImportError, match=expected):
        loader.load_jspsych_json(stream)
    assert stream.tell() == 0 and not stream.closed


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
@pytest.mark.parametrize("selected", [None, [0]])
def test_embedded_null_beyond_preview_does_not_truncate_answers(encoding, selected):
    stream = io.BytesIO(("id,msg\n" + "1,x\n" * 17000 + "2,abc\x00def\n").encode(encoding))
    with pytest.raises(DataImportError, match="空字节"):
        loader.load_csv(stream, usecols=selected)
    assert stream.tell() == 0 and not stream.closed


def test_duplicate_header_beyond_preview_boundary():
    columns = [f"variable_{n}" for n in range(7000)] + ["variable_0"]
    stream = io.BytesIO((",".join(columns) + "\n").encode())
    stream.name = "wide.csv"
    for read in loader.preview_columns, loader.load_data:
        with pytest.raises(DataImportError, match="7001.*重复"):
            read(stream)


def test_csv_uses_one_parse_and_keeps_an_unmodified_raw_table(monkeypatch):
    source = Stream("subject;trial_type;response;rt\n甲;;x;0.4\n乙;;y;0.8\n".encode("gbk"))
    previous = pd.read_csv
    calls = []
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: calls.append(1) or previous(*a, **kw))
    result = importer.parse_jspsych_csv(source)
    assert len(calls) == 1 and not result.trial_types
    assert result.raw_df["rt"].tolist() == [.4, .8] and result.trial_df["反应时_ms"].tolist() == [400, 800]
    assert not source.closed and source.tell() == 0
