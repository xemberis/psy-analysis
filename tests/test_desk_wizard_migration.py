"""Synthetic wizard drafts and indexed result tables survive project migration."""

import copy
import json

import pandas as pd
import pytest

from src.desk.store import Store
from src.utils.workspace_frame import pack_frame
from src.utils.workspace_transfer import compress_snapshot


def legacy(wizard, paper=None, tables=None):
    data = pd.DataFrame({"编号": ["001", "002", "003"], "分数": [1.0, 2.0, 3.0]})
    payload, schema = pack_frame(data)
    raw = {
        "_schema": "v3.5",
        "df_b64": payload,
        "df_schema": schema,
        "file_name": "source.csv",
        "undergrad_wizard_data": wizard,
    }
    if paper is not None:
        raw["paper_engine_state"] = paper
    if tables is not None:
        raw["analysis_output"] = {
            "test_type": "descriptive",
            "result_tables": tables,
            "missing_meta": {"n_after": 3},
        }
    return raw


@pytest.mark.parametrize("compressed", [False, True], ids=["json", "zip"])
def test_wizard_only_draft_becomes_editable_paper_and_protocol(tmp_path, compressed):
    wizard = {
        "title": "学习方式与记忆",
        "research_q": "两种学习方式的记忆成绩是否不同？",
        "hypothesis": "H1：测试练习组成绩高于重复阅读组。",
        "method_text": "我手写的方法，不能丢。",
        "result_text": "我手写的结果，不能丢。",
        "iv": "学习方式",
        "dv": "记忆成绩",
        "unmapped_private_note": "暂未映射的备注",
    }
    raw = legacy(wizard)
    before = copy.deepcopy(raw)
    blob = (
        compress_snapshot(raw)
        if compressed
        else json.dumps(raw, ensure_ascii=False).encode()
    )
    store = Store(tmp_path / "store")
    p = store.import_legacy(blob, "旧研究副本")
    assert p["paper"]["title"] == wizard["title"]
    assert p["paper"]["sections"]["methods"] == wizard["method_text"]
    assert p["paper"]["sections"]["results"] == wizard["result_text"]
    assert wizard["research_q"] in p["paper"]["sections"]["introduction"]
    assert wizard["hypothesis"] in p["paper"]["sections"]["introduction"]
    study = p["studies"][0]
    protocol = study["protocols"][0]
    assert study["active_protocol_id"] == protocol["id"]
    assert protocol["question"] == wizard["research_q"]
    assert protocol["hypotheses"] == wizard["hypothesis"]
    assert protocol["review_required"] is True
    assert {(v["name"], v["role"]) for v in protocol["variables"]} == {
        ("学习方式", "自变量"),
        ("记忆成绩", "因变量"),
    }
    assert study["legacy_workspace"]["undergrad_wizard_data"] == wizard
    assert raw == before
    assert (store.root / p["id"] / "legacy-original.bin").read_bytes() == blob
    p["paper"]["sections"]["methods"] = "新版中继续编辑的正文"
    p = store.save(p)
    restored = store.restore(store.backup(p["id"]))
    assert restored["paper"] == p["paper"]
    assert restored["studies"][0]["protocols"] == study["protocols"]


def test_nonempty_paper_engine_content_wins_and_empty_sections_use_wizard(tmp_path):
    wizard = {
        "title": "向导标题",
        "research_q": "向导问题",
        "hypothesis": "向导假设",
        "method_text": "向导方法",
        "result_text": "向导结果",
    }
    paper = {
        "title_hint": "论文引擎标题",
        "topic": "另一标题",
        "research_questions": ["论文引擎问题"],
        "hypotheses": ["论文引擎假设"],
        "generated_sections": {
            "introduction": "引擎已有引言",
            "methods": "引擎手写方法",
            "results": "  ",
            "discussion": "引擎讨论",
        },
    }
    store = Store(tmp_path / "store")
    p = store.import_legacy(
        json.dumps(legacy(wizard, paper), ensure_ascii=False).encode(), "副本"
    )
    assert p["paper"]["title"] == "论文引擎标题"
    assert p["paper"]["sections"] == {
        "introduction": "引擎已有引言",
        "methods": "引擎手写方法",
        "results": "向导结果",
        "discussion": "引擎讨论",
    }
    protocol = p["studies"][0]["protocols"][0]
    assert protocol["question"] == "论文引擎问题"
    assert protocol["hypotheses"] == "论文引擎假设"
    assert p["paper"]["legacy"] == paper


def test_packed_indices_are_explicit_and_do_not_collide_with_columns(tmp_path):
    tables = {
        "系数": {
            "columns": ["变量", "B"],
            "data": [[9, 0.2], [8, 0.5]],
            "index": ["截距", "睡眠"],
            "index_name": "变量",
        },
        "矩阵": {
            "columns": ["压力", "睡眠"],
            "data": [[1, 0.4], [0.4, 1]],
            "index": ["压力", "睡眠"],
            "index_name": None,
        },
        "已有行名": {
            "columns": ["行名", "行名 (2)", "行名 (3)"],
            "data": [[1, 2, 3]],
            "index": ["独立行"],
            "index_name": None,
        },
    }
    original = copy.deepcopy(tables)
    store = Store(tmp_path / "store")
    p = store.import_legacy(
        json.dumps(legacy({}, tables=tables), ensure_ascii=False).encode(), "表格"
    )
    result = p["studies"][0]["runs"][0]["result"]
    by_title = {t["title"]: t for t in result["tables"]}
    assert by_title["系数"]["columns"] == ["变量 (2)", "变量", "B"]
    assert by_title["系数"]["rows"] == [["截距", 9, 0.2], ["睡眠", 8, 0.5]]
    assert by_title["矩阵"]["columns"][0] == "行名"
    assert by_title["矩阵"]["rows"] == [["压力", 1, 0.4], ["睡眠", 0.4, 1]]
    assert by_title["已有行名"]["columns"][0] == "行名 (4)"
    assert result["legacy"]["result_tables"] == original
    assert tables == original
    assert p["studies"][0]["runs"][0]["legacy_summary"] is True


def test_index_length_mismatch_rejected_without_creating_project(tmp_path):
    store = Store(tmp_path / "store")
    tables = {
        "错误表": {
            "columns": ["B"],
            "data": [[0.1], [0.2]],
            "index": ["只有一个行名"],
            "index_name": "变量",
        }
    }
    with pytest.raises(ValueError, match="行名"):
        store.import_legacy(json.dumps(legacy({}, tables=tables)).encode(), "坏表")
    assert store.list_projects() == []


def test_actual_packed_table_index_round_trip_keeps_numeric_and_text_labels(tmp_path):
    from src.output.result_tables import pack_result_tables

    frame = pd.DataFrame(
        {"均值": [3.5, 4.2], "SD": [0.4, 0.6]},
        index=pd.Index(["对照", "处理"], name="条件"),
    )
    packed = pack_result_tables(
        {"_workspace_summary": True, "_saved_tables": {"分组描述": frame}}
    )
    before = frame.copy(deep=True)
    store = Store(tmp_path / "store")
    p = store.import_legacy(
        json.dumps(legacy({}, tables=packed), ensure_ascii=False).encode(), "恢复"
    )
    result = p["studies"][0]["runs"][0]["result"]
    assert result["tables"][0] == {
        "title": "分组描述",
        "columns": ["条件", "均值", "SD"],
        "rows": [["对照", 3.5, 0.4], ["处理", 4.2, 0.6]],
    }
    pd.testing.assert_frame_equal(frame, before)
    restored = store.restore(store.backup(p["id"]))
    assert restored["studies"][0]["runs"][0]["result"] == result


def test_blank_paper_engine_title_does_not_hide_wizard_and_unknown_content_is_archived(
    tmp_path,
):
    wizard = {
        "title": "真实旧题目",
        "research_q": "原研究问题",
        "method_text": "原方法",
        "hypothesis": {"unknown": "仅在源档案保留"},
        "unmapped": {"custom": [1, 2]},
    }
    raw = legacy(
        wizard, {"title_hint": "  ", "topic": "", "generated_sections": {"methods": ""}}
    )
    store = Store(tmp_path / "store")
    p = store.import_legacy(json.dumps(raw, ensure_ascii=False).encode(), "副本")
    assert p["paper"]["title"] == "真实旧题目"
    assert p["paper"]["sections"]["methods"] == "原方法"
    assert p["studies"][0]["protocols"][0]["hypotheses"] == ""
    assert p["studies"][0]["legacy_workspace"]["undergrad_wizard_data"] == wizard


def test_paper_engine_procedure_and_hypothesis_are_used_without_wizard_overwrite(
    tmp_path,
):
    wizard = {
        "title": "向导旧题目",
        "method_text": "向导方法",
        "research_q": "向导问题",
        "hypothesis": "向导假设",
    }
    paper = {
        "topic": "引擎选题",
        "procedure": "引擎内手写程序",
        "hypotheses": ["H1 引擎假设"],
        "generated_sections": {},
    }
    store = Store(tmp_path / "store")
    p = store.import_legacy(
        json.dumps(legacy(wizard, paper), ensure_ascii=False).encode(), "副本"
    )
    assert p["paper"]["title"] == "引擎选题"
    assert p["paper"]["sections"]["methods"] == "引擎内手写程序"
    assert p["studies"][0]["protocols"][0]["hypotheses"] == "H1 引擎假设"
