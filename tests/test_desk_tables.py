import io
import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.desk.tables import parse_upload, preview, transform


def test_upload_preserves_text_identifier_and_maps_columns():
    payload = "编号,Q1,Q2\n001,1,7\n002,7,1\n".encode()
    frame, meta = parse_upload(
        payload, "../answers.csv", {"text_columns": ["编号"], "rename": {"Q1": "压力1"}}
    )
    assert frame["编号"].tolist() == ["001", "002"]
    assert frame.columns.tolist() == ["编号", "压力1", "Q2"]
    assert meta["filename"] == "answers.csv"
    with pytest.raises(ValueError, match="重复"):
        parse_upload(payload, "answers.csv", {"rename": {"Q1": "Q2"}})


def test_preview_is_strict_json_and_reports_whole_dataset():
    frame = pd.DataFrame({"x": [1, np.nan, np.inf], "id": ["01", "02", "03"]})
    result = preview(frame, offset=1, limit=1)
    assert result["total"] == 3
    assert result["rows"] == [[None, "02"]]
    assert result["profile"][0]["missing"] == 1
    assert result["profile"][0]["mean"] == 1
    json.dumps(result, allow_nan=False)


def test_reverse_and_missing_scoring_uses_confirmed_coverage():
    frame = pd.DataFrame({"a": [1, 7, 4], "b": [7, 1, 99]})
    original = frame.copy(deep=True)
    out, summary = transform(
        frame,
        {
            "missing_values": {"b": [99]},
            "scales": [
                {
                    "name": "score",
                    "items": ["a", "b"],
                    "reverse": ["b"],
                    "min": 1,
                    "max": 7,
                    "min_answered": 2,
                    "method": "mean",
                }
            ],
        },
    )
    assert out["score"].iloc[:2].tolist() == [1, 7]
    assert pd.isna(out["score"].iloc[2])
    assert summary["scales"][0]["insufficient"] == 1
    assert summary["original_n"] == summary["retained_n"] == 3
    assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match="越界"):
        transform(frame, {"reverse": [{"column": "b", "min": 1, "max": 7}]})
    with pytest.raises(ValueError, match="最低"):
        transform(
            frame, {"scales": [{"name": "bad", "items": ["a"], "min_answered": 0}]}
        )


def test_filters_do_not_silently_keep_missing_comparisons():
    frame = pd.DataFrame({"age": [18, 19, np.nan], "group": ["a", "b", None]})
    out, summary = transform(
        frame, {"filters": [{"column": "age", "op": "gte", "value": 19}]}
    )
    assert out["age"].tolist() == [19]
    assert summary["excluded_n"] == 2
    with pytest.raises(ValueError):
        transform(frame, {"filters": [{"column": "age", "op": "gte", "value": "nan"}]})
    with pytest.raises(ValueError):
        transform(frame, {"rename": {"age": "group"}})


def test_trial_filtering_and_aggregation_match_hand_calculation():
    frame = pd.DataFrame(
        {
            "id": ["01"] * 6 + ["02"],
            "condition": ["a"] * 7,
            "phase": ["practice", "test", "test", "test", "test", "test", "test"],
            "correct": [1, 1, 1, 0, 1, 1, 1],
            "rt": [400, 200, 400, 300, 9999, np.nan, 600],
        }
    )
    rules = {
        "trials": {
            "subject": "id",
            "condition": "condition",
            "rt": "rt",
            "correct": "correct",
            "phase": "phase",
            "phase_value": "test",
            "min_rt": 150,
            "max_rt": 1000,
            "aggregate": True,
            "unit": "ms",
        }
    }
    out, summary = transform(frame, rules)
    assert out[["id", "Mean_RT", "Trial_N"]].values.tolist() == [
        ["01", 300, 2],
        ["02", 600, 1],
    ]
    assert summary["original_n"] == 7
    assert summary["retained_n"] == 3
    assert summary["excluded_n"] == 4
    assert summary["output_n"] == 2
    assert len(frame) == 7


def test_offline_trial_defaults_exclude_practice_timeouts_and_incomplete_receipts():
    frame = pd.DataFrame(
        {
            "participant_id": ["01"] * 4,
            "condition": ["a"] * 4,
            "rt_ms": [450, 600, 2000, 800],
            "practice": [True, False, False, False],
            "timed_out": [False, False, True, False],
            "correct": [True] * 4,
            "collection_status": ["completed"] * 3 + ["interrupted"],
        }
    )
    original = frame.copy(deep=True)
    out, summary = transform(
        frame,
        {
            "trials": {
                "subject": "participant_id",
                "rt": "rt_ms",
                "condition": "condition",
                "min_rt": 150,
                "max_rt": 3000,
                "aggregate": True,
            }
        },
    )
    assert out[["Mean_RT", "Trial_N"]].values.tolist() == [[600, 1]]
    assert summary["retained_n"] == 1
    assert summary["excluded_n"] == 3
    assert_frame_equal(frame, original)


def test_offline_three_trial_repro_and_string_flags():
    frame = pd.DataFrame(
        {
            "id": ["01"] * 3,
            "rt": [450, 600, 2000],
            "practice": ["true", "false", "false"],
            "timed_out": ["false", "false", "true"],
        }
    )
    out, summary = transform(
        frame, {"trials": {"subject": "id", "rt": "rt", "aggregate": True}}
    )
    assert out["Mean_RT"].tolist() == [600]
    assert out["Trial_N"].tolist() == [1]
    assert summary["excluded_n"] == 2


def test_trial_missing_flags_are_declared_not_guessed_and_can_be_explicitly_ignored():
    frame = pd.DataFrame({"id": ["01", "01"], "rt": [400, 600]})
    out, summary = transform(
        frame, {"trials": {"subject": "id", "rt": "rt", "aggregate": True}}
    )
    assert out["Mean_RT"].tolist() == [500]
    assert any("练习" in s and "未" in s for s in summary["warnings"])
    flagged = frame.assign(practice=[True, False])
    out, summary = transform(
        flagged,
        {"trials": {"subject": "id", "rt": "rt", "practice": None, "aggregate": True}},
    )
    assert out["Mean_RT"].tolist() == [500]
    assert any("练习" in s for s in summary["warnings"])


def test_excel_sheet_can_be_selected_without_mutating_upload():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"v": [1]}).to_excel(writer, sheet_name="问卷", index=False)
        pd.DataFrame({"v": [2, 3]}).to_excel(writer, sheet_name="实验", index=False)
    frame, meta = parse_upload(
        buffer.getvalue(), "research.xlsx", {"sheet_name": "实验"}
    )
    assert frame["v"].tolist() == [2, 3]
    assert meta["sheets"] == ["问卷", "实验"]


def test_empty_or_unknown_rules_are_actionable():
    with pytest.raises(ValueError, match="为空"):
        parse_upload(b"", "file.csv")
    with pytest.raises(ValueError, match="未知"):
        transform(pd.DataFrame({"a": [1]}), {"execute": "pass"})


def test_incomplete_collection_records_are_visible_and_optionally_excluded():
    frame = pd.DataFrame(
        {
            "id": ["01", "02"],
            "collection_status": ["completed", "interrupted"],
            "Q1": [5, 1],
        }
    )
    shown = preview(frame)
    assert "1 条未完成" in shown["warnings"][0]
    out, summary = transform(frame, {"questionnaire": {"completed_only": True}})
    assert out["id"].tolist() == ["01"]
    assert summary["excluded_n"] == 1
    assert len(frame) == 2


def test_questionnaire_graphical_rules_convert_milliseconds_and_report_each_exclusion():
    frame = pd.DataFrame(
        {
            "completion": ["done", "done", "paused", "done"],
            "duration_ms": [59000, 60000, 90000, 70000],
            "Q1": [1, 1, 2, 4],
            "Q2": [2, 2, 3, 4],
            "Q3": [99, 3, 4, 4],
        }
    )
    original = frame.copy(deep=True)
    rules = {
        "missing_values": {"Q3": [99]},
        "questionnaire": {
            "completed_only": True,
            "completed_column": "completion",
            "completed_value": "done",
            "duration": "duration_ms",
            "duration_unit": "ms",
            "min_seconds": 60,
            "items": ["Q1", "Q2", "Q3"],
            "max_longstring": 2,
        },
    }
    out, summary = transform(frame, rules)
    assert out[["Q1", "Q2", "Q3"]].values.tolist() == [[1, 2, 3]]
    assert summary["original_n"] == 4
    assert summary["excluded_n"] == 3
    assert [s.get("excluded") for s in summary["steps"]] == [None, 1, 1, 1]
    assert_frame_equal(frame, original)


def test_questionnaire_duration_seconds_and_invalid_units():
    frame = pd.DataFrame({"duration": ["59秒", "1分", "2分15秒"]})
    out, summary = transform(
        frame,
        {
            "questionnaire": {
                "duration": "duration",
                "duration_unit": "s",
                "min_seconds": 60,
            }
        },
    )
    assert out["duration"].tolist() == ["1分", "2分15秒"]
    assert summary["excluded_n"] == 1
    with pytest.raises(ValueError, match="单位"):
        transform(
            frame,
            {"questionnaire": {"duration": "duration", "duration_unit": "minutes"}},
        )


@pytest.mark.parametrize(
    "rules",
    [{"scales": None}, {"filters": ["x"]}, {"trials": []}, {"missing_values": []}],
)
def test_malformed_rule_containers_fail_as_input_errors(rules):
    with pytest.raises(ValueError):
        transform(pd.DataFrame({"a": [1]}), rules)


def test_nested_json_preview_and_booleans_remain_strict_json():
    frame = pd.DataFrame(
        {"response": [{"Q1": 4}, {"Q1": 5}], "correct": np.array([True, False])}
    )
    value = preview(frame)
    assert value["rows"][0][1] is True
    assert value["profile"][0]["unique"] == 2
    json.dumps(value, allow_nan=False)


def test_dataset_http_preview_commit_and_revision_guard(tmp_path):
    from fastapi.testclient import TestClient

    from src.desk.api import create_app

    app = create_app(
        tmp_path / "desk",
        origin="http://testserver",
        ticket="sample-launch",
        dist=tmp_path / "none",
    )
    with TestClient(app, headers={"X-Psy-Client": "desktop"}) as client:
        response = client.post(
            "/v1/session", headers={"X-Psy-Ticket": "sample-launch"}, json={}
        )
        assert response.status_code == 200
        project = client.post("/v1/projects", json={"name": "问卷数据验收"}).json()
        pid, sid = project["id"], project["studies"][0]["id"]
        prefix = f"/v1/projects/{pid}/studies/{sid}"
        upload = {"file": ("sample.csv", b"id,Q1,Q2\n001,1,7\n002,7,1\n", "text/csv")}
        settings = {
            "revision": project["revision"],
            "name": "问卷",
            "options": json.dumps({"text_columns": ["id"]}),
        }
        probe = client.post(prefix + "/import-preview", data=settings, files=upload)
        assert probe.status_code == 200, probe.text
        assert probe.json()["preview"]["rows"][0][0] == "001"
        imported = client.post(prefix + "/import", data=settings, files=upload)
        assert imported.status_code == 200, imported.text
        project = imported.json()
        dataset = project["studies"][0]["datasets"][0]
        original = dataset["versions"][0]
        body = {
            "revision": project["revision"],
            "dataset_id": dataset["id"],
            "version_id": original["id"],
            "rules": {
                "scales": [
                    {
                        "name": "score",
                        "items": ["Q1", "Q2"],
                        "reverse": ["Q2"],
                        "min": 1,
                        "max": 7,
                    }
                ]
            },
        }
        prepared = client.post(prefix + "/preview-transform", json=body)
        assert prepared.status_code == 200, prepared.text
        assert prepared.json()["preview"]["rows"][0][-1] == 1
        applied = client.post(prefix + "/transform", json=body)
        assert applied.status_code == 200, applied.text
        assert len(applied.json()["studies"][0]["datasets"][0]["versions"]) == 2
        repeated = client.post(prefix + "/transform", json=body)
        assert repeated.status_code == 409
        unchanged = client.get(
            prefix + f"/datasets/{dataset['id']}/versions/{original['id']}"
        )
        assert unchanged.json()["columns"] == ["id", "Q1", "Q2"]
        assert unchanged.json()["rows"] == [["001", 1, 7], ["002", 7, 1]]


def test_declarative_computed_columns_and_recoding_preserve_originals():
    source = pd.DataFrame(
        {
            "id": ["01", "02", "03"],
            "x": [1.0, 2.0, 3.0],
            "y": [2.0, 4.0, 0.0],
            "group": ["a", "b", None],
        }
    )
    original = source.copy(deep=True)
    out, audit = transform(
        source,
        {
            "compute": [
                {"name": "z", "op": "zscore", "columns": ["x"]},
                {"name": "center", "op": "center", "columns": ["x"]},
                {"name": "ratio", "op": "ratio", "columns": ["x", "y"]},
                {"name": "total", "op": "sum", "columns": ["x", "y"]},
            ],
            "recode": [
                {
                    "column": "group",
                    "name": "group_num",
                    "mapping": [{"from": "a", "to": 0}, {"from": "b", "to": 1}],
                    "otherwise": "missing",
                }
            ],
        },
    )
    assert out["z"].tolist() == [-1, 0, 1]
    assert out["center"].tolist() == [-1, 0, 1]
    assert out["total"].tolist() == [3, 6, 3]
    assert out["ratio"].iloc[:2].tolist() == [0.5, 0.5]
    assert pd.isna(out["ratio"].iloc[2])
    assert out["group_num"].iloc[:2].tolist() == [0, 1]
    assert any("分母为零" in w for w in audit["warnings"])
    assert_frame_equal(source, original)


@pytest.mark.parametrize(
    "spec",
    [
        {
            "name": "bad",
            "op": "eval",
            "columns": ["x"],
            "expression": '__import__("os")',
        },
        {"name": "x", "op": "center", "columns": ["x"]},
        {"name": "bad", "op": "ratio", "columns": ["x"]},
        {"name": "bad", "op": "zscore", "columns": ["y"]},
    ],
)
def test_computation_rejects_arbitrary_code_overwrites_and_invalid_inputs(spec):
    with pytest.raises(ValueError):
        transform(pd.DataFrame({"x": [1, 2], "y": [2, 2]}), {"compute": [spec]})


def test_long_to_wide_preserves_subject_pairing_and_missing_condition():
    source = pd.DataFrame(
        {
            "id": ["001", "001", "001", "002", "002", "003"],
            "condition": ["pre", "pre", "post", "post", "pre", "pre"],
            "rt": [200, 400, 500, 700, 300, 600],
        }
    )
    out, summary = transform(
        source,
        {
            "pivot": {
                "subject": "id",
                "condition": "condition",
                "value": "rt",
                "aggregation": "mean",
            }
        },
    )
    assert out.columns.tolist() == ["id", "pre", "post"]
    assert out["id"].tolist() == ["001", "002", "003"]
    assert out["pre"].tolist() == [300, 300, 600]
    assert out["post"].iloc[:2].tolist() == [500, 700]
    assert pd.isna(out["post"].iloc[2])
    assert summary["retained_n"] == 6
    assert summary["output_n"] == 3
    assert summary["paired_columns"] == ["pre", "post"]
    assert any("1 名被试" in w for w in summary["warnings"])
    with pytest.raises(ValueError, match="多条记录"):
        transform(
            source,
            {
                "pivot": {
                    "subject": "id",
                    "condition": "condition",
                    "value": "rt",
                    "aggregation": "error",
                }
            },
        )


def test_dictionary_is_checked_and_import_mapping_schema_is_bound_to_file():
    frame = pd.DataFrame({"a": [1, 2]})
    _, summary = transform(
        frame, {"dictionary": {"a": {"label": "量表第一题", "min": 1, "max": 7}}}
    )
    assert summary["dictionary"]["a"]["label"] == "量表第一题"
    with pytest.raises(ValueError):
        transform(frame, {"dictionary": {"missing": {}}})
    with pytest.raises(ValueError):
        transform(frame, {"dictionary": {"a": {"min": 7, "max": 1}}})
    with pytest.raises(ValueError, match="映射不一致"):
        parse_upload(b"a,b\n1,2\n", "data.csv", {"expected_columns": ["a", "old"]})
    parsed, _ = parse_upload(
        b"a,b\n1,2\n",
        "data.csv",
        {"expected_columns": ["a", "b"], "rename": {"a": "x"}},
    )
    assert parsed.columns.tolist() == ["x", "b"]


def test_long_wide_output_runs_the_real_paired_analysis():
    from src.desk.engine import analyze

    source = pd.DataFrame(
        {
            "id": ["001", "001", "002", "002", "003", "003"],
            "condition": ["pre", "post"] * 3,
            "rt": [300, 500, 400, 700, 500, 900],
        }
    )
    wide, _ = transform(
        source,
        {
            "pivot": {
                "subject": "id",
                "condition": "condition",
                "value": "rt",
                "aggregation": "error",
            }
        },
    )
    result = analyze(
        wide,
        {
            "method": "paired_ttest",
            "variables": ["pre", "post"],
            "groups": [],
            "options": {},
        },
    )
    assert result["n"] == 3
    assert any(
        "配对" in t["title"] or "t" in t["title"].lower() for t in result["tables"]
    )
    json.dumps(result, allow_nan=False)


def test_pivot_keeps_observed_subjects_with_empty_values_without_fabricating_categories():
    source = pd.DataFrame(
        {
            "id": pd.Categorical(["01", "02"], categories=["01", "02", "unused"]),
            "condition": ["pre", "post"],
            "rt": [np.nan, 500],
        }
    )
    wide, _ = transform(
        source, {"pivot": {"subject": "id", "condition": "condition", "value": "rt"}}
    )
    assert wide["id"].tolist() == ["01", "02"]
    assert wide.columns.tolist() == ["id", "pre", "post"]
    assert pd.isna(wide.loc[0, "pre"])


def test_attention_answer_rule_has_a_visible_exclusion_step():
    frame = pd.DataFrame({"attention": [3, 1, None], "score": [4, 6, 5]})
    cleaned, summary = transform(
        frame,
        {"questionnaire": {"attention": [{"column": "attention", "expected": 3}]}},
    )
    assert cleaned["score"].tolist() == [4]
    assert summary["excluded_n"] == 2
    assert summary["steps"][0]["excluded"] == 2
    assert "注意力检查" in summary["steps"][0]["step"]


def test_saved_import_mappings_are_study_scoped_and_checked_against_new_files(tmp_path):
    from fastapi.testclient import TestClient

    from src.desk.api import create_app

    app = create_app(
        tmp_path / "desk",
        origin="http://testserver",
        ticket="mapping-test",
        dist=tmp_path / "none",
    )
    with TestClient(app, headers={"X-Psy-Client": "desktop"}) as client:
        assert (
            client.post(
                "/v1/session", headers={"X-Psy-Ticket": "mapping-test"}, json={}
            ).status_code
            == 200
        )
        project = client.post("/v1/projects", json={"name": "映射隔离"}).json()
        pid, sid = project["id"], project["studies"][0]["id"]
        prefix = f"/v1/projects/{pid}/studies/{sid}"
        mapping = {
            "revision": project["revision"],
            "name": "外部问卷",
            "source_columns": ["编号", "Q1"],
            "options": {"text_columns": ["编号"], "rename": {"Q1": "压力1"}},
        }
        saved = client.post(prefix + "/import-mappings", json=mapping)
        assert saved.status_code == 200, saved.text
        project = saved.json()
        assert project["studies"][0]["import_mappings"][0]["options"]["rename"] == {
            "Q1": "压力1"
        }
        project = client.post(
            f"/v1/projects/{pid}/studies",
            json={"revision": project["revision"], "name": "研究二"},
        ).json()
        assert "import_mappings" not in project["studies"][1]
        options = {**mapping["options"], "expected_columns": mapping["source_columns"]}
        files = {"file": ("data.csv", "编号,Q1\n001,5\n".encode(), "text/csv")}
        good = client.post(
            prefix + "/import-preview",
            data={"revision": project["revision"], "options": json.dumps(options)},
            files=files,
        )
        assert good.status_code == 200, good.text
        assert good.json()["preview"]["rows"] == [["001", 5]]
        bad = client.post(
            prefix + "/import-preview",
            data={"revision": project["revision"], "options": json.dumps(options)},
            files={"file": ("wrong.csv", b"other,Q1\n1,5\n", "text/csv")},
        )
        assert bad.status_code == 422
        before = client.get(f"/v1/projects/{pid}").json()
        assert not before["studies"][0]["datasets"]
        other = client.post("/v1/projects", json={"name": "另一项目"}).json()
        mismatch = client.post(
            f"/v1/projects/{other['id']}/studies/{sid}/import-mappings",
            json={**mapping, "revision": other["revision"]},
        )
        assert mismatch.status_code == 404
        after = client.get(f"/v1/projects/{other['id']}").json()
        assert "import_mappings" not in after["studies"][0]
