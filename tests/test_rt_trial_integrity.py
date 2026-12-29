"""RT cleanup must preserve trial identity and reconcile every excluded record."""

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from src.analysis.experimental import clean_rt_trials
from src.desk.tables import transform


def _frame(rt, **columns):
    return pd.DataFrame({"id": "A", "arm": "x", "rt": rt, "ok": 1, **columns})


def _rules(**kwargs):
    specs = {"subject": "id", "condition": "arm", "correct": "ok", "rt": "rt",
             "min_rt": 150, "max_rt": 3000, "trim": "mad", "threshold": 2, "aggregate": False}
    return {"trials": {**specs, **kwargs}}


def _legacy(frame, **changes):
    options = {"subject_col": "id", "rt_col": "rt", "acc_col": "ok", "condition_cols": ["arm"],
               "trim_method": "mad", "trim_threshold": 2}
    result = clean_rt_trials(frame, **{**options, **changes})
    funnel = result.exclusion_funnel
    assert (len(frame)-funnel["剔除试次数"].cumsum()).tolist() == funnel["剩余试次数"].tolist()
    assert result.retained_trials == len(result.clean_trials) == funnel["剩余试次数"].iloc[-1]
    assert result.subject_summary["有效试次数"].sum() == result.retained_trials
    return result


def test_duplicate_labels_do_not_trim_another_subject_or_condition():
    frame = _frame([480, 490, 500, 510, 1800, 1800, 550, 650],
                   id=["A"]*6+["B"]*2, arm=["x"]*5+["y", "x", "x"], marker=range(8))
    frame.index = [4, 0, 0, 1, 4, 4, 4, 1]
    original = frame.copy(deep=True)
    result = _legacy(frame)
    out, audit = transform(frame, _rules())
    assert result.clean_trials.marker.tolist() == out.marker.tolist() == [0, 1, 2, 3, 5, 6, 7]
    assert result.subject_summary.Mean_RT.tolist() == [495., 1800., 600.]
    assert "中位数" in result.apa_text_zh and "1.4826" in result.apa_text_zh
    assert "均值" not in result.apa_text_zh
    assert audit["excluded_n"] == 1
    pd.testing.assert_frame_equal(frame, original)


def test_unknown_flags_are_neither_errors_nor_accuracy_above_one():
    frame = _frame([450, 500, 550, None, 590, 600, 4000],
                   ok=pd.Series([1, 1, 2, 0, pd.NA, 0, 1], dtype="Int64"))
    result = _legacy(frame)
    funnel = result.exclusion_funnel.set_index("步骤")["剔除试次数"]
    assert funnel["剔除缺失或无效的正确性标记"] == 2
    assert funnel["剔除错误试次"] == funnel["剔除缺失或非有限 RT"] == 1
    assert result.subject_summary["正确率"].tolist() == [.75]
    out, audit = transform(frame, _rules())
    assert result.clean_trials.rt.tolist() == out.rt.tolist() == [450, 500]
    assert any("正确性标记有 2 条" in note for note in audit["warnings"])


@pytest.mark.parametrize("rule", ["sd", "mad", "none"])
def test_both_entry_points_keep_identical_observations(rule):
    frame = _frame([150, 3000, 155, 170, 175, 180, 200, 500, 501, 502, 503],
                   ok=["true", "1.0", "1", "0", "false", 2, "1.0000000000000001", 1, 1, 1, 1],
                   id=["A"]*7+[None, "   ", "B", "C"], arm=["x"]*9+[None, " "])
    result = _legacy(frame, trim_method=rule)
    out, audit = transform(frame, _rules(trim=rule))
    assert out.rt.tolist() == result.clean_trials.rt.tolist()
    assert audit["retained_n"] == len(out)
    assert result.subject_summary["正确率"].tolist() == [.6]
    assert set(out.id) == {"A"} and set(out.arm) == {"x"}
    if rule == "none":
        assert out.rt.tolist() == [150, 3000, 155]
        assert "MAD" not in result.apa_text_zh


def test_boundary_equality_constant_groups_and_categorical_keys():
    frame = _frame([150.1, 150.2, 150.3, 300, 300, 300, 2500],
                   arm=pd.Categorical(["a"]*3+["b"]*4, categories=["a", "b", "unused"]))
    sd = _legacy(frame, trim_method="sd", trim_threshold=1)
    assert sd.clean_trials.rt.tolist() == [150.1, 150.2, 150.3, 300, 300, 300]
    result = _legacy(frame)
    out, audit = transform(frame, _rules(aggregate=True))
    assert result.subject_summary["有效试次数"].tolist() == out.Trial_N.tolist() == [3, 4]
    assert audit["retained_n"] == 7 and audit["output_n"] == 2 and audit["excluded_n"] == 0


@pytest.mark.parametrize("values", [[], [None, "missing"], [np.inf, -np.inf], [True, False]])
def test_empty_finite_subset_has_a_stable_summary(values):
    frame = _frame(values)
    result = _legacy(frame)
    assert result.subject_summary.empty and "正确率" in result.subject_summary
    out, audit = transform(frame, _rules(aggregate=True))
    assert out.empty and audit["retained_n"] == 0


@pytest.mark.parametrize("bad", [
    {"trim_method": "typo"}, {"trim_threshold": np.nan}, {"trim_threshold": 0},
    {"min_rt": 3000}, {"max_rt": np.inf}, {"condition_cols": ["absent"]},
    {"condition_cols": ["id"]}, {"acc_col": "absent"}, {"condition_cols": ["arm", "arm"]},
])
def test_cannot_silently_drop_a_requested_filter(bad):
    with pytest.raises(ValueError):
        _legacy(_frame([400, 500, 600]), **bad)


def test_preview_and_saved_version_retain_trial_denominators(tmp_path):
    from tests.test_desk_integration import change, desk, project

    frame = _frame([480, 490, 500, 510, 1800, 600, 640, 705],
                   id=["A"]*5+["B"]*3, ok=[1, 1, 1, 1, 1, 0, 1, 2])
    with contextlib.contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, _, study = project(client)
        reply = client.post(study+"/import", data={"revision": p["revision"]},
                            files={"file": ("trials.csv", frame.to_csv(index=False).encode())})
        assert reply.is_success
        p = reply.json()
        ds = p["studies"][0]["datasets"][0]
        fields = {"dataset_id": ds["id"], "version_id": ds["active_version_id"],
                  "rules": _rules(aggregate=True)}
        preview = change(client, study+"/preview-transform", p, **fields)
        meta = preview["summary"]
        assert [meta[k] for k in ("original_n", "retained_n", "excluded_n", "output_n")] == [8, 5, 3, 2]
        saved = change(client, study+"/transform", p, **fields)
        versions = saved["studies"][0]["datasets"][0]["versions"]
        assert [v["rows"] for v in versions] == [8, 2]
        base = study+"/datasets/"+ds["id"]+"/versions/"
        exact = client.get(base+versions[-1]["id"]+"/export")
        table = pd.read_parquet(io.BytesIO(exact.content))
        assert table.Trial_N.tolist() == [4, 1]
        assert table.Mean_RT.tolist() == [495., 640.]
        assert table.values.tolist() == preview["preview"]["rows"]
