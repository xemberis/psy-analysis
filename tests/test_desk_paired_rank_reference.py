"""Paired ranks in actual desk records, downloaded scripts and the paper archive."""

import io
import time
import zipfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, catalog, generate_run_code
from src.desk.migration import upgrade_plan
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _spec(*cols, **options):
    return {
        "method": "wilcoxon" if len(cols) == 2 else "friedman",
        "variables": list(cols), "groups": [], "options": options,
    }


def _replay(tmp_path, data, spec, result, check):
    code = generate_run_code({"plan": spec, "result": result}, "r")
    csv = export_csv(data, spec)
    assert b"not_in_export" not in csv
    _run(tmp_path, code, csv, check)


def _paired():
    return pd.DataFrame({"a": [3.]*5+[1., np.nan], "b": [2.]*5+[1., 3.],
                         "unused": ["not_in_export"]*7})


def test_signed_rank_keeps_zero_difference_out_of_sign_test(tmp_path):
    frame = _paired()
    for cols, direction in [(("a", "b"), 1), (("b", "a"), -1)]:
        plan = _spec(*cols)
        result = analyze(frame, plan)
        info = result["statistics"]
        assert result["n"] == info["n_complete"] == result["preprocessing"]["n_after"] == 6
        assert info["n_effective"] == 5 and info["zero_differences"] == 1
        assert info["statistic"] == 0 and info["effect_size"] == direction
        assert info["p_value"] == 2/32 and info["p_method"] == "sign_flip"
        assert not any(t["title"] == "描述统计" for t in result["tables"])
        _replay(tmp_path, frame, plan, result, f"""
stopifnot(answer$N==6,answer$nonzero==5,answer$zero==1,answer$p_method=="sign_flip")
near(answer$test[1],0)
near(answer$test[2],2/32)
near(answer$test[3],{direction})
""")


@pytest.mark.parametrize("last,w,p", [
    (.2, 4.5, 18/256),
    (np.nextafter(.2, 1), 1, 4/256),
    ("0.2000000000000000001", 1, 4/256),
])
def test_true_ties_and_adjacent_decimal_inputs(tmp_path, last, w, p):
    frame = pd.DataFrame({"x": [.4]*7+[last], "y": [.3]*8})
    plan = _spec("x", "y")
    original = frame.copy(deep=True)
    result = analyze(frame, plan)
    assert result["statistics"]["p_value"] == p
    assert result["statistics"]["statistic"] == w
    _replay(tmp_path, frame, plan, result, f"near(answer$test[1],{w}); near(answer$test[2],{p})")
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("n", [9, 10])
def test_switch_is_based_on_nonzero_count(tmp_path, n):
    frame = pd.DataFrame({"x": [3]*n+[2]*3, "y": [2]*(n+3)})
    spec = _spec("x", "y")
    fit = analyze(frame, spec)
    info = fit["statistics"]
    expected = 2/(2**n) if n == 9 else 2*stats.norm.sf(np.sqrt(n))
    assert info["n_effective"] == n and info["n_complete"] == n+3
    assert info["p_value"] == pytest.approx(expected)
    _replay(tmp_path, frame, spec, fit, f"near(answer$test[2],{expected})")


def test_friedman_subject_filter_and_ties(tmp_path):
    d = pd.DataFrame({"测量🕐": [1., 2., 3., 4., 5., np.inf],
                      "测量②": [2., 1., 4., 3., 5., 5.], "c": [4., 1., 4., 5., 2., 5.]})
    for cols in (list(d), list(d)[::-1]):
        spec = _spec(*cols)
        fit = analyze(d, spec)
        info = fit["statistics"]
        assert info["statistic"] == pytest.approx(6/17)
        assert info["effect_size"] == pytest.approx(6/170)
        assert info["p_value"] == pytest.approx(np.exp(-3/17))
        assert info["df"] == 2 and fit["n"] == 5
        assert fit["preprocessing"]["rows_removed"] == 1
        _replay(tmp_path, d, spec, fit, """
stopifnot(answer$N==5,answer$df==2)
near(answer$test[1],6/17)
near(answer$test[3],6/170)
""")


@pytest.mark.parametrize("names", [("a", "b"), ("a", "b", "c")])
def test_imputation_does_not_create_extra_nonzero_differences(tmp_path, names):
    frame = pd.DataFrame({"a": [.1, .2, .3, 999.], "b": [0., .2, .4, .2], "c": [.1, .2, .3, .2]})
    plan = _spec(*names, missing_strategy="mean_imputation", item_ranges={"a": [0, 1]})
    result = analyze(frame, plan)
    assert result["statistics"]["effect_size"] == 0
    assert result["preprocessing"]["imputed_cells"] == {"a": 1}
    assert result["preprocessing"]["oob_intercepted"] == {"a": 1}
    if len(names) == 2:
        assert result["statistics"]["n_effective"] == 2
    _replay(tmp_path, frame, plan, result, """
near(answer$test[2],1)
near(answer$test[3],0)
stopifnot(answer$imputed[[1]]==1,answer$excluded[[1]]==1)
""")


def test_catalog_migration_preserves_only_selected_bounds():
    options = {row["id"]: row["options"] for row in catalog()}
    for method in ["wilcoxon", "friedman"]:
        assert "item_ranges" in options[method]
    old = {
        "test_type": "wilcoxon_signed_rank", "dependent_vars": ["a", "b"],
        "missing_strategy": "mean_imputation", "item_ranges": {"a": [0, 1], "other": [0, 1]},
    }
    new = upgrade_plan(old)
    assert new["method"] == "wilcoxon"
    assert new["options"]["item_ranges"] == {"a": [0, 1]}


def test_invalid_pairs_and_spreadsheet_text_are_rejected():
    data = pd.DataFrame({"a": [1., 2., 3.], "b": [1., 2., 3.], "c": [1., 2., 3.]})
    for columns in (["a", "b"], ["a", "b", "c"]):
        with pytest.raises(ValueError):
            analyze(data, _spec(*columns))
    for bad in ["-5+1", "@cmd", "+2+3", " =10"]:
        with pytest.raises(ValueError):
            export_csv(data.assign(b=[0., bad, 4.]), _spec("a", "b"))
    csv = export_csv(data.assign(b=["-1.2", "+2", "4"]), _spec("a", "b"))
    assert b'"-1.2"' in csv and b'"+2"' not in csv


def test_download_and_replay_from_paper(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    frame, plan = _paired(), _spec("a", "b")
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        result = client.post(study+"/import", data={"revision": p["revision"]},
                             files={"file": ("paired.csv", frame.to_csv(index=False).encode())})
        assert result.is_success
        p = result.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="paired-ranks-download",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        run = p["studies"][0]["runs"][0]
        limit = time.monotonic()+20
        while run["status"] in ("queued", "running") and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study+"/runs/"+run["id"]
        syntax, data = client.get(url+"/syntax/r"), client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
    assert b"not_in_export" not in data.content and b"unused" not in data.content
    paper = project()
    paper["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    contents, _, _ = export_file(reviewed(paper), "zip")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        code = archive.read("code/analysis-1.R").decode("utf8")
        assert "0.0625" in archive.read("analysis-records.json").decode("utf8")
    assert code == syntax.json()["code"]
    assert run["result"]["statistics"]["n_effective"] == 5
    _run(tmp_path, code, data.content, """
near(answer$test[1],0)
near(answer$test[2],.0625)
stopifnot(answer$N==6,answer$nonzero==5)
""")


def test_decimal_cancellation_is_zero_for_pair_and_repeated_ranks(tmp_path):
    frame = pd.DataFrame({"x": [.1, .2, -.3, None], "y": [0., .1, -.2, 0.], "z": [.1, .2, -.3, 0.]})
    for names in [("x", "y"), ("x", "y", "z")]:
        plan = _spec(*names, missing_strategy="mean_imputation")
        fit = analyze(frame, plan)
        if len(names) == 2:
            assert fit["statistics"]["n_effective"] == 3
            assert fit["statistics"]["statistic"] == 2
            check = "stopifnot(answer$nonzero==3); near(answer$test[1],2)"
        else:
            assert fit["statistics"]["statistic"] == pytest.approx(2/3)
            check = "near(answer$test[1],2/3)"
        _replay(tmp_path, frame, plan, fit, check)


@pytest.mark.parametrize("values,expected", [
    ([.1, .2, -.3], 0.),
    ([.4, .5, .6, np.nan], .5),
    ([-.1, .3, .1, np.inf], .1),
    ([.2, np.nextafter(.2, 1), np.nextafter(.2, 1)], np.nextafter(.2, 1)),
])
def test_mean_uses_only_exactly_reversible_ticks(values, expected):
    from src.analysis.matrix_pair import matrix_mean

    assert matrix_mean(values) == expected
    assert matrix_mean(values[::-1]) == expected
