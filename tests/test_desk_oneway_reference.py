"""Check both one-way models against real downloaded, selected-column R scripts."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, generate_code, generate_run_code
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _plan(method="anova", **kwargs):
    return {
        "method": method, "variables": ["y"], "groups": ["arm"],
        "options": {"confidence": .99, **kwargs},
    }


def _frame():
    return pd.DataFrame({
        "y": [1., 2, 2, 2, 6, 7, 8, 7, 10, 12, 13, 13],
        "arm": [2]*4+[10]*4+[3]*4,
        "untouched": ["do-not-copy"]*12,
    })


def _post(fit):
    return next((t["rows"] for t in fit["tables"] if t["title"] == "事后多重比较"), [])


def _replay(tmp_path, frame, plan, fit, check):
    data = export_csv(frame, plan)
    script = generate_run_code({"plan": plan, "result": fit}, "r")
    assert b"do-not-copy" not in data and "do-not-copy" not in script
    _run(tmp_path, script, data, check)


@pytest.mark.parametrize("method", ["anova", "welch_anova"])
def test_blank_and_unassigned_groups_are_excluded_consistently(tmp_path, method):
    frame = _frame()
    frame["arm"] = frame["arm"].astype(object)
    for value, label in [(10000, "　"), (999, None), (np.nan, 10), (np.nan, 2)]:
        frame.loc[len(frame)] = [value, label, "do-not-copy"]
    original = frame.copy(deep=True)
    plan = _plan(method)
    result = analyze(frame, plan)
    meta, stat = result["preprocessing"], result["statistics"]
    assert meta["n_before"] == 16 and meta["rows_removed"] == 4
    assert result["n"] == meta["n_after"] == 12
    assert stat["df1"] == 2
    welch = method == "welch_anova"
    assert stat["f_stat"] == pytest.approx(116.69475847893115 if welch else 108.08571428571429)
    assert stat["df2"] == pytest.approx(5.284403669724772 if welch else 9)
    assert stat["effect_size"] == pytest.approx(.9600304529881994, abs=1.e-12)
    assert (stat["ci_lower"] is None) == welch
    assert len(_post(result)) == 3 and _post(result)[0][1] == pytest.approx(-10.25)
    assert result["group_order_hint"] == "number"
    _replay(tmp_path, frame, plan, result,
            f"near(answer$n,12); near(answer$k,3); near(answer$F,{stat['f_stat']}); "
            f"near(answer$p,{stat['p_value']}); near(answer$df2,{stat['df2']}); "
            f"near(answer$eta2,{stat['effect_size']}); near(post_hoc$difference[1],-10.25); "
            f"near(post_hoc$p_adj[1],{_post(result)[0][3]}); "
            "stopifnot(nrow(post_hoc)==3L,answer$confidence==.99)")
    pd.testing.assert_frame_equal(original, frame)


@pytest.mark.parametrize("method", ["anova", "welch_anova"])
def test_shared_origin_does_not_affect_omnibus_or_comparisons(tmp_path, method):
    frame = _frame()
    plan = _plan(method)
    before = analyze(frame, plan)
    frame["y"] += 1.e15
    fit = analyze(frame, plan)
    for key in ("f_stat", "p_value", "df1", "df2", "effect_size"):
        assert fit["statistics"][key] == pytest.approx(before["statistics"][key], abs=1.e-13)
    assert _post(before) == _post(fit)
    _replay(tmp_path, frame, plan, fit,
            f"near(answer$F,{before['statistics']['f_stat']}); near(post_hoc$difference[1],-10.25)")


@pytest.mark.parametrize("method", ["anova", "welch_anova"])
def test_range_sentinels_and_missing_groups_do_not_contribute_to_the_mean(tmp_path, method):
    frame = _frame()
    frame.loc[12] = [999., 10, "do-not-copy"]
    frame.loc[13] = [np.nan, 2, "do-not-copy"]
    frame.loc[14] = [90., np.nan, "do-not-copy"]
    plan = _plan(method, missing_strategy="mean_imputation", item_ranges={"y": [-100, 100]})
    fit = analyze(frame, plan)
    assert fit["n"] == 14
    assert fit["preprocessing"]["imputed_cells"] == {"y": 2}
    assert fit["preprocessing"]["oob_intercepted"] == {"y": 1}
    groups = [[1, 2, 2, 2, 83/12], [6, 7, 8, 7, 83/12], [10, 12, 13, 13]]
    expected = stats.f_oneway(*groups, equal_var=method == "anova")
    assert fit["statistics"]["f_stat"] == pytest.approx(expected.statistic)
    _replay(tmp_path, frame, plan, fit, f"near(answer$F,{expected.statistic}); near(answer$n,14)")


@pytest.mark.parametrize("ordered", [False, True])
def test_text_and_custom_group_order_go_to_the_paper_without_observations(tmp_path, ordered):
    frame = _frame()
    text = frame["arm"].astype(str)
    frame["arm"] = pd.Categorical(text, categories=["3", "2", "10"], ordered=True) if ordered else text
    plan = _plan("welch_anova")
    fit = analyze(frame, plan)
    assert _post(fit)[0][0] == ("3 vs 2" if ordered else "10 vs 2")
    diff = 10.25 if ordered else 5.25
    assert _post(fit)[0][1] == pytest.approx(diff)
    p = project()
    run = p["studies"][0]["runs"][0]
    run.update(plan=plan, result=fit)
    payload, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        script = z.read("code/analysis-1.R").decode("utf8")
    assert script == generate_run_code(run, "r") and "do-not-copy" not in script
    _run(tmp_path, script, export_csv(frame, plan),
         f'near(post_hoc$difference[1],{diff}); stopifnot(all(post_hoc$method=="Games-Howell"))')


@pytest.mark.parametrize("method", ["anova", "welch_anova"])
def test_negative_omnibus_does_not_trigger_posthoc(tmp_path, method):
    frame = _frame()
    frame["y"] = [1., 2, 3, 4]*3
    plan = _plan(method)
    fit = analyze(frame, plan)
    assert not _post(fit)
    assert fit["statistics"]["p_value"] == pytest.approx(1.)
    _replay(tmp_path, frame, plan, fit, "near(answer$p,1);stopifnot(nrow(post_hoc)==0L)")


def test_replay_rejects_invalid_order_hint_and_does_not_guess_old_group_types():
    spec = _plan()
    assert "缺少分组类型" in generate_code(spec, "r")
    with pytest.raises(ValueError, match="分组顺序"):
        generate_run_code({"plan": spec, "result": {"group_order_hint": [2, 2]}}, "r")


def test_chi_square_keeps_numeric_row_and_column_mode_in_manuscript_archive(tmp_path):
    frame = pd.DataFrame({
        "a": [2]*10+[10]*10, "b": [2]*8+[10]*2+[2]*3+[10]*7,
    })
    spec = {"method": "chi_square", "variables": ["a", "b"], "groups": [], "options": {}}
    fit = analyze(frame, spec)
    assert fit["category_modes"] == ["number", "number"]
    p = project()
    run = p["studies"][0]["runs"][0]
    run.update(plan=spec, result=fit)
    payload, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        script = z.read("code/analysis-1.R").decode("utf8")
    assert script == generate_run_code(run, "r")
    _run(tmp_path, script, export_csv(frame, spec),
         'stopifnot(rownames(tab)[1]=="2",colnames(tab)[1]=="2",tab[1,1]==8)')


@pytest.mark.parametrize("method", ["anova", "welch_anova"])
def test_real_download_keeps_numeric_order_and_rows(tmp_path, method):
    import time
    from contextlib import contextmanager

    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    csv = _frame().to_csv(index=False).encode()
    plan = _plan(method)
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        upload = client.post(study+"/import", data={"revision": p["revision"]},
                             files={"file": ("test.csv", csv)})
        assert upload.is_success
        p = upload.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="one-way-download-1",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        limit = time.monotonic() + 20
        run = p["studies"][0]["runs"][0]
        while run["status"] in {"queued", "running"} and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        assert run["result"]["group_order_hint"] == "number"
        url = study + "/runs/" + run["id"]
        syntax, data = client.get(url+"/syntax/r"), client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
        assert b"do-not-copy" not in data.content and b"untouched" not in data.content
    p = project()
    p["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    payload, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        script = archive.read("code/analysis-1.R").decode("utf8")
    assert script == syntax.json()["code"]
    _run(tmp_path, script, data.content,
         "near(answer$n,12); near(post_hoc$difference[1],-10.25); near(answer$confidence,.99)")


@pytest.mark.parametrize("location", ["body", "label", "cell", "plan", "large_number"])
def test_scan_keeps_identifier_checks_in_text_and_plan_data(location):
    from src.desk.publication import export_parts

    p = project()
    run = p["studies"][0]["runs"][0]
    identifier = "9"*18
    if location == "body":
        p["paper"]["sections"]["results"] = "编号 " + identifier
    elif location == "label":
        run["result"]["tables"][0]["title"] = identifier
    elif location == "cell":
        run["result"]["tables"][0]["rows"][0][0] = "0." + identifier
    elif location == "large_number":
        run["result"]["tables"][0]["rows"][0][0] = int(identifier)
    else:
        run["plan"]["options"] = {"note": identifier}
    with pytest.raises(ValueError, match="id_card"):
        export_parts(reviewed(p))


def test_statistical_fractions_retain_their_numeric_type_and_precision():
    from src.desk.publication import export_parts

    p = project()
    run = p["studies"][0]["runs"][0]
    number = .016291070948440043
    run["result"]["statistics"] = {"ci_lower": number}
    run["result"]["tables"][0]["rows"][0][1] = number
    parts = export_parts(reviewed(p))
    record = parts["runs"][0]["result"]
    assert record["statistics"]["ci_lower"] == number
    assert record["tables"][0]["rows"][0][1] == number


def test_order_indices_are_relative_to_first_valid_measurement(tmp_path):
    from src.analysis.anova import one_way_anova

    frame = pd.DataFrame({
        "y": [np.nan, 8, 1, 2, 9, 10, 30, 31, 3, 11, 32],
        "arm": pd.Categorical(list("CBAABBCCABC"), categories=list("CBA"), ordered=True),
    })
    direct = one_way_anova(frame, "y", "arm")
    plan = _plan()
    fit = analyze(frame, plan)
    assert direct.group_order == fit["group_order_hint"] == [3, 1, 2]
    assert _post(fit)[0][:2] == ["C vs B", 21.5]
    _replay(tmp_path, frame, plan, fit,
            'stopifnot(post_hoc$first[1]=="C",post_hoc$second[1]=="B"); near(post_hoc$difference[1],21.5)')
