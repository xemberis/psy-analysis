"""Check the wide repeated-measures desk, saved settings, and actual R exports."""

import io
import time
import zipfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, catalog, generate_code, generate_run_code
from src.desk.migration import upgrade_plan
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed
from tests.test_repeated_reproduction import data

NAMES = ["前测", "过程🚩", 'R "time"', "后测"]


def _frame():
    frame = data()
    frame.columns = NAMES
    frame["ignore"] = np.nan
    frame["other"] = "not-in-the-replay"
    return frame


def _plan(**opts):
    return {"method": "repeated_anova", "variables": NAMES, "groups": [], "options": opts}


def _report(fit):
    table = next(t for t in fit["tables"] if t["title"] == "重复测量报告")
    return dict(zip(table["columns"], table["rows"][0], strict=True))


def _script(plan, fit):
    p = project()
    run = p["studies"][0]["runs"][0]
    run.update(plan=plan, result=fit)
    payload, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        script = z.read("code/analysis-1.R").decode("utf8")
        assert "重复测量报告" in z.read("analysis-records.json").decode("utf8")
        assert not any(n.endswith(("data.csv", ".parquet")) for n in z.namelist())
    assert script == generate_run_code(run, "r")
    return script


def test_corrected_inference_and_unicode_names_round_trip(tmp_path):
    frame = _frame()
    original = frame.copy(deep=True)
    plan = _plan(confidence=.99, seed=17, n_bootstrap=199)
    fit = analyze(frame, plan)
    assert fit["n"] == 8 and fit["n_range"] == [8, 8]
    s = fit["statistics"]
    assert s["p_uncorrected"] == pytest.approx(.0422502431232032)
    assert s["p_value"] == pytest.approx(.111449232560772)
    assert s["correction"] == "Greenhouse-Geisser" and s["f_stat"] == pytest.approx(3.25)
    assert s["df1"] == pytest.approx(1.0534904505) and s["df2"] == pytest.approx(7.37443315)
    assert "0.1114" in fit["summary"] and "0.0423" not in fit["summary"]
    assert "未校正" in fit["tables"][0]["title"]
    row = _report(fit)
    assert row["报告 p"] == s["p_value"] and row["F"] == s["f_stat"]
    assert row["随机种子"] == 17 and row["有效次数"] == 199
    assert s["ci_lower"] == pytest.approx(.116575560339)
    assert s["ci_upper"] == pytest.approx(.985683224017)
    raw = export_csv(frame, plan)
    assert b"not-in-the-replay" not in raw and b"ignore" not in raw
    script = _script(plan, fit)
    _run(tmp_path, "set.seed(100); old <- .Random.seed\n"+script, raw, """
stopifnot(identical(.Random.seed,old),answer$adjusted==1,answer$n==8,answer$k==4)
near(answer$f,3.25);near(answer$report_p,.111449232560772);near(answer$p,.0422502431232032)
near(answer$lower,.116575560339);near(answer$upper,.985683224017)
stopifnot(answer$seed==17,answer$draws==199,answer$valid==199)
""")
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("method", ["repeated_anova", "rm_anova", "repeated_measures_anova"])
def test_migrated_bounds_stay_attached_to_selected_columns_only(method):
    raw = {
        "test_type": method, "dependent_vars": NAMES, "confidence_level": .99,
        "missing_strategy": "mean_imputation", "bootstrap_seed": 17, "n_bootstrap": 42,
        "item_ranges": {NAMES[0]: [-20, 20], "ignore": [1, 5]},
    }
    plan = upgrade_plan(raw)
    assert plan["method"] == "repeated_anova" and plan["legacy"] == raw
    assert plan["options"] == {
        "confidence": .99, "seed": 17, "n_bootstrap": 42,
        "missing_strategy": "mean_imputation", "item_ranges": {NAMES[0]: [-20, 20]},
    }
    frame = _frame()
    frame.loc[0, NAMES[0]] = 999.
    frame.loc[1, NAMES[1]] = np.nan
    fit = analyze(frame, plan)
    assert fit["preprocessing"]["imputed_cells"] == {NAMES[0]: 1, NAMES[1]: 1}
    assert fit["preprocessing"]["oob_intercepted"] == {NAMES[0]: 1}
    assert fit["statistics"]["p_value"] == pytest.approx(.109053271455)
    assert any("少于 100" in w for w in fit["warnings"])
    assert _report(fit)["有效次数"] == 42
    assert raw["item_ranges"]["ignore"] == [1, 5]


def test_two_conditions_reduce_to_squared_t_and_retain_listwise_counts(tmp_path):
    frame = _frame()
    frame.loc[0, NAMES[0]] = np.nan
    frame.loc[1, NAMES[1]] = np.inf
    plan = _plan(n_bootstrap=0)
    plan["variables"] = NAMES[:2]
    fit = analyze(frame, plan)
    reference = stats.ttest_rel(frame.iloc[2:, 0], frame.iloc[2:, 1])
    s = fit["statistics"]
    assert fit["preprocessing"]["rows_removed"] == 2 and fit["n"] == 6
    assert s["f_stat"] == pytest.approx(reference.statistic**2)
    assert s["p_value"] == pytest.approx(reference.pvalue)
    assert s["correction"] == "none" and s["bootstrap_valid"] == 0
    assert _report(fit)["ηG² 下限"] is None
    assert not any(t["title"] == "球形性检验" for t in fit["tables"])
    _run(tmp_path, generate_code(plan, "r"), export_csv(frame, plan),
         f"near(answer$report_p,{reference.pvalue});stopifnot(answer$n==6,is.na(answer$lower),answer$valid==0)")


def test_small_n_missing_sphericity_and_ineffective_draws(tmp_path):
    frame = pd.DataFrame([[0., 0., 0., 0.], [0., 0., 0., 1.]], columns=NAMES)
    plan = _plan(seed=0, n_bootstrap=100)
    fit = analyze(frame, plan)
    stats_ = fit["statistics"]
    assert fit["n"] == 2 and stats_["correction"] == "Greenhouse-Geisser"
    assert 1 < stats_["bootstrap_valid"] < 100
    assert "无法检验球形性" in fit["summary"] and any("有效重抽" in w for w in fit["warnings"])
    assert stats_["df1"] == pytest.approx(1)
    _run(tmp_path, generate_code(plan, "r"), export_csv(frame, plan),
         f"stopifnot(answer$adjusted==1, is.na(answer$W), answer$valid=={stats_['bootstrap_valid']})")


@pytest.mark.parametrize("option", [
    {"seed": -1}, {"seed": 2**31}, {"seed": "9"}, {"seed": True}, {"n_bootstrap": 1},
    {"n_bootstrap": False}, {"n_bootstrap": .5}, {"n_bootstrap": 20001},
    {"confidence": 1}, {"missing_strategy": "pairwise"}, {"item_ranges": {"other": [1, 2]}},
])
def test_invalid_options_cannot_run_or_generate_code(option):
    for operation in (lambda: analyze(_frame(), _plan(**option)), lambda: generate_code(_plan(**option), "r")):
        with pytest.raises(ValueError):
            operation()


def test_controls_and_default_values_remain_compatible():
    methods = {m["id"]: {f["key"]: f for f in m["fields"]} for m in catalog()}
    fields = methods["repeated_anova"]
    assert fields["confidence"]["default"] == .95 and fields["seed"]["max"] == 2**31-1
    assert fields["n_bootstrap"]["default"] == 5000
    assert fields["item_ranges"]["default"] == {}
    assert methods["mediation"]["n_bootstrap"]["default"] == 1000
    assert methods["sem"]["n_bootstrap"]["default"] == 200
    assert methods["omega"]["seed"]["max"] == 2**32-1
    result = analyze(_frame(), _plan())
    assert result["statistics"]["bootstrap_requested"] == 5000
    assert result["statistics"]["bootstrap_seed"] == 42


def test_actual_download_includes_bounds_and_matches_reviewed_manuscript(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    frame = _frame()
    frame.loc[0, NAMES[0]] = 999.
    frame.loc[1, NAMES[1]] = np.nan
    plan = _plan(seed=2147483647, confidence=.975, n_bootstrap=199,
                 missing_strategy="mean_imputation", item_ranges={NAMES[0]: [-20, 20]})
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        answer = client.post(study+"/import", data={"revision": p["revision"]},
                             files={"file": ("test.csv", frame.to_csv(index=False).encode())})
        assert answer.is_success
        p = answer.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="within-download-1",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        limit = time.monotonic() + 20
        run = p["studies"][0]["runs"][0]
        while run["status"] in {"queued", "running"} and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study + "/runs/" + run["id"]
        syntax, data_csv = client.get(url+"/syntax/r"), client.post(url+"/r-input")
        assert syntax.is_success and data_csv.is_success
    fit = run["result"]
    code = _script(run["plan"], fit)
    assert code == syntax.json()["code"]
    assert b"not-in-the-replay" not in data_csv.content and b"ignore" not in data_csv.content
    assert fit["n"] == 8 and fit["statistics"]["p_value"] == pytest.approx(.109053271455)
    low, high = fit["statistics"]["ci_lower"], fit["statistics"]["ci_upper"]
    _run(tmp_path, code, data_csv.content, f"""
stopifnot(answer$seed==2147483647,answer$draws==199,answer$n==8,answer$confidence==.975)
near(answer$report_p,.109053271455);near(answer$lower,{low});near(answer$upper,{high})
""")
