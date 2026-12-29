"""Exercise the two-factor desk, downloaded input, and manuscript replay."""

import io
import json
import time
import zipfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, catalog, generate_run_code
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _spec(**settings):
    return {
        "method": "two_way_anova", "variables": ["y"], "groups": ["a", "b"],
        "options": {"confidence": .99, **settings},
    }


def _frame():
    frame = pd.DataFrame([
        (offset + 8.*i*j, first, second)
        for i, first in enumerate(("01", "1"))
        for j, second in enumerate(("NA", "常规"))
        for offset in (-1., 0., 1.)
    ], columns=["y", "a", "b"])
    frame["unrelated"] = "never-exported"
    return frame


def _table(fit, name):
    return next(t for t in fit["tables"] if t["title"].startswith(name))


def _archive(plan, fit):
    p = project()
    p["studies"][0]["runs"][0].update(plan=plan, result=fit)
    data, _, _ = export_file(reviewed(p), "zip")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert not any(n.endswith(".parquet") for n in z.namelist())
        csv_tables = [n for n in z.namelist() if n.endswith(".csv")]
        assert csv_tables and all(n.startswith("tables/analysis-") for n in csv_tables)
        assert all(b"never-exported" not in z.read(n) for n in csv_tables)
        assert "分层比较" in z.read("analysis-records.json").decode("utf8")
        assert "p (Holm)" in z.read("tables/analysis-1-table-3.csv").decode("utf8")
        return z.read("code/analysis-1.R").decode("utf8")


def _replay(path, frame, plan, fit, check):
    data = export_csv(frame, plan)
    code = generate_run_code({"plan": plan, "result": fit}, "r")
    assert b"never-exported" not in data and "never-exported" not in code
    _run(path, code, data, check)


def test_factor_names_na_and_zero_padding_are_not_type_inferred(tmp_path):
    frame = _frame()
    for value, a, b in [(999., "　", "NA"), (555., "1", None), (None, "1", "常规")]:
        frame.loc[len(frame)] = [value, a, b, "never-exported"]
    original = frame.copy(deep=True)
    spec = _spec()
    fit = analyze(frame, spec)
    assert "confidence" in next(m["options"] for m in catalog() if m["id"] == "two_way_anova")
    assert fit["n"] == 12 and fit["n_range"] == [12, 12]
    assert fit["preprocessing"]["n_after"] == 12 and fit["preprocessing"]["rows_removed"] == 3
    assert fit["statistics"]["error_df"] == 8 and "99% CI" in fit["summary"]
    effects = _table(fit, "效应量")
    assert [row[1] for row in effects["rows"]] == ["A", "B", "AB"]
    for row in effects["rows"]:
        assert row[2] == pytest.approx(6/7)
        assert row[3] == .99
        assert .245 < row[4] < .247 and .923 < row[5] < .926
    assert [x[2] for x in _table(fit, "分层比较")["rows"]] == [0., -8.]
    assert fit["statistics"]["planned_comparisons"] == 2
    assert fit["statistics"]["skipped_comparisons"] == 0
    assert fit["statistics"]["AB_F"] == pytest.approx(48.)
    assert fit["statistics"]["AB_p"] == pytest.approx(stats.f.sf(48., 1, 8))
    assert "常规" not in _archive(spec, fit)
    _replay(tmp_path, frame, spec, fit, """
stopifnot(all(answer$n == 12), all(abs(answer$F[1:3]-48)<1e-8), res$planned==2, res$skipped==0)
stopifnot(all(pairs$first=="01"), all(pairs$second=="1"), pairs$fixed[1]=="NA", nrow(pairs)==2)
near(pairs$diff[2],-8)
stopifnot(answer$low[1]>.245,answer$low[1]<.247)
""")
    pd.testing.assert_frame_equal(frame, original)


def test_mean_fill_uses_only_valid_cells_and_the_given_measurement_range(tmp_path):
    frame = _frame()
    for value, a, b in [(8., None, "常规"), (7., "1", "\t"), (np.nan, "1", "常规"), (999., "1", "常规")]:
        frame.loc[len(frame)] = [value, a, b, "never-exported"]
    spec = _spec(missing_strategy="mean_imputation", item_ranges={"y": [-10, 10]})
    fit = analyze(frame, spec)
    meta = fit["preprocessing"]
    assert meta["n_after"] == fit["n"] == 14 and meta["n_before"] == 16 and meta["rows_removed"] == 2
    assert meta["imputed_cells"] == {"y": 2} and meta["oob_intercepted"] == {"y": 1}
    # Complete-case mean is 2. Last cell therefore has 7,8,9,2,2 and mean 5.6.
    err = 6 + sum((x-5.6)**2 for x in [7, 8, 9, 2, 2])
    f = 5.6**2 / (1 + 1/5) / (err/10)
    assert fit["statistics"]["AB_F"] == pytest.approx(f)
    _replay(tmp_path, frame, spec, fit, f"near(answer$n[1],14);near(answer$F[3],{f});near(answer$ss[4],{err})")


@pytest.mark.parametrize("p", [.0499998, .0500002])
def test_posthoc_trigger_uses_unrounded_interaction_p(tmp_path, p):
    frame = _frame()
    target = stats.f.isf(p, 1, 8)
    frame["y"] = np.tile([-1., 0., 1.], 4) + np.repeat([-1, 1, 1, -1], 3)*np.sqrt(target/12)
    spec = _spec(confidence=.90)
    fit = analyze(frame, spec)
    expected = 2 if p < .05 else 0
    assert fit["statistics"]["planned_comparisons"] == expected
    assert fit["statistics"]["AB_p"] == pytest.approx(p, abs=1e-10)
    assert any(t["title"].startswith("分层比较") for t in fit["tables"]) == bool(expected)
    _replay(tmp_path, frame, spec, fit, f"near(answer$p[3],{p});stopifnot(nrow(pairs)=={expected})")


def test_constant_stratum_is_counted_as_skipped_without_inventing_p_values(tmp_path):
    frame = _frame()
    frame.loc[frame.b == "NA", "y"] = 1.
    spec = _spec()
    fit = analyze(frame, spec)
    assert fit["statistics"]["skipped_comparisons"] == 1
    assert any("1 对" in w and "跳过" in w for w in fit["warnings"])
    assert len(_table(fit, "分层比较")["rows"]) == 1
    _replay(tmp_path, frame, spec, fit, "stopifnot(res$skipped==1, nrow(pairs)==1);near(pairs$diff,-8)")


def test_reject_colliding_labels_missing_combinations_and_formula_export():
    frame = _frame()
    with pytest.raises(ValueError, match="空单元格"):
        analyze(frame.iloc[:-3], _spec())
    frame["a"] = frame.a.astype(object)
    frame.loc[0, "a"] = 1
    for fun in [analyze, export_csv]:
        with pytest.raises(ValueError, match="混淆"):
            fun(frame, _spec())
    with pytest.raises(ValueError, match="公式"):
        export_csv(_frame().assign(a="=SUM(1,2)"), _spec())
    with pytest.raises(ValueError, match="公式"):
        export_csv(_frame().assign(y="=SUM(1,2)"), _spec())


def test_numeric_factors_use_exact_same_label_order_in_both_languages(tmp_path):
    frame = _frame()
    frame["a"] = np.repeat([2., 10.], 6)
    frame["b"] = np.tile(np.repeat([-1., 1.], 3), 2)
    frame.loc[12] = [1000., 2., np.inf, "never-exported"]
    spec = _spec()
    fit = analyze(frame, spec)
    assert fit["n"] == 12
    assert _table(fit, "分层比较")["rows"][1][:3] == ["b=1", "10 vs 2", 8.]
    _replay(tmp_path, frame, spec, fit, 'stopifnot(all(pairs$first=="10"),pairs$fixed[1]=="-1");near(pairs$diff[2],8)')


def test_desk_download_and_paper_zip_can_replay_the_same_two_factor_study(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    frame = _frame()
    plan = _spec()
    with contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        response = client.post(
            study+"/import",
            data={"revision": p["revision"], "options": json.dumps({"text_columns": ["a", "b"]})},
            files={"file": ("test.csv", frame.to_csv(index=False).encode())},
        )
        assert response.is_success
        p = response.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="two-factor-download",
                   dataset_id=ds["id"], version_id=ds["active_version_id"], plan=plan)
        limit = time.monotonic() + 20
        run = p["studies"][0]["runs"][0]
        while run["status"] in {"queued", "running"} and time.monotonic() < limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study + "/runs/" + run["id"]
        syntax, data = client.get(url+"/syntax/r"), client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
    assert b"never-exported" not in data.content and b"unrelated" not in data.content
    code = _archive(run["plan"], run["result"])
    assert code == syntax.json()["code"] and "常规" not in code
    assert b'"01"' in data.content and b'"NA"' in data.content
    _run(tmp_path, code, data.content, """
near(answer$F[1],48); near(answer$df[4],8); near(pairs$diff[2],-8)
stopifnot(pairs$first[2]=="01", pairs$fixed[1]=="NA")
""")
